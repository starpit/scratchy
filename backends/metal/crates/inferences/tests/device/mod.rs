// SPDX-License-Identifier: Apache-2.0
//! The device at one text inference, for the tests that run steps on it. [`Device`] is generic
//! over the target's `Inference`, as a worker is: it names no arch, holds what the inference
//! says it holds, and writes a step's values through the kinds the inference takes. `device!`
//! states a test's checkpoint, how its weights are stored and the Hub repository its file is
//! cached from (and, with `drawn: 1`, that a step draws the row it samples, and with `of:` the
//! inference where it is not `chat::Chat`), and gives the test the point of the workload and
//! the checkpoint's file.

use scratchy_target_metal_kernels::launch::{Buffer, Gpu, Pipeline, Reach};
use scratchy_target_metal_kernels::state::{
    BlocksFacts, BlocksHeld, PositionsFacts, PositionsHeld, SamplingFacts, SamplingHeld,
    SlotsFacts, SlotsHeld, TokensFacts, TokensHeld,
};
use scratchy_target_metal_kernels::{Inference, Key, Workload, bake};

/// The device, holding one sequence of the inference `I`: its weights, its region, what a
/// step returns, what it keeps from step to step, the buffers of a step's values and the
/// pipelines of a step. The region is a buffer the host shares, so a test reads the values
/// of a step its kernels alone read.
pub struct Device<I: Inference> {
    gpu: Gpu,
    weights: Buffer<I::Weights>,
    pub region: Buffer<I::Region>,
    pub answer: Buffer<I::Answer>,
    kept: I::Kept,
    pub held: I::Held,
    pipelines: Vec<Pipeline>,
}

/// The pipeline of each launch of a step of `I` that runs, in order: each distinct kernel is
/// baked and built once, and its launches share it.
fn pipelines<I: Inference>(gpu: &Gpu) -> Vec<Pipeline> {
    let scratch = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let mut built: Vec<(Key, Pipeline)> = Vec::new();
    let running = (I::LAUNCHES.iter())
        .flat_map(|body| body.iter())
        .filter(|(runs, _)| *runs);
    running
        .map(
            |(_, key)| match built.iter().find(|(seen, _)| seen == key) {
                Some((_, pipeline)) => pipeline.clone(),
                None => {
                    let metallib = bake::bake(key, scratch).expect("the kernel's metallib");
                    let pipeline = gpu.pipeline(&metallib, key).expect("its pipeline");
                    built.push((*key, pipeline.clone()));
                    pipeline
                }
            },
        )
        .collect()
}

impl<I: Inference> Device<I> {
    pub fn new(file: &[u8]) -> Self {
        let mut gpu = Gpu::system().expect("a Metal 4 GPU");
        let mut weights = Buffer::<I::Weights>::stored::<I>(&gpu).expect("the weights' buffer");
        I::load(&[file], &mut weights).expect("the checkpoint is the inference's weights");
        let region = Buffer::<I::Region>::hold::<I>(&gpu).expect("the region");
        let answer = Buffer::<I::Answer>::hold::<I>(&gpu).expect("what a step returns");
        let kept = I::keep(&mut gpu).expect("the kept states' buffers");
        let held = I::hold(&gpu).expect("the buffers of a step's values");
        let pipelines = pipelines::<I>(&gpu);
        gpu.wire(&region);
        Self {
            gpu,
            weights,
            region,
            answer,
            kept,
            held,
            pipelines,
        }
    }
}

/// A text inference over one paged state: the kinds the host writes a step of it through, and
/// the tokens it returns.
impl<I> Device<I>
where
    I: Inference,
    I::Woven: TokensFacts + PositionsFacts + SlotsFacts + BlocksFacts + SamplingFacts,
    I::Held: AsMut<TokensHeld<I::Woven>>
        + AsMut<PositionsHeld<I::Woven>>
        + AsMut<SlotsHeld<I::Woven>>
        + AsMut<BlocksHeld<I::Woven>>
        + AsMut<SamplingHeld<I::Woven>>,
{
    /// One step, exactly its point: `tokens`, a row each, from `position` of the sequence,
    /// which holds the rows before them and keeps row `r` at its place of page
    /// `r / PAGE_ROWS`, the pool's page of that number; the last row is sampled. What the
    /// step returns lies in `answer`.
    pub fn run(&mut self, tokens: &[u32], position: u32) {
        let rows = <I::Point as Workload>::TOKENS as u32;
        self.run_over(tokens, position, 0, rows - 1);
    }

    /// One step, exactly its point, as `run`, over rows of which the sequence already holds
    /// the first `already`: those are run again and written nowhere (their slot is the kernels'
    /// write-skip), and row `sampled` is the one sampled.
    pub fn run_over(&mut self, tokens: &[u32], position: u32, already: u32, sampled: u32) {
        let rows = <I::Point as Workload>::TOKENS as u32;
        self.run_beside(tokens, position, already..rows, 0, sampled);
    }

    /// One step, exactly its point, as `run`, of whose rows only `own` are written: the rows
    /// before them are run again, the sequence holding them already, and the rows past them
    /// are no sequence's. Each of those is written nowhere (its slot is the kernels'
    /// write-skip), and the pages past the one of the last row of `own` are page `apart`, one
    /// the sequence does not hold. Row `sampled` is the one sampled.
    pub fn run_beside(
        &mut self,
        tokens: &[u32],
        position: u32,
        own: std::ops::Range<u32>,
        apart: u32,
        sampled: u32,
    ) {
        let page_rows = <I::Point as Workload>::PAGE_ROWS as u32;
        let rows = <I::Point as Workload>::TOKENS as u32;
        let last_page = (position + own.end - 1) / page_rows;
        let held = &mut self.held;
        (AsMut::<TokensHeld<I::Woven>>::as_mut(held).write_ids_ids()).copy_from_slice(tokens);
        for row in 0..rows {
            let at = position + row;
            AsMut::<PositionsHeld<I::Woven>>::as_mut(held).write_at_rows()[row as usize] = at;
            AsMut::<SlotsHeld<I::Woven>>::as_mut(held).write_rows_mapping()[row as usize] =
                if own.contains(&row) { at } else { u32::MAX };
            let page = at / page_rows;
            AsMut::<BlocksHeld<I::Woven>>::as_mut(held).write_pages_table()[page as usize] =
                if page <= last_page { page } else { apart };
        }
        AsMut::<BlocksHeld<I::Woven>>::as_mut(held).write_used_rows()[0] = position + rows;
        let sampling = AsMut::<SamplingHeld<I::Woven>>::as_mut(held);
        sampling.write_rows_indices()[0] = sampled;
        sampling.write_count_rows()[0] = 1;
        // The step names the pages of its rows, and page `apart` where it has rows past them.
        let pages = (last_page + 1).max(apart + 1);
        let through = Reach::new(u64::from(pages) * u64::from(page_rows));
        I::reach(&mut self.gpu, &mut self.kept, through).expect("the rows the step reaches");
        let (pipelines, region, weights) = (&self.pipelines, &mut self.region, &self.weights);
        let (answer, kept, held) = (&mut self.answer, &self.kept, &self.held);
        (self.gpu)
            .step(|on| I::step(on, pipelines, region, answer, weights, kept, held))
            .expect("a step");
    }
}

macro_rules! device {
    ($checkpoint:ty, $quant:ty, $repo:literal) => {
        device!($checkpoint, $quant, $repo, drawn: 0);
    };
    ($checkpoint:ty, $quant:ty, $repo:literal, drawn: $drawn:literal) => {
        device!($checkpoint, $quant, $repo, drawn: $drawn, penalized: 0);
    };
    ($checkpoint:ty, $quant:ty, $repo:literal, drawn: $drawn:literal, penalized: $penalized:literal) => {
        device!($checkpoint, $quant, $repo, drawn: $drawn, penalized: $penalized, of: chat::Chat);
    };
    ($checkpoint:ty, $quant:ty, $repo:literal, drawn: $drawn:literal, penalized: $penalized:literal, of: $($inference:ident)::+) => {
        type C = $checkpoint;
        type Q = $quant;
        type D = ::scratchy_target_metal_kernels::AppleGpu<17, false>;
        /// A step of `ROWS` rows of one sequence of 128 pages, which draws that many of the
        /// rows it samples, under penalties that read the sequence's history where it is
        /// penalized.
        type W<const ROWS: u64> =
            ::scratchy_target_metal_kernels::Step<ROWS, ROWS, 1, 128, 2048, $drawn, $penalized>;
        type At<const ROWS: u64> =
            ::scratchy_target_metal_inferences::$($inference)::+<C, Q, W<ROWS>, D>;

        const REPO: &str = $repo;

        /// A file of the checkpoint's repository, from the local Hub cache.
        fn cached(file: &str) -> ::std::path::PathBuf {
            let root = ::hf_hub_downloader::cache::default_root();
            ::hf_hub_downloader::cache::cached_path(&root, REPO, "main", file).unwrap_or_else(
                || panic!("{REPO}: not in the local Hub cache (`scr model pull {REPO}`)"),
            )
        }

        /// The checkpoint's one file.
        fn checkpoint() -> Vec<u8> {
            let path = cached("model.safetensors");
            ::std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        }

        /// The device at the point of `ROWS` rows a step.
        type Device<const ROWS: u64> = device::Device<At<ROWS>>;

        /// One step of the device, and the token it sampled.
        trait Launch {
            fn launch(&mut self, tokens: &[u32], position: u32) -> u32;
        }

        impl<const ROWS: u64> Launch for Device<ROWS> {
            /// One step, as `run`: the sampled row's token, as the inference returns it.
            fn launch(&mut self, tokens: &[u32], position: u32) -> u32 {
                self.run(tokens, position);
                <At<ROWS> as ::scratchy_target_metal_kernels::Inference>::returned(&self.answer)
                    .tokens[0]
            }
        }
    };
}
