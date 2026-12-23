// SPDX-License-Identifier: Apache-2.0
//! The rungs of one model on one chip.
//!
//! A build names an instantiation at each rung of a step's rows. They are one checkpoint's, so
//! they read one buffer of weights, and what they keep from step to step is one type
//! (`Workload::Kept`), so they step one pool. [`Rungs`] is the list of them, widest first:
//! [`Over`] is a rung over the narrower ones, and the narrowest, a step of one row, is a
//! [`Rung`] alone. A sequence's rows run as steps of exactly a rung's rows, the widest that
//! fits first: no step runs a row that is not the sequence's.

use anyhow::Context as _;
use scratchy_target_metal_kernels::launch::{Buffer, Bytes, Failure, Gpu, Pipeline};
use scratchy_target_metal_kernels::state::{
    BlocksFacts, BlocksHeld, KvFacts, PositionsFacts, PositionsHeld, SamplingFacts, SamplingHeld,
    SlotsFacts, SlotsHeld, TokensFacts, TokensHeld,
};
use scratchy_target_metal_kernels::{Inference, Key, Placed, Workload};
use scratchy_target_metal_models::Kernels;

/// What every rung of a model steps on: the device, the weights and what is kept from step to
/// step.
pub struct Shared<Weights, Kept> {
    pub gpu: Gpu,
    pub weights: Buffer<Weights>,
    pub kept: Kept,
}

/// Rows of one sequence, for a step or several to run: their tokens, the first one's position
/// in the sequence, and the pool's pages the sequence holds, in its order.
#[derive(Clone, Copy)]
pub struct Rows<'s> {
    pub(crate) tokens: &'s [u32],
    pub(crate) position: u32,
    pub(crate) pages: &'s [usize],
}

impl<'s> Rows<'s> {
    /// The first `rows` of them, and the rest.
    fn split_at(self, rows: usize) -> (Self, Self) {
        let (first, rest) = self.tokens.split_at(rows);
        let rest = Self {
            tokens: rest,
            position: self.position + rows as u32,
            ..self
        };
        (
            Self {
                tokens: first,
                ..self
            },
            rest,
        )
    }
}

/// The token a step sampled.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Sampled(u32);

impl Sampled {
    /// The token's id in the model's vocabulary.
    pub(crate) fn id(self) -> u32 {
        self.0
    }
}

/// A text inference over one paged sequence a step, which samples its last row: what a worker
/// steps. It is every `Inference` that takes a step's tokens, positions, slots, pages and
/// sampled rows as those kinds, keeps a paged KV, and returns tokens.
pub trait Paged: Inference {
    /// The rows of a step.
    const ROWS: usize;
    /// The size of an element of its activations.
    const ELEM: usize;

    /// Write a step's values where its kernels read them: `rows`, exactly a step's.
    fn write(held: &mut Self::Held, rows: Rows<'_>);

    /// The token the step sampled, read where the kernels left it.
    fn sampled(region: &Buffer<Self::Region>) -> Sampled;
}

impl<I> Paged for I
where
    I: Inference,
    I::Woven: KvFacts + TokensFacts + PositionsFacts + SlotsFacts + BlocksFacts + SamplingFacts,
    I::Held: AsMut<TokensHeld<I::Woven>>
        + AsMut<PositionsHeld<I::Woven>>
        + AsMut<SlotsHeld<I::Woven>>
        + AsMut<BlocksHeld<I::Woven>>
        + AsMut<SamplingHeld<I::Woven>>,
    I::Returns: Placed<In = I::Region, Elem = u32>,
{
    const ROWS: usize = <I::Point as Workload>::TOKENS as usize;
    const ELEM: usize = size_of::<<I::Woven as KvFacts>::Act>();

    /// What reaches the device from the host each step, copied: a token, a position and a
    /// slot for each row (12 bytes a row), the sequence's pages (4 bytes a page it holds), its
    /// rows used (4 bytes), and the sampled row and the count of them (8 bytes).
    fn write(held: &mut Self::Held, rows: Rows<'_>) {
        const {
            assert!(
                <I::Point as Workload>::SEQUENCES == 1,
                "the worker steps one sequence a step"
            )
        };
        let page_rows = <I::Point as Workload>::PAGE_ROWS as u32;
        let step = Self::ROWS as u32;
        (AsMut::<TokensHeld<I::Woven>>::as_mut(held).write_ids_ids()).copy_from_slice(rows.tokens);
        let at = (rows.position..).take(Self::ROWS);
        let positions = AsMut::<PositionsHeld<I::Woven>>::as_mut(held).write_at_rows();
        for (row, at) in positions.iter_mut().zip(at.clone()) {
            *row = at;
        }
        let slots = AsMut::<SlotsHeld<I::Woven>>::as_mut(held).write_rows_mapping();
        for (slot, at) in slots.iter_mut().zip(at) {
            *slot = rows.pages[(at / page_rows) as usize] as u32 * page_rows + at % page_rows;
        }
        let blocks = AsMut::<BlocksHeld<I::Woven>>::as_mut(held);
        for (entry, page) in blocks.write_pages_table().iter_mut().zip(rows.pages) {
            *entry = *page as u32;
        }
        blocks.write_used_rows()[0] = rows.position + step;
        let sampling = AsMut::<SamplingHeld<I::Woven>>::as_mut(held);
        sampling.write_rows_indices()[0] = step - 1;
        sampling.write_count_rows()[0] = 1;
    }

    fn sampled(region: &Buffer<Self::Region>) -> Sampled {
        Sampled(region.read::<I::Returns>()[0])
    }
}

/// One rung: an inference at its point, held. Its region, the buffers of a step's values, and
/// the pipeline of each launch of a step that runs, in order.
pub struct Rung<I: Inference> {
    region: Buffer<I::Region>,
    held: I::Held,
    pipelines: Vec<Pipeline>,
}

impl<I: Paged> Rung<I> {
    /// Hold the rung on `gpu`. Each kernel's pipeline is built once, from what the build
    /// baked for it: `built` is those built so far, which the rungs of a model share.
    fn hold_on(gpu: &Gpu, built: &mut Vec<(Key, Pipeline)>) -> Result<Self, Failure> {
        let region = Buffer::<I::Region>::hold::<I>(gpu)?;
        let held = I::hold(gpu)?;
        let mut pipelines = Vec::new();
        for (body, libraries) in I::LAUNCHES.iter().zip(I::built::<Kernels>()) {
            for ((runs, key), library) in body.iter().zip(libraries) {
                if !runs {
                    continue;
                }
                let pipeline = match built.iter().find(|(seen, _)| seen == key) {
                    Some((_, pipeline)) => pipeline.clone(),
                    None => {
                        let pipeline = gpu.built(*library, key)?;
                        built.push((*key, pipeline.clone()));
                        pipeline
                    }
                };
                pipelines.push(pipeline);
            }
        }
        Ok(Self {
            region,
            held,
            pipelines,
        })
    }

    /// One step of exactly the rung's rows, and the token it sampled at the last of them.
    fn step(
        &mut self,
        on: &mut Shared<I::Weights, I::Kept>,
        rows: Rows<'_>,
    ) -> Result<Sampled, Failure> {
        I::write(&mut self.held, rows);
        let Shared { gpu, weights, kept } = on;
        let (pipelines, region, held) = (&self.pipelines, &mut self.region, &self.held);
        gpu.step(|launcher| I::step(launcher, pipelines, region, weights, kept, held))?;
        Ok(I::sampled(&self.region))
    }
}

/// The rungs of one model on one chip, widest first.
pub trait Rungs: Sized {
    /// The weights every rung reads.
    type Weights;
    /// What every rung keeps from step to step.
    type Kept;

    /// The rows of the widest rung's step.
    const WIDEST: usize;
    /// The size of what is kept: the pool's.
    const KEPT: Bytes;
    /// The pool's pages, the rows of a page, and the rows a sequence may hold.
    const PAGES: usize;
    const PAGE_ROWS: usize;
    const SEQUENCE_ROWS: usize;
    /// The size of an element of the activations.
    const ELEM: usize;

    /// Whether a `config.json` read at run time is this model's.
    fn is(config: &serde_json::Value) -> bool;

    /// Hold the weights on `gpu` and load the checkpoint's files into them.
    fn load(gpu: &Gpu, files: &[&[u8]]) -> anyhow::Result<Buffer<Self::Weights>>;

    /// Hold what is kept from step to step on `gpu`.
    fn keep(gpu: &Gpu) -> Result<Self::Kept, Failure>;

    /// Hold every rung on `gpu`.
    fn hold(gpu: &Gpu, built: &mut Vec<(Key, Pipeline)>) -> Result<Self, Failure>;

    /// Run `rows` as steps of exactly a rung's rows, the widest that fits first. The token
    /// the last step sampled, at the last of `rows`: none where `rows` is none.
    fn run(
        &mut self,
        on: &mut Shared<Self::Weights, Self::Kept>,
        rows: Rows<'_>,
    ) -> Result<Option<Sampled>, Failure>;
}

/// The narrowest rung: a step of one row, so any count of rows is run exactly.
impl<I: Paged> Rungs for Rung<I> {
    type Weights = I::Weights;
    type Kept = I::Kept;

    const WIDEST: usize = I::ROWS;
    const KEPT: Bytes = I::KEPT;
    const PAGES: usize =
        (<I::Point as Workload>::SEQUENCES * <I::Point as Workload>::SEQUENCE_PAGES) as usize;
    const PAGE_ROWS: usize = <I::Point as Workload>::PAGE_ROWS as usize;
    const SEQUENCE_ROWS: usize =
        (<I::Point as Workload>::SEQUENCE_PAGES * <I::Point as Workload>::PAGE_ROWS) as usize;
    const ELEM: usize = I::ELEM;

    fn is(config: &serde_json::Value) -> bool {
        I::is(config)
    }

    fn load(gpu: &Gpu, files: &[&[u8]]) -> anyhow::Result<Buffer<Self::Weights>> {
        let mut weights = Buffer::<I::Weights>::hold::<I>(gpu).context("holding the weights")?;
        I::load(files, &mut weights).context("the checkpoint is not the model's")?;
        Ok(weights)
    }

    fn keep(gpu: &Gpu) -> Result<Self::Kept, Failure> {
        I::keep(gpu)
    }

    fn hold(gpu: &Gpu, built: &mut Vec<(Key, Pipeline)>) -> Result<Self, Failure> {
        Self::hold_on(gpu, built)
    }

    fn run(
        &mut self,
        on: &mut Shared<Self::Weights, Self::Kept>,
        mut rows: Rows<'_>,
    ) -> Result<Option<Sampled>, Failure> {
        const { assert!(I::ROWS == 1, "the narrowest rung is a step of one row") };
        let mut sampled = None;
        while !rows.tokens.is_empty() {
            let (step, rest) = rows.split_at(I::ROWS);
            sampled = Some(self.step(on, step)?);
            rows = rest;
        }
        Ok(sampled)
    }
}

/// A rung over the narrower ones of the same model: it runs the rows it takes whole steps of,
/// and they run the rest.
pub struct Over<I: Inference, Below> {
    rung: Rung<I>,
    below: Below,
}

impl<I, Below> Rungs for Over<I, Below>
where
    I: Paged,
    Below: Rungs<Weights = I::Weights, Kept = I::Kept>,
{
    type Weights = I::Weights;
    type Kept = I::Kept;

    const WIDEST: usize = I::ROWS;
    const KEPT: Bytes = Below::KEPT;
    const PAGES: usize = Below::PAGES;
    const PAGE_ROWS: usize = Below::PAGE_ROWS;
    const SEQUENCE_ROWS: usize = Below::SEQUENCE_ROWS;
    const ELEM: usize = Below::ELEM;

    fn is(config: &serde_json::Value) -> bool {
        Below::is(config)
    }

    fn load(gpu: &Gpu, files: &[&[u8]]) -> anyhow::Result<Buffer<Self::Weights>> {
        Below::load(gpu, files)
    }

    fn keep(gpu: &Gpu) -> Result<Self::Kept, Failure> {
        Below::keep(gpu)
    }

    fn hold(gpu: &Gpu, built: &mut Vec<(Key, Pipeline)>) -> Result<Self, Failure> {
        let below = Below::hold(gpu, built)?;
        let rung = Rung::hold_on(gpu, built)?;
        Ok(Self { rung, below })
    }

    fn run(
        &mut self,
        on: &mut Shared<Self::Weights, Self::Kept>,
        rows: Rows<'_>,
    ) -> Result<Option<Sampled>, Failure> {
        const {
            assert!(
                I::ROWS > Below::WIDEST,
                "a rung is wider than those below it"
            )
        };
        let (mut wide, rest) = rows.split_at(rows.tokens.len() / I::ROWS * I::ROWS);
        let mut sampled = None;
        while !wide.tokens.is_empty() {
            let (step, later) = wide.split_at(I::ROWS);
            sampled = Some(self.rung.step(on, step)?);
            wide = later;
        }
        Ok(self.below.run(on, rest)?.or(sampled))
    }
}
