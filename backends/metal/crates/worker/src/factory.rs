// SPDX-License-Identifier: Apache-2.0
//! The load: a checkpoint and the chip, matched once against the build's instantiations.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt as _;
use std::path::{Path, PathBuf};

use anyhow::Context as _;
use scratchy_core_common::KvBlockTokens;
use scratchy_core_model::weight::{HfModelConfig, SafeTensorsIndex};
use scratchy_serving_worker::error::ExecutorError;
use scratchy_serving_worker::worker_factory::{
    Served, WorkerCreateConfig, WorkerCreationResult, WorkerFactory, resolve_model_path,
};
use scratchy_target_metal_kernels::launch::{Bytes, Gpu, Regions};
use scratchy_target_metal_kernels::{Step, Stored, Workload};
use scratchy_target_metal_models::chat::Chat;
use scratchy_target_metal_models::chat_scored::ChatScored;

use crate::rungs::{Among, Chain, Chained, Rung, Rungs, Scoring, Shared};
use crate::worker::GpuWorker;

/// The Metal backend's factory: the one this binary serves through.
pub struct MetalWorkerFactory;

/// The rungs of the model `C` stored as `Q` on the chip `D`: the rung at each point that is
/// one of its own, ascending, as the list a worker steps, widest first. The narrowest is a
/// `Rung`, or a `Chain`, whose step is handed to the device and not waited for.
macro_rules! rungs {
    ($held:ident, $c:ty, $q:ty, $d:ty; ($narrowest:ty, $own:expr) $(, ($wider:ty, $owns:expr))*) => {
        rungs!(@over [$held<Chat<$c, $q, $narrowest, $d>>] $c, $q, $d; $(($wider, $owns)),*)
    };
    (@over [$below:ty] $c:ty, $q:ty, $d:ty; ) => { $below };
    (@over [$below:ty] $c:ty, $q:ty, $d:ty; ($next:ty, $own:expr) $(, ($wider:ty, $owns:expr))*) => {
        rungs!(
            @over [Among<{ $own }, Chat<$c, $q, $next, $d>, $below>] $c, $q, $d;
            $(($wider, $owns)),*
        )
    };
}

/// A file of a checkpoint, mapped: its header is read through the mapping, and its tensors
/// through readers of the file, so none of them is resident beside the weights' buffer.
pub(crate) struct Shard {
    path: PathBuf,
    mapped: memmap2::Mmap,
}

impl Stored for Shard {
    fn file(&self) -> &[u8] {
        &self.mapped
    }

    fn reader(&self) -> io::Result<impl FnMut(Bytes, &mut [u8]) -> io::Result<()> + '_> {
        let file = File::open(&self.path)?;
        Ok(move |from: Bytes, into: &mut [u8]| file.read_exact_at(into, from.get()))
    }
}

/// The checkpoint's files, each mapped: its shards as its index lists them, or its one file.
pub(crate) fn files(dir: &Path) -> anyhow::Result<Vec<Shard>> {
    let index = dir.join("model.safetensors.index.json");
    let names = match index.is_file() {
        true => SafeTensorsIndex::from_file(&index)?.shard_files(),
        false => vec!["model.safetensors".to_string()],
    };
    (names.iter())
        .map(|name| {
            let path = dir.join(name);
            let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
            // SAFETY: the mapping is read while the model loads and dropped before `create`
            // returns; a checkpoint's file in the Hub cache is not written while it is served.
            let mapped = unsafe { memmap2::Mmap::map(&file) }
                .with_context(|| format!("mapping {}", path.display()))?;
            Ok(Shard { path, mapped })
        })
        .collect()
}

/// The worker of the rungs `R`, the model on this chip, and of those that draw the row a
/// request emits, with and without penalties: the weights loaded from `files`, the pool and
/// every rung held, and every buffer wired. The rungs are one model's: they read the one
/// buffer of weights and step the one pool.
fn serve<R, Drawn, Penalized, Largest, Draws, Penalizes>(
    mut gpu: Gpu,
    files: &[Shard],
    block: KvBlockTokens,
) -> anyhow::Result<GpuWorker<R, Drawn, Penalized, Largest, Draws, Penalizes>>
where
    R: Chained,
    Drawn: Chained<Weights = R::Weights, Kept = R::Kept>,
    Penalized: Rungs<Weights = R::Weights, Kept = R::Kept>,
    Largest: Scoring<Weights = R::Weights, Kept = R::Kept>,
    Draws: Scoring<Weights = R::Weights, Kept = R::Kept>,
    Penalizes: Scoring<Weights = R::Weights, Kept = R::Kept>,
{
    let weights = R::load(&gpu, files)?;
    let kept = R::keep(&mut gpu).context("holding the pool")?;
    let regions = Regions::hold(&gpu).context("holding the regions")?;
    let mut built = Vec::new();
    let rungs = R::hold(&gpu, &mut built).context("holding the rungs")?;
    let drawn = Drawn::hold(&gpu, &mut built).context("holding the rungs that draw")?;
    let penalized = (Penalized::hold(&gpu, &mut built))
        .context("holding the rungs that draw under penalties")?;
    let scored = (
        Largest::hold(&gpu, &mut built).context("holding the rung that scores")?,
        Draws::hold(&gpu, &mut built).context("holding the rung that draws and scores")?,
        (Penalizes::hold(&gpu, &mut built))
            .context("holding the rung that draws under penalties and scores")?,
    );
    gpu.wire(&weights);
    let on = Shared {
        gpu,
        weights,
        kept,
        regions,
    };
    Ok(GpuWorker::new(on, (rungs, drawn, penalized), scored, block))
}

impl WorkerFactory for MetalWorkerFactory {
    fn name(&self) -> &'static str {
        "metal"
    }

    /// The one lookup: the checkpoint's `config.json` and the device's chip, matched against
    /// each model the build names on each chip it names it on.
    fn create(&self, config: WorkerCreateConfig) -> anyhow::Result<WorkerCreationResult> {
        let dir = resolve_model_path(&config.model_path, &config.hub)?;
        let stated = HfModelConfig::from_dir(&dir)?;
        let path = dir.join("config.json");
        let written: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?,
        )
        .with_context(|| format!("parsing {}", path.display()))?;
        let gpu = Gpu::system().context("no Metal 4")?;
        macro_rules! serve {
            ($c:ty, $q:ty, $d:ty; ($narrowest:ty, $own:expr) $(, ($wider:ty, $owns:expr))*; $drawn:ty; $penalized:ty) => {{
                type Model = rungs!(Chain, $c, $q, $d; ($narrowest, $own) $(, ($wider, $owns))*);
                type Drawn = rungs!(Chain, $c, $q, $d; ($drawn, true));
                type Penalized = rungs!(Rung, $c, $q, $d; ($penalized, true));
                // The rungs that score the row they sample: one row, sampled each way.
                type Largest = Rung<ChatScored<$c, $q, $narrowest, $d>>;
                type Draws = Rung<ChatScored<$c, $q, $drawn, $d>>;
                type Penalizes = Rung<ChatScored<$c, $q, $penalized, $d>>;
                if gpu.is::<$d>() && <Model as Rungs>::is(&written) {
                    let files = files(&dir)?;
                    let worker = serve::<Model, Drawn, Penalized, Largest, Draws, Penalizes>(
                        gpu,
                        &files,
                        config.block_size,
                    )?;
                    return Ok((Box::new(worker), stated, Some(dir), <Model as Rungs>::ELEM));
                }
            }};
        }
        scratchy_target_metal_models::instances!(ladders serve);
        let arch = stated.arch_hint().unwrap_or_default().to_string();
        Err(ExecutorError::NoVariantMatched(arch).into())
    }

    /// A block is a page of the pool, the same at every point of Metal's workload.
    fn required_block_size(&self) -> Option<KvBlockTokens> {
        KvBlockTokens::new(<Step<1, 1, 1, 1, 1, 0, 0> as Workload>::PAGE_ROWS as usize)
    }

    /// A step's output ends in the sample of its sampled row: its largest logit, or a draw
    /// from its distribution, cut and penalized as the request asks, of as many completions
    /// as it asks for, and scored where it asks for logprobs.
    fn served(&self) -> Served {
        Served {
            sampling: true,
            penalties: true,
            completions: true,
            logprobs: true,
            logit_transforms: false,
        }
    }
}

inventory::submit!(&MetalWorkerFactory as &dyn WorkerFactory);
