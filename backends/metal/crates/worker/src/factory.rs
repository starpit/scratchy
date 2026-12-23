// SPDX-License-Identifier: Apache-2.0
//! The load: a checkpoint and the chip, matched once against the build's instantiations.

use std::path::Path;

use anyhow::Context as _;
use scratchy_core_common::KvBlockTokens;
use scratchy_core_model::weight::{HfModelConfig, SafeTensorsIndex};
use scratchy_serving_worker::error::ExecutorError;
use scratchy_serving_worker::worker_factory::{
    Served, WorkerCreateConfig, WorkerCreationResult, WorkerFactory, resolve_model_path,
};
use scratchy_target_metal_kernels::launch::Gpu;
use scratchy_target_metal_kernels::{Step, Workload};
use scratchy_target_metal_models::chat::Chat;

use crate::rungs::{Over, Rung, Rungs, Shared};
use crate::worker::GpuWorker;

/// The Metal backend's factory: the one this binary serves through.
pub struct MetalWorkerFactory;

/// The rungs of the model `C` stored as `Q` on the chip `D`: the rung at each point, ascending,
/// as the list a worker steps, widest first.
macro_rules! rungs {
    ($c:ty, $q:ty, $d:ty; $narrowest:ty $(, $wider:ty)*) => {
        rungs!(@over [Rung<Chat<$c, $q, $narrowest, $d>>] $c, $q, $d; $($wider),*)
    };
    (@over [$below:ty] $c:ty, $q:ty, $d:ty; ) => { $below };
    (@over [$below:ty] $c:ty, $q:ty, $d:ty; $next:ty $(, $wider:ty)*) => {
        rungs!(@over [Over<Chat<$c, $q, $next, $d>, $below>] $c, $q, $d; $($wider),*)
    };
}

/// The checkpoint's files, each mapped: its shards as its index lists them, or its one file.
fn files(dir: &Path) -> anyhow::Result<Vec<memmap2::Mmap>> {
    let index = dir.join("model.safetensors.index.json");
    let names = match index.is_file() {
        true => SafeTensorsIndex::from_file(&index)?.shard_files(),
        false => vec!["model.safetensors".to_string()],
    };
    (names.iter())
        .map(|name| {
            let path = dir.join(name);
            let file = std::fs::File::open(&path)
                .with_context(|| format!("opening {}", path.display()))?;
            // SAFETY: the mapping is read while the model loads and dropped before `create`
            // returns; a checkpoint's file in the Hub cache is not written while it is served.
            unsafe { memmap2::Mmap::map(&file) }
                .with_context(|| format!("mapping {}", path.display()))
        })
        .collect()
}

/// The worker of the rungs `R`, the model on this chip: the weights loaded from `files`, the
/// pool and every rung held, and every buffer wired.
fn serve<R>(gpu: Gpu, files: &[&[u8]], block: KvBlockTokens) -> anyhow::Result<GpuWorker<R>>
where
    R: Rungs,
{
    let weights = R::load(&gpu, files)?;
    let kept = R::keep(&gpu).context("holding the pool")?;
    let rungs = R::hold(&gpu, &mut Vec::new()).context("holding the rungs")?;
    gpu.wire(&weights);
    Ok(GpuWorker::new(Shared { gpu, weights, kept }, rungs, block))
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
            ($c:ty, $q:ty, $d:ty; $($point:ty),*) => {{
                type Model = rungs!($c, $q, $d; $($point),*);
                if gpu.is::<$d>() && <Model as Rungs>::is(&written) {
                    let files = files(&dir)?;
                    let files: Vec<&[u8]> = files.iter().map(|file| &file[..]).collect();
                    let worker = serve::<Model>(gpu, &files, config.block_size)?;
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
        KvBlockTokens::new(<Step<1, 1, 1> as Workload>::PAGE_ROWS as usize)
    }

    /// A step's output ends in the argmax of its sampled row: greedy decoding, of as many
    /// completions as a request asks for.
    fn served(&self) -> Served {
        Served {
            sampling: false,
            penalties: false,
            completions: true,
            logprobs: false,
            logit_transforms: false,
        }
    }
}

inventory::submit!(&MetalWorkerFactory as &dyn WorkerFactory);
