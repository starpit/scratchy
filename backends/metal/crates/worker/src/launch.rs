// SPDX-License-Identifier: Apache-2.0
//! An inference's step on the GPU: its launches and its fences encoded as they are generated,
//! each launch bound through the one argument table and dispatched, then committed.

use objc2_metal::{
    MTL4ArgumentTable, MTL4CommandEncoder, MTL4ComputeCommandEncoder, MTL4VisibilityOptions,
    MTLSize, MTLStages,
};
use scratchy_inference::kernel::{Bind, Grid, Index, Kernel, Launch};
use scratchy_inference::state::{Bytes, Stored};
use scratchy_inference::weights::Loaded;
use scratchy_inference::{Inference, Layer};
use scratchy_target_metal_kernels::table::Table;

use crate::gpu::{Buffer, Committed, Encoder, Failure, Gpu};
use crate::pipelines::{Pipeline, Pipelines};
use crate::pool::Pool;

/// Launch a step of `I`: every kernel of it, encoded in order and committed. The host has
/// written the step's values ([`Pool::write`]); the step before it has ended ([`Gpu::wait`]).
pub fn step<I: Inference, T: Table>(
    gpu: &mut Gpu,
    pipelines: &Pipelines<T>,
    pool: &Pool<I::Weights<Buffer>>,
) -> Result<Committed, Failure> {
    let encoder = gpu.begin()?;
    let mut launcher = Launcher {
        gpu,
        encoder: &encoder,
        pipelines,
        pool,
    };
    I::step(&mut launcher);
    Ok(gpu.commit(encoder))
}

struct Launcher<'r, T, W> {
    gpu: &'r Gpu,
    encoder: &'r Encoder,
    pipelines: &'r Pipelines<T>,
    pool: &'r Pool<W>,
}

struct Binding<'l, 'r, T, W> {
    launcher: &'l Launcher<'r, T, W>,
    pipeline: &'r Pipeline,
    grid: Grid,
}

impl<'r, T: Table, W: Loaded<Buffer = Buffer>> Launch for Launcher<'r, T, W> {
    type Bind<'l>
        = Binding<'l, 'r, T, W>
    where
        Self: 'l;

    fn launch<K: Kernel>(&mut self) -> Binding<'_, 'r, T, W> {
        Binding {
            launcher: self,
            pipeline: self.pipelines.of::<K>(),
            grid: K::GRID,
        }
    }

    fn fence(&mut self) {
        self.encoder
            .barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                MTLStages::Dispatch,
                MTLStages::Dispatch,
                MTL4VisibilityOptions::Device,
            );
    }
}

impl<T, W> Binding<'_, '_, T, W> {
    fn set(&self, index: Index, address: u64) {
        // SAFETY: `address` is inside a live, wired buffer of the pool, and `index` is a
        // binding of the kernel's signature, below the table's size.
        unsafe {
            (self.launcher.gpu.arguments).setAddress_atIndex(address, index.get() as usize);
        }
    }
}

impl<T, W: Loaded<Buffer = Buffer>> Bind for Binding<'_, '_, T, W> {
    fn value(&mut self, index: Index, at: Bytes) {
        self.set(index, self.launcher.pool.region() + at.get());
    }

    fn weight(&mut self, index: Index, at: Bytes) {
        self.set(index, self.launcher.pool.weights() + at.get());
    }

    fn store<S: Stored>(&mut self, index: Index, layer: Layer) {
        self.set(index, self.launcher.pool.bound::<S>(layer));
    }

    fn run(self) {
        let encoder = self.launcher.encoder;
        encoder.setComputePipelineState(self.pipeline);
        encoder.setArgumentTable(Some(&self.launcher.gpu.arguments));
        let size = |n: [u64; 3]| MTLSize {
            width: n[0] as usize,
            height: n[1] as usize,
            depth: n[2] as usize,
        };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            size(self.grid.instances),
            size(self.grid.lanes),
        );
    }
}
