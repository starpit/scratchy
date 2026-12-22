// SPDX-License-Identifier: Apache-2.0
//! An inference's step on the GPU: its launches and its fences encoded as they are generated,
//! each launch bound through the one argument table and dispatched, then committed.
//!
//! A step is committed without waiting for it, and the one after it may be committed while
//! it runs ([`step_after`]): what the later one reads of the earlier one's return is copied
//! on the device.

use std::marker::PhantomData;

use objc2_metal::{
    MTL4ArgumentTable, MTL4CommandEncoder, MTL4ComputeCommandEncoder, MTL4VisibilityOptions,
    MTLBuffer, MTLSize, MTLStages,
};
use scratchy_inference::kernel::{Bind, Element, Grid, Index, Kernel, Launch, Placed};
use scratchy_inference::state::{Bytes, Step, Stored};
use scratchy_inference::weights::Loaded;
use scratchy_inference::{Extent, Inference, Layer};
use scratchy_target_metal_kernels::table::Table;

use crate::gpu::{Buffer, Committed, Encoder, Failure, Gpu, Turn};
use crate::pipelines::{Pipeline, Pipelines};
use crate::pool::Pool;

/// A row of what a step returned, fed to a row of the next step's value `S`: the step that
/// reads it is committed before the host has read what the one before it returned.
pub struct Fed<V, S> {
    from: u64,
    to: u64,
    of: PhantomData<fn() -> (V, S)>,
}

impl<V: Placed, S: Stored<Elem = V::Elem>> Fed<V, S> {
    /// Row `from` of `V` to row `to` of `S`: each a row the value has.
    pub fn row(from: Extent, to: Extent) -> Self {
        let rows = (S::STORE.shape.iter()).fold(1, |n, extent| n * extent.get());
        assert!(from.get() < V::ROWS.get() * V::COLS.get() && to.get() < rows);
        Self {
            from: from.get(),
            to: to.get(),
            of: PhantomData,
        }
    }
}

/// Launch a step of `I` in `turn`: every kernel of it, encoded in order and committed, with
/// what it returns as `V` copied out of the region to the turn's own buffer. The host has
/// written the step's values ([`Pool::written`]).
pub fn step<I: Inference, T: Table, V: Placed>(
    gpu: &mut Gpu,
    pipelines: &Pipelines<T>,
    pool: &Pool<I::Weights<Buffer>>,
    turn: Turn,
) -> Result<Committed, Failure> {
    run::<I, T, V>(gpu, pipelines, pool, turn, |_| ())
}

/// [`step`], after `last`: the rows `fed` are copied on the device from what `last` returned
/// as `U` to this step's value `S`, over whatever the host wrote there.
pub fn step_after<I, T, V, U, S>(
    gpu: &mut Gpu,
    pipelines: &Pipelines<T>,
    pool: &Pool<I::Weights<Buffer>>,
    turn: Turn,
    last: &Committed,
    fed: &[Fed<U, S>],
) -> Result<Committed, Failure>
where
    I: Inference,
    T: Table,
    V: Placed,
    U: Placed,
    S: Stored<Elem = U::Elem>,
    S::Of: Step,
{
    let elem = <U::Elem as Element>::FORMAT.bytes() as usize;
    let (from, to) = (pool.returned(last.turn()), pool.turned::<S>(&turn));
    run::<I, T, V>(gpu, pipelines, pool, turn, |encoder| {
        for row in fed {
            // SAFETY: both rows lie inside their buffers: each is a row its value has
            // (`Fed::row`), and a turn's buffers hold the whole value.
            unsafe {
                encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    from,
                    row.from as usize * elem,
                    to,
                    row.to as usize * elem,
                    elem,
                );
            }
        }
        if !fed.is_empty() {
            barrier(encoder, MTLStages::Blit, MTLStages::Dispatch);
        }
    })
}

/// A step's commands: what `first` encodes, the launches of `I`, and the copy of what it
/// returns.
fn run<I: Inference, T: Table, V: Placed>(
    gpu: &mut Gpu,
    pipelines: &Pipelines<T>,
    pool: &Pool<I::Weights<Buffer>>,
    turn: Turn,
    first: impl FnOnce(&Encoder),
) -> Result<Committed, Failure> {
    let encoder = gpu.begin(&turn)?;
    first(&encoder);
    let mut launcher = Launcher {
        gpu,
        encoder: &encoder,
        pipelines,
        pool,
        turn: &turn,
    };
    I::step(&mut launcher);
    barrier(&encoder, MTLStages::Dispatch, MTLStages::Blit);
    let bytes = V::ROWS.get() * V::COLS.get() * <V::Elem as Element>::FORMAT.bytes();
    // SAFETY: the value lies whole inside the region, where the inference placed it, and
    // the turn's buffer holds as much as any value a step returns.
    unsafe {
        encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
            pool.region(),
            V::AT.get() as usize,
            pool.returned(&turn),
            0,
            bytes as usize,
        );
    }
    Ok(gpu.commit(turn, encoder))
}

/// What is encoded after waits for what was encoded before, and sees what it wrote.
fn barrier(encoder: &Encoder, after: MTLStages, before: MTLStages) {
    encoder.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
        after,
        before,
        MTL4VisibilityOptions::Device,
    );
}

struct Launcher<'r, T, W> {
    gpu: &'r Gpu,
    encoder: &'r Encoder,
    pipelines: &'r Pipelines<T>,
    pool: &'r Pool<W>,
    turn: &'r Turn,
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
        barrier(self.encoder, MTLStages::Dispatch, MTLStages::Dispatch);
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
        self.set(index, self.launcher.pool.region().gpuAddress() + at.get());
    }

    fn weight(&mut self, index: Index, at: Bytes) {
        self.set(index, self.launcher.pool.weights() + at.get());
    }

    fn store<S: Stored>(&mut self, index: Index, layer: Layer) {
        let launcher = self.launcher;
        self.set(index, launcher.pool.bound::<S>(launcher.turn, layer));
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
