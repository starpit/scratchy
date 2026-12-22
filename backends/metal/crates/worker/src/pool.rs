// SPDX-License-Identifier: Apache-2.0
//! The buffers of a build's inferences: the one region their values lie in, their weights,
//! and each buffer the target holds a kind in, found by its type's slot.
//!
//! A pool is sized from the inferences it serves ([`Sizes`]): each tells it of its buffers
//! ([`Inference::held`]), and a buffer is as large as the largest any of them needs.

use objc2_metal::MTLBuffer;
use scratchy_inference::kernel::{Element, Placed};
use scratchy_inference::state::{Bound, Bytes, Hold, Life, Parts, Per, Stored};
use scratchy_inference::{Inference, Layer};
use scratchy_target_metal_kernels::Workload;
use scratchy_target_metal_kernels::state::CHUNK_PAGES;

use crate::gpu::{Buffer, Failure, Gpu};

/// What one slot's buffers are sized from.
#[derive(Clone, Copy)]
struct Size {
    /// One row's bytes, and the rows a buffer holds.
    row: u64,
    rows: u64,
    /// The layers that each hold one.
    layers: u64,
    bound: Bound,
    /// The rows of one chunk of a buffer bound by its chunks.
    chunk_rows: u64,
}

/// What a pool is sized from: the largest each buffer is over the inferences it is told of.
#[derive(Default)]
pub struct Sizes {
    each: Vec<Size>,
    region: u64,
    /// Which buffer the inference being read tells of next, and the point it is at.
    next: usize,
    sequences: u64,
    page_rows: u64,
}

impl Sizes {
    /// Size the pool for `I` too.
    pub fn of<I>(mut self) -> Self
    where
        I: Inference,
        I::Point: Workload,
    {
        self.next = 0;
        self.sequences = <I::Point as Workload>::SEQUENCES;
        self.page_rows = <I::Point as Workload>::PAGE_ROWS;
        self.region = self.region.max(I::REGION.get());
        I::held(&mut self);
        self
    }
}

impl Hold for Sizes {
    fn store<S: Stored>(&mut self) {
        let row = (S::STORE.shape.iter()).fold(S::STORE.elem.get(), |n, extent| n * extent.get());
        let size = Size {
            row,
            rows: <S::Of as Parts>::ROWS.get()
                * match <S::Of as Parts>::PER {
                    Per::Sequence => self.sequences,
                    Per::Step => 1,
                },
            layers: match S::AT.life {
                Life::Kept => <S::Of as Parts>::LAYERS.get(),
                // A layer's scratch is free to the next layer: they share one.
                Life::Scratch => 1,
            },
            bound: S::STORE.bound,
            chunk_rows: CHUNK_PAGES * self.page_rows,
        };
        // Every inference tells of its buffers in the order of their slots.
        match self.each.get_mut(self.next) {
            Some(largest) => {
                largest.row = largest.row.max(size.row);
                largest.rows = largest.rows.max(size.rows);
            }
            None => self.each.push(size),
        }
        self.next += 1;
    }
}

/// One slot's buffers.
struct Held {
    /// What a kernel binds: each layer's buffer, or the table of the chunks of the one buffer.
    bound: Vec<u64>,
    /// The buffers themselves: what the host writes, and what keeps `bound` alive.
    buffers: Vec<Buffer>,
}

pub struct Pool {
    region: Buffer,
    weights: Buffer,
    each: Vec<Held>,
}

impl Pool {
    /// The buffers `sizes` asks for, a region and `weights` bytes of weights, all wired.
    pub fn new(gpu: &Gpu, sizes: &Sizes, weights: Bytes) -> Result<Self, Failure> {
        let region = gpu.buffer(Bytes::new(sizes.region))?;
        let weights = gpu.buffer(weights)?;
        let mut each = Vec::with_capacity(sizes.each.len());
        for size in &sizes.each {
            let bytes = Bytes::new(size.row * size.rows);
            each.push(match size.bound {
                Bound::Whole => {
                    let buffers = (0..size.layers)
                        .map(|_| gpu.buffer(bytes))
                        .collect::<Result<Vec<_>, _>>()?;
                    Held {
                        bound: buffers.iter().map(|buffer| buffer.gpuAddress()).collect(),
                        buffers,
                    }
                }
                Bound::Chunks => {
                    let chunk = size.row * size.chunk_rows;
                    let chunks = (size.row * size.rows).div_ceil(chunk);
                    let rows = gpu.buffer(bytes)?;
                    let table = gpu.buffer(Bytes::new(chunks * Bytes::of::<u64>().get()))?;
                    let addresses: Vec<u64> = (0..chunks)
                        .map(|at| rows.gpuAddress() + at * chunk)
                        .collect();
                    write(&table, &addresses);
                    Held {
                        bound: vec![table.gpuAddress()],
                        buffers: vec![rows, table],
                    }
                }
            });
        }
        gpu.wire(&region);
        Ok(Self {
            region,
            weights,
            each,
        })
    }

    /// Where the region starts, and the weights.
    pub(crate) fn region(&self) -> u64 {
        self.region.gpuAddress()
    }

    pub(crate) fn weights(&self) -> u64 {
        self.weights.gpuAddress()
    }

    /// What a kernel binds of `S` at `layer`.
    pub(crate) fn bound<S: Stored>(&self, layer: Layer) -> u64 {
        let held = S::SLOT.of(&self.each);
        match S::AT.life {
            Life::Kept => held.bound[layer.get() as usize],
            Life::Scratch => held.bound[0],
        }
    }

    /// Write a step's value: what the host states of the step before it is launched.
    pub fn write<S: Stored>(&self, values: &[S::Elem])
    where
        S::Elem: Copy,
    {
        write(&S::SLOT.of(&self.each).buffers[0], values);
    }

    /// The weights, for the loader to place each tensor's bytes in.
    pub fn weights_mut(&mut self) -> &mut [u8] {
        // SAFETY: the buffer is `length` bytes of shared memory, live as long as `self`, and
        // `&mut self` is the one borrow of it on the host.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.weights.contents().as_ptr().cast(),
                self.weights.length(),
            )
        }
    }

    /// A value of the region, read once the step that writes it has ended.
    pub fn read<V: Placed>(&self) -> &[V::Elem]
    where
        V::Elem: Copy,
    {
        let elements = (V::ROWS.get() * V::COLS.get()) as usize;
        let bytes = elements as u64 * <V::Elem as Element>::FORMAT.bytes();
        assert!(V::AT.get() + bytes <= self.region.length() as u64);
        // SAFETY: the value lies whole inside the region (asserted), which is shared memory
        // live as long as `self`; its place is aligned to its element by the region's layout.
        unsafe {
            std::slice::from_raw_parts(
                (self.region.contents().as_ptr().cast::<u8>())
                    .add(V::AT.get() as usize)
                    .cast(),
                elements,
            )
        }
    }
}

/// Copy `values` to the start of `buffer`.
fn write<E: Copy>(buffer: &Buffer, values: &[E]) {
    assert!(std::mem::size_of_val(values) <= buffer.length());
    // SAFETY: `values` fits the buffer (asserted), which is shared memory aligned for any
    // element; the two do not overlap.
    unsafe {
        std::ptr::copy_nonoverlapping(
            values.as_ptr(),
            buffer.contents().as_ptr().cast(),
            values.len(),
        );
    }
}
