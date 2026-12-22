// SPDX-License-Identifier: Apache-2.0
//! The buffers of a build's inferences: the one region their values lie in, their weights,
//! and each buffer the target holds a kind in, found by its type's slot.
//!
//! A pool is built from the inferences it serves ([`Building`]): each tells it of its buffers
//! ([`Inference::held`]), and a buffer is as large as the largest any of them needs.

use objc2_metal::MTLBuffer;
use scratchy_inference::kernel::{Element, Placed};
use scratchy_inference::state::{Bytes, Hold, Parts, Stored};
use scratchy_inference::{Extent, Inference, Layer};

use crate::gpu::{Buffer, Failure, Gpu};

/// One slot's buffers.
struct Held {
    /// What a kernel binds at each layer of the kind: the layer's buffer, or the table of its
    /// chunks.
    bound: Vec<u64>,
    /// The buffers themselves: what the host writes, and what keeps `bound` alive.
    buffers: Vec<Buffer>,
    /// What each holds.
    bytes: u64,
}

/// A pool being built: told of the buffers of each inference it serves, it makes each as
/// large as the largest any of them needs.
pub struct Building<'g> {
    gpu: &'g Gpu,
    each: Vec<Held>,
    region: u64,
    /// Which buffer the inference being read tells of next.
    next: usize,
    failed: Result<(), Failure>,
}

impl Building<'_> {
    /// Hold `I`'s buffers too.
    pub fn holding<I: Inference>(mut self) -> Self {
        self.next = 0;
        self.region = self.region.max(I::REGION.get());
        I::held(&mut self);
        self
    }

    /// The pool: the buffers told of, a region and `weights` bytes of weights, all wired.
    pub fn finish(self, weights: Bytes) -> Result<Pool, Failure> {
        self.failed?;
        let region = self.gpu.buffer(Bytes::new(self.region))?;
        let weights = self.gpu.buffer(weights)?;
        let held = self.each.iter().flat_map(|held| &held.buffers);
        self.gpu.wire(held.chain([&region, &weights]), &region);
        Ok(Pool {
            region,
            weights,
            each: self.each,
        })
    }

    /// Make the buffers of the slot told of next, where it has none as large as `bytes`:
    /// `made` makes one layer's, and gives what a kernel binds of it.
    fn hold<S: Stored>(
        &mut self,
        bytes: u64,
        made: impl Fn(&Gpu, &mut Vec<Buffer>) -> Result<u64, Failure>,
    ) {
        let at = self.next;
        self.next += 1;
        if (self.each.get(at)).is_some_and(|held| held.bytes >= bytes) || self.failed.is_err() {
            return;
        }
        let mut buffers = Vec::new();
        let own: Result<Vec<u64>, Failure> = (0..S::LAYERS.get())
            .map(|_| made(self.gpu, &mut buffers))
            .collect();
        let own = match own {
            Ok(own) => own,
            Err(failure) => {
                self.failed = Err(failure);
                return;
            }
        };
        // Each layer of the kind binds its own, or the one they share.
        let bound = (0..<S::Of as Parts>::LAYERS.get() as usize)
            .map(|layer| own[layer % own.len()])
            .collect();
        let held = Held {
            bound,
            buffers,
            bytes,
        };
        // Every inference tells of its buffers in the order of their slots.
        match self.each.get_mut(at) {
            Some(smaller) => *smaller = held,
            None => self.each.push(held),
        }
    }
}

/// The bytes of one row of `S`.
fn row<S: Stored>() -> u64 {
    (S::STORE.shape.iter()).fold(S::STORE.elem.get(), |bytes, extent| bytes * extent.get())
}

impl Hold for Building<'_> {
    fn whole<S: Stored>(&mut self, rows: Extent) {
        let bytes = row::<S>() * rows.get();
        self.hold::<S>(bytes, |gpu, buffers| {
            let buffer = gpu.buffer(Bytes::new(bytes))?;
            let bound = buffer.gpuAddress();
            buffers.push(buffer);
            Ok(bound)
        });
    }

    fn chunks<S: Stored>(&mut self, rows: Extent, chunk: Extent) {
        let (bytes, chunk) = (row::<S>() * rows.get(), row::<S>() * chunk.get());
        self.hold::<S>(bytes, |gpu, buffers| {
            let rows = gpu.buffer(Bytes::new(bytes))?;
            let chunks = bytes.div_ceil(chunk);
            let table = gpu.buffer(Bytes::new(chunks * Bytes::of::<u64>().get()))?;
            let addresses: Vec<u64> = (0..chunks)
                .map(|at| rows.gpuAddress() + at * chunk)
                .collect();
            write(&table, &addresses);
            let bound = table.gpuAddress();
            buffers.extend([rows, table]);
            Ok(bound)
        });
    }
}

pub struct Pool {
    region: Buffer,
    weights: Buffer,
    each: Vec<Held>,
}

impl Pool {
    /// A pool on `gpu`, yet to be told what it holds.
    pub fn building(gpu: &Gpu) -> Building<'_> {
        Building {
            gpu,
            each: Vec::new(),
            region: 0,
            next: 0,
            failed: Ok(()),
        }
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
        S::SLOT.of(&self.each).bound[layer.get() as usize]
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
