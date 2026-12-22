// SPDX-License-Identifier: Apache-2.0
//! The buffers of a build's inferences: the one region their values lie in, their weights,
//! and each buffer the target holds a kind in, found by its type's slot.
//!
//! A pool is built from the inferences it serves ([`building`]): each tells it of its buffers
//! ([`Inference::held`]), and a buffer is as large as the largest any of them needs.
//!
//! Steps are encoded in the turns of a ring ([`Turn`]), and one may be committed while the one
//! before it runs. So what is a step's alone is held once a turn: the buffers the host writes
//! before it ([`Pool::written`]), and what it returns ([`Pool::read`]), which is copied out of
//! the region the next step reuses.

use objc2_metal::MTLBuffer;
use scratchy_inference::kernel::{Element, Placed};
use scratchy_inference::state::{Bytes, Hold, Parts, Step, Stored};
use scratchy_inference::weights::Loaded;
use scratchy_inference::{Extent, Inference, Layer};

use crate::gpu::{Buffer, Ended, Failure, Gpu, RING, Turn};

/// One slot's buffers.
struct Held {
    /// What a kernel binds at each layer of the kind, in each turn: the layer's buffer, or
    /// the table of its chunks. A step's value has a buffer a turn; anything else is the same
    /// in every turn.
    bound: [Vec<u64>; RING],
    /// The buffers themselves, which keep `bound` alive: a step's value's are its turns', in
    /// order.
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
    /// The most bytes a step returns.
    returned: u64,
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

    /// Hold what a step returns as `V` too: a turn's own copy of it.
    pub fn returning<V: Placed>(mut self) -> Self {
        self.returned = self.returned.max(bytes::<V>());
        self
    }

    /// The pool: the buffers told of, a region and the loaded `weights`, all wired.
    pub fn finish<L: Loaded<Buffer = Buffer>>(self, weights: L) -> Result<Pool<L>, Failure> {
        self.failed?;
        let region = self.gpu.buffer(Bytes::new(self.region))?;
        let returned = Bytes::new(self.returned);
        let returned = [
            self.gpu.buffer(returned)?,
            self.gpu.buffer(returned)?,
            self.gpu.buffer(returned)?,
        ];
        let held = self.each.iter().flat_map(|held| &held.buffers);
        let own = returned.iter().chain([&region, weights.buffer()]);
        self.gpu.wire(held.chain(own), &region);
        Ok(Pool {
            region,
            returned,
            weights,
            each: self.each,
        })
    }

    /// Make the buffers of the slot told of next, where it has none as large as `bytes`:
    /// `made` makes one layer's, and gives what a kernel binds of it in each turn.
    fn hold<S: Stored>(
        &mut self,
        bytes: u64,
        made: impl Fn(&Gpu, &mut Vec<Buffer>) -> Result<[u64; RING], Failure>,
    ) {
        let at = self.next;
        self.next += 1;
        if (self.each.get(at)).is_some_and(|held| held.bytes >= bytes) || self.failed.is_err() {
            return;
        }
        let mut buffers = Vec::new();
        let own: Result<Vec<[u64; RING]>, Failure> = (0..S::LAYERS.get())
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
        let bound = std::array::from_fn(|turn| {
            (0..<S::Of as Parts>::LAYERS.get() as usize)
                .map(|layer| own[layer % own.len()][turn])
                .collect()
        });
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
            Ok([bound; RING])
        });
    }

    fn written<S: Stored>(&mut self, rows: Extent)
    where
        S::Of: Step,
    {
        let bytes = row::<S>() * rows.get();
        self.hold::<S>(bytes, |gpu, buffers| {
            let turns = [
                gpu.buffer(Bytes::new(bytes))?,
                gpu.buffer(Bytes::new(bytes))?,
                gpu.buffer(Bytes::new(bytes))?,
            ];
            let bound = std::array::from_fn(|turn| turns[turn].gpuAddress());
            buffers.extend(turns);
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
            Ok([bound; RING])
        });
    }
}

/// The buffers of a build's inferences, and their weights `L`.
pub struct Pool<L> {
    region: Buffer,
    /// What a step returns, a turn's own.
    returned: [Buffer; RING],
    weights: L,
    each: Vec<Held>,
}

/// The bytes of the value `V`.
fn bytes<V: Placed>() -> u64 {
    V::ROWS.get() * V::COLS.get() * <V::Elem as Element>::FORMAT.bytes()
}

/// A pool on `gpu`, yet to be told what it holds.
pub fn building(gpu: &Gpu) -> Building<'_> {
    Building {
        gpu,
        each: Vec::new(),
        region: 0,
        returned: 0,
        next: 0,
        failed: Ok(()),
    }
}

impl<L: Loaded<Buffer = Buffer>> Pool<L> {
    /// The region, and where the weights start.
    pub(crate) fn region(&self) -> &Buffer {
        &self.region
    }

    pub(crate) fn weights(&self) -> u64 {
        self.weights.buffer().gpuAddress()
    }

    /// What a kernel binds of `S` at `layer`, in a step of `turn`.
    pub(crate) fn bound<S: Stored>(&self, turn: &Turn, layer: Layer) -> u64 {
        turn.of(&S::SLOT.of(&self.each).bound)[layer.get() as usize]
    }

    /// The buffer of the step's value `S` in `turn`.
    pub(crate) fn turned<S: Stored>(&self, turn: &Turn) -> &Buffer
    where
        S::Of: Step,
    {
        turn.of(&S::SLOT.of(&self.each).buffers)
    }

    /// What a step of `turn` returns.
    pub(crate) fn returned(&self, turn: &Turn) -> &Buffer {
        turn.of(&self.returned)
    }

    /// The step's value `S` in `turn`, for the host to write before the step is launched: the
    /// kernels read it where it is written.
    pub fn written<S: Stored>(&mut self, turn: &Turn) -> &mut [S::Elem]
    where
        S::Of: Step,
        S::Elem: Copy,
    {
        let buffer = self.turned::<S>(turn);
        let elements = (S::STORE.shape.iter()).fold(1, |n, extent| n * extent.get() as usize);
        assert!(elements * size_of::<S::Elem>() <= buffer.length());
        // SAFETY: the value lies whole inside the buffer (asserted), shared memory aligned
        // for any element and live as long as `self`; no step in flight reads this turn's
        // (`Turn`), and `&mut self` is the one borrow of it on the host.
        unsafe { std::slice::from_raw_parts_mut(buffer.contents().as_ptr().cast(), elements) }
    }

    /// What a step returned as `V`.
    pub fn read<V: Placed>(&self, step: &Ended<'_>) -> &[V::Elem]
    where
        V::Elem: Copy,
    {
        let buffer = self.returned(step.turn());
        let elements = (V::ROWS.get() * V::COLS.get()) as usize;
        assert!(bytes::<V>() <= buffer.length() as u64);
        // SAFETY: the value lies whole inside the buffer (asserted), shared memory aligned
        // for any element and live as long as `self`; the step that wrote it has ended.
        unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr().cast(), elements) }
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
