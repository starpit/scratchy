// SPDX-License-Identifier: Apache-2.0
//! What a `state!` declaration says about a state, as types.

use crate::Layers;

/// What a forward takes beside its weights, as `state!` emits it: a state, or a value the host
/// writes each step. Its parts, by shape. It says nothing of the buffers that hold them: those
/// are each target's own ([`Held`]).
pub trait Parts {
    /// Each part's shape, in the declaration's order: one row's for [`Rows`], the whole value's
    /// for [`Fixed`] and for a step's value.
    const PARTS: &'static [&'static [crate::Extent]];
    /// How many layers each hold one. A step's value is held once.
    const LAYERS: Layers;
    /// The most rows of it that are held: for a state, every sequence's of a step (a paged
    /// one's pages times a page's rows, a windowed one's window, one for a [`Fixed`] one's
    /// value). One for a step's value, held whole.
    const ROWS: crate::Extent;

    /// Tell `hold` of the buffer `S` of this kind, one a kernel binds as it lies: a state's is
    /// held from step to step, a step's value is the host's to write before each step.
    fn hold<S: Stored<Of = Self>, H: Hold>(hold: &mut H);
}

/// A value the host writes each step: what `state!` emits for a `Step`.
pub trait Step: Parts {}

/// A state's type: what `state!` emits one of per kind of state. A forward takes and returns its
/// states, and the scheduler reads their retention and rollback.
pub trait State: Parts {
    /// Whether it grows by rows or is one fixed value per sequence.
    type Kind: Kind;
    /// How its elements are stored.
    type Storage: Storage;
    /// Which of its rows a sequence keeps.
    type Retention: Retention;
    /// How a sequence goes back to an earlier point.
    type Rollback: Rollback;
}

/// The buffers one target holds a kind in: what `state!` emits for a target's `stores of` that
/// kind. The pool is sized from this table.
pub trait Held {
    /// The buffers of each part, in this declaration's order.
    const PARTS: &'static [Part];

    /// Tell `hold` of each buffer, in the order of their [`Slot`]s.
    fn each<H: Hold>(hold: &mut H);
}

/// What holds an inference's buffers: a target's pool, told of each buffer once
/// ([`crate::Inference::held`]), as the type its kernels bind it by and with the `rows` it
/// holds ([`Parts::ROWS`]).
pub trait Hold {
    /// A buffer a kernel binds as it lies.
    fn whole<S: Stored>(&mut self, rows: crate::Extent);

    /// A buffer of a step's value: the host writes it before a step and the step's kernels
    /// bind it as it lies, so each step in flight has its own.
    fn written<S: Stored>(&mut self, rows: crate::Extent)
    where
        S::Of: Step;

    /// A buffer a kernel binds as the table of its chunks' addresses, `chunk` rows to each.
    fn chunks<S: Stored>(&mut self, rows: crate::Extent, chunk: crate::Extent);
}

/// Which of an inference's buffers: a buffer's place among those of every kind the inference
/// weaves. A kind's are together, in the weave's order of kinds: part by part, a part's kept
/// ones and then its scratch ones.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Slot(usize);

impl Slot {
    /// The first buffer of the first kind an inference weaves.
    pub const FIRST: Self = Self(0);

    /// Past the buffers of a kind that start here: where the next kind's start.
    pub const fn past(self, kind: &[Part]) -> Self {
        let (mut slot, mut part) = (self.0, 0);
        while part < kind.len() {
            slot += kind[part].kept.len() + kind[part].scratch.len();
            part += 1;
        }
        Self(slot)
    }

    /// The buffer `at` of a kind whose buffers start here.
    pub const fn at(self, kind: &[Part], at: At) -> Self {
        let before = Self(self.0).past(kind.split_at(at.part).0);
        Self(match at.life {
            Life::Kept => before.0 + at.store,
            Life::Scratch => before.0 + kind[at.part].kept.len() + at.store,
        })
    }

    /// This buffer's among what a pool holds one of per buffer of the inference, in their
    /// order.
    pub const fn of<X>(self, each: &[X]) -> &X {
        &each[self.0]
    }
}

/// The buffers one part is held in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Part {
    /// The buffers that keep it from one step to the next, each layer its own: what the pool is
    /// sized from.
    pub kept: &'static [Store],
    /// The buffers that hold it within one layer of one step, written and read by that layer's
    /// kernels and free to the next layer: coloring places these with the forward's values.
    pub scratch: &'static [Store],
}

/// One buffer of a part: what it holds of one row for [`Rows`], of the whole value for
/// [`Fixed`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Store {
    pub shape: &'static [crate::Extent],
    /// The size of one element.
    pub elem: Bytes,
}

/// A size in bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Bytes(u64);

impl Bytes {
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// The size of one `T`.
    pub const fn of<T>() -> Self {
        Self(core::mem::size_of::<T>() as u64)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

/// One buffer of a part, as a type: `state!` emits one per buffer a target states, and a kernel
/// that binds the buffer names it.
pub trait Stored {
    /// The kind it holds a part of.
    type Of: Parts;
    /// What one element is stored as.
    type Elem;
    const STORE: Store;
    /// Which of its state's buffers it is.
    const AT: At;
    /// Which of its inference's buffers it is.
    const SLOT: Slot;
    /// How many of it are held: one a layer of its kind where it is kept from step to step,
    /// and one that the layers share where it holds its part within a layer.
    const LAYERS: Layers;
}

/// Which buffer of a kind: its part's place in [`Held::PARTS`], and its own among that part's
/// [`Part::kept`] or [`Part::scratch`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct At {
    pub part: usize,
    pub life: Life,
    pub store: usize,
}

/// How long a buffer holds its part.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Life {
    /// From one step to the next: [`Part::kept`].
    Kept,
    /// Within one layer of one step: [`Part::scratch`].
    Scratch,
}

/// [`State::Kind`]: [`Rows`] or [`Fixed`].
pub trait Kind: sealed::Sealed {}
/// A state a step appends rows to, one per token.
pub struct Rows;
/// A state of one fixed shape per sequence, which a step rewrites.
pub struct Fixed;
impl Kind for Rows {}
impl Kind for Fixed {}

/// [`State::Storage`].
pub trait Storage: sealed::Sealed {}
/// The narrowest element the target's kernels read this state in.
pub struct Narrowest;
impl Storage for Narrowest {}

/// [`State::Retention`].
pub trait Retention: sealed::Sealed {}
/// Every row stays.
pub struct All;
/// Only the last `W` rows stay: a windowed state.
pub struct Last<W>(core::marker::PhantomData<W>);
/// The one value of a [`Fixed`] state stays, rewritten by each step.
pub struct Whole;
impl Retention for All {}
impl<W: Window> Retention for Last<W> {}
impl Retention for Whole {}

/// How many rows a [`Last`] state keeps.
pub trait Window {
    const ROWS: crate::Extent;
}

/// [`State::Rollback`].
pub trait Rollback: sealed::Sealed {}
/// Going back drops the rows past the point.
pub struct Truncate;
/// Going back restores one of the `N` checkpoints a sequence keeps of its value.
pub struct Checkpoints<N>(core::marker::PhantomData<N>);
impl Rollback for Truncate {}
impl<N: Count> Rollback for Checkpoints<N> {}

/// How many checkpoints a [`Checkpoints`] state keeps for each sequence.
pub trait Count {
    const COUNT: u64;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Rows {}
    impl Sealed for super::Fixed {}
    impl Sealed for super::Narrowest {}
    impl Sealed for super::All {}
    impl<W: super::Window> Sealed for super::Last<W> {}
    impl Sealed for super::Whole {}
    impl Sealed for super::Truncate {}
    impl<N: super::Count> Sealed for super::Checkpoints<N> {}
}
