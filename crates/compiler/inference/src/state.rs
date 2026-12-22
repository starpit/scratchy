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
}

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
    /// How many layers each hold one.
    const LAYERS: Layers;
}

/// The buffers one target holds a kind in: what `state!` emits for a target's `stores of` that
/// kind. The pool is sized from this table.
pub trait Held {
    /// The buffers of each part, in this declaration's order.
    const PARTS: &'static [Part];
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
    /// What one element is stored as.
    type Elem;
    const STORE: Store;
    /// Which of its state's buffers it is.
    const AT: At;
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
