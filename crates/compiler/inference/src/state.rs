// SPDX-License-Identifier: Apache-2.0
//! What a `state!` declaration says about a state, as types.

use crate::Layers;

/// A state's type: what `state!` emits one of per kind of state. A forward takes and returns its
/// states; the pool is sized from these tables, and the scheduler reads their retention and
/// rollback.
pub trait State {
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
    /// Its parts, in the declaration's order.
    const PARTS: &'static [Part];
}

/// One part of a state: one row's shape for [`Rows`], the whole value's for [`Fixed`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Part {
    pub shape: &'static [crate::Extent],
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
