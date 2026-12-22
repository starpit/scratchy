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
impl Retention for All {}

/// [`State::Rollback`].
pub trait Rollback: sealed::Sealed {}
/// Going back drops the rows past the point.
pub struct Truncate;
impl Rollback for Truncate {}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Rows {}
    impl Sealed for super::Fixed {}
    impl Sealed for super::Narrowest {}
    impl Sealed for super::All {}
    impl Sealed for super::Truncate {}
}
