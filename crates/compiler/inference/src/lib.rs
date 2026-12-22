// SPDX-License-Identifier: Apache-2.0
//! The types the inference macros' output names. A proc-macro crate exports no types, so the
//! vocabulary its declarations are written in lives here.

pub mod color;
pub mod kernel;
pub mod state;
pub mod weights;

/// The length of one axis.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Extent(u64);

impl Extent {
    pub const fn new(n: u64) -> Self {
        Self(n)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

/// A count of layers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Layers(u64);

impl Layers {
    pub const fn new(n: u64) -> Self {
        Self(n)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Which layer of a forward, from its first.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Layer(u64);

impl Layer {
    pub const fn new(n: u64) -> Self {
        Self(n)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

/// The integer root of `n`, which a config states as a perfect square. A build error where it is
/// not one.
pub const fn exact_sqrt(n: u64) -> u64 {
    let root = n.isqrt();
    assert!(root * root == n, "not a perfect square");
    root
}
