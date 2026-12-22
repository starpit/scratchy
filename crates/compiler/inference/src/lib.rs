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

/// One inference at one checkpoint, quant, point of the workload and device: a forward, then an
/// output on the values it returns. `infer!` emits a type implementing this per composition.
pub trait Inference {
    /// The four it is at.
    type Checkpoint;
    type Quant;
    type Point;
    type Device;

    /// The size of its one region: the forward's values, and the output's among those of them
    /// that are dead by then.
    const REGION: state::Bytes;

    /// Its forward's weights, loaded into the one buffer `B` a target holds them in.
    type Weights<B>: weights::Loaded<Buffer = B>;

    /// The size of that buffer.
    const WEIGHTS: state::Bytes;

    /// Load a checkpoint: the forward's generated loader, the one door its tensors come
    /// through.
    fn load<S, P>(
        source: &S,
        place: P,
    ) -> Result<Self::Weights<P::Buffer>, weights::Refused<P::Failed>>
    where
        S: weights::Source,
        P: weights::Place<S::From>;

    /// Launch a step: the forward's kernels in order, then the output's.
    fn step<L: kernel::Launch>(launcher: &mut L);

    /// Tell `hold` of every buffer the target holds its kinds in, in the order of their
    /// [`state::Slot`]s: what a pool is built from.
    fn held<H: state::Hold>(hold: &mut H);

    /// The kernel of every launch of a step, in order: what a build compiles for it.
    fn keys(each: impl FnMut(kernel::Key)) {
        Self::step(&mut kernel::Keys::new(each));
    }
}
