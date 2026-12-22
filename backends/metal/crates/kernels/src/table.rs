// SPDX-License-Identifier: Apache-2.0
//! A build's kernels as its binary holds them: the const table its build script writes
//! ([`crate::bake::write`]) from each key its instances launch to the metallib that holds the
//! kernel. A launch finds its kernel in the table in a const, so an instance whose kernel the
//! build did not compile fails const evaluation: a build error.

use scratchy_inference::kernel::{Kernel, Key};
use scratchy_inference::state::Bytes;

/// The kernels one build compiled. Its build script writes the type that implements this.
pub trait Table {
    const KERNELS: &'static [Embedded];
}

/// One compiled kernel: its key, the metallib that holds it and its name there.
pub struct Embedded {
    pub key: Key,
    pub metallib: &'static Metallib,
    pub entry: &'static str,
}

/// A metallib as the binary holds it: its zstd frame against the build's one dictionary.
pub struct Metallib {
    pub frame: &'static [u8],
    pub dictionary: &'static [u8],
    /// Its size once decompressed.
    pub len: Bytes,
}

/// Which of a table's kernels: its place in [`Table::KERNELS`]. The table's length is no kernel:
/// the place of a launch that never runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Slot(usize);

impl Slot {
    /// This kernel's among what a launcher holds one of per kernel of the table, in the table's
    /// order: its [`Embedded`], or the pipeline built from it.
    pub const fn of<X>(self, each: &[X]) -> &X {
        &each[self.0]
    }
}

/// Where `K`'s kernel is in `T`. Evaluated in a const, it fails the build for a launch whose
/// kernel the build did not compile.
///
/// A forward calls each alternative of a use under its `REQUIRES`, a const, and rustc
/// instantiates them all. The ones that do not claim the use never launch, and the build
/// compiled nothing for them: theirs is the table's end.
pub const fn slot<T: Table, K: Kernel>() -> Slot {
    if !K::REQUIRES {
        return Slot(T::KERNELS.len());
    }
    let mut at = 0;
    while at < T::KERNELS.len() {
        if T::KERNELS[at].key.same(&K::KEY) {
            return Slot(at);
        }
        at += 1;
    }
    panic!("the build compiled no kernel for this launch: its instance is not one the build lists")
}
