// SPDX-License-Identifier: Apache-2.0
//! What a `kernel!` declaration says about one use of a kernel, as consts.

/// A value a kernel reads or writes: its element and its extents.
pub trait Value {
    /// What one element is stored as.
    type Elem;
    const ROWS: crate::Extent;
    const COLS: crate::Extent;
}

/// A scalar a kernel takes compiled in, such as a norm's epsilon.
pub trait Scalar {
    const VALUE: f64;
}

/// One kernel at one use: `kernel!` emits a type implementing this per declaration, generic over
/// the types of the values it claims. Every item is a const of those types.
pub trait Kernel {
    /// The kernel to compile: its shader, its symbol and its constants.
    const KEY: Key;
    /// The threadgroups it runs and the threads of each.
    const GRID: Grid;
    /// Each buffer's role, in the order the kernel binds them.
    const ROLES: &'static [Role];
}

/// What identifies one compiled kernel: the shader library, the kernel's symbol in it, and the
/// constants compiled in. The symbol is the one string an external API takes: the Metal function
/// a pipeline is built from.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Key {
    pub library: &'static str,
    pub symbol: &'static str,
    pub constants: &'static [Constant],
}

/// One constant compiled into a kernel, at its slot.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Constant {
    pub slot: u32,
    pub value: Compiled,
}

/// A compiled-in constant's value.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Compiled {
    Uint(u64),
    Float(f64),
    Bool(bool),
}

/// A launch's grid.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Grid {
    pub groups: [u64; 3],
    pub threads: [u64; 3],
}

/// What a kernel does with a buffer it binds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    /// It reads the value.
    Read,
    /// It writes the value.
    Write,
}

/// The smaller of two counts.
pub const fn min(a: u64, b: u64) -> u64 {
    if a < b { a } else { b }
}

/// The larger of two counts.
pub const fn max(a: u64, b: u64) -> u64 {
    if a > b { a } else { b }
}

/// `n` rounded up to a multiple of `to`.
pub const fn round_up(n: u64, to: u64) -> u64 {
    n.div_ceil(to) * to
}
