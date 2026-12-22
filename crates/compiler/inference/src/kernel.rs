// SPDX-License-Identifier: Apache-2.0
//! What a `kernel!` declaration says about one use of a kernel, as consts.

/// What an element is stored as.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    F16,
    Bf16,
    F32,
    U32,
    I32,
    I8,
    U8,
}

impl Format {
    /// The size of one element.
    pub const fn bytes(self) -> u64 {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::F16 | Self::Bf16 => 2,
            Self::F32 | Self::U32 | Self::I32 => 4,
        }
    }
}

/// An element a value holds. A kernel's symbol is picked by its operands' formats.
pub trait Element {
    const FORMAT: Format;
}

impl Element for half::f16 {
    const FORMAT: Format = Format::F16;
}
impl Element for half::bf16 {
    const FORMAT: Format = Format::Bf16;
}
impl Element for f32 {
    const FORMAT: Format = Format::F32;
}
impl Element for u32 {
    const FORMAT: Format = Format::U32;
}
impl Element for i32 {
    const FORMAT: Format = Format::I32;
}
impl Element for i8 {
    const FORMAT: Format = Format::I8;
}
impl Element for u8 {
    const FORMAT: Format = Format::U8;
}

/// A value a kernel reads or writes: its element and its extents.
pub trait Value {
    /// What one element is stored as.
    type Elem: Element;
    const ROWS: crate::Extent;
    const COLS: crate::Extent;
}

/// The size of a value: its elements, each at its format's size.
pub const fn bytes<V: Value>() -> crate::state::Bytes {
    crate::state::Bytes::new(V::ROWS.get() * V::COLS.get() * <V::Elem as Element>::FORMAT.bytes())
}

/// Whether two values have the same extents and the same element.
pub const fn same<A: Value, B: Value>() -> bool {
    A::ROWS.get() == B::ROWS.get()
        && A::COLS.get() == B::COLS.get()
        && <A::Elem as Element>::FORMAT as u8 == <B::Elem as Element>::FORMAT as u8
}

/// A scalar a kernel takes compiled in, such as a norm's epsilon.
pub trait Scalar {
    const VALUE: f64;
}

/// One kernel at one use: `kernel!` emits a type implementing this per declaration, generic over
/// the types of the values it claims. Every item is a const of those types.
pub trait Kernel {
    /// The kernel to compile: its library, its symbol and its constants.
    const KEY: Key;
    /// The instances of it a launch runs, and the lanes of each.
    const GRID: Grid;
    /// Whether the kernel claims this use: it states a symbol for the operands' elements, in
    /// every launch, and the use meets its `requires`. Where two kernels claim the same
    /// subtree, the one that claims the use runs.
    const REQUIRES: bool;
    /// Each buffer, in the order the kernel binds them: the operand it holds and its role.
    /// Coloring places every value from these.
    const BINDINGS: &'static [Binding];
    /// Each buffer of a state it binds.
    const STORES: &'static [StoreBinding];
}

/// One buffer of a state a kernel binds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StoreBinding {
    /// The name the kernel's signature gives the buffer.
    pub name: &'static str,
    /// The place the kernel's signature gives it.
    pub index: u32,
    /// Which operand the state is: its place among the kernel's type parameters.
    pub operand: usize,
    /// Which of the state's buffers.
    pub at: crate::state::At,
    pub role: Role,
}

/// What launches kernels on a target. `kernel!`'s function begins each launch with the use, a
/// type whose every fact is a const, binds each buffer of the kernel's signature where its
/// operand lies, and runs it.
pub trait Launch {
    /// A launch being bound.
    type Bind<'l>: Bind
    where
        Self: 'l;

    /// Begin a launch of `K`.
    fn launch<K: Kernel>(&mut self) -> Self::Bind<'_>;

    /// Every launch so far is done before any after it: a launch reads what the launches
    /// before a fence wrote. The launches between two fences touch nothing of one another's,
    /// so a target is free to run them together.
    fn fence(&mut self);
}

/// A launch being bound: each buffer where its operand lies, then it runs.
pub trait Bind {
    /// A value of the forward: `at` of the instantiation's region.
    fn value(&mut self, index: Index, at: crate::state::Bytes);

    /// A weight: `at` of the forward's weights.
    fn weight(&mut self, index: Index, at: crate::state::Bytes);

    /// A layer's buffer of a state.
    fn store<S: crate::state::Stored>(&mut self, index: Index, layer: crate::Layer);

    /// Run it.
    fn run(self);
}

/// A launcher that runs nothing: it hands `each` the kernel of every launch, in order. What an
/// instantiation compiles is read this way, from the function that launches it.
pub struct Keys<F>(F);

impl<F: FnMut(Key)> Keys<F> {
    pub fn new(each: F) -> Self {
        Self(each)
    }
}

impl<F: FnMut(Key)> Launch for Keys<F> {
    type Bind<'l>
        = Unbound
    where
        Self: 'l;

    fn launch<K: Kernel>(&mut self) -> Unbound {
        (self.0)(K::KEY);
        Unbound
    }

    fn fence(&mut self) {}
}

/// A launch [`Keys`] begins: it binds nothing and runs nothing.
pub struct Unbound;

impl Bind for Unbound {
    fn value(&mut self, _: Index, _: crate::state::Bytes) {}

    fn weight(&mut self, _: Index, _: crate::state::Bytes) {}

    fn store<S: crate::state::Stored>(&mut self, _: Index, _: crate::Layer) {}

    fn run(self) {}
}

/// The place a kernel's signature gives a buffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Index(u32);

impl Index {
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

/// What a kernel binds a buffer to that lies in the forward's region or its weights: its type
/// says where.
pub trait Operand {
    /// Which of it a launch reads: a weight's layer; nothing, for a value.
    type Of: Copy;

    /// Bind it as buffer `index` of a launch.
    fn bind<B: Bind>(binds: &mut B, index: Index, of: Self::Of);
}

/// A value that lies in an inference's region: where. Each offset is a const of the
/// instantiation, so a launch binds it as a literal.
pub trait Placed: Value {
    const AT: crate::state::Bytes;
}

/// One buffer a kernel binds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Binding {
    /// The name the kernel's signature gives the buffer.
    pub name: &'static str,
    /// The place the kernel's signature gives it.
    pub index: u32,
    /// Which operand it holds: its place among the kernel's type parameters.
    pub operand: usize,
    pub role: Role,
}

/// What identifies one compiled kernel: the library it is in (a source file of its target's
/// kernels), its symbol there, and the constants compiled in. The library, the symbol and the
/// names of the constants and the buffers are the strings the target's own compiler takes: the
/// source it compiles and the function it builds from it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Key {
    pub library: &'static str,
    pub symbol: &'static str,
    /// The constants this use sets, in the declaration's order.
    pub constants: &'static [Constant],
    /// The constants of the kernel's source this kernel leaves unset.
    pub unset: &'static [Unset],
}

impl Key {
    /// Whether the two name the same compiled kernel: the same symbol of the same library, with
    /// the same constants set to the same values and the same ones left unset. A const fn: a
    /// launch finds its kernel among a build's at compile time.
    pub const fn same(&self, other: &Key) -> bool {
        if !same_text(self.library, other.library)
            || !same_text(self.symbol, other.symbol)
            || self.constants.len() != other.constants.len()
            || self.unset.len() != other.unset.len()
        {
            return false;
        }
        let mut at = 0;
        while at < self.constants.len() {
            let (ours, theirs) = (&self.constants[at], &other.constants[at]);
            if !same_text(ours.name, theirs.name) || !ours.value.same(theirs.value) {
                return false;
            }
            at += 1;
        }
        let mut at = 0;
        while at < self.unset.len() {
            let (ours, theirs) = (&self.unset[at], &other.unset[at]);
            if !same_text(ours.name, theirs.name) || ours.kind as u8 != theirs.kind as u8 {
                return false;
            }
            at += 1;
        }
        true
    }
}

/// Whether two names are the same text.
const fn same_text(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut at = 0;
    while at < a.len() {
        if a[at] != b[at] {
            return false;
        }
        at += 1;
    }
    true
}

/// One constant compiled into a kernel, under the name its source reads it by.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Constant {
    pub name: &'static str,
    pub value: Compiled,
}

/// A constant of the kernel's source that this kernel leaves unset: the source reads it as its
/// type's zero, and its `<name>_SET` as false.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Unset {
    pub name: &'static str,
    pub kind: Kind,
}

/// What a constant is read as.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Uint,
    Int,
    Float,
    Bool,
}

/// A compiled-in constant's value.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Compiled {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
}

impl Compiled {
    /// Whether the two compile to the same literal: the same kind, and a float the same bits.
    pub const fn same(self, other: Compiled) -> bool {
        match (self, other) {
            (Self::Uint(a), Self::Uint(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => a.to_bits() == b.to_bits(),
            (Self::Bool(a), Self::Bool(b)) => a == b,
            _ => false,
        }
    }
}

/// A launch's grid: how many instances of the kernel run along each axis, and how many lanes
/// each instance runs. A kernel whose instance is one program states one lane.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Grid {
    pub instances: [u64; 3],
    pub lanes: [u64; 3],
}

/// What a kernel does with a buffer it binds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    /// It reads the value.
    Read,
    /// It reads the value from the buffer of the operand `of`, where it lies directly after it:
    /// the kernel reads the two as one.
    ReadAfter { of: usize },
    /// It writes the value, in a buffer of its own.
    Write,
    /// It writes the value in place: in the buffer of the operand `of`, which it overwrites.
    WriteInPlace { of: usize },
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

/// `n / by`, rounded up.
pub const fn div_ceil(n: u64, by: u64) -> u64 {
    n.div_ceil(by)
}

/// The smallest power of two that is at least `n`.
pub const fn next_power_of_two(n: u64) -> u64 {
    n.next_power_of_two()
}

/// `n`, no less than `low` and no more than `high`.
pub const fn clamp(n: u64, low: u64, high: u64) -> u64 {
    max(low, min(n, high))
}

/// One over the square root of `n`, in single precision: an attention's scale from its head's
/// width, as a kernel compiles it in.
pub const fn rsqrt(n: u64) -> f64 {
    assert!(n > 0, "no root of zero");
    // The root to 30 binary places, its last bit set where places were dropped, so the
    // conversion rounds it as the exact root would round.
    let wide = (n as u128) << 60;
    let root = wide.isqrt();
    let sticky = (root * root != wide) as u128;
    let root = (root | sticky) as f32 / (1u64 << 30) as f32;
    (1.0 / root) as f64
}

#[cfg(test)]
mod tests {
    use super::rsqrt;

    /// The const root is the single-precision one, at every head width a config states and
    /// between.
    #[test]
    fn rsqrt_is_the_single_precision_root() {
        for n in 1..=4096u64 {
            assert_eq!(rsqrt(n), f64::from(1.0 / (n as f32).sqrt()), "at {n}");
        }
        assert_eq!(rsqrt(64), 0.125);
    }
}
