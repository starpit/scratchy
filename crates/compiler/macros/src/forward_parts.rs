// SPDX-License-Identifier: Apache-2.0
//! Every carrier's typed program as the parts a target's forward is assembled from: the build
//! script's [`typed_emit::Parts`](scratchy_forward_compiler_frontend::typed_emit::Parts) of each
//! carrier, as text. The shape check compiles the same body ([`crate::typed_shapes`]); a target
//! splices it into a model's module over its own ops, so one emission is the forward everywhere.

/// One carrier's parts, by its arch.
pub struct ArchForward {
    /// Its arch: the carrier's `def` name.
    pub arch: &'static str,
    /// Each weight field and its type, in field order.
    pub weights: &'static [(&'static str, &'static str)],
    /// Each weight field the program reads at a layer: one tensor per layer.
    pub layered: &'static [&'static str],
    /// Each weight field a GEMM reads: the weights a forward reads whole.
    pub gemms: &'static [&'static str],
    /// Each derived dim it names, and its type.
    pub aliases: &'static [(&'static str, &'static str)],
    /// Each config layer set a predicate names.
    pub sets: &'static [&'static str],
    /// The program, statement for statement, over `tr`, `w` and `inputs`.
    pub body: &'static str,
    /// The value the body ends on, an expression after it: the forward's result.
    pub result: Option<&'static str>,
    /// The forward's head over its final hidden states, before [`ArchForward::result`]: the
    /// statements after the one binding them, that local bound to `tr.hidden()` first.
    pub head: Option<&'static str>,
    /// Every value its ops compute, in the order the body computes them: what a target places.
    pub flow: &'static [FlowValue],
}

/// A value the body computes (`typed_emit::Value`): one result of call `call` (`tr.at::<call>()`),
/// a call's results in order. What a target reads of it is [`crate::place`]'s.
pub struct FlowValue {
    /// Its op.
    pub(crate) op: &'static str,
    /// Its call, numbered in the order the body computes: also when it computes.
    pub(crate) call: u32,
    /// The value (its place in the flow) each operand reads, where it reads one.
    pub(crate) operands: &'static [Option<usize>],
    /// Where the shape check's trace keys its shape.
    pub(crate) shape: Shaped,
    /// From when it lives (its call, or the start of the loop carrying it) to its last read.
    pub(crate) at: u32,
    pub(crate) last: u32,
    /// Where it lands: among the values a target places, or outside them.
    pub(crate) lands: Landing,
}

pub use scratchy_forward_compiler_frontend::typed_emit::Landing;

/// Where the trace keys a value's shape: local `l`'s, or statement `l`'s `n`th nested value's.
#[derive(Clone, Copy, Debug)]
pub enum Shaped {
    Local(u32),
    Nested(u32, u32),
}

include!(concat!(env!("OUT_DIR"), "/forward_parts.rs"));

/// The parts of the carrier whose arch is `arch`.
pub fn of(arch: &str) -> Option<&'static ArchForward> {
    FORWARDS.iter().find(|f| f.arch == arch)
}
