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
    /// Each derived dim it names, and its type.
    pub aliases: &'static [(&'static str, &'static str)],
    /// Each config layer set a predicate names.
    pub sets: &'static [&'static str],
    /// The program, statement for statement, over `tr`, `w` and `inputs`.
    pub body: &'static str,
    /// The value the body ends on, an expression after it: the forward's result.
    pub result: Option<&'static str>,
}

include!(concat!(env!("OUT_DIR"), "/forward_parts.rs"));

/// The parts of the carrier whose arch is `arch`.
pub fn of(arch: &str) -> Option<&'static ArchForward> {
    FORWARDS.iter().find(|f| f.arch == arch)
}
