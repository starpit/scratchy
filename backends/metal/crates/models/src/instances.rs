// SPDX-License-Identifier: Apache-2.0
//! The build's instantiations of `Chat`, named once: the crate's build script lists their
//! kernels from them, and what loads a checkpoint matches over them.

/// The build's instantiations of `Chat`:
/// - each `llama` checkpoint the build selects (`scratchy-models`' features);
/// - at each quant it selects (`scratchy-quantizations`' features), or dense where it selects
///   none;
/// - on each generation of chip whose every step has kernels that cover it, plain and ultra:
///   generation 17. A chip without the matrix unit has no kernel for the attention of a step
///   past 32 rows, so an instantiation at one does not build;
/// - at each rung of a step's tokens Metal's workload states, of one sequence of 128 pages.
///
/// `instances!(each)` is `each! { C, Q, W, D }` once an instantiation. `instances!(ladders each)`
/// is `each! { C, Q, D; W.. }` once a checkpoint, quant and chip, with the point of every rung,
/// ascending: what serves a model steps it at each of them.
#[macro_export]
macro_rules! instances {
    ($each:ident) => {
        $crate::instances! { @checkpoints [each $each] }
    };
    (ladders $each:ident) => {
        $crate::instances! { @checkpoints [ladder $each] }
    };
    (@checkpoints $visit:tt) => {
        $crate::scratchy_models::llama::checkpoints! { $crate::instances! { @quants $visit } }
    };
    (@quants $visit:tt $checkpoint:ty) => {
        $crate::scratchy_quantizations::quants! { $crate::instances! { @rungs $visit $checkpoint; } }
    };
    (@rungs $visit:tt $checkpoint:ty; $quant:ty) => {
        $crate::scratchy_target_metal_kernels::tokens_rungs! {
            $crate::instances! { @chips $visit $checkpoint; $quant; }
        }
    };
    (@chips $visit:tt $checkpoint:ty; $quant:ty; $($tokens:literal)*) => {
        $crate::instances! {
            @chip $visit $checkpoint; $quant;
            $crate::scratchy_target_metal_kernels::AppleGpu<17, false>; $($tokens)*
        }
        $crate::instances! {
            @chip $visit $checkpoint; $quant;
            $crate::scratchy_target_metal_kernels::AppleGpu<17, true>; $($tokens)*
        }
    };
    (@chip [each $each:ident] $checkpoint:ty; $quant:ty; $chip:ty; $($tokens:literal)*) => {
        $(
            $each! {
                $checkpoint,
                $quant,
                $crate::scratchy_target_metal_kernels::Step<$tokens, 1, 128>,
                $chip
            }
        )*
    };
    (@chip [ladder $each:ident] $checkpoint:ty; $quant:ty; $chip:ty; $($tokens:literal)*) => {
        $each! {
            $checkpoint,
            $quant,
            $chip;
            $($crate::scratchy_target_metal_kernels::Step<$tokens, 1, 128>),*
        }
    };
}
