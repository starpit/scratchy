// SPDX-License-Identifier: Apache-2.0
//! The build's instantiations of `Chat`, named once: the crate's build script lists their
//! kernels from them, and what loads a checkpoint matches over them.

/// `$each! { C, Q, W, D }` once an instantiation of `Chat` this build names:
/// - each `llama` checkpoint the build selects (`scratchy-models`' features);
/// - at each quant it selects (`scratchy-quantizations`' features), or dense where it selects
///   none;
/// - at each rung of a step's tokens Metal's workload states, of one sequence of 128 pages;
/// - on each generation of chip whose every such step has kernels that cover it, plain and
///   ultra: generation 17. A chip without the matrix unit has no kernel for the attention of a
///   step past 32 rows, so an instantiation at one does not build.
#[macro_export]
macro_rules! instances {
    ($each:ident) => {
        ::scratchy_models::llama::checkpoints! { $crate::instances! { @quants $each } }
    };
    (@quants $each:ident $checkpoint:ty) => {
        ::scratchy_quantizations::quants! { $crate::instances! { @rungs $each $checkpoint; } }
    };
    (@rungs $each:ident $checkpoint:ty; $quant:ty) => {
        ::scratchy_target_metal_kernels::tokens_rungs! {
            $crate::instances! { @chips $each $checkpoint; $quant; }
        }
    };
    (@chips $each:ident $checkpoint:ty; $quant:ty; $tokens:literal) => {
        $crate::instances! { @chip $each $checkpoint; $quant; $tokens; 17 }
    };
    (@chip $each:ident $checkpoint:ty; $quant:ty; $tokens:literal; $($generation:literal)*) => {
        $(
            $each! {
                $checkpoint,
                $quant,
                ::scratchy_target_metal_kernels::Step<$tokens, 1, 128>,
                ::scratchy_target_metal_kernels::AppleGpu<$generation, false>
            }
            $each! {
                $checkpoint,
                $quant,
                ::scratchy_target_metal_kernels::Step<$tokens, 1, 128>,
                ::scratchy_target_metal_kernels::AppleGpu<$generation, true>
            }
        )*
    };
}
