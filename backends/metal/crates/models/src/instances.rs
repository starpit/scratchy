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
/// - at each rung of a step's tokens Metal's workload states, of one sequence of as many pages
///   as hold the checkpoint's positions (`max_position_embeddings`), where the row a step
///   samples takes its largest logit;
/// - at a step of one row that draws it from its distribution, and at one that draws it under
///   penalties. A row is drawn at a step of its own: only a sequence's last row is.
///
/// `instances!(each)` is `each! { C, Q, W, D }` once an instantiation. `instances!(ladders each)`
/// is `each! { C, Q, D; W..; W; W }` once a checkpoint, quant and chip: the point of every
/// rung, ascending, then the point that draws and the one that draws under penalties. What
/// serves a model steps it at each of them.
#[macro_export]
macro_rules! instances {
    ($each:ident) => {
        $crate::instances! { @checkpoints [each $each] }
    };
    (ladders $each:ident) => {
        $crate::instances! { @checkpoints [ladder $each] }
    };
    (@pages $checkpoint:ty) => {
        <$checkpoint as $crate::scratchy_models::llama::Checkpoint>::MAX_POSITION_EMBEDDINGS
            .div_ceil(
                <$crate::scratchy_target_metal_kernels::Step<1, 1, 1, 0, 0>
                    as $crate::scratchy_target_metal_kernels::Workload>::PAGE_ROWS,
            )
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
                $crate::scratchy_target_metal_kernels::Step<$tokens, 1, { $crate::instances!(@pages $checkpoint) }, 0, 0>,
                $chip
            }
        )*
        $each! {
            $checkpoint,
            $quant,
            $crate::scratchy_target_metal_kernels::Step<1, 1, { $crate::instances!(@pages $checkpoint) }, 1, 0>,
            $chip
        }
        $each! {
            $checkpoint,
            $quant,
            $crate::scratchy_target_metal_kernels::Step<1, 1, { $crate::instances!(@pages $checkpoint) }, 1, 1>,
            $chip
        }
    };
    (@chip [ladder $each:ident] $checkpoint:ty; $quant:ty; $chip:ty; $($tokens:literal)*) => {
        $each! {
            $checkpoint,
            $quant,
            $chip;
            $($crate::scratchy_target_metal_kernels::Step<$tokens, 1, { $crate::instances!(@pages $checkpoint) }, 0, 0>),*;
            $crate::scratchy_target_metal_kernels::Step<1, 1, { $crate::instances!(@pages $checkpoint) }, 1, 0>;
            $crate::scratchy_target_metal_kernels::Step<1, 1, { $crate::instances!(@pages $checkpoint) }, 1, 1>
        }
    };
}
