// SPDX-License-Identifier: Apache-2.0
//! The build's instantiations of `Chat` and `ChatScored`, named once: the crate's build script
//! lists their kernels from them, and what loads a checkpoint matches over them.

/// The build's instantiations of `Chat`:
/// - each `llama` checkpoint the build selects (`scratchy-models`' features);
/// - at each quant it selects (`scratchy-quantizations`' features), or dense where it selects
///   none;
/// - on each generation of chip whose every step has kernels that cover it, plain and ultra:
///   generation 17. A chip without the matrix unit has no kernel for the attention of a step
///   past 32 rows, so an instantiation at one does not build;
/// - at each rung of the rows a step runs that Metal's workload states, at the rung of a
///   step's tokens it lies in, of one sequence of as many pages as hold the checkpoint's
///   positions (`max_position_embeddings`), where the row a step samples takes its largest
///   logit;
/// - at each rung of the rows of its sequence such a step reaches that the workload states
///   for it and that is short of the rows a sequence may hold, and at those;
/// - at a step of one row that draws it from its distribution, and at one that draws it under
///   penalties. A row is drawn at a step of its own: only a sequence's last row is.
///
/// And those of `ChatScored`, which scores the row it samples, for the row a request that asks
/// for logprobs emits: at a step of one row that takes its largest logit, at one that draws
/// it, and at one that draws it under penalties.
///
/// `instances!(each)` is `each! { I, C, Q, W, D }` once an instantiation, `I` the inference by
/// its name, which what visits them has in scope: a point at a rung of the rows reached that
/// is no fewer than a sequence may hold is the point at those, so `each!` meets it again.
/// `instances!(ladders each)` is `each! { C, Q, D; (W, B)..; W; W }` once a checkpoint, quant
/// and chip: the point of every rung, ascending, each with whether it is a point of its own
/// (a rung of the rows reached short of those a sequence may hold, or those), then the point
/// that draws and the one that draws under penalties. What serves a model steps it at each
/// point of its own, and steps `ChatScored` at the narrowest and at those two.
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
                <$crate::scratchy_target_metal_kernels::Step<1, 1, 1, 1, 1, 0, 0>
                    as $crate::scratchy_target_metal_kernels::Workload>::PAGE_ROWS,
            )
    };
    // The rows a sequence of the checkpoint may hold: every row there is to reach.
    (@rows $checkpoint:ty) => {
        $crate::instances!(@pages $checkpoint)
            * <$crate::scratchy_target_metal_kernels::Step<1, 1, 1, 1, 1, 0, 0>
                as $crate::scratchy_target_metal_kernels::Workload>::PAGE_ROWS
    };
    // A point of `$tokens` rows that runs `$live` of them and reaches `$reached` rows of its
    // sequence.
    (@point $checkpoint:ty; $tokens:literal $live:literal $reached:expr; $drawn:literal, $penalized:literal) => {
        $crate::scratchy_target_metal_kernels::Step<
            $tokens,
            $live,
            1,
            { $crate::instances!(@pages $checkpoint) },
            { $reached },
            $drawn,
            $penalized,
        >
    };
    // The point at a rung of the rows reached: no more of them than a sequence may hold.
    (@rung $checkpoint:ty; $tokens:literal $live:literal $reached:literal) => {
        $crate::instances!(
            @point $checkpoint; $tokens $live
            if $reached < $crate::instances!(@rows $checkpoint) {
                $reached
            } else {
                $crate::instances!(@rows $checkpoint)
            };
            0, 0
        )
    };
    // The point that reaches every row a sequence may hold.
    (@whole $checkpoint:ty; $tokens:literal $live:literal; $drawn:literal, $penalized:literal) => {
        $crate::instances!(
            @point $checkpoint; $tokens $live $crate::instances!(@rows $checkpoint);
            $drawn, $penalized
        )
    };
    (@checkpoints $visit:tt) => {
        $crate::scratchy_models::llama::checkpoints! { $crate::instances! { @quants $visit } }
    };
    (@quants $visit:tt $checkpoint:ty) => {
        $crate::scratchy_quantizations::quants! { $crate::instances! { @rungs $visit $checkpoint; } }
    };
    (@rungs $visit:tt $checkpoint:ty; $quant:ty) => {
        $crate::scratchy_target_metal_kernels::reached_rungs! {
            $crate::instances! { @chips $visit $checkpoint; $quant; }
        }
    };
    (@chips $visit:tt $checkpoint:ty; $quant:ty; $($rung:tt)*) => {
        $crate::instances! {
            @chip $visit $checkpoint; $quant;
            $crate::scratchy_target_metal_kernels::AppleGpu<17, false>; $($rung)*
        }
        $crate::instances! {
            @chip $visit $checkpoint; $quant;
            $crate::scratchy_target_metal_kernels::AppleGpu<17, true>; $($rung)*
        }
    };
    (@chip [each $each:ident] $checkpoint:ty; $quant:ty; $chip:ty; $(($tokens:literal $live:literal [$($reached:literal)*]))*) => {
        $(
            $(
                $each! {
                    Chat,
                    $checkpoint,
                    $quant,
                    $crate::instances!(@rung $checkpoint; $tokens $live $reached),
                    $chip
                }
            )*
            $each! {
                Chat,
                $checkpoint,
                $quant,
                $crate::instances!(@whole $checkpoint; $tokens $live; 0, 0),
                $chip
            }
        )*
        $crate::instances! { @row $each Chat, $checkpoint; $quant; $chip; 1, 0 }
        $crate::instances! { @row $each Chat, $checkpoint; $quant; $chip; 1, 1 }
        $crate::instances! { @row $each ChatScored, $checkpoint; $quant; $chip; 0, 0 }
        $crate::instances! { @row $each ChatScored, $checkpoint; $quant; $chip; 1, 0 }
        $crate::instances! { @row $each ChatScored, $checkpoint; $quant; $chip; 1, 1 }
    };
    (@row $each:ident $inference:ident, $checkpoint:ty; $quant:ty; $chip:ty; $drawn:literal, $penalized:literal) => {
        $each! {
            $inference,
            $checkpoint,
            $quant,
            $crate::instances!(@whole $checkpoint; 1 1; $drawn, $penalized),
            $chip
        }
    };
    (@chip [ladder $each:ident] $checkpoint:ty; $quant:ty; $chip:ty; $(($tokens:literal $live:literal [$($reached:literal)*]))*) => {
        $each! {
            $checkpoint,
            $quant,
            $chip;
            $(
                $((
                    $crate::instances!(@rung $checkpoint; $tokens $live $reached),
                    $reached < $crate::instances!(@rows $checkpoint)
                ),)*
                ($crate::instances!(@whole $checkpoint; $tokens $live; 0, 0), true)
            ),*;
            $crate::instances!(@whole $checkpoint; 1 1; 1, 0);
            $crate::instances!(@whole $checkpoint; 1 1; 1, 1)
        }
    };
}
