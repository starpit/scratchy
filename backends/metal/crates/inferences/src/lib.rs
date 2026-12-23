// SPDX-License-Identifier: Apache-2.0
//! The inferences, as generic Rust over Metal's kernels. `forward!` reads an arch's `.py` and
//! the kernels' declarations, and emits the function that launches them; `output!` does the
//! same for what an inference returns from a forward's values; `infer!` composes the two, and
//! weaves their kinds with a checkpoint and a point of the workload.
//!
//! Nothing here is at one checkpoint, quant, point or chip: the models crate names a build's
//! instantiations, and its build script compiles this crate for the host to list their kernels.

/// `dsl/llama.py`.
pub mod llama {
    scratchy_inference_macros::forward! {
        llama in "../../../../crates/models/arch",
        checkpoint: scratchy_models::llama::Checkpoint,
        quant: scratchy_quantizations in "../../../../crates/models/quantization/presets",
        kernels: scratchy_target_metal_kernels in "../kernels/src",
        objective: FewestKernelsThenValues,
    }
}

/// What a text inference returns: the token sampled at each sampled row of the step.
pub mod generate {
    scratchy_inference_macros::output! {
        Generate(logits) -> Tokens { tokens = sample(logits, params) },
        kernels: scratchy_target_metal_kernels in "../kernels/src",
        objective: FewestKernelsThenValues,
    }
}

/// A text inference: `llama`, then the tokens sampled from its logits.
///
/// `infer!` hands the output each value it takes at the type the forward returns under that
/// name. `Generate` takes `logits`, which `llama` returns:
///
/// ```
/// use scratchy_models::llama::Smollm2_135m;
/// use scratchy_quantizations::Dense;
/// use scratchy_target_metal_inferences::{chat, generate, llama};
/// use scratchy_target_metal_kernels::{AppleGpu, Step};
///
/// type S = chat::Woven<Smollm2_135m, Step<1, 1, 128, 0, 0>>;
/// type D = AppleGpu<17, false>;
/// let output = generate::generate::<llama::Logits<Smollm2_135m, Dense, S, D>, S, D>;
/// std::hint::black_box(output as fn(_, _, _, _));
/// ```
///
/// An output that takes a value its forward does not return does not compile: `llama`
/// returns no `hidden`.
///
/// ```compile_fail,E0412
/// use scratchy_models::llama::Smollm2_135m;
/// use scratchy_quantizations::Dense;
/// use scratchy_target_metal_inferences::{chat, generate, llama};
/// use scratchy_target_metal_kernels::{AppleGpu, Step};
///
/// type S = chat::Woven<Smollm2_135m, Step<1, 1, 128, 0, 0>>;
/// type D = AppleGpu<17, false>;
/// let output = generate::generate::<llama::Hidden<Smollm2_135m, Dense, S, D>, S, D>;
/// std::hint::black_box(output as fn(_, _, _, _));
/// ```
pub mod chat {
    scratchy_inference_macros::infer! { Chat = llama o Generate }
}
