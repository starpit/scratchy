// SPDX-License-Identifier: Apache-2.0
//! The models, compiled for Metal: each arch's forward as generic Rust over Metal's kernels.
//! `forward!` reads the arch's `.py` and the kernels' declarations, and emits the function
//! that launches them; `output!` does the same for what an inference returns from a forward's
//! values; `infer!` composes the two, and weaves their kinds with a checkpoint and a point of
//! the workload.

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
pub mod chat {
    scratchy_inference_macros::infer! { Chat = llama o Generate }
}
