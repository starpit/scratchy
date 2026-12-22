// SPDX-License-Identifier: Apache-2.0
//! The models, compiled for Metal: each arch's forward as generic Rust over Metal's kernels.
//! `forward!` reads the arch's `.py` and the kernels' declarations, and emits the function
//! that launches them.

/// `dsl/llama.py`.
pub mod llama {
    scratchy_inference_macros::forward! {
        llama in "../../../../crates/models/arch",
        checkpoint: scratchy_models::llama::Checkpoint,
        quant: scratchy_quantizations,
        kernels: scratchy_target_metal_kernels in "../kernels/src",
        objective: FewestKernels,
    }
}
