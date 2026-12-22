// SPDX-License-Identifier: Apache-2.0
//! Metal's kernels: the device they run on, and each kernel of `shaders/` as a `kernel!`
//! declaration, one module per shader.

pub mod elementwise;
pub mod embed;
pub mod fused_add_rmsnorm;
pub mod fused_gate_up_silu_mul;
pub mod gemm;
pub mod rmsnorm;
pub mod silu_mul;

scratchy_inference_macros::device! {
    AppleGpu<const GEN: u32, const ULTRA: bool> {
        SIMD: u64 = 32,
        MAX_THREADS: u64 = 1024,
        NAX: bool = GEN >= 17,
    }
}
