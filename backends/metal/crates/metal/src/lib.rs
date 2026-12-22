// SPDX-License-Identifier: Apache-2.0
//! The Metal target: its device, and its kernels as `kernel!` declarations over `shaders/`.

pub mod kernels;
pub mod kv_int8_heads;

scratchy_inference_macros::device! {
    AppleGpu<const GEN: u32, const ULTRA: bool> {
        SIMD: u64 = 32,
        MAX_THREADS: u64 = 1024,
        NAX: bool = GEN >= 17,
    }
}
