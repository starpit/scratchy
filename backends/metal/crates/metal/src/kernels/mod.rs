// SPDX-License-Identifier: Apache-2.0
//! The Metal kernels: one file per shader of `shaders/`, each kernel declared by `kernel!`.

pub mod elementwise;
pub mod embed;
pub mod fused_add_rmsnorm;
pub mod gemm;
pub mod rmsnorm;
pub mod silu_mul;
