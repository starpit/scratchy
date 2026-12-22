// SPDX-License-Identifier: Apache-2.0
//! Metal's kernels: the device they run on, and each kernel of `shaders/` as a `kernel!`
//! declaration, one module per shader.

pub mod argmax;
pub mod attention;
pub mod bake;
pub mod elementwise;
pub mod embed;
pub mod fused_add_rmsnorm;
pub mod fused_gate_up_silu_mul;
pub mod gemm;
pub mod launch;
pub mod rmsnorm;
pub mod rope;
pub mod row_program;
pub mod sample_rows;
pub mod silu_mul;
pub mod state;

scratchy_inference_macros::device! {
    AppleGpu<const GEN: u32, const ULTRA: bool> {
        SIMD: u64 = 32,
        MAX_THREADS: u64 = 1024,
        NAX: bool = GEN >= 17,
        ALIGN: u64 = 16,
    }
}

// A step's rows, the sequences they are of, and the pages a sequence may hold, each of 16 rows.
scratchy_inference_macros::workload! {
    Step {
        TOKENS: [1, 2, 4, 8, 64, 512, 1024, 2048, 4096],
        SEQUENCES,
        SEQUENCE_PAGES,
        PAGE_ROWS = 16,
    }
}

/// What a library that reaches Metal Performance Primitives is compiled with: its kernels'
/// declarations state it. On SDK 26.5 the offline compiler miscompiles `matmul2d` (each call
/// reduces half its K) below a deployment target of 26.2 (MLX issue #3586, fixed by its PR
/// #3622), so these libraries are built for 26.2, in the safe math mode and at the language
/// version mlx compiles them at; a metallib built for a newer OS does not load on an older one.
/// A library that includes the primitives refuses to compile without `SCRATCHY_MPP`.
pub const MPP: &[&str] = &[
    "-fno-fast-math",
    "-mmacosx-version-min=26.2",
    "-std=metal4.0",
    "-DSCRATCHY_MPP=1",
];

/// The head dims a coded KV row has: the codec of `shaders/kv_int8.h` covers a head of this
/// many lanes.
pub const CODED_HEAD_MIN: u64 = 64;
pub const CODED_HEAD_MAX: u64 = 512;

/// The most rows a step's residual add and norm run as one program in registers; past them
/// the fused kernel runs.
pub const ROW_PROGRAM_ROWS: u64 = 5;
