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
pub mod rmsnorm;
pub mod rope;
pub mod row_program;
pub mod sample_rows;
pub mod silu_mul;
pub mod state;
pub mod table;

scratchy_inference_macros::device! {
    AppleGpu<const GEN: u32, const ULTRA: bool> {
        SIMD: u64 = 32,
        MAX_THREADS: u64 = 1024,
        NAX: bool = GEN >= 17,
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

/// The most rows a step's residual add and norm run as one program in registers; past them
/// the fused kernel runs.
pub const ROW_PROGRAM_ROWS: u64 = 5;

// The narrowest and the widest head `shaders/kv_int8.h` codes a row of, which the build script
// states and writes into the kernels' source too.
include!(concat!(env!("OUT_DIR"), "/coded_heads_generated.rs"));
