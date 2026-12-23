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
pub mod quantized_dequantize;
pub mod quantized_qmv;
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
        WIDE_MATVEC: bool = GEN >= 15,
        SIGNED_CODES: u64 = ((GEN >= 17) as u64) << 4,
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

/// Whether a chip holds a weight's codes of `bits` signed, each less half its range: its
/// `SIGNED_CODES` has a bit a width. A chip with the matrix unit holds 4-bit codes so, as the
/// unit's int8 by int4 product reads them, and every kernel that reads them from a register
/// flips them back.
pub(crate) const fn signed(held: u64, bits: u64) -> bool {
    held >> bits & 1 == 1
}

/// The head dims a coded KV row has: the codec of `shaders/kv_int8.h` covers a head of this
/// many lanes.
pub const CODED_HEAD_MIN: u64 = 64;
pub const CODED_HEAD_MAX: u64 = 512;

/// The most rows a step's row-wise ops run with the rows in registers: its residual add and
/// norm as one program, and a matvec of codes adding into the residual it writes. Past them
/// the fused kernel runs.
pub const ROW_PROGRAM_ROWS: u64 = 5;
