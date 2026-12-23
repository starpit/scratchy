// SPDX-License-Identifier: Apache-2.0
//! Metal's kernels: the device they run on, and each kernel of `shaders/` as a `kernel!`
//! declaration, one module per shader.

mod affine;
pub mod argmax;
pub mod attention;
pub mod bake;
pub mod elementwise;
pub mod embed;
pub mod fused_add_rmsnorm;
pub mod fused_gate_up_silu_mul;
pub mod gemm;
pub mod launch;
pub mod logprobs;
pub mod quantized_dequantize;
pub mod quantized_qmm;
pub mod quantized_qmm_nax;
pub mod quantized_qmv;
pub mod rmsnorm;
pub mod rope;
pub mod row_program;
pub mod sample_rows;
pub mod sampling;
pub mod silu_mul;
pub mod state;

// The wide matvec, and the rows a matvec stops at beside it, are a chip's from generation 14:
// main bakes one tape for generations 14 to 16, on the M4's facts, so an M2 runs the wide
// kernel where MLX (from generation 15) would not.
scratchy_inference_macros::device! {
    AppleGpu<const GEN: u32, const ULTRA: bool> {
        SIMD: u64 = 32,
        MAX_THREADS: u64 = 1024,
        NAX: bool = GEN >= 17,
        WIDE_MATVEC: bool = GEN >= 14,
        SIGNED_CODES: u64 = ((GEN >= 17) as u64) << 4,
        ALIGN: u64 = 16,
        // The bytes of the weights' buffer one read of a checkpoint brings, and the threads
        // that read at once. Both are main's, measured there on one chip (an M5 Max, a file
        // of 5 GiB in the page cache: 11.75 GB/s at one thread, 19 GB/s at four) and set by
        // hand: neither is derived from the chip.
        FETCHED: u64 = 16 << 20,
        FETCHERS: u64 = 4,
    }
}

// A step's rows, the sequences they are of, and the pages a sequence may hold, each of 16 rows.
// Then what a request asks of the rows a step samples: how many of them are drawn from their
// distributions, where the rest take their largest logit, and how many of those are drawn
// under penalties, which read the tokens of their sequence: as many as its pages hold.
//
// `TOKENS` is what a kernel reads of a step's rows: the bodies, constants and buffers a step
// runs are those of its rung of it, the nine main bakes a tape at. `LIVE` is how many of
// those rows a step runs: only how far a launch's grid goes reads it, so a count of rows
// runs the kernels of the rung that holds it, whichever of `LIVE`'s rungs it runs at. Those
// double: a count is one step of fewer than twice its rows.
scratchy_inference_macros::workload! {
    Step {
        TOKENS: [1, 2, 4, 8, 64, 512, 1024, 2048, 4096],
        LIVE: [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
            of TOKENS cover FewestRows,
        SEQUENCES,
        SEQUENCE_PAGES,
        DRAWN: [0, 1],
        PENALIZED: [0, 1],
        PAGE_ROWS = 16,
        HISTORY = (PENALIZED != 0) as u64 * SEQUENCE_PAGES * 16,
    }
}

/// The head dims a coded KV row has: the codec of `shaders/kv_int8.h` covers a head of this
/// many lanes.
pub const CODED_HEAD_MIN: u64 = 64;
pub const CODED_HEAD_MAX: u64 = 512;

/// The most rows a step's row-wise ops run with the rows in registers: its residual add and
/// norm as one program, and a matvec of codes adding into the residual it writes. Past them
/// the fused kernel runs.
pub const ROW_PROGRAM_ROWS: u64 = 5;
