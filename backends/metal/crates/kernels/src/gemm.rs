// SPDX-License-Identifier: Apache-2.0
//! The dense matmul, `y[M, N] = x[M, K] @ w[K, N]`: the kernels of `shaders/gemm.metal`, and
//! the matrix unit's body of `shaders/quantized_qmm_nax.metal`. One of them claims a use, by its
//! rows, its widths and the chip. A weight's extents are the ones its arch states, its inputs
//! then its outputs; a checkpoint stores it an output a row.

/// The most rows the matrix-vector kernel takes (`MAX_ROWS` in `gemm.metal`).
const GEMV_MAX_ROWS: u64 = 32;
/// The outputs one of its threadgroups computes; it needs at least that many.
const GEMV_OUTPUTS: u64 = 4;
/// The rows one of its threadgroups sums in registers.
const GEMV_CHUNK_ROWS: u64 = 8;
/// The rows from which the blocked body is ahead of the 8-by-8 tiles.
const BLOCKED_ROWS: u64 = 256;
/// The rows from which the matrix unit's body is ahead, and the tile it contracts by.
const NAX_ROWS: u64 = 64;
/// The outputs from which the matrix unit's body also takes the blocked body's range.
const NAX_WIDE_OUTPUTS: u64 = 256;

// A few rows: each threadgroup computes four outputs of every row, reading each slice of the
// weight once.
scratchy_inference_macros::kernel! {
    gemv in "gemm",
    symbols: {
        (elem(x), elem(w.codes), elem(w.scale)) = (bf16, bf16, none) => gemv_bf16_specialized,
        (elem(x), elem(w.codes), elem(w.scale)) = (f16, f16, none) => gemv_f16_specialized,
    },
    stored: { w: weight },
    claims: { y = gemm(x, w) },
    shape: { y = [rows(x), cols(w)] of elem(x) },
    const: {
        GEMM_M = rows(x),
        GEMM_N = cols(w),
        GEMM_K = cols(x),
    },
    bind: { output = write y, input = read x, weight = read w.codes },
    requires: rows(x) <= GEMV_MAX_ROWS && cols(w) >= GEMV_OUTPUTS,
    grid: [div_ceil(cols(w), GEMV_OUTPUTS), div_ceil(rows(x), GEMV_CHUNK_ROWS), 1] of [256, 1, 1],
    live: [_, x],
}

// The matrix unit's 64-by-64 tiles, on a chip that has it.
scratchy_inference_macros::kernel! {
    gemm_nax in "quantized_qmm_nax",
    build: crate::launch::Build::PRIMITIVES,
    symbols: {
        (elem(x), elem(w.codes), elem(w.scale)) = (bf16, bf16, none) => gemm_nax_bf16_dense,
    },
    stored: { w: weight },
    claims: { y = gemm(x, w) },
    shape: { y = [rows(x), cols(w)] of elem(x) },
    const: {
        QMM_K: int = cols(x),
        QMM_N: int = cols(w),
        QMM_M: int = rows(x),
    },
    bind: { y = write y, x = read x, w = read w.codes },
    requires: !(rows(x) <= GEMV_MAX_ROWS && cols(w) >= GEMV_OUTPUTS)
        && D::NAX
        && rows(x) >= NAX_ROWS
        && cols(x) % NAX_ROWS == 0
        && (rows(x) < BLOCKED_ROWS || cols(w) >= NAX_WIDE_OUTPUTS),
    grid: [div_ceil(cols(w), 64), div_ceil(rows(x), 64), 1] of [32, 2, 2],
}

// 32-by-32 output tiles over four simdgroups that share their tiles of `x` and `w`.
scratchy_inference_macros::kernel! {
    gemm_blocked in "gemm",
    symbols: {
        (elem(x), elem(w.codes), elem(w.scale)) = (bf16, bf16, none) => gemm_bf16_blocked,
    },
    stored: { w: weight },
    claims: { y = gemm(x, w) },
    shape: { y = [rows(x), cols(w)] of elem(x) },
    const: {
        GEMM_M = rows(x),
        GEMM_N = cols(w),
        GEMM_K = cols(x),
    },
    bind: { output = write y, input = read x, weight = read w.codes },
    requires: rows(x) >= BLOCKED_ROWS
        && !(D::NAX && cols(x) % NAX_ROWS == 0 && cols(w) >= NAX_WIDE_OUTPUTS),
    grid: [div_ceil(cols(w), 32), div_ceil(rows(x), 32), 1] of [128, 1, 1],
}

// 8-by-8 output tiles, one simdgroup each: every other bf16 use.
scratchy_inference_macros::kernel! {
    gemm_tile in "gemm",
    symbols: {
        (elem(x), elem(w.codes), elem(w.scale)) = (bf16, bf16, none) => gemm_bf16_specialized,
    },
    stored: { w: weight },
    claims: { y = gemm(x, w) },
    shape: { y = [rows(x), cols(w)] of elem(x) },
    const: {
        GEMM_M = rows(x),
        GEMM_N = cols(w),
        GEMM_K = cols(x),
    },
    bind: { output = write y, input = read x, weight = read w.codes },
    requires: !(rows(x) <= GEMV_MAX_ROWS && cols(w) >= GEMV_OUTPUTS)
        && rows(x) < BLOCKED_ROWS
        && !(D::NAX && rows(x) >= NAX_ROWS && cols(x) % NAX_ROWS == 0),
    grid: [div_ceil(cols(w), 8), div_ceil(rows(x), 8), 1] of [32, 1, 1],
}

// The f16 matmul past the matrix-vector kernel's rows has the one body.
scratchy_inference_macros::kernel! {
    gemm_tile_f16 in "gemm",
    symbols: {
        (elem(x), elem(w.codes), elem(w.scale)) = (f16, f16, none) => gemm_f16_specialized,
    },
    stored: { w: weight },
    claims: { y = gemm(x, w) },
    shape: { y = [rows(x), cols(w)] of elem(x) },
    const: {
        GEMM_M = rows(x),
        GEMM_N = cols(w),
        GEMM_K = cols(x),
    },
    bind: { output = write y, input = read x, weight = read w.codes },
    requires: !(rows(x) <= GEMV_MAX_ROWS && cols(w) >= GEMV_OUTPUTS),
    grid: [div_ceil(cols(w), 8), div_ceil(rows(x), 8), 1] of [32, 1, 1],
}
