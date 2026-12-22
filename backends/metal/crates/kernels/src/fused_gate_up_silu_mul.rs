// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/fused_gate_up_silu_mul.metal`: a gated MLP's two projections and its
//! activation, `silu(x @ gate^T) * (x @ up^T)`, as one kernel. Each reads the two weights as
//! one `[2N, K]` buffer, `gate`'s rows then `up`'s.

/// The outputs one threadgroup of the one-row body computes.
const ROW_OUTPUTS: u64 = 4;
/// The tile of the matrix body: its rows, its outputs, and the columns it contracts by.
const TILE_ROWS: u64 = 32;
const TILE_OUTPUTS: u64 = 32;
const TILE_COLUMNS: u64 = 16;

// One row: each threadgroup computes four outputs of both projections.
scratchy_inference_macros::kernel! {
    gate_up_row in "fused_gate_up_silu_mul",
    symbols: {
        elem(x) = bf16 => fused_gate_up_silu_mul_decode_bf16_specialized,
        elem(x) = f16 => fused_gate_up_silu_mul_decode_f16_specialized,
    },
    claims: { y = mul(silu(gemm(x, gate)), gemm(x, up)) },
    shape: { y = [rows(x), rows(gate)] of elem(x) },
    const: {
        FUSED_MLP_DECODE_M = rows(x),
        FUSED_MLP_DECODE_N = rows(gate),
        FUSED_MLP_DECODE_K = cols(x),
        FUSED_MLP_DECODE_IS_GELU = false,
    },
    bind: { output = write y, input = read x, weight = read gate + up },
    requires: rows(x) == 1,
    grid: [div_ceil(rows(gate), ROW_OUTPUTS), 1, 1] of [256, 1, 1],
}

// Several rows: 32-by-32 tiles on the simdgroup matrices.
scratchy_inference_macros::kernel! {
    gate_up_tile in "fused_gate_up_silu_mul",
    symbols: {
        elem(x) = bf16 => fused_gate_up_silu_mul_gemm_steel_bf16_specialized,
        elem(x) = f16 => fused_gate_up_silu_mul_gemm_steel_f16_specialized,
    },
    claims: { y = mul(silu(gemm(x, gate)), gemm(x, up)) },
    shape: { y = [rows(x), rows(gate)] of elem(x) },
    const: {
        FUSED_MLP_STEEL_M = rows(x),
        FUSED_MLP_STEEL_N = rows(gate),
        FUSED_MLP_STEEL_K = cols(x),
        FUSED_MLP_STEEL_IS_GELU = false,
    },
    bind: { output = write y, input = read x, weight = read gate + up },
    requires: rows(x) > 1 && cols(x) % TILE_COLUMNS == 0,
    grid: [div_ceil(rows(gate), TILE_OUTPUTS), div_ceil(rows(x), TILE_ROWS), 1] of [128, 1, 1],
}
