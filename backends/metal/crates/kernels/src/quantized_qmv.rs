// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/quantized_qmv.metal`: a matmul of one row, or of a few, whose weight
//! is stored as MLX-affine codes, `w = scale * code + offset`, with a scale and an offset a
//! group of inputs. Each reads the weight as its checkpoint stores it: the codes' words, the
//! scales and the offsets, a row an output.

use crate::ROW_PROGRAM_ROWS;
use crate::affine::{
    LANE_INPUTS, bits, fast, group, matmul_rows, narrow, quad, signed, small_tile, vectors,
};

/// The outputs one threadgroup computes: two simdgroups of two rows.
const TILE_OUTPUTS: u64 = 4;
/// The outputs the block of the gated kernel's shader asserts whole.
const GATED_BLOCK_OUTPUTS: u64 = 8;
/// The outputs one threadgroup of the wide kernel computes: two simdgroups of four rows of
/// eight lanes.
const WIDE_OUTPUTS: u64 = 8;
/// The inputs it decodes at a time, whole bytes of codes at every width.
const WIDE_INPUTS: u64 = 8;

// One row, or each of a narrow projection's few: each threadgroup computes four outputs of a
// row, a lane dotting its sixteen inputs of every block of the row.
scratchy_inference_macros::kernel! {
    affine_qmv_fast in "quantized_qmv",
    symbols: {
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)))
            = (f16 | bf16, f16, f16, u32, 32 | 64 | 128, 4)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)))
            = (f16 | bf16, bf16, bf16, u32, 32 | 64 | 128, 4)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)))
            = (f16, f16, f16, u32, 64, 2 | 3 | 8)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)))
            = (bf16, bf16, bf16, u32, 64, 2 | 3 | 8)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
    },
    stored: { w: weight },
    claims: { y = gemm(x, w) },
    shape: { y = [rows(x), cols(w)] of elem(x) },
    const: {
        IN_VEC_SIZE: int = cols(x),
        OUT_VEC_SIZE: int = cols(w),
        AFFINE_CODES_OFFSET8: bool = signed(D::SIGNED_CODES, bits(cols(x), cols(w.codes))),
    },
    bind: {
        w = read w.codes,
        scales = read w.scale,
        biases = read w.offset,
        x = read x,
        y = write y,
    },
    requires: (rows(x) == 1 || D::NAX && narrow(rows(x), cols(x), cols(w), bits(cols(x), cols(w.codes))))
        && fast(cols(x), cols(w), bits(cols(x), cols(w.codes))),
    grid: [rows(x), div_ceil(cols(w), TILE_OUTPUTS), 1] of [32, 2, 1],
    live: [x],
}

// The same row over the norm of what it reads: each lane dots the inputs times the norm's gain,
// and the row's sum of squares scales the dot once. No kernel writes the norm.
scratchy_inference_macros::kernel! {
    affine_qmv_fast_normed in "quantized_qmv",
    symbols: {
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), elem(g))
            = (f16 | bf16, f16, f16, u32, 32 | 64 | 128, 4, f16)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), elem(g))
            = (f16 | bf16, bf16, bf16, u32, 32 | 64 | 128, 4, bf16)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), elem(g))
            = (f16, f16, f16, u32, 64, 2 | 3 | 8, f16)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), elem(g))
            = (bf16, bf16, bf16, u32, 64, 2 | 3 | 8, bf16)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
    },
    stored: { w: weight, g: norm_gain },
    claims: { y = gemm(rmsnorm(x, g, eps = eps), w) },
    shape: { y = [rows(x), cols(w)] of elem(x) },
    const: {
        IN_VEC_SIZE: int = cols(x),
        OUT_VEC_SIZE: int = cols(w),
        AFFINE_CODES_OFFSET8: bool = signed(D::SIGNED_CODES, bits(cols(x), cols(w.codes))),
        QMV_NORM_EPS: float = eps,
        QMV_NORM_W_OFFSET: float = 0.0,
    },
    bind: {
        w = read w.codes,
        scales = read w.scale,
        biases = read w.offset,
        x = read x,
        y = write y,
        gain @ 15 = read g,
    },
    requires: rows(x) == 1
        && cols(g) == cols(x)
        && fast(cols(x), cols(w), bits(cols(x), cols(w.codes))),
    grid: [1, div_ceil(cols(w), TILE_OUTPUTS), 1] of [32, 2, 1],
}

// The same row added into the residual stream it is written to: an output is rounded once, as
// the sum.
scratchy_inference_macros::kernel! {
    affine_qmv_fast_added in "quantized_qmv",
    symbols: {
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), elem(r))
            = (f16, f16, f16, u32, 32 | 64 | 128, 4, f16)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), elem(r))
            = (bf16, f16, f16, u32, 32 | 64 | 128, 4, bf16)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), elem(r))
            = (f16, bf16, bf16, u32, 32 | 64 | 128, 4, f16)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), elem(r))
            = (bf16, bf16, bf16, u32, 32 | 64 | 128, 4, bf16)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), elem(r))
            = (f16, f16, f16, u32, 64, 2 | 3 | 8, f16)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), elem(r))
            = (bf16, bf16, bf16, u32, 64, 2 | 3 | 8, bf16)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
    },
    stored: { w: weight },
    claims: { y = add(gemm(x, w), r) },
    shape: { y = [rows(r), cols(r)] of elem(r) },
    const: {
        IN_VEC_SIZE: int = cols(x),
        OUT_VEC_SIZE: int = cols(w),
        AFFINE_CODES_OFFSET8: bool = signed(D::SIGNED_CODES, bits(cols(x), cols(w.codes))),
        QMV_RESIDUAL: bool = true,
    },
    bind: {
        w = read w.codes,
        scales = read w.scale,
        biases = read w.offset,
        x = read x,
        y = write y in r,
    },
    requires: rows(x) == 1
        && rows(r) == 1
        && cols(r) == cols(w)
        && fast(cols(x), cols(w), bits(cols(x), cols(w.codes))),
    grid: [1, div_ceil(cols(w), TILE_OUTPUTS), 1] of [32, 2, 1],
}

// A few rows: a threadgroup decodes each group of the weight once and dots it with every row
// it takes, so the weight is read once a threadgroup of rows where the one-row kernel would
// read it a row.
scratchy_inference_macros::kernel! {
    affine_qmv_wide in "quantized_qmv",
    symbols: {
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), vectors(rows(x)))
            = (bf16, f16, f16, u32, 32 | 64 | 128, 4 | 8, 2 | 3 | 4 | 5)
            => "affine_qmv_wide_{0}_s_{1}_gs_{4}_b_{5}_nv_{6}_kl_8_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), vectors(rows(x)))
            = (bf16, bf16, bf16, u32, 32 | 64 | 128, 4 | 8, 2 | 3 | 4 | 5)
            => "affine_qmv_wide_{0}_s_{1}_gs_{4}_b_{5}_nv_{6}_kl_8_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), vectors(rows(x)))
            = (f16, f16, f16, u32, 32 | 64 | 128, 4 | 8, 2 | 3 | 4 | 5)
            => "affine_qmv_wide_{0}_s_{1}_gs_{4}_b_{5}_nv_{6}_kl_8_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), vectors(rows(x)))
            = (bf16, bf16, bf16, u32, 64, 2 | 3, 2 | 3 | 4 | 5)
            => "affine_qmv_wide_{0}_s_{1}_gs_{4}_b_{5}_nv_{6}_kl_8_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), vectors(rows(x)))
            = (f16, f16, f16, u32, 64, 2 | 3, 2 | 3 | 4 | 5)
            => "affine_qmv_wide_{0}_s_{1}_gs_{4}_b_{5}_nv_{6}_kl_8_batch_0",
    },
    stored: { w: weight },
    claims: { y = gemm(x, w) },
    shape: { y = [rows(x), cols(w)] of elem(x) },
    const: {
        IN_VEC_SIZE: int = cols(x),
        OUT_VEC_SIZE: int = cols(w),
        AFFINE_CODES_OFFSET8: bool = signed(D::SIGNED_CODES, bits(cols(x), cols(w.codes))),
        QMV_WIDE_M: int = rows(x),
    },
    bind: {
        w = read w.codes,
        scales = read w.scale,
        biases = read w.offset,
        x = read x,
        y = write y,
    },
    requires: rows(x) >= 2
        && rows(x) < matmul_rows(cols(x), cols(w))
        && D::WIDE_MATVEC
        && group(cols(x), cols(w.scale)) % WIDE_INPUTS == 0
        && !quad(cols(x), bits(cols(x), cols(w.codes)))
        && !(D::NAX && narrow(rows(x), cols(x), cols(w), bits(cols(x), cols(w.codes))))
        && !(D::NAX && small_tile(D::SIGNED_CODES, rows(x), cols(x), cols(w), bits(cols(x), cols(w.codes)))),
    grid: [div_ceil(rows(x), vectors(rows(x))), div_ceil(cols(w), WIDE_OUTPUTS), 1] of [32, 2, 1],
}

// The same rows added into the residual stream they are written to, while the rows are few
// enough that the row-wise ops of a step run in registers.
scratchy_inference_macros::kernel! {
    affine_qmv_wide_added in "quantized_qmv",
    symbols: {
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), vectors(rows(x)), elem(r))
            = (bf16, f16, f16, u32, 32 | 64 | 128, 4 | 8, 2 | 3 | 4 | 5, bf16)
            => "affine_qmv_wide_{0}_s_{1}_gs_{4}_b_{5}_nv_{6}_kl_8_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), vectors(rows(x)), elem(r))
            = (bf16, bf16, bf16, u32, 32 | 64 | 128, 4 | 8, 2 | 3 | 4 | 5, bf16)
            => "affine_qmv_wide_{0}_s_{1}_gs_{4}_b_{5}_nv_{6}_kl_8_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), vectors(rows(x)), elem(r))
            = (f16, f16, f16, u32, 32 | 64 | 128, 4 | 8, 2 | 3 | 4 | 5, f16)
            => "affine_qmv_wide_{0}_s_{1}_gs_{4}_b_{5}_nv_{6}_kl_8_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), vectors(rows(x)), elem(r))
            = (bf16, bf16, bf16, u32, 64, 2 | 3, 2 | 3 | 4 | 5, bf16)
            => "affine_qmv_wide_{0}_s_{1}_gs_{4}_b_{5}_nv_{6}_kl_8_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), vectors(rows(x)), elem(r))
            = (f16, f16, f16, u32, 64, 2 | 3, 2 | 3 | 4 | 5, f16)
            => "affine_qmv_wide_{0}_s_{1}_gs_{4}_b_{5}_nv_{6}_kl_8_batch_0",
    },
    stored: { w: weight },
    claims: { y = add(gemm(x, w), r) },
    shape: { y = [rows(r), cols(r)] of elem(r) },
    const: {
        IN_VEC_SIZE: int = cols(x),
        OUT_VEC_SIZE: int = cols(w),
        AFFINE_CODES_OFFSET8: bool = signed(D::SIGNED_CODES, bits(cols(x), cols(w.codes))),
        QMV_WIDE_M: int = rows(x),
        QMV_RESIDUAL: bool = true,
    },
    bind: {
        w = read w.codes,
        scales = read w.scale,
        biases = read w.offset,
        x = read x,
        y = write y in r,
    },
    requires: rows(x) >= 2
        && rows(x) <= ROW_PROGRAM_ROWS
        && rows(x) < matmul_rows(cols(x), cols(w))
        && rows(r) == rows(x)
        && cols(r) == cols(w)
        && D::WIDE_MATVEC
        && group(cols(x), cols(w.scale)) % WIDE_INPUTS == 0
        && !quad(cols(x), bits(cols(x), cols(w.codes)))
        && !(D::NAX && narrow(rows(x), cols(x), cols(w), bits(cols(x), cols(w.codes))))
        && !(D::NAX && small_tile(D::SIGNED_CODES, rows(x), cols(x), cols(w), bits(cols(x), cols(w.codes)))),
    grid: [div_ceil(rows(x), vectors(rows(x))), div_ceil(cols(w), WIDE_OUTPUTS), 1] of [32, 2, 1],
}

// One row of a gated MLP: both projections of a block of four outputs, then the activation of
// the gate's times the up's.
scratchy_inference_macros::kernel! {
    affine_qmv_gated_fast in "quantized_qmv",
    symbols: {
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)))
            = (f16 | bf16, f16, f16, u32, f16, f16, u32, 32, 4 | 8, 32, 4 | 8)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)))
            = (f16 | bf16, f16, f16, u32, f16, f16, u32, 64, 2 | 3 | 4 | 8, 64, 2 | 3 | 4 | 8)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)))
            = (f16 | bf16, f16, f16, u32, f16, f16, u32, 128, 4 | 8, 128, 4 | 8)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)))
            = (f16 | bf16, bf16, bf16, u32, bf16, bf16, u32, 32, 4 | 8, 32, 4 | 8)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)))
            = (f16 | bf16, bf16, bf16, u32, bf16, bf16, u32, 64, 2 | 3 | 4 | 8, 64, 2 | 3 | 4 | 8)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)))
            = (f16 | bf16, bf16, bf16, u32, bf16, bf16, u32, 128, 4 | 8, 128, 4 | 8)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
    },
    stored: { gate: weight, up: weight },
    claims: { y = mul(silu(gemm(x, gate)), gemm(x, up)) },
    shape: { y = [rows(x), cols(gate)] of elem(x) },
    const: {
        IN_VEC_SIZE: int = cols(x),
        OUT_VEC_SIZE: int = cols(gate),
        AFFINE_CODES_OFFSET8: bool = signed(D::SIGNED_CODES, bits(cols(x), cols(gate.codes))),
        GATED_ACT: int = 0,
    },
    bind: {
        gate_w = read gate.codes,
        gate_scales = read gate.scale,
        gate_biases = read gate.offset,
        x = read x,
        y = write y,
        up_w = read up.codes,
        up_scales = read up.scale,
        up_biases = read up.offset,
    },
    requires: rows(x) == 1
        && cols(gate) % GATED_BLOCK_OUTPUTS == 0
        && cols(x) % LANE_INPUTS == 0
        && bits(cols(x), cols(gate.codes)) == bits(cols(x), cols(up.codes))
        && group(cols(x), cols(gate.scale)) == group(cols(x), cols(up.scale)),
    grid: [1, div_ceil(cols(gate), TILE_OUTPUTS), 1] of [32, 4, 1],
}

// The same block over the norm of what it reads, which no kernel writes.
scratchy_inference_macros::kernel! {
    affine_qmv_gated_fast_normed in "quantized_qmv",
    symbols: {
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)), elem(g))
            = (f16 | bf16, f16, f16, u32, f16, f16, u32, 32, 4 | 8, 32, 4 | 8, f16)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)), elem(g))
            = (f16 | bf16, f16, f16, u32, f16, f16, u32, 64, 2 | 3 | 4 | 8, 64, 2 | 3 | 4 | 8, f16)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)), elem(g))
            = (f16 | bf16, f16, f16, u32, f16, f16, u32, 128, 4 | 8, 128, 4 | 8, f16)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)), elem(g))
            = (f16 | bf16, bf16, bf16, u32, bf16, bf16, u32, 32, 4 | 8, 32, 4 | 8, bf16)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)), elem(g))
            = (f16 | bf16, bf16, bf16, u32, bf16, bf16, u32, 64, 2 | 3 | 4 | 8, 64, 2 | 3 | 4 | 8, bf16)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)), elem(g))
            = (f16 | bf16, bf16, bf16, u32, bf16, bf16, u32, 128, 4 | 8, 128, 4 | 8, bf16)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
    },
    stored: { gate: weight, up: weight, g: norm_gain },
    claims: {
        y = mul(
            silu(gemm(rmsnorm(x, g, eps = eps), gate)),
            gemm(rmsnorm(x, g, eps = eps), up)
        )
    },
    shape: { y = [rows(x), cols(gate)] of elem(x) },
    const: {
        IN_VEC_SIZE: int = cols(x),
        OUT_VEC_SIZE: int = cols(gate),
        AFFINE_CODES_OFFSET8: bool = signed(D::SIGNED_CODES, bits(cols(x), cols(gate.codes))),
        GATED_ACT: int = 0,
        QMV_NORM_EPS: float = eps,
        QMV_NORM_W_OFFSET: float = 0.0,
    },
    bind: {
        gate_w = read gate.codes,
        gate_scales = read gate.scale,
        gate_biases = read gate.offset,
        x = read x,
        y = write y,
        up_w = read up.codes,
        up_scales = read up.scale,
        up_biases = read up.offset,
        gain @ 15 = read g,
    },
    requires: rows(x) == 1
        && cols(g) == cols(x)
        && cols(gate) % GATED_BLOCK_OUTPUTS == 0
        && cols(x) % LANE_INPUTS == 0
        && bits(cols(x), cols(gate.codes)) == bits(cols(x), cols(up.codes))
        && group(cols(x), cols(gate.scale)) == group(cols(x), cols(up.scale)),
    grid: [1, div_ceil(cols(gate), TILE_OUTPUTS), 1] of [32, 4, 1],
}
