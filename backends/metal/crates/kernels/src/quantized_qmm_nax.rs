// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/quantized_qmm_nax.metal` that multiply by a weight stored as
//! MLX-affine codes on the matrix unit. Each reads the 4-bit codes from device memory as the
//! unit's signed operand, so the chip holds them signed, and folds the half range it took off
//! each into the offset's term.

use crate::affine::{SMALL_TILE_OUTPUTS, SMALL_TILE_ROWS_MAX, bits, group, small_tile};

/// The rows one threadgroup of the small tile takes of a step's `rows`: the whole step while
/// it fits eight, else sixteen.
const fn tile_rows(rows: u64) -> u64 {
    if rows <= SMALL_TILE_ROWS_MAX / 2 {
        SMALL_TILE_ROWS_MAX / 2
    } else {
        SMALL_TILE_ROWS_MAX
    }
}

// A step of a few rows: each threadgroup multiplies a tile of the step's rows by sixteen
// outputs, a group of inputs at a time, so the weight is read once for the tile's rows. Its
// four simdgroups each sum every fourth group, and the threadgroup adds their tiles.
scratchy_inference_macros::kernel! {
    affine_qmm_small_m in "quantized_qmm_nax",
    build: crate::launch::Build::PRIMITIVES,
    symbols: {
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), tile_rows(rows(x)))
            = (f16 | bf16, f16, f16, u32, 32 | 64 | 128, 4, 8 | 16)
            => "affine_qmm_small_m_{0}_s_{1}_gs_{4}_b_{5}_tm_{6}_tn_16_nsg_4",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), tile_rows(rows(x)))
            = (f16 | bf16, bf16, bf16, u32, 32 | 64 | 128, 4, 8 | 16)
            => "affine_qmm_small_m_{0}_s_{1}_gs_{4}_b_{5}_tm_{6}_tn_16_nsg_4",
    },
    stored: { w: weight },
    claims: { y = gemm(x, w) },
    shape: { y = [rows(x), cols(w)] of elem(x) },
    const: {
        QMM_K: int = cols(x),
        QMM_N: int = cols(w),
        QMM_M: int = rows(x),
    },
    bind: {
        w = read w.codes,
        scales = read w.scale,
        biases = read w.offset,
        x = read x,
        y = write y,
    },
    requires: D::NAX
        && small_tile(D::SIGNED_CODES, rows(x), cols(x), cols(w), bits(cols(x), cols(w.codes))),
    grid: [cols(w) / SMALL_TILE_OUTPUTS, div_ceil(rows(x), tile_rows(rows(x))), 1]
        of [128, 1, 1],
}
