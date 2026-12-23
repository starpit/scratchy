// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/quantized_qmm.metal` that multiply a step's rows by a weight stored
//! as MLX-affine codes, a tile of 32 rows by 32 outputs a threadgroup, and the sum of
//! `shaders/quantized_splitk_reduce.metal` that follows the one split along its inputs. A
//! threadgroup decodes the weight's rows of its tile once for the tile's rows, so they are a
//! step's from the rows at which a matvec would re-read more of the weight than a tile pads.

use crate::affine::{
    MATMUL_TILE, bits, group, matmul_rows, narrow, short_tiles, signed, small_tile, split,
    unit_matmul,
};

// Rows from the matmul's on, of a matmul with tiles enough to fill the chip: one launch, a
// threadgroup a tile.
scratchy_inference_macros::kernel! {
    affine_qmm_t in "quantized_qmm",
    symbols: {
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), short_tiles(cols(w), MATMUL_TILE))
            = (f16 | bf16, f16, f16, u32, 32 | 64 | 128, 4, 0)
            => "affine_qmm_t_{0}_s_{1}_gs_{4}_b_{5}_alN_true_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), short_tiles(cols(w), MATMUL_TILE))
            = (f16 | bf16, bf16, bf16, u32, 32 | 64 | 128, 4, 0)
            => "affine_qmm_t_{0}_s_{1}_gs_{4}_b_{5}_alN_true_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), short_tiles(cols(w), MATMUL_TILE))
            = (f16 | bf16, f16, f16, u32, 32 | 64 | 128, 4, 1)
            => "affine_qmm_t_{0}_s_{1}_gs_{4}_b_{5}_alN_false_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), short_tiles(cols(w), MATMUL_TILE))
            = (f16 | bf16, bf16, bf16, u32, 32 | 64 | 128, 4, 1)
            => "affine_qmm_t_{0}_s_{1}_gs_{4}_b_{5}_alN_false_batch_0",
        // Codes of 2, 3 and 8 bits, under a scale every 64 inputs of the activation's element.
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), short_tiles(cols(w), MATMUL_TILE))
            = (f16, f16, f16, u32, 64, 2 | 3 | 8, 0)
            => "affine_qmm_t_{0}_s_{1}_gs_{4}_b_{5}_alN_true_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), short_tiles(cols(w), MATMUL_TILE))
            = (bf16, bf16, bf16, u32, 64, 2 | 3 | 8, 0)
            => "affine_qmm_t_{0}_s_{1}_gs_{4}_b_{5}_alN_true_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), short_tiles(cols(w), MATMUL_TILE))
            = (f16, f16, f16, u32, 64, 2 | 3 | 8, 1)
            => "affine_qmm_t_{0}_s_{1}_gs_{4}_b_{5}_alN_false_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), short_tiles(cols(w), MATMUL_TILE))
            = (bf16, bf16, bf16, u32, 64, 2 | 3 | 8, 1)
            => "affine_qmm_t_{0}_s_{1}_gs_{4}_b_{5}_alN_false_batch_0",
    },
    stored: { w: weight },
    claims: { y = gemm(x, w) },
    shape: { y = [rows(x), cols(w)] of elem(x) },
    const: {
        QMM_K: int = cols(x),
        QMM_N: int = cols(w),
        QMM_M: int = rows(x),
        AFFINE_CODES_OFFSET8: bool = signed(D::SIGNED_CODES, bits(cols(x), cols(w.codes))),
    },
    bind: {
        w = read w.codes,
        scales = read w.scale,
        biases = read w.offset,
        x = read x,
        y = write y,
    },
    requires: D::WIDE_MATVEC
        && rows(x) >= matmul_rows(cols(x), cols(w))
        && !(D::NAX && narrow(rows(x), cols(x), cols(w), bits(cols(x), cols(w.codes))))
        && !(D::NAX && small_tile(D::SIGNED_CODES, rows(x), cols(x), cols(w), bits(cols(x), cols(w.codes))))
        && !(D::NAX && unit_matmul(rows(x), cols(x), group(cols(x), cols(w.scale))))
        && split(
            rows(x),
            cols(x),
            cols(w),
            group(cols(x), cols(w.scale)),
            bits(cols(x), cols(w.codes))
        ) == 1,
    grid: [div_ceil(cols(w), MATMUL_TILE), div_ceil(rows(x), MATMUL_TILE), 1] of [32, 2, 2],
    live: [_, x],
}

// The same rows of a matmul of few tiles: its inputs are split into stretches, each summed by
// its own threadgroups into a value of the kernel's own, a matrix a stretch, and the second
// launch adds the stretches into the output.
scratchy_inference_macros::kernel! {
    affine_qmm_t_splitk in "quantized_qmm",
    symbols: {
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), short_tiles(cols(w), MATMUL_TILE))
            = (f16 | bf16, f16, f16, u32, 32 | 64 | 128, 4, 0)
            => "affine_qmm_t_splitk_{0}_s_{1}_gs_{4}_b_{5}_alN_true",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), short_tiles(cols(w), MATMUL_TILE))
            = (f16 | bf16, bf16, bf16, u32, 32 | 64 | 128, 4, 0)
            => "affine_qmm_t_splitk_{0}_s_{1}_gs_{4}_b_{5}_alN_true",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), short_tiles(cols(w), MATMUL_TILE))
            = (f16 | bf16, f16, f16, u32, 32 | 64 | 128, 4, 1)
            => "affine_qmm_t_splitk_{0}_s_{1}_gs_{4}_b_{5}_alN_false",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)), short_tiles(cols(w), MATMUL_TILE))
            = (f16 | bf16, bf16, bf16, u32, 32 | 64 | 128, 4, 1)
            => "affine_qmm_t_splitk_{0}_s_{1}_gs_{4}_b_{5}_alN_false",
    },
    stored: { w: weight },
    claims: { y = gemm(x, w) },
    shape: { y = [rows(x), cols(w)] of elem(x) },
    scratch: {
        parts = [
            split(
                rows(x),
                cols(x),
                cols(w),
                group(cols(x), cols(w.scale)),
                bits(cols(x), cols(w.codes))
            ) * rows(x),
            cols(w)
        ] of elem(x),
    },
    const: {
        QMM_K: int = cols(x),
        QMM_N: int = cols(w),
        QMM_M: int = rows(x),
        QMM_K_PARTITION_SIZE: int = cols(x) / split(
            rows(x),
            cols(x),
            cols(w),
            group(cols(x), cols(w.scale)),
            bits(cols(x), cols(w.codes))
        ),
        AFFINE_CODES_OFFSET8: bool = signed(D::SIGNED_CODES, bits(cols(x), cols(w.codes))),
    },
    bind: {
        w = read w.codes,
        scales = read w.scale,
        biases = read w.offset,
        x = read x,
        y = write parts,
    },
    requires: D::WIDE_MATVEC
        && rows(x) >= matmul_rows(cols(x), cols(w))
        && !(D::NAX && narrow(rows(x), cols(x), cols(w), bits(cols(x), cols(w.codes))))
        && !(D::NAX && small_tile(D::SIGNED_CODES, rows(x), cols(x), cols(w), bits(cols(x), cols(w.codes))))
        && !(D::NAX && unit_matmul(rows(x), cols(x), group(cols(x), cols(w.scale))))
        && split(
            rows(x),
            cols(x),
            cols(w),
            group(cols(x), cols(w.scale)),
            bits(cols(x), cols(w.codes))
        ) > 1,
    grid: [
        div_ceil(cols(w), MATMUL_TILE),
        div_ceil(rows(x), MATMUL_TILE),
        split(
            rows(x),
            cols(x),
            cols(w),
            group(cols(x), cols(w.scale)),
            bits(cols(x), cols(w.codes))
        )
    ] of [32, 2, 2],
    live: [_, x],
    then in "quantized_splitk_reduce": {
        symbols: {
            elem(x) = f16 => splitk_reduce_sum_f16,
            elem(x) = bf16 => splitk_reduce_sum_bf16,
        },
        const: {
            REDUCE_M = rows(x),
            REDUCE_N = cols(w),
            REDUCE_SPLIT_K = split(
                rows(x),
                cols(x),
                cols(w),
                group(cols(x), cols(w.scale)),
                bits(cols(x), cols(w.codes))
            ),
        },
        bind: { out = write y, in = read parts },
        grid: [div_ceil(rows(x) * cols(w), REDUCE_LANES), 1, 1] of [REDUCE_LANES, 1, 1],
        live: [x],
    },
}

/// The outputs one threadgroup of the sum adds, a lane an output.
const REDUCE_LANES: u64 = 256;
