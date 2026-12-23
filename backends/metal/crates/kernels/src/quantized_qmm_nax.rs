// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/quantized_qmm_nax.metal` that multiply by a weight stored as
//! MLX-affine codes on the matrix unit. Each reads the 4-bit codes from device memory as the
//! unit's signed operand, so the chip holds them signed, and folds the half range it took off
//! each into the offset's term.

use crate::affine::{
    INT8_CHUNK, INT8_TILE_ROWS, SMALL_TILE_OUTPUTS, SMALL_TILE_ROWS_MAX, bits, group, int8_matmul,
    int8_tile, small_tile,
};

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

// Whole tiles of 32 rows: the first launch quantizes each chunk of 64 inputs of a row to int8
// at its own scale, into a value of the kernel's own, the row's int8 inputs then a scale and a
// scaled sum a chunk; the second multiplies them by the weight's codes on the unit's int8
// lane, a tile of rows by 128 or 64 outputs a threadgroup, and applies the scales in float.
scratchy_inference_macros::kernel! {
    affine_qmm_w4a8 in "quantized_qmm_nax",
    build: crate::launch::Build::PRIMITIVES,
    symbols: {
        elem(x) = f16 => affine_w4a8_quant_f16,
        elem(x) = bf16 => affine_w4a8_quant_bf16,
    },
    stored: { w: weight },
    claims: { y = gemm(x, w) },
    shape: { y = [rows(x), cols(w)] of elem(x) },
    scratch: { xq = [rows(x), cols(x) + cols(x) / INT8_CHUNK * 8] of i8 },
    const: {
        QMM_K: int = cols(x),
        QMM_M: int = rows(x),
    },
    bind: { x = read x, scratch = write xq },
    requires: D::NAX
        && int8_matmul(
            D::SIGNED_CODES,
            rows(x),
            cols(x),
            cols(w),
            bits(cols(x), cols(w.codes)),
            group(cols(x), cols(w.scale))
        ),
    grid: [div_ceil(cols(x) / INT8_CHUNK, 16), rows(x), 1] of [128, 1, 1],
    then: {
        build: crate::launch::Build::PRIMITIVES,
        symbols: {
            (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
                group(cols(x), cols(w.scale)), int8_tile(cols(w)),
                int8_tile(cols(w)) / D::SIMD)
                = (f16 | bf16, f16, f16, u32, 64 | 128, 64 | 128, 2 | 4)
                => "affine_qmm_w4a8_{0}_s_{1}_gs_{4}_tn_{5}_nsg_{6}",
            (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
                group(cols(x), cols(w.scale)), int8_tile(cols(w)),
                int8_tile(cols(w)) / D::SIMD)
                = (f16 | bf16, bf16, bf16, u32, 64 | 128, 64 | 128, 2 | 4)
                => "affine_qmm_w4a8_{0}_s_{1}_gs_{4}_tn_{5}_nsg_{6}",
        },
        const: {
            QMM_K: int = cols(x),
            QMM_N: int = cols(w),
            QMM_M: int = rows(x),
        },
        bind: {
            w = read w.codes,
            scales = read w.scale,
            biases = read w.offset,
            scratch = read xq,
            y = write y,
        },
        grid: [cols(w) / int8_tile(cols(w)), rows(x) / INT8_TILE_ROWS, 1]
            of [int8_tile(cols(w)), 1, 1],
    },
}

// Two projections of one activation: it is quantized once, and each weight's matmul reads it.
scratchy_inference_macros::kernel! {
    affine_qmm_w4a8_pair in "quantized_qmm_nax",
    build: crate::launch::Build::PRIMITIVES,
    symbols: {
        elem(x) = f16 => affine_w4a8_quant_f16,
        elem(x) = bf16 => affine_w4a8_quant_bf16,
    },
    stored: { wa: weight, wb: weight },
    claims: { a = gemm(x, wa); b = gemm(x, wb) },
    shape: { a = [rows(x), cols(wa)] of elem(x), b = [rows(x), cols(wb)] of elem(x) },
    scratch: { xq = [rows(x), cols(x) + cols(x) / INT8_CHUNK * 8] of i8 },
    const: {
        QMM_K: int = cols(x),
        QMM_M: int = rows(x),
    },
    bind: { x = read x, scratch = write xq },
    requires: D::NAX
        && int8_matmul(
            D::SIGNED_CODES,
            rows(x),
            cols(x),
            cols(wa),
            bits(cols(x), cols(wa.codes)),
            group(cols(x), cols(wa.scale))
        )
        && int8_matmul(
            D::SIGNED_CODES,
            rows(x),
            cols(x),
            cols(wb),
            bits(cols(x), cols(wb.codes)),
            group(cols(x), cols(wb.scale))
        ),
    grid: [div_ceil(cols(x) / INT8_CHUNK, 16), rows(x), 1] of [128, 1, 1],
    then: {
        build: crate::launch::Build::PRIMITIVES,
        symbols: {
            (elem(x), elem(wa.scale), elem(wa.offset), elem(wa.codes),
                group(cols(x), cols(wa.scale)), int8_tile(cols(wa)),
                int8_tile(cols(wa)) / D::SIMD)
                = (f16 | bf16, f16, f16, u32, 64 | 128, 64 | 128, 2 | 4)
                => "affine_qmm_w4a8_{0}_s_{1}_gs_{4}_tn_{5}_nsg_{6}",
            (elem(x), elem(wa.scale), elem(wa.offset), elem(wa.codes),
                group(cols(x), cols(wa.scale)), int8_tile(cols(wa)),
                int8_tile(cols(wa)) / D::SIMD)
                = (f16 | bf16, bf16, bf16, u32, 64 | 128, 64 | 128, 2 | 4)
                => "affine_qmm_w4a8_{0}_s_{1}_gs_{4}_tn_{5}_nsg_{6}",
        },
        const: {
            QMM_K: int = cols(x),
            QMM_N: int = cols(wa),
            QMM_M: int = rows(x),
        },
        bind: {
            w = read wa.codes,
            scales = read wa.scale,
            biases = read wa.offset,
            scratch = read xq,
            y = write a,
        },
        grid: [cols(wa) / int8_tile(cols(wa)), rows(x) / INT8_TILE_ROWS, 1]
            of [int8_tile(cols(wa)), 1, 1],
    },
    then: {
        build: crate::launch::Build::PRIMITIVES,
        symbols: {
            (elem(x), elem(wb.scale), elem(wb.offset), elem(wb.codes),
                group(cols(x), cols(wb.scale)), int8_tile(cols(wb)),
                int8_tile(cols(wb)) / D::SIMD)
                = (f16 | bf16, f16, f16, u32, 64 | 128, 64 | 128, 2 | 4)
                => "affine_qmm_w4a8_{0}_s_{1}_gs_{4}_tn_{5}_nsg_{6}",
            (elem(x), elem(wb.scale), elem(wb.offset), elem(wb.codes),
                group(cols(x), cols(wb.scale)), int8_tile(cols(wb)),
                int8_tile(cols(wb)) / D::SIMD)
                = (f16 | bf16, bf16, bf16, u32, 64 | 128, 64 | 128, 2 | 4)
                => "affine_qmm_w4a8_{0}_s_{1}_gs_{4}_tn_{5}_nsg_{6}",
        },
        const: {
            QMM_K: int = cols(x),
            QMM_N: int = cols(wb),
            QMM_M: int = rows(x),
        },
        bind: {
            w = read wb.codes,
            scales = read wb.scale,
            biases = read wb.offset,
            scratch = read xq,
            y = write b,
        },
        grid: [cols(wb) / int8_tile(cols(wb)), rows(x) / INT8_TILE_ROWS, 1]
            of [int8_tile(cols(wb)), 1, 1],
    },
}

// Three projections of one activation, quantized once.
scratchy_inference_macros::kernel! {
    affine_qmm_w4a8_three in "quantized_qmm_nax",
    build: crate::launch::Build::PRIMITIVES,
    symbols: {
        elem(x) = f16 => affine_w4a8_quant_f16,
        elem(x) = bf16 => affine_w4a8_quant_bf16,
    },
    stored: { wa: weight, wb: weight, wc: weight },
    claims: { a = gemm(x, wa); b = gemm(x, wb); c = gemm(x, wc) },
    shape: { a = [rows(x), cols(wa)] of elem(x), b = [rows(x), cols(wb)] of elem(x), c = [rows(x), cols(wc)] of elem(x) },
    scratch: { xq = [rows(x), cols(x) + cols(x) / INT8_CHUNK * 8] of i8 },
    const: {
        QMM_K: int = cols(x),
        QMM_M: int = rows(x),
    },
    bind: { x = read x, scratch = write xq },
    requires: D::NAX
        && int8_matmul(
            D::SIGNED_CODES,
            rows(x),
            cols(x),
            cols(wa),
            bits(cols(x), cols(wa.codes)),
            group(cols(x), cols(wa.scale))
        )
        && int8_matmul(
            D::SIGNED_CODES,
            rows(x),
            cols(x),
            cols(wb),
            bits(cols(x), cols(wb.codes)),
            group(cols(x), cols(wb.scale))
        )
        && int8_matmul(
            D::SIGNED_CODES,
            rows(x),
            cols(x),
            cols(wc),
            bits(cols(x), cols(wc.codes)),
            group(cols(x), cols(wc.scale))
        ),
    grid: [div_ceil(cols(x) / INT8_CHUNK, 16), rows(x), 1] of [128, 1, 1],
    then: {
        build: crate::launch::Build::PRIMITIVES,
        symbols: {
            (elem(x), elem(wa.scale), elem(wa.offset), elem(wa.codes),
                group(cols(x), cols(wa.scale)), int8_tile(cols(wa)),
                int8_tile(cols(wa)) / D::SIMD)
                = (f16 | bf16, f16, f16, u32, 64 | 128, 64 | 128, 2 | 4)
                => "affine_qmm_w4a8_{0}_s_{1}_gs_{4}_tn_{5}_nsg_{6}",
            (elem(x), elem(wa.scale), elem(wa.offset), elem(wa.codes),
                group(cols(x), cols(wa.scale)), int8_tile(cols(wa)),
                int8_tile(cols(wa)) / D::SIMD)
                = (f16 | bf16, bf16, bf16, u32, 64 | 128, 64 | 128, 2 | 4)
                => "affine_qmm_w4a8_{0}_s_{1}_gs_{4}_tn_{5}_nsg_{6}",
        },
        const: {
            QMM_K: int = cols(x),
            QMM_N: int = cols(wa),
            QMM_M: int = rows(x),
        },
        bind: {
            w = read wa.codes,
            scales = read wa.scale,
            biases = read wa.offset,
            scratch = read xq,
            y = write a,
        },
        grid: [cols(wa) / int8_tile(cols(wa)), rows(x) / INT8_TILE_ROWS, 1]
            of [int8_tile(cols(wa)), 1, 1],
    },
    then: {
        build: crate::launch::Build::PRIMITIVES,
        symbols: {
            (elem(x), elem(wb.scale), elem(wb.offset), elem(wb.codes),
                group(cols(x), cols(wb.scale)), int8_tile(cols(wb)),
                int8_tile(cols(wb)) / D::SIMD)
                = (f16 | bf16, f16, f16, u32, 64 | 128, 64 | 128, 2 | 4)
                => "affine_qmm_w4a8_{0}_s_{1}_gs_{4}_tn_{5}_nsg_{6}",
            (elem(x), elem(wb.scale), elem(wb.offset), elem(wb.codes),
                group(cols(x), cols(wb.scale)), int8_tile(cols(wb)),
                int8_tile(cols(wb)) / D::SIMD)
                = (f16 | bf16, bf16, bf16, u32, 64 | 128, 64 | 128, 2 | 4)
                => "affine_qmm_w4a8_{0}_s_{1}_gs_{4}_tn_{5}_nsg_{6}",
        },
        const: {
            QMM_K: int = cols(x),
            QMM_N: int = cols(wb),
            QMM_M: int = rows(x),
        },
        bind: {
            w = read wb.codes,
            scales = read wb.scale,
            biases = read wb.offset,
            scratch = read xq,
            y = write b,
        },
        grid: [cols(wb) / int8_tile(cols(wb)), rows(x) / INT8_TILE_ROWS, 1]
            of [int8_tile(cols(wb)), 1, 1],
    },
    then: {
        build: crate::launch::Build::PRIMITIVES,
        symbols: {
            (elem(x), elem(wc.scale), elem(wc.offset), elem(wc.codes),
                group(cols(x), cols(wc.scale)), int8_tile(cols(wc)),
                int8_tile(cols(wc)) / D::SIMD)
                = (f16 | bf16, f16, f16, u32, 64 | 128, 64 | 128, 2 | 4)
                => "affine_qmm_w4a8_{0}_s_{1}_gs_{4}_tn_{5}_nsg_{6}",
            (elem(x), elem(wc.scale), elem(wc.offset), elem(wc.codes),
                group(cols(x), cols(wc.scale)), int8_tile(cols(wc)),
                int8_tile(cols(wc)) / D::SIMD)
                = (f16 | bf16, bf16, bf16, u32, 64 | 128, 64 | 128, 2 | 4)
                => "affine_qmm_w4a8_{0}_s_{1}_gs_{4}_tn_{5}_nsg_{6}",
        },
        const: {
            QMM_K: int = cols(x),
            QMM_N: int = cols(wc),
            QMM_M: int = rows(x),
        },
        bind: {
            w = read wc.codes,
            scales = read wc.scale,
            biases = read wc.offset,
            scratch = read xq,
            y = write c,
        },
        grid: [cols(wc) / int8_tile(cols(wc)), rows(x) / INT8_TILE_ROWS, 1]
            of [int8_tile(cols(wc)), 1, 1],
    },
}
