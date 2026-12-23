// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/rmsnorm.metal`.

use crate::affine::{
    INT8_CHUNK, INT8_TILE_ROWS, bits, group, int8_matmul, int8_tile, norm_holds_row,
};

scratchy_inference_macros::kernel! {
    rmsnorm in "rmsnorm",
    symbols: {
        (elem(x), elem(w)) = (f16, f16) => rmsnorm_f16_s_f16_specialized,
        (elem(x), elem(w)) = (bf16, f16) => rmsnorm_bf16_s_f16_specialized,
        (elem(x), elem(w)) = (bf16, bf16) => rmsnorm_bf16_s_bf16_specialized,
        (elem(x), elem(w)) = (f16, bf16) => rmsnorm_f16_s_bf16_specialized,
    },
    stored: { w: norm_gain },
    claims: { y = rmsnorm(x, w, eps = eps) },
    const: {
        RMSNORM_M = rows(x),
        RMSNORM_HIDDEN_SIZE = cols(x),
        RMSNORM_EPS = eps,
        RMSNORM_WEIGHT_OFFSET = 0.0,
        RMSNORM_THREADS = clamp(next_power_of_two(cols(x)), D::SIMD, D::MAX_THREADS),
    },
    bind: { output = write y, input = read x, weight = read w },
    grid: [rows(x), 1, 1] of [RMSNORM_THREADS, 1, 1],
    live: [x],
}

// A norm whose one reader is the matrix unit's int8 matmul: the threadgroup that norms a row
// keeps it, as stored, in threadgroup memory and quantizes it from there to int8, the bytes
// the matmul's own pre-pass would write from the stored row. The matmul follows.
scratchy_inference_macros::kernel! {
    rmsnorm_w4a8q in "rmsnorm",
    symbols: {
        (elem(x), elem(g)) = (f16, f16) => rmsnorm_w4a8q_f16_s_f16_specialized,
        (elem(x), elem(g)) = (bf16, f16) => rmsnorm_w4a8q_bf16_s_f16_specialized,
        (elem(x), elem(g)) = (bf16, bf16) => rmsnorm_w4a8q_bf16_s_bf16_specialized,
        (elem(x), elem(g)) = (f16, bf16) => rmsnorm_w4a8q_f16_s_bf16_specialized,
    },
    stored: { g: norm_gain, w: weight },
    claims: { y = gemm(rmsnorm(x, g, eps = eps), w) },
    shape: { y = [rows(x), cols(w)] of elem(x) },
    scratch: {
        normed = [rows(x), cols(x)] of elem(x),
        xq = [rows(x), cols(x) + cols(x) / INT8_CHUNK * 8] of i8,
    },
    const: {
        RMSNORM_M = rows(x),
        RMSNORM_HIDDEN_SIZE = cols(x),
        RMSNORM_EPS = eps,
        RMSNORM_WEIGHT_OFFSET = 0.0,
        RMSNORM_THREADS = clamp(next_power_of_two(cols(x)), D::SIMD, D::MAX_THREADS),
        RMSNORM_W4A8_ROWS = rows(x),
    },
    bind: { output = write normed, input = read x, weight = read g, scratch = write xq },
    requires: D::NAX
        && norm_holds_row(cols(x), RMSNORM_THREADS)
        && int8_matmul(
            D::SIGNED_CODES,
            rows(x),
            cols(x),
            cols(w),
            bits(cols(x), cols(w.codes)),
            group(cols(x), cols(w.scale))
        ),
    grid: [rows(x), 1, 1] of [RMSNORM_THREADS, 1, 1],
    live: [x],
    then in "quantized_qmm_nax": {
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
        live: [_, x],
    },
}

// The same norm read by two projections, each a matmul of the one quantized activation.
scratchy_inference_macros::kernel! {
    rmsnorm_w4a8q_pair in "rmsnorm",
    symbols: {
        (elem(x), elem(g)) = (f16, f16) => rmsnorm_w4a8q_f16_s_f16_specialized,
        (elem(x), elem(g)) = (bf16, f16) => rmsnorm_w4a8q_bf16_s_f16_specialized,
        (elem(x), elem(g)) = (bf16, bf16) => rmsnorm_w4a8q_bf16_s_bf16_specialized,
        (elem(x), elem(g)) = (f16, bf16) => rmsnorm_w4a8q_f16_s_bf16_specialized,
    },
    stored: { g: norm_gain, wa: weight, wb: weight },
    claims: { a = gemm(rmsnorm(x, g, eps = eps), wa); b = gemm(rmsnorm(x, g, eps = eps), wb) },
    shape: { a = [rows(x), cols(wa)] of elem(x), b = [rows(x), cols(wb)] of elem(x) },
    scratch: {
        normed = [rows(x), cols(x)] of elem(x),
        xq = [rows(x), cols(x) + cols(x) / INT8_CHUNK * 8] of i8,
    },
    const: {
        RMSNORM_M = rows(x),
        RMSNORM_HIDDEN_SIZE = cols(x),
        RMSNORM_EPS = eps,
        RMSNORM_WEIGHT_OFFSET = 0.0,
        RMSNORM_THREADS = clamp(next_power_of_two(cols(x)), D::SIMD, D::MAX_THREADS),
        RMSNORM_W4A8_ROWS = rows(x),
    },
    bind: { output = write normed, input = read x, weight = read g, scratch = write xq },
    requires: D::NAX
        && norm_holds_row(cols(x), RMSNORM_THREADS)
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
    grid: [rows(x), 1, 1] of [RMSNORM_THREADS, 1, 1],
    live: [x],
    then in "quantized_qmm_nax": {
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
        live: [_, x],
    },
    then in "quantized_qmm_nax": {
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
        live: [_, x],
    },
}

// The same norm read by three projections.
scratchy_inference_macros::kernel! {
    rmsnorm_w4a8q_three in "rmsnorm",
    symbols: {
        (elem(x), elem(g)) = (f16, f16) => rmsnorm_w4a8q_f16_s_f16_specialized,
        (elem(x), elem(g)) = (bf16, f16) => rmsnorm_w4a8q_bf16_s_f16_specialized,
        (elem(x), elem(g)) = (bf16, bf16) => rmsnorm_w4a8q_bf16_s_bf16_specialized,
        (elem(x), elem(g)) = (f16, bf16) => rmsnorm_w4a8q_f16_s_bf16_specialized,
    },
    stored: { g: norm_gain, wa: weight, wb: weight, wc: weight },
    claims: { a = gemm(rmsnorm(x, g, eps = eps), wa); b = gemm(rmsnorm(x, g, eps = eps), wb); c = gemm(rmsnorm(x, g, eps = eps), wc) },
    shape: { a = [rows(x), cols(wa)] of elem(x), b = [rows(x), cols(wb)] of elem(x), c = [rows(x), cols(wc)] of elem(x) },
    scratch: {
        normed = [rows(x), cols(x)] of elem(x),
        xq = [rows(x), cols(x) + cols(x) / INT8_CHUNK * 8] of i8,
    },
    const: {
        RMSNORM_M = rows(x),
        RMSNORM_HIDDEN_SIZE = cols(x),
        RMSNORM_EPS = eps,
        RMSNORM_WEIGHT_OFFSET = 0.0,
        RMSNORM_THREADS = clamp(next_power_of_two(cols(x)), D::SIMD, D::MAX_THREADS),
        RMSNORM_W4A8_ROWS = rows(x),
    },
    bind: { output = write normed, input = read x, weight = read g, scratch = write xq },
    requires: D::NAX
        && norm_holds_row(cols(x), RMSNORM_THREADS)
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
    grid: [rows(x), 1, 1] of [RMSNORM_THREADS, 1, 1],
    live: [x],
    then in "quantized_qmm_nax": {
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
        live: [_, x],
    },
    then in "quantized_qmm_nax": {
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
        live: [_, x],
    },
    then in "quantized_qmm_nax": {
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
        live: [_, x],
    },
}
