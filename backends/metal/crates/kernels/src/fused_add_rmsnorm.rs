// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/fused_add_rmsnorm.metal`.

use crate::ROW_PROGRAM_ROWS;
use crate::affine::{
    INT8_CHUNK, INT8_TILE_ROWS, bits, group, int8_matmul, int8_tile, norm_holds_row,
};

// `residual += delta` in place, then `delta` overwritten with the norm of that sum: a step of
// more rows than run as a row program, or an add of gathered rows, which no row program reads.
// The add's first operand is the delta, its second the residual.
scratchy_inference_macros::kernel! {
    add_rmsnorm in "fused_add_rmsnorm",
    symbols: {
        (elem(a), elem(w)) = (f16, f16) => fused_add_rmsnorm_f16_s_f16_specialized,
        (elem(a), elem(w)) = (bf16, f16) => fused_add_rmsnorm_bf16_s_f16_specialized,
        (elem(a), elem(w)) = (bf16, bf16) => fused_add_rmsnorm_bf16_s_bf16_specialized,
        (elem(a), elem(w)) = (f16, bf16) => fused_add_rmsnorm_f16_s_bf16_specialized,
    },
    stored: { w: norm_gain },
    claims: { r = add(a, b); y = rmsnorm(r, w, eps = eps) },
    const: {
        FUSED_ARN_M = rows(a),
        FUSED_ARN_HIDDEN_SIZE = cols(a),
        FUSED_ARN_EPS = eps,
        FUSED_ARN_WEIGHT_OFFSET = 0.0,
        FUSED_ARN_THREADS = clamp(next_power_of_two(cols(a)), D::SIMD, D::MAX_THREADS),
    },
    bind: { residual = write r in b, delta = write y in a, weight = read w },
    requires: rows(a) > ROW_PROGRAM_ROWS || gathered(a) || gathered(b),
    grid: [rows(a), 1, 1] of [FUSED_ARN_THREADS, 1, 1],
    live: [a],
}

// The add and the norm of its sum whose one reader is the matrix unit's int8 matmul: the
// threadgroup that norms a row quantizes it to int8 from threadgroup memory, the bytes the
// matmul's own pre-pass would write, and the matmul follows. The normed rows overwrite the
// delta, as the plain kernel's do, and nothing else reads them.
scratchy_inference_macros::kernel! {
    add_rmsnorm_w4a8q in "fused_add_rmsnorm",
    symbols: {
        (elem(x), elem(g)) = (f16, f16) => fused_add_rmsnorm_w4a8q_f16_s_f16_specialized,
        (elem(x), elem(g)) = (bf16, f16) => fused_add_rmsnorm_w4a8q_bf16_s_f16_specialized,
        (elem(x), elem(g)) = (bf16, bf16) => fused_add_rmsnorm_w4a8q_bf16_s_bf16_specialized,
        (elem(x), elem(g)) = (f16, bf16) => fused_add_rmsnorm_w4a8q_f16_s_bf16_specialized,
    },
    stored: { g: norm_gain, w: weight },
    claims: { r = add(x, res); y = gemm(rmsnorm(r, g, eps = eps), w) },
    shape: { y = [rows(x), cols(w)] of elem(x) },
    scratch: {
        normed = [rows(x), cols(x)] of elem(x),
        xq = [rows(x), cols(x) + cols(x) / INT8_CHUNK * 8] of i8,
    },
    const: {
        FUSED_ARN_M = rows(x),
        FUSED_ARN_HIDDEN_SIZE = cols(x),
        FUSED_ARN_EPS = eps,
        FUSED_ARN_WEIGHT_OFFSET = 0.0,
        FUSED_ARN_THREADS = clamp(next_power_of_two(cols(x)), D::SIMD, D::MAX_THREADS),
        FUSED_ARN_W4A8_ROWS = rows(x),
    },
    bind: {
        residual = write r in res,
        delta = write normed in x,
        weight = read g,
        scratch = write xq,
    },
    requires: D::NAX
        && norm_holds_row(cols(x), FUSED_ARN_THREADS)
        && int8_matmul(
            D::SIGNED_CODES,
            rows(x),
            cols(x),
            cols(w),
            bits(cols(x), cols(w.codes)),
            group(cols(x), cols(w.scale))
        ),
    grid: [rows(x), 1, 1] of [FUSED_ARN_THREADS, 1, 1],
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

// The same add and norm read by two projections.
scratchy_inference_macros::kernel! {
    add_rmsnorm_w4a8q_pair in "fused_add_rmsnorm",
    symbols: {
        (elem(x), elem(g)) = (f16, f16) => fused_add_rmsnorm_w4a8q_f16_s_f16_specialized,
        (elem(x), elem(g)) = (bf16, f16) => fused_add_rmsnorm_w4a8q_bf16_s_f16_specialized,
        (elem(x), elem(g)) = (bf16, bf16) => fused_add_rmsnorm_w4a8q_bf16_s_bf16_specialized,
        (elem(x), elem(g)) = (f16, bf16) => fused_add_rmsnorm_w4a8q_f16_s_bf16_specialized,
    },
    stored: { g: norm_gain, wa: weight, wb: weight },
    claims: { r = add(x, res); a = gemm(rmsnorm(r, g, eps = eps), wa); b = gemm(rmsnorm(r, g, eps = eps), wb) },
    shape: { a = [rows(x), cols(wa)] of elem(x), b = [rows(x), cols(wb)] of elem(x) },
    scratch: {
        normed = [rows(x), cols(x)] of elem(x),
        xq = [rows(x), cols(x) + cols(x) / INT8_CHUNK * 8] of i8,
    },
    const: {
        FUSED_ARN_M = rows(x),
        FUSED_ARN_HIDDEN_SIZE = cols(x),
        FUSED_ARN_EPS = eps,
        FUSED_ARN_WEIGHT_OFFSET = 0.0,
        FUSED_ARN_THREADS = clamp(next_power_of_two(cols(x)), D::SIMD, D::MAX_THREADS),
        FUSED_ARN_W4A8_ROWS = rows(x),
    },
    bind: {
        residual = write r in res,
        delta = write normed in x,
        weight = read g,
        scratch = write xq,
    },
    requires: D::NAX
        && norm_holds_row(cols(x), FUSED_ARN_THREADS)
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
    grid: [rows(x), 1, 1] of [FUSED_ARN_THREADS, 1, 1],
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

// The same add and norm read by three projections.
scratchy_inference_macros::kernel! {
    add_rmsnorm_w4a8q_three in "fused_add_rmsnorm",
    symbols: {
        (elem(x), elem(g)) = (f16, f16) => fused_add_rmsnorm_w4a8q_f16_s_f16_specialized,
        (elem(x), elem(g)) = (bf16, f16) => fused_add_rmsnorm_w4a8q_bf16_s_f16_specialized,
        (elem(x), elem(g)) = (bf16, bf16) => fused_add_rmsnorm_w4a8q_bf16_s_bf16_specialized,
        (elem(x), elem(g)) = (f16, bf16) => fused_add_rmsnorm_w4a8q_f16_s_bf16_specialized,
    },
    stored: { g: norm_gain, wa: weight, wb: weight, wc: weight },
    claims: { r = add(x, res); a = gemm(rmsnorm(r, g, eps = eps), wa); b = gemm(rmsnorm(r, g, eps = eps), wb); c = gemm(rmsnorm(r, g, eps = eps), wc) },
    shape: { a = [rows(x), cols(wa)] of elem(x), b = [rows(x), cols(wb)] of elem(x), c = [rows(x), cols(wc)] of elem(x) },
    scratch: {
        normed = [rows(x), cols(x)] of elem(x),
        xq = [rows(x), cols(x) + cols(x) / INT8_CHUNK * 8] of i8,
    },
    const: {
        FUSED_ARN_M = rows(x),
        FUSED_ARN_HIDDEN_SIZE = cols(x),
        FUSED_ARN_EPS = eps,
        FUSED_ARN_WEIGHT_OFFSET = 0.0,
        FUSED_ARN_THREADS = clamp(next_power_of_two(cols(x)), D::SIMD, D::MAX_THREADS),
        FUSED_ARN_W4A8_ROWS = rows(x),
    },
    bind: {
        residual = write r in res,
        delta = write normed in x,
        weight = read g,
        scratch = write xq,
    },
    requires: D::NAX
        && norm_holds_row(cols(x), FUSED_ARN_THREADS)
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
    grid: [rows(x), 1, 1] of [FUSED_ARN_THREADS, 1, 1],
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
