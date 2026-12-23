// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/rmsnorm.metal`.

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
}
