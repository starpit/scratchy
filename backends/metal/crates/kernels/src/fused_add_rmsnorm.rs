// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/fused_add_rmsnorm.metal`.

// `residual += delta` in place, then `delta` overwritten with the norm of that sum.
scratchy_inference_macros::kernel! {
    add_rmsnorm in "fused_add_rmsnorm",
    symbols: {
        (elem(a), elem(w)) = (f16, f16) => fused_add_rmsnorm_f16_s_f16_specialized,
        (elem(a), elem(w)) = (bf16, f16) => fused_add_rmsnorm_bf16_s_f16_specialized,
        (elem(a), elem(w)) = (bf16, bf16) => fused_add_rmsnorm_bf16_s_bf16_specialized,
        (elem(a), elem(w)) = (f16, bf16) => fused_add_rmsnorm_f16_s_bf16_specialized,
    },
    claims: { r = add(a, b); y = rmsnorm(r, w, eps = eps) },
    const: {
        FUSED_ARN_M = rows(a),
        FUSED_ARN_HIDDEN_SIZE = cols(a),
        FUSED_ARN_EPS = eps,
        FUSED_ARN_WEIGHT_OFFSET = 0.0,
        FUSED_ARN_THREADS = clamp(next_power_of_two(cols(a)), D::SIMD, D::MAX_THREADS),
    },
    bind: { residual = write r in a, delta = write y in b, weight = read w },
    grid: [rows(a), 1, 1] of [FUSED_ARN_THREADS, 1, 1],
}
