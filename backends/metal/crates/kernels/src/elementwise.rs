// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/elementwise.metal`.

// `residual += delta`, in place, one thread an element. It takes no constant.
scratchy_inference_macros::kernel! {
    residual_add in "elementwise",
    symbols: {
        elem(residual) = f16 => residual_add_f16_specialized,
        elem(residual) = bf16 => residual_add_bf16_specialized,
    },
    claims: { y = add(delta, residual) },
    shape: { y = [rows(residual), cols(residual)] of elem(residual) },
    const: {},
    bind: { residual = write y in residual, delta = read delta },
    grid: [div_ceil(rows(residual) * cols(residual), 256), 1, 1] of [256, 1, 1],
    live: [residual],
}
