// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/silu_mul.metal`.

// A SwiGLU's activation: `silu(gate) * up`, one thread an element.
scratchy_inference_macros::kernel! {
    silu_mul in "silu_mul",
    symbols: {
        elem(gate) = f16 => silu_mul_f16,
        elem(gate) = bf16 => silu_mul_bf16,
    },
    claims: { y = mul(silu(gate), up) },
    const: {
        SILU_MUL_N = rows(gate) * cols(gate),
    },
    bind: { out = write y, gate = read gate, up = read up },
    grid: [div_ceil(rows(gate) * cols(gate), 256), 1, 1] of [256, 1, 1],
    live: [gate],
}
