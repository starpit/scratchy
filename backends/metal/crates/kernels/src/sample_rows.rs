// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/sample_rows.metal`.

use crate::argmax::ROW_THREADS;

// The sample of a step with rows it does not sample, which draws none. The first launch swaps
// the sampled rows' logits to the front, in their order, one thread a column; the second takes
// each one's largest, as `argmax` does.
scratchy_inference_macros::kernel! {
    argmax_sampled_rows in "sample_rows",
    symbols: {
        elem(logits) = f16 => gather_sampled_rows_f16_specialized,
        elem(logits) = bf16 => gather_sampled_rows_bf16_specialized,
    },
    state: { params: crate::state::Sampling },
    claims: { tokens = sample(logits, params) },
    shape: { tokens = [params.rows[0], 1] of u32 },
    scratch: { gathered = [rows(logits), cols(logits)] of elem(logits) },
    const: { GATHER_ROW_STRIDE = cols(logits) },
    bind: {
        rows = write gathered in logits,
        sampled = read params.rows,
        num_sampled_buf = read params.count,
    },
    requires: rows(logits) > params.rows[0] && params.which[0] == 0,
    grid: [div_ceil(cols(logits), 256), 1, 1] of [256, 1, 1],
    then in "argmax": {
        symbols: {
            elem(logits) = f16 => argmax_f16,
            elem(logits) = bf16 => argmax_bf16,
        },
        const: { ARGMAX_VOCAB = cols(logits) },
        bind: { logits = read gathered, output = write tokens, batch = read params.count },
        grid: [params.rows[0], 1, 1] of [ROW_THREADS, 1, 1],
    },
}
