// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/argmax.metal`.

/// The threads that scan one row.
pub(crate) const ROW_THREADS: u64 = 1024;

// The sample of a step that samples every row, one a sequence, and draws none: each row's
// largest logit, the smallest index among equal ones. One group of threads scans a row.
scratchy_inference_macros::kernel! {
    argmax in "argmax",
    symbols: {
        elem(logits) = f16 => argmax_f16,
        elem(logits) = bf16 => argmax_bf16,
    },
    state: { params: crate::state::Sampling },
    claims: { tokens = sample(logits, params) },
    shape: { tokens = [params.rows[0], 1] of u32 },
    const: { ARGMAX_VOCAB = cols(logits) },
    bind: { logits = read logits, output = write tokens, batch = read params.count },
    requires: rows(logits) == params.rows[0] && params.which[0] == 0,
    grid: [params.rows[0], 1, 1] of [ROW_THREADS, 1, 1],
}
