// SPDX-License-Identifier: Apache-2.0
//! The kernel of `shaders/logprobs.metal`.

/// The threads that scan one row: the shader's `LOGPROBS_THREADS`.
pub(crate) const ROW_THREADS: u64 = 1024;

/// The most likely tokens scored of a row: the shader's `LOGPROBS_TOP`.
pub const TOP: u64 = 20;

/// A row's slots: the token sampled from it, then its `TOP` most likely, the likeliest first.
pub const SLOTS: u64 = TOP + 1;

// The scores of a step that samples every row, one a sequence: of each row's slots, the
// log-probability, the token and its rank, one more than the logits above its own. One group
// of threads scans a row.
scratchy_inference_macros::kernel! {
    logprobs_topk in "logprobs",
    symbols: {
        elem(logits) = f16 => logprobs_topk_f16,
        elem(logits) = bf16 => logprobs_topk_bf16,
    },
    state: { params: crate::state::Sampling },
    claims: {
        top_logprobs = top_logprobs(logits, tokens, params);
        top_tokens = top_tokens(logits, tokens, params);
        top_ranks = top_ranks(logits, tokens, params)
    },
    shape: {
        top_logprobs = [params.rows[0], SLOTS] of f32,
        top_tokens = [params.rows[0], SLOTS] of u32,
        top_ranks = [params.rows[0], SLOTS] of u32,
    },
    const: { LOGPROBS_VOCAB = cols(logits) },
    bind: {
        logits = read logits,
        rows = read params.rows,
        tokens = read tokens,
        count = read params.count,
        out_logprob = write top_logprobs,
        out_token = write top_tokens,
        out_rank = write top_ranks,
    },
    requires: rows(logits) == params.rows[0],
    grid: [params.rows[0], 1, 1] of [ROW_THREADS, 1, 1],
}
