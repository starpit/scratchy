// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/sampling.metal`: the rows of a step drawn from their distributions.
//!
//! A step's sampled rows first take their largest logit, as `argmax` writes it. Six launches
//! then draw each drawn row's token over that one:
//! - the row's logits, penalized, as `f32`, and each slice's largest and its sum;
//! - the row's largest and sum, each probability by its bits, and the first histogram of
//!   them;
//! - two rounds that each pick a digit of the threshold the row's top-k keeps and histogram
//!   the next;
//! - the last digit, the floor of min-p, and each slice's tokens above the threshold and at
//!   it;
//! - a row's candidates sorted, cut at its nucleus, and one drawn by the row's uniform.
//!
//! Every launch but the last runs a row as slices of the vocabulary, one group of threads a
//! slice. The source reads the slices of a row, the drawn rows and each history's length from
//! a buffer, `consts`: it is the point's, placed once (`state::SamplingConsts`), so no step
//! can hand a launch no slices, which its loops would never end over.

use crate::argmax::ROW_THREADS;

/// The threads of one group: `SAMPLING_BLOCK_SIZE`.
const BLOCK: u64 = 256;
/// The lanes the last launch gives a row's slices, one each: `WARP_SIZE`.
const LANES: u64 = 32;
/// The candidates a row is drawn among, at most: `MAX_CANDIDATES`.
pub const CANDIDATES: u64 = 1024;
/// The words of a round's histogram, and the rounds: `DESCENT_BUCKETS` and `DESCENT_ROUNDS`.
const BUCKETS: u64 = 2048;
const ROUNDS: u64 = 3;

/// The words of a drawn row's record: `ROW_STATE_LEN`. The host writes a row's temperature,
/// its top-k, its top-p, its min-p, its uniform and the most tokens its top-k keeps, each by
/// its bits at its word; the kernels write the rest.
pub const RECORD: u64 = 16;
pub const RECORD_TEMPERATURE: usize = 0;
pub const RECORD_TOP_K: usize = 3;
pub const RECORD_TOP_P: usize = 4;
pub const RECORD_MIN_P: usize = 5;
pub const RECORD_UNIFORM: usize = 6;
pub const RECORD_KEPT: usize = 8;

/// The slices a row of `drawn` rows is cut in: the rows share the lanes of the last launch,
/// which holds one slice a lane, and a row is at least one slice.
pub(crate) const fn slices(drawn: u64) -> u64 {
    let rows = if drawn == 0 { 1 } else { drawn };
    let slices = LANES / rows;
    if slices == 0 { 1 } else { slices }
}

/// Entry `at` of what the kernels read of a point: a row's slices, the drawn rows, and the
/// tokens of the generated history and of the prompt's a row's penalties read.
pub(crate) const fn consts(at: u64, drawn: u64, history: u64) -> u64 {
    [slices(drawn), drawn, history, history][at as usize]
}

/// The rows whose history is counted: the drawn ones where their penalties read one.
pub(crate) const fn penalized(drawn: u64, history: u64) -> u64 {
    if history == 0 { 0 } else { drawn }
}

// The sample of a step that samples every row, one a sequence, with rows drawn among them.
scratchy_inference_macros::kernel! {
    drawn in "argmax",
    symbols: {
        elem(logits) = f16 => argmax_f16,
        elem(logits) = bf16 => argmax_bf16,
    },
    state: { params: crate::state::Sampling },
    claims: { tokens = sample(logits, params) },
    shape: { tokens = [params.rows[0], 1] of u32 },
    scratch: {
        probs = [params.which[0], cols(logits)] of f32,
        partials = [params.which[0] * slices(params.which[0]), 3] of u32,
        histogram = [params.which[0], ROUNDS * BUCKETS] of u32,
        counts = [params.which[0] * slices(params.which[0]), 4] of u32,
        staged = [params.which[0] * slices(params.which[0]), 4 * CANDIDATES] of u32,
    },
    const: { ARGMAX_VOCAB = cols(logits) },
    bind: { logits = read logits, output = write tokens, batch = read params.count },
    requires: rows(logits) == params.rows[0] && params.which[0] > 0 && D::SIMD == LANES,
    grid: [params.rows[0], 1, 1] of [ROW_THREADS, 1, 1],
    then in "sampling": {
        symbols: {
            elem(logits) = f16 => sample_softmax_reduce_f16,
            elem(logits) = bf16 => sample_softmax_reduce_bf16,
        },
        const: { SAMPLER_VOCAB = cols(logits) },
        bind: {
            scratch = write probs,
            logits = read logits,
            row_indices = read params.which,
            output_token_ids = read params.generated,
            prompt_token_ids = read params.prompt,
            rep_penalties = read params.repetition,
            freq_penalties = read params.frequency,
            pres_penalties = read params.presence,
            row_state = read params.row,
            partials = write partials,
            consts = read params.consts,
            hist = write histogram,
            penalty_counts = write params.seen,
        },
        grid: [params.which[0] * slices(params.which[0]), 1, 1] of [BLOCK, 1, 1],
    },
    then in "sampling": {
        symbols: { elem(logits) = f16 | bf16 => "sample_softmax_materialize" },
        const: { SAMPLER_VOCAB = cols(logits) },
        bind: {
            logits_all = write probs,
            partials = read partials,
            row_state = write params.row,
            hist = write histogram,
            consts = read params.consts,
        },
        grid: [params.which[0] * slices(params.which[0]), 1, 1] of [BLOCK, 1, 1],
    },
    then in "sampling": {
        symbols: { elem(logits) = f16 | bf16 => "sample_descent_round_1" },
        const: { SAMPLER_VOCAB = cols(logits) },
        bind: {
            prob_bits = read probs,
            hist = write histogram,
            row_state = write params.row,
            consts = read params.consts,
        },
        grid: [params.which[0] * slices(params.which[0]), 1, 1] of [BLOCK, 1, 1],
    },
    then in "sampling": {
        symbols: { elem(logits) = f16 | bf16 => "sample_descent_round_2" },
        const: { SAMPLER_VOCAB = cols(logits) },
        bind: {
            prob_bits = read probs,
            hist = write histogram,
            row_state = write params.row,
            consts = read params.consts,
        },
        grid: [params.which[0] * slices(params.which[0]), 1, 1] of [BLOCK, 1, 1],
    },
    then in "sampling": {
        symbols: { elem(logits) = f16 | bf16 => "sample_count_compact" },
        const: { SAMPLER_VOCAB = cols(logits) },
        bind: {
            prob_bits = read probs,
            hist = read histogram,
            counts = write counts,
            staging = write staged,
            row_state = write params.row,
            consts = read params.consts,
        },
        grid: [params.which[0] * slices(params.which[0]), 1, 1] of [BLOCK, 1, 1],
    },
    then in "sampling": {
        symbols: { elem(logits) = f16 | bf16 => "sample_finalize" },
        const: { SAMPLER_VOCAB = cols(logits) },
        bind: {
            staging = read staged,
            counts = read counts,
            row_state = read params.row,
            prob_bits = read probs,
            row_indices = read params.which,
            tokens = write tokens,
            consts = read params.consts,
        },
        grid: [params.which[0], 1, 1] of [BLOCK, 1, 1],
    },
}

// The sample of a step with rows it does not sample, with rows drawn among the sampled ones:
// the sampled rows' logits are swapped to the front first, as `argmax_sampled_rows` does, and
// a drawn row is read there.
scratchy_inference_macros::kernel! {
    drawn_sampled_rows in "sample_rows",
    symbols: {
        elem(logits) = f16 => gather_sampled_rows_f16_specialized,
        elem(logits) = bf16 => gather_sampled_rows_bf16_specialized,
    },
    state: { params: crate::state::Sampling },
    claims: { tokens = sample(logits, params) },
    shape: { tokens = [params.rows[0], 1] of u32 },
    scratch: {
        gathered = [rows(logits), cols(logits)] of elem(logits),
        probs = [params.which[0], cols(logits)] of f32,
        partials = [params.which[0] * slices(params.which[0]), 3] of u32,
        histogram = [params.which[0], ROUNDS * BUCKETS] of u32,
        counts = [params.which[0] * slices(params.which[0]), 4] of u32,
        staged = [params.which[0] * slices(params.which[0]), 4 * CANDIDATES] of u32,
    },
    const: { GATHER_ROW_STRIDE = cols(logits) },
    bind: {
        rows = write gathered in logits,
        sampled = read params.rows,
        num_sampled_buf = read params.count,
    },
    requires: rows(logits) > params.rows[0] && params.which[0] > 0 && D::SIMD == LANES,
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
    then in "sampling": {
        symbols: {
            elem(logits) = f16 => sample_softmax_reduce_f16,
            elem(logits) = bf16 => sample_softmax_reduce_bf16,
        },
        const: { SAMPLER_VOCAB = cols(logits) },
        bind: {
            scratch = write probs,
            logits = read gathered,
            row_indices = read params.which,
            output_token_ids = read params.generated,
            prompt_token_ids = read params.prompt,
            rep_penalties = read params.repetition,
            freq_penalties = read params.frequency,
            pres_penalties = read params.presence,
            row_state = read params.row,
            partials = write partials,
            consts = read params.consts,
            hist = write histogram,
            penalty_counts = write params.seen,
        },
        grid: [params.which[0] * slices(params.which[0]), 1, 1] of [BLOCK, 1, 1],
    },
    then in "sampling": {
        symbols: { elem(logits) = f16 | bf16 => "sample_softmax_materialize" },
        const: { SAMPLER_VOCAB = cols(logits) },
        bind: {
            logits_all = write probs,
            partials = read partials,
            row_state = write params.row,
            hist = write histogram,
            consts = read params.consts,
        },
        grid: [params.which[0] * slices(params.which[0]), 1, 1] of [BLOCK, 1, 1],
    },
    then in "sampling": {
        symbols: { elem(logits) = f16 | bf16 => "sample_descent_round_1" },
        const: { SAMPLER_VOCAB = cols(logits) },
        bind: {
            prob_bits = read probs,
            hist = write histogram,
            row_state = write params.row,
            consts = read params.consts,
        },
        grid: [params.which[0] * slices(params.which[0]), 1, 1] of [BLOCK, 1, 1],
    },
    then in "sampling": {
        symbols: { elem(logits) = f16 | bf16 => "sample_descent_round_2" },
        const: { SAMPLER_VOCAB = cols(logits) },
        bind: {
            prob_bits = read probs,
            hist = write histogram,
            row_state = write params.row,
            consts = read params.consts,
        },
        grid: [params.which[0] * slices(params.which[0]), 1, 1] of [BLOCK, 1, 1],
    },
    then in "sampling": {
        symbols: { elem(logits) = f16 | bf16 => "sample_count_compact" },
        const: { SAMPLER_VOCAB = cols(logits) },
        bind: {
            prob_bits = read probs,
            hist = read histogram,
            counts = write counts,
            staging = write staged,
            row_state = write params.row,
            consts = read params.consts,
        },
        grid: [params.which[0] * slices(params.which[0]), 1, 1] of [BLOCK, 1, 1],
    },
    then in "sampling": {
        symbols: { elem(logits) = f16 | bf16 => "sample_finalize" },
        const: { SAMPLER_VOCAB = cols(logits) },
        bind: {
            staging = read staged,
            counts = read counts,
            row_state = read params.row,
            prob_bits = read probs,
            row_indices = read params.which,
            tokens = write tokens,
            consts = read params.consts,
        },
        grid: [params.which[0], 1, 1] of [BLOCK, 1, 1],
    },
}
