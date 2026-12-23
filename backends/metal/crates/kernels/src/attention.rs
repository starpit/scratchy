// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/attention.metal`.
//!
//! A row of a step of several finds its sequence by walking the step's bounds until one is
//! past it (`while (cu_seqlens_q[seq_idx + 1] <= row)`), so the walk ends only where the
//! bounds end at the rows the launch's grid runs. That is the launch's law (`holds`), and
//! where it holds the launch builds:
//!
//! ```no_run
//! use scratchy_models::llama::{Checkpoint, Smollm2_135m as C};
//! use scratchy_target_metal_kernels::attention::AttentionDecodeRowsThen;
//! use scratchy_target_metal_kernels::state::{BlocksFacts, KvFacts, PositionsFacts, SlotsFacts};
//! use scratchy_target_metal_kernels::{AppleGpu, Cols, Kernel, Rows, Value};
//! /// A value of a step of eight rows, all of which it runs.
//! struct Of<const COLS: u64>;
//! impl<const COLS: u64> Value for Of<COLS> {
//!     type Elem = <C as Checkpoint>::Elem;
//!     const ROWS: Rows = Rows::new(8);
//!     const COLS: Cols = Cols::new(COLS);
//! }
//! /// The step's values, its bounds ending at `LIVE` rows.
//! struct At<const LIVE: u64>;
//! impl<const LIVE: u64> PositionsFacts for At<LIVE> {
//!     const TOKENS: u64 = 8;
//! }
//! impl<const LIVE: u64> SlotsFacts for At<LIVE> {
//!     const TOKENS: u64 = 8;
//! }
//! impl<const LIVE: u64> BlocksFacts for At<LIVE> {
//!     const LIVE: u64 = LIVE;
//!     const SEQUENCES: u64 = 1;
//!     const SEQUENCE_PAGES: u64 = 128;
//!     const REACHED: u64 = 128 * 16;
//!     const PAGE_ROWS: u64 = 16;
//! }
//! impl<const LIVE: u64> KvFacts for At<LIVE> {
//!     const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
//!     const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
//!     const HEAD_DIM: u64 = C::HEAD_DIM;
//!     type Act = <C as Checkpoint>::Elem;
//!     const PAGE_ROWS: u64 = 16;
//!     const SEQUENCE_PAGES: u64 = 128;
//!     const SEQUENCES: u64 = 1;
//! }
//! /// The launch that scores each row: the queries, the positions, the rope table, the keys,
//! /// the state, the values, the slots and the blocks; then what the kernel writes.
//! type Scored<S> = AttentionDecodeRowsThen<
//!     Of<576>, S, Of<64>, Of<192>, S, Of<192>, S, S,
//!     Of<576>, Of<192>, Of<576>, Of<4752>, AppleGpu<17, false>,
//! >;
//! const _: [u64; 3] = <Scored<At<8>> as Kernel>::GRID.instances();
//! ```
//!
//! Where the bounds end short of the rows the grid runs, here at four of eight, the walk of
//! rows 4 to 7 would never end, and the launch does not build:
//!
//! ```compile_fail,E0080
//! use scratchy_models::llama::{Checkpoint, Smollm2_135m as C};
//! use scratchy_target_metal_kernels::attention::AttentionDecodeRowsThen;
//! use scratchy_target_metal_kernels::state::{BlocksFacts, KvFacts, PositionsFacts, SlotsFacts};
//! use scratchy_target_metal_kernels::{AppleGpu, Cols, Kernel, Rows, Value};
//! /// A value of a step of eight rows, all of which it runs.
//! struct Of<const COLS: u64>;
//! impl<const COLS: u64> Value for Of<COLS> {
//!     type Elem = <C as Checkpoint>::Elem;
//!     const ROWS: Rows = Rows::new(8);
//!     const COLS: Cols = Cols::new(COLS);
//! }
//! /// The step's values, its bounds ending at `LIVE` rows.
//! struct At<const LIVE: u64>;
//! impl<const LIVE: u64> PositionsFacts for At<LIVE> {
//!     const TOKENS: u64 = 8;
//! }
//! impl<const LIVE: u64> SlotsFacts for At<LIVE> {
//!     const TOKENS: u64 = 8;
//! }
//! impl<const LIVE: u64> BlocksFacts for At<LIVE> {
//!     const LIVE: u64 = LIVE;
//!     const SEQUENCES: u64 = 1;
//!     const SEQUENCE_PAGES: u64 = 128;
//!     const REACHED: u64 = 128 * 16;
//!     const PAGE_ROWS: u64 = 16;
//! }
//! impl<const LIVE: u64> KvFacts for At<LIVE> {
//!     const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
//!     const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
//!     const HEAD_DIM: u64 = C::HEAD_DIM;
//!     type Act = <C as Checkpoint>::Elem;
//!     const PAGE_ROWS: u64 = 16;
//!     const SEQUENCE_PAGES: u64 = 128;
//!     const SEQUENCES: u64 = 1;
//! }
//! /// The launch that scores each row: the queries, the positions, the rope table, the keys,
//! /// the state, the values, the slots and the blocks; then what the kernel writes.
//! type Scored<S> = AttentionDecodeRowsThen<
//!     Of<576>, S, Of<64>, Of<192>, S, Of<192>, S, S,
//!     Of<576>, Of<192>, Of<576>, Of<4752>, AppleGpu<17, false>,
//! >;
//! const _: [u64; 3] = <Scored<At<4>> as Kernel>::GRID.instances();
//! ```

use crate::state::{
    CHUNK_PAGES, CODEC_MAX_CODE, CODEC_MIN_CODE, CODEC_SIGN_LAST_SHIFT, CODEC_SIGN_MUL_1,
    CODEC_SIGN_MUL_2, CODEC_SIGN_SEED, CODEC_SIGN_SHIFT_1, CODEC_SIGN_SHIFT_2,
};
use crate::{CODED_HEAD_MAX, CODED_HEAD_MIN};

/// The stored keys one split of a sequence scores, and the most splits a sequence is scored in.
const SPLIT_KEYS: u64 = 256;
const MAX_SPLITS: u64 = 16;

/// The most rows a step is attended in over coded keys whatever its sequences: above it only a
/// step of one row a sequence is.
const VERIFY_ROWS: u64 = 32;

/// Whether a rotation's pair sits in one lane's registers: the pairs are a head's two halves,
/// and a lane holds an even count of 32-element runs.
const fn coresident(rot_dim: u64, head_dim: u64) -> u64 {
    (rot_dim == head_dim && (head_dim / 32).is_multiple_of(2)) as u64
}

/// The query heads of a KV head that one threadgroup serves: the most, up to eight, that divide
/// them evenly.
const fn decode_heads(group: u64) -> u64 {
    let mut heads = if group < 8 { group } else { 8 };
    while !group.is_multiple_of(heads) {
        heads -= 1;
    }
    heads
}

// One row a sequence, attended over coded keys, with its own key written on the way. The first
// launch ropes the query where it reads it and the key where it stages it, writes the row's
// keys and values to their slot, staged and coded, and scores the sequence's stored keys from
// their codes in splits, one threadgroup more than the splits writing the row. Each split
// leaves a head's maximum, its sum and its unnormalized output; the second launch combines
// them into the output. A key the scheduler stored unrotated is roped where it is read.
scratchy_inference_macros::kernel! {
    attention_decode_roped in "attention",
    symbols: {
        elem(q) = f16 => attention_decode_gqa_int8_f16_specialized,
        elem(q) = bf16 => attention_decode_gqa_int8_bf16_specialized,
    },
    state: {
        kv: crate::state::Kv => next,
        positions: crate::state::Positions,
        slots: crate::state::Slots,
        blocks: crate::state::Blocks,
    },
    claims: {
        next = append(kv, rope(k, positions, table), v, slots);
        attn = attention(rope(q, positions, table), next, blocks)
    },
    shape: { attn = [rows(q), cols(q)] of elem(q) },
    scratch: {
        partials = [
            rows(q),
            cols(q) / kv.keys[1]
                * clamp(div_ceil(kv.sequence * kv.page, SPLIT_KEYS), 1, MAX_SPLITS)
                * (kv.keys[1] + 2)
        ] of f32,
    },
    const: {
        KV_SIGN_SEED: ulong = CODEC_SIGN_SEED,
        KV_SIGN_SHIFT_1 = CODEC_SIGN_SHIFT_1,
        KV_SIGN_MUL_1: ulong = CODEC_SIGN_MUL_1,
        KV_SIGN_SHIFT_2 = CODEC_SIGN_SHIFT_2,
        KV_SIGN_MUL_2: ulong = CODEC_SIGN_MUL_2,
        KV_SIGN_LAST_SHIFT = CODEC_SIGN_LAST_SHIFT,
        KV_MAX_CODE: float = CODEC_MAX_CODE,
        KV_MIN_CODE: float = CODEC_MIN_CODE,
        KV_MIN_HEAD_DIM = CODED_HEAD_MIN,
        KV_MAX_HEAD_DIM = CODED_HEAD_MAX,
        ATTN_HEAD_DIM = kv.keys[1],
        ATTN_NUM_Q_HEADS = cols(q) / kv.keys[1],
        ATTN_NUM_KV_HEADS = kv.keys[0],
        ATTN_SCALE_FC = rsqrt(kv.keys[1]),
        ATTN_BLOCK_SIZE = kv.page,
        ATTN_MAX_BLOCKS_PER_SEQ = kv.sequence,
        ATTN_BLOCKS_PER_CHUNK = 0,
        ATTN_WINDOW: int = 0,
        ATTN_ROT_DIM = cols(table),
        ATTN_PAIR_OFF = cols(table) / 2,
        ATTN_ROPE_ON_READ = 1,
        ATTN_PAIR_CORESIDENT = coresident(cols(table), kv.keys[1]),
        ATTN_KV_INT8 = 1,
        ATTN_SPLITS_FC = clamp(div_ceil(kv.sequence * kv.page, SPLIT_KEYS), 1, MAX_SPLITS),
        ATTN_COMBINE_GROUPS_FC = min(kv.keys[1] / 32, 4),
        ATTN_DECODE_HEADS_FC = decode_heads(cols(q) / kv.keys[1] / kv.keys[0]),
        ATTN_DECODE_SG = kv.keys[1] / 64,
        ATTN_FOLD_ROT_DIM = cols(table),
        ATTN_FOLD_PAIR_OFF = cols(table) / 2,
    },
    bind: {
        q @ 1 = read q,
        seq_used_k = read blocks.used,
        block_table = read blocks.pages,
        k_cache = write next.keys.staged,
        v_cache = write next.values.staged,
        cos_sin = read table,
        kv_codes_k = write next.keys.codes,
        kv_codes_v = write next.values.codes,
        kv_scales_k = write next.keys.scales,
        kv_scales_v = write next.values.scales,
        slot_mapping @ 13 = read slots.rows,
        attn_partials @ 16 = write partials,
        fold_k = read k,
        fold_v = read v,
        positions = read positions.at,
        fold_cos_sin @ 21 = read table,
    },
    requires: rows(q) == 1
        && kv.keys[1] >= CODED_HEAD_MIN
        && kv.keys[1] <= CODED_HEAD_MAX
        && next_power_of_two(kv.keys[1]) == kv.keys[1],
    grid: [rows(q), cols(q) / kv.keys[1] / ATTN_DECODE_HEADS_FC, ATTN_SPLITS_FC + 1]
        of [kv.keys[1], 1, 1],
    then: {
        symbols: {
            elem(q) = f16 => attention_via_cache_v2_combine_f16_specialized,
            elem(q) = bf16 => attention_via_cache_v2_combine_bf16_specialized,
        },
        const: {
            KV_SIGN_SEED: ulong = CODEC_SIGN_SEED,
            KV_SIGN_SHIFT_1 = CODEC_SIGN_SHIFT_1,
            KV_SIGN_MUL_1: ulong = CODEC_SIGN_MUL_1,
            KV_SIGN_SHIFT_2 = CODEC_SIGN_SHIFT_2,
            KV_SIGN_MUL_2: ulong = CODEC_SIGN_MUL_2,
            KV_SIGN_LAST_SHIFT = CODEC_SIGN_LAST_SHIFT,
            KV_MAX_CODE: float = CODEC_MAX_CODE,
            KV_MIN_CODE: float = CODEC_MIN_CODE,
            KV_MIN_HEAD_DIM = CODED_HEAD_MIN,
            KV_MAX_HEAD_DIM = CODED_HEAD_MAX,
            ATTN_HEAD_DIM = kv.keys[1],
            ATTN_NUM_Q_HEADS = cols(q) / kv.keys[1],
            ATTN_NUM_KV_HEADS = kv.keys[0],
            ATTN_SCALE_FC = rsqrt(kv.keys[1]),
            ATTN_BLOCK_SIZE = kv.page,
            ATTN_MAX_BLOCKS_PER_SEQ = kv.sequence,
            ATTN_BLOCKS_PER_CHUNK = 0,
            ATTN_WINDOW: int = 0,
            ATTN_ROT_DIM = cols(table),
            ATTN_PAIR_OFF = cols(table) / 2,
            ATTN_ROPE_ON_READ = 1,
            ATTN_PAIR_CORESIDENT = coresident(cols(table), kv.keys[1]),
            ATTN_KV_INT8 = 1,
            ATTN_SPLITS_FC = clamp(div_ceil(kv.sequence * kv.page, SPLIT_KEYS), 1, MAX_SPLITS),
            ATTN_COMBINE_GROUPS_FC = min(kv.keys[1] / 32, 4),
        },
        bind: {
            output = write attn,
            attn_partials @ 16 = read partials,
        },
        grid: [rows(q), cols(q) / kv.keys[1], 1] of [32 * ATTN_COMBINE_GROUPS_FC, 1, 1],
        live: [q],
    },
}

// A step's rows attended over coded keys, each row's own key written first: a step of up to
// `VERIFY_ROWS` rows, or of one row a sequence. The first launch ropes the queries and keys in
// place and writes each row's keys and values to its slot, staged and coded. The second scores
// each row against its sequence's stored keys from their codes, in splits, and against the
// step's own keys as staged; the third combines the splits into the output.
scratchy_inference_macros::kernel! {
    attention_decode_rows in "rope",
    symbols: {
        elem(q) = f16 => rope_append_f16_specialized,
        elem(q) = bf16 => rope_append_bf16_specialized,
    },
    state: {
        kv: crate::state::Kv => next,
        positions: crate::state::Positions,
        slots: crate::state::Slots,
        blocks: crate::state::Blocks,
    },
    claims: {
        qr = rope(q, positions, table);
        kr = rope(k, positions, table);
        next = append(kv, kr, v, slots);
        attn = attention(qr, next, blocks)
    },
    shape: { attn = [rows(q), cols(q)] of elem(q) },
    scratch: {
        partials = [
            rows(q),
            cols(q) / kv.keys[1]
                * clamp(div_ceil(kv.sequence * kv.page, SPLIT_KEYS), 1, MAX_SPLITS)
                * (kv.keys[1] + 2)
        ] of f32,
    },
    const: {
        KV_SIGN_SEED: ulong = CODEC_SIGN_SEED,
        KV_SIGN_SHIFT_1 = CODEC_SIGN_SHIFT_1,
        KV_SIGN_MUL_1: ulong = CODEC_SIGN_MUL_1,
        KV_SIGN_SHIFT_2 = CODEC_SIGN_SHIFT_2,
        KV_SIGN_MUL_2: ulong = CODEC_SIGN_MUL_2,
        KV_SIGN_LAST_SHIFT = CODEC_SIGN_LAST_SHIFT,
        KV_MAX_CODE: float = CODEC_MAX_CODE,
        KV_MIN_CODE: float = CODEC_MIN_CODE,
        KV_MIN_HEAD_DIM = CODED_HEAD_MIN,
        KV_MAX_HEAD_DIM = CODED_HEAD_MAX,
        ROPE_HEAD_DIM = kv.keys[1],
        ROPE_NUM_Q_HEADS = cols(q) / kv.keys[1],
        ROPE_NUM_KV_HEADS = kv.keys[0],
        ROPE_ROT_DIM = cols(table),
        ROPE_BLOCK_SIZE = kv.page,
        ROPE_BLOCKS_PER_CHUNK = CHUNK_PAGES,
        ROPE_PAIR_OFF = cols(table) / 2,
        ROPE_ROPE_ON_READ = 1,
        ROPE_KV_INT8 = 1,
    },
    bind: {
        q_inout = write qr in q,
        k_inout = write kr in k,
        v_inout = read v,
        cos_sin = read table,
        positions = read positions.at,
        slot_mapping = read slots.rows,
        kv_cache_k = write next.keys.staged,
        kv_cache_v = write next.values.staged,
        kv_codes_k @ 16 = write next.keys.codes,
        kv_scales_k = write next.keys.scales,
        kv_codes_v = write next.values.codes,
        kv_scales_v = write next.values.scales,
    },
    requires: rows(q) > 1
        && (rows(q) <= VERIFY_ROWS || rows(q) == blocks.used[0])
        && kv.keys[1] >= CODED_HEAD_MIN
        && kv.keys[1] <= CODED_HEAD_MAX
        && next_power_of_two(kv.keys[1]) == kv.keys[1],
    grid: [rows(q), cols(q) / kv.keys[1], 1] of [kv.keys[1], 1, 1],
    live: [q],
    then in "attention": {
        symbols: {
            elem(q) = f16 => attention_decode_gqa_int8_f16_specialized,
            elem(q) = bf16 => attention_decode_gqa_int8_bf16_specialized,
        },
        const: {
            KV_SIGN_SEED: ulong = CODEC_SIGN_SEED,
            KV_SIGN_SHIFT_1 = CODEC_SIGN_SHIFT_1,
            KV_SIGN_MUL_1: ulong = CODEC_SIGN_MUL_1,
            KV_SIGN_SHIFT_2 = CODEC_SIGN_SHIFT_2,
            KV_SIGN_MUL_2: ulong = CODEC_SIGN_MUL_2,
            KV_SIGN_LAST_SHIFT = CODEC_SIGN_LAST_SHIFT,
            KV_MAX_CODE: float = CODEC_MAX_CODE,
            KV_MIN_CODE: float = CODEC_MIN_CODE,
            KV_MIN_HEAD_DIM = CODED_HEAD_MIN,
            KV_MAX_HEAD_DIM = CODED_HEAD_MAX,
            ATTN_HEAD_DIM = kv.keys[1],
            ATTN_NUM_Q_HEADS = cols(q) / kv.keys[1],
            ATTN_NUM_KV_HEADS = kv.keys[0],
            ATTN_SCALE_FC = rsqrt(kv.keys[1]),
            ATTN_BLOCK_SIZE = kv.page,
            ATTN_MAX_BLOCKS_PER_SEQ = kv.sequence,
            ATTN_BLOCKS_PER_CHUNK = 0,
            ATTN_WINDOW: int = 0,
            ATTN_ROT_DIM = cols(table),
            ATTN_PAIR_OFF = cols(table) / 2,
            ATTN_ROPE_ON_READ = 1,
            ATTN_PAIR_CORESIDENT = coresident(cols(table), kv.keys[1]),
            ATTN_ROW_QUERIES = 1,
            ATTN_KV_INT8 = 1,
            ATTN_SPLITS_FC = clamp(div_ceil(kv.sequence * kv.page, SPLIT_KEYS), 1, MAX_SPLITS),
            ATTN_COMBINE_GROUPS_FC = min(kv.keys[1] / 32, 4),
            ATTN_DECODE_HEADS_FC = decode_heads(cols(q) / kv.keys[1] / kv.keys[0]),
            ATTN_DECODE_SG = kv.keys[1] / 64,
        },
        bind: {
            q @ 1 = read qr,
            seq_used_k = read blocks.used,
            block_table = read blocks.pages,
            k_cache = read next.keys.staged,
            v_cache = read next.values.staged,
            cos_sin = read table,
            kv_codes_k = read next.keys.codes,
            kv_codes_v = read next.values.codes,
            kv_scales_k = read next.keys.scales,
            kv_scales_v = read next.values.scales,
            slot_mapping @ 13 = read slots.rows,
            attn_partials @ 16 = write partials,
            cu_seqlens_q @ 23 = read blocks.bounds,
        },
        grid: [rows(q), cols(q) / kv.keys[1] / ATTN_DECODE_HEADS_FC, ATTN_SPLITS_FC]
            of [kv.keys[1], 1, 1],
        live: [q],
        // Each row finds its sequence by walking the step's bounds until one is past it
        // (`shaders/attention.metal`'s `while (cu_seqlens_q[seq_idx + 1] <= row)`), so the
        // walk ends only where the bounds end at the rows the grid runs.
        holds: live(q) == blocks.bounds(blocks.bounds[0] - 1),
    },
    then in "attention": {
        symbols: {
            elem(q) = f16 => attention_via_cache_v2_combine_f16_specialized,
            elem(q) = bf16 => attention_via_cache_v2_combine_bf16_specialized,
        },
        const: {
            KV_SIGN_SEED: ulong = CODEC_SIGN_SEED,
            KV_SIGN_SHIFT_1 = CODEC_SIGN_SHIFT_1,
            KV_SIGN_MUL_1: ulong = CODEC_SIGN_MUL_1,
            KV_SIGN_SHIFT_2 = CODEC_SIGN_SHIFT_2,
            KV_SIGN_MUL_2: ulong = CODEC_SIGN_MUL_2,
            KV_SIGN_LAST_SHIFT = CODEC_SIGN_LAST_SHIFT,
            KV_MAX_CODE: float = CODEC_MAX_CODE,
            KV_MIN_CODE: float = CODEC_MIN_CODE,
            KV_MIN_HEAD_DIM = CODED_HEAD_MIN,
            KV_MAX_HEAD_DIM = CODED_HEAD_MAX,
            ATTN_HEAD_DIM = kv.keys[1],
            ATTN_NUM_Q_HEADS = cols(q) / kv.keys[1],
            ATTN_NUM_KV_HEADS = kv.keys[0],
            ATTN_SCALE_FC = rsqrt(kv.keys[1]),
            ATTN_BLOCK_SIZE = kv.page,
            ATTN_MAX_BLOCKS_PER_SEQ = kv.sequence,
            ATTN_BLOCKS_PER_CHUNK = 0,
            ATTN_WINDOW: int = 0,
            ATTN_ROT_DIM = cols(table),
            ATTN_PAIR_OFF = cols(table) / 2,
            ATTN_ROPE_ON_READ = 1,
            ATTN_PAIR_CORESIDENT = coresident(cols(table), kv.keys[1]),
            ATTN_ROW_QUERIES = 1,
            ATTN_KV_INT8 = 1,
            ATTN_SPLITS_FC = clamp(div_ceil(kv.sequence * kv.page, SPLIT_KEYS), 1, MAX_SPLITS),
            ATTN_COMBINE_GROUPS_FC = min(kv.keys[1] / 32, 4),
        },
        bind: {
            output = write attn,
            attn_partials @ 16 = read partials,
        },
        grid: [rows(q), cols(q) / kv.keys[1], 1] of [32 * ATTN_COMBINE_GROUPS_FC, 1, 1],
        live: [q],
    },
}

/// The matrix unit's tile over a head of up to 128: 64 query rows a threadgroup, 32 keys a
/// step, four warps along the rows and one along the head.
const NAX_TILE_ROWS: u64 = 64;
const NAX_TILE_KEYS: u64 = 32;
const NAX_TILE_ROW_WARPS: u64 = 4;
const NAX_TILE_HEAD: u64 = 128;

// A prompt's chunk, one sequence's rows, attended on the matrix unit. The first launch ropes
// the chunk's queries and keys in place and writes its keys and values, staged and coded. The
// next two decode the sequence's stored keys, then its values, from their codes into the staged
// rows. The fourth copies every staged key the sequence holds into a dense scratch, roping the
// ones stored unrotated; the fifth attends each query over that scratch and the staged values.
scratchy_inference_macros::kernel! {
    attention_prefill_nax in "rope",
    symbols: {
        elem(q) = f16 => rope_append_f16_specialized,
        elem(q) = bf16 => rope_append_bf16_specialized,
    },
    state: {
        kv: crate::state::Kv => next,
        positions: crate::state::Positions,
        slots: crate::state::Slots,
        blocks: crate::state::Blocks,
    },
    claims: {
        qr = rope(q, positions, table);
        kr = rope(k, positions, table);
        next = append(kv, kr, v, slots);
        attn = attention(qr, next, blocks)
    },
    shape: { attn = [rows(q), cols(q)] of elem(q) },
    scratch: {
        roped = [
            max(kv.sequence, div_ceil(rows(q), kv.page)) * kv.keys[0] * kv.page,
            kv.keys[1]
        ] of elem(q),
    },
    const: {
        KV_SIGN_SEED: ulong = CODEC_SIGN_SEED,
        KV_SIGN_SHIFT_1 = CODEC_SIGN_SHIFT_1,
        KV_SIGN_MUL_1: ulong = CODEC_SIGN_MUL_1,
        KV_SIGN_SHIFT_2 = CODEC_SIGN_SHIFT_2,
        KV_SIGN_MUL_2: ulong = CODEC_SIGN_MUL_2,
        KV_SIGN_LAST_SHIFT = CODEC_SIGN_LAST_SHIFT,
        KV_MAX_CODE: float = CODEC_MAX_CODE,
        KV_MIN_CODE: float = CODEC_MIN_CODE,
        KV_MIN_HEAD_DIM = CODED_HEAD_MIN,
        KV_MAX_HEAD_DIM = CODED_HEAD_MAX,
        ROPE_HEAD_DIM = kv.keys[1],
        ROPE_NUM_Q_HEADS = cols(q) / kv.keys[1],
        ROPE_NUM_KV_HEADS = kv.keys[0],
        ROPE_ROT_DIM = cols(table),
        ROPE_BLOCK_SIZE = kv.page,
        ROPE_BLOCKS_PER_CHUNK = CHUNK_PAGES,
        ROPE_PAIR_OFF = cols(table) / 2,
        ROPE_ROPE_ON_READ = 1,
        ROPE_KV_INT8 = 1,
    },
    bind: {
        q_inout = write qr in q,
        k_inout = write kr in k,
        v_inout = read v,
        cos_sin = read table,
        positions = read positions.at,
        slot_mapping = read slots.rows,
        kv_cache_k = write next.keys.staged,
        kv_cache_v = write next.values.staged,
        kv_codes_k @ 16 = write next.keys.codes,
        kv_scales_k = write next.keys.scales,
        kv_codes_v = write next.values.codes,
        kv_scales_v = write next.values.scales,
    },
    requires: rows(q) > VERIFY_ROWS
        && blocks.used[0] == 1
        && D::NAX
        && kv.keys[1] >= CODED_HEAD_MIN
        && kv.keys[1] <= NAX_TILE_HEAD
        && next_power_of_two(kv.keys[1]) == kv.keys[1]
        && kv.page == 16,
    grid: [rows(q), cols(q) / kv.keys[1], 1] of [kv.keys[1], 1, 1],
    live: [q],
    then in "attention": {
        symbols: {
            elem(q) = f16 => kv_stage_f16,
            elem(q) = bf16 => kv_stage_bf16,
        },
        const: {
            KV_SIGN_SEED: ulong = CODEC_SIGN_SEED,
            KV_SIGN_SHIFT_1 = CODEC_SIGN_SHIFT_1,
            KV_SIGN_MUL_1: ulong = CODEC_SIGN_MUL_1,
            KV_SIGN_SHIFT_2 = CODEC_SIGN_SHIFT_2,
            KV_SIGN_MUL_2: ulong = CODEC_SIGN_MUL_2,
            KV_SIGN_LAST_SHIFT = CODEC_SIGN_LAST_SHIFT,
            KV_MAX_CODE: float = CODEC_MAX_CODE,
            KV_MIN_CODE: float = CODEC_MIN_CODE,
            KV_MIN_HEAD_DIM = CODED_HEAD_MIN,
            KV_MAX_HEAD_DIM = CODED_HEAD_MAX,
            ATTN_HEAD_DIM = kv.keys[1],
            ATTN_NUM_KV_HEADS = kv.keys[0],
            ATTN_BLOCK_SIZE = kv.page,
            ATTN_MAX_BLOCKS_PER_SEQ = kv.sequence,
            ATTN_BLOCKS_PER_CHUNK = CHUNK_PAGES,
            ATTN_WINDOW: int = 0,
            ATTN_KV_INT8 = 1,
        },
        bind: {
            cache = write next.keys.staged,
            block_table = read blocks.pages,
            seq_used_k = read blocks.used,
            cu_seqlens_q = read blocks.bounds,
            slot_mapping = read slots.rows,
            codes = read next.keys.codes,
            scales = read next.keys.scales,
        },
        grid: [kv.sequence, kv.keys[0], blocks.used[0]] of [32 * min(kv.page, 32), 1, 1],
        live: [blocks],
    },
    then in "attention": {
        symbols: {
            elem(q) = f16 => kv_stage_f16,
            elem(q) = bf16 => kv_stage_bf16,
        },
        const: {
            KV_SIGN_SEED: ulong = CODEC_SIGN_SEED,
            KV_SIGN_SHIFT_1 = CODEC_SIGN_SHIFT_1,
            KV_SIGN_MUL_1: ulong = CODEC_SIGN_MUL_1,
            KV_SIGN_SHIFT_2 = CODEC_SIGN_SHIFT_2,
            KV_SIGN_MUL_2: ulong = CODEC_SIGN_MUL_2,
            KV_SIGN_LAST_SHIFT = CODEC_SIGN_LAST_SHIFT,
            KV_MAX_CODE: float = CODEC_MAX_CODE,
            KV_MIN_CODE: float = CODEC_MIN_CODE,
            KV_MIN_HEAD_DIM = CODED_HEAD_MIN,
            KV_MAX_HEAD_DIM = CODED_HEAD_MAX,
            ATTN_HEAD_DIM = kv.keys[1],
            ATTN_NUM_KV_HEADS = kv.keys[0],
            ATTN_BLOCK_SIZE = kv.page,
            ATTN_MAX_BLOCKS_PER_SEQ = kv.sequence,
            ATTN_BLOCKS_PER_CHUNK = CHUNK_PAGES,
            ATTN_WINDOW: int = 0,
            ATTN_KV_INT8 = 1,
        },
        bind: {
            cache = write next.values.staged,
            block_table = read blocks.pages,
            seq_used_k = read blocks.used,
            cu_seqlens_q = read blocks.bounds,
            slot_mapping = read slots.rows,
            codes = read next.values.codes,
            scales = read next.values.scales,
        },
        grid: [kv.sequence, kv.keys[0], blocks.used[0]] of [32 * min(kv.page, 32), 1, 1],
        live: [blocks],
    },
    then in "attention_steel_nax_paged": {
        build: crate::launch::Build::PRIMITIVES,
        symbols: {
            elem(q) = f16 => rope_once_nax_f16,
            elem(q) = bf16 => rope_once_nax_bf16,
        },
        const: {
            NAXP_HEAD_DIM = kv.keys[1],
            NAXP_NUM_Q_HEADS = cols(q) / kv.keys[1],
            NAXP_NUM_KV_HEADS = kv.keys[0],
            NAXP_SCALE = rsqrt(kv.keys[1]),
            NAXP_BLOCK_SIZE = kv.page,
            NAXP_MAX_BLOCKS_PER_SEQ = kv.sequence,
            NAXP_BLOCKS_PER_CHUNK = CHUNK_PAGES,
            NAXP_WINDOW: int = 0,
            NAXP_ROT_DIM = cols(table),
            NAXP_PAIR_OFF = cols(table) / 2,
            NAXP_ROPE_ON_READ = 1,
        },
        bind: {
            k_scratch = write roped,
            block_table = read blocks.pages,
            k_cache = read next.keys.staged,
            seq_used_k = read blocks.used,
            cos_sin = read table,
        },
        grid: [div_ceil(kv.keys[0] * kv.page * max(cols(table) / 2, 1), 64), kv.sequence, 1]
            of [64, 1, 1],
        live: [_, blocks],
    },
    then in "attention_steel_nax_paged": {
        build: crate::launch::Build::PRIMITIVES,
        symbols: {
            elem(q) = f16 => attention_nax_paged_f16,
            elem(q) = bf16 => attention_nax_paged_bf16,
        },
        const: {
            NAXP_HEAD_DIM = kv.keys[1],
            NAXP_NUM_Q_HEADS = cols(q) / kv.keys[1],
            NAXP_NUM_KV_HEADS = kv.keys[0],
            NAXP_SCALE = rsqrt(kv.keys[1]),
            NAXP_BLOCK_SIZE = kv.page,
            NAXP_MAX_BLOCKS_PER_SEQ = kv.sequence,
            NAXP_BLOCKS_PER_CHUNK = CHUNK_PAGES,
            NAXP_WINDOW: int = 0,
            NAXP_ROT_DIM = cols(table),
            NAXP_PAIR_OFF = cols(table) / 2,
            NAXP_ROPE_ON_READ = 1,
            NAXP_TILE_BQ = NAX_TILE_ROWS,
            NAXP_TILE_BK = NAX_TILE_KEYS,
            NAXP_TILE_WM = NAX_TILE_ROW_WARPS,
            NAXP_TILE_WN = 1,
        },
        bind: {
            O = write attn,
            Q = read qr,
            cu_seqlens_q = read blocks.bounds,
            seq_used_k = read blocks.used,
            block_table = read blocks.pages,
            k_cache = read next.keys.staged,
            v_cache = read next.values.staged,
            k_scratch = read roped,
            span_ids = read blocks.spans,
        },
        grid: [div_ceil(rows(q), NAX_TILE_ROWS), cols(q) / kv.keys[1], blocks.used[0]]
            of [NAX_TILE_ROW_WARPS * 32, 1, 1],
        live: [q],
        // It attends the rows the step's bounds give its one sequence, so the bounds end at
        // the rows the step runs.
        holds: live(q) == blocks.bounds(blocks.bounds[0] - 1),
    },
}
