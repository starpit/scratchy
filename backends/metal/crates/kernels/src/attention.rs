// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/attention.metal`.

use crate::{CODED_HEAD_MAX, CODED_HEAD_MIN};

/// The stored keys one split of a sequence scores, and the most splits a sequence is scored in.
const SPLIT_KEYS: u64 = 256;
const MAX_SPLITS: u64 = 16;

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
// them into the output.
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
        ATTN_HEAD_DIM = kv.keys[1],
        ATTN_NUM_Q_HEADS = cols(q) / kv.keys[1],
        ATTN_NUM_KV_HEADS = kv.keys[0],
        ATTN_SCALE_FC = rsqrt(kv.keys[1]),
        ATTN_BLOCK_SIZE = kv.page,
        ATTN_MAX_BLOCKS_PER_SEQ = kv.sequence,
        ATTN_BLOCKS_PER_CHUNK = 0,
        ATTN_WINDOW: int = 0,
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
        kv_codes_k @ 7 = write next.keys.codes,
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
            ATTN_HEAD_DIM = kv.keys[1],
            ATTN_NUM_Q_HEADS = cols(q) / kv.keys[1],
            ATTN_NUM_KV_HEADS = kv.keys[0],
            ATTN_SCALE_FC = rsqrt(kv.keys[1]),
            ATTN_BLOCK_SIZE = kv.page,
            ATTN_MAX_BLOCKS_PER_SEQ = kv.sequence,
            ATTN_BLOCKS_PER_CHUNK = 0,
            ATTN_WINDOW: int = 0,
            ATTN_KV_INT8 = 1,
            ATTN_SPLITS_FC = clamp(div_ceil(kv.sequence * kv.page, SPLIT_KEYS), 1, MAX_SPLITS),
            ATTN_COMBINE_GROUPS_FC = min(kv.keys[1] / 32, 4),
        },
        bind: {
            output = write attn,
            attn_partials @ 16 = read partials,
        },
        grid: [rows(q), cols(q) / kv.keys[1], 1] of [32 * ATTN_COMBINE_GROUPS_FC, 1, 1],
    },
}
