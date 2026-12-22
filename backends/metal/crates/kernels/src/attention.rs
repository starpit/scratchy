// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/attention.metal`.

use crate::state::CHUNK_PAGES;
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
    then in "attention": {
        symbols: {
            elem(q) = f16 => attention_decode_gqa_int8_f16_specialized,
            elem(q) = bf16 => attention_decode_gqa_int8_bf16_specialized,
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
    },
    then in "attention": {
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
    },
}
