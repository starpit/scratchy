// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/rope.metal`.

use crate::state::{
    CHUNK_PAGES, CODEC_MAX_CODE, CODEC_MIN_CODE, CODEC_SIGN_LAST_SHIFT, CODEC_SIGN_MUL_1,
    CODEC_SIGN_MUL_2, CODEC_SIGN_SEED, CODEC_SIGN_SHIFT_1, CODEC_SIGN_SHIFT_2,
};
use crate::{CODED_HEAD_MAX, CODED_HEAD_MIN};

// The table the rope kernels read (`cos_sin`): a row a position the checkpoint may hold, a
// head's cos then its sin, at the activations' element. Every number it is made from is the
// checkpoint's, so it is filled once, at load, where the kernels read it, and no step launches
// anything for it. A checkpoint that scales no frequency has it from its base and its head
// alone: pair `i` of a head turns by `pos / theta^(2i / head_dim)`. Exactly one of the two
// declarations claims a checkpoint's table, or its build fails.
scratchy_inference_macros::kernel! {
    rope_table in "rope",
    claims: { table = rope_table(theta, head_dim, scaling) },
    shape: { table = [max_position_embeddings, head_dim] of act },
    requires: scaling == 1.0
        && theta > 0.0
        && float(cols(table)) == head_dim
        && cols(table) % 2 == 0,
    fills: {
        turn[lane] = 1.0 / pow(theta, float(2 * (lane % (cols(table) / 2))) / head_dim);
        table[pos, lane] = select(
            lane < cols(table) / 2,
            cos(float(pos) * turn),
            sin(float(pos) * turn),
        )
    },
}

/// A whole turn.
const TURN: f64 = core::f64::consts::TAU;

// The same table for a checkpoint that stretches its long waves (transformers' `llama3`
// scaling): `scaling` is the factor, and its three fields say which waves. A pair whose wave
// is shorter than the context the checkpoint was first trained at over `high_freq_factor`
// turns as written; one longer than that context over `low_freq_factor` turns `scaling` times
// slower; one between is the two blended, by where its wave count stands between the factors.
scratchy_inference_macros::kernel! {
    rope_table_stretched in "rope",
    claims: { table = rope_table(theta, head_dim, scaling) },
    shape: { table = [max_position_embeddings, head_dim] of act },
    requires: scaling != 1.0
        && scaling > 0.0
        && scaling.low_freq_factor > 0.0
        && scaling.high_freq_factor > scaling.low_freq_factor
        && scaling.original_max_position_embeddings > 0.0
        && theta > 0.0
        && float(cols(table)) == head_dim
        && cols(table) % 2 == 0,
    fills: {
        plain[lane] = 1.0 / pow(theta, float(2 * (lane % (cols(table) / 2))) / head_dim);
        wave[lane] = TURN / plain;
        blend[lane] = (scaling.original_max_position_embeddings / wave - scaling.low_freq_factor)
            / (scaling.high_freq_factor - scaling.low_freq_factor);
        turn[lane] = select(
            wave < scaling.original_max_position_embeddings / scaling.high_freq_factor,
            plain,
            select(
                wave > scaling.original_max_position_embeddings / scaling.low_freq_factor,
                plain / scaling,
                (1.0 - blend) * plain / scaling + blend * plain,
            ),
        );
        table[pos, lane] = select(
            lane < cols(table) / 2,
            cos(float(pos) * turn),
            sin(float(pos) * turn),
        )
    },
}

// A step's rows roped and appended: the queries and keys rotated in place at each row's
// position, then each row's keys and values written to its slot, at the activations' element
// for this layer's kernels and coded for the steps to come. A key whose slot the scheduler
// marks is stored unrotated, for the attention to rope where it reads it.
scratchy_inference_macros::kernel! {
    rope_append in "rope",
    symbols: {
        elem(q) = f16 => rope_append_f16_specialized,
        elem(q) = bf16 => rope_append_bf16_specialized,
    },
    state: {
        kv: crate::state::Kv => next,
        positions: crate::state::Positions,
        slots: crate::state::Slots,
    },
    claims: {
        qr = rope(q, positions, table);
        kr = rope(k, positions, table);
        next = append(kv, kr, v, slots)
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
    requires: kv.keys[1] >= CODED_HEAD_MIN
        && kv.keys[1] <= CODED_HEAD_MAX
        && next_power_of_two(kv.keys[1]) == kv.keys[1],
    grid: [rows(q), cols(q) / kv.keys[1], 1] of [kv.keys[1], 1, 1],
    live: [q],
}
