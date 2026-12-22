// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/rope.metal`.

use crate::state::CHUNK_PAGES;
use crate::{CODED_HEAD_MAX, CODED_HEAD_MIN};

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
}
