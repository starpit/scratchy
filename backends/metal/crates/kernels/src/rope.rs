// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/rope.metal`.

use crate::state::{
    CHUNK_PAGES, CODEC_MAX_CODE, CODEC_MIN_CODE, CODEC_SIGN_LAST_SHIFT, CODEC_SIGN_MUL_1,
    CODEC_SIGN_MUL_2, CODEC_SIGN_SEED, CODEC_SIGN_SHIFT_1, CODEC_SIGN_SHIFT_2,
};
use crate::{CODED_HEAD_MAX, CODED_HEAD_MIN};

// The table the rope kernels read (`cos_sin`): a row a position the checkpoint may hold, a
// head's cos then its sin, at the activations' element. Every number it is made from is the checkpoint's, so it is filled
// once, at load, where the kernels read it, and no step launches anything for it. A checkpoint
// that scales no frequency has it from its base and its head alone.
scratchy_inference_macros::kernel! {
    rope_table in "rope",
    claims: { table = rope_table(theta, head_dim, scaling) },
    shape: { table = [max_position_embeddings, head_dim] of act },
    requires: scaling == 1.0,
    fills: unscaled,
}

/// Fill `table`, the bytes of the `Table` `rope_table` claims, with the cos and sin of each
/// position's angles: the arithmetic every target shares (`scratchy_layers::rotary`), at the
/// table's element, which is one a real number has.
pub fn unscaled<Theta, HeadDim, Scaling, Table>(table: &mut [u8])
where
    Theta: crate::Scalar,
    HeadDim: crate::Scalar,
    Scaling: crate::Scalar,
    Table: crate::Value,
{
    use crate::Elem;
    use scratchy_layers::rotary::{self, RopeTheta, RotaryDim};
    const {
        assert!(Table::COLS.get() as f64 == HeadDim::VALUE);
        assert!(matches!(
            <Table::Elem as Elem>::IS,
            <half::f16 as Elem>::IS | <half::bf16 as Elem>::IS | <f32 as Elem>::IS
        ));
    };
    // The base is finite and positive, and a head is whole pairs: laws of the instantiation.
    let (theta, head) = const {
        match (
            RopeTheta::try_new(Theta::VALUE),
            RotaryDim::try_new(Table::COLS.get() as usize),
        ) {
            (Some(theta), Some(head)) => (theta, head),
            _ => panic!("a rope's base is finite and positive, and its head is whole pairs"),
        }
    };
    match <Table::Elem as Elem>::IS {
        <half::f16 as Elem>::IS => rotary::unscaled::<half::f16>(table, theta, head),
        <half::bf16 as Elem>::IS => rotary::unscaled::<half::bf16>(table, theta, head),
        _ => rotary::unscaled::<f32>(table, theta, head),
    }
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
}
