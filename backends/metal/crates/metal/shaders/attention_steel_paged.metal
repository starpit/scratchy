// SPDX-License-Identifier: Apache-2.0
//
// Paged-K/V-cache variant of MLX's steel_attention prefill kernel.
// Replaces `attention_prefill_sdpa_v2_paged_*` (which was a port of
// the wrong MLX source — sdpa_vector is decode-only).
//
// Algorithm is byte-for-byte MLX's `steel_attention` (FA-2 tiled);
// only the K/V load path is rewritten to use `PagedKVBlockLoader`
// over the scratchy-target-metal paged cache. See
// `mlx_steel_attn/steel_attention_paged_kernel.h`.

#include "baked.h"
#include "mlx_steel_attn/steel_attention_paged_kernel.h"

// Tile shape: BQ=32, BK=16, WM=4, WN=1. BLOCK_SIZE=16 matches the
// scratchy-target-metal paged-cache block size so one MLX kb iter = one paged
// block. BD (head_dim) is the only axis that varies across supported
// arches.
//
// Single source of truth for the (dtype, BD) instantiation list
// lives in `scratchy-target-metal/build.rs::STEEL_PAGED_HEAD_DIMS`.
// build.rs writes:
//   - `attention_steel_paged_instantiations.h` (this include) — the
//     `INST_STEEL_PAGED(tag, type, bd)` expansion lines.
//   - `steel_paged_kernels_generated.rs` — the Rust dispatcher's
//     symbol table, mirroring the same list.
//
// Add a HEAD_DIM in build.rs and both sides pick it up. Adding it
// here would link to `steel_paged_symbol()` returning `None` for the
// new dim and the dispatcher would silently fall through to SDPA;
// adding it in Rust without here would call `library.get_function()`
// for an absent symbol and panic at pipeline-build time.
#define INST_STEEL_PAGED(dt_tag, dt_type, bk, bd) \
  SCRATCHY_KERNEL(attention_steel_paged_##dt_tag##_bq32_bk##bk##_bd##bd##_wm4_wn1_bs16, attention_paged<dt_type, 32, bk, bd, 4, 1, 16, float>) \
  SCRATCHY_KERNEL(rope_once_steel_##dt_tag##_bd##bd##_bs16, rope_once_steel_kernel<dt_type, bd, 16>)

#include "attention_steel_paged_instantiations.h"

// The tile from the bake's constants (`SteelTile`).
#define INST_STEEL_PAGED_TILED(dt_tag, dt_type) \
  SCRATCHY_KERNEL(attention_steel_paged_##dt_tag, attention_paged<dt_type, STEEL_TILE_BQ, STEEL_TILE_BK, ATTN_PAGED_HEAD_DIM, STEEL_TILE_WM, STEEL_TILE_WN, ATTN_PAGED_BLOCK_SIZE, float>) \
  SCRATCHY_KERNEL(rope_once_steel_##dt_tag, rope_once_steel_kernel<dt_type, ATTN_PAGED_HEAD_DIM, ATTN_PAGED_BLOCK_SIZE>)

INST_STEEL_PAGED_TILED(f16, half)
INST_STEEL_PAGED_TILED(bf16, bfloat)

// The paged attention's constants: the cache's shape, and the rope its unrotated keys are re-roped
// on read with.
#define STEEL_PAGED \
    bind(ATTN_PAGED_HEAD_DIM = head_dim, ATTN_PAGED_NUM_Q_HEADS = nq, ATTN_PAGED_NUM_KV_HEADS = nkv, \
         ATTN_PAGED_SCALE = scale, ATTN_PAGED_BLOCK_SIZE = page, ATTN_PAGED_MAX_BLOCKS_PER_SEQ = cap, \
         ATTN_PAGED_BLOCKS_PER_CHUNK = blocks_per_chunk, ATTN_PAGED_WINDOW = 0, \
         ATTN_PAGED_ROT_DIM = when(rope_on_read, rot), \
         ATTN_PAGED_ROT_AT_FC = when(rope_on_read && rot_at != 0, rot_at), \
         ATTN_PAGED_PAIR_OFF = when(rope_on_read, pair_off), \
         ATTN_PAGED_PAIR_STEP_FC = when(rope_on_read && pair_step != 1, pair_step))

// The tile (`SteelTile`), and the cache the attention reads, staged.
#define STEEL_ATTENTION \
    STEEL_PAGED, \
    bind(STEEL_TILE_BQ = steel_bq, STEEL_TILE_BK = steel_bk, STEEL_TILE_WM = steel_wm, STEEL_TILE_WN = steel_wn, \
         cu_seqlens_q = cu_seqlens, seq_used_k = seq_used, block_table = table, k_cache = cache_k, \
         v_cache = cache_v), \
    grid(div_ceil(rows, steel_bq), nq, 1), \
    threads(STEEL_TILE_WM * STEEL_TILE_WN * 32, 1, 1), \
    scale(x, seqs(z))

// A step before the one-sequence attention: its sequence's keys roped once into the scratch.
SCRATCHY_DECLARE(RopeOnceSteel,
    symbol(rope_once_steel_{act}),
    STEEL_PAGED,
    bind(k_scratch = roped, block_table = table, k_cache = cache_k, seq_used_k = seq_used,
         cos_sin = rope, ATTN_PAGED_ROPE_ON_READ = 1),
    scratch(RopedK = max(cap, div_ceil(rows, page)) * nkv * page * head_dim * 2),
    grid(div_ceil(nkv * page * max(rot / 2, 1), 64), rope_blocks, 1),
    threads(64, 1, 1))

// The prefill attention on the simdgroup MMA, where the matrix unit's does not run: one
// sequence's over its keys roped once; several sequences', every key rotated as written, each
// through its own block-table row.
SCRATCHY_DECLARE(SteelPagedOneSeq,
    symbol(attention_steel_paged_{act}),
    claims(attention(Q) -> O),
    requires(!nax, steel_bq > 0, rows >= steel_bq, step.one_seq, rope_on_read),
    priority(2),
    STEEL_ATTENTION,
    bind(k_scratch = roped, span_ids = span_ids, ATTN_PAGED_ROPE_ON_READ = 1),
    before(KvStage(cache = cache_k, codes = codes_k, scales = scales_k),
           KvStage(cache = cache_v, codes = codes_v, scales = scales_v), RopeOnceSteel))
SCRATCHY_DECLARE(SteelPaged,
    symbol(attention_steel_paged_{act}),
    claims(attention(Q) -> O),
    requires(!nax, steel_bq > 0, rows >= steel_bq, !step.unrotated),
    priority(1),
    STEEL_ATTENTION,
    before(KvStage(cache = cache_k, codes = codes_k, scales = scales_k),
           KvStage(cache = cache_v, codes = codes_v, scales = scales_v)))
