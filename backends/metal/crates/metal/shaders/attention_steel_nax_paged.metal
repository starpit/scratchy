// SPDX-License-Identifier: Apache-2.0
//
// NAX (matrix-accelerator) paged attention instantiations.
//
// Like `quantized_qmm_nax.metal`, this kernel uses MetalPerformancePrimitives
// `matmul2d` cooperative tensors, so build.rs compiles it with the MPP flags
// (see `reaches_mpp`). Every kernel here takes its tile from the bake's constants.

#include "baked.h"
#include "metal_nax.h"
#include "mlx_steel_attn/steel_attention_nax_paged_kernel.h"

// The tile a bake runs at (`NaxTile`, the lowering's law): Q rows a threadgroup, keys a step,
// warps along the Q rows and along the head dims. The head dim and the page are the bake's
// NAXP_HEAD_DIM / NAXP_BLOCK_SIZE.
SCRATCHY_CONSTANT_OPTIONAL(uint, NAXP_TILE_BQ, 30);
SCRATCHY_CONSTANT_OPTIONAL(uint, NAXP_TILE_BK, 31);
SCRATCHY_CONSTANT_OPTIONAL(uint, NAXP_TILE_WM, 32);
SCRATCHY_CONSTANT_OPTIONAL(uint, NAXP_TILE_WN, 33);
// The runs a verify step's packed tile splits its keys into (`attention_nax_paged_verify_split`).
SCRATCHY_CONSTANT_OPTIONAL(uint, NAXP_SPLITS, 34);

// One warp's whole slice of the head dims (`attention_nax_paged`), or several warps a Q-row block,
// each a slice, over whole-page `matmul2d`s (`attention_nax_paged_wide`).
#define INST_NAX_PAGED(dt_tag, dt_type) \
  SCRATCHY_KERNEL(attention_nax_paged_##dt_tag, attention_nax_paged<dt_type, NAXP_TILE_BQ, NAXP_TILE_BK, NAXP_HEAD_DIM, NAXP_TILE_WM, NAXP_TILE_WN, NAXP_BLOCK_SIZE, float>) \
  SCRATCHY_KERNEL(attention_nax_paged_wide_##dt_tag, attention_nax_paged_wide<dt_type, NAXP_TILE_BQ, NAXP_TILE_BK, NAXP_HEAD_DIM, NAXP_TILE_WM, NAXP_TILE_WN, NAXP_BLOCK_SIZE, float>) \
  SCRATCHY_KERNEL(rope_once_nax_##dt_tag, rope_once_nax_kernel<dt_type, NAXP_HEAD_DIM, NAXP_BLOCK_SIZE>)

INST_NAX_PAGED(f16, half)
INST_NAX_PAGED(bf16, bfloat)

// The paged attention's constants (`AttentionPrefillPagedConstants`): the cache's shape, and the
// rope its unrotated keys are re-roped on read with. Slots 13 (the span-index unit) and 99 (the
// debug mode) are the tape's key's.
#define NAXP_PAGED \
    bind(NAXP_HEAD_DIM = head_dim, NAXP_NUM_Q_HEADS = nq, NAXP_NUM_KV_HEADS = nkv, \
         NAXP_SCALE = scale, NAXP_BLOCK_SIZE = page, NAXP_MAX_BLOCKS_PER_SEQ = cap, \
         NAXP_BLOCKS_PER_CHUNK = blocks_per_chunk, NAXP_WINDOW = 0, \
         NAXP_ROT_DIM = when(rope_on_read, rot), \
         NAXP_ROT_AT_FC = when(rope_on_read && rot_at != 0, rot_at), \
         NAXP_PAIR_OFF = when(rope_on_read, pair_off), \
         NAXP_PAIR_STEP_FC = when(rope_on_read && pair_step != 1, pair_step)), \
    tape(13 = 1, 99 = 0)

// The tile (`NaxTile`), and the cache the attention reads, staged.
#define NAXP_ATTENTION \
    NAXP_PAGED, \
    bind(NAXP_TILE_BQ = nax_bq, NAXP_TILE_BK = nax_bk, NAXP_TILE_WM = nax_wm, NAXP_TILE_WN = nax_wn, \
         cu_seqlens_q = cu_seqlens, seq_used_k = seq_used, block_table = table, k_cache = cache_k, \
         v_cache = cache_v), \
    grid(div_ceil(rows, nax_bq), nq, 1), \
    threads(NAXP_TILE_WM * NAXP_TILE_WN * 32, 1, 1), \
    scale(x, seqs(z))

// A step before the one-sequence attention: its sequence's keys roped once into the scratch.
SCRATCHY_DECLARE(RopeOnceNax,
    symbol(rope_once_nax_{act}),
    NAXP_PAGED,
    bind(k_scratch = roped, block_table = table, k_cache = cache_k, seq_used_k = seq_used,
         cos_sin = rope, NAXP_ROPE_ON_READ = 1),
    grid(div_ceil(nkv * page * max(rot / 2, 1), 64), rope_blocks, 1),
    threads(64, 1, 1))

// The prefill attention on the matrix unit: one sequence's over its keys roped once; several
// sequences', every key rotated as written, each through its own block-table row. One warp a
// slice of the head dims, or (the wide kernel) several.
SCRATCHY_DECLARE(NaxPagedOneSeq,
    symbol(attention_nax_paged_{act}),
    claims(attention(Q) -> O),
    requires(nax, nax_wn == 1, seqs == 1, rope_on_read),
    priority(4),
    NAXP_ATTENTION,
    bind(k_scratch = roped, span_ids = span_ids, NAXP_ROPE_ON_READ = 1),
    before(KvStage(cache = cache_k, codes = codes_k, scales = scales_k),
           KvStage(cache = cache_v, codes = codes_v, scales = scales_v), RopeOnceNax))
SCRATCHY_DECLARE(NaxPagedWideOneSeq,
    symbol(attention_nax_paged_wide_{act}),
    claims(attention(Q) -> O),
    requires(nax, nax_wn > 1, seqs == 1, rope_on_read),
    priority(3),
    NAXP_ATTENTION,
    bind(k_scratch = roped, span_ids = span_ids, NAXP_ROPE_ON_READ = 1),
    before(KvStage(cache = cache_k, codes = codes_k, scales = scales_k),
           KvStage(cache = cache_v, codes = codes_v, scales = scales_v), RopeOnceNax))
SCRATCHY_DECLARE(NaxPaged,
    symbol(attention_nax_paged_{act}),
    claims(attention(Q) -> O),
    requires(nax, nax_wn == 1, !unrotated),
    priority(2),
    NAXP_ATTENTION,
    before(KvStage(cache = cache_k, codes = codes_k, scales = scales_k),
           KvStage(cache = cache_v, codes = codes_v, scales = scales_v)))
SCRATCHY_DECLARE(NaxPagedWide,
    symbol(attention_nax_paged_wide_{act}),
    claims(attention(Q) -> O),
    requires(nax, nax_wn > 1, !unrotated),
    priority(1),
    NAXP_ATTENTION,
    before(KvStage(cache = cache_k, codes = codes_k, scales = scales_k),
           KvStage(cache = cache_v, codes = codes_v, scales = scales_v)))

// A verify step's lanes: `attention_verify_pack_q` packs a KV head's group of query heads' 8-row
// lanes into one Q tile, so each KV page is read once a group, and the wide kernel's packed form
// splits its keys NAXP_SPLITS ways, its partials merged by `attention_via_cache_v2_combine`.
#define INST_VERIFY(dt_tag, dt_type) \
  SCRATCHY_KERNEL(attention_verify_pack_q_##dt_tag, attention_verify_pack_q<dt_type, NAXP_HEAD_DIM, NAXP_TILE_BQ>) \
  SCRATCHY_KERNEL(attention_nax_paged_verify_split_##dt_tag, attention_nax_paged_wide<dt_type, NAXP_TILE_BQ, NAXP_TILE_BK, NAXP_HEAD_DIM, NAXP_TILE_WM, NAXP_TILE_WN, NAXP_BLOCK_SIZE, float, true, NAXP_SPLITS>)
INST_VERIFY(f16, half)
INST_VERIFY(bf16, bfloat)
