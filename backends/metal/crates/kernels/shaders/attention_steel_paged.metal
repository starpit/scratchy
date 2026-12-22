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

// The tile from the bake's constants: Q rows a threadgroup, keys a step, warps along the rows
// and along the head. The head dim and the page are the bake's constants too.
#define INST_STEEL_PAGED_TILED(dt_tag, dt_type) \
  SCRATCHY_KERNEL(attention_steel_paged_##dt_tag, attention_paged<dt_type, STEEL_TILE_BQ, STEEL_TILE_BK, ATTN_PAGED_HEAD_DIM, STEEL_TILE_WM, STEEL_TILE_WN, ATTN_PAGED_BLOCK_SIZE, float>) \
  SCRATCHY_KERNEL(rope_once_steel_##dt_tag, rope_once_steel_kernel<dt_type, ATTN_PAGED_HEAD_DIM, ATTN_PAGED_BLOCK_SIZE>)

INST_STEEL_PAGED_TILED(f16, half)
INST_STEEL_PAGED_TILED(bf16, bfloat)
