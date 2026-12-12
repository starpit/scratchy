# SPDX-License-Identifier: Apache-2.0
"""spyre-inference's `batched_decode_head_major_kernel`
(`spyre_inference/v1/attention/ops/batched_decode_head_major.py`, spyre-inference 297fc48), in
Triton: decode attention for several sequences in one launch over a head-major KV cache, each index
selecting a whole page with all its kv heads.

Their kernel, statement for statement, in the form their tiled walk takes
(`SPYRE_ATTN_FOR_EACH_TILE=1`, their default: `split_index`). Each block below names the line it is.
The operands are theirs, in their order:

* `query` `[num_tokens, num_heads * head_size]`, the whole batch's query rows;
* `rep_row_ids` `[entries]` int32, entry `j * num_seqs + s` holding sequence `s`'s query row;
* `k_pages` / `v_pages` the cache `[num_pages_total, num_kv_heads, block_size, head_size]`;
* `chunk_page_ids` `[num_chunks, entries, 1]` int32, chunk `c`'s entry `j * num_seqs + s` holding
  the page of block slot `j` of sequence `s`;
* `mask_by_chunk` `[num_chunks, blocks_per_chunk, num_seqs, 1, 1, block_size]`, their mask with its kv
  axis broadcast (`mask_bs_bb.expand(...)` over `num_kv_heads`), held at one row per (slot, sequence);
* `out`, whose first `num_seqs` rows the kernel stores (`out[:num_seqs].copy_(attn)`). Row `s` is
  sequence `s`'s, so a batch's live sequences sit in rows `0..n` and its padded ones after them:
  `paged_step::batch_sources` stages the rows that way and refuses any other count.

`ROWS_PER_PAGE` is 1, or `num_kv_heads` for a chunk of fewer than 8 entries (below).

`entries = blocks_per_chunk * num_seqs`. The walk is `walk_tiles` over the `num_chunks` chunks, the
carry seeded `(-inf, 0, 0)`. With more than one chunk each block slot keeps its own running softmax
(`_entry_local_update`), and the slots merge once after the walk (`_merge_entry_local`); with one
chunk the slots share one maximum per sequence (`reduce_chunk`).

Where Triton spells a torch op differently, the spelling is Triton's and the op is theirs:

* `tl.dot` is at most rank 3, so `torch.matmul(q, k_page.transpose(-2, -1))` over
  `[entries, kv, group, D] x [entries, kv, D, block]` is the rank-3 dot over `[entries * kv, group,
  D]`, the same per-(entry, kv) products, and its result is viewed back at
  `[blocks_per_chunk, num_seqs, kv, group, block]`; the `pv` matmul likewise;
* a `keepdim` reduction is the reduction with its axis re-inserted at its use (`x[..., None]`), so
  the softmax state is `[slots, num_seqs, kv, group]`, their `[slots, num_seqs, kv, group, 1]`
  without the unit axis, and the one-chunk state drops their leading unit slot axis too;
* `tl.exp` takes f32, so each `exp` widens its f16 argument and narrows the result (the ladder folds
  the pair back to the f16 op).

ONE FORM IS OURS, NOT THEIRS. Triton's gather takes at least 8 indices, and a chunk of their own
`blocks_per_chunk` (`batched_decode_chunking`) can hold fewer entries, whose whole pages Triton
cannot gather. Such a chunk gathers each page's kv heads as the folded cache's rows
(`ROWS_PER_PAGE = num_kv_heads`: `page * kv + a`, the per-sequence decode kernel's `kv_row_pool`
form), its query rows folded alike (`row * kv + a` of the query read `[num_tokens * kv, group *
head_size]`): `rep_row_ids` `[entries * kv]` and `chunk_page_ids` `[num_chunks, entries * kv]`,
entry `e`'s kv head `a` at `e * kv + a`. Their batched kernel never folds — its docstring: "folding
anyway measured roughly 1.5-2x slower" — so the fold is taken only below the floor, where the
alternative is more block slots than theirs. The floor then counts `entries * kv` rows, and only
where even those are under 8 does the chunk take more block slots than theirs, the slots past a
sequence's blocks masked and gathering page 0 — their own padding law ("padding columns gather
page 0 under an all -inf mask and contribute zero").
"""

import triton
import triton.language as tl


@triton.jit
def batched_decode_head_major_kernel(query, rep_row_ids, k_pages, v_pages,  #
                                     chunk_page_ids, mask_by_chunk, out,  #
                                     NUM_TOKENS: tl.constexpr, NUM_SEQS: tl.constexpr,  #
                                     BLOCKS_PER_CHUNK: tl.constexpr, NUM_CHUNKS: tl.constexpr,  #
                                     NUM_KV_HEADS: tl.constexpr,
                                     NUM_QUERIES_PER_KV: tl.constexpr,  #
                                     BLOCK_SIZE: tl.constexpr, HEAD_SIZE: tl.constexpr,  #
                                     NUM_PAGES: tl.constexpr, ROWS_PER_PAGE: tl.constexpr,  #
                                     SCALE: tl.constexpr):
    B: tl.constexpr = NUM_SEQS
    J: tl.constexpr = BLOCKS_PER_CHUNK
    KV: tl.constexpr = NUM_KV_HEADS
    G: tl.constexpr = NUM_QUERIES_PER_KV
    D: tl.constexpr = HEAD_SIZE
    NUM_HEADS: tl.constexpr = KV * G
    ENTRIES: tl.constexpr = J * B
    P: tl.constexpr = ROWS_PER_PAGE
    ROWS: tl.constexpr = ENTRIES * P
    PAGE: tl.constexpr = KV * BLOCK_SIZE * D

    # The query `[num_tokens * P, num_heads * D / P]`: token t's row r is row t * P + r.
    q_rows_desc = tl.make_tensor_descriptor(query, shape=[NUM_TOKENS * P, NUM_HEADS * D // P],
                                            strides=[NUM_HEADS * D // P, 1],
                                            block_shape=[1, NUM_HEADS * D // P])
    # rep_row_ids `[entries * P]`: entry e's row r at e * P + r, holding rep * P + r.
    rep_desc = tl.make_tensor_descriptor(rep_row_ids, shape=[ROWS], strides=[1],
                                         block_shape=[ROWS])
    # The cache `[num_pages * P, page / P]`: page p's row r is row p * P + r.
    k_rows = tl.make_tensor_descriptor(k_pages, shape=[NUM_PAGES * P, PAGE // P],
                                       strides=[PAGE // P, 1], block_shape=[1, PAGE // P])
    v_rows = tl.make_tensor_descriptor(v_pages, shape=[NUM_PAGES * P, PAGE // P],
                                       strides=[PAGE // P, 1], block_shape=[1, PAGE // P])
    # chunk_page_ids `[num_chunks, entries * P]`, contiguous: chunk c's rows are the ROWS at c * ROWS.
    ids_desc = tl.make_tensor_descriptor(chunk_page_ids, shape=[NUM_CHUNKS * ROWS], strides=[1],
                                         block_shape=[ROWS])
    # mask_by_chunk `[num_chunks, J, B, 1, 1, block]`: chunk c's tile is J * B rows of a block, one per
    # (block slot, sequence); every kv head reads its row through the broadcast below, as theirs does.
    masks = tl.make_tensor_descriptor(mask_by_chunk, shape=[NUM_CHUNKS * ENTRIES, BLOCK_SIZE],
                                      strides=[BLOCK_SIZE, 1],
                                      block_shape=[ENTRIES, BLOCK_SIZE])
    out_rows = tl.make_tensor_descriptor(out, shape=[NUM_TOKENS, NUM_HEADS * D],
                                         strides=[NUM_HEADS * D, 1], block_shape=[B, NUM_HEADS * D])

    # q = query.index_select(0, rep_row_ids).reshape(entries, num_kv_heads, num_queries_per_kv, D)
    rep = rep_desc.load([0])
    q = tl.reshape(q_rows_desc.gather(rep, 0), [ENTRIES * KV, G, D])

    if NUM_CHUNKS > 1:
        # use_entry_local: state_shape (blocks_per_chunk, num_seqs, num_kv_heads, G, 1)
        tile_max = tl.zeros([J, B, KV, G], dtype=tl.float16) - float("inf")
        tile_sum = tl.zeros([J, B, KV, G], dtype=tl.float16)
        tile_output = tl.zeros([J, B, KV, G, D], dtype=tl.float16)
        for c in tl.range(0, NUM_CHUNKS, 1):
            # page_ids = page_ids[0]; k_page = k_pages[page_ids].reshape(entries, KV, block, D)
            page_ids = ids_desc.load([c * ROWS])
            k_page = tl.reshape(k_rows.gather(page_ids, 0), [ENTRIES * KV, BLOCK_SIZE, D])
            v_page = tl.reshape(v_rows.gather(page_ids, 0), [ENTRIES * KV, BLOCK_SIZE, D])
            # if k_page.dtype != q.dtype: k_page = k_page.to(q.dtype); v_page = v_page.to(q.dtype)
            if k_page.dtype != q.dtype:
                k_page = k_page.to(q.dtype)
                v_page = v_page.to(q.dtype)
            # scores = torch.matmul(q, k_page.transpose(-2, -1)) * scale
            scores = tl.dot(q, tl.trans(k_page, (0, 2, 1)), out_dtype=tl.float16) * SCALE
            # sc = scores.reshape(J, B, KV, G, block) + mask_rows
            # one mask row per (block slot, sequence), sprayed over its kv heads' query rows
            mask_rows = tl.reshape(masks.load([c * ENTRIES, 0]), [J, B, BLOCK_SIZE])
            sc = tl.reshape(tl.reshape(scores, [J, B, KV * G, BLOCK_SIZE]) + mask_rows[:, :, None, :],
                            [J, B, KV, G, BLOCK_SIZE])
            # _entry_local_update: sc = torch.clamp(sc, min=torch.finfo(sc.dtype).min)
            sc = tl.maximum(sc, -65504.0)
            pos_max = tl.max(sc, 4)
            rescale = tl.exp((-tl.maximum(pos_max - tile_max, 0.0)).to(tl.float32)).to(tl.float16)
            new_max = tl.maximum(tile_max, pos_max)
            probs = tl.exp((sc - new_max[:, :, :, :, None]).to(tl.float32)).to(tl.float16)
            tile_sum = tile_sum * rescale + tl.sum(probs, 4).to(tl.float16)
            # pv(probs): torch.matmul(probs.reshape(entries, KV, G, block), v_page)
            pv = tl.dot(tl.reshape(probs, [ENTRIES * KV, G, BLOCK_SIZE]), v_page,
                        out_dtype=tl.float16)
            tile_output = tile_output * rescale[:, :, :, :, None] + tl.reshape(pv, [J, B, KV, G, D])
            tile_max = new_max
        # _merge_entry_local
        merged_max = tl.max(tile_max, 0)
        weight = tl.exp((tile_max - merged_max[None, :, :, :]).to(tl.float32)).to(tl.float16)
        merged_sum = tl.sum(weight * tile_sum, 0).to(tl.float16)
        merged_out = tl.sum(weight[:, :, :, :, None] * tile_output, 0).to(tl.float16)
        attn = tl.reshape(merged_out / merged_sum[:, :, :, None], [B, NUM_HEADS * D])
    else:
        # state_shape (1, num_seqs, num_kv_heads, G, 1)
        tile_max = tl.zeros([B, KV, G], dtype=tl.float16) - float("inf")
        tile_sum = tl.zeros([B, KV, G], dtype=tl.float16)
        tile_output = tl.zeros([B, KV, G, D], dtype=tl.float16)
        for c in tl.range(0, NUM_CHUNKS, 1):
            page_ids = ids_desc.load([c * ROWS])
            k_page = tl.reshape(k_rows.gather(page_ids, 0), [ENTRIES * KV, BLOCK_SIZE, D])
            v_page = tl.reshape(v_rows.gather(page_ids, 0), [ENTRIES * KV, BLOCK_SIZE, D])
            # if k_page.dtype != q.dtype: k_page = k_page.to(q.dtype); v_page = v_page.to(q.dtype)
            if k_page.dtype != q.dtype:
                k_page = k_page.to(q.dtype)
                v_page = v_page.to(q.dtype)
            scores = tl.dot(q, tl.trans(k_page, (0, 2, 1)), out_dtype=tl.float16) * SCALE
            # one mask row per (block slot, sequence), sprayed over its kv heads' query rows
            mask_rows = tl.reshape(masks.load([c * ENTRIES, 0]), [J, B, BLOCK_SIZE])
            sc = tl.reshape(tl.reshape(scores, [J, B, KV * G, BLOCK_SIZE]) + mask_rows[:, :, None, :],
                            [J, B, KV, G, BLOCK_SIZE])
            # chunk_max = torch.amax(torch.amax(sc, dim=-1, keepdim=True), dim=0, keepdim=True)
            chunk_max = tl.max(tl.max(sc, 4), 0)
            # rescale = torch.exp(-torch.relu(chunk_max - tile_max))
            rescale = tl.exp((-tl.maximum(chunk_max - tile_max, 0.0)).to(tl.float32)).to(tl.float16)
            new_max = tl.maximum(tile_max, chunk_max)
            # reduce_chunk(torch.exp(sc - new_max), v_page)
            probs = tl.exp((sc - new_max[None, :, :, :, None]).to(tl.float32)).to(tl.float16)
            chunk_sum = tl.sum(tl.sum(probs, 4), 0).to(tl.float16)
            pv = tl.dot(tl.reshape(probs, [ENTRIES * KV, G, BLOCK_SIZE]), v_page,
                        out_dtype=tl.float16)
            chunk_out = tl.sum(tl.reshape(pv, [J, B, KV, G, D]), 0).to(tl.float16)
            tile_sum = tile_sum * rescale + chunk_sum
            tile_output = tile_output * rescale[:, :, :, None] + chunk_out
            tile_max = new_max
        # attn = (tile_output / tile_sum).reshape(num_seqs, num_heads, head_size)
        attn = tl.reshape(tile_output / tile_sum[:, :, :, None], [B, NUM_HEADS * D])
    # out[:num_seqs].copy_(attn)
    out_rows.store([0, 0], attn)


# THE BATCHED DECODE ABOVE OVER A LATENT CACHE (multi-head latent attention, absorbed): one kv head
# every query head shares, its key `K_SIZE` lanes (the token's rotated rope key) and its value
# `V_SIZE` lanes (the token's latent). A head's score over a cached token is its key query against
# the key PLUS its value query against the value, and its output is the softmax-weighted values,
# `out` `[num_tokens, num_heads * V_SIZE]`. The index tables, the masks, the chunking and both
# softmax forms are the kernel above's at `num_kv_heads = 1`; a page's `ROWS_PER_PAGE` rows cut
# its keys and its values alike.
#
# A HEAD'S KEY QUERY IS `K_SIZE` OF ITS `Q_SIZE` LANES OF `query` `[num_tokens, num_heads * Q_SIZE]`
# (the rotated part of the head's query, where the model's projection left it): `key_lanes`
# `[Q_SIZE, K_SIZE]` holds a one where a head's lane is that key lane and a zero elsewhere, so one
# `tl.dot` against it reads every head's key query. Its value query is its `V_SIZE` lanes of
# `query_v` `[num_tokens, num_heads * V_SIZE]`. Both follow `out`, so every operand the kernel
# above has sits at the kernel above's position.
@triton.jit
def batched_decode_latent_kernel(query, rep_row_ids, k_pages, v_pages,  #
                                 chunk_page_ids, mask_by_chunk, out, key_lanes, query_v,  #
                                 NUM_TOKENS: tl.constexpr, NUM_SEQS: tl.constexpr,  #
                                 BLOCKS_PER_CHUNK: tl.constexpr, NUM_CHUNKS: tl.constexpr,  #
                                 NUM_HEADS: tl.constexpr, BLOCK_SIZE: tl.constexpr,  #
                                 Q_SIZE: tl.constexpr, K_SIZE: tl.constexpr,  #
                                 V_SIZE: tl.constexpr,  #
                                 NUM_PAGES: tl.constexpr, ROWS_PER_PAGE: tl.constexpr,  #
                                 SCALE: tl.constexpr):
    B: tl.constexpr = NUM_SEQS
    J: tl.constexpr = BLOCKS_PER_CHUNK
    G: tl.constexpr = NUM_HEADS
    ENTRIES: tl.constexpr = J * B
    P: tl.constexpr = ROWS_PER_PAGE
    ROWS: tl.constexpr = ENTRIES * P
    K_PAGE: tl.constexpr = BLOCK_SIZE * K_SIZE
    V_PAGE: tl.constexpr = BLOCK_SIZE * V_SIZE

    # Each query `[num_tokens * P, width / P]`: token t's row r is row t * P + r.
    q_rows_desc = tl.make_tensor_descriptor(query, shape=[NUM_TOKENS * P, G * Q_SIZE // P],
                                            strides=[G * Q_SIZE // P, 1],
                                            block_shape=[1, G * Q_SIZE // P])
    lanes = tl.make_tensor_descriptor(key_lanes, shape=[Q_SIZE, K_SIZE], strides=[K_SIZE, 1],
                                      block_shape=[Q_SIZE, K_SIZE])
    qv_rows_desc = tl.make_tensor_descriptor(query_v, shape=[NUM_TOKENS * P, G * V_SIZE // P],
                                             strides=[G * V_SIZE // P, 1],
                                             block_shape=[1, G * V_SIZE // P])
    # rep_row_ids `[entries * P]`: entry e's row r at e * P + r, holding rep * P + r.
    rep_desc = tl.make_tensor_descriptor(rep_row_ids, shape=[ROWS], strides=[1],
                                         block_shape=[ROWS])
    # Each cache `[num_pages * P, page / P]`: page p's row r is row p * P + r.
    k_rows = tl.make_tensor_descriptor(k_pages, shape=[NUM_PAGES * P, K_PAGE // P],
                                       strides=[K_PAGE // P, 1], block_shape=[1, K_PAGE // P])
    v_rows = tl.make_tensor_descriptor(v_pages, shape=[NUM_PAGES * P, V_PAGE // P],
                                       strides=[V_PAGE // P, 1], block_shape=[1, V_PAGE // P])
    ids_desc = tl.make_tensor_descriptor(chunk_page_ids, shape=[NUM_CHUNKS * ROWS], strides=[1],
                                         block_shape=[ROWS])
    masks = tl.make_tensor_descriptor(mask_by_chunk, shape=[NUM_CHUNKS * ENTRIES, BLOCK_SIZE],
                                      strides=[BLOCK_SIZE, 1],
                                      block_shape=[ENTRIES, BLOCK_SIZE])
    out_rows = tl.make_tensor_descriptor(out, shape=[NUM_TOKENS, G * V_SIZE],
                                         strides=[G * V_SIZE, 1], block_shape=[B, G * V_SIZE])

    rep = rep_desc.load([0])
    # each head's key query: the lanes of its query `key_lanes` picks
    qk = tl.reshape(tl.dot(tl.reshape(q_rows_desc.gather(rep, 0), [1, ENTRIES * G, Q_SIZE]),
                           tl.reshape(lanes.load([0, 0]), [1, Q_SIZE, K_SIZE]),
                           out_dtype=tl.float16), [ENTRIES, G, K_SIZE])
    qv = tl.reshape(qv_rows_desc.gather(rep, 0), [ENTRIES, G, V_SIZE])

    if NUM_CHUNKS > 1:
        tile_max = tl.zeros([J, B, G], dtype=tl.float16) - float("inf")
        tile_sum = tl.zeros([J, B, G], dtype=tl.float16)
        tile_output = tl.zeros([J, B, G, V_SIZE], dtype=tl.float16)
        for c in tl.range(0, NUM_CHUNKS, 1):
            page_ids = ids_desc.load([c * ROWS])
            k_page = tl.reshape(k_rows.gather(page_ids, 0), [ENTRIES, BLOCK_SIZE, K_SIZE])
            v_page = tl.reshape(v_rows.gather(page_ids, 0), [ENTRIES, BLOCK_SIZE, V_SIZE])
            if k_page.dtype != qk.dtype:
                k_page = k_page.to(qk.dtype)
                v_page = v_page.to(qk.dtype)
            # scores = (q_k @ k_pageᵀ + q_v @ v_pageᵀ) * scale
            scores = (tl.dot(qk, tl.trans(k_page, (0, 2, 1)), out_dtype=tl.float16)
                      + tl.dot(qv, tl.trans(v_page, (0, 2, 1)), out_dtype=tl.float16)) * SCALE
            mask_rows = tl.reshape(masks.load([c * ENTRIES, 0]), [J, B, BLOCK_SIZE])
            sc = tl.reshape(scores, [J, B, G, BLOCK_SIZE]) + mask_rows[:, :, None, :]
            sc = tl.maximum(sc, -65504.0)
            pos_max = tl.max(sc, 3)
            rescale = tl.exp((-tl.maximum(pos_max - tile_max, 0.0)).to(tl.float32)).to(tl.float16)
            new_max = tl.maximum(tile_max, pos_max)
            probs = tl.exp((sc - new_max[:, :, :, None]).to(tl.float32)).to(tl.float16)
            tile_sum = tile_sum * rescale + tl.sum(probs, 3).to(tl.float16)
            pv = tl.dot(tl.reshape(probs, [ENTRIES, G, BLOCK_SIZE]), v_page,
                        out_dtype=tl.float16)
            tile_output = tile_output * rescale[:, :, :, None] + tl.reshape(pv, [J, B, G, V_SIZE])
            tile_max = new_max
        merged_max = tl.max(tile_max, 0)
        weight = tl.exp((tile_max - merged_max[None, :, :]).to(tl.float32)).to(tl.float16)
        merged_sum = tl.sum(weight * tile_sum, 0).to(tl.float16)
        merged_out = tl.sum(weight[:, :, :, None] * tile_output, 0).to(tl.float16)
        attn = tl.reshape(merged_out / merged_sum[:, :, None], [B, G * V_SIZE])
    else:
        tile_max = tl.zeros([B, G], dtype=tl.float16) - float("inf")
        tile_sum = tl.zeros([B, G], dtype=tl.float16)
        tile_output = tl.zeros([B, G, V_SIZE], dtype=tl.float16)
        for c in tl.range(0, NUM_CHUNKS, 1):
            page_ids = ids_desc.load([c * ROWS])
            k_page = tl.reshape(k_rows.gather(page_ids, 0), [ENTRIES, BLOCK_SIZE, K_SIZE])
            v_page = tl.reshape(v_rows.gather(page_ids, 0), [ENTRIES, BLOCK_SIZE, V_SIZE])
            if k_page.dtype != qk.dtype:
                k_page = k_page.to(qk.dtype)
                v_page = v_page.to(qk.dtype)
            scores = (tl.dot(qk, tl.trans(k_page, (0, 2, 1)), out_dtype=tl.float16)
                      + tl.dot(qv, tl.trans(v_page, (0, 2, 1)), out_dtype=tl.float16)) * SCALE
            mask_rows = tl.reshape(masks.load([c * ENTRIES, 0]), [J, B, BLOCK_SIZE])
            sc = tl.reshape(scores, [J, B, G, BLOCK_SIZE]) + mask_rows[:, :, None, :]
            chunk_max = tl.max(tl.max(sc, 3), 0)
            rescale = tl.exp((-tl.maximum(chunk_max - tile_max, 0.0)).to(tl.float32)).to(tl.float16)
            new_max = tl.maximum(tile_max, chunk_max)
            probs = tl.exp((sc - new_max[None, :, :, None]).to(tl.float32)).to(tl.float16)
            chunk_sum = tl.sum(tl.sum(probs, 3), 0).to(tl.float16)
            pv = tl.dot(tl.reshape(probs, [ENTRIES, G, BLOCK_SIZE]), v_page,
                        out_dtype=tl.float16)
            chunk_out = tl.sum(tl.reshape(pv, [J, B, G, V_SIZE]), 0).to(tl.float16)
            tile_sum = tile_sum * rescale + chunk_sum
            tile_output = tile_output * rescale[:, :, None] + chunk_out
            tile_max = new_max
        attn = tl.reshape(tile_output / tile_sum[:, :, None], [B, G * V_SIZE])
    out_rows.store([0, 0], attn)
