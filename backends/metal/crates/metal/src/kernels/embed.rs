// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/embed.metal`.

// A gather: each token's row of the table.
scratchy_inference_macros::kernel! {
    embed in "embed",
    symbols: {
        elem(table) = f16 => embed_f16_specialized,
        elem(table) = bf16 => embed_bf16_specialized,
    },
    claims: { y = embed(ids, table) },
    shape: { y = [rows(ids), cols(table)] of elem(table) },
    const: {
        EMBED_M = rows(ids),
        EMBED_HIDDEN_SIZE = cols(table),
    },
    bind: { out = write y, table = read table, indices = read ids },
    grid: [div_ceil(rows(ids), 256), 1, 1] of [256, 1, 1],
}
