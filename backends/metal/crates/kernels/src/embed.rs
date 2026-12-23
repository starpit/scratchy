// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/embed.metal`.

// A gather: each token's row of the table.
scratchy_inference_macros::kernel! {
    embed in "embed",
    symbols: {
        (elem(table.codes), elem(table.scale)) = (f16, none) => embed_f16_specialized,
        (elem(table.codes), elem(table.scale)) = (bf16, none) => embed_bf16_specialized,
    },
    state: { ids: crate::state::Tokens },
    stored: { table: table },
    claims: { y = embed(ids, table) },
    gathers: y,
    shape: { y = [ids.ids[0], cols(table)] of elem(table) },
    const: {
        EMBED_M = ids.ids[0],
        EMBED_HIDDEN_SIZE = cols(table),
    },
    bind: { out = write y, table = read table.codes, indices = read ids.ids },
    grid: [div_ceil(ids.ids[0], 256), 1, 1] of [256, 1, 1],
}
