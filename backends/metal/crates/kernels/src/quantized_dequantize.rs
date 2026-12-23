// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/quantized_dequantize.metal`: a gather from a table stored as
//! MLX-affine codes, each row dequantized as it is gathered.

use crate::signed;

/// The inputs one scale covers: none where the table states no scale.
const fn group(inputs: u64, scales: u64) -> u64 {
    match scales {
        0 => 0,
        scales => inputs / scales,
    }
}

/// The bits of one code, from the words a row of `inputs` codes packs into.
const fn bits(inputs: u64, words: u64) -> u64 {
    match inputs {
        0 => 0,
        inputs => words * 32 / inputs,
    }
}

// Each token's row of the table: a thread reads one byte of codes and writes the entries it
// holds.
scratchy_inference_macros::kernel! {
    affine_embed in "quantized_dequantize",
    symbols: {
        (elem(table), elem(table.scale), elem(table.offset), elem(table.codes),
            group(cols(table), cols(table.scale)), bits(cols(table), cols(table.codes)))
            = (f16 | bf16, f16, f16, u32, 32 | 64 | 128, 4 | 8)
            => "affine_embed_{0}_s_{1}_gs_{4}_b_{5}",
        (elem(table), elem(table.scale), elem(table.offset), elem(table.codes),
            group(cols(table), cols(table.scale)), bits(cols(table), cols(table.codes)))
            = (f16 | bf16, bf16, bf16, u32, 32 | 64 | 128, 4 | 8)
            => "affine_embed_{0}_s_{1}_gs_{4}_b_{5}",
    },
    state: { ids: crate::state::Tokens },
    stored: { table: table },
    claims: { y = embed(ids, table) },
    shape: { y = [ids.ids[0], cols(table)] of elem(table) },
    const: {
        AFFINE_EMBED_HIDDEN_SIZE = cols(table),
        AFFINE_CODES_OFFSET8: bool =
            signed(D::SIGNED_CODES, bits(cols(table), cols(table.codes))),
    },
    bind: {
        w = read table.codes,
        scales = read table.scale,
        biases = read table.offset,
        indices = read ids.ids,
        out = write y,
    },
    grid: [
        div_ceil(cols(table) * bits(cols(table), cols(table.codes)) / 8, 256),
        ids.ids[0],
        1,
    ] of [256, 1, 1],
}
