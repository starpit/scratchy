// SPDX-License-Identifier: Apache-2.0
//! `elementwise.py`'s kernels.

/// The tiles of a row block a binary kernel holds at once: its two operands and its result.
const BINARY_LIVE_TILES: u64 = 3;

// A sum over the whole region, in row blocks whose live tiles fit a core's LX.
scratchy_inference_macros::kernel! {
    add in "elementwise",
    symbols: {
        elem(a) = f16 => add_fwd,
    },
    claims: { y = add(a, b) },
    const: {
        M = rows(a),
        N = cols(a),
        BLOCK_M = min(rows(a), max(D::LX_FP16 / BINARY_LIVE_TILES / cols(a), 1)),
        BLOCK_N = cols(a),
        N_TOTAL = cols(a),
        C_START = 0,
        N_BLOCKS = rows(a) / BLOCK_M,
        TAIL_H = rows(a) % BLOCK_M,
    },
    bind: { desc_a = read a, desc_b = read b, desc_o = write y },
    grid: [1],
}
