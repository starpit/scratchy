// SPDX-License-Identifier: Apache-2.0
//! `silumul.py`'s kernel.

/// The tiles of a row block the kernel holds at once: gate, up, the negation, the exponential,
/// the splat, the denominator, the activation and the product.
const LIVE_TILES: u64 = 8;

// `silu(gate) * up` over the whole region, in row blocks whose live tiles fit a core's LX: the
// blocks of `BLOCK_M` rows, then the rows left over.
scratchy_inference_macros::kernel! {
    silu_mul in "silumul",
    symbols: {
        elem(gate) = f16 => silumul_fwd,
    },
    claims: { y = mul(silu(gate), up) },
    const: {
        M = rows(gate),
        N = cols(gate),
        BLOCK_M = min(rows(gate), max(D::LX_FP16 / LIVE_TILES / cols(gate), 1)),
        BLOCK_N = cols(gate),
        N_TOTAL = cols(gate),
        C_START = 0,
        N_BLOCKS = rows(gate) / BLOCK_M,
        TAIL_H = rows(gate) % BLOCK_M,
    },
    bind: { desc_g = read gate, desc_u = read up, desc_o = write y },
    grid: [1],
}
