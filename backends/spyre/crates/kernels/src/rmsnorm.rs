// SPDX-License-Identifier: Apache-2.0
//! `rmsnorm.py`'s kernels.

// One program over the whole region: `M = BLOCK_M`, and the mean's `1 / D_MODEL` folded here.
scratchy_inference_macros::kernel! {
    rmsnorm in "rmsnorm",
    symbols: {
        (elem(x), elem(w)) = (f16, f16) => rmsnorm_fwd,
    },
    claims: { y = rmsnorm(x, w, eps = eps) },
    const: {
        M = rows(x),
        D_MODEL = cols(x),
        BLOCK_M = rows(x),
        EPS = eps,
        INV_D = 1.0 / float(cols(x)),
    },
    bind: { desc_x = read x, desc_w = read w, desc_o = write y },
    grid: [1],
}
