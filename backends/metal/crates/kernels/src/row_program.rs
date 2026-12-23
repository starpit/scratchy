// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/row_program.metal`: a few row-wise ops over one width run as one
//! program, the row held in registers between them. The program is the kernel's constants: an
//! instruction's word and its two floats, each instruction.

use crate::ROW_PROGRAM_ROWS;

/// An instruction's operation.
const LOAD: u64 = 0;
const ADD: u64 = 1;
const NORM: u64 = 2;
const STORE: u64 = 5;

/// An instruction's word: its operation, the register or output it writes, the registers or
/// input it reads, and the gain it reads.
const fn word(op: u64, dst: u64, a: u64, b: u64, gain: u64) -> u64 {
    op | dst << 4 | a << 8 | b << 12 | gain << 16
}

// A residual add and the norm of its sum, a few rows: both rows loaded, summed, normed, the sum
// stored over the residual and the norm in a buffer of its own. The add's first operand is the
// delta, its second the residual. A program reads rows a step computed: main groups a row-wise
// op into one only where what it reads is another op's or a weight, so the add of the embedded
// rows stays `fused_add_rmsnorm`'s.
scratchy_inference_macros::kernel! {
    add_rmsnorm_rows in "row_program",
    symbols: {
        (elem(a), elem(w)) = (f16, f16) => row_program_f16_s_f16,
        (elem(a), elem(w)) = (bf16, f16) => row_program_bf16_s_f16,
        (elem(a), elem(w)) = (bf16, bf16) => row_program_bf16_s_bf16,
        (elem(a), elem(w)) = (f16, bf16) => row_program_f16_s_bf16,
    },
    stored: { w: norm_gain },
    claims: { r = add(a, b); y = rmsnorm(r, w, eps = eps) },
    const: {
        RP_WIDTH = cols(a),
        RP_THREADS = D::MAX_THREADS,
        RP_LEN = 6,
        RP_WORD_0 = word(LOAD, 0, 0, 0, 0),
        RP_F_0 = 0.0,
        RP_G_0 = 0.0,
        RP_WORD_1 = word(LOAD, 1, 1, 0, 0),
        RP_F_1 = 0.0,
        RP_G_1 = 0.0,
        RP_WORD_2 = word(ADD, 2, 0, 1, 0),
        RP_F_2 = 0.0,
        RP_G_2 = 0.0,
        RP_WORD_3 = word(NORM, 3, 2, 0, 0),
        RP_F_3 = eps,
        RP_G_3 = 0.0,
        RP_WORD_4 = word(STORE, 0, 2, 0, 0),
        RP_F_4 = 0.0,
        RP_G_4 = 0.0,
        RP_WORD_5 = word(STORE, 1, 3, 0, 0),
        RP_F_5 = 0.0,
        RP_G_5 = 0.0,
    },
    bind: {
        in0 = read a,
        in1 = read b,
        out0 @ 4 = write r in b,
        out1 = write y,
        g0 @ 7 = read w,
    },
    requires: rows(a) <= ROW_PROGRAM_ROWS && !gathered(a) && !gathered(b),
    grid: [rows(a), 1, 1] of [D::MAX_THREADS, 1, 1],
    live: [a],
}
