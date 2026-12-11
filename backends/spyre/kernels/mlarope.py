# SPDX-License-Identifier: Apache-2.0
"""Multi-head latent attention's query rotation — `SubOp::MlaRopeQ`: each head's rope part rotated
at its row's position.

A head is `LANES` lanes of `x`: `NOPE` un-rotated lanes, then the `ROPE` lanes this kernel rotates
(`NOPE + ROPE == LANES`). Head `h`'s rope part is

    x_r = x[:, h * LANES + NOPE : (h + 1) * LANES]
    out[:, h * LANES + NOPE : (h + 1) * LANES] = x_r * cos + (x_r @ P) * sin

`cos` and `sin` are `[M, ROPE]`: row `r` its position's angles, each pair's angle at both of the
pair's lanes, the one table every head reads. `P` is the pairing's signed lane permutation, `x_r @
P` the pair partner of every lane under its sign: for adjacent pairs `(2i, 2i + 1)`,
`(x_r @ P)[2i] = -x_r[2i + 1]` and `(x_r @ P)[2i + 1] = x_r[2i]`. The kernel states no pairing of its
own: `P` is an operand, presented `[out, in]` as every kernel is (`matmul.py`'s transposed form).

SEVERAL HEADS. The kernel is one `tl.dot` a head beside the products and the sum, which the walk
lowers op by op. At one head it would be a single dot beside other compute, which the front end's
matmul contract (`spyre-dot-to-linalg`) refuses: a one-head rotation states its `x @ P` as the
matmul it is.

ONE HEAD — the shared rope key, a plane that is one head and all rope — is two programs:
`matmul.py`'s contraction of the key against `P` into the output, then `mla_rope_turn`, which
reads that partner where it lies and writes the rotated key over it (`out = x * cos + out * sin`).

THE UN-ROTATED LANES ARE NOT THIS KERNEL'S. It writes each head's rope part and nothing else; a
head's `NOPE` lanes reach the output as a block copy (`blockcopy.py`), the lowering's own.

THE SPLICE'S CONTRACT:

* PARAMETERS, IN ORDER: `desc_x`, `desc_cos`, `desc_sin`, `desc_p`, `desc_o`.
* CONSTEXPRS: `M` rows, `HEADS`, `LANES` (a head's lanes), `NOPE` (the lanes of them before its
  rope part), `ROPE`. `LANES`, `NOPE` and `ROPE` are whole sticks: the splice refuses any other.
* GRID: `[1]`.

`mla_rope_turn`'s: PARAMETERS `desc_x`, `desc_cos`, `desc_sin`, `desc_o` (the partner on entry,
the rotated key on return); CONSTEXPRS `M` rows and `ROPE`, whole sticks; GRID `[1]`.
"""

import triton
import triton.language as tl


@triton.jit
def _turn(x, partner, c, s):
    return x * c + partner * s


@triton.jit
def mla_rope_fwd(desc_x, desc_cos, desc_sin, desc_p, desc_o,  #
                 M: tl.constexpr, HEADS: tl.constexpr, LANES: tl.constexpr,  #
                 NOPE: tl.constexpr, ROPE: tl.constexpr):
    tl.static_assert(NOPE + ROPE == LANES)
    width = HEADS * LANES
    x_desc = tl.make_tensor_descriptor(desc_x, shape=[M, width], strides=[width, 1],
                                       block_shape=[M, ROPE])
    o_desc = tl.make_tensor_descriptor(desc_o, shape=[M, width], strides=[width, 1],
                                       block_shape=[M, ROPE])
    cos_desc = tl.make_tensor_descriptor(desc_cos, shape=[M, ROPE], strides=[ROPE, 1],
                                         block_shape=[M, ROPE])
    sin_desc = tl.make_tensor_descriptor(desc_sin, shape=[M, ROPE], strides=[ROPE, 1],
                                         block_shape=[M, ROPE])
    p_desc = tl.make_tensor_descriptor(desc_p, shape=[ROPE, ROPE], strides=[ROPE, 1],
                                       block_shape=[ROPE, ROPE])
    for h in tl.static_range(HEADS):
        col = h * LANES + NOPE
        x = x_desc.load([0, col])
        c = cos_desc.load([0, 0])
        s = sin_desc.load([0, 0])
        # P, presented `[out, in]`
        p = p_desc.load([0, 0]).T
        # f16 accumulator, as `matmul.py`'s: the device MAC rounds to f16 at every step. Each
        # output lane sums one nonzero term, so the partner is exact.
        acc = tl.zeros([M, ROPE], dtype=tl.float16)
        rot = tl.dot(x, p, acc)
        o_desc.store([0, col], _turn(x, rot, c, s))


@triton.jit
def mla_rope_turn(desc_x, desc_cos, desc_sin, desc_o,  #
                  M: tl.constexpr, ROPE: tl.constexpr):
    x_desc = tl.make_tensor_descriptor(desc_x, shape=[M, ROPE], strides=[ROPE, 1],
                                       block_shape=[M, ROPE])
    cos_desc = tl.make_tensor_descriptor(desc_cos, shape=[M, ROPE], strides=[ROPE, 1],
                                         block_shape=[M, ROPE])
    sin_desc = tl.make_tensor_descriptor(desc_sin, shape=[M, ROPE], strides=[ROPE, 1],
                                         block_shape=[M, ROPE])
    o_desc = tl.make_tensor_descriptor(desc_o, shape=[M, ROPE], strides=[ROPE, 1],
                                       block_shape=[M, ROPE])
    x = x_desc.load([0, 0])
    c = cos_desc.load([0, 0])
    s = sin_desc.load([0, 0])
    # x @ P, where the contraction left it
    partner = o_desc.load([0, 0])
    o_desc.store([0, 0], _turn(x, partner, c, s))
