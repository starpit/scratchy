# SPDX-License-Identifier: Apache-2.0
"""A matmul per head — `SubOp::HeadMatmul`: multi-head latent attention's query absorption and
value decompression.

Head `h` reads the first `K` of its `LANES` lanes of `x` and writes its `N` lanes of the output,
through its own `[K, N]` kernel:

    out[:, h * N : (h + 1) * N] = x[:, h * LANES : h * LANES + K] @ W_h

THE WEIGHT IS A BANK OF KERNEL BLOCKS, ONE A HEAD — `desc_w` is `[HEADS, N * K]`, row `h` head
`h`'s weights `[N, K]`, row-major (the `[out, in]` every projection's weight is stored in). It is
read as `moe.py` reads a bank an expert at a time: one row, re-framed `[1, N, K]`, transposed into
the `[1, K, N]` kernel of ONE contraction. The ladder reads the row where it lies, so the load and
both shape ops move no byte; the bank's storage (16-bit, or float8 codes with a scale per output
channel) is the type the splice states `desc_w` at, and this text is the same for each.

The activation is a column tile of `x` and the output a column tile of `out`: a stick-major
`[M, HEADS * LANES]` activation holds head `h`'s lanes as a contiguous run of stick columns, and
so does the output.

THE SPLICE'S CONTRACT:

* PARAMETERS, IN ORDER: `desc_a`, `desc_w`, `desc_o` — the node's operands (activation, weight),
  then the output. A weight stored group-scaled adds its scales after them, as every group-scaled
  parameter's are.
* CONSTEXPRS: `M` rows, `HEADS`, `LANES` (a head's lanes of the activation), `K` (the lanes of
  them its kernel reads), `N` (a head's lanes of the output). `LANES`, `K` and `N` are whole
  sticks: the splice refuses any other.
* GRID: `[1]`.
"""

import triton
import triton.language as tl


@triton.jit
def head_matmul_fwd(desc_a, desc_w, desc_o,  #
                    M: tl.constexpr, HEADS: tl.constexpr, LANES: tl.constexpr,  #
                    K: tl.constexpr, N: tl.constexpr):
    a_desc = tl.make_tensor_descriptor(desc_a, shape=[M, HEADS * LANES],
                                       strides=[HEADS * LANES, 1],
                                       block_shape=[M, K])
    w_rows = tl.make_tensor_descriptor(desc_w, shape=[HEADS, N * K],
                                       strides=[N * K, 1],
                                       block_shape=[1, N * K])
    o_desc = tl.make_tensor_descriptor(desc_o, shape=[M, HEADS * N],
                                       strides=[HEADS * N, 1],
                                       block_shape=[M, N])
    for h in tl.static_range(HEADS):
        # x[:, h * LANES : h * LANES + K]
        a = tl.reshape(a_desc.load([0, h * LANES]), [1, M, K])
        # W_h, stored `[N, K]`
        w = tl.reshape(w_rows.load([h, 0]), [1, N, K])
        # An f16 product, as `matmul.py`'s: the device MAC rounds to f16 at every step.
        p = tl.dot(a, tl.trans(w, (0, 2, 1)), out_dtype=tl.float16)
        # out[:, h * N : (h + 1) * N]
        o_desc.store([0, h * N], tl.reshape(p, [M, N]))
