# SPDX-License-Identifier: Apache-2.0
"""A matmul per head — `SubOp::HeadMatmul`: multi-head latent attention's query absorption and
value decompression.

Head `h` reads the first `K` of its `LANES` lanes of `x` and writes its `N` lanes of the output,
through its own `[K, N]` kernel:

    out[:, h * N : (h + 1) * N] = x[:, h * LANES : h * LANES + K] @ W_h

ONE `tl.dot` A HEAD, each over a column tile of `x`, a row tile of the weight and a column tile
of the output. The ladder lowers each to one windowed contraction: a stick-major `[M, HEADS *
LANES]` activation holds head `h`'s lanes as a contiguous run of stick columns, and so does the
output.

THE WEIGHT IS ONE KERNEL. It is presented as every kernel is, `[out, in]`: `[HEADS * N, K]`, head
`h`'s block its rows `h * N ..`. Staged, that is the kernel `[K, HEADS * N]`, whose out sticks are
the heads' blocks one after another (a bank of kernel blocks' law), so each head's contraction
reads its block where it lies. The `.T` over the load is `matmul.py`'s transposed form.

THE SPLICE'S CONTRACT:

* PARAMETERS, IN ORDER: `desc_a`, `desc_w`, `desc_o` — the node's operands (activation, weight),
  then the output.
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
    w_desc = tl.make_tensor_descriptor(desc_w, shape=[HEADS * N, K],
                                       strides=[K, 1],
                                       block_shape=[N, K])
    o_desc = tl.make_tensor_descriptor(desc_o, shape=[M, HEADS * N],
                                       strides=[HEADS * N, 1],
                                       block_shape=[M, N])
    for h in tl.static_range(HEADS):
        # x[:, h * LANES : h * LANES + K]
        a = a_desc.load([0, h * LANES])
        # W_h, presented `[N, K]`
        w = w_desc.load([h * N, 0]).T
        # f16 accumulator, as `matmul.py`'s: the device MAC rounds to f16 at every step.
        acc = tl.zeros([M, N], dtype=tl.float16)
        p = tl.dot(a, w, acc)
        # out[:, h * N : (h + 1) * N]
        o_desc.store([0, h * N], p)
