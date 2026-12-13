# SPDX-License-Identifier: Apache-2.0
"""Routed experts: the three programs the shared fold pass makes of a MoE block
(`scratchy_subtile::tape_folding`, under Spyre's table, `node_folds.rs`), each the tape's own ops.

THE MATH IS THE TAPE'S, op for op (`crates/compiler/subtile/src/subtile_ir.rs`, each `SubOp`'s doc):

* `moe_route` — a `Route` fold: driven at `RouteTopK`, with the `RouteArgsort` and the key step
  (`pre`) it absorbs, and its `RouteGatherScores` and score stages as its epilogues. It stores the
  picks (`RouteTopK`'s output) and the last stage's scores.
* `moe_gate_up_*` — an `ExpertActivation` fold: `ExpertGatedAct` with the gate and up
  `ExpertMatmul`s it reads. Each (token, pick) pair's activations.
* `moe_down_*` — an `ExpertCombined` fold: `ExpertCombine` with its `ExpertUnsort` and the down
  `ExpertMatmul`. Each token's pairs' down projections, weighted by their scores and summed.

The `ExpertSort` between the route and the experts runs no program: a pair's rows are its token's
own (`x`'s row `t` for each pair `(t, s)`), and each expert program reads the token rows and the
picks the sort reads.

THE ACTIVATIONS are the form's own (`ExpertGeometry::staged_act`). The gathered programs hold each
token's pairs, one column block a token: `[SLOTS, TOKENS · I]`, block `t`'s row `s` token `t`'s
slot `s`'s. `SLOTS` (the splice's) is `TOP_K` at whole groups of a descriptor gather's rows, each
pad slot expert 0 at weight 0. A gathered contraction states the token's row 4 times — Triton-spyre's
`tl.dot` needs M >= 4 (premises 4.1) — and the toolchain runs it over the one row they are copies
of (`sink_broadcasts`), so the gate·up stores each slot's row once and the down states it again.
The persistent programs
compute every expert over every token, and hold each expert's, a trip's `GROUP` experts one column
block: `[GROUP · TOKENS, (E / GROUP) · I]`, block `c`'s row `j · TOKENS + t` expert `c · GROUP + j`
over token `t` — the down weighs each by the token's pick of it, or an exact 0. A column block over
every row is the frame a batched contraction reads and writes, its row slices the trip's experts.

THE ROUTE (`KEYS`, then the tail stages in the fold's order, each where the tape states it):

* `KEYS == "logits"`: the picks are ordered by the logits and gather them.
  `KEYS == "sigmoid_bias"` (`RouteSigmoidBias`): the picks are ordered by each sigmoid plus its
  expert's bias (`router_row`), and gather the sigmoids. The sigmoid is spelled
  `1 / (1 + exp(-logits))` with a splatted 1 as the numerator: the longhand the lowering reads as
  the device's one `sigmoid`.
* `RouteArgsort` + `RouteTopK`: round `s` takes each row's largest key among the experts not yet
  taken, and the lowest expert holding it, into slot `s` — `torch.topk`'s order, descending, ties to
  the lower index. The rounds run in the keys' 16-bit dtype, as `torch.topk` returns them: each
  round's value is one of the row's own keys, and each lane below 2048 is exact.
* `RouteScale` (`SCALE`, 1.0 where the tape states none): the 16-bit scores times the constant.
* `RouteSoftmax` / `RouteRenorm` (`NORM`): a softmax over the picks, or the picks divided by their
  sum.
* `RouteExpertScale` (`EXPERT_SCALE`): each pick's 16-bit weight times its expert's `router_row`.
* `RouteScale` (`LAST_SCALE`): times the constant.

THE EXPERTS, in two forms each, by the expert bytes they move (the splice's `gathered`): the
gathered form (few pairs) gathers each token's picked experts' blocks; the persistent form walks
every expert once, `GROUP` experts a trip, over every token, each token's output weighted by its
pick of the expert or an exact 0.
The banks are out-major (`[out, in]`), so the programs contract against their transposes: `gate`
and `up` `[E · I, H]`, `down` `[E · H, I]`, each expert's rows one after another.

A rank-3 reduction runs along the leading or the trailing axis, never the middle one, and a tensor
a program loads is sprayed along a leading axis only: a value sprayed along the trailing axis is a
reduction's output.
"""

import triton
import triton.language as tl


@triton.jit
def _gelu_tanh(x):
    # `ExpertGatedAct` gelu, the tanh form: x / (1 + exp(-2 sqrt(2/pi) (x + 0.044715 x^3))), the
    # cubic in fp32, as `elementwise.py`'s `gelu_fwd` spells it.
    x32 = x.to(tl.float32)
    v = 1.5957691216057308 * (x32 + 0.044715 * x32 * x32 * x32)
    e = tl.exp(-v).to(tl.float16)
    return tl.fdiv(x, 1.0 + e)


@triton.jit
def _silu(x):
    # `ExpertGatedAct` silu: x / (1 + exp(-x)), as `silumul.py` spells it.
    e = tl.exp((-x).to(tl.float32)).to(tl.float16)
    return tl.fdiv(x, 1.0 + e)


@triton.jit
def _gated_act(x, ACT: tl.constexpr):
    # The gate's activation, the one `ExpertGatedAct` states.
    if ACT == "silu":
        y = _silu(x)
    else:
        tl.static_assert(ACT == "gelu", "an activation this kernel computes: silu or gelu")
        y = _gelu_tanh(x)
    return y


@triton.jit
def _slotted(v, TOP_K: tl.constexpr, SLOTS: tl.constexpr):
    # The `[1, TOP_K]` row at its `[1, SLOTS]` slots, each pad slot an exact 0: the row itself at
    # whole slots, else the one lane each slot names, every other lane adding an exact 0.
    if TOP_K == SLOTS:
        out = v
    else:
        at = tl.arange(0, TOP_K)[None, :].to(tl.float16)
        slots = tl.arange(0, SLOTS)[None, :].to(tl.float16)
        out = tl.zeros([1, SLOTS], dtype=v.dtype)
        for s in tl.static_range(TOP_K):
            out = tl.where(slots == s, tl.sum(tl.where(at == s, v, 0.0), 1)[:, None], out)
    return out


@triton.jit
def _gather_rows(entries, N: tl.constexpr, STICK: tl.constexpr):
    # Each entry of the `[1, N]` row across one stick (`STICK`, the device's), widened, and taken
    # as the max over the stick — every lane holds the entry, so the max is the entry whatever
    # order the widen holds the lanes in — then the int32 row index a gather takes.
    wide = tl.broadcast_to(tl.reshape(entries, [N, 1]), [N, STICK]).to(tl.float32)
    return tl.max(wide, 1).to(tl.int32)


@triton.jit
def moe_route(router_logits, router_row, indices, scores,  #
              TOKENS: tl.constexpr, E: tl.constexpr, TOP_K: tl.constexpr,  #
              KEYS: tl.constexpr, SCALE: tl.constexpr, NORM: tl.constexpr,  #
              EXPERT_SCALE: tl.constexpr, LAST_SCALE: tl.constexpr):
    l_desc = tl.make_tensor_descriptor(router_logits, shape=[TOKENS, E], strides=[E, 1],
                                       block_shape=[TOKENS, E])
    r_desc = tl.make_tensor_descriptor(router_row, shape=[1, E], strides=[E, 1],
                                       block_shape=[1, E])
    i_desc = tl.make_tensor_descriptor(indices, shape=[TOKENS, TOP_K], strides=[TOP_K, 1],
                                       block_shape=[TOKENS, TOP_K])
    s_desc = tl.make_tensor_descriptor(scores, shape=[TOKENS, TOP_K], strides=[TOP_K, 1],
                                       block_shape=[TOKENS, TOP_K])
    # The expert lanes and the slots as fp16 values: the device's compare (`equal`) and select
    # (`where3`) are float ops, and every lane below 2048 is exact in fp16.
    tl.static_assert(E <= 2048, "the expert lanes are fp16 values, exact below 2048")
    lanes = tl.arange(0, E)[None, :].to(tl.float16)
    slots = tl.arange(0, TOP_K)[None, :].to(tl.float16)
    logits = l_desc.load([0, 0])
    row = r_desc.load([0, 0])
    # The values the picks gather, and the keys they are ordered by.
    vals = logits
    keys = logits
    if KEYS == "sigmoid_bias":
        ones = tl.full([TOKENS, E], 1.0, tl.float16)
        ex = tl.exp((-logits).to(tl.float32)).to(tl.float16)
        vals = tl.fdiv(ones, 1.0 + ex)
        keys = vals + row
    else:
        tl.static_assert(KEYS == "logits", "the keys this kernel orders by: logits or sigmoid_bias")
    taken = tl.zeros([TOKENS, E], dtype=tl.float16)
    picks = tl.zeros([TOKENS, TOP_K], dtype=tl.float16)
    picked = tl.zeros([TOKENS, TOP_K], dtype=tl.float16)
    # `RouteExpertScale`'s row at each pick's expert, taken in the round that picks it.
    pick_row = tl.zeros([TOKENS, TOP_K], dtype=tl.float16)
    for s in tl.static_range(TOP_K):
        free = taken == 0.0
        m = tl.max(tl.where(free, keys, float("-inf")), 1).to(keys.dtype)
        i = tl.min(tl.where(free, tl.where(keys == m[:, None], lanes, E), E), 1).to(keys.dtype)
        # The one lane the pick names holds its value; every other lane adds an exact 0.
        hit = lanes == i[:, None]
        picks = tl.where(slots == s, i[:, None], picks)
        picked = tl.where(slots == s, tl.sum(tl.where(hit, vals, 0.0), 1)[:, None], picked)
        if EXPERT_SCALE:
            pick_row = tl.where(slots == s, tl.sum(tl.where(hit, row, 0.0), 1)[:, None], pick_row)
        taken = tl.where(hit, 1.0, taken)
    sc = picked
    if SCALE != 1.0:
        # The 16-bit scores times the constant, as the tape's 16-bit buffer holds them.
        sc = sc * SCALE
    sc = sc.to(tl.float32)
    if NORM == "softmax":
        ex_k = tl.exp(sc - tl.max(sc, 1)[:, None])
        sc = ex_k / tl.sum(ex_k, 1)[:, None]
    else:
        if NORM == "renorm":
            sc = sc / tl.sum(sc, 1)[:, None]
        else:
            tl.static_assert(NORM == "none", "a pick normalization: none, softmax or renorm")
    if EXPERT_SCALE:
        # Each pick's 16-bit weight times its expert's own 16-bit scale.
        sc = (sc.to(tl.float16) * pick_row).to(tl.float32)
    if LAST_SCALE != 1.0:
        sc = sc * LAST_SCALE
    i_desc.store([0, 0], picks)
    s_desc.store([0, 0], sc.to(tl.float16))


@triton.jit
def moe_gate_up_gathered(x, indices, gate, up, act,  #
                         TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                         E: tl.constexpr, TOP_K: tl.constexpr, ACT: tl.constexpr,  #
                         STICK: tl.constexpr, SLOTS: tl.constexpr):
    x_rows = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1], block_shape=[1, H])
    i_rows = tl.make_tensor_descriptor(indices, shape=[TOKENS, TOP_K], strides=[TOP_K, 1],
                                       block_shape=[1, TOP_K])
    # Each token's pairs one column block over every row, a slot a row.
    a_tok = tl.make_tensor_descriptor(act, shape=[SLOTS, TOKENS * I], strides=[TOKENS * I, 1],
                                      block_shape=[SLOTS, I])
    # One row per expert: expert e's `[I, H]` gate and up blocks.
    g_rows = tl.make_tensor_descriptor(gate, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    u_rows = tl.make_tensor_descriptor(up, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    tl.static_assert(E <= 2048, "the expert lanes are fp16 values, exact below 2048")
    for t in tl.static_range(TOKENS):
        x_row = x_rows.load([t, 0])
        # The token's picks at their slots, each pad slot expert 0.
        experts = _gather_rows(_slotted(i_rows.load([t, 0]), TOP_K, SLOTS), SLOTS, STICK)
        g = tl.reshape(g_rows.gather(experts, 0), [SLOTS, I, H])
        u = tl.reshape(u_rows.gather(experts, 0), [SLOTS, I, H])
        # The token's row 4 times a slot (Triton-spyre's `tl.dot` needs M >= 4, premises 4.1): a
        # contraction's rows are independent, so every one is the token's own result, bit for bit.
        inputs = tl.broadcast_to(tl.reshape(x_row, [1, 1, H]), [SLOTS, 4, H])
        gate_out = tl.dot(inputs, tl.trans(g, (0, 2, 1)), out_dtype=tl.float16)
        up_out = tl.dot(inputs, tl.trans(u, (0, 2, 1)), out_dtype=tl.float16)
        activated = _gated_act(gate_out, ACT) * up_out
        # Each slot's row of the 4: they are equal, and the max of equal values is that value.
        a_tok.store([0, t * I], tl.max(activated, 1).to(x_row.dtype))


@triton.jit
def moe_gate_up_persistent(x, gate, up, act,  #
                           TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                           E: tl.constexpr, TOP_K: tl.constexpr, ACT: tl.constexpr,  #
                           STICK: tl.constexpr, GROUP: tl.constexpr):
    x_desc = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1],
                                       block_shape=[TOKENS, H])
    # One expert's whole block a row, read one row a trip.
    g_rows = tl.make_tensor_descriptor(gate, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    u_rows = tl.make_tensor_descriptor(up, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    # Each expert's activations over every token: a trip's `GROUP` experts one column block.
    a_grp = tl.make_tensor_descriptor(act, shape=[GROUP * TOKENS, (E // GROUP) * I],
                                      strides=[(E // GROUP) * I, 1],
                                      block_shape=[GROUP * TOKENS, I])
    xv = x_desc.load([0, 0])
    if GROUP > 1:
        # `GROUP` experts a trip on a leading axis, which the body's ops broadcast over, from x's
        # per-group copy. The group divides the experts.
        tl.static_assert(E % GROUP == 0, "the walk's trips cover every expert")
        g_grp = tl.make_tensor_descriptor(gate, shape=[E, I * H], strides=[I * H, 1],
                                          block_shape=[GROUP, I * H])
        u_grp = tl.make_tensor_descriptor(up, shape=[E, I * H], strides=[I * H, 1],
                                          block_shape=[GROUP, I * H])
        xg = tl.broadcast_to(tl.reshape(xv, [1, TOKENS, H]), [GROUP, TOKENS, H])
        for t in tl.static_range(E // GROUP):
            g = tl.reshape(g_grp.load([t * GROUP, 0]), [GROUP, I, H])
            u = tl.reshape(u_grp.load([t * GROUP, 0]), [GROUP, I, H])
            gate_out = tl.dot(xg, tl.trans(g, (0, 2, 1)), out_dtype=tl.float16)
            up_out = tl.dot(xg, tl.trans(u, (0, 2, 1)), out_dtype=tl.float16)
            activated = _gated_act(gate_out, ACT) * up_out
            a_grp.store([0, t * I], tl.reshape(activated, [GROUP * TOKENS, I]))
    else:
        xs = tl.reshape(xv, [1, TOKENS, H])
        for e in tl.static_range(E):
            g = tl.reshape(g_rows.load([e, 0]), [1, I, H])
            u = tl.reshape(u_rows.load([e, 0]), [1, I, H])
            gate_out = tl.dot(xs, tl.trans(g, (0, 2, 1)), out_dtype=tl.float16)
            up_out = tl.dot(xs, tl.trans(u, (0, 2, 1)), out_dtype=tl.float16)
            activated = _gated_act(gate_out, ACT) * up_out
            a_grp.store([0, e * I], tl.reshape(activated, [TOKENS, I]))


@triton.jit
def moe_down_gathered(act, indices, scores, down, out,  #
                      TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                      E: tl.constexpr, TOP_K: tl.constexpr, STICK: tl.constexpr,  #
                      SLOTS: tl.constexpr):
    # Each token's pairs one column block over every row, as `moe_gate_up_gathered` stores them.
    a_tok = tl.make_tensor_descriptor(act, shape=[SLOTS, TOKENS * I], strides=[TOKENS * I, 1],
                                      block_shape=[SLOTS, I])
    i_rows = tl.make_tensor_descriptor(indices, shape=[TOKENS, TOP_K], strides=[TOP_K, 1],
                                       block_shape=[1, TOP_K])
    s_rows = tl.make_tensor_descriptor(scores, shape=[TOKENS, TOP_K], strides=[TOP_K, 1],
                                       block_shape=[1, TOP_K])
    o_rows = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1], block_shape=[1, H])
    # One row per expert: expert e's `[H, I]` down block.
    d_rows = tl.make_tensor_descriptor(down, shape=[E, H * I], strides=[H * I, 1],
                                       block_shape=[1, H * I])
    tl.static_assert(E <= 2048, "the expert lanes are fp16 values, exact below 2048")
    for t in tl.static_range(TOKENS):
        # A pad slot gathers expert 0 over its activations at weight 0, which adds an exact 0 to
        # the combine.
        experts = _gather_rows(_slotted(i_rows.load([t, 0]), TOP_K, SLOTS), SLOTS, STICK)
        weight = _slotted(s_rows.load([t, 0]), TOP_K, SLOTS)
        dn = tl.reshape(d_rows.gather(experts, 0), [SLOTS, H, I])
        # `ExpertCombine`'s weights on each pair's row before its down contraction — the same sum,
        # each pair's terms scaled by its weight — and the weighted row 4 times, as
        # `moe_gate_up_gathered`'s contraction states the token's.
        pairs = tl.reshape(a_tok.load([0, t * I]), [SLOTS, 1, I])
        weighed = pairs * tl.reshape(weight, [SLOTS, 1])[:, :, None]
        inputs = tl.broadcast_to(weighed, [SLOTS, 4, I])
        parts = tl.dot(inputs, tl.trans(dn, (0, 2, 1)), out_dtype=tl.float16)
        # Each pair's row of the 4 — they are equal, and the max of equal values is that value —
        # summed over the picks in slot order.
        row = tl.sum(tl.max(parts, 1), 0).to(tl.float16)
        o_rows.store([t, 0], tl.reshape(row, [1, H]))


@triton.jit
def moe_down_persistent(act, indices, scores, down, out,  #
                        TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                        E: tl.constexpr, TOP_K: tl.constexpr, STICK: tl.constexpr,  #
                        GROUP: tl.constexpr):
    # Each expert's activations over every token, as `moe_gate_up_persistent` stores them: a trip's
    # `GROUP` experts one column block.
    a_grp = tl.make_tensor_descriptor(act, shape=[GROUP * TOKENS, (E // GROUP) * I],
                                      strides=[(E // GROUP) * I, 1],
                                      block_shape=[GROUP * TOKENS, I])
    i_desc = tl.make_tensor_descriptor(indices, shape=[TOKENS, TOP_K], strides=[TOP_K, 1],
                                       block_shape=[TOKENS, TOP_K])
    s_desc = tl.make_tensor_descriptor(scores, shape=[TOKENS, TOP_K], strides=[TOP_K, 1],
                                       block_shape=[TOKENS, TOP_K])
    o_desc = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1],
                                       block_shape=[TOKENS, H])
    d_rows = tl.make_tensor_descriptor(down, shape=[E, H * I], strides=[H * I, 1],
                                       block_shape=[1, H * I])
    tl.static_assert(E <= 2048, "the expert lanes are fp16 values, exact below 2048")
    picks = i_desc.load([0, 0])
    weights = s_desc.load([0, 0])
    if GROUP > 1:
        tl.static_assert(E % GROUP == 0, "the walk's trips cover every expert")
        d_grp = tl.make_tensor_descriptor(down, shape=[E, H * I], strides=[H * I, 1],
                                          block_shape=[GROUP, H * I])
        # The group's lanes once, a column; each trip compares them against the picks shifted down
        # by the trip's first expert (exact: both are integers below 2048 in fp16).
        lane3 = tl.arange(0, GROUP)[:, None].to(tl.float32).to(tl.float16)[:, :, None]
        acc_g = tl.zeros([GROUP, TOKENS, H], dtype=tl.float16)
        for t in tl.static_range(E // GROUP):
            # The trip's rows of the dense route: expert `t·GROUP + g`'s weight in each token's
            # slots, or an exact 0.
            shifted = picks - t * GROUP
            route_gt = tl.sum(tl.where(shifted[None, :, :] == lane3, weights[None, :, :], 0.0), 2)
            rows = tl.reshape(a_grp.load([0, t * I]), [GROUP, TOKENS, I])
            dn = tl.reshape(d_grp.load([t * GROUP, 0]), [GROUP, H, I])
            expert_out = tl.dot(rows, tl.trans(dn, (0, 2, 1)), out_dtype=tl.float16)
            acc_g = acc_g + expert_out * route_gt[:, :, None]
        o_desc.store([0, 0], tl.sum(acc_g, 0))
    else:
        acc = tl.zeros([TOKENS, H], dtype=tl.float16)
        for e in tl.static_range(E):
            # Expert e's row of the dense route: each token's pick of e — its one slot whose index
            # is e, or none — so the sum is that one weight or an exact 0.
            route_e = tl.sum(tl.where(picks == e, weights, 0.0), 1)[:, None]
            rows_e = tl.reshape(a_grp.load([0, e * I]), [1, TOKENS, I])
            dn = tl.reshape(d_rows.load([e, 0]), [1, H, I])
            expert_out = tl.dot(rows_e, tl.trans(dn, (0, 2, 1)), out_dtype=tl.float16)
            acc = acc + tl.reshape(expert_out, [TOKENS, H]) * route_e
        o_desc.store([0, 0], acc)
