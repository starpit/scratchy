# SPDX-License-Identifier: Apache-2.0
"""Routed experts: the tape's MoE block from its router logits to its expert combine, in the two
forms spyre-inference runs it in (`spyre_inference/moe.py`, "R").

THE MATH IS THE TAPE'S, op for op (`crates/compiler/subtile/src/subtile_ir.rs`, each `SubOp`'s doc):

* `RouteArgsort` + `RouteTopK`: each row's `TOP_K` top scores. The tape states no tie rule; the
  kernel takes the reference's, `torch.topk` (R:296-302): descending, ties to the lower index —
  the device top-k pair's own order, measured on the card.
* `RouteGatherScores`: the logits at the chosen indices.
* `RouteScale`: times `ROUTE_SCALE`, the constant the op states.
* `RouteSoftmax`: a softmax over the `TOP_K` gathered scores.
* `RouteExpertScale`: each weight times its expert's `per_expert_scale`.
* `ExpertMatmul` gate / up, `ExpertGatedAct` (gelu), `ExpertMatmul` down: per selected expert.
* `ExpertCombine`: the experts' outputs weighted and summed, in slot order.

THE OPERANDS ARE THE TAPE'S OWN SOURCES (the shared expert bundle's tensors, staged as every target
stages them; nothing is staged for this kernel): `x [TOKENS, H]`, `router_logits [TOKENS, E]` (the
router projection already applied, the reference's boundary, R:1122-1128), the experts' `gate` and
`up` banks `[E·I, H]` and `down` bank `[E·H, I]` (each expert's rows one after another), and
`per_expert_scale [1, E]`. The banks are out-major (`[out, in]`), so the kernel contracts against
their transposes.

Two entry points, chosen by token count as the reference's `apply_monolithic` chooses
(R:1153-1176), at the count where the gathered form stops moving fewer expert bytes than the
persistent one — each gathered block read, written as its value and read again, each persistent
block read once where the bank holds it (`3 · tokens · TOP_K <= E`, the splice's
`RoutedBlockGeometry::gathered`):

* `moe_gathered` — few tokens: the reference's gathered form (R:394-431), one token after another
  in one program as `_gathered_tokens` runs it (R:622-631): the selected experts' blocks gathered,
  one batched contraction per projection.
* `moe_persistent` — many tokens: a dense route, then every expert over every token (R:483-534),
  `GROUP` experts a trip as the reference's `for_each_tile` (`tile_size=group`) walks them: each
  trip `GROUP` batch entries of a batched contraction per projection, against those experts' blocks
  where their bank holds them, each expert's rows weighted by its row of the dense route
  (R:433-448, R:497) and added to its running sum; at one expert a trip (R:582-590) the one sum is
  the output, and past one the group's sums are added after the walk (R:578). The splice binds
  `GROUP`.

A SECOND ROUTE, the tape's own ops again — `RouteSigmoidBias`, then the picks' scores renormalised
and scaled where the tape states those steps — under the same two forms:

* `RouteSigmoidBias`: each row's sigmoids, and the keys its picks are ordered by — each sigmoid
  plus its expert's `correction_bias`. The sigmoid is spelled `1 / (1 + exp(-logits))` with a
  splatted 1 as the numerator: the longhand the lowering reads as the device's one `sigmoid`
  (`tl.sigmoid` refuses a 16-bit tensor, as `silumul.py` notes). The op keeps the sigmoids, so:
* `RouteGatherScores`: the sigmoids (no bias) at the chosen indices.
* `RouteRenorm` (`RENORM`): the picks' scores divided by their sum.
* `RouteScale` (`ROUTE_SCALE`, 1.0 where the tape states none): times the constant.
* `ExpertGatedAct`: the activation the op states (`ACT`).

`moe_gathered_corrected_sigmoid` and `moe_persistent_corrected_sigmoid` are `moe_gathered` and
`moe_persistent` with that route: the same rounds over the keys, the same expert walk. Their
`correction_bias [1, E]` stands where `per_expert_scale` does.

FLOAT8 BANKS — `moe_gathered_fp8` and `moe_persistent_fp8`: the same two forms over banks stored
as the checkpoint's own e4m3 codes, one byte a weight, each with its per-output-channel 16-bit
scales (`gate_scale`, `up_scale` `[E, I]` and `down_scale` `[E, H]`: an expert's scales one row).
Either route, as `ROUTE` names it; `router_row [1, E]` is that route's row. Each `ExpertMatmul` is
spelled as `matmul_fp8.py` spells a float8 projection — the contraction against the codes, times
the weight's scale — and that spelling is the W8A8 contract: the device also quantizes each
activation row to float8 at its own scale and applies that scale back, which the lowering states,
never this file. An activation row is a token's for the gate and up projections and a (token,
expert) pair's for the down, the grain a per-token float8 linear has.
"""

import triton
import triton.language as tl


@triton.jit
def _gelu_tanh(x):
    # `ExpertGatedAct` gelu, the tanh form (R:342-343): x / (1 + exp(-2 sqrt(2/pi) (x + 0.044715 x^3))),
    # the cubic in fp32, as `elementwise.py`'s `gelu_fwd` spells it.
    x32 = x.to(tl.float32)
    v = 1.5957691216057308 * (x32 + 0.044715 * x32 * x32 * x32)
    e = tl.exp(-v).to(tl.float16)
    return tl.fdiv(x, 1.0 + e)


@triton.jit
def moe_gathered(x, router_logits, gate, up, down, per_expert_scale, out,  #
                 TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                 E: tl.constexpr, TOP_K: tl.constexpr, ROUTE_SCALE: tl.constexpr,  #
                 STICK: tl.constexpr):
    x_rows = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1], block_shape=[1, H])
    l_rows = tl.make_tensor_descriptor(router_logits, shape=[TOKENS, E], strides=[E, 1],
                                       block_shape=[1, E])
    o_rows = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1], block_shape=[1, H])
    p_desc = tl.make_tensor_descriptor(per_expert_scale, shape=[1, E], strides=[E, 1],
                                       block_shape=[1, E])
    # One row per expert: expert e's `[I, H]` gate and up blocks and its `[H, I]` down block.
    g_rows = tl.make_tensor_descriptor(gate, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    u_rows = tl.make_tensor_descriptor(up, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    d_rows = tl.make_tensor_descriptor(down, shape=[E, H * I], strides=[H * I, 1],
                                       block_shape=[1, H * I])
    # The expert lanes and top-k slots as fp16 values: the device's compare (`equal`) and select
    # (`where3`) are float ops (`broadcast_ops.ddl:36-42`), and every lane index below 2048 is exact
    # in fp16 — stated, not assumed.
    tl.static_assert(E <= 2048, "the expert lanes are fp16 values, exact below 2048")
    # A descriptor gather takes whole groups of 8 rows (Triton: "descriptor gather must have at
    # least 8 rows"), so the selected experts ride `SLOTS`, `TOP_K` rounded up to them; each pad
    # slot gathers expert 0 at weight 0, which adds an exact 0 to the combine.
    SLOTS: tl.constexpr = ((TOP_K + 7) // 8) * 8
    lanes = tl.arange(0, E)[None, :].to(tl.float16)
    slots = tl.arange(0, SLOTS)[None, :].to(tl.float16)
    pes = p_desc.load([0, 0])
    # R:625-631: one token at a time.
    for t in tl.static_range(TOKENS):
        x_row = x_rows.load([t, 0])
        logits = l_rows.load([t, 0])
        # `RouteArgsort` + `RouteTopK` (R:296-302, `torch.topk`): round `s` takes the largest logit
        # among the experts not yet taken, and the lowest expert holding it, into slot `s`.
        taken = tl.zeros([1, E], dtype=tl.float16)
        top_v = tl.zeros([1, SLOTS], dtype=tl.float16)
        indices = tl.zeros([1, SLOTS], dtype=tl.float16)
        for s in tl.static_range(SLOTS):
            free = taken == 0.0
            # In the logits' dtype, as `torch.topk` returns them: exact, each is one of the row's
            # own values or lanes.
            m = tl.max(tl.where(free, logits, float("-inf")), 1).to(logits.dtype)
            i = tl.min(tl.where(free, tl.where(logits == m[:, None], lanes, E), E), 1).to(logits.dtype)
            top_v = tl.where(slots == s, m[:, None], top_v)
            indices = tl.where(slots == s, i[:, None], indices)
            taken = tl.where(lanes == i[:, None], 1.0, taken)
        # `RouteGatherScores` is the values the rounds took; `RouteScale` scales the 16-bit
        # scores; `RouteSoftmax` runs over the `TOP_K` picks (a pad slot's `-inf` is weight 0).
        scores = tl.where(slots < TOP_K, top_v.to(tl.float16) * ROUTE_SCALE, float("-inf"))
        scores = scores.to(tl.float32)
        ex = tl.exp(scores - tl.max(scores, 1)[:, None])
        probs = ex / tl.sum(ex, 1)[:, None]
        # `RouteExpertScale`: each pick's 16-bit weight (the reference's, in the logits' dtype)
        # times its expert's own scale.
        scale = tl.sum(tl.where(tl.reshape(indices, [SLOTS, 1]) == lanes, pes, 0.0), 1)
        weights = tl.reshape(probs.to(x_row.dtype), [SLOTS, 1]) * scale.to(x_row.dtype)[:, None]
        # R:412-415: each selected expert's index across one stick (`STICK`, the device's, as the
        # reference's `spyre_moe_stick`), widened, and taken as the max over the stick — every lane
        # holds the entry, so the max is the entry whatever order the widen holds the lanes in —
        # then the int32 index. One chunk: `chunk_scale` is 1 and `chunk_offsets` 0.
        expert_fp32 = tl.broadcast_to(tl.reshape(indices, [SLOTS, 1]), [SLOTS, STICK]).to(tl.float32)
        experts = tl.max(expert_fp32, 1).to(tl.int32)
        # R:426: the selected experts' whole blocks.
        g = tl.reshape(g_rows.gather(experts, 0), [SLOTS, I, H])
        u = tl.reshape(u_rows.gather(experts, 0), [SLOTS, I, H])
        dn = tl.reshape(d_rows.gather(experts, 0), [SLOTS, H, I])
        # R:406-411 `inputs`: the token's row once per selected expert. Triton-spyre's `tl.dot`
        # needs M >= 4 (premises 4.1), so the row is stated 4 times: a contraction's rows are
        # independent, so every one of the 4 is the token's own result, bit for bit.
        inputs = tl.broadcast_to(tl.reshape(x_row, [1, 1, H]), [SLOTS, 4, H])
        # `ExpertMatmul` gate / up against the out-major blocks.
        gate_out = tl.dot(inputs, tl.trans(g, (0, 2, 1)), out_dtype=tl.float16)
        up_out = tl.dot(inputs, tl.trans(u, (0, 2, 1)), out_dtype=tl.float16)
        activated = _gelu_tanh(gate_out) * up_out
        # `ExpertMatmul` down.
        parts = tl.dot(activated, tl.trans(dn, (0, 2, 1)), out_dtype=tl.float16)
        # `ExpertCombine`: each expert's rows weighted, summed over the experts in slot order, and
        # then the token's row of the 4 — they are equal, and the max of equal values is that
        # value exactly.
        weighted = parts * weights[:, :, None]
        rows = tl.sum(weighted, 0).to(parts.dtype)
        row = tl.max(rows, 0).to(x_row.dtype)
        o_rows.store([t, 0], tl.reshape(row, [1, H]))


@triton.jit
def moe_persistent(x, router_logits, gate, up, down, per_expert_scale, out,  #
                   TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                   E: tl.constexpr, TOP_K: tl.constexpr, ROUTE_SCALE: tl.constexpr,  #
                   STICK: tl.constexpr, GROUP: tl.constexpr):
    x_desc = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1],
                                       block_shape=[TOKENS, H])
    l_desc = tl.make_tensor_descriptor(router_logits, shape=[TOKENS, E], strides=[E, 1],
                                       block_shape=[TOKENS, E])
    o_desc = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1],
                                       block_shape=[TOKENS, H])
    p_desc = tl.make_tensor_descriptor(per_expert_scale, shape=[1, E], strides=[E, 1],
                                       block_shape=[1, E])
    # One expert's whole block a row — the gathered form's rows (`g_rows`): expert e's `[I, H]`
    # gate and up blocks and its `[H, I]` down block, row e, read one row a trip.
    g_rows = tl.make_tensor_descriptor(gate, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    u_rows = tl.make_tensor_descriptor(up, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    d_rows = tl.make_tensor_descriptor(down, shape=[E, H * I], strides=[H * I, 1],
                                       block_shape=[1, H * I])
    tl.static_assert(E <= 2048, "the expert lanes are fp16 values, exact below 2048")
    lanes = tl.arange(0, E)[None, :].to(tl.float16)
    slots = tl.arange(0, TOP_K)[None, :].to(tl.float16)
    xv = x_desc.load([0, 0])
    logits = l_desc.load([0, 0])
    pes = p_desc.load([0, 0])
    # `RouteArgsort` + `RouteTopK` (R:296-302, `torch.topk`): round `s` takes each row's largest
    # logit among the experts not yet taken, and the lowest expert holding it, into slot `s` — the
    # gathered form's rounds, every token's row at once.
    taken = tl.zeros([TOKENS, E], dtype=tl.float16)
    top_v = tl.zeros([TOKENS, TOP_K], dtype=tl.float16)
    indices = tl.zeros([TOKENS, TOP_K], dtype=tl.float16)
    # `RouteExpertScale`'s scale of each pick's expert, taken in the round that picks it.
    pick_scale = tl.zeros([TOKENS, TOP_K], dtype=pes.dtype)
    for s in tl.static_range(TOP_K):
        free = taken == 0.0
        # In the logits' dtype, as `torch.topk` returns them: exact, each is one of the row's own
        # values or lanes.
        m = tl.max(tl.where(free, logits, float("-inf")), 1).to(logits.dtype)
        i = tl.min(tl.where(free, tl.where(logits == m[:, None], lanes, E), E), 1).to(logits.dtype)
        top_v = tl.where(slots == s, m[:, None], top_v)
        indices = tl.where(slots == s, i[:, None], indices)
        # The one lane the pick names holds its expert's scale; every other lane adds an exact 0.
        pick_scale = tl.where(slots == s, tl.sum(tl.where(lanes == i[:, None], pes, 0.0), 1)[:, None],
                              pick_scale)
        taken = tl.where(lanes == i[:, None], 1.0, taken)
    # `RouteGatherScores` is the values the rounds took; `RouteScale` scales the 16-bit scores;
    # `RouteSoftmax` runs over the `TOP_K` picks.
    scores = (top_v.to(tl.float16) * ROUTE_SCALE).to(tl.float32)
    ex = tl.exp(scores - tl.max(scores, 1)[:, None])
    probs = ex / tl.sum(ex, 1)[:, None]
    # `RouteExpertScale`: each pick's 16-bit weight times its expert's own scale.
    weights = probs.to(xv.dtype) * pick_scale.to(xv.dtype)
    if GROUP > 1:
        # R:561-578: `GROUP` experts a trip on a leading axis (R:574 `tile_size=group`), which the
        # body's ops broadcast over, from x's per-group copy (R:569 `x.expand(group, *x.shape)`)
        # into `GROUP` accumulators from zeros (R:575 `init=x.new_zeros(group, *x.shape)`), summed
        # after the walk (R:578 `result.sum(0)`). The group divides the experts (R:200
        # `local_num_experts % group`).
        tl.static_assert(E % GROUP == 0, "the walk's trips cover every expert")
        g_grp = tl.make_tensor_descriptor(gate, shape=[E, I * H], strides=[I * H, 1],
                                          block_shape=[GROUP, I * H])
        u_grp = tl.make_tensor_descriptor(up, shape=[E, I * H], strides=[I * H, 1],
                                          block_shape=[GROUP, I * H])
        d_grp = tl.make_tensor_descriptor(down, shape=[E, H * I], strides=[H * I, 1],
                                          block_shape=[GROUP, H * I])
        # The group's lanes once, a column; each trip compares them against the picks shifted down
        # by the trip's first expert (exact: both are integers below 2048 in fp16).
        lane3 = tl.arange(0, GROUP)[:, None].to(tl.float32).to(tl.float16)[:, :, None]
        xg = tl.broadcast_to(tl.reshape(xv, [1, TOKENS, H]), [GROUP, TOKENS, H])
        acc_g = tl.zeros([GROUP, TOKENS, H], dtype=xv.dtype)
        for t in tl.static_range(E // GROUP):
            # R:433-448, the trip's `GROUP` rows of the dense route (R:497, tile t): expert
            # `t·GROUP + g`'s weight in each token's slots, or an exact 0.
            shifted = indices - t * GROUP
            route_gt = tl.sum(tl.where(shifted[None, :, :] == lane3, weights[None, :, :], 0.0), 2)
            # R:526-534 `_expert_tile`, against the trip's experts' out-major blocks.
            g = tl.reshape(g_grp.load([t * GROUP, 0]), [GROUP, I, H])
            u = tl.reshape(u_grp.load([t * GROUP, 0]), [GROUP, I, H])
            dn = tl.reshape(d_grp.load([t * GROUP, 0]), [GROUP, H, I])
            gate_out = tl.dot(xg, tl.trans(g, (0, 2, 1)), out_dtype=tl.float16)
            up_out = tl.dot(xg, tl.trans(u, (0, 2, 1)), out_dtype=tl.float16)
            activated = _gelu_tanh(gate_out) * up_out
            expert_out = tl.dot(activated, tl.trans(dn, (0, 2, 1)), out_dtype=tl.float16)
            acc_g = acc_g + expert_out * route_gt[:, :, None]
        o_desc.store([0, 0], tl.sum(acc_g, 0))
    else:
        # R:483-513: every expert over every token, one expert a trip (`for_each_tile`,
        # `tile_size=1`), each trip's output weighted by its route row (R:504
        # `acc + expert_out * route_tile`) and added to the running sum from zeros (R:509
        # `init=torch.zeros_like(x)`).
        # Each trip's tiles at `[1, T, C]` (R:577-578): the token rows, one batch entry.
        xs = tl.reshape(xv, [1, TOKENS, H])
        acc = tl.zeros([TOKENS, H], dtype=xv.dtype)
        for e in tl.static_range(E):
            # R:433-448 `_moe_persistent_routing`, expert e's row of the dense route (R:497, tile
            # e): each token's pick of e — its one slot whose index is e, or none. One slot at most
            # holds e, so the sum is that one weight or an exact 0.
            route_e = tl.sum(tl.where(indices == e, weights, 0.0), 1)[:, None]
            # R:526-534 `_expert_tile`, against expert e's out-major blocks.
            g = tl.reshape(g_rows.load([e, 0]), [1, I, H])
            u = tl.reshape(u_rows.load([e, 0]), [1, I, H])
            dn = tl.reshape(d_rows.load([e, 0]), [1, H, I])
            gate_out = tl.dot(xs, tl.trans(g, (0, 2, 1)), out_dtype=tl.float16)
            up_out = tl.dot(xs, tl.trans(u, (0, 2, 1)), out_dtype=tl.float16)
            activated = _gelu_tanh(gate_out) * up_out
            expert_out = tl.dot(activated, tl.trans(dn, (0, 2, 1)), out_dtype=tl.float16)
            acc = acc + tl.reshape(expert_out, [TOKENS, H]) * route_e
        o_desc.store([0, 0], acc)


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
def moe_gathered_corrected_sigmoid(x, router_logits, gate, up, down, correction_bias, out,  #
                                   TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                                   E: tl.constexpr, TOP_K: tl.constexpr,  #
                                   RENORM: tl.constexpr, ROUTE_SCALE: tl.constexpr,  #
                                   ACT: tl.constexpr, STICK: tl.constexpr):
    x_rows = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1], block_shape=[1, H])
    l_rows = tl.make_tensor_descriptor(router_logits, shape=[TOKENS, E], strides=[E, 1],
                                       block_shape=[1, E])
    o_rows = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1], block_shape=[1, H])
    b_desc = tl.make_tensor_descriptor(correction_bias, shape=[1, E], strides=[E, 1],
                                       block_shape=[1, E])
    # One row per expert, as `moe_gathered`'s.
    g_rows = tl.make_tensor_descriptor(gate, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    u_rows = tl.make_tensor_descriptor(up, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    d_rows = tl.make_tensor_descriptor(down, shape=[E, H * I], strides=[H * I, 1],
                                       block_shape=[1, H * I])
    tl.static_assert(E <= 2048, "the expert lanes are fp16 values, exact below 2048")
    # The gather's whole groups of 8 rows, as `moe_gathered`'s: a pad slot's weight is 0.
    SLOTS: tl.constexpr = ((TOP_K + 7) // 8) * 8
    lanes = tl.arange(0, E)[None, :].to(tl.float16)
    slots = tl.arange(0, SLOTS)[None, :].to(tl.float16)
    bias = b_desc.load([0, 0])
    ones = tl.full([1, E], 1.0, tl.float16)
    for t in tl.static_range(TOKENS):
        x_row = x_rows.load([t, 0])
        logits = l_rows.load([t, 0])
        # `RouteSigmoidBias`: 1 / (1 + exp(-logits)), and the keys — each sigmoid plus its
        # expert's bias.
        e = tl.exp((-logits).to(tl.float32)).to(tl.float16)
        sig = tl.fdiv(ones, 1.0 + e)
        keys = sig + bias
        # `RouteArgsort` + `RouteTopK`, `moe_gathered`'s rounds over the keys: round `s` takes the
        # largest key among the experts not yet taken, and the lowest expert holding it, into
        # slot `s`. `RouteGatherScores`: the pick's own sigmoid, taken in the round that picks it
        # — the one lane the pick names holds it; every other lane adds an exact 0. A pad slot's
        # round names an expert for the gather and takes no score: its score stays 0.
        taken = tl.zeros([1, E], dtype=tl.float16)
        indices = tl.zeros([1, SLOTS], dtype=tl.float16)
        picked = tl.zeros([1, SLOTS], dtype=tl.float16)
        for s in tl.static_range(SLOTS):
            free = taken == 0.0
            m = tl.max(tl.where(free, keys, float("-inf")), 1).to(keys.dtype)
            i = tl.min(tl.where(free, tl.where(keys == m[:, None], lanes, E), E), 1).to(keys.dtype)
            indices = tl.where(slots == s, i[:, None], indices)
            if s < TOP_K:
                picked = tl.where(slots == s,
                                  tl.sum(tl.where(lanes == i[:, None], sig, 0.0), 1)[:, None], picked)
            taken = tl.where(lanes == i[:, None], 1.0, taken)
        # The `TOP_K` picks' scores. `RouteRenorm` divides them by their sum and `RouteScale`
        # scales them, where the tape states each.
        scores = picked.to(tl.float32)
        if RENORM:
            scores = scores / tl.sum(scores, 1)[:, None]
        if ROUTE_SCALE != 1.0:
            scores = scores * ROUTE_SCALE
        weights = tl.reshape(scores.to(x_row.dtype), [SLOTS, 1])
        # From here `moe_gathered`'s own walk (R:406-431), statement for statement.
        expert_fp32 = tl.broadcast_to(tl.reshape(indices, [SLOTS, 1]), [SLOTS, STICK]).to(tl.float32)
        experts = tl.max(expert_fp32, 1).to(tl.int32)
        g = tl.reshape(g_rows.gather(experts, 0), [SLOTS, I, H])
        u = tl.reshape(u_rows.gather(experts, 0), [SLOTS, I, H])
        dn = tl.reshape(d_rows.gather(experts, 0), [SLOTS, H, I])
        inputs = tl.broadcast_to(tl.reshape(x_row, [1, 1, H]), [SLOTS, 4, H])
        gate_out = tl.dot(inputs, tl.trans(g, (0, 2, 1)), out_dtype=tl.float16)
        up_out = tl.dot(inputs, tl.trans(u, (0, 2, 1)), out_dtype=tl.float16)
        activated = _gated_act(gate_out, ACT) * up_out
        parts = tl.dot(activated, tl.trans(dn, (0, 2, 1)), out_dtype=tl.float16)
        weighted = parts * weights[:, :, None]
        rows = tl.sum(weighted, 0).to(parts.dtype)
        row = tl.max(rows, 0).to(x_row.dtype)
        o_rows.store([t, 0], tl.reshape(row, [1, H]))


@triton.jit
def moe_persistent_corrected_sigmoid(x, router_logits, gate, up, down, correction_bias, out,  #
                                     TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                                     E: tl.constexpr, TOP_K: tl.constexpr,  #
                                     RENORM: tl.constexpr, ROUTE_SCALE: tl.constexpr,  #
                                     ACT: tl.constexpr, STICK: tl.constexpr,  #
                                     GROUP: tl.constexpr):
    x_desc = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1],
                                       block_shape=[TOKENS, H])
    l_desc = tl.make_tensor_descriptor(router_logits, shape=[TOKENS, E], strides=[E, 1],
                                       block_shape=[TOKENS, E])
    o_desc = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1],
                                       block_shape=[TOKENS, H])
    b_desc = tl.make_tensor_descriptor(correction_bias, shape=[1, E], strides=[E, 1],
                                       block_shape=[1, E])
    # One expert's whole block a row, as `moe_persistent`'s.
    g_rows = tl.make_tensor_descriptor(gate, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    u_rows = tl.make_tensor_descriptor(up, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    d_rows = tl.make_tensor_descriptor(down, shape=[E, H * I], strides=[H * I, 1],
                                       block_shape=[1, H * I])
    tl.static_assert(E <= 2048, "the expert lanes are fp16 values, exact below 2048")
    lanes = tl.arange(0, E)[None, :].to(tl.float16)
    slots = tl.arange(0, TOP_K)[None, :].to(tl.float16)
    xv = x_desc.load([0, 0])
    logits = l_desc.load([0, 0])
    bias = b_desc.load([0, 0])
    # `RouteSigmoidBias`: 1 / (1 + exp(-logits)), and the keys — each sigmoid plus its expert's
    # bias — every token's row at once.
    ones = tl.full([TOKENS, E], 1.0, tl.float16)
    e = tl.exp((-logits).to(tl.float32)).to(tl.float16)
    sig = tl.fdiv(ones, 1.0 + e)
    keys = sig + bias
    # `RouteArgsort` + `RouteTopK`, `moe_persistent`'s rounds over the keys, and
    # `RouteGatherScores`: each pick's own sigmoid, taken in the round that picks it.
    taken = tl.zeros([TOKENS, E], dtype=tl.float16)
    indices = tl.zeros([TOKENS, TOP_K], dtype=tl.float16)
    picked = tl.zeros([TOKENS, TOP_K], dtype=tl.float16)
    for s in tl.static_range(TOP_K):
        free = taken == 0.0
        m = tl.max(tl.where(free, keys, float("-inf")), 1).to(keys.dtype)
        i = tl.min(tl.where(free, tl.where(keys == m[:, None], lanes, E), E), 1).to(keys.dtype)
        indices = tl.where(slots == s, i[:, None], indices)
        picked = tl.where(slots == s, tl.sum(tl.where(lanes == i[:, None], sig, 0.0), 1)[:, None],
                          picked)
        taken = tl.where(lanes == i[:, None], 1.0, taken)
    # `RouteRenorm` divides the picks' scores by their sum and `RouteScale` scales them, where
    # the tape states each.
    scores = picked.to(tl.float32)
    if RENORM:
        scores = scores / tl.sum(scores, 1)[:, None]
    if ROUTE_SCALE != 1.0:
        scores = scores * ROUTE_SCALE
    weights = scores.to(xv.dtype)
    # From here `moe_persistent`'s own walk, statement for statement.
    if GROUP > 1:
        tl.static_assert(E % GROUP == 0, "the walk's trips cover every expert")
        g_grp = tl.make_tensor_descriptor(gate, shape=[E, I * H], strides=[I * H, 1],
                                          block_shape=[GROUP, I * H])
        u_grp = tl.make_tensor_descriptor(up, shape=[E, I * H], strides=[I * H, 1],
                                          block_shape=[GROUP, I * H])
        d_grp = tl.make_tensor_descriptor(down, shape=[E, H * I], strides=[H * I, 1],
                                          block_shape=[GROUP, H * I])
        lane3 = tl.arange(0, GROUP)[:, None].to(tl.float32).to(tl.float16)[:, :, None]
        xg = tl.broadcast_to(tl.reshape(xv, [1, TOKENS, H]), [GROUP, TOKENS, H])
        acc_g = tl.zeros([GROUP, TOKENS, H], dtype=xv.dtype)
        for t in tl.static_range(E // GROUP):
            shifted = indices - t * GROUP
            route_gt = tl.sum(tl.where(shifted[None, :, :] == lane3, weights[None, :, :], 0.0), 2)
            g = tl.reshape(g_grp.load([t * GROUP, 0]), [GROUP, I, H])
            u = tl.reshape(u_grp.load([t * GROUP, 0]), [GROUP, I, H])
            dn = tl.reshape(d_grp.load([t * GROUP, 0]), [GROUP, H, I])
            gate_out = tl.dot(xg, tl.trans(g, (0, 2, 1)), out_dtype=tl.float16)
            up_out = tl.dot(xg, tl.trans(u, (0, 2, 1)), out_dtype=tl.float16)
            activated = _gated_act(gate_out, ACT) * up_out
            expert_out = tl.dot(activated, tl.trans(dn, (0, 2, 1)), out_dtype=tl.float16)
            acc_g = acc_g + expert_out * route_gt[:, :, None]
        o_desc.store([0, 0], tl.sum(acc_g, 0))
    else:
        xs = tl.reshape(xv, [1, TOKENS, H])
        acc = tl.zeros([TOKENS, H], dtype=xv.dtype)
        for e_at in tl.static_range(E):
            route_e = tl.sum(tl.where(indices == e_at, weights, 0.0), 1)[:, None]
            g = tl.reshape(g_rows.load([e_at, 0]), [1, I, H])
            u = tl.reshape(u_rows.load([e_at, 0]), [1, I, H])
            dn = tl.reshape(d_rows.load([e_at, 0]), [1, H, I])
            gate_out = tl.dot(xs, tl.trans(g, (0, 2, 1)), out_dtype=tl.float16)
            up_out = tl.dot(xs, tl.trans(u, (0, 2, 1)), out_dtype=tl.float16)
            activated = _gated_act(gate_out, ACT) * up_out
            expert_out = tl.dot(activated, tl.trans(dn, (0, 2, 1)), out_dtype=tl.float16)
            acc = acc + tl.reshape(expert_out, [TOKENS, H]) * route_e
        o_desc.store([0, 0], acc)


@triton.jit
def _route_values(logits, ROUTE: tl.constexpr, E: tl.constexpr, ROWS: tl.constexpr):
    # The values `RouteGatherScores` reads at the picks. Scaled softmax: the logits. Corrected
    # sigmoid: 1 / (1 + exp(-logits)), without the bias.
    if ROUTE == "corrected_sigmoid":
        e = tl.exp((-logits).to(tl.float32)).to(tl.float16)
        vals = tl.fdiv(tl.full([ROWS, E], 1.0, tl.float16), 1.0 + e)
    else:
        tl.static_assert(ROUTE == "scaled_softmax", "a route this kernel computes")
        vals = logits
    return vals


@triton.jit
def moe_gathered_fp8(x, router_logits, gate, up, down, router_row,  #
                     gate_scale, up_scale, down_scale, out,  #
                     TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                     E: tl.constexpr, TOP_K: tl.constexpr,  #
                     ROUTE: tl.constexpr, RENORM: tl.constexpr, ROUTE_SCALE: tl.constexpr,  #
                     ACT: tl.constexpr, STICK: tl.constexpr):
    x_rows = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1], block_shape=[1, H])
    l_rows = tl.make_tensor_descriptor(router_logits, shape=[TOKENS, E], strides=[E, 1],
                                       block_shape=[1, E])
    o_rows = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1], block_shape=[1, H])
    r_desc = tl.make_tensor_descriptor(router_row, shape=[1, E], strides=[E, 1],
                                       block_shape=[1, E])
    # One row per expert, as `moe_gathered`'s: its codes, and its scales.
    g_rows = tl.make_tensor_descriptor(gate, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    u_rows = tl.make_tensor_descriptor(up, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    d_rows = tl.make_tensor_descriptor(down, shape=[E, H * I], strides=[H * I, 1],
                                       block_shape=[1, H * I])
    gs_rows = tl.make_tensor_descriptor(gate_scale, shape=[E, I], strides=[I, 1],
                                        block_shape=[1, I])
    us_rows = tl.make_tensor_descriptor(up_scale, shape=[E, I], strides=[I, 1],
                                        block_shape=[1, I])
    ds_rows = tl.make_tensor_descriptor(down_scale, shape=[E, H], strides=[H, 1],
                                        block_shape=[1, H])
    tl.static_assert(E <= 2048, "the expert lanes are fp16 values, exact below 2048")
    # The gather's whole groups of 8 rows, as `moe_gathered`'s: a pad slot's weight is 0.
    SLOTS: tl.constexpr = ((TOP_K + 7) // 8) * 8
    lanes = tl.arange(0, E)[None, :].to(tl.float16)
    slots = tl.arange(0, SLOTS)[None, :].to(tl.float16)
    row = r_desc.load([0, 0])
    for t in tl.static_range(TOKENS):
        x_row = x_rows.load([t, 0])
        logits = l_rows.load([t, 0])
        vals = _route_values(logits, ROUTE, E, 1)
        # The keys the picks are ordered by: the sigmoid plus its expert's bias
        # (`RouteSigmoidBias`), or the logits themselves.
        if ROUTE == "corrected_sigmoid":
            keys = vals + row
        else:
            keys = vals
        # `RouteArgsort` + `RouteTopK`, `moe_gathered`'s rounds over the keys, and
        # `RouteGatherScores`: the pick's own value, taken in the round that picks it — the
        # largest key itself where the keys are the values. A corrected-sigmoid pad slot's round
        # names an expert for the gather and takes no score: its score stays 0.
        taken = tl.zeros([1, E], dtype=tl.float16)
        indices = tl.zeros([1, SLOTS], dtype=tl.float16)
        picked = tl.zeros([1, SLOTS], dtype=tl.float16)
        for s in tl.static_range(SLOTS):
            free = taken == 0.0
            m = tl.max(tl.where(free, keys, float("-inf")), 1).to(keys.dtype)
            i = tl.min(tl.where(free, tl.where(keys == m[:, None], lanes, E), E), 1).to(keys.dtype)
            indices = tl.where(slots == s, i[:, None], indices)
            if ROUTE == "corrected_sigmoid":
                if s < TOP_K:
                    v = tl.sum(tl.where(lanes == i[:, None], vals, 0.0), 1).to(keys.dtype)
                    picked = tl.where(slots == s, v[:, None], picked)
            else:
                picked = tl.where(slots == s, m[:, None], picked)
            taken = tl.where(lanes == i[:, None], 1.0, taken)
        if ROUTE == "corrected_sigmoid":
            # `RouteRenorm` and `RouteScale`, where the tape states each.
            scores = picked.to(tl.float32)
            if RENORM:
                scores = scores / tl.sum(scores, 1)[:, None]
            if ROUTE_SCALE != 1.0:
                scores = scores * ROUTE_SCALE
            weights = tl.reshape(scores.to(x_row.dtype), [SLOTS, 1])
        else:
            # `RouteScale`, `RouteSoftmax` over the `TOP_K` picks, `RouteExpertScale`:
            # `moe_gathered`'s, statement for statement.
            scores = tl.where(slots < TOP_K, picked.to(tl.float16) * ROUTE_SCALE, float("-inf"))
            scores = scores.to(tl.float32)
            ex = tl.exp(scores - tl.max(scores, 1)[:, None])
            probs = ex / tl.sum(ex, 1)[:, None]
            scale = tl.sum(tl.where(tl.reshape(indices, [SLOTS, 1]) == lanes, row, 0.0), 1)
            weights = tl.reshape(probs.to(x_row.dtype), [SLOTS, 1]) * scale.to(x_row.dtype)[:, None]
        expert_fp32 = tl.broadcast_to(tl.reshape(indices, [SLOTS, 1]), [SLOTS, STICK]).to(tl.float32)
        experts = tl.max(expert_fp32, 1).to(tl.int32)
        # The selected experts' codes, read as the values they are, and their scales.
        g = tl.reshape(g_rows.gather(experts, 0), [SLOTS, I, H]).to(tl.float16)
        u = tl.reshape(u_rows.gather(experts, 0), [SLOTS, I, H]).to(tl.float16)
        dn = tl.reshape(d_rows.gather(experts, 0), [SLOTS, H, I]).to(tl.float16)
        gs = gs_rows.gather(experts, 0)
        us = us_rows.gather(experts, 0)
        ds = ds_rows.gather(experts, 0)
        inputs = tl.broadcast_to(tl.reshape(x_row, [1, 1, H]), [SLOTS, 4, H])
        # `ExpertMatmul` gate / up / down: each contraction against the codes, times its scale.
        gate_out = tl.dot(inputs, tl.trans(g, (0, 2, 1)), out_dtype=tl.float16) * gs[:, None, :]
        up_out = tl.dot(inputs, tl.trans(u, (0, 2, 1)), out_dtype=tl.float16) * us[:, None, :]
        activated = _gated_act(gate_out, ACT) * up_out
        parts = tl.dot(activated, tl.trans(dn, (0, 2, 1)), out_dtype=tl.float16) * ds[:, None, :]
        weighted = parts * weights[:, :, None]
        rows = tl.sum(weighted, 0).to(parts.dtype)
        out_row = tl.max(rows, 0).to(x_row.dtype)
        o_rows.store([t, 0], tl.reshape(out_row, [1, H]))


@triton.jit
def moe_persistent_fp8(x, router_logits, gate, up, down, router_row,  #
                       gate_scale, up_scale, down_scale, out,  #
                       TOKENS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,  #
                       E: tl.constexpr, TOP_K: tl.constexpr,  #
                       ROUTE: tl.constexpr, RENORM: tl.constexpr, ROUTE_SCALE: tl.constexpr,  #
                       ACT: tl.constexpr, STICK: tl.constexpr,  #
                       GROUP: tl.constexpr):
    x_desc = tl.make_tensor_descriptor(x, shape=[TOKENS, H], strides=[H, 1],
                                       block_shape=[TOKENS, H])
    l_desc = tl.make_tensor_descriptor(router_logits, shape=[TOKENS, E], strides=[E, 1],
                                       block_shape=[TOKENS, E])
    o_desc = tl.make_tensor_descriptor(out, shape=[TOKENS, H], strides=[H, 1],
                                       block_shape=[TOKENS, H])
    r_desc = tl.make_tensor_descriptor(router_row, shape=[1, E], strides=[E, 1],
                                       block_shape=[1, E])
    # One expert's whole block a row of its bank, and its scales a row of theirs, as
    # `moe_persistent`'s.
    g_rows = tl.make_tensor_descriptor(gate, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    u_rows = tl.make_tensor_descriptor(up, shape=[E, I * H], strides=[I * H, 1],
                                       block_shape=[1, I * H])
    d_rows = tl.make_tensor_descriptor(down, shape=[E, H * I], strides=[H * I, 1],
                                       block_shape=[1, H * I])
    gs_rows = tl.make_tensor_descriptor(gate_scale, shape=[E, I], strides=[I, 1],
                                        block_shape=[1, I])
    us_rows = tl.make_tensor_descriptor(up_scale, shape=[E, I], strides=[I, 1],
                                        block_shape=[1, I])
    ds_rows = tl.make_tensor_descriptor(down_scale, shape=[E, H], strides=[H, 1],
                                        block_shape=[1, H])
    tl.static_assert(E <= 2048, "the expert lanes are fp16 values, exact below 2048")
    lanes = tl.arange(0, E)[None, :].to(tl.float16)
    slots = tl.arange(0, TOP_K)[None, :].to(tl.float16)
    xv = x_desc.load([0, 0])
    logits = l_desc.load([0, 0])
    row = r_desc.load([0, 0])
    vals = _route_values(logits, ROUTE, E, TOKENS)
    # The keys the picks are ordered by: the sigmoid plus its expert's bias (`RouteSigmoidBias`),
    # or the logits themselves.
    if ROUTE == "corrected_sigmoid":
        keys = vals + row
    else:
        keys = vals
    # `RouteArgsort` + `RouteTopK`, `moe_persistent`'s rounds over the keys; `RouteGatherScores`,
    # each pick's own value, and `RouteExpertScale`'s scale of each pick's expert, each taken in
    # the round that picks it.
    taken = tl.zeros([TOKENS, E], dtype=tl.float16)
    indices = tl.zeros([TOKENS, TOP_K], dtype=tl.float16)
    picked = tl.zeros([TOKENS, TOP_K], dtype=tl.float16)
    pick_scale = tl.zeros([TOKENS, TOP_K], dtype=tl.float16)
    for s in tl.static_range(TOP_K):
        free = taken == 0.0
        m = tl.max(tl.where(free, keys, float("-inf")), 1).to(keys.dtype)
        i = tl.min(tl.where(free, tl.where(keys == m[:, None], lanes, E), E), 1).to(keys.dtype)
        if ROUTE == "corrected_sigmoid":
            v = tl.sum(tl.where(lanes == i[:, None], vals, 0.0), 1).to(keys.dtype)
        else:
            v = m
            pick_scale = tl.where(slots == s,
                                  tl.sum(tl.where(lanes == i[:, None], row, 0.0), 1)[:, None],
                                  pick_scale)
        indices = tl.where(slots == s, i[:, None], indices)
        picked = tl.where(slots == s, v[:, None], picked)
        taken = tl.where(lanes == i[:, None], 1.0, taken)
    if ROUTE == "corrected_sigmoid":
        # `RouteRenorm` and `RouteScale`, where the tape states each.
        scores = picked.to(tl.float32)
        if RENORM:
            scores = scores / tl.sum(scores, 1)[:, None]
        if ROUTE_SCALE != 1.0:
            scores = scores * ROUTE_SCALE
        weights = scores.to(xv.dtype)
    else:
        # `RouteScale`, `RouteSoftmax` over the picks, `RouteExpertScale`: `moe_persistent`'s,
        # statement for statement.
        scores = (picked.to(tl.float16) * ROUTE_SCALE).to(tl.float32)
        ex = tl.exp(scores - tl.max(scores, 1)[:, None])
        probs = ex / tl.sum(ex, 1)[:, None]
        weights = probs.to(xv.dtype) * pick_scale.to(xv.dtype)
    # From here `moe_persistent`'s two walks, each contraction against the codes read as the
    # values they are, times its scale.
    if GROUP > 1:
        tl.static_assert(E % GROUP == 0, "the walk's trips cover every expert")
        g_grp = tl.make_tensor_descriptor(gate, shape=[E, I * H], strides=[I * H, 1],
                                          block_shape=[GROUP, I * H])
        u_grp = tl.make_tensor_descriptor(up, shape=[E, I * H], strides=[I * H, 1],
                                          block_shape=[GROUP, I * H])
        d_grp = tl.make_tensor_descriptor(down, shape=[E, H * I], strides=[H * I, 1],
                                          block_shape=[GROUP, H * I])
        gs_grp = tl.make_tensor_descriptor(gate_scale, shape=[E, I], strides=[I, 1],
                                           block_shape=[GROUP, I])
        us_grp = tl.make_tensor_descriptor(up_scale, shape=[E, I], strides=[I, 1],
                                           block_shape=[GROUP, I])
        ds_grp = tl.make_tensor_descriptor(down_scale, shape=[E, H], strides=[H, 1],
                                           block_shape=[GROUP, H])
        lane3 = tl.arange(0, GROUP)[:, None].to(tl.float32).to(tl.float16)[:, :, None]
        xg = tl.broadcast_to(tl.reshape(xv, [1, TOKENS, H]), [GROUP, TOKENS, H])
        acc_g = tl.zeros([GROUP, TOKENS, H], dtype=xv.dtype)
        for t in tl.static_range(E // GROUP):
            shifted = indices - t * GROUP
            route_gt = tl.sum(tl.where(shifted[None, :, :] == lane3, weights[None, :, :], 0.0), 2)
            g = tl.reshape(g_grp.load([t * GROUP, 0]), [GROUP, I, H]).to(tl.float16)
            u = tl.reshape(u_grp.load([t * GROUP, 0]), [GROUP, I, H]).to(tl.float16)
            dn = tl.reshape(d_grp.load([t * GROUP, 0]), [GROUP, H, I]).to(tl.float16)
            gs = gs_grp.load([t * GROUP, 0])
            us = us_grp.load([t * GROUP, 0])
            ds = ds_grp.load([t * GROUP, 0])
            gate_out = tl.dot(xg, tl.trans(g, (0, 2, 1)), out_dtype=tl.float16) * gs[:, None, :]
            up_out = tl.dot(xg, tl.trans(u, (0, 2, 1)), out_dtype=tl.float16) * us[:, None, :]
            activated = _gated_act(gate_out, ACT) * up_out
            expert_out = tl.dot(activated, tl.trans(dn, (0, 2, 1)),
                                out_dtype=tl.float16) * ds[:, None, :]
            acc_g = acc_g + expert_out * route_gt[:, :, None]
        o_desc.store([0, 0], tl.sum(acc_g, 0))
    else:
        xs = tl.reshape(xv, [1, TOKENS, H])
        acc = tl.zeros([TOKENS, H], dtype=xv.dtype)
        for e_at in tl.static_range(E):
            route_e = tl.sum(tl.where(indices == e_at, weights, 0.0), 1)[:, None]
            g = tl.reshape(g_rows.load([e_at, 0]), [1, I, H]).to(tl.float16)
            u = tl.reshape(u_rows.load([e_at, 0]), [1, I, H]).to(tl.float16)
            dn = tl.reshape(d_rows.load([e_at, 0]), [1, H, I]).to(tl.float16)
            gs = gs_rows.load([e_at, 0])
            us = us_rows.load([e_at, 0])
            ds = ds_rows.load([e_at, 0])
            gate_out = tl.dot(xs, tl.trans(g, (0, 2, 1)), out_dtype=tl.float16) * gs[:, None, :]
            up_out = tl.dot(xs, tl.trans(u, (0, 2, 1)), out_dtype=tl.float16) * us[:, None, :]
            activated = _gated_act(gate_out, ACT) * up_out
            expert_out = tl.dot(activated, tl.trans(dn, (0, 2, 1)),
                                out_dtype=tl.float16) * ds[:, None, :]
            acc = acc + tl.reshape(expert_out, [TOKENS, H]) * route_e
        o_desc.store([0, 0], acc)
