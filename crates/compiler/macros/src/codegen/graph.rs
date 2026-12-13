// SPDX-License-Identifier: Apache-2.0
use super::*;

/// Ident for a per-workload-tape_index `static <PREFIX>_<m>: &[Op]`.
/// Mirrors [`bucket_fn_ident`] in shape but uses upper-case so the
/// emitted module reads naturally — `FORWARD_M_64` /
/// `BACKBONE_M_64_SK_2048`.
pub fn bucket_static_ident(prefix: &str, wp: WorkloadPoint) -> proc_macro2::Ident {
    if wp.sk_bucket == 0 {
        format_ident!("{}_{}", prefix, wp.num_tokens)
    } else {
        format_ident!("{}_{}_SK_{}", prefix, wp.num_tokens, wp.sk_bucket)
    }
}

/// Per-canonical-tape_index lowering products. The `backbone` slice
/// carries everything the forward pass needs except the terminal
/// `lm_head` gemm; the `lm_head` slice carries that single row.
/// `forward` runs both, `forward_backbone` runs only the backbone
/// and DtoD-copies the backbone-output slot.
pub struct CanonicalLowered {
    pub backbone: crate::interpreter_codegen::LoweredBucket,
    pub lm_head: crate::interpreter_codegen::LoweredBucket,
}

/// Walk the FUF from the end, skipping nodes appended by lowering
/// passes that aren't the body's terminal output:
///
/// - `OpKind::MmEmbedSplice` — `tp_lowering::insert_mm_splices`
///   pushes one per image-bearing batch; semantically adjacent to
///   the Embed, lives at array tail for `push`-based insertion.
/// - `OpKind::LoadRows` — `rows_lowering::materialize_rows`
///   pushes one per row extern the body reads (`pixels`, `pos_embeds`,
///   `target_hidden`) to materialize it as a tile; semantically the FIRST
///   ops (everything reads from them), but they live at array tail for
///   the same `push`-based reason. Mistaking one for the terminal would
///   return its tile instead of the body's output.
///
/// The "last node" for backbone-output / terminal-subgraph
/// identification must be the body's actual terminal — the lm_head
/// Gemm (tp=1) or its AllGather wrapper (tp>1) for decoders, the
/// merger MLP's bias_add for vision encoders.
pub fn last_non_splice_node(fuf: &Fuf) -> Option<&crate::fuf::FufNode> {
    fuf.nodes.iter().rev().find(|n| {
        !matches!(
            n.op,
            crate::classified::OpKind::MmEmbedSplice | crate::classified::OpKind::LoadRows(_)
        )
    })
}

/// How the FUF's terminal node maps onto the backbone/lm_head split.
///
/// - [`BackboneLayout::Decoder`] — the FUF ends in `gemm(<tile>,
///   lm_head)` (or that gemm followed by an `AllGather` at tp>1).
///   The backbone is everything except the lm_head Gemm, whose
///   hidden-state input is what `forward_backbone` returns.
/// - [`BackboneLayout::Encoder`] — the FUF's terminal is NOT
///   `gemm(_, lm_head)`. Covers text-side encoders (ModernBERT)
///   AND every `#[vision_forward]` body (Qwen2-VL / Qwen2.5-VL /
///   SigLIP / …) since vision bodies don't have a trainable
///   lm_head. The whole pipeline is the backbone, the lm_head slice
///   is empty, and `forward` returns the FUF's last-node output
///   directly.
#[derive(Clone, Copy, Debug)]
pub enum BackboneLayout {
    Decoder,
    Encoder,
}

/// Classify the FUF's terminal as decoder vs encoder: a decoder reads its logits through the
/// head weight ([`head_weight`]); an encoder reads them through no such weight.
pub fn backbone_layout(fuf: &Fuf, program: &Program) -> BackboneLayout {
    match head_weight(fuf, program) {
        Some(_) => BackboneLayout::Decoder,
        None => BackboneLayout::Encoder,
    }
}

/// The head weight a decoder's logits read: the terminal `gemm(<tile>, <head weight>)`'s weight
/// — the [`LM_HEAD_ROLE`] weight — optionally behind an `AllGather` (tp>1's vocab-parallel head
/// Gemm) and terminal post-ops (granite's `logits_scaling` multiply, gemma2's
/// `final_logit_softcapping`). `None` for an encoder: a terminal reading no head weight — text
/// encoders (ModernBERT) and every `#[vision_forward]` body — or one whose Gemm does not read
/// the `LM_HEAD_ROLE` weight.
///
/// The one statement of which weight the head is: the loader plan, the terminal classification
/// ([`backbone_layout`]) and the metal tape's vote facts all take this walk, never their own.
/// Misreading a decoder as an encoder bakes a logits width of `hidden_size`, and the argmax
/// kernel then scans only the first `hidden_size` of `vocab_size` logits — greedy decode picks
/// low-id tokens (asterisks and single characters) while sampling, which does not use that
/// kernel, stays clean.
pub fn head_weight(fuf: &Fuf, program: &Program) -> Option<WeightId> {
    let last_node = last_non_splice_node(fuf).expect("FUF must be non-empty to emit a forward fn");
    // Walk back over any chain of terminal post-ops; gemma2 has BOTH a softcap and (via other
    // stems) a scale, and a decoder must not be misread because its logits get post-processed.
    let mut last_node = last_node;
    loop {
        let terminal_postop = match last_node.op {
            // granite `logits_scaling`, commandr `logit_scale`
            crate::classified::OpKind::Mul => last_node
                .inputs
                .iter()
                .any(|i| matches!(i, FufInput::Scalar(_))),
            // gemma2 `final_logit_softcapping`
            crate::classified::OpKind::TanhSoftCap => true,
            _ => false,
        };
        if !terminal_postop {
            break;
        }
        match last_node
            .inputs
            .iter()
            .find(|i| matches!(i, FufInput::Tile { .. }))
        {
            Some(FufInput::Tile { id, .. }) => last_node = fuf.get(*id),
            _ => break,
        }
    }
    let lm_head_node = if last_node.op == crate::classified::OpKind::AllGather {
        // tp>1: walk past the AllGather to the underlying Gemm.
        // AllGather has exactly one tile input by construction.
        match last_node.inputs.first() {
            Some(FufInput::Tile { id, .. }) => fuf.get(*id),
            _ => return None,
        }
    } else {
        last_node
    };

    // Decoder shape: `gemm(<tile>, <lm_head weight>)`.
    if lm_head_node.op != crate::classified::OpKind::Gemm {
        return None;
    }
    let head = match lm_head_node.inputs.get(1) {
        Some(FufInput::Weight { id, .. })
            if program.weights.path(*id).first().map(|s| s.as_str())
                == Some(crate::config::LM_HEAD_ROLE) =>
        {
            *id
        }
        _ => return None,
    };
    matches!(lm_head_node.inputs.first(), Some(FufInput::Tile { .. })).then_some(head)
}

/// Build the workload-point bounds map the tape lowering consumes —
/// model.bounds + the workload-specific `num_tokens` and `sk_bucket`
/// overrides.
pub fn bounds_for_wp(
    model: &ModelParams,
    wp: WorkloadPoint,
    tp_world_size: u8,
) -> BTreeMap<String, u64> {
    let mut bounds = model.bounds.clone();
    bounds.insert("num_tokens".to_string(), wp.num_tokens);
    bounds.insert("sk_bucket".to_string(), wp.sk_bucket);
    // At tp>1, runtime weights are per-rank shards; the codegen
    // `gemm_nk_from_fuf` evaluates the FUF's symbolic `Shape`
    // against this bounds map and bakes the resulting (n, k) into
    // the emitted `Instruction` for `assert_weight_shape` to check
    // at runtime. Per-rank weights ⇒ per-rank bounds, or the
    // assertion (added in 812452cff) panics with a sharded/unsharded
    // K mismatch on the first row-parallel gemm.
    if tp_world_size > 1 {
        let tp = tp_world_size as u64;
        for k in [
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
        ] {
            if let Some(v) = bounds.get_mut(k) {
                *v = (*v / tp).max(1);
            }
        }
    }
    bounds
}

/// Whether this model uses rotary position embeddings — any `Rotary` extern
/// input in the Fuf. Drives `CanonicalParams::ROPE_ON_READ` (rope-on-read is
/// the universal default for rope models) and the matching
/// `ScratchyWeights::rope_on_read()` the worker reads. Same predicate as the
/// rotary-cache detection in `emit_weights_struct`.
pub fn fuf_uses_rotary(fuf: &Fuf) -> bool {
    fuf.nodes.iter().any(|n| {
        n.inputs.iter().any(|i| {
            matches!(
                i,
                crate::fuf::FufInput::Extern {
                    kind: crate::classified::ExternKind::Rotary,
                    ..
                }
            )
        })
    })
}

/// Where a forward's roped keys are rotated: at the KV write when one of its ops caches its keys
/// rotated with no rotate-on-read form ([`OpKind::ropes_keys_at_write`]), so no span of its cache
/// can be relocated; else on each read of the cache (rope-on-read, every other roped model's KV).
/// `None` for a forward without rotary.
pub fn fuf_kv_rope(fuf: &Fuf) -> Option<scratchy_ir::model_facts::KvRope> {
    use scratchy_ir::model_facts::KvRope;
    fuf_uses_rotary(fuf).then(
        || match fuf.nodes.iter().any(|n| n.op.ropes_keys_at_write()) {
            true => KvRope::AtWrite,
            false => KvRope::OnRead,
        },
    )
}
