// SPDX-License-Identifier: Apache-2.0
use super::*;

// ── Forward fn emission ──────────────────────────────────────────
//
// The macro lowers each canonical tape_index's solved FUF into a flat
// instruction list (a `&[Op]` static slice), emits one per-arch
// `Op` enum + one per-arch `__interpret` helper, then emits one
// thin per-tape_index fn per (forward, backbone) × workload-point that:
// 1. allocates the runtime tile table,
// 2. runs the alias prelude (zero-copy `View` aliases the lowering
//    surfaced via `output_alias`),
// 3. calls `__interpret(&FORWARD_M_<N>, &mut __tiles, …)`,
// 4. takes ownership of the slot the lowering tagged as final.
//
// Buckets that fold onto a canonical share the canonical's body via
// the bucket table.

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

#[cfg(test)]
pub(in crate::codegen) mod tests {
    use super::*;

    /// Build a minimal `Program` whose `WeightTable` carries one
    /// entry — `lm_head` — at WeightId(0). Other tests can intern
    /// additional weights to push `lm_head` off slot 0; this helper
    /// keeps the encoder/decoder layout test focused on what matters
    /// (the dotted weight name carried at the FUF terminal).
    pub(in crate::codegen) fn layout_test_program(
        weight_paths: &[&[&str]],
    ) -> crate::classified::Program {
        let mut weights = crate::classified::WeightTable::default();
        for path in weight_paths {
            let segments: Vec<String> = path.iter().map(|s| (*s).to_string()).collect();
            let _ = weights.intern_str(segments);
        }
        crate::classified::Program {
            statements: Vec::new(),
            locals: Default::default(),
            weights,
            reshape_targets: Default::default(),
            dim_casts: Default::default(),
            prelude: crate::classified::Prelude::Decoder,
            decoder_safetensors_prefix: None,
            weight_leaf_renames: Vec::new(),
        }
    }

    fn shape_2d() -> Vec<crate::shape::Dim> {
        use crate::shape::Dim;
        vec![Dim::Lit(4), Dim::Lit(16)]
    }

    /// Decoder layout: FUF ends in `gemm(<tile>, lm_head)`.
    /// `backbone_layout` reports `Decoder` and the carried
    /// `(TileId, slot)` is the lm_head Gemm's hidden-state input.
    #[test]
    fn backbone_layout_recognizes_decoder_terminator() {
        use crate::classified::{ExternKind, OpKind, WeightId};
        use crate::fuf::{Fuf, FufInput, FufNode, TileId};
        use crate::quantization::StorageFormat;

        let program = layout_test_program(&[&["lm_head", "weight"]]);
        let fuf = Fuf {
            nodes: vec![
                FufNode {
                    id: TileId(0),
                    op: OpKind::Embed,
                    inputs: vec![FufInput::Extern {
                        kind: ExternKind::InputIds,
                        index: None,
                    }],
                    outputs: vec![shape_2d()],
                },
                FufNode {
                    id: TileId(1),
                    op: OpKind::Gemm,
                    inputs: vec![
                        FufInput::Tile {
                            id: TileId(0),
                            slot: 0,
                        },
                        FufInput::Weight {
                            id: WeightId(0),
                            index: None,
                            storage: StorageFormat::Dense,
                        },
                    ],
                    outputs: vec![shape_2d()],
                },
            ],
        };
        match backbone_layout(&fuf, &program) {
            BackboneLayout::Decoder => {}
            BackboneLayout::Encoder => panic!("expected Decoder layout, got Encoder"),
        }
    }

    /// A decoder whose LOGITS GET POST-PROCESSED is still a decoder.
    ///
    /// granite divides logits by `logits_scaling` (terminal `Mul` with a
    /// scalar operand); gemma2/gemma-4 apply `final_logit_softcapping`
    /// (terminal `TanhSoftCap`); command-r has `logit_scale`. Reading any of
    /// them as an ENCODER bakes a logits width of `hidden_size`, and the
    /// argmax kernel then scans `hidden_size` of `vocab_size` logits — 2048
    /// of granite's 49155 — so greedy decode can only reach low-id tokens and
    /// emits `" * **P*h*o*t*o*s*y*n*t*h*e*"`. Sampling does not use that
    /// kernel, so this is invisible to any sampled test.
    #[test]
    fn backbone_layout_walks_past_logits_post_ops() {
        use crate::classified::{ExternKind, OpKind, WeightId};
        use crate::fuf::{Fuf, FufInput, FufNode, TileId};
        use crate::quantization::StorageFormat;

        // `embed -> gemm(_, lm_head) -> <post-ops...>` for each shape a real
        // arch produces. Every one must report Decoder with the Gemm's
        // hidden-state input as the backbone output.
        for (name, post) in [
            ("granite logits_scaling", vec![OpKind::Mul]),
            ("gemma final_logit_softcapping", vec![OpKind::TanhSoftCap]),
            ("softcap then scale", vec![OpKind::TanhSoftCap, OpKind::Mul]),
        ] {
            let program = layout_test_program(&[&["lm_head", "weight"]]);
            let mut nodes = vec![
                FufNode {
                    id: TileId(0),
                    op: OpKind::Embed,
                    inputs: vec![FufInput::Extern {
                        kind: ExternKind::InputIds,
                        index: None,
                    }],
                    outputs: vec![shape_2d()],
                },
                FufNode {
                    id: TileId(1),
                    op: OpKind::Gemm,
                    inputs: vec![
                        FufInput::Tile {
                            id: TileId(0),
                            slot: 0,
                        },
                        FufInput::Weight {
                            id: WeightId(0),
                            index: None,
                            storage: StorageFormat::Dense,
                        },
                    ],
                    outputs: vec![shape_2d()],
                },
            ];
            for (k, op) in post.iter().enumerate() {
                let id = TileId(2 + k as u32);
                // A scalar `Mul` carries its constant as a bare Scalar input;
                // that is what distinguishes it from a tensor*tensor Mul.
                let mut inputs = vec![FufInput::Tile {
                    id: TileId(1 + k as u32),
                    slot: 0,
                }];
                if matches!(op, OpKind::Mul) {
                    inputs.push(FufInput::Scalar(0.125));
                }
                nodes.push(FufNode {
                    id,
                    op: *op,
                    inputs,
                    outputs: vec![shape_2d()],
                });
            }
            let fuf = Fuf { nodes };
            match backbone_layout(&fuf, &program) {
                BackboneLayout::Decoder => {}
                BackboneLayout::Encoder => {
                    panic!("{name}: a decoder with logits post-ops was read as an ENCODER")
                }
            }
        }
    }

    /// Encoder layout: FUF ends in something other than
    /// `gemm(_, lm_head)` (here a plain `Add` — same shape ModernBERT
    /// produces at the encoder output). `backbone_layout` returns
    /// `Encoder`; the FUF's terminal is itself the backbone output.
    #[test]
    fn backbone_layout_recognizes_encoder_terminator() {
        use crate::classified::{ExternKind, OpKind};
        use crate::fuf::{Fuf, FufInput, FufNode, TileId};

        let program = layout_test_program(&[]);
        let fuf = Fuf {
            nodes: vec![
                FufNode {
                    id: TileId(0),
                    op: OpKind::Embed,
                    inputs: vec![FufInput::Extern {
                        kind: ExternKind::InputIds,
                        index: None,
                    }],
                    outputs: vec![shape_2d()],
                },
                FufNode {
                    id: TileId(1),
                    op: OpKind::Add,
                    inputs: vec![
                        FufInput::Tile {
                            id: TileId(0),
                            slot: 0,
                        },
                        FufInput::Tile {
                            id: TileId(0),
                            slot: 0,
                        },
                    ],
                    outputs: vec![shape_2d()],
                },
            ],
        };
        assert!(
            matches!(backbone_layout(&fuf, &program), BackboneLayout::Encoder),
            "FUF terminating in Add must classify as Encoder",
        );
    }

    /// Decoder terminator with a tp>1 AllGather appended after the
    /// lm_head Gemm. `backbone_layout` walks past the AllGather to
    /// find the underlying Gemm and reports `Decoder` with the right
    /// hidden-state input.
    #[test]
    fn backbone_layout_walks_past_allgather_to_decoder_gemm() {
        use crate::classified::{ExternKind, OpKind, WeightId};
        use crate::fuf::{Fuf, FufInput, FufNode, TileId};
        use crate::quantization::StorageFormat;

        let program = layout_test_program(&[&["lm_head", "weight"]]);
        let fuf = Fuf {
            nodes: vec![
                FufNode {
                    id: TileId(0),
                    op: OpKind::Embed,
                    inputs: vec![FufInput::Extern {
                        kind: ExternKind::InputIds,
                        index: None,
                    }],
                    outputs: vec![shape_2d()],
                },
                FufNode {
                    id: TileId(1),
                    op: OpKind::Gemm,
                    inputs: vec![
                        FufInput::Tile {
                            id: TileId(0),
                            slot: 0,
                        },
                        FufInput::Weight {
                            id: WeightId(0),
                            index: None,
                            storage: StorageFormat::Dense,
                        },
                    ],
                    outputs: vec![shape_2d()],
                },
                FufNode {
                    id: TileId(2),
                    op: OpKind::AllGather,
                    inputs: vec![FufInput::Tile {
                        id: TileId(1),
                        slot: 0,
                    }],
                    outputs: vec![shape_2d()],
                },
            ],
        };
        match backbone_layout(&fuf, &program) {
            BackboneLayout::Decoder => {}
            BackboneLayout::Encoder => panic!("expected Decoder past AllGather"),
        }
    }

    /// Terminal Gemm whose second input is some non-`lm_head` weight
    /// (e.g. a plain `down_proj`) is NOT a decoder lm_head row —
    /// classify it as Encoder so the lowering doesn't try to split a
    /// nonexistent lm_head off.
    #[test]
    fn backbone_layout_non_lm_head_gemm_is_encoder() {
        use crate::classified::{ExternKind, OpKind, WeightId};
        use crate::fuf::{Fuf, FufInput, FufNode, TileId};
        use crate::quantization::StorageFormat;

        let program = layout_test_program(&[&["mlp", "down_proj", "weight"]]);
        let fuf = Fuf {
            nodes: vec![
                FufNode {
                    id: TileId(0),
                    op: OpKind::Embed,
                    inputs: vec![FufInput::Extern {
                        kind: ExternKind::InputIds,
                        index: None,
                    }],
                    outputs: vec![shape_2d()],
                },
                FufNode {
                    id: TileId(1),
                    op: OpKind::Gemm,
                    inputs: vec![
                        FufInput::Tile {
                            id: TileId(0),
                            slot: 0,
                        },
                        FufInput::Weight {
                            id: WeightId(0),
                            index: None,
                            storage: StorageFormat::Dense,
                        },
                    ],
                    outputs: vec![shape_2d()],
                },
            ],
        };
        assert!(
            matches!(backbone_layout(&fuf, &program), BackboneLayout::Encoder),
            "Gemm whose 2nd input is not `lm_head` must classify as Encoder",
        );
    }
}
