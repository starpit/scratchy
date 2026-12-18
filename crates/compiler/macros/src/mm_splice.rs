// SPDX-License-Identifier: Apache-2.0
//! Multimodal post-Embed splice FUF-lowering pass.
//!
//! Inserts one `OpKind::MmEmbedSplice` after every `OpKind::Embed`,
//! after `fuf::unroll` constructs the FUF and before the solver runs,
//! on a target that splices vision-encoder embeddings into the
//! image-placeholder rows.

use crate::classified::OpKind;
use crate::fuf::{Fuf, FufInput, FufNode, TileId};

/// Walk the FUF and inject `OpKind::MmEmbedSplice` after every
/// `OpKind::Embed`. The splice op is a runtime no-op when
/// `ForwardCtx::embed_patches` is empty, so text-only batches pay one
/// branch per forward pass.
///
/// **Embed-scale handling (Gemma2/Gemma3 family).** The DSL `embed(ids,
/// embed_tokens) * sqrt(hidden_size)` lowers to `Embed → Mul(scalar)`.
/// HF semantics (`Gemma3TextScaledWordEmbedding` + `masked_scatter` at
/// `transformers/models/gemma3/modeling_gemma3.py:907-913`): the scale
/// applies ONLY to text positions; image-feature replacement happens
/// AFTER scaling. To match, walk past any single-consumer scalar `Mul`
/// (`x * scalar` — claimed by `ScalarMulImpl`) before injecting the
/// splice, so the splice writes UN-scaled image features into the
/// already-scaled text-embedding buffer. Without this, image features
/// get multiplied by ~50× through the residual stream — RMSNorm at the
/// next layer divides the scale out for attention input, but every
/// block's residual add re-introduces the over-scaled `hidden_states`,
/// drowning out attention's contribution at image positions. End
/// effect: image content is functionally invisible to the LM, so
/// outputs are independent of which image was sent (R1 red and R2 blue
/// produce byte-identical first-token logits when the bug is live).
pub fn insert_mm_splices(fuf: &mut Fuf) {
    let mut insertions: Vec<TileId> = Vec::new();
    for node in &fuf.nodes {
        if node.op != OpKind::Embed {
            continue;
        }
        // Skip past an embedding-scale Mul (`x * scalar`) so the
        // splice writes after scaling, matching HF's masked_scatter
        // ordering. See doc comment above for why this matters.
        insertions.push(scalar_mul_consumer(fuf, node.id).unwrap_or(node.id));
    }

    for src_id in insertions {
        let src_shape = fuf.get(src_id).outputs[0].clone();
        let new_id = TileId(fuf.nodes.len() as u32);
        fuf.nodes.push(FufNode {
            id: new_id,
            op: OpKind::MmEmbedSplice,
            inputs: vec![FufInput::Tile {
                id: src_id,
                slot: 0,
            }],
            outputs: vec![src_shape],
        });
        rewire_consumers(fuf, src_id, new_id);
    }
}

/// Find a downstream `OpKind::Mul` whose inputs are exactly one Tile
/// from `src_id` and one Scalar — i.e. the `x * scalar` pattern that
/// `ScalarMulImpl` claims. Returns the Mul's TileId so the caller can
/// place a splice after it. Returns `None` if no such consumer exists.
fn scalar_mul_consumer(fuf: &Fuf, src_id: TileId) -> Option<TileId> {
    fuf.nodes.iter().find_map(|n| {
        if n.op != OpKind::Mul || n.inputs.len() != 2 {
            return None;
        }
        let mut tile_from_src = false;
        let mut has_scalar = false;
        for inp in &n.inputs {
            match inp {
                FufInput::Tile { id, .. } if *id == src_id => tile_from_src = true,
                FufInput::Scalar(_) => has_scalar = true,
                _ => return None,
            }
        }
        if tile_from_src && has_scalar {
            Some(n.id)
        } else {
            None
        }
    })
}

/// Rewire every consumer of `(old_id, slot 0)` to read `(new_id,
/// slot 0)` instead. Skips `old_id` (no self-reference) and
/// `new_id` (which intentionally reads from `old_id` as the
/// splice's input).
fn rewire_consumers(fuf: &mut Fuf, old_id: TileId, new_id: TileId) {
    for node in &mut fuf.nodes {
        if node.id == new_id || node.id == old_id {
            continue;
        }
        for input in &mut node.inputs {
            if let FufInput::Tile { id, slot } = input
                && *id == old_id
                && *slot == 0
            {
                *id = new_id;
            }
        }
    }
}
