// SPDX-License-Identifier: Apache-2.0
use super::*;

/// Translate a DSL weight path (+ optional index) to the prefix the
/// safetensors file uses (without the trailing `.weight` / `.bias`).
///
/// HF decoder-only convention:
/// - `lm_head` → `lm_head`
/// - indexed weight like `self_attn.q_proj[L]` → `model.layers.<L>.self_attn.q_proj`
/// - other top-level (`embed_tokens`, `norm`, …) → `model.<dotted>`
///
/// Architectures that diverge (e.g. some models wrap lm_head in a
/// `model.` prefix) can override via a future per-arch conventions
/// mechanism; this covers Llama, Qwen2, Mistral, Gemma2.
pub(crate) fn safetensors_prefix(
    naming: crate::classified::WeightNaming<'_>,
    arch: &crate::arch_spec::DeclaredArchSpec,
    id: WeightId,
    index: Option<UnrollIndex>,
) -> String {
    let decoder_root = arch.decoder_root();
    let vision_layout = arch.safetensors.as_ref();
    // Weights at the checkpoint's top level beside the decoder root (as `lm_head`).
    let top_level = &arch.top_level_weights;
    // DSL idents can't start with a digit, so paths like
    // `merger.mlp.0` are written `merger.mlp_0` in the body /
    // manifest; translate `_<digit>` suffixes back to `.<digit>`
    // for the on-disk safetensors key (which uses Python-attribute
    // dotted form, including numeric submodule indices).
    let segs: Vec<String> = naming
        .weights
        .path(id)
        .iter()
        .map(|seg| translate_digit_suffix(seg))
        .collect();
    // DSL-leaf → disk-leaf rename (Gemma4: `self_attn.q_proj_global`
    // shares the on-disk leaf `self_attn.q_proj` with the sliding
    // class at a different shape; LocateAnything: the projector's
    // `linear_1`/`linear_2` disk leaves can't be named in the DSL —
    // a trailing `_<digit>` reads as a layer index — so
    // `mm.proj_in`/`mm.proj_out` rename here; GLM-4.5: the mid-path
    // `mlp.shared_expert → mlp.shared_experts`). Whole-segment,
    // longest-key-wins matching on the dotted DSL path
    // (`Program::rename_dotted`), applied BEFORE the vision subtree
    // resolution below so renamed segments flow into subtree paths.
    let joined = naming.rename_dotted(&segs.join("."));
    let segs: Vec<String> = joined.split('.').map(str::to_string).collect();
    let is_vision = matches!(naming.prelude, crate::classified::Prelude::Vision);
    if is_vision {
        // The per-arch vision layout is a REQUIRED declaration
        // (`const SAFETENSORS` on the carrier mod) — enforced at
        // config parse, so absence here is a compiler bug, not a
        // config gap.
        // Per-MODEL layout (`model.arch.safetensors` at the call site) —
        // NOT a crate-global: sibling variants of one arch can drift
        // (mlx_vlm repacks `visual.*` as `vision_tower.*`), and a
        // models[0]-keyed layout poisons every other variant's paths.
        let layout = vision_layout.expect("vision safetensors layout enforced at config parse");
        // Subtree override: when the DSL path's first segment maps
        // to a sibling subtree on disk, the override fully replaces
        // the `<default_root>(.<layered_subpath>.{l})?` prefix and
        // the matching subtree is treated as unindexed (today no
        // subtree consumer is per-block; add a per-subtree indexed
        // flag if a future arch needs it).
        if let Some(first) = segs.first()
            && let Some(disk) = layout.subtrees.get(first)
        {
            let rest = &segs[1..];
            return if rest.is_empty() {
                disk.clone()
            } else {
                format!("{disk}.{}", rest.join("."))
            };
        }
        return match index {
            Some(l) => format!(
                "{}.{}.{}.{}",
                layout.default_root, layout.layered_subpath, l, joined
            ),
            None => format!("{}.{}", layout.default_root, joined),
        };
    }
    // The decoder tree sits under `decoder_root`
    // ([`crate::arch_spec::DeclaredArchSpec::decoder_root`]): `model` for
    // HF decoders, `language_model.model` for Gemma3-MM-style wrappers,
    // `backbone` for Nemotron-H, the file's top level for a head stored bare
    // (an MLX multi-token-prediction drafter). `lm_head` sits beside that
    // tree at the file's top level in every checkpoint ordering.
    match (index, joined.as_str()) {
        (_, "lm_head") => "lm_head".to_string(),
        (None, w) if top_level.iter().any(|t| t == w) => w.to_string(),
        (Some(l), _) => under_root(&decoder_root, &format!("layers.{l}.{joined}")),
        (None, _) => under_root(&decoder_root, &joined),
    }
}

/// `rest` under `root` (`<root>.<rest>`), or `rest` itself for the empty (top-level) root.
pub(crate) fn under_root(root: &str, rest: &str) -> String {
    match root {
        "" => rest.to_string(),
        root => format!("{root}.{rest}"),
    }
}

/// The on-disk prefix `model` loads the lent weight `w` from: what a multi-token-prediction head
/// borrows from its target is found under the target's prefix and placed under the head's.
/// A tied lm_head loads from the embedding table. `None` when the program has no such weight.
pub fn lent_weight_prefix(
    program: &Program,
    fuf: &crate::fuf::Fuf,
    model: &crate::config::ModelParams,
    w: scratchy_forward_compiler::LentWeight,
) -> Option<String> {
    let id = lent_weight_id(program, fuf, model, w)?;
    Some(safetensors_prefix(
        program.weight_naming(),
        &model.arch,
        id,
        None,
    ))
}

/// The DSL weight `model` holds the lent weight `w` in: what a multi-token-prediction head borrows
/// from its target, which every arch reports of its own so a target's can be read off the loaded
/// model. A tied lm_head is the embedding table. `None` when the program has no such weight.
pub fn lent_weight_id(
    program: &Program,
    fuf: &crate::fuf::Fuf,
    model: &crate::config::ModelParams,
    w: scratchy_forward_compiler::LentWeight,
) -> Option<WeightId> {
    use scratchy_forward_compiler::LentWeight;
    // A head borrowing a subset (`borrows`, arch.json) reports none of the rest.
    let borrowed =
        |name: &str| (model.arch.borrows.as_ref()).is_none_or(|b| b.iter().any(|n| n == name));
    // The embedding table, wherever this arch keeps it: the table its Embed op reads, named as
    // the arch names it (Llama `embed_tokens`, Nemotron `embeddings`) — not a hardcoded name, or
    // a target naming it apart could not lend it. A tied lm_head shares that buffer.
    let embed = || {
        let role = crate::quantization::embed_table_role(program, fuf);
        let segs: Vec<&str> = role.split('.').collect();
        program.weights.find(&segs)
    };
    match w {
        LentWeight::LmHead if !borrowed("lm_head") => None,
        LentWeight::LmHead if !model.tie_word_embeddings => program.weights.find(&["lm_head"]),
        // A head with an embedding of its own names its target's apart.
        LentWeight::EmbedTokens if program.weights.find(&["target_embed_tokens"]).is_some() => {
            program.weights.find(&["target_embed_tokens"])
        }
        LentWeight::EmbedTokens | LentWeight::LmHead => embed(),
    }
}

/// Translate trailing `_<digits>` in a DSL path segment back to
/// `.<digits>` so safetensors keys like `mlp.0` round-trip through
/// the DSL's ident-only path syntax.
fn translate_digit_suffix(seg: &str) -> String {
    if let Some(idx) = seg.rfind('_')
        && idx + 1 < seg.len()
        && seg[idx + 1..].chars().all(|c| c.is_ascii_digit())
    {
        format!("{}.{}", &seg[..idx], &seg[idx + 1..])
    } else {
        seg.to_string()
    }
}
