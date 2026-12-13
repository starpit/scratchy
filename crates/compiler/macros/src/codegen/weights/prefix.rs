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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{fuf_of, variant_of};

    /// The three fp8 checkpoints' layer-0 and layer-3 tensors, from their safetensors headers
    /// (`tests/fixtures/fp8_checkpoint_layer_dtypes.json`): each resolves to fp8 iff the header
    /// stores it F8_E4M3. A tensor that is a model weight's own reads `storage_format_for_weight`;
    /// one inside a MoE bundle (a router's projection, an expert's) reads its bundle's format, unless
    /// an `ignore` entry names its module, the way a target's loader must read each bundle tensor.
    /// Only a Linear's `.weight` is ever quantized (compressed-tensors `targets: ["Linear"]`).
    #[test]
    fn fp8_storage_follows_each_checkpoints_header() {
        use crate::quantization::{StorageFormat, ignore_entry_matches, storage_format_for_weight};
        use scratchy_subtile::handoff::{BUNDLE_PREFIX_REWRITES, PER_EXPERT_TENSOR_LEAVES};
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/fp8_checkpoint_layer_dtypes.json");
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        // Every expert tensor leaf the fixture holds is one the shared table names.
        let expert_leaves: Vec<&str> = PER_EXPERT_TENSOR_LEAVES.iter().map(|&(_, l)| l).collect();
        for (arch, stem) in [
            ("qwen3-5", "qwen3.8-27b"),
            ("qwen3-5-moe", "qwen3.6-35b-a3b"),
            ("gemma4-moe", "gemma-4-26b-a4b-it"),
        ] {
            let model = variant_of(arch, stem, "fp8-dynamic-per-channel")
                .unwrap_or_else(|| panic!("{stem}: the declared fp8 preset was refused"));
            let ignore = &model.quantization.as_ref().unwrap().modules_to_not_convert;
            let (program, fuf) = fuf_of(arch, &model);
            // Each layer-0/3 weight's checkpoint prefix (a bundle's as its tensors sit on disk).
            let mut weights: Vec<(String, String, StorageFormat)> = Vec::new();
            for input in fuf.nodes.iter().flat_map(|n| &n.inputs) {
                if let crate::fuf::FufInput::Weight { id, index, storage } = input
                    && matches!(index.map(|i| i.0), Some(0 | 3))
                {
                    let prefix =
                        safetensors_prefix(program.weight_naming(), &model.arch, *id, *index);
                    let prefix = (BUNDLE_PREFIX_REWRITES.iter())
                        .find_map(|&(from, to)| Some(format!("{}{to}", prefix.strip_suffix(from)?)))
                        .unwrap_or(prefix);
                    let dotted = program.weights.path(*id).join(".");
                    let fmt = storage_format_for_weight(&program, &fuf, *id, *index, &model);
                    assert_eq!(&fmt, storage, "{stem}: {prefix}'s annotated storage");
                    weights.push((prefix, dotted, fmt));
                }
            }
            let tensors = fixture["models"][stem]["tensors"].as_object().unwrap();
            assert!(tensors.len() > 20, "{stem}: the fixture's layers 0 and 3");
            let mut experts = 0;
            for (name, dtype) in tensors {
                // The loader reads HF's `model.language_model.` decoder under ours.
                let name = name.replace("model.language_model.", "language_model.model.");
                let (prefix, dotted, fmt) = (weights.iter())
                    .filter(|(p, ..)| name == *p || name.starts_with(&format!("{p}.")))
                    .max_by_key(|(p, ..)| p.len())
                    .unwrap_or_else(|| panic!("{stem}: no model weight loads {name}"));
                let leaf = name[prefix.len()..].trim_start_matches('.');
                let fp8 = match leaf {
                    "" | "weight" => matches!(fmt, StorageFormat::Fp8 { .. }),
                    sub => {
                        let Some(sub) = sub.strip_suffix(".weight") else {
                            assert_eq!(dtype, "BF16", "{stem}: {name} is no Linear's weight");
                            continue;
                        };
                        // An expert's own tensor: `….{e}.<leaf>`, the leaf the shared table names.
                        let segs: Vec<&str> = sub.split('.').collect();
                        if let Some(e) = segs.iter().position(|s| s.parse::<u32>().is_ok()) {
                            let leaf = format!("{}.weight", segs[e + 1..].join("."));
                            assert!(expert_leaves.contains(&leaf.as_str()), "{stem}: {name}");
                            experts += 1;
                        }
                        let (role, module) = (format!("{dotted}.{sub}"), format!("{prefix}.{sub}"));
                        matches!(fmt, StorageFormat::Fp8 { .. })
                            && !(ignore.iter())
                                .any(|e| ignore_entry_matches(e, &role, || module.clone()))
                    }
                };
                assert_eq!(
                    fp8,
                    dtype == "F8_E4M3",
                    "{stem}: {name} is {dtype}, resolved {fmt:?}"
                );
            }
            // The MoE checkpoints' expert 0, gate, up and down, at both layers.
            assert_eq!(
                experts,
                if arch == "qwen3-5" { 0 } else { 6 },
                "{stem}'s expert tensors"
            );
        }
    }
}
