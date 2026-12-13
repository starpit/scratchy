// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::weight_vocab::WeightAccessor;
use quote::format_ident;
use scratchy_ir::model_facts::raw;

/// Helper: build a minimal `ModelParams` from raw bound values
/// for canonical-params shard tests. Only the fields
/// `emit_canonical_params_impl` actually reads are populated;
/// everything else gets a sensible default.
fn shard_test_model(
    num_attention_heads: u64,
    num_key_value_heads: u64,
    head_dim: u64,
    intermediate_size: u64,
) -> crate::config::ModelParams {
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    let mut bounds: BTreeMap<String, u64> = BTreeMap::new();
    bounds.insert("num_attention_heads".into(), num_attention_heads);
    bounds.insert("num_key_value_heads".into(), num_key_value_heads);
    bounds.insert("head_dim".into(), head_dim);
    bounds.insert("intermediate_size".into(), intermediate_size);
    bounds.insert("num_hidden_layers".into(), 1);
    let scalars = BTreeMap::from([("rope_theta".to_string(), 10_000.0)]);
    let text = crate::config::TextGeometry::of(&bounds, &scalars, &PathBuf::new())
        .expect("the shard test model states its geometry");
    crate::config::ModelParams {
        name: "shard_test".into(),
        source_stem: "shard-test".into(),
        source_path: PathBuf::new(),
        bounds,
        scalars,
        layer_sets: Default::default(),
        quantization: None,
        lender_quantization: None,
        tie_word_embeddings: false,
        architectures: Vec::new(),
        drafts_for: Vec::new(),
        drafter_repo_infix: None,
        checkpoint_prefix: None,
        head_layers_path: None,
        published: None,
        extra_tracked_paths: Vec::new(),
        rope_scaling: None,
        rope_scaling_hash: None,
        mrope_section: None,
        arch: Default::default(),
        expert_activation: crate::config::ExpertActivation::Silu,
        derived: BTreeMap::new(),
        text,
    }
}

/// A uniform decoder's KV layers: all of them.
fn every_layer(m: &ModelParams) -> KvCacheLayers {
    let layers = m.text.layers.get() as u32;
    KvCacheLayers((0..layers).collect())
}

/// ⭐ THE SCALE LAW, over EVERY checked-in config: the fill's `Attention::scale()`
/// states main's `attention_scale_for` value BIT FOR BIT. The oracle below is a
/// frozen copy of that deleted fn (verified identical to 64fd901475's), and the
/// value under test is the REAL fill — `fill_canonical_params` →
/// `attention().scale()` — over every `configs/<arch>/<stem>.json` the tree checks
/// in, walked from the tree (never a hand list, never a named model). The loop
/// also proves the fill's `head_dim > 0 … else 0.0` arm never fires for an
/// attention model: the oracle has no 0.0 arm, so a config where it did would
/// fail the bit comparison here.
#[test]
fn the_fill_states_the_frozen_scale_bit_for_bit_over_every_config() {
    // FROZEN: main's `weight_vocab::attention_scale_for`, transcribed expression
    // for expression. Priority, by the config key itself: `attention_multiplier`
    // (a direct override) → `query_pre_attn_scalar.powf(-0.5)` → `1/sqrt(head_dim)`.
    fn frozen_attention_scale_for(model: &ModelParams) -> f32 {
        if let Some(s) = model.scalars.get("attention_multiplier") {
            return *s as f32;
        }
        match model.scalars.get("query_pre_attn_scalar") {
            Some(q) => (*q as f32).powf(-0.5),
            None => {
                let head_dim_f = *model
                    .bounds
                    .get("head_dim")
                    .expect("attention scale: head_dim missing from model config")
                    as f32;
                1.0 / head_dim_f.sqrt()
            }
        }
    }
    // Every checked-in stem config: walk the arch configs dir, keeping model
    // stems and dropping the dir's own metadata (arch spec, quantization and
    // weights manifests, drift fragments). `load_file_declared` is the loader
    // the build's walk uses for one stem — arch spec and overrides applied, so
    // what loads here is what a build compiles.
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("read the arch configs dir") {
            let path = entry.expect("config entry").path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|e| e == "json")
                && !matches!(
                    path.file_name().and_then(|n| n.to_str()),
                    Some("arch.json") | Some("quantizations.json") | Some("weights.json")
                )
                && !path.to_string_lossy().ends_with(".overrides.json")
            {
                out.push(path);
            }
        }
    }
    let root =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/arch/configs");
    let mut paths = Vec::new();
    walk(&root, &mut paths);
    paths.sort();
    let mut stated = 0usize;
    for path in &paths {
        // Load-or-refuse: a config shipping a mixed-bit affine quantization
        // refuses under a backend that can't lower it (asserted by name
        // inside the helper) and is skipped; otherwise it loads.
        let stem = path.file_stem().unwrap().to_string_lossy().to_string();
        let Some(model) = crate::config::assert_load_or_refuse_by_name(
            &stem,
            crate::config::load_file_declared(path),
        ) else {
            continue;
        };
        let facts = fill_canonical_params(
            &model,
            1,
            None,
            None,
            &every_layer(&model),
            None,
            crate::target::KvStore::Dense,
        )
        .0;
        // A body with no decoder attention (a vision tower, a drafter head) states
        // no scale — the law is over the configs that do.
        let Some(attention) = facts.attention() else {
            continue;
        };
        stated += 1;
        assert_eq!(
            attention.scale().get().to_bits(),
            frozen_attention_scale_for(&model).to_bits(),
            "{}: the fill states a scale the frozen formula does not",
            model.source_stem
        );
        // And both scale SITES state their law over the REAL filled value.
        assert_eq!(
            scratchy_subtile::subtile_ir::AttnScaleSite::InKernel
                .scale(attention)
                .to_bits(),
            attention.scale().get().to_bits(),
            "{}: InKernel states the model's own scale",
            model.source_stem
        );
        assert_eq!(
            scratchy_subtile::subtile_ir::AttnScaleSite::FoldedIntoWeights
                .scale(attention)
                .to_bits(),
            1.0f32.to_bits(),
            "{}: FoldedIntoWeights states exactly 1.0",
            model.source_stem
        );
    }
    // ⛔ NOT VACUOUS: the walk must find the tree's attention stems, or the law
    // above ran over nothing. The stated count is the MEASURED result (the floor
    // is only the trap for a broken walk).
    eprintln!(
        "scale law: {stated} attention configs of {} checked-in stems",
        paths.len()
    );
    assert!(
        stated >= 100,
        "the scale law ran over only {stated} attention configs of {} stems — the walk \
         is wrong, not the tree",
        paths.len()
    );
}

/// `emit_canonical_params_impl` at `tp_world_size = 1` is
/// identity — bounds flow through unchanged. Pinning this so
/// task #7's outer-loop fanout cannot accidentally regress the
/// single-rank build (which is every per-arch-crate build under
/// `--features cuda` until activation lands).
#[test]
fn the_generated_impl_states_facts_and_no_derived_const() {
    // Every const `CanonicalParams` derives from `FACTS` (`model_facts::raw`): a generated impl
    // that restated one would be a second source beside `FACTS`, overriding the default.
    const DERIVED: &[&str] = &[
        "HEAD_DIM",
        "NUM_Q_HEADS",
        "NUM_KV_HEADS",
        "Q_SIZE",
        "KV_SIZE",
        "INTERMEDIATE_SIZE",
        "ATTN_SCALE",
        "ATTN_SOFTCAP",
        "SLIDING_WINDOW",
        "FINAL_LOGIT_SOFTCAPPING",
        "MROPE_SECTION",
        "KV_CODEC",
        "KV_CACHE_LAYERS",
        "VISION_NUM_HEADS",
        "VISION_HEAD_DIM",
        "VISION_Q_SIZE",
        "VISION_IN_FEATURES",
        "VISION_ROPE_INTERLEAVED",
        "VISION_ATTN_SCALE",
        "VISION_PATCH_GRID_SIDE",
        "VISION_POOL_KERNEL",
        "RMS_NORM_EPS",
        "NORM_WEIGHT_OFFSET",
        "BLOCK_SIZE",
        "GLOBAL_BLOCK_SIZE",
        "GDN_NUM_K_HEADS",
        "GDN_NUM_V_HEADS",
        "GDN_HEAD_K_DIM",
        "GDN_HEAD_V_DIM",
        "GDN_CONV_KERNEL",
        "GDN_CONV_DIM",
        "SPEC_DRAFTS",
        "DRAFT_CONV_GROUP",
        "DRAFT_SELECTOR_RANK",
        "DRAFT_MASK_TOKEN",
        "TARGET_HIDDEN_WIDTH",
        "TARGET_ROUTES_EXPERTS",
        "DRAFT_CAPTURE_SLOTS",
        "ROT_DIM",
        "GLOBAL_HEAD_DIM",
        "NUM_GLOBAL_KV_HEADS",
        "GLOBAL_ROT_DIM",
        "GLOBAL_Q_SIZE",
        "ROPE_PROPORTIONAL",
        "ROPE_ON_READ",
        "ACT_DTYPE",
        "HIDDEN_SIZE",
        "VOCAB_SIZE",
        "SCALE_DTYPE",
    ];
    let m = shard_test_model(32, 8, 128, 11008);
    let (facts, mla) = fill_canonical_params(
        &m,
        1,
        None,
        None,
        &every_layer(&m),
        None,
        crate::target::KvStore::Dense,
    );
    let ts = emit_canonical_params_impl(facts, &mla).to_string();
    assert!(ts.contains("const FACTS"), "the impl states FACTS: {ts}");
    for name in DERIVED {
        assert!(
            !ts.contains(&format!("const {name} :")),
            "the generated impl restates {name}, which CanonicalParams derives from FACTS: {ts}"
        );
    }
}

#[test]
fn canonical_params_at_tp_eq_1_is_identity() {
    // Llama-2-7B-ish numbers: 32 q heads, 32 kv heads,
    // head_dim=128, intermediate=11008.
    let m = shard_test_model(32, 32, 128, 11008);
    let facts = fill_canonical_params(
        &m,
        1,
        None,
        None,
        &every_layer(&m),
        None,
        crate::target::KvStore::Dense,
    )
    .0;
    // Q size = 32 * 128 = 4096; KV size = 32 * 128 = 4096.
    assert!(
        raw::num_q_heads(facts) == 32,
        "tp=1 must keep NUM_Q_HEADS = 32; got {}",
        raw::num_q_heads(facts)
    );
    assert!(
        raw::num_kv_heads(facts) == 32,
        "tp=1 must keep NUM_KV_HEADS = 32; got {}",
        raw::num_kv_heads(facts)
    );
    assert!(
        raw::intermediate_size(facts) == 11008,
        "tp=1 must keep INTERMEDIATE_SIZE = 11008; got {}",
        raw::intermediate_size(facts)
    );
    assert!(
        raw::q_size(facts) == 4096,
        "tp=1 must keep Q_SIZE = 4096; got {}",
        raw::q_size(facts)
    );
}

/// `emit_canonical_params_impl` at `tp_world_size = 2` shards
/// every column-parallel dim by 2. The kernel-launch sizes that
/// flow through `<W as CanonicalParams>::…` constants in the
/// emitted `Instruction::eval` body MUST be the per-rank values
/// — nothing else in the compiled body is tp-aware.
#[test]
fn canonical_params_at_tp_eq_2_shards_column_parallel_dims() {
    let m = shard_test_model(32, 32, 128, 11008);
    let facts = fill_canonical_params(
        &m,
        2,
        None,
        None,
        &every_layer(&m),
        None,
        crate::target::KvStore::Dense,
    )
    .0;
    assert!(
        raw::num_q_heads(facts) == 16,
        "tp=2 must shard NUM_Q_HEADS to 16; got {}",
        raw::num_q_heads(facts)
    );
    assert!(
        raw::num_kv_heads(facts) == 16,
        "tp=2 must shard NUM_KV_HEADS to 16; got {}",
        raw::num_kv_heads(facts)
    );
    assert!(
        raw::intermediate_size(facts) == 5504,
        "tp=2 must shard INTERMEDIATE_SIZE to 5504; got {}",
        raw::intermediate_size(facts)
    );
    // Q_SIZE = (32/2) * 128 = 2048
    assert!(
        raw::q_size(facts) == 2048,
        "tp=2 must compute Q_SIZE from sharded heads to 2048; got {}",
        raw::q_size(facts)
    );
    assert!(
        raw::kv_size(facts) == 2048,
        "tp=2 must compute KV_SIZE from sharded heads to 2048; got {}",
        raw::kv_size(facts)
    );
    // HEAD_DIM is per-head and never sharded.
    assert!(
        raw::head_dim(facts) == 128,
        "tp=2 must keep HEAD_DIM = 128; got {}",
        raw::head_dim(facts)
    );
}

/// `emit_canonical_params_impl` at `tp_world_size = 8` shards
/// every column-parallel dim by 8. Pins the floor-divide
/// behavior on a value that's the upper bound of the compile-
/// time set — the compile() outer-loop fanout in task #7 stops
/// at tp=8 by default, so this is the largest case that ever
/// reaches emit.
#[test]
fn canonical_params_at_tp_eq_8_shards_column_parallel_dims() {
    // Llama-3-8B-ish numbers: 32 q heads, 8 kv heads,
    // head_dim=128, intermediate=14336.
    let m = shard_test_model(32, 8, 128, 14336);
    let facts = fill_canonical_params(
        &m,
        8,
        None,
        None,
        &every_layer(&m),
        None,
        crate::target::KvStore::Dense,
    )
    .0;
    // 32 / 8 = 4
    assert!(
        raw::num_q_heads(facts) == 4,
        "tp=8 must shard NUM_Q_HEADS to 4; got {}",
        raw::num_q_heads(facts)
    );
    // 8 / 8 = 1
    assert!(
        raw::num_kv_heads(facts) == 1,
        "tp=8 must shard NUM_KV_HEADS to 1; got {}",
        raw::num_kv_heads(facts)
    );
    // 14336 / 8 = 1792
    assert!(
        raw::intermediate_size(facts) == 1792,
        "tp=8 must shard INTERMEDIATE_SIZE to 1792; got {}",
        raw::intermediate_size(facts)
    );
}

#[test]
fn accessor_methods_compress_layered_fields_to_slice_index() {
    // Three layers' worth of `input_layernorm_<n>` fields collapse
    // into ONE `pub fn input_layernorm(&self, layer: u32) ->
    // &RmsNorm` whose body is a single slice index — no per-layer
    // arms, no 40-arm match. This is the load-bearing invariant
    // for the impl Weights compression: 40 arms × 5+ accessors
    // worth of Rust tokens disappear.
    let ty: TokenStream = quote! { crate::__gpu::layers::RmsNorm };
    let accessors = (0u64..3)
        .map(|n| WeightAccessor {
            name: format_ident!("input_layernorm_{}", n),
            rust_type: ty.clone(),
            kind: crate::weight_vocab::WeightKind::RmsNorm,
            source_weights: vec![(crate::classified::WeightId(0), Some(UnrollIndex(n)))],
        })
        .collect::<Vec<_>>();
    let ts = emit_weights_accessor_methods(&accessors, &ModelDims::default()).to_string();
    assert!(ts.contains("impl Weights"));
    assert!(ts.contains("fn input_layernorm"));
    assert!(ts.contains("layer : u32"));
    // Single slice index — no match arm bloat. The body is
    // `unsafe { self.input_layernorm.get_unchecked(layer as usize) }`.
    assert!(ts.contains("self . input_layernorm . get_unchecked"));
    assert!(ts.contains("layer as usize"));
    // No 40-arm match anymore — the per-layer arms are gone.
    assert!(!ts.contains("match layer"));
    // No per-layer field references — the data lives in a single
    // `Vec<T>` field with the base name.
    assert!(!ts.contains("input_layernorm_0"));
    assert!(!ts.contains("input_layernorm_1"));
    assert!(!ts.contains("input_layernorm_2"));
    // No format-args bloat.
    assert!(!ts.contains("out of range"));
    assert!(!ts.contains("panic"));
}

#[test]
fn accessor_methods_emit_unit_arm_for_unlayered_fields() {
    // `embed_tokens` has no trailing layer index; the method
    // ignores its layer arg and returns the field directly. Same
    // shape as before the Vec compression — unindexed accessors
    // never had a match.
    let accessors = vec![WeightAccessor {
        name: format_ident!("embed_tokens"),
        rust_type: quote! { crate::__gpu::layers::Embedding },
        kind: crate::weight_vocab::WeightKind::Embedding,
        source_weights: vec![],
    }];
    let ts = emit_weights_accessor_methods(&accessors, &ModelDims::default()).to_string();
    assert!(ts.contains("fn embed_tokens"));
    // Unindexed accessor's layer arg is `_: u32` — the underscore
    // prefix on `_layer` was unnecessary chars, dropped along
    // with per-method `#[cfg]` / `#[inline]` / `#[allow]` attrs.
    assert!(ts.contains("_ : u32"));
    assert!(ts.contains("& self . embed_tokens"));
    // No `match` block for non-layered accessors — the body is
    // a direct field reference, branchless. No slice index either.
    assert!(!ts.contains("match layer"));
    assert!(!ts.contains("get_unchecked"));
}

#[test]
#[should_panic(expected = "mixes layered and non-layered")]
fn accessor_methods_panic_on_mixed_layered_and_unlayered() {
    // Pathological: an accessor base with both an indexed and
    // an un-indexed field. Codegen must refuse — there's no
    // sensible single method body for the mix, and silently
    // picking one would mask a solver / Impl bug.
    let ty: TokenStream = quote! { crate::__gpu::layers::RmsNorm };
    let accessors = vec![
        WeightAccessor {
            name: format_ident!("norm"),
            rust_type: ty.clone(),
            kind: crate::weight_vocab::WeightKind::RmsNorm,
            source_weights: vec![],
        },
        WeightAccessor {
            name: format_ident!("norm_0"),
            rust_type: ty.clone(),
            kind: crate::weight_vocab::WeightKind::RmsNorm,
            source_weights: vec![(crate::classified::WeightId(0), Some(UnrollIndex(0)))],
        },
    ];
    let _ = emit_weights_accessor_methods(&accessors, &ModelDims::default());
}

#[test]
#[should_panic(expected = "mismatched types")]
fn accessor_methods_panic_on_type_disagreement_within_a_base() {
    // Two layers under the same base claim different `rust_type`s
    // — codegen invariant violation, not a recoverable case.
    let accessors = vec![
        WeightAccessor {
            name: format_ident!("input_layernorm_0"),
            rust_type: quote! { crate::__gpu::layers::RmsNorm },
            kind: crate::weight_vocab::WeightKind::RmsNorm,
            source_weights: vec![(crate::classified::WeightId(0), Some(UnrollIndex(0)))],
        },
        WeightAccessor {
            name: format_ident!("input_layernorm_1"),
            rust_type: quote! { crate::__gpu::layers::LinearLayer },
            kind: crate::weight_vocab::WeightKind::Linear,
            source_weights: vec![(crate::classified::WeightId(0), Some(UnrollIndex(1)))],
        },
    ];
    let _ = emit_weights_accessor_methods(&accessors, &ModelDims::default());
}

#[test]
fn accessor_methods_empty_input_yields_empty_tokens() {
    // No accessors → no impl block. (Empty `impl Weights {}`
    // would be valid Rust but pointless; the codegen elides it.)
    let ts = emit_weights_accessor_methods(&[], &ModelDims::default()).to_string();
    assert!(ts.is_empty());
}

// ── group_accessors_by_base / Vec compression invariants ────────

fn ln_acc(layer: Option<u64>) -> WeightAccessor {
    let name = match layer {
        Some(n) => format_ident!("input_layernorm_{}", n),
        None => format_ident!("input_layernorm"),
    };
    WeightAccessor {
        name,
        rust_type: quote! { crate::__gpu::layers::RmsNorm },
        kind: crate::weight_vocab::WeightKind::RmsNorm,
        // The layer rides the source weight, as `accessor_base_layer`
        // reads it in production.
        source_weights: vec![(crate::classified::WeightId(0), layer.map(UnrollIndex))],
    }
}

#[test]
fn group_accessors_layered_collapses_to_one_group() {
    let accs: Vec<_> = (0u64..4).map(|n| ln_acc(Some(n))).collect();
    let groups = group_accessors_by_base(&accs);
    assert_eq!(groups.len(), 1, "all 4 layers share one base group");
    let g = &groups[0];
    assert_eq!(g.base, "input_layernorm");
    assert!(
        matches!(g.kind, AccessorGroupKind::LayeredContiguous),
        "all entries are indexed and start at layer 0 → LayeredContiguous"
    );
    assert_eq!(g.entries.len(), 4);
    for (i, (layer_opt, _acc)) in g.entries.iter().enumerate() {
        assert_eq!(
            *layer_opt,
            Some(UnrollIndex(i as u64)),
            "contiguous layers 0..N"
        );
    }
}

#[test]
fn group_accessors_unindexed_is_one_entry_with_none() {
    let accs = vec![WeightAccessor {
        name: format_ident!("embed_tokens"),
        rust_type: quote! { crate::__gpu::layers::Embedding },
        kind: crate::weight_vocab::WeightKind::Embedding,
        source_weights: vec![],
    }];
    let groups = group_accessors_by_base(&accs);
    assert_eq!(groups.len(), 1);
    let g = &groups[0];
    assert_eq!(g.base, "embed_tokens");
    assert!(matches!(g.kind, AccessorGroupKind::Unindexed));
    assert_eq!(g.entries.len(), 1);
    assert_eq!(g.entries[0].0, None);
}

#[test]
fn group_accessors_orders_groups_alphabetically() {
    // Order matters: a tied `lm_head` references `embed_tokens`,
    // so `embed_tokens`'s let-binding must precede `lm_head`'s in
    // the load body. Alphabetical ordering preserves that without
    // a special sort.
    let accs = vec![
        WeightAccessor {
            name: format_ident!("lm_head"),
            rust_type: quote! { crate::__gpu::layers::LinearLayer },
            kind: crate::weight_vocab::WeightKind::Linear,
            source_weights: vec![],
        },
        WeightAccessor {
            name: format_ident!("embed_tokens"),
            rust_type: quote! { crate::__gpu::layers::Embedding },
            kind: crate::weight_vocab::WeightKind::Embedding,
            source_weights: vec![],
        },
        ln_acc(Some(0)),
        ln_acc(Some(1)),
    ];
    let groups = group_accessors_by_base(&accs);
    let bases: Vec<_> = groups.iter().map(|g| g.base.as_str()).collect();
    assert_eq!(bases, vec!["embed_tokens", "input_layernorm", "lm_head"]);
}

#[test]
#[should_panic(expected = "mixes layered and non-layered")]
fn group_accessors_panics_on_mixed_layered_unindexed() {
    let accs = vec![ln_acc(None), ln_acc(Some(0))];
    let _ = group_accessors_by_base(&accs);
}

#[test]
#[should_panic(expected = "mismatched types")]
fn group_accessors_panics_on_type_disagreement() {
    let accs = vec![
        WeightAccessor {
            name: format_ident!("input_layernorm_0"),
            rust_type: quote! { crate::__gpu::layers::RmsNorm },
            kind: crate::weight_vocab::WeightKind::RmsNorm,
            source_weights: vec![(crate::classified::WeightId(0), Some(UnrollIndex(0)))],
        },
        WeightAccessor {
            name: format_ident!("input_layernorm_1"),
            rust_type: quote! { crate::__gpu::layers::LinearLayer },
            kind: crate::weight_vocab::WeightKind::Linear,
            source_weights: vec![(crate::classified::WeightId(0), Some(UnrollIndex(1)))],
        },
    ];
    let _ = group_accessors_by_base(&accs);
}

#[test]
fn group_accessors_sparse_layered_falls_back_to_per_layer_fields() {
    // Layered group with a gap (layers 0 and 2, missing 1) →
    // LayeredSparse, not a Vec. Real-world archs hit sparse
    // layouts (DeepSeek MoE on layers 1..N, future per-window-
    // size attention overrides), so codegen must accept them
    // and emit per-layer fields + match-arm accessors.
    let accs = vec![ln_acc(Some(0)), ln_acc(Some(2))];
    let groups = group_accessors_by_base(&accs);
    assert_eq!(groups.len(), 1);
    let g = &groups[0];
    assert!(matches!(g.kind, AccessorGroupKind::LayeredSparse));
    // Entries preserve the layer indices the group originally
    // had — no padding/None at the gap.
    assert_eq!(
        g.entries.iter().map(|(l, _)| *l).collect::<Vec<_>>(),
        vec![Some(UnrollIndex(0)), Some(UnrollIndex(2))]
    );
}

#[test]
fn group_accessors_layered_starting_above_zero_is_sparse() {
    // DeepSeek-V2's `moe` accessor: layer 0 is dense FFN, layers
    // 1..N are MoE — `moe` only exists for 1..N. The Vec-compressed
    // path would be off-by-one (Vec[layer as usize] reads layer
    // L from index L instead of L-1), so non-zero-starting groups
    // also take the sparse fallback.
    let accs = vec![ln_acc(Some(1)), ln_acc(Some(2))];
    let groups = group_accessors_by_base(&accs);
    assert_eq!(groups.len(), 1);
    let g = &groups[0];
    assert!(matches!(g.kind, AccessorGroupKind::LayeredSparse));
}

#[test]
fn accessor_methods_emit_match_for_sparse_layered_groups() {
    // The sparse path emits per-layer fields and a match-arm
    // accessor that's identical in shape to the legacy
    // pre-Vec-compression emit. Codegen-issued static rows only
    // pass layers that exist, so the catch-all is
    // `unreachable_unchecked`.
    let accs = vec![
        WeightAccessor {
            name: format_ident!("moe_1"),
            rust_type: quote! { crate::__gpu::layers_moe::DeepSeekV2MoELayer },
            kind: crate::weight_vocab::WeightKind::DeepSeekMoe,
            source_weights: vec![(crate::classified::WeightId(0), Some(UnrollIndex(1)))],
        },
        WeightAccessor {
            name: format_ident!("moe_2"),
            rust_type: quote! { crate::__gpu::layers_moe::DeepSeekV2MoELayer },
            kind: crate::weight_vocab::WeightKind::DeepSeekMoe,
            source_weights: vec![(crate::classified::WeightId(0), Some(UnrollIndex(2)))],
        },
    ];
    // No typed dims: a DeepSeek MoE bundle is no handle kind, so its accessor returns the
    // bare layer.
    let ts = emit_weights_accessor_methods(&accs, &ModelDims::default()).to_string();
    assert!(ts.contains("fn moe"));
    assert!(ts.contains("match layer"));
    // `Literal::u32_unsuffixed` emits the bare integer; the
    // arm body resolves to it via the inferred match-arm type.
    assert!(ts.contains("1 => & self . moe_1"));
    assert!(ts.contains("2 => & self . moe_2"));
    assert!(ts.contains("unreachable_unchecked"));
    // Sparse groups don't take the Vec path.
    assert!(!ts.contains("get_unchecked"));
}

// ── Vec compression: layered prefix templating ──────────────────

#[test]
fn layer_template_replaces_layers_dot_zero_with_runtime_format() {
    let ts = layer_templated_prefix_expr("model.layers.0.input_layernorm", None, None).to_string();
    // Routes through the `layer_weight_path` helper so the
    // emitted load_with body has one fn-call per accessor per
    // layer instead of the 5-line `format!()` macro expansion.
    assert!(
        ts.contains("layer_weight_path"),
        "expected layer_weight_path call, got: {ts}"
    );
    assert!(
        ts.contains("\"input_layernorm\""),
        "expected suffix string literal, got: {ts}"
    );
}

#[test]
#[should_panic(expected = "doesn't start with `model.layers.0`")]
fn layer_template_rejects_unindexed_prefix() {
    // `lm_head` and `model.embed_tokens` are unindexed prefixes;
    // they must never reach the layered template helper. A panic
    // here surfaces a `default_required_weights` bug instead of
    // silently emitting a malformed Vec build.
    let _ = layer_templated_prefix_expr("model.embed_tokens", None, None);
}

#[test]
fn emit_layered_load_body_uses_layer_template_for_rmsnorm() {
    let plan = FieldLoad::RmsNorm("model.layers.0.input_layernorm".to_string(), 1e-5);
    let ts = emit_layered_load_body(&plan, 32, 1, None, "model.layers", None, false).to_string();
    // Delegates to the load_layered_rms_norm helper in
    // scratchy-forward-compiler. The closure / collect / Vec annotation
    // the loop used to emit per accessor are now owned by the
    // helper — call sites collapse to one line.
    assert!(
        ts.contains("load_layered_rms_norm"),
        "expected helper call, got: {ts}"
    );
    // Threads (gw, n_layers, suffix, eps) — the suffix is the
    // post-`model.layers.0.` tail, n_layers is the count.
    assert!(ts.contains("\"input_layernorm\""));
    assert!(ts.contains("32"));
    // and bakes the static eps literal.
    assert!(ts.contains("0.00001"));
    // No closure / collect machinery on the call site.
    assert!(!ts.contains(". collect"));
    assert!(!ts.contains("| layer :"));
}

#[test]
fn emit_layered_load_body_binds_locals_for_concat_prefixes() {
    // The `_concat` helpers take `&[&str]` of suffixes; the
    // emitter strips each `model.layers.0.` prefix down to the
    // tail and bakes them as a static `&[…]`. The per-iteration
    // String binds + as_str refs the previous shape needed are
    // now owned by `load_layered_linear_dense_concat`.
    let plan = FieldLoad::LinearConcat(vec![
        "model.layers.0.self_attn.q_proj".to_string(),
        "model.layers.0.self_attn.k_proj".to_string(),
        "model.layers.0.self_attn.v_proj".to_string(),
    ]);
    let ts = emit_layered_load_body(&plan, 32, 1, None, "model.layers", None, false).to_string();
    assert!(
        ts.contains("load_layered_linear_dense_concat"),
        "expected helper call, got: {ts}"
    );
    assert!(ts.contains("\"self_attn.q_proj\""));
    assert!(ts.contains("\"self_attn.k_proj\""));
    assert!(ts.contains("\"self_attn.v_proj\""));
    // No per-iteration String bind / .as_str() / closure tokens.
    assert!(!ts.contains("__p_0"));
    assert!(!ts.contains(". as_str ()"));
    assert!(!ts.contains("| layer :"));
}

/// At `tp_world_size = 1` every emitted load call must be
/// byte-identical to the pre-task-#5 build — the existing tests
/// above pin one direction (helper presence + suffix bake), this
/// one pins the negative: the `_sharded` variant must NOT appear.
/// Defends against a future regression that drops the `tp == 1`
/// short-circuit and silently routes the dense build through
/// `_sharded` with `world = 1`.
#[test]
fn emit_layered_load_body_at_tp_eq_1_emits_no_sharded_call() {
    let plans: &[FieldLoad] = &[
        FieldLoad::LinearDense("model.layers.0.self_attn.q_proj".to_string()),
        FieldLoad::LinearDense("model.layers.0.self_attn.o_proj".to_string()),
        FieldLoad::LinearDense("model.layers.0.input_layernorm".to_string()),
        FieldLoad::LinearConcat(vec![
            "model.layers.0.self_attn.q_proj".to_string(),
            "model.layers.0.self_attn.k_proj".to_string(),
            "model.layers.0.self_attn.v_proj".to_string(),
        ]),
        FieldLoad::Embedding("model.layers.0.embed_tokens".to_string()),
    ];
    for plan in plans {
        let ts = emit_layered_load_body(plan, 32, 1, None, "model.layers", None, false).to_string();
        assert!(
            !ts.contains("_sharded"),
            "tp=1 must never emit a `_sharded` helper call (got: {ts})",
        );
        assert!(
            !ts.contains("tp_rank"),
            "tp=1 must not reference `tp_rank` (got: {ts})",
        );
    }
}

/// At tp>1, layered `LinearDense` accessors route to the sharded
/// helper with the right `dim` baked in: column-parallel
/// (q/k/v/gate/up) → `dim = 0`; row-parallel (o/down) → `dim = 1`.
/// The shard kind comes from the prefix's last segment via
/// `tp_lowering::shard_kind_for_dotted_prefix`. A regression that
/// flipped the dim or routed q_proj as row-parallel would mismatch
/// the FUF's sharded `<W>::*` constants → kernel shape error at
/// the first per-rank gemm; this test catches that at codegen time.
#[test]
fn emit_layered_load_body_at_tp_gt_1_dispatches_by_shard_kind() {
    // Column-parallel (ShardDim0): q_proj. Expect `dim = 0` lit.
    let q = FieldLoad::LinearDense("model.layers.0.self_attn.q_proj".to_string());
    let ts = emit_layered_load_body(&q, 32, 2, None, "model.layers", None, false).to_string();
    assert!(
        ts.contains("load_layered_linear_dense_sharded"),
        "tp=2 q_proj must route to sharded helper (got: {ts})",
    );
    assert!(
        ts.contains("0usize"),
        "q_proj must be dim=0 column-parallel (got: {ts})",
    );
    assert!(ts.contains("tp_rank"));

    // Row-parallel (ShardDim1): o_proj. Expect `dim = 1` lit.
    let o = FieldLoad::LinearDense("model.layers.0.self_attn.o_proj".to_string());
    let ts = emit_layered_load_body(&o, 32, 2, None, "model.layers", None, false).to_string();
    assert!(
        ts.contains("load_layered_linear_dense_sharded"),
        "tp=2 o_proj must route to sharded helper (got: {ts})",
    );
    assert!(
        ts.contains("1usize"),
        "o_proj must be dim=1 row-parallel (got: {ts})",
    );

    // Replicate (norm, etc.): NO sharded helper, even at tp>1.
    let n = FieldLoad::LinearDense("model.layers.0.input_layernorm".to_string());
    let ts = emit_layered_load_body(&n, 32, 2, None, "model.layers", None, false).to_string();
    assert!(
        !ts.contains("_sharded"),
        "Replicate path must not route to sharded helper at tp>1 (got: {ts})",
    );

    // Concat (always column-parallel). A target that loads concats packed, which has no
    // tensor-parallel load, routes every concat to the stream-free `_concat_packed`, whatever
    // the world; any other routes a sharded world to `_concat_sharded`, which bakes the
    // `world` literal but no `dim` arg (concat-sharded is always dim=0 internally).
    let c = FieldLoad::LinearConcat(vec![
        "model.layers.0.mlp.gate_proj".to_string(),
        "model.layers.0.mlp.up_proj".to_string(),
    ]);
    let packed = emit_layered_load_body(&c, 32, 4, None, "model.layers", None, true).to_string();
    assert!(
        packed.contains("load_layered_linear_dense_concat_packed") && !packed.contains("_sharded"),
        "a packed-concat target routes a tp=4 gate_up concat to concat_packed (got: {packed})",
    );
    let ts = emit_layered_load_body(&c, 32, 4, None, "model.layers", None, false).to_string();
    assert!(
        ts.contains("load_layered_linear_dense_concat_sharded"),
        "tp=4 gate_up concat must route to concat_sharded (got: {ts})",
    );
    // The macro bakes `tp_world_size` as an unsuffixed integer
    // literal cast to `usize` (e.g. `4 as usize`). Asserting on
    // the bare `4 as usize` token sequence — the unsuffixed form
    // is `proc_macro2::Literal::u8_unsuffixed`'s contract.
    assert!(
        ts.contains("4 as usize"),
        "expected `4 as usize` for baked tp_world_size literal (got: {ts})",
    );
}

/// ⭐ THE FLOAT8 STORE'S RULE, ON THE CHECKED-IN CONFIGS — a float8 store of 128-element sticks
/// (spyre's) gives granite-3.1-8b-instruct (head_dim 128) a float8 cache and
/// granite-3.1-2b-instruct (head_dim 64) a dense one; a dense store gives both dense; metal's
/// int8 store gives the 8b int8 as before.
#[test]
fn a_float8_store_takes_whole_stick_heads_and_leaves_the_rest_dense() {
    let configs = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/arch/configs/granite");
    let codec = |stem: &str, store: crate::target::KvStore| {
        let path = configs.join(format!("{stem}.json"));
        let model = crate::config::load_file_declared(&path)
            .unwrap_or_else(|e| panic!("{stem} loads: {e:?}"));
        fill_canonical_params(&model, 1, None, None, &every_layer(&model), None, store)
            .0
            .kv_codec()
    };
    let fp8 = crate::target::KvStore::Fp8E4m3(scratchy_ir::Fp8Heads::new(
        std::num::NonZeroU32::new(128).expect("a stick holds elements"),
    ));
    let int8 = crate::target::KvStore::Int8(scratchy_ir::CodedHeads::new(64, 512));
    assert_eq!(
        codec("granite-3.1-8b-instruct", fp8),
        scratchy_ir::KvCodec::Fp8E4m3(scratchy_ir::KvCacheScales::Unscaled)
    );
    assert_eq!(
        codec("granite-3.1-2b-instruct", fp8),
        scratchy_ir::KvCodec::Dense
    );
    assert_eq!(
        codec("granite-3.1-8b-instruct", crate::target::KvStore::Dense),
        scratchy_ir::KvCodec::Dense
    );
    assert_eq!(
        codec("granite-3.1-8b-instruct", int8),
        scratchy_ir::KvCodec::Int8
    );
}

/// A config that states a `kv_cache_scheme` keeps a dense cache: its scales live only in the
/// checkpoint's tensors. One that states none stores K and V unscaled.
#[test]
fn a_stated_kv_cache_scheme_keeps_the_cache_dense() {
    use crate::quantization::KvCacheScheme;
    assert_eq!(
        kv_cache_scales(Some(KvCacheScheme::Stated)),
        Err(scratchy_ir::DenseReason::StatedKvScales)
    );
    assert_eq!(
        kv_cache_scales(Some(KvCacheScheme::Absent)),
        Ok(scratchy_forward_compiler::KvCacheScales::Unscaled)
    );
    assert_eq!(
        kv_cache_scales(None),
        Ok(scratchy_forward_compiler::KvCacheScales::Unscaled)
    );
}
