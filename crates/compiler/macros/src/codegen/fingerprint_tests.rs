// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::fixtures::{arch_configs, config_of, dsl_of, fuf_of, fuf_of_ast, variant_of};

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
                let prefix = safetensors_prefix(program.weight_naming(), &model.arch, *id, *index);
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

/// An fp8 checkpoint's expert banks (Qwen3.6's `moe_block`, Gemma 4's SwitchGLU) lower as
/// fp8 expert matmuls, each binding its scale as operand 3, for a target that realizes them
/// (`DenseExperts::Lower`); read as dense, their e4m3 bytes would be taken for bf16. A target
/// passing `Refuse` (Metal, Spyre) keeps the path it had: the Qwen bank refused, the Gemma one
/// the affine fallback.
#[test]
fn an_fp8_expert_bank_lowers_as_fp8_only_where_its_target_realizes_it() {
    use crate::to_wavefront::{DenseExperts, KvPool, PrefixCapacity, lower_decode_to_wavefront};
    use scratchy_subtile::lower::ExpertWeight;
    use scratchy_subtile::subtile_ir::SubOp;
    let prefix = KvPool::at_context(PrefixCapacity::new(
        std::num::NonZeroU32::new(8192).unwrap(),
    ));
    for (arch, stem) in [
        ("qwen3-5-moe", "qwen3.6-35b-a3b"),
        ("gemma4-moe", "gemma-4-26b-a4b-it"),
    ] {
        let model = variant_of(arch, stem, "fp8-dynamic-per-channel")
            .unwrap_or_else(|| panic!("{stem}: the declared fp8 preset was refused"));
        let ast = crate::draft_capture::insert(&dsl_of(arch));
        let (_, fuf, inferred) = crate::fixtures::inferred_fuf_of_ast(arch, &model, &ast);
        let lower = |experts| {
            let wp = crate::workload::WorkloadPoint {
                num_tokens: 1,
                sk_bucket: 256,
            };
            let bounds = bounds_for_wp(&model, wp, 1);
            // #1093: the bridge takes the config params and the typed facts together.
            let facts = fill_canonical_params(
                &model,
                1,
                None,
                None,
                &KvCacheLayers::of(&fuf),
                None,
                crate::target::KvStore::Dense,
            )
            .0;
            let bridge = crate::to_wavefront::BridgeModel {
                params: &model,
                facts: &facts,
            };
            lower_decode_to_wavefront(&fuf, &inferred, &bounds, &bridge, prefix, 1, experts)
        };
        let lowered = lower(DenseExperts::Lower).expect("the fp8 model lowers");
        let banks: Vec<_> = (lowered.input.ops.iter())
            .filter_map(|o| match o.op {
                SubOp::ExpertMatmul { weight, .. } => Some((weight, o.inputs.len())),
                _ => None,
            })
            .collect();
        assert!(!banks.is_empty(), "{stem}: no expert matmul");
        for bank in banks {
            assert_eq!(bank, (ExpertWeight::Fp8Dynamic, 4), "{stem}");
        }
        let refused = lower(DenseExperts::Refuse);
        let kept = (refused.iter().flat_map(|l| &l.input.ops)).all(|o| {
            !matches!(
                o.op,
                SubOp::ExpertMatmul {
                    weight: ExpertWeight::Fp8Dynamic | ExpertWeight::Dense,
                    ..
                }
            )
        });
        assert!(kept, "{stem}: an fp8 expert matmul under Refuse");
        assert_eq!(
            refused.is_err(),
            arch == "qwen3-5-moe",
            "{stem}: Refuse's path"
        );
    }
}

/// A shim's `load` delegates to its canonical's body — the affine
/// bit-widths are baked into THAT body, and the shim's own accessor
/// set is empty (a shim lowers no tape). So a rowless shim
/// must inherit its canonical's rows or its fingerprint gate is
/// vacuous and it selects any affine-compatible checkpoint (the
/// gpt-oss b2/b3-attn4 collision: the b2 shim passed selection and
/// its delegated bits-2 load died in the element-count assert).
/// Own rows win when present; canonicals never inherit.
#[test]
fn a_rowless_shim_inherits_its_canonicals_affine_rows() {
    let canonical_rows = vec![
        (
            "model.layers.*.mlp.experts.gate_proj.weight".to_string(),
            2,
            64,
        ),
        ("model.layers.*.mlp.router".to_string(), 8, 64),
    ];
    let empty: Vec<(String, u32, u32)> = Vec::new();
    let canonical_mod = Ident::new("canonical_mod", proc_macro2::Span::call_site());
    let shim = WeightsEmitMode::Shim {
        canonical: &canonical_mod,
    };

    // Rowless shim → the canonical's rows.
    assert_eq!(
        effective_fingerprint_rows(&shim, &empty, Some(&canonical_rows)),
        canonical_rows.as_slice()
    );
    // Shim with its own rows keeps them.
    let own = vec![("model.layers.*.mlp.router".to_string(), 2, 64)];
    assert_eq!(
        effective_fingerprint_rows(&shim, &own, Some(&canonical_rows)),
        own.as_slice()
    );
    // A canonical never inherits.
    assert_eq!(
        effective_fingerprint_rows(&WeightsEmitMode::Canonical, &empty, Some(&canonical_rows)),
        empty.as_slice()
    );
}

/// Non-MLA arches (Llama / Qwen / etc.) keep the historical
/// `q_proj` leaf — the fp_leaf selection is purely opt-in for
/// archs whose manifest declares `q_a_proj`. (The MLA and flat-Q
/// MLA variants of this pin left with their deepseek-v3 configs,
/// #721.)
#[test]
fn fp8_block_disambiguation_uses_q_proj_for_non_mla_archs() {
    let dir = arch_configs("qwen3");
    let configs = crate::config::load_dir(
        &dir,
        &Default::default(),
        &crate::config::Scope::all(),
        &crate::target::Shared,
    )
    .expect("load qwen3 configs");
    let manifest =
        crate::weights_manifest::load_or_empty(&dir).expect("load qwen3 weights manifest");
    let model = configs
        .iter()
        .find(|c| {
            matches!(
                c.quantization.as_ref().map(|qc| &qc.method),
                Some(crate::quantization::QuantMethod::Fp8 {
                    block_size: Some(_),
                    ..
                })
            )
        })
        .expect("at least one Qwen3 FP8-block variant");
    let ts = emit_fingerprint_check(model, &manifest, 1, &[], None).to_string();
    assert!(
        ts.contains("q_proj.weight_scale_inv"),
        "non-MLA FP8-block fingerprint should still use q_proj, got:\n{ts}",
    );
}

/// The `rope_theta` literal a variant's fingerprint gates on, if any.
/// Parsed back out of the emitted token stream so the assertion is about
/// what the generated code will actually compare, not about our intent.
fn emitted_rope_theta(model: &crate::config::ModelParams, arch: &str) -> Option<f64> {
    let manifest =
        crate::weights_manifest::load_or_empty(&arch_configs(arch)).expect("load weights manifest");
    let ts = emit_fingerprint_check(model, &manifest, 1, &[], None).to_string();
    // `quote`'s stringification spaces tokens out: `theta - 100000.0`.
    let tail = ts.split("theta - ").nth(1)?;
    let lit: String = tail
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == 'e')
        .collect();
    Some(lit.parse().expect("emitted theta literal parses"))
}

/// ⛔ THE REGRESSION THIS GATE EXISTS FOR. `granite-3.0-2b-instruct` and
/// `granite-3.1-2b-instruct` are byte-identical on every other fingerprint
/// axis — same hidden/layers/vocab/heads/kv-heads, same (absent) quant
/// config, and neither declares `rope_scaling`, so the type and hash checks
/// cannot see them apart. They differ ONLY in `rope_theta` (10⁴ vs 5×10⁶),
/// which is baked as a literal into each one's `RotaryCache`. Before the
/// theta gate, a build carrying both — `model/granite`, or `model/all`,
/// which is CI's scope — served whichever `inventory` registered first, and
/// a mismatch is silent: shapes agree, the load succeeds, and the model
/// emits fluent-looking token soup.
#[test]
fn granite_3_0_and_3_1_are_separated_by_the_rope_theta_gate() {
    let v30 = config_of("granite", "granite-3.0-2b-instruct");
    let v31 = config_of("granite", "granite-3.1-2b-instruct");

    // The premise: they really are indistinguishable without theta.
    for key in [
        "hidden_size",
        "num_hidden_layers",
        "vocab_size",
        "num_attention_heads",
        "num_key_value_heads",
    ] {
        assert_eq!(
            v30.bounds.get(key),
            v31.bounds.get(key),
            "premise broken: granite 3.0 and 3.1 2b-instruct differ in {key}, so this test \
             is no longer exercising the collision the theta gate was added for",
        );
    }
    assert!(
        v30.rope_scaling.is_none() && v31.rope_scaling.is_none(),
        "premise broken: one of these declares rope_scaling, so the pre-existing \
         rope_scaling checks would already separate them",
    );

    let t30 = emitted_rope_theta(&v30, "granite").expect("granite 3.0 must gate on rope_theta");
    let t31 = emitted_rope_theta(&v31, "granite").expect("granite 3.1 must gate on rope_theta");
    assert_ne!(
        t30, t31,
        "granite 3.0 and 3.1 2b-instruct must gate on DIFFERENT rope_theta literals — \
         equal literals mean both variants accept the other's checkpoint and the \
         collision is back",
    );
}

/// Every checked-in config of an arch whose body reads a LOCAL rotary table states the local
/// class's base itself — the fact `TextGeometry::rope_local_for` takes, never defaulted to the
/// global θ. A config that stopped stating it would be a build error; this names it first.
#[test]
fn every_local_rotary_config_states_its_local_base() {
    for arch in [
        "gemma3",
        "gemma4",
        "gemma4-moe",
        "gemma4-assistant",
        "modernbert",
    ] {
        let dir = arch_configs(arch);
        let mut n = 0;
        for e in std::fs::read_dir(&dir).expect("arch configs") {
            let path = e.expect("entry").path();
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            if !name.ends_with(".json")
                || ["arch.json", "quantizations.json", "weights.json"].contains(&name)
                || name.ends_with(".overrides.json")
            {
                continue;
            }
            let stem = path.file_stem().unwrap().to_string_lossy().to_string();
            let Some(model) = crate::config::assert_load_or_refuse_by_name(
                &stem,
                crate::config::load_file_declared(&path),
            ) else {
                continue;
            };
            assert!(
                model.text.rope_local.is_some(),
                "{arch}/{stem}: no local rotary base stated"
            );
            n += 1;
        }
        assert!(n > 0, "{arch}: no config checked");
    }
}

/// A config that omits `rope_theta` computes with its ARCH's default (llama: `LlamaConfig`'s
/// 10⁴, `configs/llama/arch.json`), and the gate compares against that value — the one the
/// model runs at — never against nothing.
#[test]
fn a_config_omitting_rope_theta_gates_on_its_arch_default() {
    let path = arch_configs("llama").join("llama-2-70b.json");
    let raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read")).expect("json");
    assert!(
        raw.get("rope_theta").is_none(),
        "premise broken: llama-2-70b now states a rope_theta, so it no longer exercises the \
         arch default — repoint this test at another config that omits it",
    );
    let model = config_of("llama", "llama-2-70b");
    assert_eq!(model.text.rope_theta.get(), 10_000.0);
    assert_eq!(emitted_rope_theta(&model, "llama"), Some(10_000.0));
}

/// `affine_role_bits` resolved against a variant's own config — the single
/// resolver the load calls and the fingerprint table both go through.
fn resolved_role_bits(model: &crate::config::ModelParams, role: &str) -> Option<u32> {
    let program = layout_test_program(&[]);
    crate::quantization::affine_role_bits(
        &program,
        &model.quantization.as_ref().expect("a quant variant").method,
        role,
        None,
    )
}

/// ⛔ THE REGRESSION THIS GATE EXISTS FOR (#202), at the layer that decides
/// it. The two in-tree qwen3-5-moe stems are byte-identical on every other
/// fingerprint axis — same hidden size, layer count, expert count, vocab, no
/// `rope_scaling` and no top-level `rope_theta` — and their real checkpoints
/// differ only in the router gates' width, which 3.6 declares through its
/// `.overrides.json`. If both resolve the same width, both variants claim
/// both checkpoints and the loser dequantizes with the wrong stride.
#[test]
fn the_two_qwen3_5_moe_stems_resolve_different_gate_widths() {
    let (Some(v3_5), Some(v3_6)) = (
        variant_of("qwen3-5-moe", "qwen3.5-35b-a3b", "mlx-affine-b4-g64-qembed"),
        variant_of("qwen3-5-moe", "qwen3.6-35b-a3b", "mlx-affine-b4-g64-qembed"),
    ) else {
        return;
    };

    // The premise: nothing else can tell them apart.
    for key in [
        "hidden_size",
        "num_hidden_layers",
        "vocab_size",
        "num_experts",
    ] {
        assert_eq!(
            v3_5.bounds.get(key),
            v3_6.bounds.get(key),
            "premise broken: the two stems now differ in {key}, so this test is no longer \
             exercising the collision the width gate was added for",
        );
    }

    for role in ["mlp.gate", "mlp.shared_expert_gate"] {
        assert_eq!(
            resolved_role_bits(&v3_5, role),
            Some(4),
            "3.5 is uniformly 4-bit; {role} must resolve to 4",
        );
        assert_eq!(
            resolved_role_bits(&v3_6, role),
            Some(8),
            "3.6 ships {role} at 8-bit — that is what its `.overrides.json` declares, and \
             what `affine_tensors_of` puts in the fingerprint table",
        );
    }
}

/// Gemma-4-MoE's router is 8-bit while the rest of the checkpoint is 4-bit.
/// That width must come from the arch's DECLARED override, so the loader and
/// the fingerprint read one value — it used to be hardcoded inside both
/// backends' `Gemma4RouterOps::load`, leaving the compiled bit map silently
/// disagreeing with the tensor the loader reads.
#[test]
fn the_gemma4_moe_router_width_comes_from_the_declared_override() {
    let Some(v) = variant_of("gemma4-moe", "gemma-4-26b-a4b-it", "mlx-affine-b4-g64") else {
        return;
    };
    assert_eq!(
        resolved_role_bits(&v, "router.proj"),
        Some(8),
        "router.proj must resolve to the 8 bits the checkpoint ships; without the declared \
         override it falls back to the 4-bit section default and the gate rejects \
         gemma-4-26b-a4b-it-4bit",
    );
    assert_eq!(
        resolved_role_bits(&v, "self_attn.q_proj"),
        Some(4),
        "the override must be scoped to the router, not widen the whole model",
    );
}

/// A drafter's capture is the compiler's (`draft_capture`), not an arch's, so every decoder
/// arch hosts one: a target with no drafter beside it unrolls to the tiles its DSL alone does,
/// and one whose drafter reads layer 1 captures that layer and no other.
#[test]
fn every_decoder_arch_hosts_a_drafter_capture() {
    use crate::config::LayerSet;
    use crate::draft_capture::DRAFT_CAPTURE_LAYERS;
    for (arch, stem) in [
        ("commandr", "c4ai-command-r-v01"),
        ("gemma2", "gemma2-27b"),
        ("gemma3", "gemma-3-12b-it"),
        ("gemma4", "gemma-4-12b-it"),
        ("gemma4-moe", "gemma-4-26b-a4b-it"),
        ("glm4-moe", "glm-4.5-air"),
        ("gpt-oss", "gpt-oss-20b"),
        ("granite", "granite-3.0-2b-base"),
        ("llama", "llama-3.2-1b"),
        ("mistral", "mistral-7b-instruct-v0.3"),
        ("mixtral", "mixtral-8x7b-instruct-v0.1"),
        ("nemotron-h", "nemotron-3-nano-30b-a3b"),
        ("nemotron-h-latent", "nemotron-3-super-120b-a12b"),
        ("phi3", "phi-3-5-mini-instruct"),
        ("qwen2", "qwen2.5-0.5b"),
        ("qwen2-moe", "slimed-qwen-3"),
        ("qwen3", "qwen3-0.6b"),
        ("qwen3-5", "qwen3.5-0.8b"),
        ("qwen3-5-moe", "qwen3.6-35b-a3b"),
        ("qwen3-moe", "qwen3-30b-a3b-instruct-2507"),
    ] {
        let path = arch_configs(arch).join(format!("{stem}.json"));
        let mut model = crate::config::load_file_declared(&path).expect("load");
        let (_, written) = fuf_of_ast(arch, &model, &dsl_of(arch));
        let (_, compiled) = fuf_of(arch, &model);
        assert_eq!(
            format!("{:?}", written.nodes),
            format!("{:?}", compiled.nodes),
            "{arch}: a target with no drafter must unroll as its DSL does",
        );
        let set = LayerSet::of([1]);
        model
            .layer_sets
            .insert(DRAFT_CAPTURE_LAYERS.to_string(), set);
        let (_, captured) = fuf_of(arch, &model);
        let captures = (captured.nodes.iter())
            .filter(|n| n.op == OpKind::CaptureHidden)
            .count();
        assert_eq!(
            captures, 1,
            "{arch}: a drafter reading layer 1 captures it alone"
        );
    }
}

/// The emitted body for one Nemotron-H variant, rows as given.
fn nemotron_fingerprint(
    arch: &str,
    model: &crate::config::ModelParams,
    rows: &[(String, u32, u32)],
) -> String {
    let manifest = crate::weights_manifest::load_or_empty(&arch_configs(arch)).expect("manifest");
    let (program, fuf) = fuf_of(arch, model);
    let probe = expert_input_probe(&program, &fuf, model);
    emit_fingerprint_check(model, &manifest, 1, rows, probe.as_ref()).to_string()
}

/// A recurrent hybrid holds KV in its attention layers only: its KV layers are exactly its
/// `attention_layers`, a proper subset the pool compacts to (`KV_CACHE_LAYERS`). Layers that
/// all hold KV are no subset.
#[test]
fn a_recurrent_hybrids_kv_layers_are_its_attention_layers() {
    let preset = "mlx-affine-b4-g64-qembed";
    for (arch, stem) in [
        ("nemotron-h", "nemotron-3-nano-30b-a3b"),
        ("nemotron-h-latent", "nemotron-3-super-120b-a12b"),
        ("nemotron-h", "nemotron-3-nano-30b-a3b-parity-tiny"),
        ("nemotron-h", "nemotron-3-nano-30b-a3b-mamba-parity-tiny"),
    ] {
        let Some(model) = variant_of(arch, stem, preset) else {
            continue;
        };
        let (_, fuf) = fuf_of(arch, &model);
        let kv = KvCacheLayers::of(&fuf);
        let attention: Vec<u32> = model.layer_sets["attention_layers"]
            .members()
            .iter()
            .map(|&l| l as u32)
            .collect();
        let layers = model.bounds["num_hidden_layers"] as usize;
        assert!(!attention.is_empty() && attention.len() < layers, "{stem}");
        assert_eq!(
            kv.proper_subset(layers),
            Some(attention.as_slice()),
            "{stem}"
        );
        assert_eq!(
            kv.proper_subset(kv.count()),
            None,
            "{stem}: every layer holds KV"
        );
    }
}

/// Nemotron-H (plain) and Nemotron-H with LatentMoE report ONE architecture string, so the
/// fingerprint must tell them apart by tensors alone — and at EQUAL hidden size, where the
/// embedding shape cannot (the two parity-tiny stems: hidden 128, vocab 512 both). The
/// experts' input width does: the latent bank's `fc1` packs `moe_latent_size`, the plain
/// one's `hidden_size`. Probed at the last MoE layer, at that layer's resolved `fc1` width.
#[test]
fn the_latent_and_plain_nemotron_moe_probe_different_expert_input_widths() {
    let preset = "mlx-affine-b4-g64-qembed";
    let probe = |arch: &str, stem: &str| -> Option<_> {
        let model = variant_of(arch, stem, preset)?;
        let (program, fuf) = fuf_of(arch, &model);
        let last_moe = *model.layer_sets["moe_layers"].members().last().unwrap();
        let probe = expert_input_probe(&program, &fuf, &model).expect("an ungated bank");
        assert_eq!(
            probe.tensors,
            vec![
                format!("backbone.layers.{last_moe}.mixer.switch_mlp.fc1.weight"),
                format!("backbone.layers.{last_moe}.mixer.experts.0.fc1.weight"),
                format!("backbone.layers.{last_moe}.mixer.experts.0.up_proj.weight"),
            ],
            "{stem}: probed at the last MoE layer, in the loaders' spelling order"
        );
        Some((model.bounds["hidden_size"], probe.packed_cols))
    };
    let (Some((nano_h, nano)), Some((super_h, sup))) = (
        probe("nemotron-h", "nemotron-3-nano-30b-a3b-parity-tiny"),
        probe(
            "nemotron-h-latent",
            "nemotron-3-super-120b-a12b-parity-tiny",
        ),
    ) else {
        return;
    };
    assert_eq!(
        nano_h, super_h,
        "premise: the tiny pair shares its hidden size"
    );
    assert_eq!(nano, 128 * 4 / 32, "plain: hidden 128 at 4-bit");
    assert_eq!(
        sup,
        64 * 4 / 32,
        "latent: moe_latent_size 64 at layer 7's 4-bit fc1"
    );

    // The real checkpoints: Nano-4bit is uniform; Super's last MoE layer (87) is a 4/4 bundle
    // on the 1024-wide latent.
    assert_eq!(
        probe("nemotron-h", "nemotron-3-nano-30b-a3b")
            .expect("uniform variant loads")
            .1,
        2688 * 4 / 32
    );
    // Super's own checkpoint is an OptiQ mixed-bit variant: it asserts
    // under a backend that can lower it, and refuses (skipping) elsewhere.
    if let Some((_, sup_real)) = probe("nemotron-h-latent", "nemotron-3-super-120b-a12b") {
        assert_eq!(sup_real, 1024 * 4 / 32);
    }
    assert!(
        variant_of("qwen3-5-moe", "qwen3.5-35b-a3b", preset)
            .map(|model| {
                expert_input_probe(
                    &layout_test_program(&[]),
                    &Fuf { nodes: Vec::new() },
                    &model,
                )
            })
            .is_none_or(|probe| probe.is_none()),
        "a gated bank's leaf names live in the loaders; no probe is claimed for it",
    );
}

/// The Super OptiQ variant's fingerprint as emitted: the format-marker probes read a layer
/// that HAS the fingerprint leaf (layer 0 is a Mamba block, so a `layers.0` probe was inert),
/// the embedding gate expects the table packed at the per-module map's 4 bits (the map names
/// `backbone.embeddings`, not `embed_tokens`), and the experts' input width is checked.
#[test]
fn the_super_optiq_fingerprint_probes_tensors_the_checkpoint_has() {
    let arch = "nemotron-h-latent";
    let Some(model) = variant_of(
        arch,
        "nemotron-3-super-120b-a12b",
        "mlx-affine-b4-g64-qembed",
    ) else {
        return;
    };
    let first_attn = *model.layer_sets["attention_layers"]
        .members()
        .first()
        .unwrap();
    let last_attn = *model.layer_sets["attention_layers"]
        .members()
        .last()
        .unwrap();
    assert_ne!(first_attn, 0, "premise: layer 0 is not an attention block");
    let q_rows = vec![("backbone.layers.*.mixer.q_proj.weight".to_string(), 4, 64)];
    let ts = nemotron_fingerprint(arch, &model, &q_rows);
    let squash = ts.replace(' ', "");
    assert!(
        squash.contains(&format!(
            "\"backbone.layers.{last_attn}.mixer.q_proj.scales\""
        )),
        "the group-size probe reads the last attention layer's q_proj: {ts}"
    );
    assert!(
        squash.contains("\"backbone.embeddings.weight\"")
            && squash.contains(&format!("shape[1]=={}", 4096 * 4 / 32)),
        "the embedding table is gated packed at 4 bits: {ts}"
    );
    assert!(
        squash.contains("\"backbone.layers.87.mixer.switch_mlp.fc1.weight\"")
            && squash.contains(&format!("Some(&{})", 1024 * 4 / 32)),
        "the experts' input width is gated: {ts}"
    );
    assert!(
        squash.contains("\"backbone.layers.87.mixer.experts.0.up_proj.weight\"")
            && squash.contains("__EXPERT_INPUT_SEEN"),
        "the width gate falls through to the per-expert spellings (Nemotron-3 Super's MTP \
         sidecar ships `experts.<e>.up_proj`, no pre-stacked `switch_mlp`): {ts}"
    );
    assert!(
        !squash.contains("ships_affine_row"),
        "q_proj is affine, so its group-size probe is the positive sniff already"
    );

    // The dense base rejects an MLX checkpoint by the `.scales` marker, at the FIRST layer
    // that has the leaf.
    let dense = config_of(arch, "nemotron-3-super-120b-a12b");
    let manifest = crate::weights_manifest::load_or_empty(&arch_configs(arch)).expect("manifest");
    let ts = emit_fingerprint_check(&dense, &manifest, 1, &[], None).to_string();
    let marker = format!("layers.{first_attn}.");
    assert!(
        ts.contains("q_proj.scales") && ts.contains(&marker) && !ts.contains("layers.0."),
        "no format marker may probe the Mamba layer 0: {ts}"
    );
}

/// The Nemotron-3 Super head's config is its target's verbatim, so its own block schedule
/// restores through its dir's per-stem override, all three facts at once: the target's
/// `hybrid_override_pattern` replaced by the checkpoint's `mtp_hybrid_override_pattern`
/// (`*E`, an attention layer then a LatentMoE one), the head's layer count as
/// `num_hidden_layers` — the schedule's length must equal it while the sets derive, and
/// the schema's replacing param reads the same value back from `mtp_num_hidden_layers`,
/// so the post-schema comparison KEEPS the derived sets instead of dropping them as
/// another model's — and the target's count preserved as `target_num_hidden_layers`
/// (the head's KV pool is the target's; the gemma4-assistant override carries its
/// target's the same way). Its probe then names the sidecar's own layout: bare
/// per-layer names (the worker lends `mtp.*` under them), per-expert spelling included.
///
/// The 120B is the head's one target: its lm_head read spans the target's own vocabulary
/// (no qwen-style prefix constant), so a second target of a different vocabulary cannot
/// share the head arch — the head-facts registration refuses variants that disagree on
/// `lm_head_rows` — which is why the parity-tiny (512 tokens) declares no
/// `mtp_num_hidden_layers` and compiles no head.
#[test]
fn the_nemotron_head_restores_its_own_schedule_through_its_override() {
    let stem = "nemotron-3-super-120b-a12b";
    let model = crate::config::load_head_file(
        &arch_configs("nemotron-h-latent").join(format!("{stem}.json")),
        &arch_configs("nemotron-h-mtp"),
    )
    .unwrap_or_else(|e| panic!("load {stem} as a head: {e}"));
    assert_eq!(model.bounds["num_hidden_layers"], 2);
    assert_eq!(model.bounds["target_num_hidden_layers"], 88);
    assert_eq!(
        model.layer_sets["attention_layers"].members(),
        &[0u64],
        "the head's schedule is `*E`"
    );
    assert_eq!(model.layer_sets["moe_layers"].members(), &[1u64]);
    assert!(
        model.layer_sets["mamba_layers"].members().is_empty()
            && model.layer_sets["mlp_layers"].members().is_empty()
    );
    let (program, fuf) = fuf_of("nemotron-h-mtp", &model);
    let probe = expert_input_probe(&program, &fuf, &model).expect("an ungated bank");
    assert_eq!(
        probe.tensors,
        vec![
            "layers.1.mixer.switch_mlp.fc1.weight",
            "layers.1.mixer.experts.0.fc1.weight",
            "layers.1.mixer.experts.0.up_proj.weight",
        ],
        "the head's MoE layer is layer 1, its tensors bare post-lend"
    );
}

/// An MLX per-module variant whose fingerprint leaf is DENSE (the experts-only parity map)
/// skips the group-size probe, and then must positively see one of its affine tensors packed
/// — else a dense checkpoint satisfies its width gate vacuously (`NoVariantMatched` is the
/// right answer, not a loader failure).
#[test]
fn an_experts_only_per_module_variant_sniffs_its_affine_tensors_positively() {
    let arch = "nemotron-h";
    let Some(model) = variant_of(
        arch,
        "nemotron-3-nano-30b-a3b-parity-tiny",
        "mlx-affine-b4-g64-qembed",
    ) else {
        return;
    };
    let expert_rows = vec![(
        "backbone.layers.1.mixer.switch_mlp.fc1.weight".to_string(),
        4,
        64,
    )];
    let squash = nemotron_fingerprint(arch, &model, &expert_rows).replace(' ', "");
    assert!(
        squash.contains("ships_affine_row(__AFFINE_WIDTHS)"),
        "{squash}"
    );
    assert!(
        !squash.contains("mixer.q_proj.scales\")"),
        "no group-size probe: {squash}"
    );
}

/// `affine_tensors_of` must report the width THE LOAD CALL GETS, so the
/// fingerprint cannot assert something the loader won't do. The MoE arm's
/// gate is the #202 role; the Gemma router is the one that used to be
/// hardcoded.
#[test]
fn affine_tensors_of_reports_the_width_the_load_call_receives() {
    let moe = FieldLoad::SharedFusedMoe {
        prefix: "model.layers.0.mlp".to_string(),
        num_experts: 8,
        top_k: 2,
        moe_intermediate_size: 128,
        shared_expert_intermediate_size: 0,
        hidden_size: 128,
        affine: Some((
            64,
            crate::quantization::ExpertBits::Gated {
                gate: 4,
                up: 4,
                down: 4,
            },
        )),
        gate_bits: Some(8),
    };
    assert_eq!(
        affine_tensors_of(&moe),
        vec![("model.layers.0.mlp.gate.weight".to_string(), 8, 64)],
        "the router gate must carry `gate_bits` (8), NOT the expert width (4) — they are \
         different tensors at different widths",
    );

    // Nemotron-3-Super's 4/2 split bundle: its dense router claims no width, and its
    // pre-stacked ungated experts are listed each at its own — the only rows that separate
    // the OptiQ variant from a uniform 4-bit one.
    let ungated = FieldLoad::SharedFusedMoe {
        prefix: "backbone.layers.8.mixer".to_string(),
        num_experts: 512,
        top_k: 22,
        moe_intermediate_size: 2688,
        shared_expert_intermediate_size: 0,
        hidden_size: 1024,
        affine: Some((
            64,
            crate::quantization::ExpertBits::Ungated { fc1: 4, fc2: 2 },
        )),
        gate_bits: None,
    };
    assert_eq!(
        affine_tensors_of(&ungated),
        vec![
            (
                "backbone.layers.8.mixer.switch_mlp.fc1.weight".to_string(),
                4,
                64
            ),
            (
                "backbone.layers.8.mixer.switch_mlp.fc2.weight".to_string(),
                2,
                64
            ),
        ],
    );

    let router = FieldLoad::GemmaRouter {
        prefix: "model.layers.0.router".to_string(),
        num_experts: 128,
        hidden_size: 2816,
        affine: Some((64, 8)),
    };
    assert_eq!(
        affine_tensors_of(&router),
        vec![("model.layers.0.router.proj.weight".to_string(), 8, 64)],
    );
    // A dense router (the fp8 26b's `ignore`d `router.proj`, verbatim
    // bf16) lists NOTHING — no fabricated width row, so the fingerprint's
    // positive sniff cannot demand `.scales` the checkpoint never ships.
    let dense_router = FieldLoad::GemmaRouter {
        prefix: "model.layers.0.router".to_string(),
        num_experts: 128,
        hidden_size: 2816,
        affine: None,
    };
    assert_eq!(affine_tensors_of(&dense_router), vec![]);

    let leaf = FieldLoad::LinearAffine {
        prefix: "model.layers.0.self_attn.q_proj".to_string(),
        group_size: 64,
        bits: 4,
        in_features: 128,
    };
    assert_eq!(
        affine_tensors_of(&leaf),
        vec![("model.layers.0.self_attn.q_proj.weight".to_string(), 4, 64)],
    );

    // gpt-oss lists its expert stacks at the EXPERT width. The
    // b2-attn4/b3-attn4 preset pair agrees on every other fingerprinted
    // width (attention 4, router 8, embed/lm_head 4), so these rows are
    // the only discriminator between the two variants — without them the
    // pair fingerprints identically and the first-consulted variant
    // claims the other's checkpoint (#316: the b2 variant's 180 packed
    // cols vs the b3 checkpoint's 270).
    let gptoss = FieldLoad::GptOssMoe {
        prefix: "model.layers.0.mlp".to_string(),
        num_experts: 128,
        top_k: 4,
        intermediate_size: 2880,
        hidden_size: 2880,
        experts: scratchy_tensors::Codes::affine(3, 64),
        router: scratchy_tensors::Codes::affine(8, 64),
    };
    assert_eq!(
        affine_tensors_of(&gptoss),
        vec![
            ("model.layers.0.mlp.router.weight".to_string(), 8, 64),
            (
                "model.layers.0.mlp.experts.gate_proj.weight".to_string(),
                3,
                64
            ),
            (
                "model.layers.0.mlp.experts.up_proj.weight".to_string(),
                3,
                64
            ),
            (
                "model.layers.0.mlp.experts.down_proj.weight".to_string(),
                3,
                64
            ),
        ],
        "the expert stacks must be listed at the expert width (`affine`'s \
         bits), NOT the router's — they are the only width separating the \
         attn4-router8 presets from each other",
    );

    // Nothing is claimed for a dense load.
    assert!(affine_tensors_of(&FieldLoad::LinearDense("x".into())).is_empty());

    // ⛔ EVERY row names the `.weight` TENSOR, not the role. The runtime
    // matcher compares patterns against full tensor names, so a row that
    // stopped at the role would match nothing and the gate would go silently
    // dead — it fails open, so no test of the widths themselves would notice.
    for fl in [&moe, &router, &leaf, &gptoss] {
        for (name, _, _) in affine_tensors_of(fl) {
            assert!(
                name.ends_with(".weight"),
                "row `{name}` must name the .weight tensor",
            );
        }
    }
}

/// Compression keeps the table at one row per role when every layer agrees,
/// and MUST fall back to concrete per-layer rows when they don't.
///
/// ⛔ THE MLX MIXED/DYNAMIC (OptiQ) CASE. Those checkpoints give individual
/// layers their own widths through the `per_module` map, so starring the
/// layer index would claim layer 0's width for all of them — the exact kind
/// of unbacked claim that makes a fingerprint false-reject. No OptiQ
/// checkpoint is in tree today, which is why this is covered here rather
/// than left to one.
#[test]
fn compression_stars_a_uniform_role_and_keeps_a_per_layer_one_concrete() {
    let uniform: Vec<(String, u32, u32)> = (0..3)
        .map(|l| (format!("model.layers.{l}.self_attn.q_proj.weight"), 4, 64))
        .collect();
    assert_eq!(
        compress_affine_rows(uniform),
        vec![("model.layers.*.self_attn.q_proj.weight".to_string(), 4, 64)],
        "a role every layer agrees on collapses to ONE starred row",
    );

    // Layer 1 is 8-bit (sensitivity-aware quant); 0 and 2 stay 4-bit.
    let mixed: Vec<(String, u32, u32)> = vec![
        ("model.layers.0.self_attn.q_proj.weight".to_string(), 4, 64),
        ("model.layers.1.self_attn.q_proj.weight".to_string(), 8, 64),
        ("model.layers.2.self_attn.q_proj.weight".to_string(), 4, 64),
    ];
    let got = compress_affine_rows(mixed.clone());
    assert_eq!(
        got.len(),
        3,
        "a role whose width varies by layer must keep every concrete row — starring it \
         would claim one layer's width for all of them. Got: {got:?}",
    );
    for row in &mixed {
        assert!(got.contains(row), "missing {row:?} from {got:?}");
    }
    assert!(
        !got.iter().any(|(n, _, _)| n.contains('*')),
        "no starred row may survive per-layer variation",
    );
}

/// The emitted gate calls the runtime helper with the collected rows. A
/// variant with no affine tensors emits nothing at all.
#[test]
fn the_affine_width_gate_is_emitted_from_the_collected_rows() {
    let model = config_of("llama", "smollm2-135m");
    let manifest =
        crate::weights_manifest::load_or_empty(&arch_configs("llama")).expect("load manifest");

    let rows = vec![("model.layers.*.mlp.gate.weight".to_string(), 8, 64)];
    let ts = emit_fingerprint_check(&model, &manifest, 1, &rows, None).to_string();
    assert!(
        ts.contains("affine_widths_agree") && ts.contains("model.layers.*.mlp.gate.weight"),
        "the gate must pass the collected rows to the runtime helper, got:\n{ts}",
    );

    let ts_none = emit_fingerprint_check(&model, &manifest, 1, &[], None).to_string();
    assert!(
        !ts_none.contains("affine_widths_agree"),
        "a variant with no affine tensors must emit no width gate",
    );
}

/// The gate reads `hf.rope_theta` through `if let Some(..)`, so a caller
/// that supplies nothing stays on the variant's baked value rather than
/// being rejected. The cuda worker relies on this for GGUF, whose metadata
/// routinely disagrees with the canonical `config.json`.
#[test]
fn the_theta_gate_is_permissive_when_the_caller_supplies_none() {
    let model = config_of("llama", "smollm2-135m");
    let manifest =
        crate::weights_manifest::load_or_empty(&arch_configs("llama")).expect("load manifest");
    let ts = emit_fingerprint_check(&model, &manifest, 1, &[], None).to_string();
    let gate = ts
        .split("rope_theta")
        .nth(1)
        .expect("smollm2-135m must gate on rope_theta");
    // `if let Some (theta) = hf . rope_theta && ..` — the `Some` binding is
    // what makes `None` fall through instead of rejecting.
    assert!(
        ts.contains("if let Some") && gate.contains("&&"),
        "the theta gate must be an `if let Some(..) = hf.rope_theta && ..` so a `None` \
         from the caller falls through, got:\n{ts}",
    );
}

/// The embed's packed-width literal the emitted fingerprint gates on,
/// parsed back out of the token stream (same discipline as
/// [`emitted_rope_theta`]: assert on what the generated code compares,
/// not on our intent).
fn emitted_embed_packed_width(model: &crate::config::ModelParams, arch: &str) -> Option<usize> {
    let manifest =
        crate::weights_manifest::load_or_empty(&arch_configs(arch)).expect("load weights manifest");
    let ts = emit_fingerprint_check(model, &manifest, 1, &[], None).to_string();
    // `match gw . tensor_shape_any ("model.embed_tokens.weight") { ..
    // shape [0] == 201088usize && shape [1] == 360usize .. }`
    // — anchor on `[1]` so the `>= 2usize` rank check can't be
    // mistaken for the width literal.
    let tail = ts.split("model.embed_tokens.weight").nth(1)?;
    let after_idx1 = tail.split("[1]").nth(1)?;
    let lit: String = after_idx1
        .chars()
        .skip_while(|c| *c != '=')
        .skip_while(|c| *c == '=' || *c == ' ')
        .take_while(|c| c.is_ascii_digit())
        .collect();
    lit.parse().ok()
}

/// ⛔ gpt-oss's `attn4-router8` presets: the embed's packed width must
/// come from the OVERRIDE, not the section default. The b2-attn4 preset
/// declares a 2-bit expert default with `embed_tokens: 4`; hidden 2880
/// packs to 2880*4/32 = 360 at 4-bit but 2880*2/32 = 180 at the default.
/// A regression that ignores the embed override computes the 180 literal
/// while the loader dequantizes 4-bit — the fingerprint then
/// false-rejects every proper checkpoint (or worse, accepts at the
/// wrong width if the shapes happened to agree).
#[test]
fn gpt_oss_attn4_preset_gates_the_embed_at_the_override_width() {
    let (Some(proper), Some(plain)) = (
        variant_of(
            "gpt-oss",
            "gpt-oss-120b",
            "mlx-affine-b2-g64-attn4-router8-qembed",
        ),
        variant_of("gpt-oss", "gpt-oss-120b", "mlx-affine-b2-g64-qembed"),
    ) else {
        return;
    };

    // Premise: both variants are the same model at the same group size —
    // they differ ONLY in the per-role bit map.
    assert_eq!(
        proper.bounds.get("hidden_size"),
        plain.bounds.get("hidden_size"),
        "premise broken: the two variants disagree on hidden_size",
    );
    let proper_m = proper.quantization.as_ref().map(|qc| qc.method.clone());
    let plain_m = plain.quantization.as_ref().map(|qc| qc.method.clone());
    let (
        Some(crate::quantization::QuantMethod::Mlx {
            codes: proper_codes,
            bits_overrides: proper_ov,
            ..
        }),
        Some(crate::quantization::QuantMethod::Mlx {
            codes: plain_codes,
            bits_overrides: plain_ov,
            ..
        }),
    ) = (proper_m, plain_m)
    else {
        panic!("both variants must parse as MLX-affine");
    };
    assert_eq!(proper_codes, plain_codes);
    assert!(
        plain_ov.is_empty() && !proper_ov.is_empty(),
        "premise broken: the presets differ in more than their bit map",
    );

    let proper_w = emitted_embed_packed_width(&proper, "gpt-oss")
        .expect("the b2-attn4 variant must gate on the embed shape");
    let plain_w = emitted_embed_packed_width(&plain, "gpt-oss")
        .expect("the plain b2 variant must gate on the embed shape");
    assert_eq!(
        proper_w, 360,
        "the 4-bit embed override must pack 2880*4/32 = 360, got {proper_w}",
    );
    assert_eq!(
        plain_w, 180,
        "the plain b2 default must pack 2880*2/32 = 180, got {plain_w}",
    );
}

/// Build a minimal `Program` whose `WeightTable` carries one
/// entry — `lm_head` — at WeightId(0). Other tests can intern
/// additional weights to push `lm_head` off slot 0; this helper
/// keeps the encoder/decoder layout test focused on what matters
/// (the dotted weight name carried at the FUF terminal).
fn layout_test_program(weight_paths: &[&[&str]]) -> crate::classified::Program {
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
