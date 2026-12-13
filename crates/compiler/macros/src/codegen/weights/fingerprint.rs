// SPDX-License-Identifier: Apache-2.0
use super::*;

/// The routed experts' input width an ungated bank is packed at, probed at the last MoE
/// layer: the tensor spellings that may carry it, and the packed column count expected of
/// each. The one shape that tells a LatentMoE (experts on `moe_latent_size`) from a plain
/// one (experts on `hidden_size`) when both report one architecture string (Nemotron-H:
/// `NemotronHForCausalLM`) and share every other probed width — the latent projections only
/// one of them loads are not visible to the other.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::codegen) struct ExpertInputProbe {
    /// The spellings of the width-carrying tensor, in probe order: the pre-stacked
    /// `switch_mlp.fc1` (mlx `SwitchMLP`'s own), then the per-expert names a conversion
    /// keeping nvidia's per-expert layout owns (`experts.0.fc1`, `experts.0.up_proj`) —
    /// the same chain `load_expert_projection` resolves. A checkpoint ships exactly one.
    tensors: Vec<String>,
    packed_cols: usize,
}

/// [`ExpertInputProbe`] for the model's last ungated `moe_block`: the experts' width is the op's
/// output (`sig_moe`), stored dense or MLX-affine at `fc1`'s own resolved width. `None` for a
/// model without an ungated bank.
pub(in crate::codegen) fn expert_input_probe(
    program: &Program,
    fuf: &Fuf,
    model: &ModelParams,
) -> Option<ExpertInputProbe> {
    use scratchy_subtile::subtile_ir::ExpertBody;
    let body = crate::config::expert_body(&model.expert_activation).ok()?;
    if !matches!(body, ExpertBody::Ungated(_)) {
        return None;
    }
    let (node, id, index, storage) = fuf
        .nodes
        .iter()
        .rev()
        .filter(|n| n.op == OpKind::Moe)
        .find_map(|n| {
            n.inputs.iter().find_map(|i| match i {
                FufInput::Weight { id, index, storage } => Some((n, *id, *index, storage)),
                _ => None,
            })
        })?;
    let width = node.outputs.first()?.last()?.clone();
    let k = *crate::weight_vocab::eval_shape_with(&vec![width], &model.bounds)?.first()? as usize;
    let prefix = safetensors_prefix(program.weight_naming(), &model.arch, id, index);
    let packed_cols = match storage {
        crate::quantization::StorageFormat::Dense => k,
        crate::quantization::StorageFormat::Mlx(codes) if codes.is_affine() => {
            let bits = &codes.bits();
            let fc1 = model
                .quantization
                .as_ref()
                .and_then(|qc| {
                    crate::quantization::affine_moe_expert_bits(
                        program, &qc.method, &prefix, index, body,
                    )
                })
                .map_or(*bits, |b| b.up());
            (k * fc1 as usize).div_ceil(32)
        }
        _ => return None,
    };
    Some(ExpertInputProbe {
        tensors: vec![
            format!("{prefix}.switch_mlp.fc1.weight"),
            format!("{prefix}.experts.0.fc1.weight"),
            format!("{prefix}.experts.0.up_proj.weight"),
        ],
        packed_cols,
    })
}

/// Emit a `fingerprint_matches(gw)` method body — the per-variant
/// check the arch-level dispatcher uses to auto-detect which
/// compiled model a runtime `GpuWeights` corresponds to. All values
/// are baked at macro-expansion time from `model.bounds` +
/// `model.quantization`; the runtime cost is a handful of
/// `gw.contains` / `gw.tensor_info` lookups.
///
/// Checks:
/// 1. **Embedding shape** matches `(vocab_size, hidden_size)` from
///    config.json. Rules out arches with a different width or vocab.
/// 2. **Last-layer tensor present** (`model.layers.{N-1}.self_attn.q_proj.<suffix>`)
///    where `suffix` is `qweight` for AWQ/GPTQ, `weight` for dense.
/// 3. **Next-layer tensor absent** (same name with layer `N`). Rules
///    out larger compiled variants with the same suffix.
/// 4. **Opposite-suffix tensor absent**. Rules out the other
///    dense-vs-quant twin (GPTQ vs AWQ share the qweight suffix —
///    they're distinguished by check #5).
/// 5. **Quant-format shape check**. When the compiled variant is
///    AWQ or GPTQ, the `qweight` shape discriminates:
///    `[K, N/8]` is AWQ, `[K/8, N]` is GPTQ. For the q_proj
///    specifically both dims are `hidden_size`, so checking
///    `shape[0] == hidden_size` (AWQ) vs `shape[0] == hidden_size/8`
///    (GPTQ) is enough. Without this check a GPTQ model would
///    fingerprint-match an AWQ variant of the same arch+width and
///    the emitted `load_awq` loader would panic in
///    `awq_to_marlin_zero_points`.
/// 6. **RoPE base frequency** matches the `rope_theta` this variant
///    baked, when the config declared one and the caller supplied
///    one. The only discriminator for variant groups that are
///    identical on every axis above AND declare no `rope_scaling`
///    (granite 3.0 vs 3.1 vs 3.3; phi-4 vs phi-4-reasoning) — see
///    the `rope_theta_check` comment for why guessing wrong here is
///    silent rather than loud.
/// 7. **Per-role affine bit widths**. For MLX-affine variants, every
///    quantized weight under the decoder root must be packed at the
///    width this variant's baked bit map (`bits` + `bits_overrides`
///    / `per_module`) claims for its role. The only discriminator
///    for variants differing solely in that map — qwen3.5 vs
///    qwen3.6 35B-A3B, whose gates are 4- vs 8-bit with every other
///    axis identical. See the `affine_bit_map_gate` comment.
/// 8. **Experts' input width** of an ungated bank ([`ExpertInputProbe`]) —
///    LatentMoE vs plain MoE under one architecture string, probed at
///    whichever spelling of the width-carrying tensor the checkpoint ships
///    (pre-stacked `switch_mlp.fc1` or a per-expert name).
pub(in crate::codegen) fn emit_fingerprint_check(
    model: &ModelParams,
    manifest: &crate::weights_manifest::WeightsManifest,
    tp_world_size: u8,
    affine_rows: &[(String, u32, u32)],
    expert_input: Option<&ExpertInputProbe>,
) -> TokenStream {
    let num_hidden_layers = model.text.layers.get() as u64;
    let hidden_size = *model
        .bounds
        .get("hidden_size")
        .unwrap_or_else(|| panic!("model `{}` missing `hidden_size`", model.source_stem));
    let vocab_size = *model
        .bounds
        .get("vocab_size")
        .unwrap_or_else(|| panic!("model `{}` missing `vocab_size`", model.source_stem));
    // The embedding table's rows: `vocab_size`, unless the model declares a wider table than its
    // logits (`embed_vocab_size`: a draft head that drafts over a prefix of its target's
    // vocabulary embeds every token).
    let embed_rows = model
        .bounds
        .get("embed_vocab_size")
        .copied()
        .unwrap_or(vocab_size);

    // Pick the on-disk tensor suffix per compiled variant's
    // `quantization_config`. AutoGPTQ + AWQ both ship `.qweight`;
    // compressed-tensors INT4 ships `.weight_packed` with the axes
    // transposed. Dense ships `.weight`. bitsandbytes ships U8
    // `.weight` alongside a sibling `.weight.absmax` that's unique
    // to its storage layout — use that as the positive sniff so
    // it's disjoint from dense bf16 `.weight`. The `opposite_suffix`
    // is the negative check: if a compiled dense variant sees
    // `.qweight`, that's a quant model in disguise and the
    // fingerprint should miss.
    let (suffix, opposite_suffix) = match model.quantization.as_ref().map(|qc| &qc.method) {
        Some(crate::quantization::QuantMethod::Gptq {
            layout: crate::quantization::GptqLayout::WeightPacked,
            ..
        }) => ("weight_packed", "weight"),
        Some(crate::quantization::QuantMethod::Bnb4 { .. }) => ("weight.absmax", "qweight"),
        Some(crate::quantization::QuantMethod::Fp8 { .. }) => ("weight_scale", "qweight"),
        // GGUF ships the same `.weight` suffix as dense (the loader
        // stores the quantized tensor under the HF-style name) — the
        // disambiguator vs Dense is `gw.is_gguf()` (added below in
        // qweight_shape_gate) plus the absence of fp8/bnb4 markers
        // at `.weight_scale` / `.weight.absmax`.
        Some(crate::quantization::QuantMethod::Ggml) => ("weight", "qweight"),
        // MLX-affine ships `.weight` (U32 packed) + `.scales` + `.biases`
        // sibling triple. Dense's same `.weight` suffix is disjoint
        // because the affine `tensor_info` shape gate above keys on
        // `hidden_size / pack_factor` rather than `hidden_size`.
        Some(crate::quantization::QuantMethod::Mlx { .. }) => ("weight", "qweight"),
        // NVFP4 ships `.weight` (U8 packed E2M1) + `.weight_scale`
        // (fp8 block scale) + `.weight_scale_2` (f32 global). The
        // `.weight_scale_2` global is unique to NVFP4 — FP8 has only
        // `.weight_scale`, dense/AWQ/GPTQ have neither — so it's the
        // positive sniff that disambiguates NVFP4 from every other
        // format. `.qweight` (absent) is the negative.
        Some(crate::quantization::QuantMethod::Nvfp4 { .. }) => ("weight_scale_2", "qweight"),
        Some(_) => ("qweight", "weight"),
        None => ("weight", "qweight"),
    };

    let last_layer = num_hidden_layers.saturating_sub(1);
    // Per-arch decoder root for fingerprint-tensor names — the same
    // resolution [`safetensors_prefix`] keys the loader by, so the
    // fingerprint's `{dec_root}.embed_tokens.weight` /
    // `{dec_root}.layers.N.*` lookups name what the loader reads.
    let dec_root = model.arch.decoder_root();
    // Pick a layered tensor that ACTUALLY EXISTS ON DISK to use as the
    // fingerprint sniff. Packed parents come first (Phi-3 ships
    // `self_attn.qkv_proj.weight` on disk; ModernBERT ships
    // `attn.Wqkv.weight`; the per-slice virtual entries get carved at
    // load time, AFTER fingerprint matching). Then MLA archs (DeepSeek
    // V3) which use `q_a_proj` instead of `q_proj`. Then plain
    // `self_attn.q_proj` (llama-style decoder fleet) and finally
    // `attn.q_proj` (encoder-style without `self_` prefix). Without
    // this, the fingerprint misses and scratchy returns Ok(None) even
    // when it has a compiled variant for this arch.
    let fp_leaf_owned: String = if let Some(parent) = manifest
        .packed_splits
        .iter()
        .find(|(_, children)| {
            children
                .iter()
                .any(|c| c == "self_attn.q_proj" || c == "attn.q_proj")
        })
        .map(|(k, _)| k.clone())
    {
        parent
    } else if manifest.entries.contains_key("self_attn.q_a_proj") {
        "self_attn.q_a_proj".to_string()
    } else if manifest.entries.contains_key("self_attn.q_proj") {
        "self_attn.q_proj".to_string()
    } else if manifest.entries.contains_key("attn.q_proj") {
        "attn.q_proj".to_string()
    } else {
        "self_attn.q_proj".to_string()
    };
    // On disk under the arch's renames (nemotron-h: `attn.q_proj` →
    // `mixer.q_proj`), sniffed at the LAST layer that has it: a declared
    // block schedule (`attention_layers`) names it — nemotron-h's last
    // layer is a MoE block with no attention projection.
    let fp_leaf_owned =
        crate::classified::rename_dotted_under(&model.arch.weight_leaf_renames, &fp_leaf_owned);
    let fp_leaf: &str = fp_leaf_owned.as_str();
    let fp_layer = model
        .layer_sets
        .get("attention_layers")
        .and_then(|set| set.members().last().copied())
        .unwrap_or(last_layer);
    let last_tensor = under_root(&dec_root, &format!("layers.{fp_layer}.{fp_leaf}.{suffix}"));
    // MLX-affine `.scales` sibling of `last_tensor`. The affine group-size
    // gate must probe a layer that ACTUALLY HAS `fp_leaf` (= `self_attn.q_proj`).
    // It MUST NOT hardcode `layers.0`: hybrid arches (Qwen3.5 Gated-DeltaNet,
    // Mamba/Jamba) make layer 0 a linear-attention layer with NO `self_attn.q_proj`,
    // so `layers.0.self_attn.q_proj.scales` is absent there and the gate would
    // reject every variant → `ArchNotSupported`. `fp_layer` is the same layer
    // the present-check (`last_tensor`) already requires, so its `.scales`
    // sibling is guaranteed present for the affine checkpoint.
    let last_scales_tensor = under_root(&dec_root, &format!("layers.{fp_layer}.{fp_leaf}.scales"));
    // The group this variant reads `fp_leaf` MLX-affine at, if it does at all (a per-module map
    // may leave it dense, or list it at a group of its own — gpt-oss OptiQ's attention is affine
    // at 64 under an MXFP4 section default of 32).
    let fp_leaf_group = affine_rows.iter().find_map(|(name, _, group)| {
        let at = |layer: &str| under_root(&dec_root, &format!("layers.{layer}.{fp_leaf}.weight"));
        (*name == at(&fp_layer.to_string()) || *name == at("*")).then_some(*group)
    });
    let fp_leaf_affine = fp_leaf_group.is_some();
    let one_past_tensor = under_root(
        &dec_root,
        &format!("layers.{num_hidden_layers}.{fp_leaf}.{suffix}"),
    );
    // The format-marker probes below read `fp_leaf`'s siblings at the FIRST layer that has it:
    // layer 0 on a uniform decoder, the first `attention_layers` member on a hybrid one (layer 0
    // is a Gated-DeltaNet / Mamba block there, and a probe of an absent leaf is inert).
    let marker_layer = model
        .layer_sets
        .get("attention_layers")
        .and_then(|set| set.members().first().copied())
        .unwrap_or(0);
    let opposite_tensor = under_root(
        &dec_root,
        &format!("layers.{marker_layer}.{fp_leaf}.{opposite_suffix}"),
    );
    // BNB4 checkpoints ship the U8-packed nibbles at `.weight`
    // (same suffix as dense bf16 weights) with a sibling
    // `.weight.absmax` that's unique to bitsandbytes. Dense + AWQ
    // + GPTQ + CT variants must reject when absmax is present; the
    // BNB4 variant itself uses `.weight.absmax` as the positive
    // sniff and doesn't need the rejection.
    let bnb4_exclusion = matches!(
        model.quantization.as_ref().map(|qc| &qc.method),
        Some(crate::quantization::QuantMethod::Bnb4 { .. })
    );
    let bnb4_marker_tensor = under_root(
        &dec_root,
        &format!("layers.{marker_layer}.{fp_leaf}.weight.absmax"),
    );
    let bnb4_marker_tensor = bnb4_marker_tensor.as_str();
    // FP8 checkpoints ship `.weight` (FP8E4M3 bytes — same suffix
    // as dense bf16) alongside a sibling `.weight_scale`. Dense /
    // AWQ / native-GPTQ / BNB4 variants must reject when
    // `.weight_scale` is present; the FP8 variant itself keys off
    // this tensor in its suffix-based checks and doesn't need the
    // rejection. Compressed-tensors INT4 (`GptqLayout::WeightPacked`)
    // ALSO ships `.weight_scale` (as the group-scale tensor) — its
    // own qweight-shape gate on `.weight_packed` already makes it
    // disjoint from FP8, so skip the fp8 exclusion for it to avoid
    // false-rejecting CT-INT4 checkpoints.
    // NVFP4 also carries `.weight_scale` (its fp8-e4m3 block scale), so
    // it must be excluded from the FP8-marker rejection or it would
    // reject its own checkpoint. Its positive sniff is `.weight_scale_2`,
    // which FP8 lacks, so the two stay disjoint.
    let fp8_exclusion = matches!(
        model.quantization.as_ref().map(|qc| &qc.method),
        Some(crate::quantization::QuantMethod::Fp8 { .. })
            | Some(crate::quantization::QuantMethod::Nvfp4 { .. })
            | Some(crate::quantization::QuantMethod::Gptq {
                layout: crate::quantization::GptqLayout::WeightPacked,
                ..
            })
    );
    let fp8_marker_tensor = under_root(
        &dec_root,
        &format!("layers.{marker_layer}.{fp_leaf}.weight_scale"),
    );
    let fp8_marker_tensor = fp8_marker_tensor.as_str();
    // MLX-affine marker exclusion. `mlx_lm.convert` ships every
    // quantized linear as a `.{weight,scales,biases}` triple. The
    // packed `.weight` (U32) shares its suffix with dense bf16 and
    // gptq's `.weight_packed`, so the only disjoint marker is the
    // `.scales` sibling. Dense / AWQ / native-GPTQ / CT-INT4 / BNB4 /
    // FP8 variants must reject when this sibling exists on layer.0
    // q_proj — otherwise an MLX 4bit checkpoint with a dense
    // `embed_tokens` (the untied case, e.g.
    // `mlx-community/Meta-Llama-3-8B-Instruct-4bit`) fingerprint-
    // matches the dense variant and silently corrupts decoding.
    // The affine variant itself doesn't need this rejection — it
    // keys off the embed shape (or, in the untied dense-embed case,
    // off the same `.scales` sibling on q_proj via the per-Impl
    // load-time gate).
    let mlx_affine_exclusion = matches!(
        model.quantization.as_ref().map(|qc| &qc.method),
        Some(crate::quantization::QuantMethod::Mlx { .. })
    );
    let mlx_marker_tensor = under_root(
        &dec_root,
        &format!("layers.{marker_layer}.{fp_leaf}.scales"),
    );
    let mlx_marker_tensor = mlx_marker_tensor.as_str();

    // Each marker exclusion is a compile-time bool, so fold it in HERE rather
    // than emit `if !#exclusion && gw.contains(..)`: an excluded variant emits
    // nothing, a non-excluded one emits a plain `if gw.contains(..)`. Keeps the
    // generated fingerprint free of `!true`/`!false` (clippy nonminimal_bool).
    let bnb4_marker_check = if bnb4_exclusion {
        quote! {}
    } else {
        quote! { if gw.contains(#bnb4_marker_tensor) { return false; } }
    };
    let fp8_marker_check = if fp8_exclusion {
        quote! {}
    } else {
        quote! { if gw.contains(#fp8_marker_tensor) { return false; } }
    };
    let mlx_marker_check = if mlx_affine_exclusion {
        quote! {}
    } else {
        quote! { if gw.contains(#mlx_marker_tensor) { return false; } }
    };

    let hidden_lit = proc_macro2::Literal::usize_unsuffixed(hidden_size as usize);
    // GGUF's on-disk loader (`GgufGpuWeights::load`) pre-shards
    // `ShardDim0` tensors — including `embed_tokens` — at file-read
    // time.
    // At tp>1 the per-rank embed shape is `[vocab_size / tp, hidden]`,
    // so the fingerprint's vocab literal must match the sharded dim-0.
    // Safetensors variants keep the full tensor in memory (sharding
    // happens inside the codegen-emitted `_sharded` load helpers AFTER
    // `fingerprint_matches` runs), so their vocab literal stays whole.
    let vocab_for_fp = match model.quantization.as_ref().map(|qc| &qc.method) {
        Some(crate::quantization::QuantMethod::Ggml) if tp_world_size > 1 => {
            embed_rows / (tp_world_size as u64)
        }
        _ => embed_rows,
    };
    let vocab_lit = proc_macro2::Literal::usize_unsuffixed(vocab_for_fp as usize);

    // HF-config disambiguator: variants of the same arch that share
    // on-disk tensor shapes (Phi-3-mini-4k vs Phi-3.5-mini-128k) only
    // differ in `rope_scaling.type` / its short/long factors. Both
    // are covered by `rope_scaling_type` + `rope_scaling_hash`
    // (below); `max_position_embeddings` is NOT checked because
    // mlx-community 4bit publishes a narrower context window than the
    // upstream base (`32768` vs `131072` on Qwen2.5-1.5B), and the
    // value doesn't drive forward-fn codegen — it's a runtime KV
    // sizing input. See `HfFingerprint`'s doc-comment.
    let max_pos_check: TokenStream = quote! {};
    let rope_scaling_expected: Option<&'static str> = match &model.rope_scaling {
        Some(crate::config::RopeScaling::Llama3 { .. }) => Some("llama3"),
        Some(crate::config::RopeScaling::LongRope { .. }) => Some("longrope"),
        Some(crate::config::RopeScaling::Yarn { .. }) => Some("yarn"),
        // Qwen2-VL / Qwen2.5-VL: `extract_rope_scaling` doesn't fold
        // `"mrope"` into a `RopeScaling` variant (it doesn't drive the
        // text-side `RotaryCache` — `mrope_section` lives on
        // `CanonicalParams::MROPE_SECTION` instead), but the fingerprint
        // still has to expect `Some("mrope")` from the live HF config
        // or the variant will reject its own checkpoint.
        None if model.mrope_section.is_some() => Some("mrope"),
        None => None,
    };
    let rope_scaling_check: TokenStream = match rope_scaling_expected {
        Some(kind) => quote! {
            // Manifest declares a non-trivial scaling; reject a
            // checkpoint whose HF config has a different (or absent)
            // rope_scaling.type.
            match hf.rope_scaling_type {
                Some(#kind) => {}
                None => {} // permissive when caller didn't supply it
                Some(_) => return false,
            }
        },
        None => quote! {
            // Manifest has no scaling; reject a checkpoint whose HF
            // config declares one (longrope / llama3). The
            // alphabetically-earlier variant's fingerprint would
            // otherwise win for a scaled checkpoint and bake the
            // wrong RoPE into its Weights.
            if hf.rope_scaling_type.is_some() {
                return false;
            }
        },
    };

    // RoPE base-frequency discriminator: reject a checkpoint whose declared
    // `rope_theta` isn't the one this variant BAKED.
    //
    // ⛔ THE ONLY THING SEPARATING SEVERAL IN-TREE VARIANT GROUPS. `rope_theta`
    // becomes a compile-time literal in `RotaryCache::new_from_stream` (see the
    // `rotary_load` emission), so matching the wrong variant silently applies the
    // wrong base frequency — every shape agrees, the load succeeds, and the model
    // emits fluent-looking token soup. `granite-3.0-2b-instruct` (10⁴) and
    // `granite-3.1-2b-instruct` (5×10⁶) are identical on every other axis here,
    // as are `granite-3.{0,1,3}-{2b,8b}-{base,instruct}` and `phi-4` (2.5×10⁵) vs
    // `phi-4-reasoning` (5×10⁵). None of them declare `rope_scaling`, so neither
    // the type nor the hash check above can tell them apart; before this gate the
    // winner was whichever `inventory` registered first.
    //
    // The gate compares against the θ this variant COMPUTES WITH — the config's typed
    // `RopeTheta`, resolved once at load (stated, hoisted from `rope_parameters`, aliased, or the
    // arch's own default for a config that omits it: llama-2-70b's 10⁴ is `LlamaConfig`'s). A
    // checkpoint that spells a different θ is not this variant; one whose config states none
    // passes `None` and stays permissive (`HfFingerprint::rope_theta`).
    //
    // The tolerance is relative and computed HERE, at expansion, so the emitted
    // code is a single compare against two literals — and so a config spelling
    // `1000000` where the checkpoint spells `1000000.0` cannot trip it. It is far
    // tighter than any real theta gap (the closest in-tree pair differs by 2×).
    let rope_theta_check: TokenStream = {
        let theta = model.text.rope_theta.get();
        let theta_lit = proc_macro2::Literal::f64_unsuffixed(theta);
        let tol_lit = proc_macro2::Literal::f64_unsuffixed(theta.abs() * 1e-9);
        quote! {
            // Permissive on `None` (see `HfFingerprint::rope_theta`): a caller
            // that cannot trust its source's value — the cuda worker for GGUF —
            // leaves the variant's baked value authoritative.
            if let Some(theta) = hf.rope_theta
                && (theta - #theta_lit).abs() > #tol_lit
            {
                return false;
            }
        }
    };

    // Content-hash discriminator: reject checkpoints whose
    // `rope_scaling` JSON (factor vectors included) doesn't
    // bit-identically match the manifest's. Discriminates
    // Phi-3.5-mini vs Phi-3-mini-128k, Phi-4-mini-instruct vs
    // Phi-4-mini-reasoning, etc. — same type + max_pos, different
    // short/long_factor values. Permissive when the executor
    // didn't compute the hash (`None`), strict otherwise.
    let rope_scaling_hash_check: TokenStream = match model.rope_scaling_hash {
        Some(hash) => {
            let lit = proc_macro2::Literal::u64_unsuffixed(hash);
            quote! {
                if let Some(h) = hf.rope_scaling_hash
                    && h != #lit
                {
                    return false;
                }
            }
        }
        None => quote! {},
    };

    // Per-format qweight-shape gate. AWQ/GPTQ/CT all pack 4-bit
    // weights but into different axis orders — this gate is the
    // only way to distinguish compiled variants of the same
    // arch+size that differ only in quantization method/layout.
    //
    //   AWQ            `.qweight`       [K, N/8]     → shape[0] == hidden
    //   GPTQ  native   `.qweight`       [K/8, N]     → shape[0] == hidden/8
    //   GPTQ  CT       `.weight_packed` [N, K/8]     → shape[0] == hidden (== N for q_proj, N==K)
    //
    // For q_proj specifically `N == K == hidden_size`, so the AWQ
    // and CT gates coincide on `shape[0] == hidden_size`. The
    // `suffix` picked above (`qweight` vs `weight_packed`) is what
    // makes them disjoint — a CT model doesn't ship `.qweight`.
    let qweight_shape_gate: TokenStream = match model.quantization.as_ref().map(|qc| &qc.method) {
        Some(crate::quantization::QuantMethod::Awq { .. }) => {
            let k_lit = hidden_lit.clone();
            quote! {
                match gw.tensor_info(#last_tensor) {
                    Some((shape, _))
                        if shape.len() == 2 && shape[0] == #k_lit => {}
                    _ => return false,
                }
            }
        }
        Some(crate::quantization::QuantMethod::Gptq {
            layout: crate::quantization::GptqLayout::Qweight,
            ..
        }) => {
            let k_packed = proc_macro2::Literal::usize_unsuffixed(hidden_size as usize / 8);
            quote! {
                match gw.tensor_info(#last_tensor) {
                    Some((shape, _))
                        if shape.len() == 2 && shape[0] == #k_packed => {}
                    _ => return false,
                }
            }
        }
        Some(crate::quantization::QuantMethod::Gptq {
            layout: crate::quantization::GptqLayout::WeightPacked,
            ..
        }) => {
            // compressed-tensors `.weight_packed` is `[N, K/8]` (8 int4
            // per int32 along the input axis K). Gate on the PACKED INPUT
            // dim `shape[1] == hidden_size / 8`, not `shape[0] == hidden`:
            // the q_proj output `N` equals hidden_size only for square
            // attention (llama-style), but NOT for GQA archs whose
            // `n_heads * head_dim != hidden` (e.g. Gemma-4-MoE q_proj is
            // `[4096, 2816/8]` = `[16*256, 352]`, N=4096 != hidden=2816).
            // The input `K == hidden_size` holds for q_proj on every arch,
            // so `K/8` is the portable, correct discriminator.
            let k_packed = proc_macro2::Literal::usize_unsuffixed(hidden_size as usize / 8);
            quote! {
                match gw.tensor_info(#last_tensor) {
                    Some((shape, _))
                        if shape.len() == 2 && shape[1] == #k_packed => {}
                    _ => return false,
                }
            }
        }
        Some(crate::quantization::QuantMethod::Bnb4 { .. }) => {
            // bitsandbytes fingerprint sniffs the `.weight.absmax`
            // sibling itself — presence is sufficient to distinguish
            // from dense bf16 `.weight`. No shape check: absmax
            // length varies with blocksize (64 default) and is
            // per-model, not worth baking into the compile-time
            // fingerprint.
            quote! {}
        }
        Some(crate::quantization::QuantMethod::Fp8 { .. }) => {
            // FP8 fingerprint sniffs `.weight_scale` on the first
            // q_proj — presence + shape distinguishes FP8 from every
            // other variant. The `bnb4_exclusion` block below also
            // rejects when `.weight.absmax` is present so FP8
            // doesn't fingerprint-match a BNB4 checkpoint of the
            // same arch+size.
            quote! {}
        }
        Some(crate::quantization::QuantMethod::Ggml) | None => quote! {},
        // The probe reads the fingerprint leaf's `.scales`, so it runs only where this variant
        // reads that leaf affine: an MLX per-module map may leave it dense (Nemotron-H's
        // experts-only parity checkpoint quantizes the routed experts alone; a draft head's only
        // affine weight may be the embedding its target lends it). Each module the map DOES list
        // must then ship its `.scales` sibling, and the per-role bit-map gate below carries the
        // positive affine sniff.
        Some(crate::quantization::QuantMethod::Mlx { per_module, .. }) => match fp_leaf_group {
            None => {
                let scales = per_module.iter().map(|(k, _)| format!("{k}.scales"));
                quote! { #(if !gw.contains(#scales) { return false; })* }
            }
            Some(group_size) => {
                // Group-size discriminator. The packed `.weight` (U32) has
                // the SAME shape for every group_size — 4-bit packs 8 values
                // per word along `in`, independent of the grouping — so g64
                // and g128 affine variants are otherwise fingerprint-
                // identical, and a mismatched checkpoint would dequantize
                // with the wrong group stride → silent garbage (not a
                // rejection). The `.scales` sibling is `[out, in/group_size]`;
                // for the q_proj fingerprint leaf `in == hidden_size`, so its
                // last dim must equal `hidden_size / group_size`. Reject
                // otherwise: a checkpoint whose group_size has no compiled
                // variant then gets the `ArchNotSupported` error (pointing at
                // quantizations.json) instead of corrupt output, and one that
                // DOES have a matching variant is routed to it deterministically
                // regardless of variant registration order. (bits are
                // discriminated by the `affine_bit_map_gate` below, which
                // reads the effective per-role bits rather than the section
                // default.) The group is the leaf's own row's.
                let scales_groups = proc_macro2::Literal::usize_unsuffixed(
                    hidden_size as usize / group_size as usize,
                );
                quote! {
                    match gw.tensor_info(#last_scales_tensor) {
                        Some((shape, _))
                            if shape.len() == 2 && shape[1] == #scales_groups => {}
                        _ => return false,
                    }
                }
            }
        },
        Some(crate::quantization::QuantMethod::Nvfp4 { .. }) => {
            // NVFP4 fingerprint has no compile-time shape gate — the
            // `.weight_scale` (float8_e4m3) + `.weight_scale_2` (f32)
            // sibling presence and the `U8` dtype on `<prefix>.weight`
            // are the load-time signals that distinguish it. Nothing
            // to fingerprint at the shape level.
            quote! {}
        }
    };

    // Per-role affine BIT-WIDTH gate. The group-size gate above probes one
    // tensor at one width; this one asserts the width of EVERY affine tensor the
    // emitted loader is about to read.
    //
    // ⛔ THE ONLY DISCRIMINATOR FOR VARIANTS THAT DIFFER ONLY IN THEIR PER-ROLE
    // BIT MAP. `Qwen3.5-35B-A3B-4bit` and `Qwen3.6-35B-A3B-4bit` agree on every
    // other axis here — hidden 2048, 40 layers, 256 experts, vocab 248320, g64,
    // no declared `rope_scaling` or top-level `rope_theta` — and differ only in
    // `mlp.gate` + `mlp.shared_expert_gate` being 4-bit on 3.5 and 8-bit on 3.6.
    // Without this gate the alphabetically-earlier variant claims both, and the
    // mismatch surfaces as a shape `ensure!` deep inside `affine_dequant_b4_bytes`
    // rather than as a rejection (#202).
    //
    // The rows come from `affine_tensors_of` — read off the same `FieldLoad`s the
    // load calls are emitted from — so the gate cannot assert a width the loader
    // won't use, and there is no second bit-resolution algorithm to drift from
    // `affine_role_bits`. Names are exact (patterns star only the layer index),
    // so nothing is matched by suffix and nothing is claimed about a tensor this
    // variant does not read.
    //
    // Symmetry comes from both variants listing the SAME tensor at their OWN
    // width: 3.5 lists `…layers.*.mlp.gate` at 4 and so rejects 3.6's 8-bit gate,
    // exactly as 3.6 lists it at 8 and rejects 3.5's.
    let affine_bit_map_gate: TokenStream = if affine_rows.is_empty() {
        quote! {}
    } else {
        let row_toks = affine_rows.iter().map(|(name, b, g)| {
            let name = proc_macro2::Literal::string(name);
            let b = proc_macro2::Literal::u32_unsuffixed(*b);
            let g = proc_macro2::Literal::u32_unsuffixed(*g);
            quote! { (#name, #b, #g) }
        });
        // The width check is silent on a listed tensor without `.scales`, so a variant the
        // group-size probe above does not cover (its `fp_leaf` is dense) must positively see the
        // checkpoint ship at least one of its affine tensors packed — or a DENSE checkpoint
        // satisfies an experts-only per-module variant vacuously and dies in its loader.
        let positive_sniff = if fp_leaf_affine {
            quote! {}
        } else {
            quote! {
                if !gw.ships_affine_row(__AFFINE_WIDTHS) {
                    return false;
                }
            }
        };
        quote! {
            const __AFFINE_WIDTHS: &[(&str, u32, u32)] = &[#(#row_toks),*];
            #positive_sniff
            if !gw.affine_widths_agree(__AFFINE_WIDTHS) {
                return false;
            }
        }
    };
    let expert_input_check: TokenStream = match expert_input {
        Some(ExpertInputProbe {
            tensors,
            packed_cols,
        }) => {
            let cols = proc_macro2::Literal::usize_unsuffixed(*packed_cols);
            // The width is the bank's, however the checkpoint spells its tensor: each
            // candidate present must carry it, and at least one must be present (a layout
            // the loaders resolve but the fingerprint never saw would otherwise refuse the
            // very checkpoint it was compiled for).
            let probes = tensors.iter().map(|tensor| {
                let tensor = proc_macro2::Literal::string(tensor);
                quote! {
                    if let Some((shape, _)) = gw.tensor_info(#tensor) {
                        if shape.last() != Some(&#cols) {
                            return false;
                        }
                        __EXPERT_INPUT_SEEN = true;
                    }
                }
            });
            quote! {
                let mut __EXPERT_INPUT_SEEN = false;
                #(#probes)*
                if !__EXPERT_INPUT_SEEN {
                    return false;
                }
            }
        }
        None => quote! {},
    };

    // Backing-store reject: every non-Ggml variant must reject a
    // GGUF-backed `GpuWeights`, and the Ggml variant must require
    // one. Without this the dense variant's shape-only fingerprint
    // matches a GGUF (since `gw.contains` checks the quantized map)
    // and the dense load body's fused-QKV path fires on Ggml
    // weights — panicking at runtime when a Cutlass instr calls
    // `dense_weight()` on a `LinearLayer::GgmlConcat`.
    let is_gguf_gate: TokenStream = match model.quantization.as_ref().map(|qc| &qc.method) {
        Some(crate::quantization::QuantMethod::Ggml) => quote! {
            if !gw.is_gguf() {
                return false;
            }
        },
        _ => quote! {
            if gw.is_gguf() {
                return false;
            }
        },
    };

    // GPTQ-Qweight desc_act disambiguation. With overlay fan-out we
    // synthesize BOTH `gptq-sym` (desc_act=false) and
    // `gptq-sym-desc_act` (desc_act=true) variants per dense base —
    // both have the same `.qweight [K/8, N]` shape gate above. The
    // `.g_idx` tensor is what the runtime actually needs to
    // disambiguate: AutoGPTQ ships it iff desc_act=true (it encodes
    // the activation-order permutation the loader passes to
    // `gptq_repack_into`). desc_act=false repos either omit `.g_idx`
    // or carry it inert; we treat presence as the signal that
    // selects the desc_act=true variant. Without this disambiguation
    // the alphabetically-earlier `gptq-sym` would win for a
    // desc_act=true repo, threading `desc_act=false` through
    // `MarlinFormat::Gptq` and producing garbage weights.
    let g_idx_disambiguation: TokenStream = match model.quantization.as_ref().map(|qc| &qc.method) {
        Some(crate::quantization::QuantMethod::Gptq {
            desc_act,
            layout: crate::quantization::GptqLayout::Qweight,
            ..
        }) => {
            let g_idx_tensor_owned = under_root(&dec_root, "layers.0.self_attn.q_proj.g_idx");
            let g_idx_tensor = g_idx_tensor_owned.as_str();
            if *desc_act {
                quote! {
                    if !gw.contains(#g_idx_tensor) {
                        return false;
                    }
                }
            } else {
                quote! {
                    if gw.contains(#g_idx_tensor) {
                        return false;
                    }
                }
            }
        }
        _ => quote! {},
    };

    // FP8 `activation_scheme` disambiguation. Overlay fan-out may
    // synthesize both `fp8-dynamic-per-tensor` and
    // `fp8-static-per-tensor` variants for a single dense base; they
    // share the same `.weight_scale` suffix gate above. The on-disk
    // signal that actually distinguishes them is the per-projection
    // `.input_scale` tensor — neuralmagic / RedHatAI static FP8
    // checkpoints carry it (it's the pre-calibrated per-tensor
    // activation scale), dynamic checkpoints omit it. Without this
    // disambiguation the alphabetically-earlier dynamic variant
    // would win for a static checkpoint and `Fp8Linear::forward`
    // would fall into the per-token dynamic-quant path instead of
    // the pre-calibrated static path.
    let input_scale_disambiguation: TokenStream =
        match model.quantization.as_ref().map(|qc| &qc.method) {
            Some(crate::quantization::QuantMethod::Fp8 {
                scheme: crate::quantization::Fp8ActivationScheme::Static,
                block_size: None,
            }) => {
                let input_scale_tensor_owned =
                    under_root(&dec_root, "layers.0.self_attn.q_proj.input_scale");
                let input_scale_tensor = input_scale_tensor_owned.as_str();
                quote! {
                    if !gw.contains(#input_scale_tensor) {
                        return false;
                    }
                }
            }
            Some(crate::quantization::QuantMethod::Fp8 {
                scheme: crate::quantization::Fp8ActivationScheme::Dynamic,
                block_size: None,
            }) => {
                let input_scale_tensor_owned =
                    under_root(&dec_root, "layers.0.self_attn.q_proj.input_scale");
                let input_scale_tensor = input_scale_tensor_owned.as_str();
                quote! {
                    if gw.contains(#input_scale_tensor) {
                        return false;
                    }
                }
            }
            _ => quote! {},
        };

    // FP8 blockwise disambiguation. Overlay fan-out may synthesize
    // both `fp8-*-per-tensor` and `fp8-block-*` variants for a single
    // dense base; they share the `.weight_scale` positive sniff. The
    // on-disk signal that distinguishes them is the scale tensor's
    // shape — per-tensor ships a scalar `[1]` or per-channel `[N, 1]`,
    // blockwise ships a 2-D `[ceil(N/bn), ceil(K/bk)]` with bk > 1.
    // Some blockwise repos name the tensor `.weight_scale_inv`
    // (DeepSeek-V3, Qwen3-MoE); its mere presence is a sufficient
    // block signal too. Without this, the alphabetically-earlier
    // per-tensor variant would win for a block checkpoint and
    // `Fp8Linear::load` would fail at runtime reading a 2-D scale
    // expecting a scalar.
    let block_disambiguation: TokenStream = match model.quantization.as_ref().map(|qc| &qc.method) {
        Some(crate::quantization::QuantMethod::Fp8 {
            block_size: Some(_),
            ..
        }) => {
            // MLA archs ship `q_a_proj` instead of `q_proj` — match
            // the leaf the fingerprint already chose above so V3 / K2
            // FP8-block fixtures aren't silently rejected.
            let inv_tensor = under_root(
                &dec_root,
                &format!("layers.{marker_layer}.{fp_leaf}.weight_scale_inv"),
            );
            let scale_tensor = under_root(
                &dec_root,
                &format!("layers.{marker_layer}.{fp_leaf}.weight_scale"),
            );
            let inv_tensor = inv_tensor.as_str();
            let scale_tensor = scale_tensor.as_str();
            quote! {
                // Block variant: accept if `.weight_scale_inv` exists,
                // or if `.weight_scale` is 2-D with more than one
                // column (the per-tensor and per-channel layouts have
                // `shape.len() == 1` or `shape[1] == 1` respectively).
                let __fp8_is_block = gw.contains(#inv_tensor)
                    || matches!(
                        gw.tensor_info(#scale_tensor),
                        Some((shape, _)) if shape.len() == 2 && shape[1] > 1,
                    );
                if !__fp8_is_block {
                    return false;
                }
            }
        }
        Some(crate::quantization::QuantMethod::Fp8 {
            block_size: None, ..
        }) => {
            let inv_tensor = under_root(
                &dec_root,
                &format!("layers.{marker_layer}.{fp_leaf}.weight_scale_inv"),
            );
            let scale_tensor = under_root(
                &dec_root,
                &format!("layers.{marker_layer}.{fp_leaf}.weight_scale"),
            );
            let inv_tensor = inv_tensor.as_str();
            let scale_tensor = scale_tensor.as_str();
            quote! {
                // Per-tensor variant: reject block checkpoints.
                if gw.contains(#inv_tensor) {
                    return false;
                }
                if let Some((shape, _)) = gw.tensor_info(#scale_tensor)
                    && shape.len() == 2
                    && shape[1] > 1
                {
                    return false;
                }
            }
        }
        _ => quote! {},
    };

    // The embedding tensor's on-disk path varies per arch — llama uses
    // `model.embed_tokens.weight`, ModernBERT uses
    // `model.embeddings.tok_embeddings.weight`. The manifest entry whose
    // shape is `[vocab_size | embed_vocab_size, hidden_size]` is the embedding table; use
    // its key (with `model.` prefix + `.weight` suffix) as the
    // fingerprint sniff. Fall back to the llama-style path when no
    // entry matches, preserving the previous behavior for any arch
    // whose manifest predates this generalization.
    let embed_role: &str = manifest
        .entries
        .iter()
        .find(|(_, shape)| {
            shape.len() == 2
                && matches!(&shape[0], crate::shape::Dim::Bound(s)
                    if s == "vocab_size" || s == "embed_vocab_size")
                && matches!(&shape[1], crate::shape::Dim::Bound(s) if s == "hidden_size")
        })
        .map_or("embed_tokens", |(k, _)| k.as_str());
    let embed_path = under_root(&dec_root, &format!("{embed_role}.weight"));
    let embed_path_lit = proc_macro2::Literal::string(embed_path.as_str());

    // Hidden-size shape gate for the embedding fingerprint sniff.
    // Three on-disk shapes for `embed_tokens`:
    //   * dense `[vocab, hidden]` — every non-affine variant, AND
    //     the older mlx-affine convention for untied checkpoints
    //     (e.g. Llama-3-8B-Instruct-4bit).
    //   * packed `[vocab, ceil(hidden*bits/32)]` (8 for bits=4) — every
    //     mlx-affine TIED checkpoint
    //     checkpoint (embed IS the quantized lm_head, e.g.
    //     Llama-3.2-{1B,3B}-4bit) PLUS untied checkpoints whose
    //     preset opted in via `quant_embed: true` (e.g.
    //     Llama-3.1-8B-Instruct-4bit under the
    //     `mlx-affine-b4-g64-qembed` preset).
    //
    // Per-variant the shape is unambiguous — we pick the single
    // expected shape from (quant method, tie_word_embeddings,
    // quantize_embed). The `.scales`/`.biases` sibling on layer.0
    // q_proj (mlx_marker_tensor below) disambiguates affine-vs-dense;
    // here we just need a precise embed-shape gate so a checkpoint
    // doesn't false-positive against the wrong affine sub-variant.
    let embed_expects_packed: bool = match model.lent_quantization().map(|qc| &qc.method) {
        Some(crate::quantization::QuantMethod::Mlx {
            quantize_embed,
            bits_overrides,
            per_module,
            ..
        }) => {
            // MLX mixed/dynamic (OptiQ) lists `embed_tokens` in the per-module
            // map at its own bits WITHOUT setting the `quantize_embed` preset
            // flag — so the fingerprint must also consider per-module membership,
            // else the embedded (non-preset) OptiQ variant computes a DENSE embed
            // shape, never matches the real 8-bit-packed embed, and OptiQ is
            // forced onto the preset hybrid variant. `storage_format_for_weight`
            // already quantizes the embed in that case; keep the two in agreement.
            // A `bits_overrides` entry naming the embed implies packed the same
            // way (gpt-oss's proper low-bit recipes ship a 4-bit embed over a
            // 2/3-bit default) — same agreement, same reason.
            // A non-empty per-module map is authoritative, exactly as `storage_format_for_weight`
            // reads it: the embedding is packed iff the map lists IT (not a `target_embed_tokens`
            // a draft head borrows).
            match per_module.is_empty() {
                false => (per_module.iter())
                    .any(|(k, _)| crate::quantization::names_embed(k, embed_role)),
                true => {
                    model.tie_word_embeddings
                        || *quantize_embed
                        || bits_overrides
                            .iter()
                            .any(|(s, _)| crate::quantization::names_embed(s, embed_role))
                }
            }
        }
        _ => false,
    };
    let embed_hidden_lit: TokenStream = match model.lent_quantization().map(|qc| &qc.method) {
        Some(method @ crate::quantization::QuantMethod::Mlx { .. }) if embed_expects_packed => {
            // Use the embed's OWN bits, not the section default: MLX
            // mixed/dynamic checkpoints (OptiQ) pack `embed_tokens` at
            // 8-bit (hidden/4) while the default is 4-bit (hidden/8).
            // Packed width follows the ceil(hidden*bits/32) law — bits=3
            // packs 8 elements per 3 bytes, so it is NOT hidden/(32/bits).
            let bits = crate::quantization::affine_embed_bits(method, embed_role).unwrap_or(4);
            let packed = (hidden_size * bits as u64).div_ceil(32) as usize;
            let lit = proc_macro2::Literal::usize_unsuffixed(packed);
            quote! { #lit }
        }
        _ => quote! { #hidden_lit },
    };
    let embed_shape_check: TokenStream = quote! {
        match gw.tensor_shape_any(#embed_path_lit) {
            Some(ref shape)
                if shape.len() >= 2
                    && shape[0] == #vocab_lit
                    && shape[1] == #embed_hidden_lit => {}
            _ => return false,
        }
    };

    quote! {
        /// Per-variant compile-time fingerprint check. See
        /// macro's `emit_fingerprint_check` for the rules.
        /// Backend-neutral — `gw` reads tensor shapes via the
        /// shared `GpuWeights` API, so the same body sniffs every target's checkpoints
        /// identically.
        pub fn fingerprint_matches(
            gw: &crate::__gpu::weights::GpuWeights,
            hf: ::scratchy_forward_compiler::HfFingerprint<'_>,
        ) -> bool {
            #embed_shape_check
            if !gw.contains(#last_tensor) {
                return false;
            }
            if gw.contains(#one_past_tensor) {
                return false;
            }
            if gw.contains(#opposite_tensor) {
                return false;
            }
            // BNB4 marker exclusion — reject dense/AWQ/GPTQ/CT
            // fingerprints when the checkpoint ships BNB4's
            // `.weight.absmax` sibling. The BNB4 variant itself
            // keys off this tensor in its suffix-based checks
            // above, so this exclusion runs only for non-BNB4
            // variants (empty for BNB4).
            #bnb4_marker_check
            // FP8 marker exclusion — reject dense/AWQ/GPTQ/CT/BNB4
            // fingerprints when the checkpoint ships FP8's
            // `.weight_scale` sibling. The FP8 variant itself keys
            // off `.weight_scale` as its positive suffix, so this
            // exclusion runs only for non-FP8 variants (empty for FP8).
            #fp8_marker_check
            // MLX-affine marker exclusion — every non-affine variant
            // rejects checkpoints that ship `.scales` on layer.0
            // q_proj. See `emit_fingerprint_check` for the rationale.
            #mlx_marker_check
            #qweight_shape_gate
            // Per-role affine bit widths — the only thing separating two
            // variants whose configs differ solely in `bits_overrides` /
            // `per_module` (qwen3.5 vs qwen3.6 35B-A3B). See
            // `emit_fingerprint_check`.
            #affine_bit_map_gate
            // An ungated bank's experts' input width — LatentMoE vs plain MoE.
            #expert_input_check
            #is_gguf_gate
            #g_idx_disambiguation
            #input_scale_disambiguation
            #block_disambiguation
            #max_pos_check
            #rope_scaling_check
            #rope_scaling_hash_check
            // RoPE base frequency — the only discriminator for several in-tree
            // variant groups (granite 3.0/3.1/3.3, phi-4 vs phi-4-reasoning),
            // which declare no `rope_scaling` and so are invisible to both
            // checks above. See `emit_fingerprint_check`.
            #rope_theta_check
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::graph::tests::layout_test_program;
    use crate::fixtures::{arch_configs, config_of, fuf_of, variant_of};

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
        let manifest = crate::weights_manifest::load_or_empty(&arch_configs(arch))
            .expect("load weights manifest");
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

    /// The emitted body for one Nemotron-H variant, rows as given.
    fn nemotron_fingerprint(
        arch: &str,
        model: &crate::config::ModelParams,
        rows: &[(String, u32, u32)],
    ) -> String {
        let manifest =
            crate::weights_manifest::load_or_empty(&arch_configs(arch)).expect("manifest");
        let (program, fuf) = fuf_of(arch, model);
        let probe = expert_input_probe(&program, &fuf, model);
        emit_fingerprint_check(model, &manifest, 1, rows, probe.as_ref()).to_string()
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
        let manifest =
            crate::weights_manifest::load_or_empty(&arch_configs(arch)).expect("manifest");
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
        let manifest = crate::weights_manifest::load_or_empty(&arch_configs(arch))
            .expect("load weights manifest");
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
}
