// SPDX-License-Identifier: Apache-2.0
use super::*;

/// How the `Weights::load` method constructs a field from safetensors.
#[derive(Clone)]
pub(in crate::codegen) enum FieldLoad {
    /// `Embedding::load(gw, prefix)`.
    Embedding(String),
    /// MLX-affine int4 quantized embedding. Reads
    /// `<prefix>.{weight,scales,biases}` and CPU-dequantizes to BF16
    /// at load time so the rest of the forward path sees a normal
    /// dense embedding. Used by every `mlx-community/*-4bit` checkpoint
    /// in the int4 mandate's coverage matrix — they all ship the
    /// embedding as an affine triple,
    /// with the sole exception of Gemma-3-MM's language-model
    /// embedding (Gemma-3-MM is currently absent from the int4 P2
    /// gate). `group_size` / `bits` are taken from `quantization_config`
    /// at compile time. Emits `Embedding::load_affine_dequant`.
    EmbeddingAffine {
        prefix: String,
        group_size: u32,
        bits: u32,
    },
    /// Affine-quant embedding loaded into a DENSE `Embedding` by host/CPU
    /// dequant: `Embedding::load_affine_dequant(gw, prefix, group_size, bits)`.
    /// Chosen when the embed ACCESSOR is a dense `Embedding` (not the
    /// `AffineQuantEmbedding`) yet the on-disk storage is Affine — the
    /// storage-agnostic path `EmbedRefImpl` takes on a host-dequant target (the
    /// host worker dequantizes the embed weight), so the loaded field type matches the
    /// dense accessor. Distinct from [`Self::EmbeddingAffine`], which keeps the
    /// packed `AffineQuantEmbedding` for a fused gather+dequant kernel.
    EmbeddingAffineDequant {
        prefix: String,
        group_size: u32,
        bits: u32,
    },
    /// `RmsNorm::load(gw, prefix, eps)`. `eps` is baked in from the
    /// model config (`rms_norm_eps`).
    RmsNorm(String, f32),
    /// `LayerNorm::load(gw, prefix, eps)` — pulls `<prefix>.weight` AND
    /// optional `<prefix>.bias`. Used by `MeanSubRmsNormBiasAddImpl`
    /// (encoder models like ModernBERT, vision towers like Qwen2-VL).
    LayerNorm(String, f32),
    /// `GatedDeltaNetLayer::load(gw, prefix)` — pulls the 4 GDN
    /// per-layer weights `<prefix>.{conv1d.weight, A_log, dt_bias,
    /// norm.weight}`. `prefix` is the `linear_attn` prefix for the layer.
    /// Used by `GatedDeltaNetImpl` (Qwen3.5 / Qwen3-Next linear layers).
    GatedDeltaNet(String),
    /// `LinearLayer::load_dense(gw, prefix)`.
    LinearDense(String),
    /// `LinearLayer::load_dense_concat(gw, &[prefix0, prefix1, ...], stream)`.
    LinearConcat(Vec<String>),
    /// MLX-affine int4 quantized linear, single source.
    /// `group_size` and `bits` come from `quantization_config`. Under
    /// INT4 P2 emits `LinearLayer::load_affine_dequant_as_dense`
    /// (CPU dequant at load → Dense BF16). Under P3 will flip to
    /// `LinearLayer::load_affine_quant` for forward-time qmv.
    LinearAffine {
        prefix: String,
        group_size: u32,
        bits: u32,
        /// In-features (K) the arch manifest declares for this linear.
        /// The loader asserts the on-disk packed `.weight` width is
        /// `ceil(K*bits/32)`, rejecting a checkpoint quantized at different
        /// bits/group_size than this build's preset (else geometry is
        /// silently mis-derived from the on-disk shape).
        in_features: u32,
    },
    /// Fused-concat MLX-affine int4 quantized linear.
    /// `gate_proj` + `up_proj` (and q/k/v) ship as separate affine
    /// triples in mlx-community 4bit repos; the forward DSL fuses
    /// them into one `gate_up_proj` / `qkv_proj` linear so the
    /// `FusedGateUpSiluMul` impl pool matches the standard pattern.
    /// Emits `LinearLayer::load_affine_dequant_concat_as_dense`
    /// (CPU dequant per prefix, byte-concat along dim 0, alloc once).
    LinearAffineConcat {
        prefixes: Vec<String>,
        group_size: u32,
        bits: u32,
        /// Shared in-features (K) across the fused sources (gate_up / qkv all
        /// share K). The loader asserts each prefix's on-disk packed
        /// `.weight` width is `ceil(K*bits/32)`. See [`FieldLoad::LinearAffine`].
        in_features: u32,
    },
    /// One MLX-affine linear whose rows are several on-disk projections' rows in order, kept
    /// packed (weights.json `__packed_concats__`: Splash's fused QKV). Emits
    /// `LinearLayer::load_affine_quant_rows_concat`.
    LinearAffineRowConcat {
        prefixes: Vec<String>,
        group_size: u32,
        bits: u32,
        in_features: u32,
    },
    /// NVFP4 int4 quantized linear, single source. Emits
    /// `LinearLayer::load_nvfp4_quant` (forward-time `nvfp4_qmv` /
    /// `nvfp4_qmm_t`). `group_size` from `quantization_config` (16);
    /// bits is always 4.
    LinearNvfp4 { prefix: String, group_size: u32 },
    /// Fused-concat NVFP4 int4 quantized linear. `qkv_proj`
    /// / `gate_up_proj` ship as separate NVFP4 triples in ModelOpt
    /// checkpoints; the forward DSL fuses them. Emits
    /// `LinearLayer::load_nvfp4_quant_concat` (per-prefix fold, byte-
    /// concat packed weight + folded scales along dim 0). Concat is
    /// valid because each projection's global scale is folded into its
    /// per-group F16 scales before concatenation.
    LinearNvfp4Concat {
        prefixes: Vec<String>,
        group_size: u32,
    },
    /// `LinearLayer::load_raw(gw, key)` — reads `<key>` verbatim
    /// (no `.weight` / `.bias` suffix). Used for `nn.Parameter` weights
    /// (e.g. Gemma3 MM projector's `mm_input_projection_weight`) declared
    /// in the per-arch manifest with `kind: "raw_linear"`. Single-source
    /// only; fused-concat raw-linear isn't a real PyTorch shape and would
    /// be a manifest authoring error.
    RawLinear(String),
    /// A plain dense GpuTensor read verbatim via `gw.take` (the on-disk key is `<prefix>` itself —
    /// an `nn.Parameter`, like [`Self::RawLinear`]): gpt-oss's per-layer attention sinks, a
    /// DFlash2 drafter's per-layer convolution base kernels and its selector's codebooks. Never
    /// quantized, so [`affine_tensors_of`] lists no row for it.
    RawTensor(String),
    /// The model has `tie_word_embeddings: true`: `lm_head` shares
    /// its weight with `embed_tokens`. No safetensors read — build
    /// the `LinearLayer` from the already-loaded embedding field
    /// whose name is carried here.
    ///
    /// `affine` captures whether the source embedding is MLX-affine
    /// quantized (P6). When `Some((group_size, bits))`, the lm_head
    /// emits `LinearLayer::AffineQuant(...)` reading the embed's
    /// packed buffers; when `None`, it emits the legacy
    /// `LinearLayer::Dense(Linear::new(embed.weight, None))`.
    LinearTiedToEmbedding {
        embed_ident: syn::Ident,
        affine: Option<(u32, u32)>,
    },
    /// 4-bit packed INT4 linear that feeds a Marlin GEMM. Single-
    /// source (one prefix) or fused (multiple prefixes concat along
    /// dim N → one wider `MarlinLinear`). `format` selects the
    /// on-disk convention (AWQ vs GPTQ); only the loader fn name
    /// and a couple of storage-specific args (`desc_act` for GPTQ)
    /// vary, so a single arm emits both. Emits
    /// `MarlinLinear::load_{awq,gptq}[_concat]` against the
    /// ambient `__marlin_ws` / `__device_id` bindings that
    /// [`emit_weights_struct`] plants at the top of `Weights::load`
    /// when any Marlin accessor is present.
    MarlinLinear { prefixes: Vec<String> },
    /// BitsAndBytes 4-bit packed linear. Single prefix
    /// (`Bnb4bitLinear::load`) or fused across several
    /// (`Bnb4bitLinear::load_concat` — packed nibbles + absmax
    /// byte-concat along the N axis). Consumes the shared
    /// `__bnb_code` + `__bnb_scratch` bindings the
    /// [`emit_weights_struct`] prelude plants when any BNB4
    /// accessor is present.
    Bnb4Linear {
        prefixes: Vec<String>,
        /// Per-shard output dims — `sum()` is the fused
        /// `out_features` the loader hands to `Bnb4bitLinear`.
        /// Single-prefix loads carry one entry.
        out_features_per_shard: Vec<u32>,
        in_features: u32,
        blocksize: u32,
    },
    /// FP8 E4M3 linear. Single prefix (`Fp8Linear::load`) or fused
    /// across several (`Fp8Linear::load_concat` — max-scale merge,
    /// per Python vLLM's `requantize_with_max_scale`). The loader
    /// reads shapes + scale layout from the on-disk tensors so it
    /// handles per-tensor dynamic, per-channel, and online-quant
    /// (BF16 checkpoint) paths from the same arm. `output_dtype`
    /// is threaded in via the `__fp8_dtype` prelude binding.
    Fp8Linear { prefixes: Vec<String> },
    /// FP8 E4M3 blockwise-quantized linear (DeepSeek-V3-style 128×128
    /// block scales). Single prefix (`Fp8BlockLinear::load`) or fused
    /// across several (`Fp8BlockLinear::load_concat` — concat FP8
    /// weight and 2-D block-scale shards along N). Shares the
    /// `__fp8_dtype` prelude binding with `FieldLoad::Fp8Linear`.
    Fp8BlockLinear { prefixes: Vec<String> },
    /// DeepSeek V2/V3 MoE layer. One field per layer index; each
    /// calls `DeepSeekV2MoELayer::load` with the per-arch constants
    /// baked in as literals.
    DeepSeekV2Moe {
        prefix: String,
        n_routed_experts: usize,
        n_shared_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        hidden_size: usize,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        /// True when `scoring_func="sigmoid"` + `topk_method="noaux_tc"` (DeepSeek V3 / Kimi K2).
        use_sigmoid: bool,
        /// Number of expert groups for grouped top-k (V3/Kimi K2). 0 = flat top-k.
        n_expert_group: usize,
        /// Number of groups to select in the first-stage grouped top-k. 0 = disabled.
        topk_group: usize,
    },
    /// FP8 blockwise-quantized analog of `DeepSeekV2Moe` — DeepSeek-V3
    /// official 671B and Kimi K2 official checkpoints.
    DeepSeekV2Fp8BlockMoe {
        prefix: String,
        n_routed_experts: usize,
        n_shared_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        hidden_size: usize,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        use_sigmoid: bool,
        n_expert_group: usize,
        topk_group: usize,
    },
    /// GGML/GGUF analog of `DeepSeekV2Moe` — V2-Lite, Moonlight, K2 GGUFs.
    /// Calls `DeepSeekV2GgmlMoELayer::load_gguf` with the same per-arch
    /// constants. Expert weights stay quantized end-to-end.
    DeepSeekV2GgmlMoe {
        prefix: String,
        n_routed_experts: usize,
        n_shared_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        hidden_size: usize,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        use_sigmoid: bool,
        n_expert_group: usize,
        topk_group: usize,
    },
    /// Mixtral-style fused MoE — no shared expert. Dispatches to
    /// `FusedMoELayer::load` (Dense BF16 expert weights, cuda) or
    /// `FusedMoELayer::load_affine` (MLX-affine int4 expert weights,
    /// on device) based on `affine`. Mixtral uses HF's
    /// `block_sparse_moe.experts.{e}.{w1,w2,w3}` layout.
    FusedMoe {
        prefix: String,
        num_experts: usize,
        top_k: usize,
        intermediate_size: usize,
        hidden_size: usize,
        /// `Some((group_size, bits))` when the macro detected
        /// MLX-affine `StorageFormat::Mlx` on the MoE source weight — emits
        /// the `load_affine` call site, `bits` each routed-expert
        /// projection's own width. `None` → Dense BF16 path → cuda
        /// `load` call site.
        affine: Option<(u32, crate::quantization::ExpertBits)>,
        /// Bit-width for the router `{prefix}.gate` dequant, resolved
        /// from the affine preset's `bits_overrides` (mlx MoE presets
        /// quantize the router gate at 8-bit while experts stay 4-bit).
        /// `None` when `affine` is, or when an MLX per-module map leaves
        /// the router dense (Nemotron-H); the section default when no
        /// override matches.
        gate_bits: Option<u32>,
    },
    /// Qwen-MoE-style fused MoE + shared expert. Cuda Dense via
    /// `SharedFusedMoELayer::load`, MLX-affine int4 via
    /// `SharedFusedMoELayer::load_affine`. Qwen2-MoE / Qwen3-MoE use
    /// HF's `experts.{e}.{gate,up,down}_proj` naming.
    SharedFusedMoe {
        prefix: String,
        num_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        shared_expert_intermediate_size: usize,
        hidden_size: usize,
        /// `Some((group_size, bits))` when MLX-affine — see
        /// [`FieldLoad::FusedMoe::affine`].
        affine: Option<(u32, crate::quantization::ExpertBits)>,
        /// Router `{prefix}.gate` dequant bit-width — see
        /// [`FieldLoad::FusedMoe::gate_bits`].
        gate_bits: Option<u32>,
    },
    /// Gemma-4 router bundle (`GemmaMoe` op, base `router`). Dispatches to
    /// `GemmaRouterLayer::load`. The router's storage is resolved through
    /// `affine_role_widths` on the accessor's `{prefix}.proj` role — the same
    /// law the fingerprint's affine bit map uses — never defaulted: the
    /// backends used to bake an 8 no config stated, which left the variant's
    /// bit map silently disagreeing with the tensor the loader would read
    /// (#202), and the default kept fabricating an affine row for checkpoints
    /// whose router is DENSE — the RedHatAI FP8 26b lists `router.proj` in
    /// its own ignore list — so the fingerprint demanded `.scales` no such
    /// checkpoint ships and refused the only cached 26b FP8 weights at load.
    GemmaRouter {
        prefix: String,
        num_experts: usize,
        hidden_size: usize,
        /// `Some((group_size, bits))` when `router.proj` is MLX-affine — see
        /// [`FieldLoad::FusedMoe::affine`]. `None` when the merged config
        /// leaves it dense (fp8 checkpoints that skip the router, verbatim
        /// bf16): the loader takes the bf16 `router.proj.weight` verbatim.
        affine: Option<(u32, u32)>,
    },
    /// Gemma-4 SwitchGLU experts bundle (`GemmaMoe` op, base
    /// `experts.switch_glu`). Dispatches to `SwitchGluExpertsLayer::load`
    /// Always MLX-affine int4 (`group_size`, `bits`).
    GemmaSwitchGlu {
        prefix: String,
        num_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        hidden_size: usize,
        group_size: u32,
        bits: u32,
    },
    /// gpt-oss fused MoE bundle (`GptOssMoe` op, base `mlp`). Dispatches
    /// to `GptOssMoELayer::load`. One bundle carries the
    /// affine router gate at `{prefix}.router` (dequantized at
    /// `gate_bits` — gpt-oss-2Bit quantizes the router at the preset's
    /// own width), the F32 router bias, the pre-stacked affine experts,
    /// and the per-expert SwiGLU-OAI linear biases.
    GptOssMoe {
        prefix: String,
        num_experts: usize,
        top_k: usize,
        intermediate_size: usize,
        hidden_size: usize,
        /// The experts' storage (MLX-affine or MXFP4) — `None` tolerated for the dense/verbatim
        /// config (never runtime-selected).
        experts: Option<scratchy_tensors::Codes>,
        /// Router `{prefix}.router`'s storage, resolved through `affine_role_widths` like every
        /// other affine role — see [`FieldLoad::FusedMoe::gate_bits`] — else the experts' own.
        /// The gpt-oss path names the gate `router`, not `gate`; a module map may store it apart
        /// from the experts (an MLX-affine router at 64 over MXFP4 experts at 32).
        router: Option<scratchy_tensors::Codes>,
    },
}

/// The MLX-affine `.weight` tensors this field load will read, each paired with
/// the `(bits, group_size)` THE LOAD CALL IS GIVEN.
///
/// ⛔ SINGLE SOURCE OF TRUTH for the fingerprint's affine bit table. The widths
/// are read straight off the `FieldLoad` the loader is about to be handed — not
/// re-derived — so the compiled fingerprint cannot claim a width the loader
/// won't use. A second resolver that merely *agreed* in the cases we tested is
/// what made #202's gate need a hand-maintained patch table for Gemma-4's
/// router.
///
/// Names are exact on-disk paths (the prefixes are layer-0 concrete, the same
/// ones `layer_templated_prefix_expr` templates for the load calls), so the
/// runtime does equality, never suffix matching: `mlp.gate_proj` can never
/// collide with `switch_mlp.gate_proj`.
///
/// Only tensors whose width this function can state are listed. Unlisted
/// tensors are simply not checked.
///
/// ⚠️ RESIDUAL RISK, now scoped: the GATED routed-expert stacks of the SHARED
/// MoE bundles are NOT listed (an ungated bank's are — see the arm).
/// `switch_mlp.{gate,up,down}_proj`, Mixtral's
/// `w1/w2/w3` and `GemmaSwitchGlu`'s sub-leaves are named inside the backend
/// loaders, not here, so this function cannot state their on-disk paths
/// without duplicating that naming — which is the duplication the whole
/// design exists to remove. The consequence is explicit: for those bundles
/// the expert-bit axis has NO fingerprint coverage, so a #202-class
/// divergence in EXPERT widths (rather than the router gates') would still
/// mis-select and surface down in the dequant path. No in-tree pair of
/// presets for those arches agrees on every listed width while differing in
/// expert bits, so the omission cannot bite today. `GptOssMoe` DOES list its
/// expert stacks (the macro states those leaf names — see the arm): its
/// b2-attn4/b3-attn4 preset pair agrees on attention, router and embed
/// widths and differs ONLY in expert bits, so the rows are load-bearing.
pub(in crate::codegen) fn affine_tensors_of(fl: &FieldLoad) -> Vec<(String, u32, u32)> {
    let one = |p: &str, bits: u32, gs: u32| vec![(format!("{p}.weight"), bits, gs)];
    match fl {
        FieldLoad::EmbeddingAffine {
            prefix,
            group_size,
            bits,
            ..
        }
        | FieldLoad::EmbeddingAffineDequant {
            prefix,
            group_size,
            bits,
            ..
        }
        | FieldLoad::LinearAffine {
            prefix,
            group_size,
            bits,
            ..
        } => one(prefix, *bits, *group_size),
        FieldLoad::LinearAffineConcat {
            prefixes,
            group_size,
            bits,
            ..
        }
        | FieldLoad::LinearAffineRowConcat {
            prefixes,
            group_size,
            bits,
            ..
        } => prefixes
            .iter()
            .map(|p| (format!("{p}.weight"), *bits, *group_size))
            .collect(),
        // MoE router gate: `gate_bits` is what the `load_affine` call receives
        // for `{prefix}.gate`, and it is the role qwen3.5 and qwen3.6 disagree
        // about. A gated routed stack under the same prefix is omitted (see the
        // fn doc). An UNGATED stack is listed: its loader reads exactly the
        // pre-stacked `switch_mlp.fc1` / `fc2` (mlx `SwitchMLP` — no per-expert
        // layout exists for it), so this function can state them, and they are
        // load-bearing — Nemotron-3-Super's OptiQ map and a uniform 4-bit one
        // agree on every other width and differ in the experts' alone.
        FieldLoad::FusedMoe {
            prefix,
            affine: Some((group_size, bits)),
            gate_bits,
            ..
        }
        | FieldLoad::SharedFusedMoe {
            prefix,
            affine: Some((group_size, bits)),
            gate_bits,
            ..
        } => {
            let mut rows = match gate_bits {
                Some(b) => one(&format!("{prefix}.gate"), *b, *group_size),
                None => Vec::new(),
            };
            if let crate::quantization::ExpertBits::Ungated { .. } = bits {
                for (leaf, b) in bits.leaves() {
                    rows.push((format!("{prefix}.switch_mlp.{leaf}.weight"), b, *group_size));
                }
            }
            rows
        }
        FieldLoad::GemmaRouter {
            prefix,
            affine: Some((group_size, bits)),
            ..
        } => one(&format!("{prefix}.proj"), *bits, *group_size),
        // gpt-oss router gate: `gate_bits` is what the load call dequantizes
        // `{prefix}.router` at. The expert stacks under `{prefix}.experts`
        // ARE listed — unlike the other MoE bundles, the macro states their
        // on-disk leaf names here because it constructs the very load call
        // that reads them. They are not optional: the b2-attn4 and b3-attn4
        // presets agree on every OTHER fingerprinted width (attention 4,
        // router 8, embed/lm_head 4), so the expert bits are the only row
        // that separates the two variants — without it whichever variant is
        // consulted first claims the other's checkpoint and dies in the
        // loader's packed-width assert (#316).
        FieldLoad::GptOssMoe {
            prefix,
            experts: Some(codes),
            router: Some(router),
            ..
        } => {
            let mut rows = one(&format!("{prefix}.router"), router.bits(), router.group());
            // The experts' rows are MLX-affine widths: an MXFP4 bank is no affine row.
            if codes.is_affine() {
                for proj in ["gate_proj", "up_proj", "down_proj"] {
                    rows.push((
                        format!("{prefix}.experts.{proj}.weight"),
                        codes.bits(),
                        codes.group(),
                    ));
                }
            }
            rows
        }
        _ => Vec::new(),
    }
}

/// Collapse exact per-layer affine rows into one row per role wherever every
/// layer agrees on `(bits, group_size)`, by replacing the layer index with `*`.
///
/// Keeps the table at one row per role for a uniform checkpoint (17 for
/// qwen3.5, not 40 x 17) while staying exact: a role whose width VARIES by layer
/// — MLX mixed/dynamic, i.e. OptiQ — keeps its concrete per-layer rows, because
/// starring it would claim layer 0's width for all 40 layers.
pub(in crate::codegen) fn compress_affine_rows(
    rows: Vec<(String, u32, u32)>,
) -> Vec<(String, u32, u32)> {
    /// Replace a path's layer index with `*`. The FIRST all-digits segment is
    /// the layer slot (`model.layers.7.…`, `visual.blocks.7.…`); rows arrive one
    /// per concrete layer, so this must match any index, not just layer 0.
    fn starred(name: &str) -> Option<String> {
        let segments: Vec<&str> = name.split('.').collect();
        let at = segments
            .iter()
            .position(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))?;
        let mut out = segments;
        out[at] = "*";
        Some(out.join("."))
    }
    let mut widths: std::collections::BTreeMap<String, std::collections::BTreeSet<(u32, u32)>> =
        Default::default();
    for (name, bits, gs) in &rows {
        if let Some(pat) = starred(name) {
            widths.entry(pat).or_default().insert((*bits, *gs));
        }
    }
    let mut out: Vec<(String, u32, u32)> = Vec::new();
    for (name, bits, gs) in rows {
        match starred(&name) {
            // One width across every layer of this role — one starred row.
            Some(pat) if widths.get(&pat).is_some_and(|w| w.len() == 1) => {
                if !out.iter().any(|(n, _, _)| *n == pat) {
                    out.push((pat, bits, gs));
                }
            }
            // Per-layer variation, or not layered at all — keep it concrete.
            _ => out.push((name, bits, gs)),
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Per-storage-format parameters carried on a [`FieldLoad::MarlinLinear`].
/// `group_size` lives on the outer struct because both formats share
/// it; the enum captures the storage-specific bits.
#[derive(Clone, Copy, Debug)]
enum MarlinFormat {
    Awq,
    Gptq {
        /// Mirrors `quantization_config.desc_act`. `true` ⇒ loader
        /// reads `.g_idx`, argsort-permutes, and hands sort_indices
        /// to `gptq_repack_into` so same-group columns are
        /// contiguous post-repack.
        desc_act: bool,
        /// On-disk layout — `Qweight` for AutoGPTQ native
        /// (`.qweight [K/8, N]` + `.scales [num_groups, N]`) or
        /// `WeightPacked` for compressed-tensors repack
        /// (`.weight_packed [N, K/8]` + `.weight_scale [N,
        /// num_groups]`). The loader transposes CT tensors before
        /// `gptq_repack_into`, so the downstream kernel path is
        /// identical regardless of which layout this variant came
        /// from.
        layout: crate::quantization::GptqLayout,
    },
}

/// MoE config bits shared by `DeepSeekV2Moe` and `DeepSeekV2Fp8BlockMoe`
/// FieldLoad variants. Reads the per-variant config JSON once and falls
/// back to the model's `bounds` / `scalars` map when a key is absent.
struct DeepSeekMoeCfg {
    n_routed_experts: usize,
    n_shared_experts: usize,
    top_k: usize,
    moe_intermediate_size: usize,
    hidden_size: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    use_sigmoid: bool,
    n_expert_group: usize,
    topk_group: usize,
}

/// A fused-MoE accessor's affine plan: `(group_size, each routed-expert projection's width)`
/// when its bundle is MLX-affine, and the router gate's own width — `None` when the bundle is
/// dense, or when an MLX per-module map leaves the router dense. Resolved at the accessor's own
/// layer (per-layer expert bits under OptiQ), through the ONE per-projection resolver
/// [`crate::quantization::affine_moe_expert_bits`], in the expert body the config declares.
fn moe_affine_plan(
    program: &Program,
    fuf: &Fuf,
    model: &ModelParams,
    prefix: &str,
    accessor: &WeightAccessor,
) -> (Option<(u32, crate::quantization::ExpertBits)>, Option<u32>) {
    use crate::quantization::ExpertBits;
    let (src, idx) = accessor.source_weights[0];
    let Some((group_size, bits)) =
        crate::quantization::storage_format_for_weight(program, fuf, src, idx, model).affine()
    else {
        return (None, None);
    };
    let body = crate::config::expert_body(&model.expert_activation).unwrap_or_else(|act| {
        panic!(
            "{}: the config declares expert activation `{act}`, which no expert body realizes",
            model.name
        )
    });
    let method = model.quantization.as_ref().map(|qc| &qc.method);
    let resolved = method
        .and_then(|m| crate::quantization::affine_moe_expert_bits(program, m, prefix, idx, body));
    let expert = resolved.unwrap_or(match body {
        scratchy_subtile::subtile_ir::ExpertBody::Gated(_) => ExpertBits::Gated {
            gate: bits,
            up: bits,
            down: bits,
        },
        scratchy_subtile::subtile_ir::ExpertBody::Ungated(_) => ExpertBits::Ungated {
            fc1: bits,
            fc2: bits,
        },
    });
    // The mlx MoE presets quantize `{prefix}.gate` at 8-bit while experts stay 4-bit — via
    // preset `bits_overrides` OR (OptiQ) the per-module map, which `affine_role_bits` honors
    // both of (a router the map does not list is dense).
    let gate_path = format!("{prefix}.gate");
    let gate_bits =
        method.and_then(|m| crate::quantization::affine_role_bits(program, m, &gate_path, idx));
    (Some((group_size, expert)), gate_bits)
}

/// A bundle loader's dims, each its derived role's (`bundles::derive`, from the op that reads the
/// bundle and the model's config) evaluated under the model's bounds: the bake emits them as the
/// loader's constants, the same bundle rustc typed against the ops (`typed_shapes`) and the tests
/// hold to the checkpoints (`every_derived_bundle_is_its_checkpoints`).
#[derive(Clone, Copy, Debug)]
struct BundleDims {
    /// A router's `[width, experts]` (a scaled router's projection's).
    router: Option<(usize, usize)>,
    /// An expert bank's `[experts, width, inner]` (its up projection's).
    bank: Option<(usize, usize, usize)>,
    /// The shared experts' total inner width, if the bundle holds them.
    shared: Option<usize>,
}

impl BundleDims {
    /// The bundle `accessor` reads (its one source weight's), derived.
    fn of(accessor: &WeightAccessor, program: &Program, model: &ModelParams) -> Self {
        let (src, _) = accessor.source_weights[0];
        let path = program.weights.path(src).join(".");
        let config = crate::bundles::BundleConfig {
            bounds: &model.bounds,
            activation: &model.expert_activation,
        };
        let derived = crate::bundles::derive(program, &config)
            .unwrap_or_else(|e| panic!("`{}`: its bundles: {e}", model.source_stem));
        let bundle = derived.get(&path).unwrap_or_else(|| {
            panic!(
                "accessor `{}`: `{path}` is no bundle an op reads whole, to size its loader by",
                accessor.name
            )
        });
        use crate::bundles::BundleRole as R;
        let role = |role: R| -> Option<Vec<usize>> {
            let at = bundle.kind.roles().iter().position(|r| *r == role)?;
            let dims = (bundle.roles[at].iter())
                .map(|d| {
                    let v = crate::shape::eval_closed_dim(d, &model.bounds).unwrap_or_else(|| {
                        panic!(
                            "`{path}.{}`: {d:?} names a bound `{}` lacks",
                            role.name(),
                            model.source_stem
                        )
                    });
                    v as usize
                })
                .collect();
            Some(dims)
        };
        let pair = |s: Vec<usize>| (s[0], s[1]);
        Self {
            router: (role(R::Router))
                .or_else(|| role(R::GptOssRouter))
                .or_else(|| role(R::Proj))
                .map(pair),
            bank: role(R::Up).map(|s| (s[0], s[1], s[2])),
            shared: role(R::SharedGate).map(|s| s[1]),
        }
    }

    fn router(self, accessor: &WeightAccessor) -> (usize, usize) {
        (self.router)
            .unwrap_or_else(|| panic!("accessor `{}`: its bundle has no router", accessor.name))
    }

    fn bank(self, accessor: &WeightAccessor) -> (usize, usize, usize) {
        (self.bank).unwrap_or_else(|| {
            panic!(
                "accessor `{}`: its bundle has no expert bank",
                accessor.name
            )
        })
    }
}

/// The experts a token routes to (`num_experts_per_tok`): routing, a model bound.
fn routed_top_k(model: &ModelParams) -> usize {
    let k = model.bounds.get("num_experts_per_tok").unwrap_or_else(|| {
        panic!(
            "model `{}` states no `num_experts_per_tok` for its MoE",
            model.source_stem
        )
    });
    *k as usize
}

/// A DeepSeek MoE loader's constants: its dims from its derived bundle ([`BundleDims`]), its
/// routing knobs (`norm_topk_prob`, `routed_scaling_factor`, the scoring, the expert groups) from
/// the model's config, read at expansion.
fn read_deepseek_moe_cfg(
    model: &ModelParams,
    dims: BundleDims,
    accessor: &WeightAccessor,
) -> DeepSeekMoeCfg {
    let src = std::fs::read_to_string(&model.source_path).unwrap_or_default();
    let v: serde_json::Value = serde_json::from_str(&src).unwrap_or(serde_json::Value::Null);
    let (hidden_size, n_routed_experts) = dims.router(accessor);
    let (_, _, moe_intermediate_size) = dims.bank(accessor);
    // The shared experts' total inner width is that many experts' inner widths.
    let shared = dims.shared.unwrap_or_else(|| {
        panic!(
            "accessor `{}`: a DeepSeek MoE bundle holds shared experts",
            accessor.name
        )
    });
    assert!(
        shared.is_multiple_of(moe_intermediate_size),
        "accessor `{}`: shared width {shared} is no whole number of {moe_intermediate_size}-wide experts",
        accessor.name
    );
    let n_shared_experts = shared / moe_intermediate_size;
    let top_k = routed_top_k(model);
    let norm_topk_prob = v
        .get("norm_topk_prob")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    let routed_scaling_factor = v
        .get("routed_scaling_factor")
        .and_then(|x| x.as_f64())
        .map(|x| x as f32)
        .unwrap_or_else(|| {
            model
                .scalars
                .get("routed_scaling_factor")
                .copied()
                .unwrap_or(1.0) as f32
        });
    let use_sigmoid = v
        .get("scoring_func")
        .and_then(|x| x.as_str())
        .map(|s| s == "sigmoid")
        .unwrap_or(false)
        && v.get("topk_method")
            .and_then(|x| x.as_str())
            .map(|s| s == "noaux_tc")
            .unwrap_or(false);
    let n_expert_group = v
        .get("n_group")
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .unwrap_or(0);
    let topk_group = v
        .get("topk_group")
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .unwrap_or(0);
    DeepSeekMoeCfg {
        n_routed_experts,
        n_shared_experts,
        top_k,
        moe_intermediate_size,
        hidden_size,
        norm_topk_prob,
        routed_scaling_factor,
        use_sigmoid,
        n_expert_group,
        topk_group,
    }
}

/// Guard G5b: uniform actionable error for a storage-gated weight-load
/// arm whose accessor requires a specific on-disk storage the resolved
/// weight doesn't have. Names the config (`model.source_stem`) and the
/// offending accessor so the next person knows instantly WHICH config
/// variant (verbatim vs quantized) and WHICH weight slot tripped it —
/// the old `custom attribute panicked` text named neither. The five
/// storage-gated panics (Marlin/Bnb4/Fp8/AffineQuantEmbedding/
/// LinearAffine) route through here; they stay HARD ERRORS because their
/// matchers gate on storage, so a Dense source provably can't select
/// them — reaching the panic means a real matcher or manifest bug.
fn storage_requirement_error(
    model: &ModelParams,
    accessor: &WeightAccessor,
    required: &str,
    got: &str,
) -> String {
    format!(
        "[weights] config `{stem}`: accessor `{acc}` requires {required} weight storage, \
         but its source resolves to {got}. If this accessor is selected by an op (not by \
         storage) and the Dense/verbatim config legitimately can't run this specialization on \
         this backend, tolerate Dense and default the params (see the GemmaMoe arm); otherwise \
         the solver picked a quant impl for a dense weight (matcher bug) or the weights manifest \
         mis-declares this tensor's storage.",
        stem = model.source_stem,
        acc = accessor.name,
    )
}

/// Did the solver keep the `embed_tokens` of `accessors` as the packed `AffineQuantEmbedding`
/// (a fused gather+dequant kernel reads) or dequantize it to a dense `Embedding` (the host-dequant path)?
/// A tied `lm_head` follows that representation.
pub(in crate::codegen) fn embed_is_affine_repr(accessors: &[WeightAccessor]) -> bool {
    accessors.iter().any(|a| {
        let n = a.name.to_string();
        (n == "embed_tokens" || n.ends_with("_embed_tokens"))
            && a.rust_type
                .to_string()
                .replace(' ', "")
                .contains("AffineQuantEmbedding")
    })
}

/// The MLX-affine codes, `(bits, group)`, a field loaded by `plan` keeps packed on device: a
/// single-source or row-concatenated affine linear's, a tied head's over a packed embedding, and
/// that packed embedding's. `None` for any other load — the affine sources fused at load are
/// dequantized to one dense weight.
pub(in crate::codegen) fn packed_affine_codes(plan: &FieldLoad) -> Option<(u32, u32)> {
    match *plan {
        FieldLoad::LinearAffine {
            group_size, bits, ..
        }
        | FieldLoad::LinearAffineRowConcat {
            group_size, bits, ..
        }
        | FieldLoad::LinearTiedToEmbedding {
            affine: Some((group_size, bits)),
            ..
        }
        | FieldLoad::EmbeddingAffine {
            group_size, bits, ..
        } => Some((bits, group_size)),
        _ => None,
    }
}

/// Distill a `WeightAccessor` into its field-load plan. Uses the
/// accessor's declared `rust_type` + `source_weights` and the
/// model's config (for `rms_norm_eps` / `tie_word_embeddings`).
pub(in crate::codegen) fn plan_field_load(
    accessor: &WeightAccessor,
    program: &Program,
    fuf: &Fuf,
    model: &ModelParams,
    manifest: &crate::weights_manifest::WeightsManifest,
    // Whether the `embed_tokens` accessor the solver picked is the packed
    // `AffineQuantEmbedding` representation (a fused gather+dequant kernel reads) vs a
    // dense `Embedding` (the host-dequant path). A tied `lm_head`
    // must follow the embedding's REPRESENTATION, not the raw on-disk storage:
    // when the embed is dense, the tied head reuses its dense weight; only when
    // the embed keeps the affine triple does the head read `scales`/`biases`.
    embed_is_affine_repr: bool,
) -> FieldLoad {
    let ty = accessor.rust_type.to_string().replace(' ', "");
    let is_deepseek_v2_moe = ty.ends_with("::DeepSeekV2MoELayer")
        || ty == "DeepSeekV2MoELayer"
        || ty.ends_with("layers_moe::DeepSeekV2MoELayer");
    let is_deepseek_v2_fp8_block_moe = ty.ends_with("::DeepSeekV2Fp8BlockMoELayer")
        || ty == "DeepSeekV2Fp8BlockMoELayer"
        || ty.ends_with("layers_moe::DeepSeekV2Fp8BlockMoELayer");
    let is_fused_moe = ty.ends_with("::FusedMoELayer")
        || ty == "FusedMoELayer"
        || ty.ends_with("layers_moe::FusedMoELayer");
    let is_shared_fused_moe = ty.ends_with("::SharedFusedMoELayer")
        || ty == "SharedFusedMoELayer"
        || ty.ends_with("layers_moe::SharedFusedMoELayer");
    let is_gemma_router = ty.ends_with("::GemmaRouterLayer")
        || ty == "GemmaRouterLayer"
        || ty.ends_with("layers_moe::GemmaRouterLayer");
    let is_gemma_switch_glu = ty.ends_with("::SwitchGluExpertsLayer")
        || ty == "SwitchGluExpertsLayer"
        || ty.ends_with("layers_moe::SwitchGluExpertsLayer");
    let is_gpt_oss_moe = ty.ends_with("::GptOssMoELayer")
        || ty == "GptOssMoELayer"
        || ty.ends_with("layers_moe::GptOssMoELayer");
    let is_deepseek_v2_ggml_moe = ty.ends_with("::DeepSeekV2GgmlMoELayer")
        || ty == "DeepSeekV2GgmlMoELayer"
        || ty.ends_with("layers_moe::DeepSeekV2GgmlMoELayer");
    let is_gated_delta_net = ty.ends_with("::GatedDeltaNetLayer")
        || ty == "GatedDeltaNetLayer"
        || ty.ends_with("layers::GatedDeltaNetLayer");
    let is_embedding =
        ty.ends_with("::Embedding") || ty == "Embedding" || ty.ends_with("layers::Embedding");
    // P6: MLX-affine int4 quantized embedding. Distinct type from
    // `Embedding` (carries packed U32 weight + F16 scales + F16
    // affine offsets); the field_load arm always routes to
    // `EmbeddingAffine` since the storage is known-Affine by
    // construction (its weight-binding pass gates on
    // MLX-affine `StorageFormat::Mlx`).
    let is_affine_quant_embedding = ty.ends_with("::AffineQuantEmbedding")
        || ty == "AffineQuantEmbedding"
        || ty.ends_with("layers::AffineQuantEmbedding");
    let is_rmsnorm =
        ty.ends_with("::RmsNorm") || ty == "RmsNorm" || ty.ends_with("layers::RmsNorm");
    let is_layer_norm =
        ty.ends_with("::LayerNorm") || ty == "LayerNorm" || ty.ends_with("layers::LayerNorm");
    // A bare `GpuTensor` field (gpt-oss's sinks, a DFlash2 drafter's convolution kernels and
    // codebooks). The rotary (`WeightKind::CosSin`) is the only other GpuTensor on a Weights
    // struct and is planted directly by `emit_weights_struct`, never through this walk — so a
    // GpuTensor-typed accessor here is read verbatim.
    let is_raw_tensor =
        ty.ends_with("::GpuTensor") || ty == "GpuTensor" || ty.ends_with("tensor::GpuTensor");
    let is_linear =
        ty.ends_with("::LinearLayer") || ty == "LinearLayer" || ty.ends_with("layers::LinearLayer");
    let is_marlin = ty.ends_with("::MarlinLinear")
        || ty == "MarlinLinear"
        || ty.ends_with("layers::MarlinLinear");
    let is_bnb4 = ty.ends_with("::Bnb4bitLinear")
        || ty == "Bnb4bitLinear"
        || ty.ends_with("layers::Bnb4bitLinear");
    // Post-Fp8AnyLinear: the macro-emitted field type is always
    // `Fp8AnyLinear` (the wrapper enum). Whether to load as `Std`
    // or `Block` is decided per-weight from the on-disk storage
    // format below.
    let is_fp8_any = ty.ends_with("::Fp8AnyLinear")
        || ty == "Fp8AnyLinear"
        || ty.ends_with("layers::Fp8AnyLinear");

    let prefixes: Vec<String> = accessor
        .source_weights
        .iter()
        .map(|(id, idx)| safetensors_prefix(program.weight_naming(), &model.arch, *id, *idx))
        .collect();

    if is_marlin {
        // Marlin accessors are always emitted by a quant-aware impl
        // whose sources resolve to an AWQ or GPTQ storage format.
        // Group size + format must agree across every source of a
        // fused accessor (HF's fused-QKV/gate-up layers share one
        // quantization); mismatch is a data-integrity error in the
        // upstream HF repo, so we panic at macro-expansion time
        // rather than silently emit a wrong loader.
        let mut resolved: Option<(MarlinFormat, u32)> = None;
        for (wid, _idx) in &accessor.source_weights {
            let fmt =
                crate::quantization::storage_format_for_weight(program, fuf, *wid, None, model);
            let (mf, g) = match fmt {
                crate::quantization::StorageFormat::Awq { group_size: g, .. } => {
                    (MarlinFormat::Awq, g)
                }
                crate::quantization::StorageFormat::Gptq {
                    group_size: g,
                    desc_act,
                    layout,
                    ..
                } => (MarlinFormat::Gptq { desc_act, layout }, g),
                other => panic!(
                    "{}",
                    storage_requirement_error(
                        model,
                        accessor,
                        "Marlin (Awq|Gptq)",
                        &format!("{other:?}"),
                    )
                ),
            };
            match &resolved {
                None => resolved = Some((mf, g)),
                Some((existing_mf, existing_g)) => {
                    // Format mismatch (one source Awq, another Gptq)
                    // would require two different loaders for one
                    // fused accessor — HF never mixes formats within
                    // a single MergedColumnParallelLinear.
                    let format_match = matches!(
                        (existing_mf, &mf),
                        (MarlinFormat::Awq, MarlinFormat::Awq)
                            | (MarlinFormat::Gptq { .. }, MarlinFormat::Gptq { .. })
                    );
                    if !format_match {
                        panic!(
                            "accessor `{}` fuses sources with mismatched Marlin formats \
                                 ({existing_mf:?} vs {mf:?})",
                            accessor.name,
                        );
                    }
                    if *existing_g != g {
                        panic!(
                            "accessor `{}` fuses sources with mismatched group_size \
                                 (saw {existing_g} then {g})",
                            accessor.name,
                        );
                    }
                    // desc_act and on-disk layout have to agree
                    // across sources — `.g_idx` is shared at the K
                    // axis, so fused-QKV sub-weights either all
                    // carry it or none do; a mixed AutoGPTQ /
                    // compressed-tensors fusion would be an upstream
                    // packaging error that would produce garbage
                    // after the repack.
                    if let (
                        MarlinFormat::Gptq {
                            desc_act: existing_desc_act,
                            layout: existing_layout,
                        },
                        MarlinFormat::Gptq { desc_act, layout },
                    ) = (existing_mf, &mf)
                    {
                        if *existing_desc_act != *desc_act {
                            panic!(
                                "accessor `{}` fuses GPTQ sources with mismatched desc_act \
                                     (saw {existing_desc_act} then {desc_act})",
                                accessor.name,
                            );
                        }
                        if *existing_layout != *layout {
                            panic!(
                                "accessor `{}` fuses GPTQ sources with mismatched layouts \
                                     ({existing_layout:?} vs {layout:?})",
                                accessor.name,
                            );
                        }
                    }
                }
            }
        }
        // Resolved for its CHECK, not its value: the format/group-size it yields was stored on
        // the variant and never read back. The accessor must still declare a source weight.
        resolved.expect("MarlinLinear accessor declares at least one source weight");
        return FieldLoad::MarlinLinear { prefixes };
    }

    if is_bnb4 {
        // Each source weight's manifest shape evaluated against the
        // arch's bounds gives `[out_features, in_features]`. Fused
        // BNB4 concats along N, so every shard must agree on
        // `in_features`; the loader takes `out_features_per_shard`
        // + one shared `in_features`. Mismatched in_features is an
        // upstream repo bug — panic at macro-expansion time.
        let (mut out_per_shard, mut in_features, mut blocksize) =
            (Vec::<u32>::new(), None::<u32>, None::<u32>);
        for (wid, _idx) in &accessor.source_weights {
            let fmt =
                crate::quantization::storage_format_for_weight(program, fuf, *wid, None, model);
            let bs = match fmt {
                crate::quantization::StorageFormat::Bnb4 { blocksize: bs, .. } => bs,
                other => panic!(
                    "{}",
                    storage_requirement_error(model, accessor, "BNB4", &format!("{other:?}"))
                ),
            };
            if let Some(existing) = blocksize
                && existing != bs
            {
                panic!(
                    "accessor `{}` fuses BNB4 sources with mismatched blocksize \
                         ({existing} then {bs})",
                    accessor.name,
                );
            }
            blocksize = Some(bs);

            let segments = program.weights.path(*wid);
            let dotted = segments.join(".");
            let shape = manifest.lookup(segments).unwrap_or_else(|| {
                panic!(
                    "accessor `{}`: weight `{dotted}` missing from weights manifest; \
                     required for BNB4 out_features/in_features evaluation",
                    accessor.name,
                )
            });
            if shape.len() != 2 {
                panic!(
                    "accessor `{}`: BNB4 source weight `{dotted}` has shape len \
                     {} (expected 2 for a matmul)",
                    accessor.name,
                    shape.len(),
                );
            }
            let in_f =
                crate::shape::eval_closed_dim(&shape[0], &model.bounds).unwrap_or_else(|| {
                    panic!(
                        "accessor `{}`: can't resolve in_features for `{dotted}`",
                        accessor.name
                    )
                }) as u32;
            let out_f =
                crate::shape::eval_closed_dim(&shape[1], &model.bounds).unwrap_or_else(|| {
                    panic!(
                        "accessor `{}`: can't resolve out_features for `{dotted}`",
                        accessor.name
                    )
                }) as u32;
            if let Some(existing) = in_features
                && existing != in_f
            {
                panic!(
                    "accessor `{}` fuses BNB4 sources with mismatched in_features \
                         ({existing} then {in_f})",
                    accessor.name,
                );
            }
            in_features = Some(in_f);
            out_per_shard.push(out_f);
        }
        return FieldLoad::Bnb4Linear {
            prefixes,
            out_features_per_shard: out_per_shard,
            in_features: in_features.expect("at least one source weight"),
            blocksize: blocksize.expect("at least one source weight"),
        };
    }

    if is_fp8_any {
        // The accessor's emitted field type is `Fp8AnyLinear`. We
        // pick `FieldLoad::Fp8Linear` (per-tensor / per-channel,
        // wraps as `Fp8AnyLinear::Std`) or `FieldLoad::Fp8BlockLinear`
        // (blockwise, wraps as `Fp8AnyLinear::Block`) by reading the
        // source weight's on-disk storage format. All source weights
        // of one fused accessor share a format — HF never mixes
        // per-tensor and blockwise scales within a single
        // MergedColumnParallelLinear — so we read the FIRST source's
        // format and assert the rest agree.
        let mut block_size: Option<bool> = None;
        for (wid, _idx) in &accessor.source_weights {
            let fmt =
                crate::quantization::storage_format_for_weight(program, fuf, *wid, None, model);
            let is_block = match fmt {
                crate::quantization::StorageFormat::Fp8 { block_size, .. } => block_size.is_some(),
                other => panic!(
                    "{}",
                    storage_requirement_error(model, accessor, "FP8", &format!("{other:?}"))
                ),
            };
            match block_size {
                None => block_size = Some(is_block),
                Some(prev) => {
                    if prev != is_block {
                        panic!(
                            "accessor `{}` fuses sources with mismatched FP8 layout \
                             (one block-quant, the other per-tensor/per-channel)",
                            accessor.name,
                        );
                    }
                }
            }
        }
        return if block_size == Some(true) {
            FieldLoad::Fp8BlockLinear { prefixes }
        } else {
            FieldLoad::Fp8Linear { prefixes }
        };
    }

    if is_deepseek_v2_fp8_block_moe {
        assert_eq!(
            prefixes.len(),
            1,
            "DeepSeekV2Fp8BlockMoELayer accessor `{}` with {} sources (expected 1 per layer)",
            accessor.name,
            prefixes.len(),
        );
        let prefix = prefixes.into_iter().next().unwrap();
        let cfg = read_deepseek_moe_cfg(model, BundleDims::of(accessor, program, model), accessor);
        return FieldLoad::DeepSeekV2Fp8BlockMoe {
            prefix,
            n_routed_experts: cfg.n_routed_experts,
            n_shared_experts: cfg.n_shared_experts,
            top_k: cfg.top_k,
            moe_intermediate_size: cfg.moe_intermediate_size,
            hidden_size: cfg.hidden_size,
            norm_topk_prob: cfg.norm_topk_prob,
            routed_scaling_factor: cfg.routed_scaling_factor,
            use_sigmoid: cfg.use_sigmoid,
            n_expert_group: cfg.n_expert_group,
            topk_group: cfg.topk_group,
        };
    }

    if is_deepseek_v2_ggml_moe {
        assert_eq!(
            prefixes.len(),
            1,
            "DeepSeekV2GgmlMoELayer accessor `{}` with {} sources (expected 1 per layer)",
            accessor.name,
            prefixes.len(),
        );
        let prefix = prefixes.into_iter().next().unwrap();
        let cfg = read_deepseek_moe_cfg(model, BundleDims::of(accessor, program, model), accessor);
        return FieldLoad::DeepSeekV2GgmlMoe {
            prefix,
            n_routed_experts: cfg.n_routed_experts,
            n_shared_experts: cfg.n_shared_experts,
            top_k: cfg.top_k,
            moe_intermediate_size: cfg.moe_intermediate_size,
            hidden_size: cfg.hidden_size,
            norm_topk_prob: cfg.norm_topk_prob,
            routed_scaling_factor: cfg.routed_scaling_factor,
            use_sigmoid: cfg.use_sigmoid,
            n_expert_group: cfg.n_expert_group,
            topk_group: cfg.topk_group,
        };
    }

    if is_fused_moe {
        assert_eq!(
            prefixes.len(),
            1,
            "FusedMoELayer accessor `{}` with {} sources (expected 1 per layer)",
            accessor.name,
            prefixes.len(),
        );
        let prefix = prefixes.into_iter().next().unwrap();
        let dims = BundleDims::of(accessor, program, model);
        let (num_experts, hidden_size, intermediate_size) = dims.bank(accessor);
        let top_k = routed_top_k(model);
        // Probe storage format: if expert weights are MLX-affine int4
        // (mlx-community 4bit Mixtral / Qwen-MoE), emit the affine
        // `load_affine` call site; otherwise emit cuda `load`.
        // Same check the expert kernels key on via
        // `affine_gs_bits`. Source weights all share storage format
        // (the macro asserts this elsewhere for AffineQuantLinear).
        // Resolved at this accessor's layer index — MLX mixed/dynamic quant
        // (OptiQ) varies expert bits per numbered layer; emit_group_let
        // gathers the per-layer bits across the group.
        let (affine, gate_bits) = moe_affine_plan(program, fuf, model, &prefix, accessor);
        return FieldLoad::FusedMoe {
            prefix,
            num_experts,
            top_k,
            intermediate_size,
            hidden_size,
            affine,
            gate_bits,
        };
    }

    if is_shared_fused_moe {
        assert_eq!(
            prefixes.len(),
            1,
            "SharedFusedMoELayer accessor `{}` with {} sources (expected 1 per layer)",
            accessor.name,
            prefixes.len(),
        );
        let prefix = prefixes.into_iter().next().unwrap();
        let dims = BundleDims::of(accessor, program, model);
        // The experts' own width: the model's hidden size, or a latent MoE's narrower expert space.
        let (num_experts, hidden_size, moe_intermediate_size) = dims.bank(accessor);
        let top_k = routed_top_k(model);
        let shared_expert_intermediate_size = dims.shared.unwrap_or(0);
        let only_src = accessor.source_weights[0].0;
        // Single-owner rule (as the shared-expert MoE lowering does):
        // when the DSL claims `<moe>.shared_expert.*` leaves in the
        // manifest, the struct loader must not also load them — zero the
        // internal shared width so `load_affine`/dense load skip the
        // shared tensors and the DSL leaf accessors keep sole ownership.
        let moe_base = program.weights.path(only_src).first().cloned();
        let shared_expert_intermediate_size = match &moe_base {
            Some(b) if program.weights.shared_expert_bases().contains(b) => 0,
            _ => shared_expert_intermediate_size,
        };
        let (affine, gate_bits) = moe_affine_plan(program, fuf, model, &prefix, accessor);
        return FieldLoad::SharedFusedMoe {
            prefix,
            num_experts,
            top_k,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            hidden_size,
            affine,
            gate_bits,
        };
    }

    if is_gemma_router {
        assert_eq!(
            prefixes.len(),
            1,
            "GemmaRouterLayer accessor `{}` with {} sources (expected 1 per layer)",
            accessor.name,
            prefixes.len(),
        );
        let prefix = prefixes.into_iter().next().unwrap();
        let (hidden_size, num_experts) = BundleDims::of(accessor, program, model).router(accessor);
        // `router.proj`'s storage, resolved by the same law the fingerprint's
        // affine bit map uses — `affine_role_widths` on the accessor's
        // `{prefix}.proj` role, honoring the preset's `bits_overrides`
        // (gemma4-moe's MLX drift declares `router.proj: 8` over a 4-bit
        // model) and the MLX per-module map. The role form matters: the
        // router WeightId's registry path does not carry the `.proj` leaf,
        // so `storage_format_for_weight`'s suffix match cannot see the
        // override and would answer the section default. `None` — a
        // non-affine method (fp8), a per-module map that leaves the role
        // dense, or a verbatim model — means NO affine row and a dense
        // router load. Never defaulted: the old `unwrap_or(8)` fabricated
        // an affine row for dense-router checkpoints, and the fingerprint's
        // positive sniff then demanded `.scales` no such checkpoint ships.
        let (_, router_idx) = accessor.source_weights[0];
        let affine = model.quantization.as_ref().and_then(|qc| {
            crate::quantization::affine_role_widths(
                program,
                &qc.method,
                &format!("{prefix}.proj"),
                router_idx,
            )
        });
        return FieldLoad::GemmaRouter {
            prefix,
            num_experts,
            hidden_size,
            affine,
        };
    }

    if is_gemma_switch_glu {
        // G5b: this accessor is OP-keyed (selected by the `GemmaMoe` op),
        // not storage-gated — so the Dense/verbatim config reaches it too.
        // Op-keyed arms MUST default their storage params, never panic on
        // non-matching storage (unlike the storage-gated Marlin/Bnb4/Fp8/
        // Affine arms above, which route through storage_requirement_error).
        assert_eq!(
            prefixes.len(),
            1,
            "SwitchGluExpertsLayer accessor `{}` with {} sources (expected 1 per layer)",
            accessor.name,
            prefixes.len(),
        );
        let prefix = prefixes.into_iter().next().unwrap();
        let (num_experts, hidden_size, moe_intermediate_size) =
            BundleDims::of(accessor, program, model).bank(accessor);
        let top_k = routed_top_k(model);
        let only_src = accessor.source_weights[0].0;
        // Resolve at THIS accessor's unrolled layer index so MLX-native
        // mixed/dynamic quant (OptiQ) gives each layer's experts their own
        // bits — the middle layers ship 4-bit, the sensitive edge layers
        // 8-bit. emit_group_let gathers the per-layer bits across the group.
        let only_idx = accessor.source_weights[0].1;
        // The mlx-4bit checkpoint is the real runtime path (Affine gs/bits).
        // The verbatim BF16/Dense config also reaches here; it never becomes
        // the runtime-selected specialization but must still codegen,
        // so default to the mlx checkpoint's g64/b4 rather than panicking
        // (same tolerance as the GemmaRouter group_size default above).
        let (group_size, bits) = match crate::quantization::storage_format_for_weight(
            program, fuf, only_src, only_idx, model,
        ) {
            crate::quantization::StorageFormat::Mlx(codes) if codes.is_affine() => {
                (codes.group(), codes.bits())
            }
            // compressed-tensors INT4 experts (cyankiwi g32): pass the REAL
            // (group_size, bits) through. The marlin expert load uses
            // `cfg.group_size` to size `num_groups` and permute the scales,
            // so the mlx g64 default would misindex the g32 weight_scale
            // (half the groups) → garbage expert output.
            crate::quantization::StorageFormat::Gptq {
                group_size, bits, ..
            } => (group_size, bits),
            _ => (64, 4),
        };
        return FieldLoad::GemmaSwitchGlu {
            prefix,
            num_experts,
            top_k,
            moe_intermediate_size,
            hidden_size,
            group_size,
            bits,
        };
    }

    if is_gpt_oss_moe {
        assert_eq!(
            prefixes.len(),
            1,
            "GptOssMoELayer accessor `{}` with {} sources (expected 1 per layer)",
            accessor.name,
            prefixes.len(),
        );
        let prefix = prefixes.into_iter().next().unwrap();
        let (num_experts, hidden_size, intermediate_size) =
            BundleDims::of(accessor, program, model).bank(accessor);
        let top_k = routed_top_k(model);
        // Op-keyed arm (the `GptOssMoe` op selects it), so like GemmaSwitchGlu
        // it MUST tolerate the Dense/verbatim config and default its storage
        // params rather than panic — that config never becomes the
        // runtime-selected specialization.
        let only_idx = accessor.source_weights[0].1;
        let method = model.quantization.as_ref().map(|qc| &qc.method);
        // The bank's storage, each projection resolved on its own path
        // (`moe_expert_codes`); its kernels and loader read one storage for all three.
        let gated = scratchy_subtile::subtile_ir::ExpertBody::Gated(
            scratchy_subtile::subtile_ir::GatedAct::SwigluOai,
        );
        let experts = method
            .and_then(|m| {
                crate::quantization::moe_expert_codes(program, m, &prefix, only_idx, gated)
            })
            .map(|bank| match bank {
                crate::quantization::ExpertCodes::Gated { gate, up, down }
                    if gate == up && up == down =>
                {
                    up
                }
                other => panic!(
                    "{}: gpt-oss bank `{prefix}` is stored {other:?}: its kernels read one storage \
                     for gate, up and down",
                    model.name
                ),
            });
        // Router storage at the gpt-oss path `{prefix}.router` (NOT `.gate`): `mlx_role_codes`
        // honors preset `bits_overrides` and MLX per-module maps alike; a map leaving it
        // unlisted leaves it at the experts' (the jesusoctavioas 2-bit checkpoint quantizes the
        // router at the preset's own width).
        let router = experts.map(|codes| {
            let router_path = format!("{prefix}.router");
            method
                .and_then(|m| {
                    crate::quantization::mlx_role_codes(program, m, &router_path, only_idx)
                })
                .unwrap_or(codes)
        });
        return FieldLoad::GptOssMoe {
            prefix,
            num_experts,
            top_k,
            intermediate_size,
            hidden_size,
            experts,
            router,
        };
    }

    if is_deepseek_v2_moe {
        assert_eq!(
            prefixes.len(),
            1,
            "DeepSeekV2MoELayer accessor `{}` with {} sources (expected 1 per layer)",
            accessor.name,
            prefixes.len(),
        );
        let prefix = prefixes.into_iter().next().unwrap();
        let cfg = read_deepseek_moe_cfg(model, BundleDims::of(accessor, program, model), accessor);
        return FieldLoad::DeepSeekV2Moe {
            prefix,
            n_routed_experts: cfg.n_routed_experts,
            n_shared_experts: cfg.n_shared_experts,
            top_k: cfg.top_k,
            moe_intermediate_size: cfg.moe_intermediate_size,
            hidden_size: cfg.hidden_size,
            norm_topk_prob: cfg.norm_topk_prob,
            routed_scaling_factor: cfg.routed_scaling_factor,
            use_sigmoid: cfg.use_sigmoid,
            n_expert_group: cfg.n_expert_group,
            topk_group: cfg.topk_group,
        };
    }

    if is_gated_delta_net {
        assert_eq!(
            prefixes.len(),
            1,
            "GatedDeltaNetLayer accessor `{}` with {} sources (expected 1 per layer)",
            accessor.name,
            prefixes.len(),
        );
        return FieldLoad::GatedDeltaNet(prefixes.into_iter().next().unwrap());
    }

    if is_raw_tensor {
        assert_eq!(
            prefixes.len(),
            1,
            "raw tensor accessor `{}` with {} sources (expected 1)",
            accessor.name,
            prefixes.len(),
        );
        return FieldLoad::RawTensor(prefixes.into_iter().next().unwrap());
    }

    if is_embedding || is_affine_quant_embedding {
        assert_eq!(
            prefixes.len(),
            1,
            "Embedding accessor `{}` with {} sources",
            accessor.name,
            prefixes.len()
        );
        // MLX-affine int4 embedding: detect via the same
        // `storage_format_for_weight` lookup the `is_linear` arm uses
        // below. Single source by construction (assertion above).
        let only_src = accessor.source_weights[0].0;
        if let Some((group_size, bits)) =
            crate::quantization::storage_format_for_weight(program, fuf, only_src, None, model)
                .affine()
        {
            let prefix = prefixes.into_iter().next().unwrap();
            // The loader follows the ACCESSOR type the solver picked, so the
            // built field matches the struct field. An `AffineQuantEmbedding`
            // accessor keeps the packed bundle (`EmbeddingAffine`); a dense
            // `Embedding` accessor with Affine storage — the storage-agnostic
            // path `EmbedRefImpl` takes on a host-dequant target — dequantizes host-side.
            return if is_affine_quant_embedding {
                FieldLoad::EmbeddingAffine {
                    prefix,
                    group_size,
                    bits,
                }
            } else {
                FieldLoad::EmbeddingAffineDequant {
                    prefix,
                    group_size,
                    bits,
                }
            };
        }
        // If the accessor type is AffineQuantEmbedding but the source
        // weight is NOT Affine, the macro / impl pairing is broken —
        // an affine embedding accessor only binds Affine sources.
        if is_affine_quant_embedding {
            let got =
                crate::quantization::storage_format_for_weight(program, fuf, only_src, None, model);
            panic!(
                "{}",
                storage_requirement_error(
                    model,
                    accessor,
                    "Affine (an affine embedding accessor binds only Affine sources)",
                    &format!("{got:?}"),
                )
            );
        }
        FieldLoad::Embedding(prefixes.into_iter().next().unwrap())
    } else if is_rmsnorm {
        assert_eq!(
            prefixes.len(),
            1,
            "RmsNorm accessor `{}` with {} sources",
            accessor.name,
            prefixes.len()
        );
        let eps = rms_norm_eps(model);
        FieldLoad::RmsNorm(prefixes.into_iter().next().unwrap(), eps)
    } else if is_layer_norm {
        assert_eq!(
            prefixes.len(),
            1,
            "LayerNorm accessor `{}` with {} sources",
            accessor.name,
            prefixes.len()
        );
        // Same eps source as RmsNorm — `rms_norm_eps` already accepts
        // the `layer_norm_eps` JSON key (CommandR convention) as a
        // fallback. ModernBERT writes `norm_eps` / `layer_norm_eps`,
        // both already in the fallback chain. Vision configs (Qwen2-VL
        // / Qwen2.5-VL / SigLIP) carry `vision_norm_eps` as a scalar;
        // `rms_norm_eps`'s JSON-only fallback chain misses that, so
        // vision-prefixed accessors override eps via the
        // `vision_norm_eps` scalar lookup once routed to a vision
        // loader at codegen time.
        let eps = rms_norm_eps(model);
        FieldLoad::LayerNorm(prefixes.into_iter().next().unwrap(), eps)
    } else if is_linear {
        // Tied-embedding special case: if this accessor is the
        // `lm_head` and the model's config.json has
        // `tie_word_embeddings: true`, there's no lm_head weight in
        // safetensors — its buffer is shared with `embed_tokens`.
        // HF convention: every decoder-only model that ties them
        // calls the sharing field `embed_tokens`; the macro looks
        // up that field by name.
        if crate::quantization::is_tied_head(model, &accessor.name.to_string())
            && prefixes.len() == 1
            && (prefixes[0] == crate::config::LM_HEAD_ROLE
                || prefixes[0]
                    .strip_suffix(crate::config::LM_HEAD_ROLE)
                    .is_some_and(|p| p.ends_with('.')))
        {
            // P6: detect whether the source embedding is MLX-affine
            // quantized AND kept as the packed `AffineQuantEmbedding`
            // representation. The tied lm_head's `source_weights` resolves
            // to the embed_tokens weight ID — but it must follow the embed's
            // REPRESENTATION: only when the embed kept the affine triple
            // (`embed_is_affine_repr`) does the tied head read
            // its `scales`/`biases`. When the embed was dequantized to a dense
            // `Embedding` (the host-dequant path) the tied head reuses the dense
            // weight, so `affine` stays `None`.
            let mut affine: Option<(u32, u32)> = None;
            if embed_is_affine_repr {
                for (wid, _idx) in &accessor.source_weights {
                    if let Some((group_size, bits)) =
                        crate::quantization::storage_format_for_weight(
                            program, fuf, *wid, None, model,
                        )
                        .affine()
                    {
                        affine = Some((group_size, bits));
                        break;
                    }
                }
            }
            return FieldLoad::LinearTiedToEmbedding {
                embed_ident: syn::Ident::new("embed_tokens", proc_macro2::Span::call_site()),
                affine,
            };
        }
        // MLX-affine int4 storage: every source weight resolves to
        // MLX-affine `StorageFormat::Mlx`. Single-source only — see the doc
        // comment on `FieldLoad::LinearAffine` for why concat is
        // excluded here. A mismatched fuse (e.g. one Affine, one
        // Dense) is an upstream weights-manifest authoring error and
        // panics so it surfaces at compile time, not at load time.
        let mut affine_params: Option<(u32, u32)> = None;
        let mut affine_in_features: Option<u32> = None;
        let mut any_non_affine = false;
        for (wid, idx) in &accessor.source_weights {
            // Resolve at the source weight's unrolled layer index — MLX
            // mixed/dynamic quant (OptiQ) varies bits per numbered layer.
            // For a fused accessor every source shares the same layer, so
            // any source's index is representative.
            let fmt =
                crate::quantization::storage_format_for_weight(program, fuf, *wid, *idx, model);
            match fmt {
                crate::quantization::StorageFormat::Mlx(codes) if codes.is_affine() => {
                    let (group_size, bits) = (codes.group(), codes.bits());
                    if let Some((eg, eb)) = affine_params
                        && (eg, eb) != (group_size, bits)
                    {
                        panic!(
                            "{}",
                            storage_requirement_error(
                                model,
                                accessor,
                                "uniform Affine (group_size, bits) across fused sources",
                                &format!(
                                    "mismatched Affine fuse ({eg}, {eb}) vs ({group_size}, {bits})"
                                ),
                            )
                        );
                    }
                    affine_params = Some((group_size, bits));

                    // Resolve the declared in_features (K) from the arch
                    // manifest so the loader can align the on-disk packed
                    // `.weight` width against `ceil(K*bits/32)` and reject a
                    // checkpoint quantized at different bits/group_size than
                    // this build's preset. Fused sources (gate_up / qkv) share
                    // K; a mismatch is an upstream manifest authoring error.
                    let segments = program.weights.path(*wid);
                    let dotted = segments.join(".");
                    let shape = manifest.lookup(segments).unwrap_or_else(|| {
                        panic!(
                            "accessor `{}`: weight `{dotted}` missing from weights manifest; \
                             required for Affine in_features alignment check",
                            accessor.name,
                        )
                    });
                    // `[K, N]`, or a per-head matmul's `[heads, K, N]` blocks: K is the
                    // second-to-last dim either way.
                    let k_dim = match shape.as_slice() {
                        [k, _] | [_, k, _] => k,
                        _ => panic!(
                            "accessor `{}`: Affine source weight `{dotted}` has shape len {} \
                             (expected 2 for a matmul, or 3 for a per-head matmul's blocks)",
                            accessor.name,
                            shape.len(),
                        ),
                    };
                    let in_f =
                        crate::shape::eval_closed_dim(k_dim, &model.bounds).unwrap_or_else(|| {
                            panic!(
                                "accessor `{}`: can't resolve in_features for `{dotted}`",
                                accessor.name,
                            )
                        }) as u32;
                    if let Some(existing) = affine_in_features
                        && existing != in_f
                    {
                        panic!(
                            "accessor `{}` fuses Affine sources with mismatched in_features \
                             ({existing} then {in_f})",
                            accessor.name,
                        );
                    }
                    affine_in_features = Some(in_f);
                }
                _ => any_non_affine = true,
            }
        }
        if let Some((group_size, bits)) = affine_params {
            if any_non_affine {
                panic!(
                    "{}",
                    storage_requirement_error(
                        model,
                        accessor,
                        "all-Affine fused sources",
                        "a mix of Affine and non-Affine source weights (no unified Linear arm \
                         for mixed storage)",
                    )
                );
            }
            let in_features = affine_in_features.expect(
                "affine_params set implies at least one Affine source resolved in_features",
            );
            if prefixes.len() == 1 {
                // A weight the manifest packs from several on-disk projections' rows.
                let dotted = program.weights.path(accessor.source_weights[0].0).join(".");
                if let Some(parts) = manifest.packed_concats.get(&dotted) {
                    let prefix = &prefixes[0];
                    let stem = prefix.strip_suffix(dotted.as_str()).unwrap_or_else(|| {
                        panic!(
                            "accessor `{}`: prefix `{prefix}` does not end in its packed weight \
                             `{dotted}`",
                            accessor.name,
                        )
                    });
                    return FieldLoad::LinearAffineRowConcat {
                        prefixes: parts.iter().map(|p| format!("{stem}{p}")).collect(),
                        group_size,
                        bits,
                        in_features,
                    };
                }
                return FieldLoad::LinearAffine {
                    prefix: prefixes.into_iter().next().unwrap(),
                    group_size,
                    bits,
                    in_features,
                };
            }
            // Multi-source fuse (gate_up_proj / qkv_proj on mlx-community
            // 4bit repos): CPU-dequant per prefix, byte-concat along
            // dim 0 at load time. Result is one Dense BF16 weight that
            // FusedGateUpSiluMul / FusedQkv* claim normally.
            return FieldLoad::LinearAffineConcat {
                prefixes,
                group_size,
                bits,
                in_features,
            };
        }

        // NVFP4 int4 storage: every source weight resolves to
        // `StorageFormat::Nvfp4`. Single-source → LinearNvfp4; fused
        // (qkv_proj / gate_up_proj) → LinearNvfp4Concat. Mixed Nvfp4 /
        // non-Nvfp4 fuse is an upstream manifest authoring error and
        // panics at compile time.
        let mut nvfp4_gs: Option<u32> = None;
        let mut any_non_nvfp4 = false;
        for (wid, _idx) in &accessor.source_weights {
            match crate::quantization::storage_format_for_weight(program, fuf, *wid, None, model) {
                crate::quantization::StorageFormat::Nvfp4 { group_size } => {
                    if let Some(eg) = nvfp4_gs
                        && eg != group_size
                    {
                        panic!(
                            "accessor `{}` fuses Nvfp4 sources with mismatched group_size \
                             ({eg} vs {group_size})",
                            accessor.name,
                        );
                    }
                    nvfp4_gs = Some(group_size);
                }
                _ => any_non_nvfp4 = true,
            }
        }
        if let Some(group_size) = nvfp4_gs {
            if any_non_nvfp4 {
                panic!(
                    "accessor `{}` fuses Nvfp4 and non-Nvfp4 source weights — \
                     the macro can't emit a unified Linear arm for mixed storage",
                    accessor.name,
                );
            }
            if prefixes.len() == 1 {
                return FieldLoad::LinearNvfp4 {
                    prefix: prefixes.into_iter().next().unwrap(),
                    group_size,
                };
            }
            return FieldLoad::LinearNvfp4Concat {
                prefixes,
                group_size,
            };
        }

        if prefixes.len() == 1 {
            // `kind: "raw_linear"` opt-in (per the per-arch
            // weights manifest): the underlying tensor is an
            // `nn.Parameter`, not an `nn.Linear`. Looked up off
            // the DSL-side path of the source weight (same
            // convention as `manifest.lookup`). Fused-concat
            // RawLinear is not a real PyTorch shape — only the
            // single-source branch routes here.
            let segments = program.weights.path(accessor.source_weights[0].0);
            if matches!(
                manifest.kind(segments),
                crate::weights_manifest::ManifestEntryKind::RawLinear
            ) {
                return FieldLoad::RawLinear(prefixes.into_iter().next().unwrap());
            }
            FieldLoad::LinearDense(prefixes.into_iter().next().unwrap())
        } else {
            FieldLoad::LinearConcat(prefixes)
        }
    } else {
        // Unknown weight type — fall back to raw Embedding-shaped
        // load. New weight types (LayerNorm with bias, etc.) land
        // as new arms here alongside their Impl's `rust_type`.
        assert_eq!(
            prefixes.len(),
            1,
            "unhandled weight type `{ty}` for accessor `{}`",
            accessor.name,
        );
        FieldLoad::Embedding(prefixes.into_iter().next().unwrap())
    }
}

/// No bundle loader is sized off the config: `plan_field_load` (and the DeepSeek MoE reader it
/// calls) reads none of the config keys a bundle's dims could come from, so every dim it emits is
/// [`BundleDims`]', its derived bundle's roles evaluated under the model's bounds.
#[cfg(test)]
#[test]
fn no_bundle_loader_reads_a_dim_from_the_config() {
    let src = include_str!("field_load.rs");
    let body = |name: &str| -> &str {
        let start = src
            .find(&format!("fn {name}("))
            .unwrap_or_else(|| panic!("fn {name}"));
        let end = src[start + 1..]
            .find("\n}\n")
            .map_or(src.len(), |e| start + 1 + e);
        &src[start..end]
    };
    let keys = [
        "num_experts",
        "num_local_experts",
        "n_routed_experts",
        "n_shared_experts",
        "moe_intermediate_size",
        "intermediate_size",
        "shared_expert_intermediate_size",
        "hidden_size",
    ];
    for name in ["plan_field_load", "read_deepseek_moe_cfg"] {
        let text = body(name);
        for key in keys {
            let read = format!("get(\"{key}\")");
            assert!(
                !text.contains(&read),
                "`{name}` reads `{key}` off the config"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
