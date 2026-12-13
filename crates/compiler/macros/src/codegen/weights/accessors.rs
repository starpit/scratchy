// SPDX-License-Identifier: Apache-2.0
use super::*;

/// Group `accessors` by their `(base, layer)` split.
///
/// Outcomes:
/// - Single unindexed accessor → `AccessorGroup { kind: Unindexed }`.
/// - Layered family covering `0..N` contiguously →
///   `AccessorGroup { kind: LayeredContiguous }` (Vec compression).
/// - Layered family with gaps or non-zero start →
///   `AccessorGroup { kind: LayeredSparse }` (per-layer fallback).
///
/// Panics on:
/// - a base mixing layered and unindexed entries;
/// - a base whose entries declare conflicting `rust_type`s.
pub fn group_accessors_by_base(accessors: &[WeightAccessor]) -> Vec<AccessorGroup<'_>> {
    use std::collections::BTreeMap;

    struct Bucket<'a> {
        rust_type: TokenStream,
        rust_type_str: String,
        layered_entries: BTreeMap<UnrollIndex, &'a WeightAccessor>,
        unindexed: Option<&'a WeightAccessor>,
    }

    let mut by_base: BTreeMap<String, Bucket<'_>> = BTreeMap::new();
    for acc in accessors {
        let (base, layer) = accessor_base_layer(acc);
        let ty_str = acc.rust_type.to_string();
        let entry = by_base.entry(base.clone()).or_insert_with(|| Bucket {
            rust_type: acc.rust_type.clone(),
            rust_type_str: ty_str.clone(),
            layered_entries: BTreeMap::new(),
            unindexed: None,
        });
        if entry.rust_type_str != ty_str {
            panic!(
                "Weights accessor base `{base}` has mismatched types across layers: \
                 `{}` vs `{ty_str}`",
                entry.rust_type_str,
            );
        }
        match layer {
            Some(n) => {
                if entry.layered_entries.insert(n, acc).is_some() {
                    panic!("Weights accessor base `{base}` has duplicate layer index {n}",);
                }
            }
            None => {
                if entry.unindexed.is_some() {
                    panic!("Weights accessor base `{base}` has multiple unindexed entries",);
                }
                entry.unindexed = Some(acc);
            }
        }
    }

    by_base
        .into_iter()
        .map(|(base, tape_index)| {
            match (tape_index.unindexed, tape_index.layered_entries.is_empty()) {
                (Some(acc), true) => AccessorGroup {
                    base,
                    rust_type: tape_index.rust_type,
                    kind: AccessorGroupKind::Unindexed,
                    entries: vec![(None, acc)],
                },
                (None, false) => {
                    let layers: Vec<UnrollIndex> =
                        tape_index.layered_entries.keys().copied().collect();
                    let starts_at_zero = layers.first().copied() == Some(UnrollIndex(0));
                    let contiguous = layers.iter().enumerate().all(|(i, l)| l.0 == i as u64);
                    let kind = if starts_at_zero && contiguous {
                        AccessorGroupKind::LayeredContiguous
                    } else {
                        // Real-world examples: DeepSeek MoE (layers
                        // 1..N), per-window-size attention overrides,
                        // any future per-layer-conditional accessor.
                        // Keep the legacy `match layer { … }` shape so
                        // these compile without forcing a Vec
                        // representation that doesn't fit.
                        AccessorGroupKind::LayeredSparse
                    };
                    let entries: Vec<(Option<UnrollIndex>, &WeightAccessor)> = layers
                        .iter()
                        .map(|l| (Some(*l), tape_index.layered_entries[l]))
                        .collect();
                    AccessorGroup {
                        base,
                        rust_type: tape_index.rust_type,
                        kind,
                        entries,
                    }
                }
                _ => panic!("Weights accessor base `{base}` mixes layered and non-layered fields",),
            }
        })
        .collect()
}

/// Convert an L=0-baked safetensors prefix (e.g.
/// `"model.layers.0.input_layernorm"` or
/// `"visual.blocks.0.attn.q"`) into a TokenStream that evaluates
/// to a runtime `String` for the layer in scope. The emitted tokens
/// reference a local `layer: u32` binding the caller plants in scope
/// (the closure arg of the Vec-build).
///
/// `vision_layered_root_with_zero` is the per-arch vision-side
/// `<default_root>.<layered_subpath>.0.` prefix (e.g.
/// `"visual.blocks.0."` for Qwen or
/// `"vision_tower.vision_model.encoder.layers.0."` for Gemma3-MM).
/// `None` for decoder bodies — the function only knows about
/// `model.layers.0.`.
fn layer_templated_prefix_expr(
    layer0_prefix: &str,
    vision_layered_root_with_zero: Option<&str>,
    decoder_layered_root_with_zero: Option<&str>,
) -> TokenStream {
    if let Some(tail) = layer0_prefix.strip_prefix("model.layers.0.") {
        // Route through `scratchy_forward_compiler::layer_weight_path(layer,
        // suffix)` instead of inlining `format!()`. The post-macro
        // expansion of `format!("model.layers.{}.X", layer)` is a
        // 5-line `::alloc::__export::must_use({
        //     ::alloc::fmt::format(format_args!(...))
        // })` block; the helper fn collapses every call site to
        // one line of expanded source. Fires per-layer per-accessor
        // per-canonical — thousands of times on llama.
        return quote! { ::scratchy_forward_compiler::layer_weight_path(layer, #tail) };
    }
    if layer0_prefix == "model.layers.0" {
        return quote! { ::std::format!("model.layers.{}", layer) };
    }
    if let Some(zero_prefix) = vision_layered_root_with_zero
        && let Some(tail) = layer0_prefix.strip_prefix(zero_prefix)
    {
        // Shave the trailing `.0.` from the zero_prefix to recover
        // the bare root (`visual.blocks` /
        // `vision_tower.vision_model.encoder.layers`) for the
        // runtime templater.
        let root = zero_prefix
            .strip_suffix(".0.")
            .or_else(|| zero_prefix.strip_suffix(".0"))
            .unwrap_or(zero_prefix);
        return quote! { ::scratchy_forward_compiler::vision_block_weight_path(#root, layer, #tail) };
    }
    if let Some(zero_prefix) = decoder_layered_root_with_zero
        && let Some(tail) = layer0_prefix.strip_prefix(zero_prefix)
    {
        // MM-decoder-prefixed root (e.g.
        // `language_model.model.layers`). Same shape as vision —
        // strip the trailing `.0.` to recover the bare root and emit
        // a `layer_weight_path_with_root` call.
        let root = zero_prefix
            .strip_suffix(".0.")
            .or_else(|| zero_prefix.strip_suffix(".0"))
            .unwrap_or(zero_prefix);
        return quote! { ::scratchy_forward_compiler::layer_weight_path_with_root(#root, layer, #tail) };
    }
    panic!(
        "layered accessor's L=0 prefix `{layer0_prefix}` doesn't \
         start with `model.layers.0` or the per-arch vision layered \
         root — codegen invariant violated"
    );
}

/// Strip the `model.layers.0.` prefix to recover the per-layer
/// suffix string the `load_layered_*` helpers in
/// `scratchy_layers::loaders` take. E.g. `"model.layers.0.input_layernorm"`
/// → `"input_layernorm"`. Panics on prefixes that don't start with
/// `model.layers.0.` — every layered accessor's L=0 prefix carries
/// that prefix by construction (see [`safetensors_prefix`]); a
/// mismatch surfaces a `default_required_weights` bug instead of
/// silently emitting a malformed helper call.
fn layered_suffix<'a>(
    layer0_prefix: &'a str,
    vision_layered_root_with_zero: Option<&str>,
    decoder_layered_root_with_zero: Option<&str>,
) -> &'a str {
    if let Some(s) = layer0_prefix.strip_prefix("model.layers.0.") {
        return s;
    }
    if let Some(zero_prefix) = vision_layered_root_with_zero
        && let Some(s) = layer0_prefix.strip_prefix(zero_prefix)
    {
        return s;
    }
    if let Some(zero_prefix) = decoder_layered_root_with_zero
        && let Some(s) = layer0_prefix.strip_prefix(zero_prefix)
    {
        return s;
    }
    panic!(
        "layered accessor's L=0 prefix `{layer0_prefix}` doesn't \
         start with `model.layers.0.` or the per-arch vision/decoder \
         layered root — codegen invariant violated"
    )
}

/// Emit the unindexed accessor's let-binding (kept as the
/// existing per-FieldLoad shape — the prefix is a baked `&str`
/// literal, so no runtime `format!` machinery is needed). The
/// returned tokens include the trailing `;` and the leading
/// `let #name = …`.
fn emit_unindexed_let(
    name: &syn::Ident,
    plan: &FieldLoad,
    tp_world_size: u8,
    packed_concat: bool,
) -> TokenStream {
    use crate::tp_lowering::{ShardKind, shard_kind_for_dotted_prefix};
    let tp_world_lit = proc_macro2::Literal::u8_unsuffixed(tp_world_size);
    let sharded = tp_world_size > 1;
    match plan {
        FieldLoad::Embedding(prefix) => {
            // Embed paths route to vocab-parallel `_sharded` at tp>1
            // (matches Python vLLM `VocabParallelEmbedding`). Non-
            // embed names that happen to deserialize through the
            // `Embedding` FieldLoad arm fall back to `Replicate`.
            let kind = shard_kind_for_dotted_prefix(prefix);
            if sharded && kind == ShardKind::ShardDim0 {
                quote! {
                    let #name = crate::__gpu::layers::Embedding::load_sharded(
                        gw, #prefix, tp_rank as usize, #tp_world_lit as usize,
                    )?;
                }
            } else {
                quote! {
                    let #name = crate::__gpu::layers::Embedding::load(gw, #prefix)?;
                }
            }
        }
        FieldLoad::EmbeddingAffine {
            prefix,
            group_size,
            bits,
        } => {
            // MLX-affine int4 quantized embedding. P6 lift:
            // load the packed U32 weight + F16 scales + F16 affine
            // offsets verbatim into an `AffineQuantEmbedding` bundle;
            // the forward path emits `Instruction::AffineEmbed`, which
            // dispatches the fused `affine_embed_*_gs_*_b_4` gather +
            // dequant kernel (saves ~vocab * hidden * 1.5 bytes of
            // BF16 arena vs the old load-time CPU-dequant fallback).
            // No sharded variant — an affine embedding loads on one device.
            let gs_lit = proc_macro2::Literal::u32_unsuffixed(*group_size);
            let bits_lit = proc_macro2::Literal::u32_unsuffixed(*bits);
            quote! {
                let #name = crate::__gpu::layers::AffineQuantEmbedding::load(
                    gw, #prefix, #gs_lit, #bits_lit,
                )?;
            }
        }
        FieldLoad::EmbeddingAffineDequant {
            prefix,
            group_size,
            bits,
        } => {
            // Dense `Embedding` accessor + Affine storage (the storage-agnostic
            // host-dequant embed path): dequantize the affine triple host-side into a dense
            // embedding table so the loaded value matches the dense field type.
            let gs_lit = proc_macro2::Literal::u32_unsuffixed(*group_size);
            let bits_lit = proc_macro2::Literal::u32_unsuffixed(*bits);
            quote! {
                let #name = crate::__gpu::layers::Embedding::load_affine_dequant(
                    gw, #prefix, #gs_lit, #bits_lit,
                )?;
            }
        }
        FieldLoad::RmsNorm(prefix, eps) => quote! {
            let #name = crate::__gpu::layers::RmsNorm::load(gw, #prefix, #eps)?;
        },
        FieldLoad::GatedDeltaNet(prefix) => quote! {
            let #name = crate::__gpu::layers::GatedDeltaNetLayer::load(gw, #prefix)?;
        },
        FieldLoad::LayerNorm(prefix, eps) => quote! {
            let #name = crate::__gpu::layers::LayerNorm::load(gw, #prefix, #eps)?;
        },
        FieldLoad::LinearDense(prefix) => {
            // Per-Linear shard kind: q/k/v/gate/up/lm_head/embed →
            // ShardDim0 (column / vocab parallel); o/down → ShardDim1
            // (row parallel); else Replicate. lm_head's shard is what
            // makes Python's tied-weights case self-consistent — since
            // both embed_tokens and lm_head end up dim-0-sharded, the
            // tied `Linear::new(embed.weight, None)` in
            // `LinearTiedToEmbedding` below sees an already-sharded
            // weight without further work.
            let kind = shard_kind_for_dotted_prefix(prefix);
            match (sharded, kind) {
                (true, ShardKind::ShardDim0) => quote! {
                    let #name = crate::__gpu::layers::LinearLayer::load_dense_sharded(
                        gw, #prefix, 0usize, tp_rank as usize, #tp_world_lit as usize,
                    )?;
                },
                (true, ShardKind::ShardDim1) => quote! {
                    let #name = crate::__gpu::layers::LinearLayer::load_dense_sharded(
                        gw, #prefix, 1usize, tp_rank as usize, #tp_world_lit as usize,
                    )?;
                },
                _ => quote! {
                    // `load_dense_or_ggml`: try `take_quantized_linear`
                    // first (for `StorageFormat::Ggml` weights), fall
                    // back to dense safetensors path. Transparent on
                    // every existing safetensors model since the
                    // GGUF map is empty there.
                    let #name = crate::__gpu::layers::LinearLayer::load_dense_or_ggml(gw, #prefix)?;
                },
            }
        }
        FieldLoad::LinearConcat(prefixes) => {
            // Fused QKV / gate_up are always column-parallel — no
            // row-parallel concat exists in any current arch. A target
            // that loads concats packed takes the stream-free `_concat_packed`
            // path (CPU-concat then one allocator call); any other
            // keeps the GGUF/safetensors `_or_ggml` path. A packed load
            // has no sharded variant.
            if packed_concat {
                quote! {
                    let #name = crate::__gpu::layers::LinearLayer::load_dense_concat_packed(
                        gw,
                        &[ #(#prefixes),* ],
                    )?;
                }
            } else if sharded {
                quote! {
                    let #name = crate::__gpu::layers::LinearLayer::load_dense_concat_sharded(
                        gw,
                        &[ #(#prefixes),* ],
                        stream,
                        tp_rank as usize,
                        #tp_world_lit as usize,
                    )?;
                }
            } else {
                quote! {
                    // `load_dense_concat_or_ggml`: tries GGUF byte-pack
                    // first (when every prefix has a quantized linear),
                    // falls back to the existing safetensors concat
                    // path. Transparent on safetensors models.
                    let #name = crate::__gpu::layers::LinearLayer::load_dense_concat_or_ggml(
                        gw,
                        &[ #(#prefixes),* ],
                        stream,
                    )?;
                }
            }
        }
        FieldLoad::RawLinear(key) => quote! {
            // Raw nn.Parameter load — `<key>` is the verbatim
            // safetensors key (no `.weight` / `.bias` suffix).
            // No bias, no TP shard (raw projector weights are
            // global, not per-block / per-rank). The `LinearLayer`
            // wrapper carries the tensor through to the body's
            // gemm op via `dense_weight()`.
            let #name = crate::__gpu::layers::LinearLayer::load_raw(gw, #key)?;
        },
        FieldLoad::RawTensor(key) => quote! {
            let #name = gw.take(#key)?;
        },
        FieldLoad::LinearAffine {
            prefix,
            group_size,
            bits,
            in_features,
        } => {
            // MLX-affine int4. No sharded variant —
            // an affine linear loads on one device. No
            // GGUF fallback — affine and ggml are disjoint storage
            // formats.
            //
            // INT4 P3/P4 forward-time path (post-C4b): keeps the
            // packed / scales / biases on device so the solver's
            // affine kernels can drive qmv (decode) / qmm_t
            // (prefill) kernels per `Instruction::AffineQmm`.
            let gs_lit = proc_macro2::Literal::u32_unsuffixed(*group_size);
            let bits_lit = proc_macro2::Literal::u32_unsuffixed(*bits);
            let inf_lit = proc_macro2::Literal::u32_unsuffixed(*in_features);
            quote! {
                let #name = crate::__gpu::layers::LinearLayer::load_affine_quant(
                    gw,
                    #prefix,
                    #gs_lit,
                    #bits_lit,
                    #inf_lit,
                )?;
            }
        }
        FieldLoad::LinearAffineConcat {
            prefixes,
            group_size,
            bits,
            in_features,
        } => {
            // Fused gate_up_proj / qkv_proj on mlx-community 4bit
            // repos — see `FieldLoad::LinearAffineConcat` doc.
            let gs_lit = proc_macro2::Literal::u32_unsuffixed(*group_size);
            let bits_lit = proc_macro2::Literal::u32_unsuffixed(*bits);
            let inf_lit = proc_macro2::Literal::u32_unsuffixed(*in_features);
            let prefix_lits: Vec<TokenStream> = prefixes
                .iter()
                .map(|p| {
                    let lit = syn::LitStr::new(p, proc_macro2::Span::call_site());
                    quote! { #lit }
                })
                .collect();
            quote! {
                let #name = crate::__gpu::layers::LinearLayer::load_affine_dequant_concat_as_dense(
                    gw,
                    &[#(#prefix_lits),*],
                    #gs_lit,
                    #bits_lit,
                    #inf_lit,
                )?;
            }
        }
        FieldLoad::LinearAffineRowConcat {
            prefixes,
            group_size,
            bits,
            in_features,
        } => {
            let gs_lit = proc_macro2::Literal::u32_unsuffixed(*group_size);
            let bits_lit = proc_macro2::Literal::u32_unsuffixed(*bits);
            let inf_lit = proc_macro2::Literal::u32_unsuffixed(*in_features);
            let prefix_lits = prefixes
                .iter()
                .map(|p| syn::LitStr::new(p, proc_macro2::Span::call_site()));
            quote! {
                let #name = crate::__gpu::layers::LinearLayer::load_affine_quant_rows_concat(
                    gw,
                    &[#(#prefix_lits),*],
                    #gs_lit,
                    #bits_lit,
                    #inf_lit,
                )?;
            }
        }
        FieldLoad::LinearNvfp4 { prefix, group_size } => {
            // NVFP4 int4, single source. Keeps packed E2M1
            // weight + folded F16 scales on device for the forward-time
            // `nvfp4_qmv` / `nvfp4_qmm_t` kernels via
            // `Instruction::Nvfp4Qmm`.
            let gs_lit = proc_macro2::Literal::u32_unsuffixed(*group_size);
            quote! {
                let #name = crate::__gpu::layers::LinearLayer::load_nvfp4_quant(
                    gw,
                    #prefix,
                    #gs_lit,
                )?;
            }
        }
        FieldLoad::LinearNvfp4Concat {
            prefixes,
            group_size,
        } => {
            // Fused gate_up_proj / qkv_proj on ModelOpt NVFP4 repos —
            // see `FieldLoad::LinearNvfp4Concat` doc.
            let gs_lit = proc_macro2::Literal::u32_unsuffixed(*group_size);
            let prefix_lits: Vec<TokenStream> = prefixes
                .iter()
                .map(|p| {
                    let lit = syn::LitStr::new(p, proc_macro2::Span::call_site());
                    quote! { #lit }
                })
                .collect();
            quote! {
                let #name = crate::__gpu::layers::LinearLayer::load_nvfp4_quant_concat(
                    gw,
                    &[#(#prefix_lits),*],
                    #gs_lit,
                )?;
            }
        }
        FieldLoad::LinearTiedToEmbedding {
            embed_ident,
            affine,
        } => {
            if let Some((group_size, bits)) = affine {
                // P6: tied lm_head + Affine source embedding. The
                // embed_tokens field is an `AffineQuantEmbedding`
                // carrying the packed U32 weight + F16 scales + F16
                // affine offsets; the lm_head reads those same
                // buffers via `LinearLayer::AffineQuant`. `GpuTensor`
                // is Copy (a raw pointer wrapper), so the
                // buffer triple is shared with the embedding's
                // forward-time gather kernel without ownership
                // gymnastics. `in_features = hidden_size`,
                // `out_features = vocab_size` (Linear matmul reads
                // hidden inputs and produces vocab logits).
                let gs_lit = proc_macro2::Literal::u32_unsuffixed(*group_size);
                let bits_lit = proc_macro2::Literal::u32_unsuffixed(*bits);
                quote! {
                    let #name = crate::__gpu::layers::LinearLayer::AffineQuant(
                        Box::new(crate::__gpu::layers::AffineQuantLinear {
                            weight: #embed_ident.weight,
                            scales: #embed_ident.scales,
                            affine_biases: #embed_ident.affine_biases,
                            linear_bias: None,
                            in_features: #embed_ident.hidden_size,
                            out_features: #embed_ident.vocab_size,
                            group_size: #gs_lit,
                            bits: #bits_lit,
                        })
                    );
                }
            } else {
                quote! {
                    // Tied embedding (dense): lm_head reuses the
                    // `#embed_ident` field's weight tensor. Shape
                    // [vocab_size, hidden_size] works for both
                    // Embedding (gather rows) and LinearLayer
                    // (matmul against hidden_size). No bias.
                    let #name = crate::__gpu::layers::LinearLayer::Dense(
                        crate::__gpu::layers::Linear::new(
                            #embed_ident.weight,
                            None,
                        )
                    );
                }
            }
        }
        FieldLoad::MarlinLinear { prefixes, .. } => {
            // Every Marlin accessor emits the SAME call shape
            // regardless of AWQ/GPTQ/CT: the runtime
            // `MarlinFormat` discriminator is threaded in from
            // `load_with`'s `marlin_storage` param. That's what
            // lets cross-variant load-body dedup collapse
            // AWQ/GPTQ/CT variants of the same (arch, size) to
            // one canonical `load_with` body.
            if prefixes.len() == 1 {
                let prefix = &prefixes[0];
                quote! {
                    let #name = crate::__gpu::layers::MarlinLinear::load(
                        gw,
                        #prefix,
                        marlin_storage,
                        __marlin_ws,
                        __device_id,
                    )?;
                }
            } else {
                quote! {
                    let #name = crate::__gpu::layers::MarlinLinear::load_concat(
                        gw,
                        &[ #(#prefixes),* ],
                        marlin_storage,
                        __marlin_ws,
                        __device_id,
                    )?;
                }
            }
        }
        FieldLoad::Fp8Linear { prefixes } => {
            if prefixes.len() == 1 {
                let prefix = &prefixes[0];
                quote! {
                    let #name = crate::__gpu::layers::Fp8AnyLinear::Std(
                        crate::__gpu::layers::Fp8Linear::load(
                            gw,
                            #prefix,
                            __fp8_dtype,
                        )?
                    );
                }
            } else {
                quote! {
                    let #name = crate::__gpu::layers::Fp8AnyLinear::Std(
                        crate::__gpu::layers::Fp8Linear::load_concat(
                            gw,
                            &[ #(#prefixes),* ],
                            __fp8_dtype,
                        )?
                    );
                }
            }
        }
        FieldLoad::Fp8BlockLinear { prefixes } => {
            if prefixes.len() == 1 {
                let prefix = &prefixes[0];
                quote! {
                    let #name = crate::__gpu::layers::Fp8AnyLinear::Block(
                        crate::__gpu::layers::Fp8BlockLinear::load(
                            gw,
                            #prefix,
                            __fp8_dtype,
                        )?
                    );
                }
            } else {
                quote! {
                    let #name = crate::__gpu::layers::Fp8AnyLinear::Block(
                        crate::__gpu::layers::Fp8BlockLinear::load_concat(
                            gw,
                            &[ #(#prefixes),* ],
                            __fp8_dtype,
                        )?
                    );
                }
            }
        }
        FieldLoad::Bnb4Linear {
            prefixes,
            out_features_per_shard,
            in_features,
            blocksize,
        } => {
            let in_features = *in_features as usize;
            let blocksize = *blocksize as usize;
            let outs: Vec<proc_macro2::Literal> = out_features_per_shard
                .iter()
                .map(|o| proc_macro2::Literal::usize_unsuffixed(*o as usize))
                .collect();
            if prefixes.len() == 1 {
                let prefix = &prefixes[0];
                let out = &outs[0];
                quote! {
                    let #name = crate::__gpu::layers::Bnb4bitLinear::load(
                        gw,
                        #prefix,
                        __bnb_code,
                        __bnb_scratch,
                        #out,
                        #in_features,
                        #blocksize,
                    )?;
                }
            } else {
                quote! {
                    let #name = crate::__gpu::layers::Bnb4bitLinear::load_concat(
                        gw,
                        &[ #(#prefixes),* ],
                        __bnb_code,
                        __bnb_scratch,
                        &[ #(#outs),* ],
                        #in_features,
                        #blocksize,
                    )?;
                }
            }
        }
        FieldLoad::DeepSeekV2Moe {
            prefix,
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
        } => {
            let n_routed_experts = *n_routed_experts;
            let n_shared_experts = *n_shared_experts;
            let top_k = *top_k;
            let moe_intermediate_size = *moe_intermediate_size;
            let hidden_size = *hidden_size;
            let norm_topk_prob = *norm_topk_prob;
            let routed_scaling_factor = *routed_scaling_factor;
            let use_sigmoid = *use_sigmoid;
            let n_expert_group = *n_expert_group;
            let topk_group = *topk_group;
            quote! {
                let #name = crate::__gpu::layers_moe::DeepSeekV2MoELayer::load(
                    gw,
                    #prefix,
                    #n_routed_experts,
                    #n_shared_experts,
                    #top_k,
                    #moe_intermediate_size,
                    #hidden_size,
                    #norm_topk_prob,
                    #routed_scaling_factor,
                    #use_sigmoid,
                    #n_expert_group,
                    #topk_group,
                    stream,
                )?;
            }
        }
        FieldLoad::DeepSeekV2Fp8BlockMoe {
            prefix,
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
        } => {
            let n_routed_experts = *n_routed_experts;
            let n_shared_experts = *n_shared_experts;
            let top_k = *top_k;
            let moe_intermediate_size = *moe_intermediate_size;
            let hidden_size = *hidden_size;
            let norm_topk_prob = *norm_topk_prob;
            let routed_scaling_factor = *routed_scaling_factor;
            let use_sigmoid = *use_sigmoid;
            let n_expert_group = *n_expert_group;
            let topk_group = *topk_group;
            quote! {
                let #name = crate::__gpu::layers_moe::DeepSeekV2Fp8BlockMoELayer::load(
                    gw,
                    #prefix,
                    #n_routed_experts,
                    #n_shared_experts,
                    #top_k,
                    #moe_intermediate_size,
                    #hidden_size,
                    #norm_topk_prob,
                    #routed_scaling_factor,
                    #use_sigmoid,
                    #n_expert_group,
                    #topk_group,
                    __fp8_dtype,
                    stream,
                )?;
            }
        }
        FieldLoad::DeepSeekV2GgmlMoe {
            prefix,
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
        } => {
            let n_routed_experts = *n_routed_experts;
            let n_shared_experts = *n_shared_experts;
            let top_k = *top_k;
            let moe_intermediate_size = *moe_intermediate_size;
            let hidden_size = *hidden_size;
            let norm_topk_prob = *norm_topk_prob;
            let routed_scaling_factor = *routed_scaling_factor;
            let use_sigmoid = *use_sigmoid;
            let n_expert_group = *n_expert_group;
            let topk_group = *topk_group;
            quote! {
                let #name = crate::__gpu::layers_moe::DeepSeekV2GgmlMoELayer::load_gguf(
                    gw,
                    #prefix,
                    #n_routed_experts,
                    #n_shared_experts,
                    #top_k,
                    #moe_intermediate_size,
                    #hidden_size,
                    #norm_topk_prob,
                    #routed_scaling_factor,
                    #use_sigmoid,
                    #n_expert_group,
                    #topk_group,
                    stream,
                )?;
            }
        }
        FieldLoad::FusedMoe {
            prefix,
            num_experts,
            top_k,
            intermediate_size,
            hidden_size,
            affine,
            gate_bits,
        } => {
            let num_experts = *num_experts;
            let top_k = *top_k;
            let intermediate_size = *intermediate_size;
            let hidden_size = *hidden_size;
            if let Some((group_size, bits)) = *affine {
                let gate_bits = gate_bits.unwrap_or(bits.up());
                let bits = bits.tokens();
                quote! {
                    let #name = crate::__gpu::layers_moe::FusedMoELayer::load_affine(
                        gw,
                        #prefix,
                        #num_experts,
                        #top_k,
                        #intermediate_size,
                        #hidden_size,
                        #group_size,
                        #bits,
                        #gate_bits,
                    )?;
                }
            } else {
                quote! {
                    let #name = crate::__gpu::layers_moe::FusedMoELayer::load(
                        gw,
                        #prefix,
                        #num_experts,
                        #top_k,
                        #intermediate_size,
                        #hidden_size,
                        stream,
                    )?;
                }
            }
        }
        FieldLoad::SharedFusedMoe {
            prefix,
            num_experts,
            top_k,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            hidden_size,
            affine,
            gate_bits,
        } => {
            let num_experts = *num_experts;
            let top_k = *top_k;
            let moe_intermediate_size = *moe_intermediate_size;
            let shared_expert_intermediate_size = *shared_expert_intermediate_size;
            let hidden_size = *hidden_size;
            if let Some((group_size, bits)) = *affine {
                let gate_bits = gate_bits.unwrap_or(bits.up());
                let bits = bits.tokens();
                quote! {
                    let #name = crate::__gpu::layers_moe::SharedFusedMoELayer::load_affine(
                        gw,
                        #prefix,
                        #num_experts,
                        #top_k,
                        #moe_intermediate_size,
                        #shared_expert_intermediate_size,
                        #hidden_size,
                        #group_size,
                        #bits,
                        #gate_bits,
                    )?;
                }
            } else {
                quote! {
                    let #name = crate::__gpu::layers_moe::SharedFusedMoELayer::load(
                        gw,
                        #prefix,
                        #num_experts,
                        #top_k,
                        #moe_intermediate_size,
                        #shared_expert_intermediate_size,
                        #hidden_size,
                        stream,
                    )?;
                }
            }
        }
        FieldLoad::GemmaRouter {
            prefix,
            num_experts,
            hidden_size,
            affine,
        } => {
            let num_experts = *num_experts;
            let hidden_size = *hidden_size;
            let affine = gemma_router_affine_ts(*affine);
            quote! {
                let #name = crate::__gpu::layers_moe::GemmaRouterLayer::load(
                    gw,
                    #prefix,
                    #num_experts,
                    #hidden_size,
                    #affine,
                )?;
            }
        }
        FieldLoad::GemmaSwitchGlu {
            prefix,
            num_experts,
            top_k,
            moe_intermediate_size,
            hidden_size,
            group_size,
            bits,
        } => {
            let num_experts = *num_experts;
            let top_k = *top_k;
            let moe_intermediate_size = *moe_intermediate_size;
            let hidden_size = *hidden_size;
            let group_size = *group_size;
            let bits = *bits;
            quote! {
                let #name = crate::__gpu::layers_moe::SwitchGluExpertsLayer::load(
                    gw,
                    #prefix,
                    #num_experts,
                    #top_k,
                    #moe_intermediate_size,
                    #hidden_size,
                    #group_size,
                    #bits,
                )?;
            }
        }
        FieldLoad::GptOssMoe {
            prefix,
            num_experts,
            top_k,
            intermediate_size,
            hidden_size,
            experts,
            router,
        } => {
            let num_experts = *num_experts;
            let top_k = *top_k;
            let intermediate_size = *intermediate_size;
            let hidden_size = *hidden_size;
            // Op-keyed arm: the Dense/verbatim config reaches here too and
            // must still codegen (it is never the runtime-selected
            // specialization), so default its storage params —
            // the GemmaSwitchGlu tolerance.
            let codes =
                codes_tokens(experts.unwrap_or(crate::quantization::DENSE_CONFIG_EXPERT_CODES));
            let router = router_codes_tokens(
                router.unwrap_or(crate::quantization::DENSE_CONFIG_EXPERT_CODES),
            );
            quote! {
                let #name = crate::__gpu::layers_moe::GptOssMoELayer::load(
                    gw,
                    #prefix,
                    #num_experts,
                    #top_k,
                    #intermediate_size,
                    #hidden_size,
                    #codes,
                    #router,
                )?;
            }
        }
    }
}

/// A gpt-oss router's storage as an emitted constant: the router loads dequantized from
/// MLX-affine codes, so a router stored otherwise fails the expansion, naming its storage.
fn router_codes_tokens(router: scratchy_tensors::Codes) -> TokenStream {
    assert!(
        router.is_affine(),
        "a gpt-oss router stored {router:?} has no loader: it dequantizes MLX-affine codes"
    );
    codes_tokens(router)
}

/// `codes` as an emitted constant: evaluated at compile time, so the emitted model names only
/// storage a format takes.
fn codes_tokens(codes: scratchy_tensors::Codes) -> TokenStream {
    let format = format_ident!("{}", codes.format().name());
    let (bits, group) = (codes.bits(), codes.group());
    quote! {
        {
            const CODES: ::scratchy_tensors::Codes = match ::scratchy_tensors::Codes::new(
                ::scratchy_tensors::CodesFormat::#format,
                #bits,
                #group,
            ) {
                ::core::option::Option::Some(codes) => codes,
                ::core::option::Option::None => panic!("a storage format's own widths"),
            };
            CODES
        }
    }
}

/// Quote a [`FieldLoad::GemmaRouter::affine`] `Option<(u32, u32)>` for the
/// emitted load call — the full `::core` path so it survives whatever `use`
/// the emitted module carries. Both load emissions (single and layered) take
/// the SAME token stream.
fn gemma_router_affine_ts(affine: Option<(u32, u32)>) -> TokenStream {
    match affine {
        Some((group_size, bits)) => {
            let group_size = proc_macro2::Literal::u32_unsuffixed(group_size);
            let bits = proc_macro2::Literal::u32_unsuffixed(bits);
            quote! { ::core::option::Option::Some((#group_size, #bits)) }
        }
        None => quote! { ::core::option::Option::None },
    }
}

/// The affine bits a layered plan's load call takes: one width, or a fused-MoE bank's
/// per-projection widths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlanBits {
    Width(u32),
    Expert(crate::quantization::ExpertBits),
}

impl quote::ToTokens for PlanBits {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        match self {
            Self::Width(b) => proc_macro2::Literal::u32_unsuffixed(*b).to_tokens(tokens),
            Self::Expert(b) => b.tokens().to_tokens(tokens),
        }
    }
}

/// The on-disk affine bits a layered plan loads with, if any. Used
/// to detect MLX-native mixed/dynamic-quant groups (OptiQ) where numbered
/// layers differ in bits, so the layered emit can switch to a per-layer
/// loader. `None` for plans with no single affine bits.
fn field_load_affine_bits(plan: &FieldLoad) -> Option<PlanBits> {
    match plan {
        FieldLoad::LinearAffine { bits, .. }
        | FieldLoad::LinearAffineConcat { bits, .. }
        | FieldLoad::LinearAffineRowConcat { bits, .. }
        | FieldLoad::GemmaSwitchGlu { bits, .. } => Some(PlanBits::Width(*bits)),
        // MoE bundles carry the routed-expert bits in `affine`; the router
        // `gate_bits` is uniform across layers so it stays out of the
        // per-layer gather (the collapsed layer-0 plan supplies it).
        FieldLoad::FusedMoe { affine, .. } | FieldLoad::SharedFusedMoe { affine, .. } => {
            affine.map(|(_, b)| PlanBits::Expert(b))
        }
        FieldLoad::GptOssMoe { experts, .. } => experts.map(|c| PlanBits::Width(c.bits())),
        _ => None,
    }
}

/// Emit the let-binding(s) for one [`AccessorGroup`].
///
/// - `Unindexed` → one `let <base> = <load_call>;` (delegates to
///   [`emit_unindexed_let`]).
/// - `LayeredContiguous` → one `let <base>: Vec<T> = (0..N).map(|layer|
///   { … }).collect()?;`. The per-iteration body comes from
///   [`emit_layered_load_body`], which rewrites the layer-0-baked
///   prefix(es) into runtime `format!()` calls.
/// - `LayeredSparse` → one `let <base>_<L> = …;` per entry — same
///   shape as the legacy pre-Vec-compression let chain. Used when
///   the layered family has gaps or doesn't start at layer 0
///   (e.g. DeepSeek MoE on layers 1..N), since `Vec[layer as usize]`
///   would be off-by-one without an offset.
pub(in crate::codegen) fn emit_group_let(
    group: &AccessorGroup<'_>,
    plans: &std::collections::BTreeMap<String, &FieldLoad>,
    model: &ModelParams,
    tp_world_size: u8,
    is_vision: bool,
    // Whether a concatenated weight loads packed (`TargetEmitter::loads_concat_packed`).
    packed_concat: bool,
) -> TokenStream {
    match group.kind {
        AccessorGroupKind::Unindexed => {
            let base_ident = syn::Ident::new(&group.base, proc_macro2::Span::call_site());
            let acc = group.entries[0].1;
            let plan = plans
                .get(&acc.name.to_string())
                .copied()
                .expect("unindexed accessor missing from plan map");
            emit_unindexed_let(&base_ident, plan, tp_world_size, packed_concat)
        }
        AccessorGroupKind::LayeredSparse => {
            // Each entry keeps its per-layer field name and gets
            // its own per-FieldLoad let — same as the pre-grouping
            // codegen. Order follows `entries`'s sort by layer
            // index.
            let lets: Vec<TokenStream> = group
                .entries
                .iter()
                .map(|(_, acc)| {
                    let plan = plans
                        .get(&acc.name.to_string())
                        .copied()
                        .expect("sparse-layered accessor missing from plan map");
                    emit_unindexed_let(&acc.name, plan, tp_world_size, packed_concat)
                })
                .collect();
            quote! { #(#lets)* }
        }
        AccessorGroupKind::LayeredContiguous => {
            let base_ident = syn::Ident::new(&group.base, proc_macro2::Span::call_site());
            // Plan from the first entry (layer 0). All entries share
            // this plan modulo prefix; emit_layered_load_body
            // delegates to a `crate::__gpu::load_layered_*`
            // helper that owns the (0..N).map().collect() loop. The
            // call site collapses to one line of expanded source.
            let l0 = group.entries[0].1;
            let plan = plans
                .get(&l0.name.to_string())
                .copied()
                .expect("layered group's layer-0 accessor missing from plan map");
            // MLX-native mixed/dynamic quant (OptiQ): each per-layer
            // accessor was planned at its own layer index, so a group whose
            // layers ship different bit-widths yields differing plan bits.
            // Gather them; `Some(vec)` only when heterogeneous (uniform
            // groups keep the byte-identical single-bits fast path).
            let per_layer_bits: Option<Vec<PlanBits>> = {
                let bits: Vec<Option<PlanBits>> = group
                    .entries
                    .iter()
                    .map(|(_, acc)| {
                        plans
                            .get(&acc.name.to_string())
                            .and_then(|p| field_load_affine_bits(p))
                    })
                    .collect();
                match bits.iter().all(Option::is_some) {
                    true => {
                        let v: Vec<PlanBits> = bits.into_iter().map(Option::unwrap).collect();
                        (v.iter().any(|b| *b != v[0])).then_some(v)
                    }
                    false => None,
                }
            };
            // `n_layers` may be less than `num_hidden_layers` — a
            // contiguous-from-zero group can be partial (e.g.
            // DeepSeek's `mlp_down_proj` is layer 0 only; layers 1..N
            // use `moe` instead). The helper is parameterized by
            // `entries.len()`, and the static-slice rows only ever
            // index 0..n_layers, so partial coverage is fine.
            let n_layers = group.entries.len() as u32;
            // Vision-side layered root: `<default_root>.<layered_subpath>`
            // baked from `vision_safetensors_layout` in the per-arch config.
            // Examples: `visual.blocks` (Qwen), `vision_tower.vision_model
            // .encoder.layers` (Gemma3-MM). `None` for decoder bodies.
            let vision_root_owned: Option<String> = if is_vision {
                let layout = model
                    .arch
                    .safetensors
                    .clone()
                    .expect("vision safetensors layout enforced at config parse");
                Some(format!(
                    "{}.{}",
                    layout.default_root, layout.layered_subpath
                ))
            } else {
                None
            };
            // Decoder-side layered root, from the one decoder-root
            // resolution [`safetensors_prefix`] also keys by.
            let decoder_root_owned = under_root(&model.arch.decoder_root(), "layers");
            let call = emit_layered_load_body(
                plan,
                n_layers,
                tp_world_size,
                vision_root_owned.as_deref(),
                &decoder_root_owned,
                per_layer_bits.as_deref(),
                packed_concat,
            );
            quote! {
                let #base_ident = #call;
            }
        }
    }
}

/// Emit the full `Result<Vec<T>>` expression for a layered
/// accessor's load. Delegates to a `crate::__gpu::load_layered_*`
/// helper that owns the `(0..N).map(|layer| Type::load(…)).collect()`
/// loop, replacing the previous emit-the-closure-body shape. Each
/// call site collapses from ~4 lines (typed Vec annotation, range,
/// closure, collect) to one.
///
/// `LinearTiedToEmbedding` is unreachable here — tied embedding
/// only attaches to the `lm_head` accessor, which is unindexed.
/// `DeepSeekV2Moe` falls through to a layered-MoE helper still
/// emitted inline (only DeepSeek arches use it; not worth a helper
/// crossing the scratchy-forward-compiler / target-crate seam).
fn emit_layered_load_body(
    plan: &FieldLoad,
    n_layers: u32,
    tp_world_size: u8,
    // A vision body's per-model layered root; `None` for a decoder body.
    vision_layered_root: Option<&str>,
    decoder_layered_root: &str,
    // `Some(bits per layer)` when this layered group is MLX-native
    // mixed/dynamic quant (OptiQ) with differing per-layer bit-widths;
    // the affine arms then emit the per-layer loader. `None` = uniform.
    per_layer_bits: Option<&[PlanBits]>,
    // Whether a concatenated weight loads packed (`TargetEmitter::loads_concat_packed`).
    packed_concat: bool,
) -> TokenStream {
    use crate::tp_lowering::{ShardKind, shard_kind_for_dotted_prefix};
    let is_vision = vision_layered_root.is_some();
    let n_lit = proc_macro2::Literal::u32_unsuffixed(n_layers);
    // Literal `[b0, b1, ...]` per-layer bits slice for the mixed loaders.
    let per_layer_bits_lit: Option<TokenStream> =
        per_layer_bits.map(|bits| quote! { &[ #(#bits),* ] });
    let tp_world_lit = proc_macro2::Literal::u8_unsuffixed(tp_world_size);
    let sharded = tp_world_size > 1;
    // Build the `<root>.0.` form for `layered_suffix` /
    // `layer_templated_prefix_expr` consumers. `None` for decoder bodies.
    let vision_zero_prefix: Option<String> = vision_layered_root.map(|r| format!("{r}.0."));
    let vision_zero_prefix_ref: Option<&str> = vision_zero_prefix.as_deref();
    let vision_root_lit_opt: Option<TokenStream> = vision_layered_root.map(|root| {
        let lit = syn::LitStr::new(root, proc_macro2::Span::call_site());
        quote! { #lit }
    });
    // Decoder layered root literal for the `*_with_root`-aware
    // load_layered_* helpers. `"model.layers"` for text-only and
    // Qwen-style VL; `"language_model.model.layers"` (or wherever
    // `decoder_safetensors_prefix` points) for Gemma3-MM-style arches
    // where HF nests the text decoder.
    let dec_root_lit: TokenStream = {
        let lit = syn::LitStr::new(decoder_layered_root, proc_macro2::Span::call_site());
        quote! { #lit }
    };
    // `<decoder_root>.0.` form for `layered_suffix` /
    // `layer_templated_prefix_expr` consumers under decoder bodies
    // whose variant overrides the default `model.layers.<L>.<suffix>`
    // template (Gemma3-MM nests under `language_model.<...>`). Empty
    // when the root is the canonical `model.layers` (no override).
    let decoder_zero_prefix: Option<String> = if decoder_layered_root != "model.layers" {
        Some(format!("{decoder_layered_root}.0."))
    } else {
        None
    };
    let decoder_zero_prefix_ref: Option<&str> = decoder_zero_prefix.as_deref();
    // Root literal for the quantized layered loaders (affine / nvfp4),
    // whose helpers take the root as a plain string parameter: the
    // vision layout's `<root>.<subpath>` under vision bodies, else the
    // decoder root. Written when only text was ever quantized — a
    // quantized vision tower with `#dec_root_lit` queries
    // `model.layers.<L>.<leaf>` and fails the load on the first block.
    let quant_root_lit: TokenStream = if is_vision {
        vision_root_lit_opt
            .clone()
            .expect("is_vision=true requires vision_layered_root")
    } else {
        dec_root_lit.clone()
    };
    match plan {
        FieldLoad::Embedding(prefix) => {
            let suffix = layered_suffix(prefix, vision_zero_prefix_ref, decoder_zero_prefix_ref);
            // Embedding is vocab-parallel at tp>1 (matches Python
            // VocabParallelEmbedding). Layered embed accessors don't
            // exist in any current arch but the helper is here for
            // codegen uniformity; non-`embed_tokens` last segments
            // fall back to the unsharded path.
            let kind = shard_kind_for_dotted_prefix(prefix);
            if sharded && kind == ShardKind::ShardDim0 {
                quote! {
                    crate::__gpu::load_layered_embedding_sharded(
                        gw, #n_lit, #dec_root_lit, #suffix, tp_rank as usize, #tp_world_lit as usize,
                    )?
                }
            } else {
                quote! {
                    crate::__gpu::load_layered_embedding(gw, #n_lit, #dec_root_lit, #suffix)?
                }
            }
        }
        FieldLoad::EmbeddingAffine { .. } | FieldLoad::EmbeddingAffineDequant { .. } => {
            // No per-arch model in the int4 P2 coverage matrix has a
            // *layered* affine embedding — `embed_tokens` is top-level
            // on every Llama / Qwen / Mistral / Gemma / DeepSeek-V3 4bit
            // checkpoint. The unindexed `emit_unindexed_let` arm covers
            // every concrete model; if a future arch surfaces a layered
            // affine embedding, add `load_layered_affine_dequant_embedding`
            // alongside the existing layered helpers.
            panic!(
                "codegen: layered FieldLoad::EmbeddingAffine{{,Dequant}} is not wired — no model \
                 in the int4 P2 coverage matrix exercises a per-layer affine embedding"
            );
        }
        FieldLoad::RmsNorm(prefix, eps) => {
            let suffix = layered_suffix(prefix, vision_zero_prefix_ref, decoder_zero_prefix_ref);
            if is_vision {
                let root = vision_root_lit_opt
                    .clone()
                    .expect("is_vision=true requires vision_layered_root");
                quote! {
                    crate::__gpu::load_layered_rms_norm_vision(gw, #n_lit, #root, #suffix, #eps)?
                }
            } else {
                quote! {
                    crate::__gpu::load_layered_rms_norm(gw, #n_lit, #dec_root_lit, #suffix, #eps)?
                }
            }
        }
        FieldLoad::LayerNorm(prefix, eps) => {
            let suffix = layered_suffix(prefix, vision_zero_prefix_ref, decoder_zero_prefix_ref);
            if is_vision {
                let root = vision_root_lit_opt
                    .clone()
                    .expect("is_vision=true requires vision_layered_root");
                quote! {
                    crate::__gpu::load_layered_layer_norm_vision(gw, #n_lit, #root, #suffix, #eps)?
                }
            } else {
                quote! {
                    crate::__gpu::load_layered_layer_norm(gw, #n_lit, #dec_root_lit, #suffix, #eps)?
                }
            }
        }
        FieldLoad::LinearDense(prefix) => {
            let suffix = layered_suffix(prefix, vision_zero_prefix_ref, decoder_zero_prefix_ref);
            let kind = shard_kind_for_dotted_prefix(prefix);
            match (sharded, kind, is_vision) {
                (true, ShardKind::ShardDim0, _) => quote! {
                    crate::__gpu::load_layered_linear_dense_sharded(
                        gw, #n_lit, #dec_root_lit, #suffix, 0usize, tp_rank as usize, #tp_world_lit as usize,
                    )?
                },
                (true, ShardKind::ShardDim1, _) => quote! {
                    crate::__gpu::load_layered_linear_dense_sharded(
                        gw, #n_lit, #dec_root_lit, #suffix, 1usize, tp_rank as usize, #tp_world_lit as usize,
                    )?
                },
                (_, _, true) => {
                    let root = vision_root_lit_opt
                        .clone()
                        .expect("is_vision=true requires vision_layered_root");
                    quote! {
                        crate::__gpu::load_layered_linear_dense_vision(gw, #n_lit, #root, #suffix)?
                    }
                }
                (_, _, false) => quote! {
                    crate::__gpu::load_layered_linear_dense(gw, #n_lit, #dec_root_lit, #suffix)?
                },
            }
        }
        FieldLoad::LinearConcat(prefixes) => {
            let suffixes: Vec<&str> = prefixes
                .iter()
                .map(|p| layered_suffix(p, vision_zero_prefix_ref, decoder_zero_prefix_ref))
                .collect();
            // Always column-parallel — no row-parallel concat exists.
            // A target that loads concats packed routes the layered helper to the stream-free
            // `_concat_packed` path; any other keeps the stream-
            // based GGUF / vision / sharded variants.
            if packed_concat {
                // Vision bodies use the per-MODEL vision layered root
                // (Qwen2.5-VL's fused gate_up under `vision_tower.
                // blocks`); the decoder root here would query
                // `model.layers.<L>.<leaf>` and fail the load.
                let root = if is_vision {
                    vision_root_lit_opt
                        .clone()
                        .expect("is_vision=true requires vision_layered_root")
                } else {
                    dec_root_lit.clone()
                };
                quote! {
                    crate::__gpu::load_layered_linear_dense_concat_packed(
                        gw,
                        #n_lit,
                        #root,
                        &[ #(#suffixes),* ],
                    )?
                }
            } else if sharded {
                quote! {
                    crate::__gpu::load_layered_linear_dense_concat_sharded(
                        gw,
                        #n_lit,
                        #dec_root_lit,
                        &[ #(#suffixes),* ],
                        stream,
                        tp_rank as usize,
                        #tp_world_lit as usize,
                    )?
                }
            } else if is_vision {
                // Vision-prelude per-block prefix is `<root>.<L>.`,
                // baked from `vision_safetensors_layout` in the per-
                // arch config (e.g. `visual.blocks` for Qwen,
                // `vision_tower.vision_model.encoder.layers` for
                // Gemma3-MM).
                let root = vision_root_lit_opt
                    .clone()
                    .expect("is_vision=true requires vision_layered_root");
                quote! {
                    crate::__gpu::load_layered_linear_dense_concat_vision(
                        gw,
                        #n_lit,
                        #root,
                        &[ #(#suffixes),* ],
                        stream,
                    )?
                }
            } else {
                quote! {
                    crate::__gpu::load_layered_linear_dense_concat(
                        gw,
                        #n_lit,
                        #dec_root_lit,
                        &[ #(#suffixes),* ],
                        stream,
                    )?
                }
            }
        }
        FieldLoad::LinearTiedToEmbedding { .. } => panic!(
            "LinearTiedToEmbedding is only ever used for the unindexed \
             `lm_head` accessor — should never appear in a layered group"
        ),
        FieldLoad::RawLinear(_) => panic!(
            "RawLinear (nn.Parameter) is global by construction — \
             should never appear in a layered group"
        ),
        FieldLoad::LinearAffine {
            prefix,
            group_size,
            bits,
            in_features,
        } => {
            let suffix = layered_suffix(prefix, vision_zero_prefix_ref, decoder_zero_prefix_ref);
            let gs_lit = proc_macro2::Literal::u32_unsuffixed(*group_size);
            let bits_lit = proc_macro2::Literal::u32_unsuffixed(*bits);
            let inf_lit = proc_macro2::Literal::u32_unsuffixed(*in_features);
            // INT4 P3/P4 forward-time path (post-C4b): per-layer
            // AffineQuant LinearLayers kept on device for the qmv /
            // qmm_t kernels. When the group
            // is MLX-native mixed-bit (OptiQ), route to the per-layer
            // loader with the gathered bits slice; both paths thread the
            // manifest in_features so the loader's packed-width guard fires.
            match &per_layer_bits_lit {
                Some(bits_slice) => quote! {
                    crate::__gpu::load_layered_linear_affine_quant_mixed(
                        gw, #n_lit, #quant_root_lit, #suffix, #gs_lit, #bits_slice, #inf_lit,
                    )?
                },
                None => quote! {
                    crate::__gpu::load_layered_linear_affine_quant(
                        gw, #n_lit, #quant_root_lit, #suffix, #gs_lit, #bits_lit, #inf_lit,
                    )?
                },
            }
        }
        FieldLoad::LinearAffineConcat {
            prefixes,
            group_size,
            bits,
            in_features,
        } => {
            let suffixes: Vec<TokenStream> = prefixes
                .iter()
                .map(|p| {
                    let s = layered_suffix(p, vision_zero_prefix_ref, decoder_zero_prefix_ref);
                    quote! { #s }
                })
                .collect();
            let gs_lit = proc_macro2::Literal::u32_unsuffixed(*group_size);
            let bits_lit = proc_macro2::Literal::u32_unsuffixed(*bits);
            let inf_lit = proc_macro2::Literal::u32_unsuffixed(*in_features);
            match &per_layer_bits_lit {
                Some(bits_slice) => quote! {
                    crate::__gpu::load_layered_linear_affine_dequant_concat_as_dense_mixed(
                        gw, #n_lit, #quant_root_lit, &[ #(#suffixes),* ], #gs_lit, #bits_slice, #inf_lit,
                    )?
                },
                None => quote! {
                    crate::__gpu::load_layered_linear_affine_dequant_concat_as_dense(
                        gw, #n_lit, #quant_root_lit, &[ #(#suffixes),* ], #gs_lit, #bits_lit, #inf_lit,
                    )?
                },
            }
        }
        FieldLoad::LinearAffineRowConcat {
            prefixes,
            group_size,
            bits,
            in_features,
        } => {
            assert!(
                per_layer_bits_lit.is_none(),
                "a packed-rows linear loads at one width across its layers"
            );
            let suffixes = prefixes.iter().map(|p| {
                let s = layered_suffix(p, vision_zero_prefix_ref, decoder_zero_prefix_ref);
                quote! { #s }
            });
            let gs_lit = proc_macro2::Literal::u32_unsuffixed(*group_size);
            let bits_lit = proc_macro2::Literal::u32_unsuffixed(*bits);
            let inf_lit = proc_macro2::Literal::u32_unsuffixed(*in_features);
            quote! {
                crate::__gpu::load_layered_linear_affine_quant_rows_concat(
                    gw, #n_lit, #quant_root_lit, &[ #(#suffixes),* ], #gs_lit, #bits_lit, #inf_lit,
                )?
            }
        }
        FieldLoad::LinearNvfp4 { prefix, group_size } => {
            let suffix = layered_suffix(prefix, vision_zero_prefix_ref, decoder_zero_prefix_ref);
            let gs_lit = proc_macro2::Literal::u32_unsuffixed(*group_size);
            quote! {
                crate::__gpu::load_layered_linear_nvfp4_quant(
                    gw, #n_lit, #quant_root_lit, #suffix, #gs_lit,
                )?
            }
        }
        FieldLoad::LinearNvfp4Concat {
            prefixes,
            group_size,
        } => {
            let suffixes: Vec<TokenStream> = prefixes
                .iter()
                .map(|p| {
                    let s = layered_suffix(p, vision_zero_prefix_ref, decoder_zero_prefix_ref);
                    quote! { #s }
                })
                .collect();
            let gs_lit = proc_macro2::Literal::u32_unsuffixed(*group_size);
            quote! {
                crate::__gpu::load_layered_linear_nvfp4_quant_concat(
                    gw, #n_lit, #quant_root_lit, &[ #(#suffixes),* ], #gs_lit,
                )?
            }
        }
        FieldLoad::MarlinLinear { prefixes, .. } => {
            if prefixes.len() == 1 {
                let suffix = layered_suffix(
                    &prefixes[0],
                    vision_zero_prefix_ref,
                    decoder_zero_prefix_ref,
                );
                quote! {
                    crate::__gpu::load_layered_marlin_linear(
                        gw, #n_lit, #dec_root_lit, #suffix, marlin_storage, __marlin_ws, __device_id,
                    )?
                }
            } else {
                let suffixes: Vec<&str> = prefixes
                    .iter()
                    .map(|p| layered_suffix(p, vision_zero_prefix_ref, decoder_zero_prefix_ref))
                    .collect();
                quote! {
                    crate::__gpu::load_layered_marlin_linear_concat(
                        gw, #n_lit, #dec_root_lit,
                        &[ #(#suffixes),* ],
                        marlin_storage, __marlin_ws, __device_id,
                    )?
                }
            }
        }
        FieldLoad::Fp8Linear { prefixes } => {
            if prefixes.len() == 1 {
                let suffix = layered_suffix(
                    &prefixes[0],
                    vision_zero_prefix_ref,
                    decoder_zero_prefix_ref,
                );
                quote! {
                    crate::__gpu::load_layered_fp8_linear(
                        gw, #n_lit, #dec_root_lit, #suffix, __fp8_dtype,
                    )?
                }
            } else {
                let suffixes: Vec<&str> = prefixes
                    .iter()
                    .map(|p| layered_suffix(p, vision_zero_prefix_ref, decoder_zero_prefix_ref))
                    .collect();
                quote! {
                    crate::__gpu::load_layered_fp8_linear_concat(
                        gw, #n_lit, #dec_root_lit,
                        &[ #(#suffixes),* ],
                        __fp8_dtype,
                    )?
                }
            }
        }
        FieldLoad::Fp8BlockLinear { prefixes } => {
            if prefixes.len() == 1 {
                let suffix = layered_suffix(
                    &prefixes[0],
                    vision_zero_prefix_ref,
                    decoder_zero_prefix_ref,
                );
                quote! {
                    crate::__gpu::load_layered_fp8_block_linear(
                        gw, #n_lit, #dec_root_lit, #suffix, __fp8_dtype,
                    )?
                }
            } else {
                let suffixes: Vec<&str> = prefixes
                    .iter()
                    .map(|p| layered_suffix(p, vision_zero_prefix_ref, decoder_zero_prefix_ref))
                    .collect();
                quote! {
                    crate::__gpu::load_layered_fp8_block_linear_concat(
                        gw, #n_lit, #dec_root_lit,
                        &[ #(#suffixes),* ],
                        __fp8_dtype,
                    )?
                }
            }
        }
        FieldLoad::Bnb4Linear {
            prefixes,
            out_features_per_shard,
            in_features,
            blocksize,
        } => {
            let in_features = *in_features as usize;
            let blocksize = *blocksize as usize;
            let outs: Vec<proc_macro2::Literal> = out_features_per_shard
                .iter()
                .map(|o| proc_macro2::Literal::usize_unsuffixed(*o as usize))
                .collect();
            if prefixes.len() == 1 {
                let suffix = layered_suffix(
                    &prefixes[0],
                    vision_zero_prefix_ref,
                    decoder_zero_prefix_ref,
                );
                let out = &outs[0];
                quote! {
                    crate::__gpu::load_layered_bnb4(
                        gw, #n_lit, #dec_root_lit, #suffix,
                        __bnb_code, __bnb_scratch,
                        #out, #in_features, #blocksize,
                    )?
                }
            } else {
                let suffixes: Vec<&str> = prefixes
                    .iter()
                    .map(|p| layered_suffix(p, vision_zero_prefix_ref, decoder_zero_prefix_ref))
                    .collect();
                quote! {
                    crate::__gpu::load_layered_bnb4_concat(
                        gw, #n_lit, #dec_root_lit,
                        &[ #(#suffixes),* ],
                        __bnb_code, __bnb_scratch,
                        &[ #(#outs),* ],
                        #in_features, #blocksize,
                    )?
                }
            }
        }
        FieldLoad::DeepSeekV2Moe {
            prefix,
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
        } => {
            let p = layer_templated_prefix_expr(
                prefix,
                vision_zero_prefix_ref,
                decoder_zero_prefix_ref,
            );
            let n_routed_experts = *n_routed_experts;
            let n_shared_experts = *n_shared_experts;
            let top_k = *top_k;
            let moe_intermediate_size = *moe_intermediate_size;
            let hidden_size = *hidden_size;
            let norm_topk_prob = *norm_topk_prob;
            let routed_scaling_factor = *routed_scaling_factor;
            let use_sigmoid = *use_sigmoid;
            let n_expert_group = *n_expert_group;
            let topk_group = *topk_group;
            quote! {
                (0u32..#n_lit)
                    .map(|layer: u32| -> ::anyhow::Result<_> {
                        crate::__gpu::layers_moe::DeepSeekV2MoELayer::load(
                            gw,
                            &#p,
                            #n_routed_experts,
                            #n_shared_experts,
                            #top_k,
                            #moe_intermediate_size,
                            #hidden_size,
                            #norm_topk_prob,
                            #routed_scaling_factor,
                            #use_sigmoid,
                            #n_expert_group,
                            #topk_group,
                            stream,
                        )
                    })
                    .collect::<::anyhow::Result<::std::vec::Vec<_>>>()?
            }
        }
        FieldLoad::GatedDeltaNet(prefix) => {
            let p = layer_templated_prefix_expr(
                prefix,
                vision_zero_prefix_ref,
                decoder_zero_prefix_ref,
            );
            quote! {
                (0u32..#n_lit)
                    .map(|layer: u32| -> ::anyhow::Result<_> {
                        crate::__gpu::layers::GatedDeltaNetLayer::load(gw, &#p)
                    })
                    .collect::<::anyhow::Result<::std::vec::Vec<_>>>()?
            }
        }
        FieldLoad::RawTensor(prefix) => {
            let p = layer_templated_prefix_expr(
                prefix,
                vision_zero_prefix_ref,
                decoder_zero_prefix_ref,
            );
            quote! {
                (0u32..#n_lit)
                    .map(|layer: u32| -> ::anyhow::Result<_> {
                        gw.take(&#p)
                    })
                    .collect::<::anyhow::Result<::std::vec::Vec<_>>>()?
            }
        }
        FieldLoad::DeepSeekV2Fp8BlockMoe {
            prefix,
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
        } => {
            let p = layer_templated_prefix_expr(
                prefix,
                vision_zero_prefix_ref,
                decoder_zero_prefix_ref,
            );
            let n_routed_experts = *n_routed_experts;
            let n_shared_experts = *n_shared_experts;
            let top_k = *top_k;
            let moe_intermediate_size = *moe_intermediate_size;
            let hidden_size = *hidden_size;
            let norm_topk_prob = *norm_topk_prob;
            let routed_scaling_factor = *routed_scaling_factor;
            let use_sigmoid = *use_sigmoid;
            let n_expert_group = *n_expert_group;
            let topk_group = *topk_group;
            quote! {
                (0u32..#n_lit)
                    .map(|layer: u32| -> ::anyhow::Result<_> {
                        crate::__gpu::layers_moe::DeepSeekV2Fp8BlockMoELayer::load(
                            gw,
                            &#p,
                            #n_routed_experts,
                            #n_shared_experts,
                            #top_k,
                            #moe_intermediate_size,
                            #hidden_size,
                            #norm_topk_prob,
                            #routed_scaling_factor,
                            #use_sigmoid,
                            #n_expert_group,
                            #topk_group,
                            __fp8_dtype,
                            stream,
                        )
                    })
                    .collect::<::anyhow::Result<::std::vec::Vec<_>>>()?
            }
        }
        FieldLoad::DeepSeekV2GgmlMoe {
            prefix,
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
        } => {
            let p = layer_templated_prefix_expr(
                prefix,
                vision_zero_prefix_ref,
                decoder_zero_prefix_ref,
            );
            let n_routed_experts = *n_routed_experts;
            let n_shared_experts = *n_shared_experts;
            let top_k = *top_k;
            let moe_intermediate_size = *moe_intermediate_size;
            let hidden_size = *hidden_size;
            let norm_topk_prob = *norm_topk_prob;
            let routed_scaling_factor = *routed_scaling_factor;
            let use_sigmoid = *use_sigmoid;
            let n_expert_group = *n_expert_group;
            let topk_group = *topk_group;
            quote! {
                (0u32..#n_lit)
                    .map(|layer: u32| -> ::anyhow::Result<_> {
                        crate::__gpu::layers_moe::DeepSeekV2GgmlMoELayer::load_gguf(
                            gw,
                            &#p,
                            #n_routed_experts,
                            #n_shared_experts,
                            #top_k,
                            #moe_intermediate_size,
                            #hidden_size,
                            #norm_topk_prob,
                            #routed_scaling_factor,
                            #use_sigmoid,
                            #n_expert_group,
                            #topk_group,
                            stream,
                        )
                    })
                    .collect::<::anyhow::Result<::std::vec::Vec<_>>>()?
            }
        }
        FieldLoad::FusedMoe {
            prefix,
            num_experts,
            top_k,
            intermediate_size,
            hidden_size,
            affine,
            gate_bits,
        } => {
            let p = layer_templated_prefix_expr(
                prefix,
                vision_zero_prefix_ref,
                decoder_zero_prefix_ref,
            );
            let num_experts = *num_experts;
            let top_k = *top_k;
            let intermediate_size = *intermediate_size;
            let hidden_size = *hidden_size;
            if let Some((group_size, bits)) = *affine {
                let gate_bits = gate_bits.unwrap_or(bits.up());
                // Per-layer routed-expert bits for MLX mixed/dynamic quant
                // (OptiQ); single width otherwise.
                let bits_expr: TokenStream = match &per_layer_bits_lit {
                    Some(bits_slice) => quote! { (#bits_slice)[layer as usize] },
                    None => bits.tokens(),
                };
                quote! {
                    (0u32..#n_lit)
                        .map(|layer: u32| -> ::anyhow::Result<_> {
                            crate::__gpu::layers_moe::FusedMoELayer::load_affine(
                                gw,
                                &#p,
                                #num_experts,
                                #top_k,
                                #intermediate_size,
                                #hidden_size,
                                #group_size,
                                #bits_expr,
                                #gate_bits,
                            )
                        })
                        .collect::<::anyhow::Result<::std::vec::Vec<_>>>()?
                }
            } else {
                quote! {
                    (0u32..#n_lit)
                        .map(|layer: u32| -> ::anyhow::Result<_> {
                            crate::__gpu::layers_moe::FusedMoELayer::load(
                                gw,
                                &#p,
                                #num_experts,
                                #top_k,
                                #intermediate_size,
                                #hidden_size,
                                stream,
                            )
                        })
                        .collect::<::anyhow::Result<::std::vec::Vec<_>>>()?
                }
            }
        }
        FieldLoad::SharedFusedMoe {
            prefix,
            num_experts,
            top_k,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            hidden_size,
            affine,
            gate_bits,
        } => {
            let p = layer_templated_prefix_expr(
                prefix,
                vision_zero_prefix_ref,
                decoder_zero_prefix_ref,
            );
            let num_experts = *num_experts;
            let top_k = *top_k;
            let moe_intermediate_size = *moe_intermediate_size;
            let shared_expert_intermediate_size = *shared_expert_intermediate_size;
            let hidden_size = *hidden_size;
            if let Some((group_size, bits)) = *affine {
                let gate_bits = gate_bits.unwrap_or(bits.up());
                let bits_expr: TokenStream = match &per_layer_bits_lit {
                    Some(bits_slice) => quote! { (#bits_slice)[layer as usize] },
                    None => bits.tokens(),
                };
                quote! {
                    (0u32..#n_lit)
                        .map(|layer: u32| -> ::anyhow::Result<_> {
                            crate::__gpu::layers_moe::SharedFusedMoELayer::load_affine(
                                gw,
                                &#p,
                                #num_experts,
                                #top_k,
                                #moe_intermediate_size,
                                #shared_expert_intermediate_size,
                                #hidden_size,
                                #group_size,
                                #bits_expr,
                                #gate_bits,
                            )
                        })
                        .collect::<::anyhow::Result<::std::vec::Vec<_>>>()?
                }
            } else {
                quote! {
                    (0u32..#n_lit)
                        .map(|layer: u32| -> ::anyhow::Result<_> {
                            crate::__gpu::layers_moe::SharedFusedMoELayer::load(
                                gw,
                                &#p,
                                #num_experts,
                                #top_k,
                                #moe_intermediate_size,
                                #shared_expert_intermediate_size,
                                #hidden_size,
                                stream,
                            )
                        })
                        .collect::<::anyhow::Result<::std::vec::Vec<_>>>()?
                }
            }
        }
        FieldLoad::GemmaRouter {
            prefix,
            num_experts,
            hidden_size,
            affine,
        } => {
            let p = layer_templated_prefix_expr(
                prefix,
                vision_zero_prefix_ref,
                decoder_zero_prefix_ref,
            );
            let num_experts = *num_experts;
            let hidden_size = *hidden_size;
            let affine = gemma_router_affine_ts(*affine);
            quote! {
                (0u32..#n_lit)
                    .map(|layer: u32| -> ::anyhow::Result<_> {
                        crate::__gpu::layers_moe::GemmaRouterLayer::load(
                            gw,
                            &#p,
                            #num_experts,
                            #hidden_size,
                            #affine,
                        )
                    })
                    .collect::<::anyhow::Result<::std::vec::Vec<_>>>()?
            }
        }
        FieldLoad::GemmaSwitchGlu {
            prefix,
            num_experts,
            top_k,
            moe_intermediate_size,
            hidden_size,
            group_size,
            bits,
        } => {
            let p = layer_templated_prefix_expr(
                prefix,
                vision_zero_prefix_ref,
                decoder_zero_prefix_ref,
            );
            let num_experts = *num_experts;
            let top_k = *top_k;
            let moe_intermediate_size = *moe_intermediate_size;
            let hidden_size = *hidden_size;
            let group_size = *group_size;
            let bits = *bits;
            // MLX-native mixed/dynamic quant (OptiQ): the experts ship at
            // 8-bit on the sensitive edge layers and 4-bit in the middle.
            // Index a per-layer bits slice by the loop's `layer` when the
            // group is heterogeneous; otherwise the single width.
            let bits_expr: TokenStream = match &per_layer_bits_lit {
                Some(bits_slice) => quote! { (#bits_slice)[layer as usize] },
                None => quote! { #bits },
            };
            quote! {
                (0u32..#n_lit)
                    .map(|layer: u32| -> ::anyhow::Result<_> {
                        crate::__gpu::layers_moe::SwitchGluExpertsLayer::load(
                            gw,
                            &#p,
                            #num_experts,
                            #top_k,
                            #moe_intermediate_size,
                            #hidden_size,
                            #group_size,
                            #bits_expr,
                        )
                    })
                    .collect::<::anyhow::Result<::std::vec::Vec<_>>>()?
            }
        }
        FieldLoad::GptOssMoe {
            prefix,
            num_experts,
            top_k,
            intermediate_size,
            hidden_size,
            experts,
            router,
        } => {
            let p = layer_templated_prefix_expr(
                prefix,
                vision_zero_prefix_ref,
                decoder_zero_prefix_ref,
            );
            let num_experts = *num_experts;
            let top_k = *top_k;
            let intermediate_size = *intermediate_size;
            let hidden_size = *hidden_size;
            // Op-keyed arm — the Dense/verbatim config's storage params
            // default rather than panic (the unindexed arm's tolerance).
            let codes = experts.unwrap_or(crate::quantization::DENSE_CONFIG_EXPERT_CODES);
            let router = router_codes_tokens(
                router.unwrap_or(crate::quantization::DENSE_CONFIG_EXPERT_CODES),
            );
            // Per-layer expert widths (OptiQ) — same treatment as GemmaSwitchGlu: index the
            // layers' codes when their widths differ, else the one bank's. The router's widths are
            // uniform across layers (the collapsed layer-0 plan supplies them).
            let codes_expr: TokenStream = match per_layer_bits {
                Some(widths) => {
                    let each = widths.iter().map(|w| match w {
                        PlanBits::Width(b) => codes_tokens(
                            scratchy_tensors::Codes::new(codes.format(), *b, codes.group())
                                .expect("a layer's expert width is one its bank's format takes"),
                        ),
                        PlanBits::Expert(_) => panic!("a gpt-oss bank has one width a layer"),
                    });
                    quote! { [#(#each),*][layer as usize] }
                }
                None => codes_tokens(codes),
            };
            quote! {
                (0u32..#n_lit)
                    .map(|layer: u32| -> ::anyhow::Result<_> {
                        crate::__gpu::layers_moe::GptOssMoELayer::load(
                            gw,
                            &#p,
                            #num_experts,
                            #top_k,
                            #intermediate_size,
                            #hidden_size,
                            #codes_expr,
                            #router,
                        )
                    })
                    .collect::<::anyhow::Result<::std::vec::Vec<_>>>()?
            }
        }
    }
}

/// Emit one accessor method per base name on the per-arch `Weights`
/// struct. Layered bases (`input_layernorm_0`, `input_layernorm_1`,
/// …) — backed by a single `Vec<T>` field — produce
/// `pub fn input_layernorm(&self, layer: u32) -> &RmsNorm { &self.input_layernorm[layer as usize] }`.
/// Non-layered bases get the same signature for caller uniformity;
/// the body returns `&self.<base>` and ignores the layer arg.
///
/// Compresses what used to be a 40-arm `match layer` per accessor
/// into a single slice index — the 578-line `impl Weights { … }`
/// block on commandr collapses to ~50 lines, and llama's 28k-line
/// equivalent collapses by the same proportion.
///
/// Returns an `impl Weights { ... }` block. Empty (zero accessors)
/// is fine — the impl block is then elided entirely.
pub(in crate::codegen) fn emit_weights_accessor_methods(
    accessors: &[WeightAccessor],
    dims: &ModelDims,
) -> TokenStream {
    let groups = group_accessors_by_base(accessors);
    if groups.is_empty() {
        return TokenStream::new();
    }
    // Per-method `#[cfg]` / `#[inline]` / `#[allow(dead_code)]` are
    // redundant — the impl block carries the cfg, the methods are
    // trivial enough that LLVM inlines them in release without the
    // hint, and the unused-warning is suppressed at the impl level.
    // Dropping per-method attrs collapses each accessor from ~7
    // lines to ~3.
    let methods: Vec<TokenStream> = groups
        .iter()
        .map(|g| {
            let base_ident = syn::Ident::new(&g.base, proc_macro2::Span::call_site());
            let ty = dims.handle(&g.base).map_or(&g.rust_type, |h| &h.ty);
            match g.kind {
                AccessorGroupKind::LayeredContiguous => quote! {
                    pub fn #base_ident(&self, layer: u32) -> &#ty {
                        unsafe { self.#base_ident.get_unchecked(layer as usize) }
                    }
                },
                AccessorGroupKind::Unindexed => quote! {
                    pub fn #base_ident(&self, _: u32) -> &#ty { &self.#base_ident }
                },
                AccessorGroupKind::LayeredSparse => {
                    // Per-layer fields → match arms. Codegen-issued
                    // static rows only ever pass layers that exist
                    // (guaranteed by fan_out's per-claim layer
                    // plumbing), so `unreachable_unchecked()` on non-
                    // emitted layers is safe.
                    let arms: Vec<TokenStream> = g
                        .entries
                        .iter()
                        .map(|(layer, acc)| {
                            let layer_lit = proc_macro2::Literal::u32_unsuffixed(
                                layer.expect("LayeredSparse entry has Some(layer)").0 as u32,
                            );
                            let fname = &acc.name;
                            quote! { #layer_lit => &self.#fname, }
                        })
                        .collect();
                    quote! {
                        pub fn #base_ident(&self, layer: u32) -> &#ty {
                            match layer {
                                #(#arms)*
                                _ => unsafe { ::core::hint::unreachable_unchecked() },
                            }
                        }
                    }
                }
            }
        })
        .collect();
    quote! {
        #[allow(dead_code)]
        impl Weights {
            #(#methods)*
        }
    }
}

/// The accessor RETURN TYPE for a weight kind — the second half of
/// the one accessor-ABI fact, beside
/// [`weight_kind_accessor_method`]. Both the `WeightAccessors` trait
/// emission and the tape-derived accessor set read this table, so a
/// new kind is a single-site change (adding a variant without a row
/// here is a non-exhaustive-match build error).
pub(crate) fn weight_kind_rust_type(kind: &crate::weight_vocab::WeightKind) -> TokenStream {
    // The mapping itself lives on `WeightKind` (`scratchy_subtile::handoff`) so a target's
    // compiler reads the SAME table when it compares accessor group signatures. Here it only
    // becomes tokens.
    kind.rust_type_name()
        .parse()
        .expect("weight kind rust type is a valid type path")
}

/// The `WeightAccessors` trait method a [`WeightKind`] resolves through — the key of
/// [`emit_weight_accessors_impl`]'s per-(op_idx, kind) slot-ordinal walk.
pub(crate) fn weight_kind_accessor_method(kind: &crate::weight_vocab::WeightKind) -> &'static str {
    use crate::weight_vocab::WeightKind;
    match kind {
        WeightKind::RmsNorm => "rms_norm_at",
        WeightKind::Embedding => "embedding_at",
        WeightKind::Linear => "linear_at",
        WeightKind::LayerNorm => "layer_norm_at",
        WeightKind::Marlin => "marlin_at",
        WeightKind::Bnb4 => "bnb4_at",
        WeightKind::Fp8 => "fp8_at",
        WeightKind::DeepSeekMoe => "deepseek_moe_at",
        WeightKind::DeepSeekMoeFp8 => "deepseek_moe_fp8_at",
        WeightKind::DeepSeekMoeGgml => "deepseek_moe_ggml_at",
        WeightKind::GatedDeltaNet => "gated_delta_net_at",
        WeightKind::FusedMoe => "fused_moe_at",
        WeightKind::SharedFusedMoe => "shared_fused_moe_at",
        WeightKind::GemmaRouter => "gemma_router_at",
        WeightKind::GemmaSwitchGlu => "gemma_switch_glu_at",
        WeightKind::GptOssMoe => "gpt_oss_moe_at",
        WeightKind::CosSin => "cos_sin_at",
        WeightKind::AffineQuantEmbedding => "affine_quant_embedding_at",
        WeightKind::AttnSinks => "sinks_at",
        WeightKind::Tensor => "tensor_at",
    }
}

/// Emit `impl ::scratchy_forward_compiler::WeightAccessors for Weights { ... }`
/// keyed on `(tape_index, op_idx)` per the typed-fanout design.
///
/// The variant of an `Instruction` at position `op_idx` in `tape_index`
/// fixes the *kind* of weight needed; the per-arch impl resolves
/// `(tape_index, op_idx)` → which named field on `Weights`. We walk
/// every tape_index × position, look up the recorded `weight_slots`,
/// and emit one match arm per (tape_index, op_idx, kind) triple.
///
/// Sprint 1 scope: `rms_norm_at` only. Sibling methods (`linear_at`,
/// `embedding_at`, `cos_sin_at`, MoE getters) land per sprint as
/// the matching `Instruction<W>` variants migrate off
/// `WtFn`/`CosSinFn`.
pub fn emit_weight_accessors_impl(
    canonical_lowered: &BTreeMap<WorkloadPoint, (CanonicalLowered, u32, u32, u32, SlotMap)>,
    variant_name: &str,
) -> TokenStream {
    use crate::weight_vocab::WeightKind;

    // Walk every BUCKET × position in declaration order. The tape_index
    // index in FORWARD_TABLE matches the (m, sk) row order we emit;
    // we use a synthetic "tape_index id" of `2 * row_idx + slice_idx`
    // where `slice_idx` is 0 for backbone, 1 for lm_head — matching
    // `BUCKET_BACKBONE` / `BUCKET_LM_HEAD` for the simple
    // single-tape_index case.
    //
    // For now (Sprint 1 + simple model lowering): every tape_index row
    // shares the same canonical's instruction stream, so the match
    // table only needs entries for `(BUCKET_BACKBONE, op_idx)` and
    // `(BUCKET_LM_HEAD, op_idx)` from any one tape_index row. We use
    // the first canonical entry's lowered slices as the source.
    //
    // When per-tape_index variation lands (different Impls per workload
    // point), this becomes per-tape_index-row and the tape_index encoding
    // expands; the runtime caller of `rms_norm_at` will pass the
    // matching encoded id from the FORWARD_TABLE row it dispatched
    // through.
    // For each kind, collect `(tape_index, op_idx, slot) => self.<base>(layer)`
    // match arms across every canonical's backbone and lm_head. `slot` is
    // the per-(tape_index, op_idx, kind) ordinal, derived by walking
    // `weight_slots` in declaration order and counting prior occurrences
    // of the same kind at the same op.
    use std::collections::HashMap;
    let mut by_kind: HashMap<&'static str, Vec<TokenStream>> = HashMap::new();
    // Parallel inventory used only to build the static diagnostic
    // string baked into each `*_at` body — never compiled into runtime
    // matching. `(tape_index, role, op_idx, slot, method, base)`.
    let mut slot_inventory: Vec<(u32, &'static str, u32, u32, &'static str, String)> = Vec::new();

    // Walk EVERY canonical lowered entry. Each distinct tape_index
    // (workload point) gets a pair of tape_index ids: 2*ci (backbone)
    // and 2*ci+1 (lm_head). FORWARD_TABLE rows pass these ids into
    // run/run_backbone, which forward them to run_slice → eval →
    // the per-arch WeightAccessors match arms.
    let emit_for =
        |tape_index: u32,
         role: &'static str,
         weight_slots: &[Vec<WeightSlot>],
         by_kind: &mut HashMap<&'static str, Vec<TokenStream>>,
         inventory: &mut Vec<(u32, &'static str, u32, u32, &'static str, String)>| {
            let tape_index_lit = proc_macro2::Literal::u32_unsuffixed(tape_index);
            for (op_idx, slots) in weight_slots.iter().enumerate() {
                let op_lit = proc_macro2::Literal::u32_unsuffixed(op_idx as u32);
                let kinds: Vec<WeightKind> = slots.iter().map(|s| s.kind.clone()).collect();
                for (i, slot) in slots.iter().enumerate() {
                    let key = weight_kind_accessor_method(&slot.kind);
                    let n = scratchy_subtile::handoff::accessor_slot(&kinds, i);
                    let slot_lit = proc_macro2::Literal::u32_unsuffixed(n);
                    inventory.push((
                        tape_index,
                        role,
                        op_idx as u32,
                        n,
                        key,
                        slot.base.to_string(),
                    ));
                    // `WeightSlot::base` is a `String` (it crosses into a target's compiler
                    // crate, which must not pull `syn`); the identifier is minted HERE, at the
                    // one place that emits tokens for it.
                    let base = quote::format_ident!("{}", slot.base);
                    // CosSin pulls from a `RotaryCache` field on the per-arch
                    // `Weights` struct (`wm.rotary` or `wm.rotary_local`),
                    // not from a `fn <base>(layer) -> &T` getter — rotary is
                    // shared across layers, and the cache itself owns a
                    // single `cos_sin_cache: GpuTensor`. `GpuTensor` is `Copy`,
                    // so reading the field copies the handle directly — no
                    // `.clone()` needed (it would just be a redundant copy).
                    let arm_body = match slot.kind {
                        WeightKind::CosSin => quote! {
                            self.#base.get().expect("RoPE tables are built at load, or after it (`build_rope_tables`)").cos_sin_cache
                        },
                        // The layered sinks accessor hands back a
                        // borrow; the trait hands the `Copy` handle
                        // by value.
                        WeightKind::AttnSinks => quote! { *self.#base(layer) },
                        _ => quote! { self.#base(layer) },
                    };
                    by_kind.entry(key).or_default().push(quote! {
                        (#tape_index_lit, #op_lit, #slot_lit) => #arm_body,
                    });
                }
            }
        };
    for (ci, (_wp, (cl, _, _, _, _))) in canonical_lowered.iter().enumerate() {
        let bb_id = (ci as u32) * 2;
        let lm_id = bb_id + 1;
        emit_for(
            bb_id,
            "backbone",
            &cl.backbone.weight_slots,
            &mut by_kind,
            &mut slot_inventory,
        );
        emit_for(
            lm_id,
            "lm_head",
            &cl.lm_head.weight_slots,
            &mut by_kind,
            &mut slot_inventory,
        );
    }
    // Build the per-method diagnostic summary baked into each `*_at`
    // panic body. Sort by (method, tape_index, op_idx, slot) so the
    // output reads top-to-bottom in the order the runtime resolves
    // bindings.
    let mut sorted_inv = slot_inventory.clone();
    sorted_inv.sort_by(|a, b| {
        a.4.cmp(b.4) // method
            .then(a.0.cmp(&b.0)) // tape_index
            .then(a.2.cmp(&b.2)) // op_idx
            .then(a.3.cmp(&b.3)) // slot
    });
    let method_summaries: HashMap<&'static str, String> = {
        #[allow(clippy::type_complexity)]
        let mut by_method: HashMap<
            &'static str,
            Vec<(u32, &'static str, u32, u32, String)>,
        > = HashMap::new();
        for (tape, role, op, slot, method, base) in &sorted_inv {
            by_method
                .entry(method)
                .or_default()
                .push((*tape, role, *op, *slot, base.clone()));
        }
        by_method
            .into_iter()
            .map(|(method, rows)| {
                let mut s = String::new();
                let mut cur_tape: Option<(u32, &'static str)> = None;
                for (tape, role, op, slot, base) in rows {
                    if cur_tape != Some((tape, role)) {
                        if cur_tape.is_some() {
                            s.push('\n');
                        }
                        s.push_str(&format!("    tape_index={tape} ({role}):"));
                        cur_tape = Some((tape, role));
                    }
                    s.push_str(&format!(" (op={op},slot={slot})→{base}"));
                }
                (method, s)
            })
            .collect()
    };
    // All-methods inventory for cross-kind context at the same op_idx.
    // Sorted by (tape_index, op_idx, method, slot).
    let mut all_sorted = slot_inventory.clone();
    all_sorted.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then(a.2.cmp(&b.2))
            .then(a.4.cmp(b.4))
            .then(a.3.cmp(&b.3))
    });
    let all_summary: String = {
        let mut s = String::new();
        let mut cur_tape: Option<(u32, &'static str)> = None;
        let mut cur_op: Option<u32> = None;
        for (tape, role, op, slot, method, base) in &all_sorted {
            if cur_tape != Some((*tape, role)) {
                if cur_tape.is_some() {
                    s.push('\n');
                }
                s.push_str(&format!("  tape_index={tape} ({role}):\n"));
                cur_tape = Some((*tape, role));
                cur_op = None;
            }
            if cur_op != Some(*op) {
                if cur_op.is_some() {
                    s.push('\n');
                }
                s.push_str(&format!("    op_idx={op}:"));
                cur_op = Some(*op);
            }
            s.push_str(&format!(" {method}[slot={slot}]→{base}"));
        }
        s
    };

    let variant_lit = proc_macro2::Literal::string(variant_name);
    let all_summary_lit = proc_macro2::Literal::string(&all_summary);
    let method_emit = |method: &str, ret_ty: TokenStream| -> TokenStream {
        let method_id = syn::Ident::new(method, proc_macro2::Span::call_site());
        let arms = by_kind.get(method).cloned().unwrap_or_default();
        if arms.is_empty() {
            // Default trait body already returns `unreachable!()`. No
            // override needed when the arch never consumes this kind.
            return quote! {};
        }
        let method_summary = method_summaries
            .get(method)
            .cloned()
            .unwrap_or_else(|| "    (none recorded for this method)".to_string());
        let method_summary_lit = proc_macro2::Literal::string(&method_summary);
        quote! {
            fn #method_id(
                &self,
                tape_index: u32,
                op_idx: u32,
                slot: u32,
                layer: u32,
            ) -> #ret_ty {
                // `layer` is unused for `cos_sin_at` (rotary is layer-
                // independent); referenced explicitly here so the
                // generated body type-checks identically across every
                // method.
                let _ = layer;
                match (tape_index, op_idx, slot) {
                    #(#arms)*
                    _ => panic!(
                        "\nscratchy-forward-compiler weight-accessor coverage gap\n\
                         \n\
                         variant:  `{}::Weights`\n\
                         method:   `{}`\n\
                         asked:    (tape_index={}, op_idx={}, slot={}, layer={})\n\
                         \n\
                         This variant's recorded `{}` slots:\n\
                         {}\n\
                         \n\
                         Every weight-accessor slot recorded for this variant \
                         (any kind, at tape_index={}):\n\
                         {}\n\
                         \n\
                         A 'no match' here means worker code resolved a \
                         `Binding::Weight` whose `(tape_index, op_idx, slot)` \
                         locator does not appear in the macro-emitted slot \
                         table above. Two common causes:\n\
                         \n\
                         1. WRONG VARIANT WAS SELECTED at `scratchy_forward_compiler::try_load`.\n\
                            The compiled-variant fingerprint matched but the live\n\
                            checkpoint really wants a sibling (quantized) variant.\n\
                            Re-check `emit_fingerprint_check` in \
                            `crates/scratchy-forward-compiler-macro/src/codegen.rs`.\n\
                         2. IMPL `required_weights` UNDER-SUPPLIED its emits.\n\
                            The Impl that lowered op_idx={} declared fewer accessors\n\
                            than its emitted Instruction consumes at runtime.\n\
                            (Macro now panics at expansion when this is locally\n\
                            detectable — see the slot-distribution assertion in\n\
                            `interpreter_codegen::lower_bucket`.)\n",
                        #variant_lit, stringify!(#method_id),
                        tape_index, op_idx, slot, layer,
                        stringify!(#method_id), #method_summary_lit,
                        tape_index, #all_summary_lit,
                        op_idx,
                    ),
                }
            }
        }
    };

    // ONE accessor-ABI fact per kind: name and return type both come
    // from the tables, so the trait emission and the tape-derived
    // accessor set cannot drift.
    let method_emit_kind = |kind: &crate::weight_vocab::WeightKind| {
        method_emit(
            weight_kind_accessor_method(kind),
            weight_kind_rust_type(kind),
        )
    };
    let rms_norm = method_emit_kind(&crate::weight_vocab::WeightKind::RmsNorm);
    let embedding = method_emit_kind(&crate::weight_vocab::WeightKind::Embedding);
    let linear = method_emit_kind(&crate::weight_vocab::WeightKind::Linear);
    let layer_norm = method_emit_kind(&crate::weight_vocab::WeightKind::LayerNorm);
    let marlin = method_emit_kind(&crate::weight_vocab::WeightKind::Marlin);
    let bnb4 = method_emit_kind(&crate::weight_vocab::WeightKind::Bnb4);
    let fp8 = method_emit_kind(&crate::weight_vocab::WeightKind::Fp8);
    let dsmoe = method_emit_kind(&crate::weight_vocab::WeightKind::DeepSeekMoe);
    let dsmoe_fp8 = method_emit(
        "deepseek_moe_fp8_at",
        quote! { &crate::__gpu::layers_moe::DeepSeekV2Fp8BlockMoELayer },
    );
    let dsmoe_ggml = method_emit(
        "deepseek_moe_ggml_at",
        quote! { &crate::__gpu::layers_moe::DeepSeekV2GgmlMoELayer },
    );
    let gated_delta_net = method_emit_kind(&crate::weight_vocab::WeightKind::GatedDeltaNet);
    let fused_moe = method_emit_kind(&crate::weight_vocab::WeightKind::FusedMoe);
    let shared_moe = method_emit_kind(&crate::weight_vocab::WeightKind::SharedFusedMoe);
    let gemma_router = method_emit_kind(&crate::weight_vocab::WeightKind::GemmaRouter);
    let gemma_switch_glu = method_emit_kind(&crate::weight_vocab::WeightKind::GemmaSwitchGlu);
    let cos_sin = method_emit_kind(&crate::weight_vocab::WeightKind::CosSin);
    let attn_sinks = method_emit_kind(&crate::weight_vocab::WeightKind::AttnSinks);
    // `affine_quant_embedding_at` is emitted only when the arch resolves an
    // `AffineQuantEmbedding`: its return type is one only a target that loads
    // affine-quantized embeddings names, and every other arch takes the
    // trait's default.
    let aqe_arms = by_kind
        .get("affine_quant_embedding_at")
        .cloned()
        .unwrap_or_default();
    let affine_quant_embedding = if aqe_arms.is_empty() {
        quote! {}
    } else {
        let aqe_summary = method_summaries
            .get("affine_quant_embedding_at")
            .cloned()
            .unwrap_or_else(|| "    (none recorded for this method)".to_string());
        let aqe_summary_lit = proc_macro2::Literal::string(&aqe_summary);
        quote! {
            fn affine_quant_embedding_at(
                &self,
                tape_index: u32,
                op_idx: u32,
                slot: u32,
                layer: u32,
            ) -> &crate::__gpu::layers::AffineQuantEmbedding {
                match (tape_index, op_idx, slot) {
                    #(#aqe_arms)*
                    _ => panic!(
                        "\nscratchy-forward-compiler weight-accessor coverage gap\n\
                         \n\
                         variant:  `{}::Weights`\n\
                         method:   `affine_quant_embedding_at`\n\
                         asked:    (tape_index={}, op_idx={}, slot={}, layer={})\n\
                         \n\
                         Recorded `affine_quant_embedding_at` slots:\n\
                         {}\n\
                         \n\
                         All slots at tape_index={}:\n\
                         {}\n",
                        #variant_lit,
                        tape_index, op_idx, slot, layer,
                        #aqe_summary_lit,
                        tape_index, #all_summary_lit,
                    ),
                }
            }
        }
    };

    // Emit the impl unconditionally — `CanonicalParams: WeightAccessors`
    // is an unconditional bound, so leaving this behind a feature gate
    // would surface as `Weights: WeightAccessors not satisfied` in any
    // arch whose target emits no accessor of a kind
    // (the trait defaults cover those).
    // The trait methods all return cross-backend types from
    // `scratchy_layers::layers{,_moe}` plus `GpuTensor` from
    // `scratchy-tensors` — both available regardless of backend feature.
    quote! {
        impl ::scratchy_forward_compiler::WeightAccessors for Weights {
            #rms_norm
            #embedding
            #linear
            #layer_norm
            #marlin
            #bnb4
            #fp8
            #dsmoe
            #dsmoe_fp8
            #dsmoe_ggml
            #gated_delta_net
            #fused_moe
            #shared_moe
            #gemma_router
            #gemma_switch_glu
            #cos_sin
            #attn_sinks
            #affine_quant_embedding
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight_vocab::WeightAccessor;
    use quote::format_ident;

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
        let ts =
            layer_templated_prefix_expr("model.layers.0.input_layernorm", None, None).to_string();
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
        let ts =
            emit_layered_load_body(&plan, 32, 1, None, "model.layers", None, false).to_string();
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
        let ts =
            emit_layered_load_body(&plan, 32, 1, None, "model.layers", None, false).to_string();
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
            let ts =
                emit_layered_load_body(plan, 32, 1, None, "model.layers", None, false).to_string();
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
        let packed =
            emit_layered_load_body(&c, 32, 4, None, "model.layers", None, true).to_string();
        assert!(
            packed.contains("load_layered_linear_dense_concat_packed")
                && !packed.contains("_sharded"),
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
}
