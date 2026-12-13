// SPDX-License-Identifier: Apache-2.0
use super::*;

/// `emit_weights_struct` has two modes. `Canonical` defines its own
/// `pub struct Weights { ... }`; `Shim { canonical }` aliases the
/// struct to the canonical sibling module's Weights (for cross-
/// variant forward-fn dedup) while still emitting this variant's
/// own `load` + `fingerprint_matches` bodies.
pub(crate) enum WeightsEmitMode<'a> {
    Canonical,
    Shim { canonical: &'a Ident },
}

/// The affine rows a variant's fingerprint gate should carry. A shim's
/// `load` delegates to its canonical's body, where the affine
/// bit-widths are baked in — and a shim lowers no tape, so its own
/// accessor set is empty and a rowless shim would otherwise gate on
/// nothing and select anything. A shim with no rows of its own
/// inherits its canonical's; own rows always win when present.
fn effective_fingerprint_rows<'a>(
    mode: &WeightsEmitMode<'_>,
    own: &'a [(String, u32, u32)],
    canonical: Option<&'a [(String, u32, u32)]>,
) -> &'a [(String, u32, u32)] {
    match (mode, own.is_empty()) {
        (WeightsEmitMode::Shim { .. }, true) => canonical.unwrap_or(&[]),
        _ => own,
    }
}

/// Emit the `Weights` struct definition (or alias) + its `load` +
/// `fingerprint_matches` free fns. Returns the tokens alongside the
/// affine rows its fingerprint gate actually carries (the canonical's,
/// for a rowless shim) so the caller can hand them to that variant's
/// future shims.
#[allow(clippy::too_many_arguments)]
pub(in crate::codegen) fn emit_weights_struct(
    program: &Program,
    fuf: &Fuf,
    // The accessor set, from the SHARED TAPE. `None` (no tape lowered
    // for this variant — a shim, or a target's first pass before the
    // front-end swap) emits a `Weights` with no accessor fields.
    tape_accessors: Option<&[WeightAccessor]>,
    // The fields' typed handles (none for a shim, whose `Weights` is its canonical's).
    dims: &ModelDims,
    model: &ModelParams,
    manifest: &crate::weights_manifest::WeightsManifest,
    mode: WeightsEmitMode<'_>,
    tp_world_size: u8,
    emit_fingerprint: bool,
    canonical_affine_rows: Option<&[(String, u32, u32)]>,
    emitter: &dyn crate::target::TargetEmitter,
) -> (TokenStream, Vec<(String, u32, u32)>) {
    let accessors: Vec<WeightAccessor> = tape_accessors.map(<[_]>::to_vec).unwrap_or_default();

    // Storage-format guard: a given accessor's `rust_type` must be
    // compatible with every one of its source weights' storage
    // formats. The allowed pairs today:
    //   `LinearLayer`   ↔ `Dense` | `Ggml`
    //   `Embedding`     ↔ `Dense`
    //   `RmsNorm`       ↔ `Dense`
    //   `MarlinLinear`  ↔ `Awq { .. }` | `Gptq { .. }`
    //   `Bnb4bitLinear` ↔ `Bnb4 { .. }`
    //   `Fp8Linear`     ↔ `Fp8 { .. }`
    //
    // GGUF rides on the `LinearLayer` accessor type because the
    // runtime enum already has a `Ggml(Box<GgmlLinear>)` arm that
    // dispatches at forward time — so codegen produces the same
    // accessor field type for Dense and Ggml; the FieldLoad arm
    // picks `take_quantized_linear` vs `take` based on storage.
    //
    // Any other pair means the solver picked an impl whose
    // declared accessor type doesn't match the bits on disk — a
    // matcher bug. Fail at macro-expansion time so new quant
    // formats can't slip through without a matching FieldLoad arm.
    for a in &accessors {
        let ty = a.rust_type.to_string().replace(' ', "");
        let accessor_is_marlin = ty.ends_with("::MarlinLinear")
            || ty == "MarlinLinear"
            || ty.ends_with("layers::MarlinLinear");
        let accessor_is_bnb4 = ty.ends_with("::Bnb4bitLinear")
            || ty == "Bnb4bitLinear"
            || ty.ends_with("layers::Bnb4bitLinear");
        // FP8 accessors come through `fp8_accessor_type_for`, which
        // post-Fp8AnyLinear-unblocker always returns `Fp8AnyLinear`.
        // The storage-format guard accepts that type for both
        // per-tensor / per-channel (`block_size: None`) and
        // blockwise (`block_size: Some(_)`) FP8 storage — the
        // Fp8AnyLinear enum dispatches at runtime on the loaded
        // variant.
        let accessor_is_fp8_any = ty.ends_with("::Fp8AnyLinear")
            || ty == "Fp8AnyLinear"
            || ty.ends_with("layers::Fp8AnyLinear")
            || ty.ends_with("::DeepSeekV2Fp8BlockMoELayer")
            || ty == "DeepSeekV2Fp8BlockMoELayer"
            || ty.ends_with("layers_moe::DeepSeekV2Fp8BlockMoELayer");
        // Gemma-4 SwitchGLU experts dequant their packed weights to dense BF16
        // at LOAD (no Marlin GEMM), so this accessor pairs with BOTH MLX-affine
        // (handled by the dense-style `(Affine, …)` arm below) AND
        // compressed-tensors `Gptq{WeightPacked}` (cyankiwi gemma-4-26B-A4B-it
        // AWQ-4bit) — the latter has no dense-style arm, so allow it explicitly.
        let accessor_is_switch_glu = ty.ends_with("::SwitchGluExpertsLayer")
            || ty == "SwitchGluExpertsLayer"
            || ty.ends_with("layers_moe::SwitchGluExpertsLayer");
        for (wid, _idx) in &a.source_weights {
            let fmt =
                crate::quantization::storage_format_for_weight(program, fuf, *wid, None, model);
            let ok = (accessor_is_switch_glu
                && matches!(
                    fmt,
                    crate::quantization::StorageFormat::Gptq {
                        layout: crate::quantization::GptqLayout::WeightPacked,
                        ..
                    }
                ))
                || matches!(
                    (
                        &fmt,
                        accessor_is_marlin,
                        accessor_is_bnb4,
                        accessor_is_fp8_any
                    ),
                    (
                        crate::quantization::StorageFormat::Dense,
                        false,
                        false,
                        false
                    ) | (
                        crate::quantization::StorageFormat::Awq { .. },
                        true,
                        false,
                        false
                    ) | (
                        crate::quantization::StorageFormat::Gptq { .. },
                        true,
                        false,
                        false
                    ) | (
                        crate::quantization::StorageFormat::Bnb4 { .. },
                        false,
                        true,
                        false
                    ) | (
                        crate::quantization::StorageFormat::Fp8 { .. },
                        false,
                        false,
                        true
                    ) | (
                        crate::quantization::StorageFormat::Ggml,
                        false,
                        false,
                        false
                    ) | (
                        // MLX-affine pairs with the dense-style accessor
                        // types (Embedding, LinearLayer, RmsNorm — though
                        // RmsNorm is never quantized on disk). Under INT4
                        // P2 the loader CPU-dequants at load time and
                        // returns the dense runtime type, so the accessor
                        // type stays `Embedding` / `LinearLayer` — no
                        // separate AffineLinear runtime type is generated
                        // by the macro.
                        // MXFP4 likewise, through the accessors that load it as written — the
                        // MoE banks (`GptOssMoELayer` takes its `Codes`).
                        crate::quantization::StorageFormat::Mlx(_),
                        false,
                        false,
                        false
                    ) | (
                        // NVFP4 pairs with the dense-style `LinearLayer`
                        // accessor too: the FieldLoad emits
                        // `LinearLayer::load_nvfp4_quant`, producing a
                        // `LinearLayer::Nvfp4(..)` at runtime — the accessor
                        // type stays `LinearLayer`, like Affine.
                        crate::quantization::StorageFormat::Nvfp4 { .. },
                        false,
                        false,
                        false
                    ),
                );
            // The storage/accessor match only matters for a target that loads each weight
            // through its accessor's host FieldLoad (`loads_by_accessor`). A target that
            // runs an embedded fused program loads + dequantizes weights itself
            // (no host FieldLoad), so the dense accessor is fine for any storage.
            if !ok && emitter.loads_by_accessor() {
                let dotted = program.weights.path(*wid).join(".");
                let msg = format!(
                    "model `{stem}`: weight `{dotted}` has storage ({fmt:?}) that \
                     doesn't match accessor `{name}` (type `{ty}`). Add a quant-aware \
                     Impl + FieldLoad arm for this pair.",
                    stem = model.source_stem,
                    name = a.name,
                );
                return (quote! { compile_error!(#msg); }, Vec::new());
            }
        }
    }

    // Group accessors by base for the Vec<T> compression. Layered
    // groups collapse to one `pub <base>: Vec<T>` field + one
    // `(0..N).map(|layer| …).collect::<Result<Vec<_>>>()?` Vec-build
    // in `load_with`; unindexed groups keep the per-accessor field
    // and per-FieldLoad let. The same group list also drives
    // `emit_weights_accessor_methods`, so all three sites stay in
    // sync — adding a new accessor only changes the inputs here.
    let groups = group_accessors_by_base(&accessors);

    let fields: Vec<TokenStream> = groups
        .iter()
        .flat_map(|g| {
            let ty = dims.handle(&g.base).map_or(&g.rust_type, |h| &h.ty);
            match g.kind {
                AccessorGroupKind::Unindexed => {
                    let name = syn::Ident::new(&g.base, proc_macro2::Span::call_site());
                    vec![quote! { pub #name: #ty, }]
                }
                AccessorGroupKind::LayeredContiguous => {
                    let name = syn::Ident::new(&g.base, proc_macro2::Span::call_site());
                    vec![quote! { pub #name: ::std::vec::Vec<#ty>, }]
                }
                AccessorGroupKind::LayeredSparse => g
                    .entries
                    .iter()
                    .map(|(_, acc)| {
                        let n = &acc.name;
                        quote! { pub #n: #ty, }
                    })
                    .collect(),
            }
        })
        .collect();

    // Emit each group as its own let-binding in the load body.
    // Layered groups become `let <base>: Vec<T> = (0..N).map(…)
    // .collect()?;`. Unindexed groups keep the existing per-FieldLoad
    // let (computed by `plan_field_load` from the single accessor).
    // Order matters: a tied `lm_head` reads `embed_tokens.weight`,
    // and `groups` iterates BTreeMap-sorted by base, which puts
    // `embed_tokens` before `lm_head` alphabetically.
    //
    // Scan plans for the prelude-needed flags (any_marlin / any_bnb4
    // / any_fp8) over the FULL accessor list — keeps the prelude
    // logic identical to the pre-grouping version. The prelude
    // bindings (`__marlin_ws`, `__bnb_code`, `__fp8_dtype`, …) are
    // captured by the layered closures via lexical scope.
    let embed_is_affine_repr = embed_is_affine_repr(&accessors);
    let plans: Vec<FieldLoad> = accessors
        .iter()
        .map(|a| plan_field_load(a, program, fuf, model, manifest, embed_is_affine_repr))
        .collect();
    // The affine widths the emitted load calls will use, harvested from the very
    // `FieldLoad`s they are emitted from, then collapsed per role. This is what
    // the fingerprint's bit table is built from — see `affine_tensors_of`.
    let affine_rows = compress_affine_rows(plans.iter().flat_map(affine_tensors_of).collect());
    let fingerprint_rows =
        effective_fingerprint_rows(&mode, &affine_rows, canonical_affine_rows).to_vec();
    // Per-arch decoder root for embed_tokens probes etc.
    let dec_root_for_emit = model.arch.decoder_root();
    let embed_tokens_weight_path: String = under_root(&dec_root_for_emit, "embed_tokens.weight");
    let any_marlin = plans
        .iter()
        .any(|p| matches!(p, FieldLoad::MarlinLinear { .. }));
    let any_bnb4 = plans
        .iter()
        .any(|p| matches!(p, FieldLoad::Bnb4Linear { .. }));
    let any_fp8 = plans.iter().any(|p| {
        matches!(
            p,
            FieldLoad::Fp8Linear { .. } | FieldLoad::Fp8BlockLinear { .. }
        )
    });
    // `max(out_features * in_features)` across every BNB4 accessor
    // — sizes the per-model shared dequant scratch buffer. Zero
    // when the model has no BNB4 accessors (the prelude block is
    // then elided entirely).
    let bnb4_max_elements: usize = plans
        .iter()
        .filter_map(|p| match p {
            FieldLoad::Bnb4Linear {
                out_features_per_shard,
                in_features,
                ..
            } => {
                let total_out: usize = out_features_per_shard.iter().map(|o| *o as usize).sum();
                Some(total_out * (*in_features as usize))
            }
            _ => None,
        })
        .max()
        .unwrap_or(0);
    // Map each accessor to its FieldLoad once so the unindexed-let
    // arm and the layered Vec-build arm can both look it up by
    // accessor identity. (`accessors` is sorted, plans was built in
    // the same order, so a name → plan lookup is fine.)
    let plan_by_name: std::collections::BTreeMap<String, &FieldLoad> = accessors
        .iter()
        .zip(plans.iter())
        .map(|(a, p)| (a.name.to_string(), p))
        .collect();

    let is_vision = matches!(program.prelude, crate::classified::Prelude::Vision);
    let lets: Vec<TokenStream> = groups
        .iter()
        .map(|g| {
            let packed = emitter.loads_concat_packed();
            emit_group_let(g, &plan_by_name, model, tp_world_size, is_vision, packed)
        })
        .collect();

    // Shared-per-model Marlin prelude: one workspace allocation
    // (GpuTensor is `Copy` — each MarlinLinear captures the same
    // buffer by value), one device-id query. Only planted when at
    // least one accessor resolves to a Marlin FieldLoad (AWQ or
    // GPTQ); dense models skip it so their `Weights::load` body is
    // byte-for-byte identical to before quantization landed.
    let marlin_prelude: TokenStream = if any_marlin {
        quote! {
            let __device = unsafe { crate::__gpu::driver::current_device()? };
            let __device_id: i32 = __device as i32;
            let __num_sm = unsafe { crate::__gpu::driver::device_get_num_sm(__device)? };
            let __marlin_ws =
                crate::__gpu::layers_quant::alloc_marlin_workspace(__num_sm, stream)?;
        }
    } else {
        quote! {}
    };

    // Shared-per-model BNB4 prelude: upload the NF4/FP4 LUT once
    // (16-entry f32 table) and allocate a single dequant scratch
    // buffer sized to `max(out*in)` across every BNB4 accessor.
    // Every `Bnb4bitLinear` on this device captures both tensors by
    // value (`GpuTensor: Copy`). Elided when the model has no BNB4.
    //
    // Compute dtype for the shared dequant scratch comes from
    // `embed_tokens.weight` — guaranteed present on every arch and
    // always stored in the model's compute dtype (never BNB-packed,
    // per bitsandbytes' default `llm_int8_skip_modules`). Reading
    // it off disk keeps bf16-compute and fp16-compute checkpoints
    // both correct without a config scrape.
    let bnb4_prelude: TokenStream = if any_bnb4 {
        let max_elements = proc_macro2::Literal::usize_unsuffixed(bnb4_max_elements);
        let code_expr = match model.quantization.as_ref().map(|qc| &qc.method) {
            Some(crate::quantization::QuantMethod::Bnb4 {
                quant_type: crate::quantization::BnbQuantType::NF4,
                ..
            }) => quote! { crate::__gpu::layers_quant::NF4_CODE },
            Some(crate::quantization::QuantMethod::Bnb4 {
                quant_type: crate::quantization::BnbQuantType::FP4,
                ..
            }) => quote! { crate::__gpu::layers_quant::FP4_CODE },
            _ => unreachable!("any_bnb4 implies QuantMethod::Bnb4"),
        };
        quote! {
            let __bnb_code =
                crate::__gpu::layers_quant::upload_bnb_code(&#code_expr, stream)?;
            let __bnb_dtype = gw
                .tensor_info(#embed_tokens_weight_path)
                .map(|(_, dt)| dt)
                .unwrap_or(crate::__gpu::dtype::DType::BF16);
            let __bnb_scratch = crate::__gpu::layers_quant::alloc_bnb_dequant_scratch(
                #max_elements,
                __bnb_dtype,
                stream,
            )?;
        }
    } else {
        quote! {}
    };

    // Shared-per-model FP8 prelude: read the compute dtype from
    // `embed_tokens.weight` (always present, always in compute dtype
    // — never FP8-quantized) and hand it to every `Fp8Linear::load`.
    // Matches the pattern used by the BNB4 prelude for its dequant
    // scratch allocation. Elided when no FP8 accessors are present.
    let fp8_prelude: TokenStream = if any_fp8 {
        quote! {
            let __fp8_dtype = gw
                .tensor_info(#embed_tokens_weight_path)
                .map(|(_, dt)| dt)
                .unwrap_or(crate::__gpu::dtype::DType::BF16);
        }
    } else {
        quote! {}
    };

    // Manifest-driven packed-tensor splits: archs whose checkpoints
    // ship fused qkv / gate_up under a single on-disk name declare
    // `__packed_splits__` in their `weights.json` (e.g. Phi-3 family).
    // For each (packed_prefix → [target …]) entry, we emit one call
    // per transformer layer that synthesizes the per-slice virtual
    // entries before any `FieldLoad`. Row counts come from looking up
    // each target in the manifest and evaluating the first dim against
    // `model.bounds`. The helper is a no-op when the packed parent
    // isn't present, so models without packed checkpoints are unaffected
    // even if they share the manifest (none do today).
    let is_vision = matches!(program.prelude, crate::classified::Prelude::Vision);
    let packed_splits_prelude: TokenStream = if manifest.packed_splits.is_empty() {
        quote! {}
    } else {
        // Vision configs carry `vision_depth` instead of
        // `num_hidden_layers`; the per-block prefix is
        // `visual.blocks.<L>.` instead of `model.layers.<L>.`.
        let layer_count_key = if is_vision {
            "vision_depth"
        } else {
            "num_hidden_layers"
        };
        // The packed-split SOURCE key (`<root>.<l>.attn.qkv`) must use the
        // SAME vision root the layered load reads back the carved q/k/v
        // under (`vision_root_owned` in `codegen/weights/accessors.rs`). Derive it from the
        // per-arch `vision_safetensors_layout` (`vision_tower.blocks` for
        // Qwen3.5-VL) rather than hardcoding `visual.blocks` — otherwise
        // any non-`visual` Qwen-family tower carves qkv under a root the
        // loader never queries and load() fails on the missing split.
        let block_prefix_template: String = if is_vision {
            let layout = model
                .arch
                .safetensors
                .clone()
                .expect("vision safetensors layout enforced at config parse");
            format!("{}.{}", layout.default_root, layout.layered_subpath)
        } else {
            "model.layers".to_string()
        };
        let num_hidden_layers = match is_vision {
            false => model.text.layers.get(),
            true => *model.bounds.get(layer_count_key).unwrap_or_else(|| {
                panic!(
                    "model `{}` has `__packed_splits__` but no `{}` bound",
                    model.source_stem, layer_count_key,
                )
            }) as usize,
        };
        let mut calls: Vec<TokenStream> = Vec::new();
        for (packed_prefix, targets) in &manifest.packed_splits {
            let mut sized: Vec<(String, u64)> = Vec::with_capacity(targets.len());
            for target in targets {
                let shape = manifest.entries.get(target).unwrap_or_else(|| panic!(
                    "model `{}`: __packed_splits__ target `{target}` not declared in manifest entries",
                    model.source_stem,
                ));
                // Manifest convention is `[in_features, out_features]`
                // (Gemm expects `K = x.last == w.first`), so the
                // on-disk safetensors row count — what
                // `synthesize_packed_row_split_sizes` needs — is
                // `shape.last()`, the out dim. For a 1-D tensor (norm
                // weight), there's no "in" vs "out"; we still take the
                // sole dim, though packed-split targets are always 2-D
                // projection matrices in practice.
                let rows_dim = shape.last().unwrap_or_else(|| {
                    panic!(
                        "model `{}`: __packed_splits__ target `{target}` has empty shape",
                        model.source_stem,
                    )
                });
                let rows =
                    crate::shape::eval_closed_dim(rows_dim, &model.bounds).unwrap_or_else(|| {
                        panic!(
                            "model `{}`: __packed_splits__ target `{target}` out-dim `{:?}` \
                         did not resolve against bounds",
                            model.source_stem, rows_dim,
                        )
                    });
                // The helper takes the leaf suffix under the shared
                // grandparent (e.g. "q_proj" under "self_attn"); strip
                // the parent prefix if the target shares one with the
                // packed prefix (the common case), else pass the full
                // dotted suffix — `synthesize_packed_row_split_sizes`
                // joins grandparent + suffix either way.
                let packed_parent = packed_prefix.rsplit_once('.').map(|(p, _)| p).unwrap_or("");
                let suffix = target
                    .strip_prefix(&format!("{packed_parent}."))
                    .unwrap_or(target)
                    .to_string();
                sized.push((suffix, rows));
            }
            let pairs: Vec<TokenStream> = sized
                .iter()
                .map(|(suffix, rows)| {
                    let rows_lit = proc_macro2::Literal::usize_unsuffixed(*rows as usize);
                    quote! { (#suffix, #rows_lit) }
                })
                .collect();
            let tp_world_lit = proc_macro2::Literal::u8_unsuffixed(tp_world_size);
            calls.push(quote! {
                for __l in 0..#num_hidden_layers {
                    let __pp = ::std::format!(
                        concat!(#block_prefix_template, ".{}.{}"), __l, #packed_prefix,
                    );
                    // `_tp` variant handles the GGUF quantized parent at
                    // tp > 1 — fused `attn_qkv` / `ffn_up` are
                    // replicated on every rank by the GGUF loader's
                    // shard-kind rule table (the fused name isn't in
                    // there), so the packed-splits prelude carves
                    // per-rank views directly. At tp == 1 and for
                    // safetensors parents, delegates to the unsharded
                    // path below.
                    gw.synthesize_packed_row_split_sizes_tp(
                        &__pp,
                        &[ #(#pairs),* ],
                        tp_rank as usize,
                        #tp_world_lit as usize,
                    )?;
                }
            });
        }
        quote! {
            #(#calls)*
        }
    };

    // `Self { a, b, c }` shorthand — fields are the just-bound
    // locals. Unindexed and Vec-compressed groups contribute one
    // ident (the base name); sparse-layered groups contribute one
    // ident per per-layer accessor (matching the per-layer fields
    // in the struct + the per-layer let bindings in the body).
    // Each field from its load's `let`; a typed field rebound through the load mint right after
    // its load, which checks the loaded layer's extents against its type's numbers. The mint is a
    // statement beside its load, not an operand of the struct literal: its `?` then exits with
    // the locals the next load's does and shares that drop path, where a `?` among the literal's
    // operands (or every mint after every load) took a drop path of its own each — the qwen3.6
    // `load` 12-22x larger.
    let field_shorthand: Vec<syn::Ident> = groups
        .iter()
        .flat_map(|g| match g.kind {
            AccessorGroupKind::Unindexed | AccessorGroupKind::LayeredContiguous => {
                vec![syn::Ident::new(&g.base, proc_macro2::Span::call_site())]
            }
            AccessorGroupKind::LayeredSparse => {
                g.entries.iter().map(|(_, acc)| acc.name.clone()).collect()
            }
        })
        .collect();
    let mints = groups.iter().map(|g| {
        let Some(h) = dims.handle(&g.base) else {
            return TokenStream::new();
        };
        let (tensor, handle) = (&h.tensor, &h.ty);
        let mint = |name: &syn::Ident, ty: TokenStream| {
            quote! { let #name: #ty = ::scratchy_tensors::typed::Mint::mint(#name, #tensor)?; }
        };
        let base = syn::Ident::new(&g.base, proc_macro2::Span::call_site());
        let minted: Vec<TokenStream> = match g.kind {
            AccessorGroupKind::Unindexed => vec![mint(&base, quote!(#handle))],
            AccessorGroupKind::LayeredContiguous => {
                vec![mint(&base, quote!(::std::vec::Vec<#handle>))]
            }
            AccessorGroupKind::LayeredSparse => (g.entries.iter())
                .map(|(_, acc)| mint(&acc.name, quote!(#handle)))
                .collect(),
        };
        quote!(#(#minted)*)
    });
    let lets: Vec<TokenStream> = (lets.iter().zip(mints))
        .map(|(load, mint)| quote!(#load #mint))
        .collect();
    // Vision encoders skip the fingerprint emission entirely — they
    // route through the hand-written `ScratchyMmRegistration` instead
    // of the inventory-based arch dispatcher, so `fingerprint_matches`
    // is unreachable. Skipping also avoids the `num_hidden_layers` /
    // `hidden_size` / `vocab_size` panics in `emit_fingerprint_check`
    // — vision configs (`vision_*` + `d_model` only) lack those keys.
    let fingerprint_method = if emit_fingerprint {
        emit_fingerprint_check(
            model,
            manifest,
            tp_world_size,
            &fingerprint_rows,
            expert_input_probe(program, fuf, model).as_ref(),
        )
    } else {
        TokenStream::new()
    };

    // Detect whether this arch uses `rotary_local` (dual-rotary,
    // e.g. Gemma3). If so, emit a `rotary_local: RotaryCache` field
    // on Weights + its construction in `load`. The global rotary
    // stays on ForwardCtx; only the local one lives here.
    let uses_rotary_local = fuf.nodes.iter().any(|n| {
        n.inputs.iter().any(|i| {
            matches!(
                i,
                crate::fuf::FufInput::Extern {
                    kind: crate::classified::ExternKind::RotaryLocal,
                    ..
                }
            )
        })
    });

    // The RoPE tables are `OnceLock`s: a target builds them at load, or (one whose pool is built after load) when its pool
    // is built (`build_rope_tables`), for the positions the KV cache's block table reaches.
    let rotary_local_field: TokenStream = if uses_rotary_local {
        quote! { pub rotary_local: ::std::sync::OnceLock<crate::__gpu::rotary::RotaryCache>, }
    } else {
        quote! {}
    };

    let rotary_local_load: TokenStream = if uses_rotary_local {
        let head_dim = model.text.head_dim.get() as usize;
        let local_theta = model.text.rope_local_for(&model.source_stem).get();
        quote! {
            let rotary_local = crate::__gpu::rotary::RotaryCache::new_from_gpuweights(
                gw,
                #head_dim,
                ::core::cmp::min(max_model_len, __rope_rows),
                #local_theta,
                None,
                crate::__gpu::dtype::DType::BF16,  // bf16 cos/sin (HEAD-original)
            )?;
        }
    } else {
        quote! {}
    };

    let rotary_local_init: TokenStream = if uses_rotary_local {
        quote! { rotary_local: ::std::sync::OnceLock::from(rotary_local), }
    } else {
        quote! {}
    };

    // Primary `rotary: RotaryCache` field. Scratchy owns rotary end-
    // to-end: `ForwardCtx` carries no rotary, the emitted forward
    // reads `wm.rotary`, and this block picks the right
    // `RotaryCache` constructor at macro-expansion time from the
    // manifest. Four cases cross-join `partial_rotary_factor` (None
    // ⇒ full head_dim, Some(f) ⇒ rotary_dim = f * head_dim) with
    // `rope_scaling` (None / Llama3 / LongRope).
    let uses_rotary = fuf.nodes.iter().any(|n| {
        n.inputs.iter().any(|i| {
            matches!(
                i,
                crate::fuf::FufInput::Extern {
                    kind: crate::classified::ExternKind::Rotary,
                    ..
                }
            )
        })
    });

    let rotary_field: TokenStream = if uses_rotary {
        quote! { pub rotary: ::std::sync::OnceLock<crate::__gpu::rotary::RotaryCache>, }
    } else {
        quote! {}
    };

    // The stream-free rotary load. The
    // `*_from_gpuweights` constructors cover every rope family the
    // cuda path emits — basic, Llama3, LongRoPE, YaRN, partial rotary
    // (combined with each scaling where the family allows it), and
    // the Gemma4 proportional-global class handled above — so the
    // match below is exhaustive with no refusal arm.
    //
    // Cache dtype is `BF16` to match the rest of the stack:
    // `CanonicalParams::ACT_DTYPE` defaults to bf16, the
    // `rope_append_bf16_specialized` shader binds `cos_sin` as
    // `device const bfloat*`, and Llama-3.x weights ship bf16 on
    // disk. (The previous codegen pinned this at BF16 too but the
    // kernel only had an `_f16_specialized` variant — bytes lined
    // up but the binding type didn't, so cosines/sines were
    // reinterpreted as fp16 and attention never aligned. Fixed by
    // landing the bf16 shader sibling.)
    //
    // Each table holds `min(max_model_len, __rope_rows)` rows: the runtime
    // `max_model_len` (a chat context of 4-8K on Llama-3.2's 131072 builds
    // 16-32× fewer), capped by `__rope_rows`, the most a request can reach:
    // `max_position_embeddings`. Whatever builds the tables binds `__rope_rows`
    // ahead of these loads: a target's `load`, or a target's `build_rope_tables`,
    // whose `max_model_len` is also capped at the block table's reach.
    let rope_rows: TokenStream = if uses_rotary || uses_rotary_local {
        let max_pos = *model
            .bounds
            .get("max_position_embeddings")
            .expect("model must have max_position_embeddings for Rotary")
            as usize;
        quote! { let __rope_rows: usize = #max_pos; }
    } else {
        quote! {}
    };
    let rotary_load: TokenStream = if uses_rotary {
        // A multi-head latent attention's rope runs over its rope part alone (`qk_rope_head_dim`),
        // every head's and the shared key's.
        let head_dim = (model.bounds.get("qk_rope_head_dim"))
            .map_or(model.text.head_dim.get() as usize, |&v| v as usize);
        let rope_theta = model.text.rope_theta.get();
        let partial = model
            .scalars
            .get("partial_rotary_factor")
            .copied()
            .filter(|&f| (f - 1.0).abs() > 1e-9);
        let scaling = model.rope_scaling.clone();
        // YaRN (DeepSeek MLA): the rope portion uses `qk_rope_head_dim`
        // rather than the full `head_dim` — the same override the cuda
        // arm above applies.
        let yarn_rope_head_dim: Option<usize> =
            model.bounds.get("qk_rope_head_dim").map(|&v| v as usize);
        // rotary_dim = partial_rotary_factor * head_dim (e.g. Qwen3.5:
        // 0.25 * 256 = 64); `None` ⇒ full rotary (rotary_dim == head_dim).
        let partial_rotary_dim: Option<usize> =
            partial.map(|f| (f * head_dim as f64).round() as usize);
        // Gemma4 hybrid geometry: the `rotary` extern is the GLOBAL
        // class's cache — "proportional" rope on global_head_dim (512)
        // rotating global_partial_rotary_factor*512 = 128 dims with the
        // freq exponent denominator = the FULL head_dim (mlx
        // ProportionalRoPE). The sliding class keeps `rotary_local`
        // (full rotary at the base head_dim). Keyed on the
        // `global_partial_rotary_factor` scalar so no other arch routes
        // here.
        let global_proportional: Option<(usize, usize)> = model
            .scalars
            .get("global_partial_rotary_factor")
            .copied()
            .filter(|&f| (f - 1.0).abs() > 1e-9)
            .map(|f| {
                let g_hd = model
                    .bounds
                    .get("global_head_dim")
                    .map(|&v| v as usize)
                    .unwrap_or(head_dim);
                let g_rd = (f * g_hd as f64).round() as usize;
                (g_hd, g_rd)
            });
        if let Some((g_hd, g_rd)) = global_proportional {
            assert!(
                model.rope_scaling.is_none(),
                "proportional global rope cannot combine with rope_scaling"
            );
            let g_hd_lit = proc_macro2::Literal::usize_unsuffixed(g_hd);
            let g_rd_lit = proc_macro2::Literal::usize_unsuffixed(g_rd);
            quote! {
                let rope_max_pos = ::core::cmp::min(max_model_len, __rope_rows);
                let rotary =
                    crate::__gpu::rotary::RotaryCache::new_proportional_from_gpuweights(
                        gw,
                        #g_hd_lit,
                        #g_rd_lit,
                        rope_max_pos,
                        #rope_theta,
                        crate::__gpu::dtype::DType::BF16,
                    )?;
            }
        } else {
            match (partial_rotary_dim, scaling) {
                (None, None) => quote! {
                    let rope_max_pos = ::core::cmp::min(max_model_len, __rope_rows);
                    let rotary = crate::__gpu::rotary::RotaryCache::new_from_gpuweights(
                        gw,
                        #head_dim,
                        rope_max_pos,
                        #rope_theta,
                        None,
                        crate::__gpu::dtype::DType::BF16,  // bf16 cos/sin (HEAD-original)
                    )?;
                },
                (
                    None,
                    Some(crate::config::RopeScaling::Llama3 {
                        factor,
                        low_freq_factor,
                        high_freq_factor,
                        original_max_position_embeddings,
                    }),
                ) => {
                    let orig = original_max_position_embeddings as usize;
                    quote! {
                        let rope_max_pos = ::core::cmp::min(max_model_len, __rope_rows);
                        let rotary = crate::__gpu::rotary::RotaryCache::new_from_gpuweights(
                            gw,
                            #head_dim,
                            rope_max_pos,
                            #rope_theta,
                            Some(&crate::__gpu::rotary::Llama3RopeScaling {
                                factor: #factor,
                                low_freq_factor: #low_freq_factor,
                                high_freq_factor: #high_freq_factor,
                                original_max_position_embeddings: #orig,
                            }),
                            crate::__gpu::dtype::DType::BF16,  // bf16 cos/sin (HEAD-original)
                        )?;
                    }
                }
                // LongRoPE (Phi-3 family, `rope_scaling.type` =
                // "longrope" / "su"), full or partial rotary. The
                // per-channel factor table and mscale live in the
                // config; `RotaryCache::new_longrope_from_gpuweights`
                // does the same f32 math cuda's builder does, and
                // picks the short/long pair from `max_model_len`.
                (
                    rot_dim,
                    Some(crate::config::RopeScaling::LongRope {
                        short_factor,
                        long_factor,
                        original_max_position_embeddings,
                        short_mscale,
                        long_mscale,
                    }),
                ) => {
                    let rotary_dim_lit = rot_dim.unwrap_or(head_dim);
                    let orig = original_max_position_embeddings as usize;
                    let short: Vec<f64> = short_factor.clone();
                    let long: Vec<f64> = long_factor.clone();
                    let (sm, lm) = (short_mscale, long_mscale);
                    quote! {
                        let rope_max_pos = ::core::cmp::min(max_model_len, __rope_rows);
                        let rotary = crate::__gpu::rotary::RotaryCache::new_longrope_from_gpuweights(
                            gw,
                            #head_dim,
                            #rotary_dim_lit,
                            crate::__gpu::rotary::LongRopeExtent {
                                max_pos: rope_max_pos,
                                max_model_len,
                            },
                            #rope_theta,
                            &crate::__gpu::rotary::LongRopeScaling {
                                short_factor: ::std::vec![#(#short),*],
                                long_factor: ::std::vec![#(#long),*],
                                original_max_position_embeddings: #orig,
                                short_mscale: #sm,
                                long_mscale: #lm,
                            },
                            crate::__gpu::dtype::DType::BF16,
                        )?;
                    }
                }
                // YaRN (`rope_scaling.type == "yarn"` — gpt-oss,
                // DeepSeek-V2), full or partial rotary. The host math
                // is shared with cuda's `new_yarn_from_stream` via
                // `yarn_cos_sin_table` (scratchy-layers), so the two
                // backends cannot drift; `qk_rope_head_dim` (MLA
                // models) overrides the rope dim exactly as the cuda
                // arm does.
                (
                    _,
                    Some(crate::config::RopeScaling::Yarn {
                        factor,
                        beta_fast,
                        beta_slow,
                        mscale,
                        mscale_all_dim,
                        original_max_position_embeddings,
                        truncate,
                    }),
                ) => {
                    let orig = original_max_position_embeddings as usize;
                    let edges = if truncate {
                        quote! { crate::__gpu::rotary::YarnEdges::Whole }
                    } else {
                        quote! { crate::__gpu::rotary::YarnEdges::Exact }
                    };
                    let rope_hd = yarn_rope_head_dim.unwrap_or(head_dim);
                    let mscale_all_dim = match mscale_all_dim {
                        Some(m) => quote! { ::core::option::Option::Some(#m) },
                        None => quote! { ::core::option::Option::None },
                    };
                    quote! {
                        let rope_max_pos = ::core::cmp::min(max_model_len, __rope_rows);
                        let rotary = crate::__gpu::rotary::RotaryCache::new_yarn_from_gpuweights(
                            gw,
                            #rope_hd,
                            rope_max_pos,
                            #rope_theta,
                            &crate::__gpu::rotary::YarnRopeScaling {
                                factor: #factor,
                                beta_fast: #beta_fast,
                                beta_slow: #beta_slow,
                                mscale: #mscale,
                                mscale_all_dim: #mscale_all_dim,
                                original_max_position_embeddings: #orig,
                                edges: #edges,
                            },
                            crate::__gpu::dtype::DType::BF16,  // bf16 cos/sin (HEAD-original)
                        )?;
                    }
                }
                // Partial rotary, no scaling (Qwen3.5 / Qwen3-Next:
                // partial_rotary_factor 0.25). Builds a `[max_pos, rotary_dim]`
                // cache; `W::ROT_DIM` (= rotary_dim) drives the kernel so the
                // trailing head_dim-rotary_dim channels pass through unrotated.
                (Some(rotary_dim), None) => quote! {
                    let rope_max_pos = ::core::cmp::min(max_model_len, __rope_rows);
                    let rotary = crate::__gpu::rotary::RotaryCache::new_partial_from_gpuweights(
                        gw,
                        #head_dim,
                        #rotary_dim,
                        rope_max_pos,
                        #rope_theta,
                        None,
                        crate::__gpu::dtype::DType::BF16,
                    )?;
                },
                // Partial rotary + Llama3 scaling.
                (
                    Some(rotary_dim),
                    Some(crate::config::RopeScaling::Llama3 {
                        factor,
                        low_freq_factor,
                        high_freq_factor,
                        original_max_position_embeddings,
                    }),
                ) => {
                    let orig = original_max_position_embeddings as usize;
                    quote! {
                        let rope_max_pos = ::core::cmp::min(max_model_len, __rope_rows);
                        let rotary = crate::__gpu::rotary::RotaryCache::new_partial_from_gpuweights(
                            gw,
                            #head_dim,
                            #rotary_dim,
                            rope_max_pos,
                            #rope_theta,
                            Some(&crate::__gpu::rotary::Llama3RopeScaling {
                                factor: #factor,
                                low_freq_factor: #low_freq_factor,
                                high_freq_factor: #high_freq_factor,
                                original_max_position_embeddings: #orig,
                            }),
                            crate::__gpu::dtype::DType::BF16,
                        )?;
                    }
                }
            }
        } // else: !global_proportional
    } else {
        quote! {}
    };

    let rotary_init: TokenStream = if uses_rotary {
        quote! { rotary: ::std::sync::OnceLock::from(rotary), }
    } else {
        quote! {}
    };
    // A target whose tables wait for its KV cache bounds them by the context `load` was asked for.
    let uses_rope = uses_rotary || uses_rotary_local;
    let rope_context_field: TokenStream = if uses_rope {
        quote! {
            /// The context `load` was asked for: with the block table's reach it bounds the
            /// rows of RoPE tables built after load.
            pub max_model_len: usize,
        }
    } else {
        quote! {}
    };
    let rope_context_init: TokenStream = if uses_rope {
        quote! { max_model_len, }
    } else {
        quote! {}
    };
    let rotary_deferred_init: TokenStream = [
        (
            uses_rotary,
            quote! { rotary: ::std::sync::OnceLock::new(), },
        ),
        (
            uses_rotary_local,
            quote! { rotary_local: ::std::sync::OnceLock::new(), },
        ),
    ]
    .into_iter()
    .filter_map(|(used, init)| used.then_some(init))
    .collect();

    // Per-arch accessor methods on `Weights`. Group accessor field
    // names by stripping any trailing `_<digits>` suffix; for each
    // base, emit `pub fn <base>(&self, layer: u32) -> &<Ty>` that
    // matches on the layer index. The host-interpreter's per-arch
    // enum variants carry `weight_fn: fn(&Weights, u32) -> &Ty`
    // pointing at one of these methods, so per-claim weight selection
    // is a const fn-pointer field rather than a baked-in `wm.<field>`
    // path. Non-layered accessors (no `_<digits>` suffix) get the
    // same signature for uniformity; their body is `&self.<field>`
    // and ignores the layer arg.
    // Weight-getter `impl Weights` (reads `self.<field>`). Emitted unconditionally
    // for every target — `crate::__gpu` resolves the field types per backend
    // (the target crate, or `scratchy-layers` with no backend), so
    // the same accessors compile everywhere. No backend is special-cased.
    let accessor_methods = emit_weights_accessor_methods(&accessors, dims);

    // Rotary cos_sin accessors for the host-interpreter path. Both
    // `wm.rotary` and `wm.rotary_local` are conditionally-emitted
    // fields — the interpreter arm body is a single token stream
    // shared across every claim of an Impl on this arch, so it
    // can't directly write `wm.rotary_local.cos_sin_cache` (Llama
    // would fail to type-check). Per-claim selection rides on a
    // `cos_sin_fn: for<'a> fn(&'a Weights, u32) -> scratchy_tensors::GpuTensor`
    // OpInstance field; `fan_out` resolves it to one of these
    // accessor names. Llama's interpreter never sees `Weights::rotary_local_cos_sin`
    // because `RotaryLocal` extern doesn't appear in its FUF.
    let rotary_cos_sin_methods: TokenStream = match &mode {
        WeightsEmitMode::Canonical => {
            let main = if uses_rotary {
                quote! {
                    #[inline]
                    #[allow(dead_code)]
                    pub fn rotary_cos_sin(&self, _layer: u32)
                        -> crate::__gpu::tensor::GpuTensor
                    {
                        self.rotary.get().expect("RoPE tables are built at load, or after it (`build_rope_tables`)").cos_sin_cache
                    }
                }
            } else {
                quote! {}
            };
            let local = if uses_rotary_local {
                quote! {
                    #[inline]
                    #[allow(dead_code)]
                    pub fn rotary_local_cos_sin(&self, _layer: u32)
                        -> crate::__gpu::tensor::GpuTensor
                    {
                        self.rotary_local.get().expect("RoPE tables are built at load, or after it (`build_rope_tables`)").cos_sin_cache
                    }
                }
            } else {
                quote! {}
            };
            if uses_rotary || uses_rotary_local {
                quote! {
                    impl Weights {
                        #main
                        #local
                    }
                }
            } else {
                quote! {}
            }
        }
        // Shims share the canonical's Weights via type alias, so
        // they inherit these methods automatically.
        WeightsEmitMode::Shim { .. } => quote! {},
    };
    // Rotary cos_sin accessors read `self.rotary*` fields on `Weights`. Emitted
    // unconditionally for every target — `crate::__gpu` resolves the field type
    // per backend, so they compile everywhere. No backend is special-cased.

    // The `Weights` struct: one field per weight handle, emitted UNCONDITIONALLY
    // for every target. The field types are written through `crate::__gpu::…`,
    // which each backend crate provides — and `scratchy-layers` provides in the
    // no-backend default build. So the same struct compiles under every target
    // with no backend special-cased: every target carries the same real
    // `Weights`, differing only in which crate `__gpu` names.
    // The target's own fields on the canonical struct.
    let target_fields = emitter.weights_fields();
    let weights_def: TokenStream = match &mode {
        WeightsEmitMode::Canonical => quote! {
            /// Every weight the forward needs, packed for the solver-picked Impls.
            /// Construct via `load`; the fields are device weight handles.
            pub struct Weights {
                #(#fields)*
                #rotary_field
                #rotary_local_field
                #rope_context_field
                #target_fields
            }
        },
        WeightsEmitMode::Shim { canonical } => quote! {
            /// Shim — shares canonical sibling's `Weights`.
            pub type Weights = super::#canonical::Weights;
        },
    };
    let weights_ctor: TokenStream = match &mode {
        WeightsEmitMode::Canonical => quote! { Weights },
        WeightsEmitMode::Shim { canonical } => quote! { super::#canonical::Weights },
    };
    let dims_module = match dims.module(model) {
        Ok(module) => module,
        Err(e) => {
            let msg = format!("model `{}`: its dims: {e}", model.source_stem);
            return (quote! { compile_error!(#msg); }, Vec::new());
        }
    };

    // The target's canonical `load`, over the shared per-accessor load plans, and its own items on
    // `Weights` over the same pieces.
    let load_cx = crate::target::LoadCx {
        weights_ctor: &weights_ctor,
        lets: &lets,
        field_shorthand: &field_shorthand,
        packed_splits_prelude: &packed_splits_prelude,
        marlin_prelude: &marlin_prelude,
        bnb4_prelude: &bnb4_prelude,
        fp8_prelude: &fp8_prelude,
        uses_rotary,
        uses_rotary_local,
        rope_rows: &rope_rows,
        rotary_load: &rotary_load,
        rotary_local_load: &rotary_local_load,
        rotary_init: &rotary_init,
        rotary_local_init: &rotary_local_init,
        rotary_deferred_init: &rotary_deferred_init,
        rope_context_init: &rope_context_init,
    };
    let target_load = emitter.load_fn(&load_cx);
    let target_weights_impl = emitter.weights_impl(&load_cx);

    // Canonical emits the full `load_with(marlin_storage)` body +
    // a thin `load()` wrapper that passes this variant's Marlin
    // format literal. Shim variants skip `load_with` entirely —
    // they just thread their own MarlinFormat into the canonical
    // sibling's `load_with`. rustc doesn't re-monomorphize the
    // shim's one-line delegation body, so the expensive load
    // compile work (N_layers × N_accessors lines) runs ONCE per
    // equivalence class.
    let tokens = match &mode {
        WeightsEmitMode::Canonical => quote! {
            #weights_def

            #dims_module

            #accessor_methods

            #rotary_cos_sin_methods

            #target_weights_impl

            #fingerprint_method

            #target_load
        },
        WeightsEmitMode::Shim { canonical } => quote! {
            #weights_def

            #fingerprint_method

            /// Shim — delegates to its canonical's `load`.
            #[inline]
            pub fn load(
                gw: &mut crate::__gpu::weights::GpuWeights,
                stream: crate::__gpu::LoadStream,
                max_model_len: usize,
                tp_rank: u8,
            ) -> ::anyhow::Result<Weights> {
                super::#canonical::load(gw, stream, max_model_len, tp_rank)
            }
        },
    };
    (tokens, fingerprint_rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::arch_configs;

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
}
