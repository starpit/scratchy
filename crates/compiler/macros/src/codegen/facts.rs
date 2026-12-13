// SPDX-License-Identifier: Apache-2.0
use super::*;

pub(crate) fn rms_norm_eps(model: &ModelParams) -> f32 {
    // HF configs carry `rms_norm_eps` (RMSNorm convention used by
    // Llama/Qwen2/Mistral/etc.) or `layer_norm_eps` (CohereLayerNorm
    // convention used by CommandR). Both name the same numerical
    // role — the eps inside the row-normalization kernel — so the
    // RmsNorm-typed weight loader accepts either. Reads the parsed
    // `scalars` table (every numeric config field, populated from the
    // NORMALIZED view — `normalize_hf_config` hoists nested
    // `text_config`) rather than re-parsing `source_path`: a raw
    // re-read sees only top-level keys, so a verbatim VL-wrapper
    // config (Qwen3.5 / Qwen3.5-MoE) would silently fall back to
    // 1e-5 while the checkpoint uses 1e-6.
    let read = |key: &str| model.scalars.get(key).map(|&x| x as f32);
    read("rms_norm_eps")
        .or_else(|| read("layer_norm_eps"))
        .or_else(|| read("vision_norm_eps"))
        .unwrap_or(1e-5)
}

/// Runtime RMSNorm gain offset for zero-centered (Gemma-style) norms.
/// When the config sets `"rms_norm_zero_centered": true` (Gemma2/3,
/// Qwen3.5/3.6/Next — input/post/final layernorms + per-head q/k norm
/// store gains zero-centered, effective gain `1 + weight`), every RMSNorm
/// op carries it in its gain convention (`to_wavefront`'s `RmsNorm` arm) and
/// `NORM_WEIGHT_OFFSET` bakes it for the kernels that read no convention. The
/// GDN gated RMSNorm uses its own kernel and is unaffected. Distinct
/// from the GGUF-only `norm_weight_offset` (a load-time SUBTRACTION that
/// un-bakes a converter's pre-applied constant). Default 0.0.
// `pub(crate)`: also consulted by a target's normed rope-append lowering
// (the synth norm prologue is only bit-correct for offset-0 models).
pub(crate) fn norm_weight_runtime_offset(model: &ModelParams) -> f32 {
    // Read the parsed `bounds` table (booleans land there as 0/1, and
    // `apply_arch_semantic_defaults` inserts the flag for the
    // Qwen3.5/3.6 family whose verbatim HF configs never carry it)
    // rather than re-parsing `source_path`, which sees only literal
    // top-level keys.
    if model
        .bounds
        .get("rms_norm_zero_centered")
        .copied()
        .unwrap_or(0)
        != 0
    {
        // The standard kernels fold `weight + 1.0`, assuming the
        // checkpoint stores the gain ZERO-CENTERED (`weight = gain - 1`,
        // the HF convention). But `mlx_lm.convert` "sanitizes" these
        // norms by pre-adding 1.0 (storing the full gain `1 + weight`),
        // so for MLX-affine checkpoints folding another +1.0 double-
        // counts the offset → gain ≈1.7× too large → garbage. Verified
        // on `mlx-community/Qwen3.5-0.8B-MLX-4bit` (input_layernorm.weight
        // is exactly +1.0 vs the official bf16). Use 0.0 there so the
        // kernel reads the pre-offset gain as-is. (GDN gated norm uses a
        // separate kernel with no offset and is unaffected either way.)
        let is_mlx_affine = matches!(
            model.quantization.as_ref().map(|qc| &qc.method),
            Some(crate::quantization::QuantMethod::Mlx { .. })
        );
        if is_mlx_affine { 0.0 } else { 1.0 }
    } else {
        0.0
    }
}

/// The layers whose ops read or write the paged KV cache, ascending: every layer of a uniform
/// decoder, a recurrent hybrid's attention layers only (its Mamba / Gated-DeltaNet layers hold
/// none), no layer of an encoder or a vision tower. The KV pool holds these layers' tensors.
#[derive(Default)]
pub struct KvCacheLayers(Vec<u32>);

impl KvCacheLayers {
    /// The layer index of every `kv_cache[layer]` the unrolled graph names.
    pub fn of(fuf: &Fuf) -> Self {
        let layers: std::collections::BTreeSet<u32> = fuf
            .nodes
            .iter()
            .flat_map(|n| &n.inputs)
            .filter_map(|i| match i {
                crate::fuf::FufInput::Extern {
                    kind: crate::classified::ExternKind::KvCache,
                    index,
                } => Some(index.map_or(0, |l| u32::try_from(l.0).expect("a u32 layer index"))),
                _ => None,
            })
            .collect();
        Self(layers.into_iter().collect())
    }

    /// The model reads or writes a paged KV cache at all.
    pub fn any(&self) -> bool {
        !self.0.is_empty()
    }

    /// How many layers hold KV.
    pub fn count(&self) -> usize {
        self.0.len()
    }

    /// The layers, when they are not all `num_hidden_layers` of them (nor none).
    pub fn proper_subset(&self, num_hidden_layers: usize) -> Option<&[u32]> {
        (self.any() && self.count() < num_hidden_layers).then_some(self.0.as_slice())
    }
}

/// ⭐ A FLOAT8 CACHE'S SCALES, from the config's own statement (`quantization_config.kv_cache_scheme`,
/// [`crate::quantization::KvCacheScheme`]) — the reference's `_k_scale_float` / `_v_scale_float`
/// (spyre-inference `spyre_attn.py:1993-2002`, set by vLLM's `BaseKVCacheMethod` from the
/// checkpoint). A config that states no scheme stores K and V unscaled. A config that states one
/// holds its per-layer values only in the checkpoint's tensors, which no build-time path reads, so
/// its cache stays dense ([`scratchy_ir::DenseReason::StatedKvScales`]), never at an assumed scale.
fn kv_cache_scales(
    scheme: Option<crate::quantization::KvCacheScheme>,
) -> Result<scratchy_forward_compiler::KvCacheScales, scratchy_ir::DenseReason> {
    match scheme {
        None | Some(crate::quantization::KvCacheScheme::Absent) => {
            Ok(scratchy_forward_compiler::KvCacheScales::Unscaled)
        }
        Some(crate::quantization::KvCacheScheme::Stated) => {
            Err(scratchy_ir::DenseReason::StatedKvScales)
        }
    }
}

/// The model's KV codec, at the target's store (`store`, [`crate::target::KvStore`]): the coded
/// store's codec wherever its head table takes the model's rows (`codec_for`) — int8 at the heads a
/// target's kernels code, float8 at whole sticks of its float8 format and the scales its config
/// states — and dense everywhere else. A model a target would code but can't is named in the build
/// output. `latent` is whether the forward caches latent rows ([`mla_of`]).
fn kv_codec_for(
    model: &ModelParams,
    head_dim: u32,
    global_head_dim: u32,
    kv_layers: &KvCacheLayers,
    latent: bool,
    store: crate::target::KvStore,
) -> scratchy_forward_compiler::KvCodec {
    use scratchy_ir::{DenseReason, KvRows, codec_for};
    let rows = match (kv_layers.any(), latent) {
        (false, _) => KvRows::None,
        (true, true) => KvRows::Latent,
        (true, false) => KvRows::Heads {
            head_dim,
            global_head_dim,
        },
    };
    let (name, coded) = match store {
        crate::target::KvStore::Dense => return scratchy_forward_compiler::KvCodec::Dense,
        crate::target::KvStore::Int8(coded) => (
            "int8",
            codec_for(rows, coded).map(|()| scratchy_forward_compiler::KvCodec::Int8),
        ),
        crate::target::KvStore::Fp8E4m3(heads) => (
            "fp8",
            codec_for(rows, heads)
                .and_then(|()| {
                    kv_cache_scales(model.quantization.as_ref().map(|q| q.kv_cache_scheme))
                })
                .map(scratchy_forward_compiler::KvCodec::Fp8E4m3),
        ),
    };
    coded.unwrap_or_else(|reason| {
        if reason != DenseReason::NoKvCache {
            println!(
                "cargo:warning={name} KV: {} keeps a dense KV cache: {reason}",
                model.source_stem
            );
        }
        scratchy_forward_compiler::KvCodec::Dense
    })
}

/// A canonical's facts as the expression its generated `CanonicalParams::FACTS` states: every
/// group through its own constructor (an attention through `Attention::of`, a GDN through
/// `Gdn::of`: their laws bounds on their numbers as types), so the emitted const re-checks each
/// law when rustc type-checks it. The one serializer of the value the fill built (and a target's
/// bake read).
fn model_facts_tokens(f: scratchy_ir::model_facts::ModelFacts) -> TokenStream {
    use scratchy_ir::model_facts::{
        Attention, AttnClass, KvRope, RopePairing, TargetRouting, TargetWidth, Vision,
        VisionRopePairing,
    };
    let m = quote! { ::scratchy_forward_compiler::model_facts };
    let u32_ = |v: u32| proc_macro2::Literal::u32_unsuffixed(v);
    let usize_ = |v: usize| proc_macro2::Literal::usize_unsuffixed(v);
    // Every float through its bits: the emitted value is the fill's value exactly.
    let f32_ = |v: f32| {
        let b = proc_macro2::Literal::u32_suffixed(v.to_bits());
        quote! { f32::from_bits(#b) }
    };
    let opt = |t: Option<TokenStream>| match t {
        Some(t) => quote! { ::core::option::Option::Some(#t) },
        None => quote! { ::core::option::Option::None },
    };
    let n = |v: u32| unsigned_tokens(u64::from(v));
    let class = |g: scratchy_ir::model_facts::HeadGeometry| {
        let (kv, hd, rot, page) = (
            n(g.kv_heads().get()),
            n(g.head_dim().get()),
            n(g.rot_dim().get()),
            n(g.page().get()),
        );
        quote! { #m::Class<#kv, #hd, #rot, #page> }
    };
    let attention = opt(f.attention().map(|a: Attention| {
        let (q, base, global) = (
            n(a.q_heads().get()),
            class(a.class(AttnClass::Sliding)),
            class(a.class(AttnClass::Full)),
        );
        let scale = f32_(a.scale().get());
        let softcap = opt(a.softcap().map(|c| {
            let c = f32_(c.get());
            quote! { #m::SoftCap::new(#c) }
        }));
        let window = opt(a.window().map(|w| {
            let w = u32_(w.get());
            quote! { #m::AttnWindow::new(#w) }
        }));
        let rope = opt(a.rope().map(|r| {
            let pairing = match r.pairing() {
                RopePairing::Standard => quote! { #m::RopePairing::Standard },
                RopePairing::Proportional => quote! { #m::RopePairing::Proportional },
                RopePairing::Interleaved => quote! { #m::RopePairing::Interleaved },
            };
            let kv_rope = match r.kv_rope() {
                KvRope::AtWrite => quote! { #m::KvRope::AtWrite },
                KvRope::OnRead => quote! { #m::KvRope::OnRead },
            };
            quote! { (#pairing, #kv_rope) }
        }));
        let mrope = match a.mrope() {
            Some(s) => {
                let s = s.get().map(n);
                quote! { #m::Mrope<#(#s),*> }
            }
            None => quote! { #m::NoMrope },
        };
        // A latent attention's KV rows, through the constructor that states its laws.
        let latent = a.latent().map(|mla| {
            let (h, l, n, r, v) = (
                u32_(mla.heads().get()),
                u32_(mla.latent().get()),
                u32_(mla.nope().get()),
                u32_(mla.rope().get()),
                u32_(mla.value().get()),
            );
            let scale = f32_(mla.scale().get());
            quote! {
                .with_latent(match #m::Mla::new(
                    #m::QueryHeads::new(#h),
                    #m::LatentRank::new(#l),
                    #m::HeadDim::new(#n),
                    #m::RotDim::new(#r),
                    #m::HeadDim::new(#v),
                    #m::AttnScale::new(#scale),
                ) {
                    ::core::result::Result::Ok(mla) => mla,
                    ::core::result::Result::Err(_) => panic!("Mla: the fill minted it lawful"),
                })
            }
        });
        quote! {
            #m::Attention::of::<#q, #base, #global, #mrope>(
                #m::AttnScale::new(#scale),
                #softcap,
                #window,
                #rope,
            ) #latent
        }
    }));
    let vision = opt(f.vision().map(|v: Vision| {
        let (heads, hd, inf) = (
            u32_(v.heads().get()),
            u32_(v.head_dim().get()),
            usize_(v.in_features().get()),
        );
        let pairing = match v.pairing() {
            VisionRopePairing::RotateHalf => quote! { #m::VisionRopePairing::RotateHalf },
            VisionRopePairing::Interleaved => quote! { #m::VisionRopePairing::Interleaved },
        };
        let scale = f32_(v.scale().get());
        let grid = opt(v.patch_grid_side().map(|s| {
            let s = u32_(s.get());
            quote! { #m::PatchGridSide::new(#s) }
        }));
        let pool = opt(v.pool_kernel().map(|k| {
            let k = u32_(k.get());
            quote! { #m::PoolKernel::new(#k) }
        }));
        quote! {
            #m::Vision::new(
                #m::QueryHeads::new(#heads),
                #m::HeadDim::new(#hd),
                #m::InFeatures::new(#inf),
                #pairing,
                #m::AttnScale::new(#scale),
                #grid,
                #pool,
            )
        }
    }));
    let gdn = opt(f.gdn().map(|g| {
        let (kh, vh, kd, vd, ck, cd) = (
            n(g.k_heads().get()),
            n(g.v_heads().get()),
            n(g.k_dim().get()),
            n(g.v_dim().get()),
            n(g.conv_kernel().get()),
            unsigned_tokens(g.conv_dim().get() as u64),
        );
        quote! {
            ::scratchy_state_decoder_gdn::geometry::Gdn::of::<#kh, #vh, #kd, #vd, #ck, #cd>()
        }
    }));
    let drafter = opt(f.drafter().map(|d| {
        let (g, r, t) = (
            u32_(d.conv_group().get()),
            u32_(d.selector_rank().get()),
            u32_(d.mask_token().get()),
        );
        quote! {
            #m::Drafter::new(#m::ConvGroup::new(#g), #m::SelectorRank::new(#r), #m::TokenId::new(#t))
        }
    }));
    let target = opt(f.target().map(|t| {
        let hidden = usize_(t.hidden().get());
        let routing = match t.routing() {
            TargetRouting::Dense => quote! { #m::TargetRouting::Dense },
            TargetRouting::Experts => quote! { #m::TargetRouting::Experts },
        };
        let ctor = match t.width() {
            TargetWidth::Own => quote! { new },
            TargetWidth::Lent => quote! { lent },
        };
        quote! { #m::Target::#ctor(#m::HiddenSize::new(#hidden), #routing) }
    }));
    let kv_layers = opt(f.kv_layers().map(|l| {
        let l = l.get().iter().map(|&v| u32_(v));
        quote! { #m::KvLayers::new(&[#(#l),*]) }
    }));
    let kv_codec = match f.kv_codec() {
        scratchy_ir::KvCodec::Dense => quote! { ::scratchy_forward_compiler::KvCodec::Dense },
        scratchy_ir::KvCodec::Int8 => quote! { ::scratchy_forward_compiler::KvCodec::Int8 },
        scratchy_ir::KvCodec::Fp8E4m3(scratchy_ir::KvCacheScales::Unscaled) => quote! {
            ::scratchy_forward_compiler::KvCodec::Fp8E4m3(
                ::scratchy_forward_compiler::KvCacheScales::Unscaled
            )
        },
    };
    let act_dtype = match f.act_dtype() {
        scratchy_ir::model_facts::ActDtype::Bf16 => quote! { #m::ActDtype::Bf16 },
        scratchy_ir::model_facts::ActDtype::F16 => quote! { #m::ActDtype::F16 },
        scratchy_ir::model_facts::ActDtype::Int4 => quote! { #m::ActDtype::Int4 },
    };
    let scale_dtype = match f.scale_dtype() {
        scratchy_ir::model_facts::ScaleDtype::Bf16 => quote! { #m::ScaleDtype::Bf16 },
        scratchy_ir::model_facts::ScaleDtype::F16 => quote! { #m::ScaleDtype::F16 },
    };
    let hidden = usize_(f.hidden().get());
    let intermediate = opt(f.intermediate().map(|i| {
        let i = usize_(i.get());
        quote! { #m::IntermediateSize::new(#i) }
    }));
    let vocab = opt(f.vocab().map(|v| {
        let v = usize_(v.get());
        quote! { #m::VocabSize::new(#v) }
    }));
    let (eps, offset) = (f32_(f.eps().get()), f32_(f.norm_offset().get()));
    let final_softcap = opt(f.final_softcap().map(|c| {
        let c = f32_(c.get());
        quote! { #m::SoftCap::new(#c) }
    }));
    let spec_drafts = opt(f.spec_drafts().map(|d| {
        let d = u32_(d.get());
        quote! { #m::NumDrafts::new(#d) }
    }));
    let capture_slots = opt(f.capture_slots().map(|s| {
        let s = u32_(s.get());
        quote! { #m::CaptureSlots::new(#s) }
    }));
    quote! {
        #m::ModelFacts::new(#m::FactsParts {
            act_dtype: #act_dtype,
            scale_dtype: #scale_dtype,
            hidden: #m::HiddenSize::new(#hidden),
            intermediate: #intermediate,
            vocab: #vocab,
            eps: #m::RmsNormEps::new(#eps),
            norm_offset: #m::NormWeightOffset::new(#offset),
            final_softcap: #final_softcap,
            kv_codec: #kv_codec,
            kv_layers: #kv_layers,
            attention: #attention,
            vision: #vision,
            gdn: #gdn,
            drafter: #drafter,
            spec_drafts: #spec_drafts,
            capture_slots: #capture_slots,
            target: #target,
        })
    }
}

/// How a head's width stands to its target's, from its program's `as_dim` casts: a head that
/// states its rows at its target's width (`as_dim(<head-wide>, backbone_hidden_size)`) is lent it,
/// and [`ModelFacts::new`](scratchy_ir::model_facts::ModelFacts::new) holds the two equal; a head
/// with no cast reads its target through its own projection. A cast of any other two widths has
/// no fact for that law to read, so it is refused.
pub(crate) fn target_width(
    program: &Program,
    inferred: &crate::shape::Inferred,
) -> scratchy_ir::model_facts::TargetWidth {
    use crate::classified::{Expr, LocalId, Stmt};
    use crate::dim::Dim;
    let bound = |d: &Dim, name: &str| matches!(d, Dim::Bound(b) if b == name);
    // Each cast's source: the local `x = as_dim(y, ..)` reads.
    fn sources(
        stmts: &[Stmt],
        casts: &std::collections::HashSet<LocalId>,
        out: &mut Vec<(LocalId, LocalId)>,
    ) {
        for s in stmts {
            match s {
                Stmt::Assign {
                    target,
                    value: Expr::Local(source),
                } if casts.contains(target) => out.push((*target, *source)),
                Stmt::For { body, .. } => sources(body, casts, out),
                Stmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    sources(then_body, casts, out);
                    sources(else_body, casts, out);
                }
                _ => {}
            }
        }
    }
    let casts = program.dim_casts.keys().copied().collect();
    let mut cast_sources = Vec::new();
    sources(&program.statements, &casts, &mut cast_sources);
    assert_eq!(
        cast_sources.len(),
        program.dim_casts.len(),
        "as_dim: every cast reads one local"
    );
    for (local, source) in cast_sources {
        let stated = &program.dim_casts[&local];
        let own = (inferred.locals.get(&source)).and_then(|shape| shape.last());
        assert!(
            own.is_some_and(|d| bound(d, "hidden_size")) && bound(stated, "backbone_hidden_size"),
            "as_dim: `{}` (line {}) states {own:?} as {stated:?}; the one cast a model's facts \
             hold is a head's hidden width as its target's (`hidden_size` as \
             `backbone_hidden_size`)",
            program.locals.name(local),
            (program.locals.line(local)).map_or("?".to_string(), |l| l.to_string()),
        );
    }
    match program.dim_casts.is_empty() {
        true => scratchy_ir::model_facts::TargetWidth::Own,
        false => scratchy_ir::model_facts::TargetWidth::Lent,
    }
}

/// Whether a body reads its target's final hidden rows (`RowsExtern::TargetHidden`): a head.
pub fn fuf_reads_target_hidden(fuf: &Fuf) -> bool {
    fuf.nodes.iter().any(|n| {
        n.op == crate::classified::OpKind::LoadRows(
            scratchy_forward_compiler::RowsExtern::TargetHidden,
        )
    })
}

/// A canonical's facts at `tp_world_size`, from its config, and the six MLA consts no fact covers
/// yet, as its `CanonicalParams` impl states them.
pub(crate) fn fill_canonical_params(
    model: &ModelParams,
    tp_world_size: u8,
    // Where the forward's keys rotate ([`fuf_kv_rope`]); `None` for a forward without rotary.
    kv_rope: Option<scratchy_ir::model_facts::KvRope>,
    // The latent rows the forward caches its KV as ([`mla_of`]); `None` for per-head K and V.
    latent: Option<scratchy_ir::model_facts::Mla>,
    kv_layers: &KvCacheLayers,
    // For a body that reads its target's hidden rows (a head), how its width stands to its
    // target's ([`target_width`]): the facts state its target then.
    target: Option<scratchy_ir::model_facts::TargetWidth>,
    // How the target stores a KV cache (`TargetEmitter::kv_store`).
    kv_store: crate::target::KvStore,
) -> (scratchy_ir::model_facts::ModelFacts, TokenStream) {
    let tp = tp_world_size as u32;
    let tp_us = tp_world_size as usize;
    let head_dim = *model.bounds.get("head_dim").unwrap_or(&0) as u32;
    let num_q_heads = (*model.bounds.get("num_attention_heads").unwrap_or(&0) as u32) / tp;
    let num_kv_heads = (*model.bounds.get("num_key_value_heads").unwrap_or(&0) as u32) / tp;
    // For text bodies this comes straight off `intermediate_size`. For
    // vision-only bodies (like Qwen2.5-VL) the bound is absent, but
    // `vision_intermediate_size_padded` carries the SwiGLU intermediate
    // width that `silu_and_mul_fused`'s split-point reads out of
    // `W::INTERMEDIATE_SIZE` at runtime — so fall back to that. Vision
    // is replicated per-rank, so don't divide by tp.
    let intermediate_size = if let Some(v) = model.bounds.get("intermediate_size") {
        (*v as usize) / tp_us
    } else if let Some(v) = model.bounds.get("vision_intermediate_size_padded") {
        *v as usize
    } else {
        0
    };
    let q_size = (num_q_heads as usize) * (head_dim as usize);
    let kv_lora_rank = *model.bounds.get("kv_lora_rank").unwrap_or(&0) as usize;
    let qk_nope_head_dim = *model.bounds.get("qk_nope_head_dim").unwrap_or(&0) as usize;
    let qk_rope_head_dim = *model.bounds.get("qk_rope_head_dim").unwrap_or(&0) as usize;
    let v_head_dim = *model.bounds.get("v_head_dim").unwrap_or(&0) as usize;
    let qk_head_dim = qk_nope_head_dim + qk_rope_head_dim;

    let spec_drafts = *model.bounds.get("spec_drafts").unwrap_or(&0) as u32;
    // A DFlash2 drafter's geometry (its arch.json params), and the blocks of the rows a target
    // captures for one.
    let draft_conv_group = *model.bounds.get("conv_group_size").unwrap_or(&0) as u32;
    let draft_selector_rank = *model.bounds.get("selector_rank").unwrap_or(&0) as u32;
    let draft_mask_token = *model.bounds.get("mask_token_id").unwrap_or(&0) as u32;
    let draft_capture_slots = (model
        .layer_sets
        .get(crate::draft_capture::DRAFT_CAPTURE_LAYERS))
    .map_or(0, |s| s.members().len() as u32);

    // Vision-tower constants. Set in `#[vision_forward]` configs via
    // `vision_num_heads` / `vision_head_dim` bounds; absent in text
    // configs so the defaults (0 / 0.0) match the trait defaults
    // declared in `scratchy_forward_compiler::CanonicalParams`. Q_SIZE is the
    // rank-2 last-dim (`H*D`) the FUF carries; VISION_ATTN_SCALE is
    // `1/sqrt(head_dim)`.
    let vision_num_heads = *model.bounds.get("vision_num_heads").unwrap_or(&0) as u32;
    let vision_head_dim = *model.bounds.get("vision_head_dim").unwrap_or(&0) as u32;
    let vision_q_size = (vision_num_heads as usize) * (vision_head_dim as usize);
    let vision_in_features = *model.bounds.get("vision_in_features").unwrap_or(&0) as usize;
    let vision_attn_scale: f32 = if vision_head_dim > 0 {
        1.0_f32 / (vision_head_dim as f32).sqrt()
    } else {
        0.0
    };
    // Vision 2D-RoPE pairing convention (`vision_rope_style` config
    // key, validated at parse): absent/"neox_hw" → false (Qwen),
    // "interleaved_xy" → true (MoonViT / LocateAnything). Selects the
    // interleaved or split 2D vision rope at lowering.
    let vision_rope_interleaved =
        matches!(model.arch.rope_style.as_deref(), Some("interleaved_xy"));

    // SigLIP-style patch grid side (square); zero for arches that
    // don't carry an image-tower patch grid. `Instruction::AvgPool2d`
    // reads this to fold flat-row index → (row, col) on the encoder's
    // pooling pass.
    let vision_patch_grid_side = *model.bounds.get("vision_patch_grid_side").unwrap_or(&0) as u32;
    let vision_pool_kernel = *model.bounds.get("vision_pool_kernel").unwrap_or(&0) as u32;

    // attention_multiplier (Granite override) → query_pre_attn_scalar
    // (Gemma2) → 1/sqrt(head_dim). Default 0.0 if no attention path.
    let attn_scale: f32 = if let Some(s) = model.scalars.get("attention_multiplier") {
        *s as f32
    } else if let Some(q) = model.scalars.get("query_pre_attn_scalar") {
        (*q as f32).powf(-0.5)
    } else if head_dim > 0 {
        1.0_f32 / (head_dim as f32).sqrt()
    } else {
        0.0
    };
    let attn_softcap: f32 = model
        .scalars
        .get("attn_logit_softcapping")
        .copied()
        .unwrap_or(0.0) as f32;
    let sliding_window: i32 = model
        .bounds
        .get("sliding_window")
        .map(|w| *w as i32)
        .unwrap_or(-1);
    let final_logit_softcapping: f32 = model
        .scalars
        .get("final_logit_softcapping")
        .copied()
        .unwrap_or(0.0) as f32;
    let mla_attn_scale: f32 = match qk_head_dim {
        0 => 0.0,
        _ => mla_attn_scale(model),
    };

    // Vision-only bodies (the `#[vision_forward]` crates — qwen2-vl,
    // qwen2.5-vl, qwen3.5-vl, locateanything) carry NO text
    // `head_dim` / `num_attention_heads` / `hidden_size` bounds, so the
    // text-named consts above resolved to 0 (Q_SIZE = 0·0, HIDDEN_SIZE
    // fell back to q_size = 0). That's invisible for towers that read
    // only the `VISION_*` consts — but qwen2.5-vl's dense SwiGLU lowers
    // to `FusedGateUpSiluMul`, whose gate/up gemm K-dim is `W::HIDDEN_SIZE`
    // and inner width `W::INTERMEDIATE_SIZE`; a K=0 gemm zeros the whole
    // MLP. Re-derive the residual-stream consts from the vision bounds so
    // any `W::`-const reader on a vision Weights sees the tower's real
    // width. Vision attention itself reads `VISION_*` and is unchanged;
    // text crates (`num_q_heads > 0`) skip this branch entirely, so no
    // committed text/VL-text decoder shifts.
    let vision_embed_dim = *model.bounds.get("vision_embed_dim").unwrap_or(&0) as usize;
    let is_vision_only = num_q_heads == 0 && vision_num_heads > 0;
    let head_dim = if is_vision_only {
        vision_head_dim
    } else {
        head_dim
    };
    let num_q_heads = if is_vision_only {
        vision_num_heads
    } else {
        num_q_heads
    };
    let q_size = if is_vision_only {
        vision_q_size
    } else {
        q_size
    };

    // HIDDEN_SIZE = residual stream width = config.json `hidden_size`.
    // Distinct from Q_SIZE on GQA arches with head_dim != hidden/num_heads.
    // Vision-only bodies fall back to `vision_embed_dim` (not q_size) so
    // the SwiGLU K-dim above is the tower width even when H·D != embed.
    let hidden_size_for_const: usize = model
        .bounds
        .get("hidden_size")
        .copied()
        .map(|v| v as usize)
        .unwrap_or(if is_vision_only {
            vision_embed_dim
        } else {
            q_size
        });
    // A head's `target_hidden` rows: a DFlash2 drafter's captured layers side by side, else its
    // target's hidden width.
    let target_hidden_width =
        (model.bounds.get("backbone_hidden_size")).map_or(hidden_size_for_const, |&w| w as usize);
    let target_routes_experts = model
        .bounds
        .get("target_num_experts")
        .is_some_and(|&n| n > 0);
    // VOCAB_SIZE: lm_head output dim. Read from the verbatim HF config
    // (`vocab_size` bound). Used by the generic `Instruction::Gemm` arm
    // to identify lm_head and apply the last-token-per-seq narrow
    // before the GEMM. 0 → not set, the runtime falls back to the
    // legacy `n > INTERMEDIATE_SIZE` heuristic.
    let vocab_size_for_const: usize = model
        .bounds
        .get("vocab_size")
        .copied()
        .map(|v| v as usize)
        .unwrap_or(0);
    let kv_lora_rank_lit = proc_macro2::Literal::usize_unsuffixed(kv_lora_rank);
    let qk_nope_head_dim_lit = proc_macro2::Literal::usize_unsuffixed(qk_nope_head_dim);
    let qk_rope_head_dim_lit = proc_macro2::Literal::usize_unsuffixed(qk_rope_head_dim);
    let v_head_dim_lit = proc_macro2::Literal::usize_unsuffixed(v_head_dim);
    let qk_head_dim_lit = proc_macro2::Literal::usize_unsuffixed(qk_head_dim);
    // Rotary dim for the rope kernel's `ROT_DIM` fn-const. Mirrors
    // the rope-cache builder (`codegen/weights/weights_struct.rs`): `partial_rotary_factor
    // * head_dim` for partial-rope arches (Qwen3.5: 0.25*256 = 64), else
    // the full `head_dim`. Without this the impl falls back to the trait
    // default `ROT_DIM = HEAD_DIM`, so the kernel rotates head_dim dims
    // against a rotary_dim-wide cos/sin cache → partial-rope arches break.
    let rot_dim_val: u32 = model
        .scalars
        .get("partial_rotary_factor")
        .copied()
        .filter(|&f| (f - 1.0).abs() > 1e-9)
        .map(|f| (f * head_dim as f64).round() as u32)
        .unwrap_or(head_dim);
    // Per-layer-class geometry for hybrid sliding/global arches whose
    // classes differ in dims (Gemma4: sliding 256×8kv full-rope vs
    // global 512×1kv proportional-rope-128). Config keys
    // `global_head_dim` / `num_global_key_value_heads` /
    // `global_partial_rotary_factor` feed the GLOBAL_* consts read by
    // the full-attention lowering arms; absent keys fall back to
    // the base values (uniform models unchanged).
    let global_head_dim: u32 = model
        .bounds
        .get("global_head_dim")
        .map(|&v| v as u32)
        .unwrap_or(head_dim);
    let num_global_kv_heads: u32 = model
        .bounds
        .get("num_global_key_value_heads")
        .map(|&v| (v as u32) / tp)
        .unwrap_or(num_kv_heads);
    let global_rot_dim: u32 = model
        .scalars
        .get("global_partial_rotary_factor")
        .copied()
        .filter(|&f| (f - 1.0).abs() > 1e-9)
        .map(|f| (f * global_head_dim as f64).round() as u32)
        // Fallback must honor the BASE partial factor on uniform
        // models (global_head_dim == head_dim): Qwen3.5's full-
        // attention layers lower through the is_global arm, and the
        // old `global_head_dim` fallback rotated the FULL 256-dim
        // head against the 64-wide partial cos/sin table — rows past
        // the table read zeros and zeroed Q/K for every token beyond
        // ~4 (the "rambling, input-blind thinker" failure). Hybrid
        // arches with distinct global dims and genuinely full global
        // rope (no factor) keep the old fallback.
        .unwrap_or(if global_head_dim == head_dim {
            rot_dim_val
        } else {
            global_head_dim
        });
    // GUARD: the rope cos/sin table is
    // rotary_dim wide; a kernel-side rot const that disagrees reads
    // past the table into zeros and silently zeroes Q/K for every
    // token whose row falls outside it (the Qwen3.5 "input-blind
    // rambling thinker" regression). On uniform-geometry models the
    // global lowering arm serves the same heads as the base arm, so
    // the two rot consts MUST agree — enforced at expansion time.
    assert!(
        global_head_dim != head_dim || global_rot_dim == rot_dim_val,
        "model `{}`: GLOBAL_ROT_DIM {} != ROT_DIM {} on uniform geometry          (head_dim {}) — the is_global rope arm would rotate against a          mismatched cos/sin table width",
        model.source_stem,
        global_rot_dim,
        rot_dim_val,
        head_dim,
    );
    // Proportional rope marker — same predicate that routes the
    // rotary cache builder to `new_proportional_from_gpuweights`.
    // Drives the rope kernel's pairing offset (lane i pairs
    // with i + head_dim/2, not i + rot_dim/2).
    let rope_proportional = global_rot_dim != global_head_dim
        && model.scalars.contains_key("global_partial_rotary_factor");
    // GLOBAL_BLOCK_SIZE override — vLLM's hybrid-KV page-size unification
    // (`unify_kv_cache_spec_page_size`, kv_cache_utils.py:944:
    // `new_block_size = block_size * ratio`). When the full (global) and
    // sliding classes have different per-token KV footprints, vLLM scales
    // the SMALLER-page class's block_size UP by `max_page / its_page` so both
    // classes' blocks occupy identical bytes and share one physical tensor.
    // Gemma4: sliding `8·256 = 2048` vs global `2·512 = 1024` per token →
    // global is smaller → GLOBAL_BLOCK_SIZE = BLOCK_SIZE · (2048/1024) = 32.
    // Emitted only when the global class is the smaller page (the gemma4
    // direction); equal pages → no emit (default = BLOCK_SIZE). The reverse
    // direction (sliding smaller) would scale BLOCK_SIZE instead and is not
    // emitted by any current arch — guarded loudly below.
    // The base class's KV page is the paged pool's (`DEFAULT_KV_PAGE`, the runtime's
    // `BLOCK_SIZE`): a page is how the pool slices its cache, and no checkpoint states it. A
    // config's `block_size` is the model's own field: LocateAnything's (`"block_size": 6`) is its
    // SDLM block-diffusion generation window (nvidia/LocateAnything-3B `modeling_qwen2.py:1168`,
    // read only by `mask_sdpa_utils.py`'s attention masks), not a KV page.
    let base_block_size: u32 = scratchy_ir::model_facts::DEFAULT_KV_PAGE.get();
    let sliding_per_token = num_kv_heads * head_dim; // base class == sliding on gemma4
    let global_per_token = num_global_kv_heads * global_head_dim;
    let uniform_page =
        global_per_token == sliding_per_token || num_global_kv_heads == 0 || global_per_token == 0;
    let resolved_global_block_size: u32 = if uniform_page {
        base_block_size
    } else if global_per_token < sliding_per_token {
        // Global is the smaller page → scale its block_size up (gemma4). The two classes' pages
        // then hold the same elements: `Attention::of`'s bound, which the model's `FACTS` states,
        // so a ratio with a remainder (vLLM raises the same) fails the model's build (E0277).
        base_block_size * (sliding_per_token / global_per_token)
    } else {
        // Sliding is the smaller page — vLLM would scale BLOCK_SIZE (sliding)
        // up, leaving GLOBAL_BLOCK_SIZE == BLOCK_SIZE. No current arch hits
        // this; fail loud rather than silently mis-unify.
        panic!(
            "model `{}`: sliding page {} < global page {} — page unification \
             must scale the SLIDING block_size up (not yet wired; no arch needs it)",
            model.source_stem, sliding_per_token, global_per_token,
        );
    };
    let mla_attn_scale_lit = proc_macro2::Literal::f32_unsuffixed(mla_attn_scale);

    // SCALE_DTYPE override — only matters to a target whose kernels read it.
    // mlx-community 4bit convention (probed across cached HF snapshots):
    // Llama-3.x / Qwen2.5 / SmolLM ship F16 scales+biases+norm gains,
    // Qwen3 family ships BF16. Default in the trait is F16; emit a
    // `BF16` override for the Qwen3-family architectures so their
    // affine kernels and RMSNorm pipelines pick the matching
    // `_s_bf16_` symbol arms. Match on the HF `architectures` strings
    // baked into `model.architectures`.
    // Declared per arch (`const SCALE_DTYPE` on the carrier mod;
    // per-checkpoint repacks override via the `scale_dtype` JSON
    // drift key). Must stay in sync with the synth-kernel
    // `t_scale` gate above (same declared value).
    let scale_dtype_is_bf16 = {
        let is_bf16_scale = model.arch.scale_dtype.as_deref() == Some("bf16");
        // NVFP4 (NVIDIA ModelOpt) checkpoints ship BF16 RMSNorm gains
        // (and BF16 embed/lm_head), unlike the mlx-community 4bit Llama
        // convention of F16. `SCALE_DTYPE` selects the rmsnorm /
        // fused_add_rmsnorm `_s_<dtype>_` symbol arm that reads the gain
        // pointer; with the F16 default the BF16 gain bytes are
        // mis-read (0x3D41 → 1.31 instead of 0.047) → garbage output.
        // The NVFP4 GEMM scales are independently F16 (folded at load),
        // so its kernels keep their hard-coded `_s_f16_` names.
        let is_nvfp4 = matches!(
            model.quantization.as_ref().map(|qc| &qc.method),
            Some(crate::quantization::QuantMethod::Nvfp4 { .. })
        );
        is_bf16_scale || is_nvfp4
    };

    let kv_codec = kv_codec_for(
        model,
        head_dim,
        global_head_dim,
        kv_layers,
        latent.is_some(),
        kv_store,
    );

    let num_hidden_layers = model.text.layers.get();

    let facts = {
        use scratchy_ir::model_facts as mf;
        use scratchy_state_decoder_gdn::geometry::{
            ConvDim, ConvKernel, Gdn, GdnHeadDim, GdnHeads,
        };
        let positive = |v: u32| (v > 0).then_some(v);
        // A decoder's attention. A vision-only body's text consts above carry its tower's numbers
        // (`is_vision_only`); it has no decoder attention, and its tower is `vision`.
        let attention = (!is_vision_only && head_dim > 0).then(|| {
            let class = |kv_heads: u32, head_dim: u32, rot_dim: u32, page: u32| {
                mf::HeadGeometry::new(
                    mf::QueryHeads::new(num_q_heads),
                    mf::KvHeads::new(kv_heads),
                    mf::HeadDim::new(head_dim),
                    mf::RotDim::new(rot_dim),
                    mf::BlockSize::new(page),
                )
            };
            // A latent attention's classes state the rows its cache holds: one kv head of half a
            // latent row in each of K and V, its rope part rotated ([`mf::Mla::half_row`]).
            let (base_class, global_class) = match latent {
                Some(mla) => {
                    let row = class(1, mla.half_row(), mla.rope().get(), base_block_size);
                    (row, row)
                }
                None => (
                    class(num_kv_heads, head_dim, rot_dim_val, base_block_size),
                    class(
                        num_global_kv_heads,
                        global_head_dim,
                        global_rot_dim,
                        resolved_global_block_size,
                    ),
                ),
            };
            let attention = mf::Attention::new(
                base_class,
                global_class,
                mf::AttnScale::new(attn_scale),
                (attn_softcap != 0.0).then(|| mf::SoftCap::new(attn_softcap)),
                (u32::try_from(sliding_window).ok())
                    .and_then(positive)
                    .map(mf::AttnWindow::new),
                // Where a roped model's keys rotate ([`fuf_kv_rope`]); a model without rope states
                // none.
                kv_rope.map(|kv_rope| {
                    mf::Rope::new(
                        // A latent attention's rope pairs adjacent lanes: the op's own pairing
                        // (`OpKind::MlaAppend`).
                        match (latent.is_some(), rope_proportional) {
                            (true, _) => mf::RopePairing::Interleaved,
                            (false, true) => mf::RopePairing::Proportional,
                            (false, false) => mf::RopePairing::Standard,
                        },
                        kv_rope,
                        model.mrope_section.map(mf::MropeSection::new),
                    )
                }),
            );
            match latent {
                Some(mla) => attention.with_latent(mla),
                None => attention,
            }
        });
        let vision = positive(vision_num_heads).map(|heads| {
            mf::Vision::new(
                mf::QueryHeads::new(heads),
                mf::HeadDim::new(vision_head_dim),
                mf::InFeatures::new(vision_in_features),
                match vision_rope_interleaved {
                    true => mf::VisionRopePairing::Interleaved,
                    false => mf::VisionRopePairing::RotateHalf,
                },
                mf::AttnScale::new(vision_attn_scale),
                positive(vision_patch_grid_side).map(mf::PatchGridSide::new),
                positive(vision_pool_kernel).map(mf::PoolKernel::new),
            )
        });
        let gdn = RecurrentDims::of(model).map(|d| {
            Gdn::new(
                GdnHeads::new(d.num_k_heads),
                GdnHeads::new(d.num_v_heads),
                GdnHeadDim::new(d.head_k_dim),
                GdnHeadDim::new(d.head_v_dim),
                ConvKernel::new(d.conv_kernel),
                ConvDim::new(d.conv_dim as usize),
            )
        });
        let drafter = positive(draft_selector_rank).map(|rank| {
            mf::Drafter::new(
                mf::ConvGroup::new(draft_conv_group),
                mf::SelectorRank::new(rank),
                mf::TokenId::new(draft_mask_token),
            )
        });
        let target = target.map(|width| {
            let (hidden, routing) = (
                mf::HiddenSize::new(target_hidden_width),
                match target_routes_experts {
                    true => mf::TargetRouting::Experts,
                    false => mf::TargetRouting::Dense,
                },
            );
            match width {
                mf::TargetWidth::Own => mf::Target::new(hidden, routing),
                mf::TargetWidth::Lent => mf::Target::lent(hidden, routing),
            }
        });
        // The layers holding KV, when a proper subset: leaked once, in this build-script process,
        // so the bake's facts hold the same `'static` table the emitted const states.
        let kv_layers = (kv_layers.proper_subset(num_hidden_layers))
            .map(|layers| mf::KvLayers::new(Vec::leak(layers.to_vec())));
        mf::ModelFacts::new(mf::FactsParts {
            // No arch overrides the activation dtype.
            act_dtype: mf::ActDtype::Bf16,
            scale_dtype: match scale_dtype_is_bf16 {
                true => mf::ScaleDtype::Bf16,
                false => mf::ScaleDtype::F16,
            },
            hidden: mf::HiddenSize::new(hidden_size_for_const),
            intermediate: (intermediate_size > 0)
                .then(|| mf::IntermediateSize::new(intermediate_size)),
            vocab: (vocab_size_for_const > 0).then(|| mf::VocabSize::new(vocab_size_for_const)),
            eps: mf::RmsNormEps::new(rms_norm_eps(model)),
            norm_offset: mf::NormWeightOffset::new(norm_weight_runtime_offset(model)),
            final_softcap: (final_logit_softcapping != 0.0)
                .then(|| mf::SoftCap::new(final_logit_softcapping)),
            kv_codec,
            kv_layers,
            attention,
            vision,
            gdn,
            drafter,
            spec_drafts: positive(spec_drafts).map(mf::NumDrafts::new),
            capture_slots: positive(draft_capture_slots).map(mf::CaptureSlots::new),
            target,
        })
    };
    (
        facts,
        quote! {
            const KV_LORA_RANK: usize = #kv_lora_rank_lit;
            const QK_NOPE_HEAD_DIM: usize = #qk_nope_head_dim_lit;
            const QK_ROPE_HEAD_DIM: usize = #qk_rope_head_dim_lit;
            const V_HEAD_DIM: usize = #v_head_dim_lit;
            const QK_HEAD_DIM: usize = #qk_head_dim_lit;
            const MLA_ATTN_SCALE: f32 = #mla_attn_scale_lit;
        },
    )
}

/// A multi-head latent attention's softmax scale: `1/sqrt(qk_nope_head_dim + qk_rope_head_dim)`,
/// with YaRN's `mscale_all_dim` correction squared in when its factor scales.
pub(crate) fn mla_attn_scale(model: &ModelParams) -> f32 {
    let bound = |k: &str| *model.bounds.get(k).unwrap_or(&0) as usize;
    let qk_head_dim = bound("qk_nope_head_dim") + bound("qk_rope_head_dim");
    let base = 1.0_f32 / (qk_head_dim as f32).sqrt();
    match &model.rope_scaling {
        Some(crate::config::RopeScaling::Yarn {
            factor,
            mscale_all_dim: Some(mscale_all_dim),
            ..
        }) => {
            let mm = if *factor <= 1.0 {
                1.0_f64
            } else {
                0.1 * mscale_all_dim * factor.ln() + 1.0
            };
            base * (mm * mm) as f32
        }
        _ => base,
    }
}

/// A canonical's `CanonicalParams` impl: its `facts` serialized as `FACTS`, and `mla_consts`.
pub(in crate::codegen) fn emit_canonical_params_impl(
    facts: scratchy_ir::model_facts::ModelFacts,
    mla_consts: &TokenStream,
) -> TokenStream {
    let facts_tokens = model_facts_tokens(facts);
    quote! {
        // `CanonicalParams` is backend-agnostic — the trait, its
        // associated `const`s, and every callsite (`<W as
        // CanonicalParams>::HEAD_DIM`) live in `scratchy-forward-compiler` with
        // no backend gating. So this impl applies under every
        // backend feature.
        impl ::scratchy_forward_compiler::CanonicalParams for Weights {
            const FACTS: ::scratchy_forward_compiler::model_facts::ModelFacts = #facts_tokens;
            // The MLA dims: no fact covers them yet (no target path reads them).
            #mla_consts
        }
    }
}

/// The one-slot-per-sequence recurrent-state geometry of a hybrid arch's
/// recurrent mixer, in the GDN state pool's terms — read from the config
/// once for both the `W::GDN_*` consts and the `GdnRuntimeConfig`.
///
/// A Mamba-2 mixer fills the same pool: its conv ring spans `xBC`
/// (`mamba_conv_dim`), its groups are the key heads (`n_groups`), its heads
/// the value heads (`mamba_num_heads`), each holding a `[head_dim, state]`
/// state matrix — `head_v_dim = mamba_head_dim`, `head_k_dim =
/// ssm_state_size`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RecurrentDims {
    pub num_k_heads: u32,
    pub num_v_heads: u32,
    pub head_k_dim: u32,
    pub head_v_dim: u32,
    pub conv_kernel: u32,
    pub conv_dim: u32,
}

impl RecurrentDims {
    /// `None` for an arch with no recurrent mixer.
    pub(crate) fn of(model: &ModelParams) -> Option<Self> {
        let get = |k: &str| model.bounds.get(k).map(|&v| v as u32);
        let gdn = || {
            Some(Self {
                num_k_heads: get("linear_num_key_heads")?,
                num_v_heads: get("linear_num_value_heads")?,
                head_k_dim: get("linear_key_head_dim")?,
                head_v_dim: get("linear_value_head_dim")?,
                conv_kernel: get("linear_conv_kernel_dim")?,
                conv_dim: get("gdn_conv_dim")?,
            })
        };
        let mamba = || {
            Some(Self {
                num_k_heads: get("n_groups")?,
                num_v_heads: get("mamba_num_heads")?,
                head_k_dim: get("ssm_state_size")?,
                head_v_dim: get("mamba_head_dim")?,
                conv_kernel: get("conv_kernel")?,
                conv_dim: get("mamba_conv_dim")?,
            })
        };
        gdn().or_else(mamba)
    }
}

/// Emit a per-variant arm body — the `GdnRuntimeConfig` literal for one
/// specialization. Returns `None` if the variant has no recurrent mixer
/// (`OpKind::GatedDeltaNet` / `OpKind::Mamba2`) — caller emits a `None` arm.
pub fn emit_recurrent_state_arm_body(
    fuf: &Fuf,
    model: &ModelParams,
) -> Option<proc_macro2::TokenStream> {
    let num_hidden_layers = model.text.layers.get();
    let mut linear = vec![false; num_hidden_layers];
    let mut is_hybrid = false;
    for node in &fuf.nodes {
        if !matches!(node.op, OpKind::GatedDeltaNet | OpKind::Mamba2) {
            continue;
        }
        is_hybrid = true;
        for inp in &node.inputs {
            if let FufInput::Weight { index: Some(l), .. } = inp {
                let l = l.0 as usize;
                if l < num_hidden_layers {
                    linear[l] = true;
                }
            }
        }
    }
    if !is_hybrid {
        return None;
    }
    let RecurrentDims {
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        conv_kernel,
        conv_dim,
    } = RecurrentDims::of(model).unwrap_or_else(|| {
        panic!(
            "model `{}` runs a recurrent mixer but its config declares no GDN \
             (`linear_*`) or Mamba-2 (`mamba_*`, `n_groups`, `ssm_state_size`, \
             `conv_kernel`) state geometry",
            model.source_stem
        )
    });
    let spec_drafts = u8::try_from(*model.bounds.get("spec_drafts").unwrap_or(&0))
        .expect("spec_drafts: a slot's checkpoints count in a u8");
    let bits = linear.iter().copied();
    Some(quote! {
        ::core::option::Option::Some(
            ::scratchy_state_decoder_gdn::layout::GdnRuntimeConfig {
                conv_dim: #conv_dim,
                conv_kernel: #conv_kernel,
                num_k_heads: #num_k_heads,
                num_v_heads: #num_v_heads,
                head_k_dim: #head_k_dim,
                head_v_dim: #head_v_dim,
                linear_layers: ::std::vec![ #(#bits),* ],
                spec_drafts: #spec_drafts,
            },
        )
    })
}

/// Emit the body for the per-arch `ScratchyWeights::kv_layer_geometry` override: every layer's
/// KV geometry for an arch with sliding-window layers, whatever its two classes' dims — a sliding
/// layer at the base class's KV heads and head dim and the model's `sliding_window`, a full layer
/// at the global class's (`global_head_dim`, `num_global_key_value_heads`; the base where the
/// config states none) — and a layer a multi-head latent attention caches at its latent rows
/// ([`mla_of`]), sliding or not. `None` (trait default: one uniform pool) for an arch with
/// neither.
///
/// The per-layer class mask is read straight off the unrolled FUF: every sliding tile
/// ([`OpKind::slides`]) carries its layer as the KvCache extern index, so the mask is exactly the
/// per-layer dispatch the `#[forward]` `if` resolved at unroll time (IR-driven, not re-derived).
pub fn emit_kv_layer_geometry_arm_body(
    fuf: &Fuf,
    model: &ModelParams,
) -> Option<proc_macro2::TokenStream> {
    let num_hidden_layers = model.text.layers.get();
    let mut sliding = vec![false; num_hidden_layers];
    let mut has_sliding = false;
    for node in &fuf.nodes {
        if !node.op.slides() {
            continue;
        }
        has_sliding = true;
        for l in kv_cache_layers_of(node) {
            if l < num_hidden_layers {
                sliding[l] = true;
            }
        }
    }
    // A layer whose cache a multi-head latent attention writes holds one latent row per token, as
    // the pool's K and V halves of its single kv head ([`mla_of`]'s geometry, the model's KV
    // fact).
    let latent = mla_of(fuf, model).map(|mla| {
        let layers: std::collections::BTreeSet<usize> = (fuf.nodes.iter())
            .filter(|n| n.op == OpKind::MlaAppend)
            .flat_map(kv_cache_layers_of)
            .collect();
        (mla.half_row() as usize, layers)
    });
    if !has_sliding && latent.is_none() {
        return None;
    }
    let head_dim = model.text.head_dim.get() as usize;
    let num_kv = *model.bounds.get("num_key_value_heads").unwrap_or(&0) as usize;
    let g_hd = model
        .bounds
        .get("global_head_dim")
        .map(|&v| v as usize)
        .unwrap_or(head_dim);
    let g_kv = model
        .bounds
        .get("num_global_key_value_heads")
        .map(|&v| v as usize)
        .unwrap_or(num_kv);
    let window = || {
        (model.bounds.get("sliding_window").copied()).unwrap_or_else(|| {
            panic!(
                "{}: sliding-attention tiles, but its config states no `sliding_window`",
                model.source_stem
            )
        }) as usize
    };
    let layers = sliding.iter().enumerate().map(|(l, &is_sliding)| {
        let row = (latent.as_ref()).filter(|(_, layers)| layers.contains(&l));
        let (kv_heads, head_size) = match (row, is_sliding) {
            (Some(&(half, _)), _) => (1usize, half),
            (None, true) => (num_kv, head_dim),
            (None, false) => (g_kv, g_hd),
        };
        let sliding_window = match is_sliding {
            true => {
                let window = window();
                quote! { ::core::option::Option::Some(#window) }
            }
            false => quote! { ::core::option::Option::None },
        };
        quote! {
            ::scratchy_forward_compiler::LayerKvGeometry {
                is_sliding: #is_sliding,
                num_kv_heads: #kv_heads,
                head_size: #head_size,
                head_size_v: ::core::option::Option::None,
                sliding_window: #sliding_window,
            }
        }
    });
    Some(quote! {
        ::core::option::Option::Some(::std::vec![ #(#layers),* ])
    })
}

/// The layers whose paged cache node `node` names (`kv_cache[layer]`).
fn kv_cache_layers_of(node: &crate::fuf::FufNode) -> impl Iterator<Item = usize> + '_ {
    node.inputs.iter().filter_map(|i| match i {
        FufInput::Extern {
            kind: crate::classified::ExternKind::KvCache,
            index: Some(l),
        } => Some(l.0 as usize),
        _ => None,
    })
}

/// The multi-head latent attention a forward caches its KV as, when it does (an
/// [`OpKind::MlaAppend`] writes its cache): its geometry from the config's bounds and its
/// softmax scale. The one mint of the model's latent KV fact — its `FACTS` attention carries it
/// ([`fill_canonical_params`]), and its per-layer KV geometry and KV rows are read off it.
pub(crate) fn mla_of(fuf: &Fuf, model: &ModelParams) -> Option<scratchy_ir::model_facts::Mla> {
    use scratchy_ir::model_facts as mf;
    if !fuf.nodes.iter().any(|n| n.op == OpKind::MlaAppend) {
        return None;
    }
    let bound = |key: &str| {
        (model.bounds.get(key).copied())
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
            .unwrap_or_else(|| {
                panic!(
                    "{}: a multi-head latent attention, but its config states no positive `{key}`",
                    model.source_stem
                )
            })
    };
    let mla = mf::Mla::new(
        mf::QueryHeads::new(bound("num_attention_heads")),
        mf::LatentRank::new(bound("kv_lora_rank")),
        mf::HeadDim::new(bound("qk_nope_head_dim")),
        mf::RotDim::new(bound("qk_rope_head_dim")),
        mf::HeadDim::new(bound("v_head_dim")),
        mf::AttnScale::new(mla_attn_scale(model)),
    );
    Some(mla.unwrap_or_else(|law| panic!("{}: its latent attention: {law}", model.source_stem)))
}

/// The lanes a DFlash2 drafter's block draft runs in a step, each its own `spec_verify_rows` block:
/// Splash's SPLASH_MAXIMUM_BATCH_WIDTH. Its buckets through `lanes × spec_verify_rows` rows play the
/// block draft. The engine's lane cap (`scratchy_serving_engine::spec_decode::BLOCK_LANES`) is
/// asserted equal where both are in scope (`scratchy_forward_compiler::DFLASH2_BLOCK_LANES`).
pub const DFLASH2_BLOCK_LANES: u64 = scratchy_forward_compiler::DFLASH2_BLOCK_LANES as u64;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{arch_configs, dsl_of, fuf_of, fuf_of_ast, variant_of};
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

    /// An fp8 checkpoint's expert banks (Qwen3.6's `moe_block`, Gemma 4's SwitchGLU) lower as
    /// fp8 expert matmuls, each binding its scale as operand 3, for a target that realizes them
    /// (`DenseExperts::Lower`); read as dense, their e4m3 bytes would be taken for bf16. A target
    /// passing `Refuse` (Metal, Spyre) keeps the path it had: the Qwen bank refused, the Gemma one
    /// the affine fallback.
    #[test]
    fn an_fp8_expert_bank_lowers_as_fp8_only_where_its_target_realizes_it() {
        use crate::to_wavefront::{
            DenseExperts, KvPool, PrefixCapacity, lower_decode_to_wavefront,
        };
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
}
