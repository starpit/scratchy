// SPDX-License-Identifier: Apache-2.0
use super::*;

#[allow(clippy::too_many_arguments)]
pub fn emit_model(
    program: &Program,
    model: &ModelParams,
    fuf: &Fuf,
    workloads: &WorkloadPoints,
    manifest: &crate::weights_manifest::WeightsManifest,
    // The arch's traced shapes — threaded only so the PD-wavefront
    // macro-emission (`dump_wavefront_mega`) can resolve weight shapes;
    // unused on the normal codegen path.
    inferred: &crate::shape::Inferred,
    canonical_override: Option<&Ident>,
    tp_world_size: u8,
    emit_fingerprint: bool,
    // The canonical's affine rows, for a shim whose own accessor set
    // yields none (a shim lowers no tape, so it has no accessors) — its
    // delegated load reads the canonical's widths, so its fingerprint
    // gate must too. `None` for canonicals themselves.
    canonical_affine_rows: Option<&[(String, u32, u32)]>,
    // The build's own output directory for a `superdsc-dump` build (`compile_carrier`'s caller passes
    // it); `None` writes no dump.
    dump_dir: Option<&std::path::Path>,
    // The target this build compiles for: what it bakes per model is its own.
    emitter: &dyn crate::target::TargetEmitter,
) -> (TokenStream, Vec<(String, u32, u32)>) {
    // Vision encoders have no terminal `gemm(<tile>, lm_head)`; the
    // entire FUF is the backbone. The `BackboneLayout::Encoder` arm
    // (which already covers text-side encoders like ModernBERT)
    // handles this naturally because `backbone_layout` reports
    // Encoder when the terminal isn't `gemm(_, lm_head)`. No
    // separate vision flag needed.

    if let Some(canonical) = canonical_override {
        return emit_shim_model(
            program,
            fuf,
            model,
            manifest,
            canonical,
            tp_world_size,
            emit_fingerprint,
            canonical_affine_rows,
            emitter,
        );
    }
    // The struct emitter. A target may call it more than once — with no accessors, then with its
    // tape's once it has lowered one. Returns the emitted tokens alongside the affine rows its
    // fingerprint gate carries.
    let emit_struct = |tape_accs: Option<&[WeightAccessor]>, dims: &ModelDims| {
        emit_weights_struct(
            program,
            fuf,
            tape_accs,
            dims,
            model,
            manifest,
            WeightsEmitMode::Canonical,
            tp_world_size,
            emit_fingerprint,
            None,
            emitter,
        )
    };
    // The fields' typed handles, from the tape's accessor set: the struct holds them, and a
    // target's resolver reaches each through its source slot.
    // Its `__dims` declares every bound its tile outputs name too: the arena's extents' markers.
    let model_dims = |accs: Option<&[WeightAccessor]>| {
        let mut dims = accs.map_or_else(ModelDims::default, |accs| {
            // Each field's codes as its load plan keeps them: the very plan its load is emitted
            // from.
            let embed_affine = embed_is_affine_repr(accs);
            let codes = |a: &WeightAccessor| {
                let plan = plan_field_load(a, program, fuf, model, manifest, embed_affine);
                packed_affine_codes(&plan)
            };
            // The bundles its ops read whole, as the bundle loaders' dims derive them.
            let config = crate::bundles::BundleConfig {
                bounds: &model.bounds,
                activation: &model.expert_activation,
            };
            let bundles = crate::bundles::derive(program, &config)
                .unwrap_or_else(|e| panic!("`{}`: its bundles: {e}", model.source_stem));
            let groups = group_accessors_by_base(accs);
            ModelDims::of(&groups, program, inferred, &codes, &bundles).unwrap_or_else(|e| {
                panic!("[weights] {}: its weights' types: {e}", model.source_stem)
            })
        });
        dims.declare_tile_bounds(fuf, model);
        dims
    };
    // ⭐ THE MODEL'S FACTS (#1083), computed ONCE here and handed to the target, whose every
    // consumer reads them: its weight struct, its lowering and the per-canonical
    // `CanonicalParams` impl. Every fact is a field of this one value; nothing downstream
    // re-reads a config or a bound for a fact it states.
    let (model_facts, mla_consts) = fill_canonical_params(
        model,
        tp_world_size,
        fuf_kv_rope(fuf),
        mla_of(fuf, model),
        &KvCacheLayers::of(fuf),
        fuf_reads_target_hidden(fuf).then(|| target_width(program, inferred)),
        emitter.kv_store(),
    );
    let canonical_params_impl = emit_canonical_params_impl(model_facts, &mla_consts);
    let crate::target::ModelEmission { weights, items } = emitter.model(&crate::target::ModelCx {
        program,
        model,
        facts: &model_facts,
        fuf,
        workloads,
        inferred,
        tp_world_size,
        dump_dir,
        canonical_params_impl: &canonical_params_impl,
        struct_with: &emit_struct,
        dims_of: &model_dims,
    });
    let (weights, weights_affine_rows) = weights;
    let tokens = quote! {
        #weights

        #items
    };
    (tokens, weights_affine_rows)
}

/// Unused — consumers used to reach this by name from tests.
/// Retained as a no-op type anchor while the trait-based shim is
/// being deleted from downstream call sites.
#[allow(dead_code)]
fn _unused(_: OpKind) {}

/// Emit a shim variant module: one whose forward-fn bodies are
/// byte-identical to a canonical sibling's. Instead of re-emitting
/// the bodies (which rustc would LLVM-optimize independently per
/// variant, compounding release-build time multiplicatively), we:
///
/// - `pub type Weights = super::<canonical>::Weights;` — share the
///   same struct layout; variants in the same equivalence class
///   end up wrapping the same concrete type at the arch-dispatcher
///   level, which is fine for `enum Outer { V1(T), V2(T) }`.
/// - `pub fn fingerprint_matches` — VARIANT-specific. The
///   tensor-suffix gate (e.g. dense `.weight` vs AWQ `.qweight` vs
///   CT `.weight_packed` vs BNB4 `.weight.absmax`) differs per
///   variant, so each ships its own sniff. The affine bit-map gate
///   inherits the CANONICAL's rows when the shim's own accessor set
///   yields none (a shim lowers no tape, so it is empty) — the
///   shim's `load` delegates to the canonical's body, so the
///   canonical's widths are what a selected shim actually reads.
/// - `pub fn load` — VARIANT-specific. The loader calls
///   `MarlinLinear::load_awq` vs `load_gptq` vs
///   `Bnb4bitLinear::load` etc. depending on the variant's
///   `quantization_config`, but constructs the same canonical
///   `Weights` struct at the end (same accessor shapes across the
///   equivalence class).
/// - `pub use super::<canonical>::{forward, forward_backbone,
///   forward_m_<N>, forward_backbone_m_<N>, ...};` — no fn-body
///   re-emit. rustc doesn't re-monomorphize `pub use` paths, so
///   the canonical's release-optimized forward is called directly
///   through this module without additional LLVM work.
#[allow(clippy::too_many_arguments)]
fn emit_shim_model(
    program: &Program,
    fuf: &Fuf,
    model: &ModelParams,
    manifest: &crate::weights_manifest::WeightsManifest,
    canonical: &Ident,
    tp_world_size: u8,
    emit_fingerprint: bool,
    // The canonical's affine rows — the fallback for this shim's
    // fingerprint gate when its own accessor set yields none.
    canonical_affine_rows: Option<&[(String, u32, u32)]>,
    emitter: &dyn crate::target::TargetEmitter,
) -> (TokenStream, Vec<(String, u32, u32)>) {
    let (weights, shim_affine_rows) = emit_weights_struct(
        program,
        fuf,
        None,
        &ModelDims::default(),
        model,
        manifest,
        WeightsEmitMode::Shim { canonical },
        tp_world_size,
        emit_fingerprint,
        canonical_affine_rows,
        emitter,
    );

    // The shim's forward is its canonical's: the target re-exports whatever of the canonical's
    // emission its loaded-model surface names — variant-specific differences (quant format,
    // fingerprint) are load-time only.
    let target_shim_items = emitter.shim_items(canonical);
    let tokens = quote! {
        #weights

        // What the target re-exports from the canonical a shim shares its solve with.
        #target_shim_items
    };
    (tokens, shim_affine_rows)
}
