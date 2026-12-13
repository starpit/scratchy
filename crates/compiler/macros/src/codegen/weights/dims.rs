// SPDX-License-Identifier: Apache-2.0
use super::*;

/// A Weights field's `(base, layer)`: an accessor unrolled at layer `n` is named `{base}_{n}`
/// (`weight_bindings::Families::field_stem`), its base that name less the suffix; an accessor of
/// no unrolled layer is its whole name. Layer-ness is the unroll index's, never a name's digits:
/// a weight whose own path ends in a numeral (Qwen2-VL's `merger.mlp.0` and `merger.mlp.2`) is two
/// fields, not one field's two layers.
pub(crate) fn base_layer(
    field_name: &str,
    layer: Option<UnrollIndex>,
) -> (String, Option<UnrollIndex>) {
    let suffix = layer.map(|n| format!("_{}", n.0));
    match suffix.as_deref().and_then(|s| field_name.strip_suffix(s)) {
        Some(base) => (base.to_string(), layer),
        None => (field_name.to_string(), None),
    }
}

/// An accessor's `(base, layer)` ([`base_layer`]), its layer its sources' unroll index.
pub(in crate::codegen) fn accessor_base_layer(
    acc: &WeightAccessor,
) -> (String, Option<UnrollIndex>) {
    let layer = acc.source_weights.first().and_then(|(_, i)| *i);
    base_layer(&acc.name.to_string(), layer)
}

/// One row in the per-arch `Weights` shape. The field/struct emit,
/// the `impl Weights` accessor methods, and the `load_with` body
/// all walk the same group list so they stay in sync.
pub struct AccessorGroup<'a> {
    /// Field name on `Weights` — the accessor's stem with the
    /// `_<layer>` suffix stripped. Stays a plain `String` because
    /// callers also need it as a runtime format-string fragment.
    pub base: String,
    /// Shared element type. For Vec-compressed layered groups this
    /// is the `T` in `Vec<T>`; for unindexed and sparse-layered
    /// groups it's the field type as-is.
    pub rust_type: TokenStream,
    /// What shape this group lowers to.
    pub kind: AccessorGroupKind,
    /// `entries[i].0`: layer index. For `LayeredContiguous`,
    /// entries are sorted by layer and occupy `0..entries.len()`
    /// contiguously (the Vec-build relies on this). For
    /// `Unindexed`, a single entry with `None`. For `LayeredSparse`,
    /// entries are sorted by layer but may have gaps or start at
    /// `layer > 0` — the per-layer fallback handles either case.
    pub entries: Vec<(Option<UnrollIndex>, &'a WeightAccessor)>,
}

/// How an [`AccessorGroup`] is lowered. The Vec-compressed path is
/// only safe when the layered group fills `Vec[0..N]` contiguously;
/// real-world archs with conditional-per-layer accessors (e.g.
/// DeepSeek-V2's `moe` is layers 1..N — layer 0 is dense FFN) take
/// the legacy per-layer-fields fallback.
pub enum AccessorGroupKind {
    /// Single field, no layer arg. Field type is `T`. Accessor
    /// method ignores its `layer` arg and returns `&self.<base>`.
    Unindexed,
    /// Layered family that occupies `Vec[0..N]` contiguously.
    /// Field type is `Vec<T>`. Accessor method is
    /// `&self.<base>[layer as usize]`. Load body emits one
    /// `(0..N).map(|layer| …).collect()`.
    LayeredContiguous,
    /// Layered family with gaps or non-zero start (e.g. layers
    /// 1..N only). Per-layer fields `pub <base>_<L>: T` are
    /// emitted; accessor method is a `match layer { L => &self.<base>_<L>, … }`.
    /// Load body emits one `let <base>_<L> = …;` per entry.
    LayeredSparse,
}

/// The typed handles of a model's `Weights`: per field base, the handle its field holds (the
/// group's weight at its declared shape, spelled in the model's dim markers), and the bounds the
/// handles name, which [`ModelDims::module`] declares with the model's numbers.
#[derive(Default)]
pub struct ModelDims {
    handles: BTreeMap<String, TypedHandle>,
    bounds: std::collections::BTreeSet<String>,
    /// Each DSL weight a typed field holds, by `WeightId`: its marker in `__weights`.
    pub weight_markers: BTreeMap<u32, String>,
}

/// One field's typed handle: its path (`__handles::<Field>`, what the field, its accessor and
/// its source slot spell), its name there and the type it names, and the tensor the load mint
/// names on a mismatch.
pub struct TypedHandle {
    pub ty: TokenStream,
    /// The marker of the DSL weights the field stands in for (`__weights::<Marker>`): a field of
    /// one weight is that weight's marker, a packed pair's or a bundle's the field's own.
    pub weights: Ident,
    /// The markers of the DSL weights it holds.
    held: std::collections::BTreeSet<String>,
    name: Ident,
    def: TokenStream,
    pub tensor: String,
}

impl ModelDims {
    /// The handles of `groups`' fields: each group whose every layer is the same weight (or the
    /// same packed pair of weights) of a kind whose device layer states its declared extents, at
    /// the shape the arch's trace gives it. A packed pair is its two weights side by side along
    /// `N`, which only weights of one `K` are (`PackedN`).
    ///
    /// A linear every layer of which keeps the same MLX-affine codes packed on device (`codes`,
    /// `(bits, group)` from its load plan) is a quantized handle (`Q2`) of those codes; a group
    /// whose layers' codes differ (an OptiQ per-module map) gets none.
    ///
    /// A field holding a bundle an op reads whole (`bundles`, derived: `bundles::derive`) is a
    /// bundle handle (`Wb`) of its kind, each role at its derived shape.
    pub(crate) fn of(
        groups: &[AccessorGroup<'_>],
        program: &Program,
        inferred: &crate::shape::Inferred,
        codes: &dyn Fn(&WeightAccessor) -> Option<(u32, u32)>,
        bundles: &std::collections::BTreeMap<String, crate::bundles::Bundle>,
    ) -> Result<Self, String> {
        use crate::weight_vocab::WeightKind;
        let mut dims = Self::default();
        let w = quote!(::scratchy_tensors::typed);
        for g in groups {
            let sources = |acc: &WeightAccessor| -> Vec<WeightId> {
                acc.source_weights.iter().map(|(id, _)| *id).collect()
            };
            let Some((_, first)) = g.entries.first() else {
                continue;
            };
            let ids = sources(first);
            let kind = &first.kind;
            let untypable = |why: &str| {
                format!(
                    "field `{}` ({kind:?}) has no typed handle: {why}; the generator types every \
                     weight",
                    g.base
                )
            };
            if !g.entries.iter().all(|(_, acc)| sources(acc) == ids) {
                return Err(untypable("its layers read different weights"));
            }
            let layer = &g.rust_type;
            let def = 'def: {
                // A bundle an op reads whole: its kind and each role at its derived shape.
                let bundle = match ids[..] {
                    [id] => bundles.get(&program.weights.path(id).join(".")),
                    _ => None,
                };
                if let Some(bundle) = bundle {
                    let mut roles = Vec::new();
                    for shape in &bundle.roles {
                        let ds = (shape.iter())
                            .map(|d| dim_tokens(d, &mut dims.bounds))
                            .collect::<Result<Vec<_>, _>>()?;
                        roles.push(match &ds[..] {
                            [d] => quote!(#w::S1<#d>),
                            [k, n] => quote!(#w::S2<#k, #n>),
                            [e, k, n] => quote!(#w::S3<#e, #k, #n>),
                            _ => return Err(format!("a bundle role of rank {}", ds.len())),
                        });
                    }
                    let kind = format_ident!("{}", format!("K{:?}", bundle.kind));
                    break 'def quote!(#w::Wb<#w::#kind, (#(#roles,)*), #layer>);
                }
                // Every kind, by name: a new `WeightKind` is a compile error here, not a panic in
                // someone's build.
                match first.kind {
                    // Held by the shape handles below (`W1`, `W2`, `Q2`, `Q3`).
                    WeightKind::Linear
                    // An fp8 per-channel linear (`Fp8AnyLinear`): `[in, out]` with no affine codes,
                    // so the dense rank-2 handle (`W2`) holds it.
                    | WeightKind::Fp8
                    | WeightKind::Embedding
                    | WeightKind::AffineQuantEmbedding
                    | WeightKind::RmsNorm
                    | WeightKind::LayerNorm
                    | WeightKind::Tensor
                    | WeightKind::AttnSinks => {}
                    // Read whole as bundles: the bundle arm above holds them. Reaching here means
                    // the bundle table did not name this field.
                    WeightKind::FusedMoe
                    | WeightKind::SharedFusedMoe
                    | WeightKind::GemmaRouter
                    | WeightKind::GemmaSwitchGlu
                    | WeightKind::GptOssMoe
                    | WeightKind::GatedDeltaNet => {
                        return Err(untypable("a bundle kind the bundle table did not name"));
                    }
                    // No tape produces these as a struct field today: the tape's kinds are
                    // `weight_bindings::kind_of`'s, which names none of them (a gemm is Linear,
                    // Fp8 or an affine Linear; the rotary is no field). A producer that starts to
                    // emit one gives it a handle here first.
                    WeightKind::Marlin
                    | WeightKind::Bnb4
                    | WeightKind::DeepSeekMoe
                    | WeightKind::DeepSeekMoeFp8
                    | WeightKind::DeepSeekMoeGgml
                    | WeightKind::CosSin => {
                        return Err(untypable("no tape produces this kind as a field yet"));
                    }
                }
                let Some(shapes) = (ids.iter())
                    .map(|id| inferred.weights.get(id))
                    .collect::<Option<Vec<_>>>()
                else {
                    return Err(untypable("the trace gives a weight of it no shape"));
                };
                // Every layer's codes, which must be one: a group of two is no one handle.
                let layer_codes = codes(first);
                if g.entries.iter().any(|(_, acc)| codes(acc) != layer_codes) {
                    return Err(untypable("its layers hold different affine codes"));
                }
                let mut ty = |shape: &[crate::dim::Dim],
                              codes: Option<(u32, u32)>|
                 -> Result<Option<TokenStream>, String> {
                    let mut dim = |d| dim_tokens(d, &mut dims.bounds);
                    Ok(match (shape, codes) {
                        ([d], None) => {
                            let d = dim(d)?;
                            Some(quote!(#w::W1<#d, #layer>))
                        }
                        ([k, n], None) => {
                            let (k, n) = (dim(k)?, dim(n)?);
                            Some(quote!(#w::W2<#k, #n, #layer>))
                        }
                        ([k, n], Some((bits, group))) => {
                            let (k, n) = (dim(k)?, dim(n)?);
                            let (b, g) = (format_ident!("B{bits}"), format_ident!("G{group}"));
                            Some(quote!(#w::Q2<#k, #n, #w::#b, #w::#g, #layer>))
                        }
                        // A per-head matmul's blocks, held as one linear of their rows.
                        ([h, k, n], Some((bits, group))) if first.kind == WeightKind::Linear => {
                            let (h, k, n) = (dim(h)?, dim(k)?, dim(n)?);
                            let (b, g) = (format_ident!("B{bits}"), format_ident!("G{group}"));
                            Some(quote!(#w::Q3<#h, #k, #n, #w::#b, #w::#g, #layer>))
                        }
                        _ => None,
                    })
                };
                let handle = match &shapes[..] {
                    [one] => ty(one, layer_codes)?,
                    // A LayerNorm's weight and bias, each its width.
                    [weight, bias] if first.kind == WeightKind::LayerNorm && weight == bias => {
                        ty(weight, None)?
                    }
                    // A packed pair is dense: affine sources fused at load are dequantized.
                    [gate, up] if first.kind == WeightKind::Linear && layer_codes.is_none() => {
                        match (ty(gate, None)?, ty(up, None)?) {
                            (Some(gate), Some(up)) => {
                                Some(quote!(<(#gate, #up) as #w::PackedN>::Out))
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let Some(def) = handle else {
                    let ranks: Vec<usize> = shapes.iter().map(|s| s.len()).collect();
                    return Err(untypable(&format!(
                        "no handle holds weights of ranks {ranks:?} with codes {layer_codes:?}"
                    )));
                };
                def
            };
            let tensor = (ids.iter())
                .map(|id| program.weights.path(*id).join("."))
                .collect::<Vec<_>>()
                .join(" + ");
            let name = format_ident!(
                "{}",
                scratchy_forward_compiler_frontend::typed_emit::marker(&g.base)
            );
            let ty = quote!(__handles::#name);
            // The DSL weights the field stands in for, each by its path's marker; a field of more
            // than one (a packed pair, a bundle) has its own marker holding each.
            let weight_marker = |id: &WeightId| {
                scratchy_forward_compiler_frontend::typed_emit::marker(
                    &program.weights.path(*id).join("_"),
                )
            };
            let held: std::collections::BTreeSet<String> = ids.iter().map(weight_marker).collect();
            for id in &ids {
                dims.weight_markers.insert(id.0, weight_marker(id));
            }
            let family = match held.iter().collect::<Vec<_>>().as_slice() {
                [one] => one.to_string(),
                _ => name.to_string(),
            };
            let handle = TypedHandle {
                ty,
                weights: format_ident!("{family}"),
                held,
                name,
                def,
                tensor,
            };
            dims.handles.insert(g.base.clone(), handle);
        }
        Ok(dims)
    }

    pub fn handle(&self, base: &str) -> Option<&TypedHandle> {
        self.handles.get(base)
    }

    /// `__weights`: a marker per DSL weight a typed field holds and per field of more than one,
    /// and what each field's holds (`HoldsWeight`), one concrete impl a weight.
    fn weights_module(&self) -> Option<TokenStream> {
        if self.handles.is_empty() {
            return None;
        }
        // Each DSL weight's marker, and each field's of more than one; each impl once (two
        // fields may hold one weight: a tied head and its embedding).
        let names: std::collections::BTreeSet<String> = (self.weight_markers.values().cloned())
            .chain(self.handles.values().map(|h| h.weights.to_string()))
            .collect();
        let markers = names.iter().map(|n| format_ident!("{n}"));
        let held: std::collections::BTreeSet<(String, &String)> = (self.handles.values())
            .flat_map(|h| h.held.iter().map(move |w| (h.weights.to_string(), w)))
            .collect();
        let holds = held.iter().map(|(field, w)| {
            let (field, w) = (format_ident!("{field}"), format_ident!("{w}"));
            quote!(impl ::scratchy_tensors::typed::HoldsWeight<#w> for #field {})
        });
        Some(quote! {
            /// The DSL weights the typed fields of `Weights` stand in for, as types, and what each
            /// field holds.
            pub mod __weights {
                #(pub enum #markers {})*
                #(#holds)*
            }
        })
    }

    /// Declare, beside the handles', every bound a tile output of `fuf` names that `model`
    /// states: the arena's extents (`arena_extent`) are spelled in `__dims` too, so a model has
    /// one marker per bound. A bucket's own bounds (`num_tokens`, `sk_bucket`: its rows, which
    /// [`arena_extent`] spells as types of their own) are no model's.
    pub(crate) fn declare_tile_bounds(&mut self, fuf: &crate::fuf::Fuf, model: &ModelParams) {
        fn named(dim: &crate::dim::Dim, out: &mut dyn FnMut(&str)) {
            use crate::dim::Dim;
            match dim {
                Dim::Bound(name) => out(name),
                Dim::Lit(_) => {}
                Dim::Mul(parts) | Dim::Add(parts) => parts.iter().for_each(|p| named(p, out)),
                Dim::Div(n, d) | Dim::FloorDiv(n, d) | Dim::CeilDiv(n, d) | Dim::Min(n, d) => {
                    named(n, out);
                    named(d, out);
                }
            }
        }
        let shapes = fuf.nodes.iter().flat_map(|n| n.outputs.iter().flatten());
        for dim in shapes {
            named(dim, &mut |name| {
                if model.bounds.contains_key(name) {
                    self.bounds.insert(name.to_string());
                }
            });
        }
    }

    /// `__dims`: one marker per bound the handles name, carrying `model`'s number for it. A bound
    /// the loader derived (`ModelParams::derived`) is spelled as its derivation over the bounds it
    /// reads, each a marker too, so the derivation's law is the type's: `head_dim` derived as
    /// `hidden_size / num_attention_heads` is that exact quotient, which rustc refuses where the
    /// heads do not divide the width. A derivation the bound's value is no longer (a later step
    /// restated it) is not the bound's, and its number is stated instead. Every bound the loader
    /// derived is declared, whether or not a handle names it (`vision_head_dim` as
    /// `vision_embed_dim / vision_num_heads`), so each derivation's law is a type of the model's.
    pub(crate) fn module(&self, model: &ModelParams) -> Result<TokenStream, String> {
        let dims = dim_markers(model, self.bounds.clone())?;
        let handles = (self.handles.values())
            .map(|TypedHandle { name, def, .. }| quote!(pub type #name = #def;));
        let handles = (!self.handles.is_empty()).then(|| {
            quote! {
                /// The handle each typed field of `Weights` holds, by the field's name.
                pub mod __handles {
                    use super::__dims;
                    #(#handles)*
                }
            }
        });
        let weights = self.weights_module();
        Ok(quote! {
            /// The model's dims, as types: each bound its weights' shapes name, with its number.
            pub mod __dims {
                #dims
            }
            #handles
            #weights
        })
    }
}

/// Every bound `model`'s config states, as a dim marker with its number ([`dim_markers`]): the
/// model's facts as types, for a stage that reads them before any handle names them.
pub fn all_dim_markers(model: &ModelParams) -> Result<TokenStream, String> {
    dim_markers(model, model.bounds.keys().cloned().collect())
}

/// The markers of `named` and of every bound the loader derived, each carrying `model`'s number for
/// it — the body of a `__dims` module. A bound the loader derived (`ModelParams::derived`) is
/// spelled as its derivation over the bounds it reads, each a marker too, so the derivation's law
/// is the type's: `head_dim` derived as `hidden_size / num_attention_heads` is that exact quotient,
/// which rustc refuses where the heads do not divide the width. A derivation the bound's value is no
/// longer (a later step restated it) is not the bound's, and its number is stated instead.
fn dim_markers(
    model: &ModelParams,
    mut named: std::collections::BTreeSet<String>,
) -> Result<TokenStream, String> {
    {
        named.extend(
            model
                .derived
                .keys()
                .filter(|b| model.bounds.contains_key(*b))
                .cloned(),
        );
        let mut todo: Vec<String> = named.iter().cloned().collect();
        let mut markers = std::collections::BTreeMap::new();
        let mut spelled = false;
        while let Some(b) = todo.pop() {
            let n = *model.bounds.get(&b).ok_or_else(|| {
                format!("a weight's shape names `{b}`, which the model's config does not state")
            })?;
            u32::try_from(n).map_err(|_| format!("`{b}` = {n} exceeds u32"))?;
            let derived = (model.derived.get(&b))
                .filter(|d| crate::shape::eval_closed_dim(d, &model.bounds) == Some(n));
            let num = match derived {
                Some(dim) => {
                    let mut reads = std::collections::BTreeSet::new();
                    let t = dim_tokens(dim, &mut reads)?;
                    todo.extend(reads.into_iter().filter(|r| named.insert(r.clone())));
                    spelled = true;
                    quote!(<#t as ::scratchy_tensors::typed::Dim>::Num)
                }
                None => unsigned_tokens(n),
            };
            let marker = format_ident!(
                "{}",
                scratchy_forward_compiler_frontend::typed_emit::marker(&b)
            );
            markers.insert(
                b,
                quote! {
                    pub enum #marker {}
                    impl ::scratchy_tensors::typed::Dim for #marker {
                        type Num = #num;
                    }
                },
            );
        }
        let markers = markers.into_values();
        // A derivation names its reads as `__dims::<marker>`, as a handle does: the markers live
        // in a module of that name.
        let reads = spelled.then(|| {
            quote!(
                use super::__dims;
            )
        });
        Ok(quote! {
            #reads
            #(#markers)*
        })
    }
}

/// `n` as its type-level number: a literal dim is the number itself
/// (`scratchy_tensors::typed::unsigned_path`).
pub fn unsigned_tokens(n: u64) -> TokenStream {
    (scratchy_tensors::typed::unsigned_path(n).parse()).expect("a typenum path is Rust tokens")
}

/// `dim` as a type in the model's `__dims`, each bound it names into `bounds`.
fn dim_tokens(
    dim: &crate::dim::Dim,
    bounds: &mut std::collections::BTreeSet<String>,
) -> Result<TokenStream, String> {
    dim_type(dim, &mut |name| {
        bounds.insert(name.to_string());
        let marker = bound_marker(name);
        Ok(quote!(__dims::#marker))
    })
}

/// A config bound's marker type's name.
pub fn bound_marker(name: &str) -> Ident {
    format_ident!(
        "{}",
        scratchy_forward_compiler_frontend::typed_emit::marker(name)
    )
}

/// `dim` as a type, each bound it names spelled by `bound`: a product, sum or quotient over the
/// shared `scratchy_tensors::typed` operators, in the order the dim states it.
pub fn dim_type<F: FnMut(&str) -> Result<TokenStream, String>>(
    dim: &crate::dim::Dim,
    bound: &mut F,
) -> Result<TokenStream, String> {
    use crate::dim::Dim;
    let w = quote!(::scratchy_tensors::typed);
    match dim {
        Dim::Bound(name) => bound(name),
        Dim::Lit(n) => {
            u32::try_from(*n).map_err(|_| format!("literal dim {n} exceeds u32"))?;
            Ok(unsigned_tokens(*n))
        }
        Dim::Mul(parts) | Dim::Add(parts) => {
            let op = match dim {
                Dim::Mul(_) => quote!(Mul),
                _ => quote!(Add),
            };
            let types = (parts.iter())
                .map(|p| dim_type(p, bound))
                .collect::<Result<Vec<_>, _>>()?;
            let (last, rest) = types
                .split_last()
                .ok_or_else(|| format!("an empty {op} in a shape"))?;
            Ok((rest.iter().rev()).fold(last.clone(), |acc, t| quote!(#w::#op<#t, #acc>)))
        }
        Dim::Div(n, d) => {
            let (n, d) = (dim_type(n, bound)?, dim_type(d, bound)?);
            Ok(quote!(#w::Div<#n, #d>))
        }
        Dim::FloorDiv(n, d) => {
            let (n, d) = (dim_type(n, bound)?, dim_type(d, bound)?);
            Ok(quote!(#w::FloorDiv<#n, #d>))
        }
        Dim::CeilDiv(n, d) => {
            let (n, d) = (dim_type(n, bound)?, dim_type(d, bound)?);
            Ok(quote!(#w::CeilDiv<#n, #d>))
        }
        Dim::Min(a, b) => {
            let (a, b) = (dim_type(a, bound)?, dim_type(b, bound)?);
            Ok(quote!(#w::Min<#a, #b>))
        }
    }
}
