// SPDX-License-Identifier: Apache-2.0
//! A model's forward on Metal: its carrier's typed body ([`forward_parts`]) spliced into the
//! model's module over [`scratchy_target_metal::run`]'s ops, every dim the model's constant.
//!
//! [`forward_parts`]: scratchy_forward_compiler_macro::forward_parts

use std::collections::BTreeMap;
use std::str::FromStr;

use proc_macro2::{TokenStream, TokenTree};
use quote::quote;
use scratchy_forward_compiler_frontend::dim::DERIVED_DIMS;
use scratchy_forward_compiler_frontend::typed_emit::marker;
use scratchy_forward_compiler_frontend::classified::LocalId;
use scratchy_forward_compiler_macro::forward_parts::{self, Shaped};
use scratchy_forward_compiler_macro::place::{Lands, place};
use scratchy_forward_compiler_macro::shape::eval_closed_dim;
use scratchy_forward_compiler_macro::target::ModelCx;

/// The ops [`scratchy_target_metal::run::ops`] runs, each with where it leaves its result: a
/// carrier whose body calls only these has a forward on Metal.
const OPS: &[(&str, Lands)] = &[
    ("embed", Lands::Fresh),
    // Its norm of a residual sum may land over the sum's addend; of a GEMM, waits with it.
    ("rmsnorm", Lands::Keeps(0)),
    // Run when its reader runs it, reading its input then.
    ("gemm", Lands::Lazy(0)),
    ("silu", Lands::View(0)),
    // A gated MLP: its `silu(gate)` and `up` GEMMs run in its own kernel.
    ("mul", Lands::Fuses),
    ("add", Lands::Sum { delta: 0, onto: 1 }),
    ("rope_append", Lands::Views),
    ("attention", Lands::Fresh),
    ("capture_hidden", Lands::View(0)),
    ("split_heads", Lands::View(0)),
    ("merge_heads", Lands::View(0)),
];

/// Where Metal's op `op` leaves its result.
fn lands(op: &str) -> Lands {
    match OPS.iter().find(|(o, _)| *o == op) {
        Some((_, l)) => *l,
        None => panic!("forward: `{op}` is no op Metal runs"),
    }
}

fn tokens(s: &str) -> TokenStream {
    TokenStream::from_str(s).unwrap_or_else(|e| panic!("forward: `{s}`: {e}"))
}

/// The fields of the model's `Weights` struct (`pub <field>:`).
fn struct_fields(weights: &TokenStream) -> Vec<String> {
    fn walk(ts: TokenStream, out: &mut Vec<String>) {
        let tts: Vec<TokenTree> = ts.into_iter().collect();
        for (i, tt) in tts.iter().enumerate() {
            match tt {
                TokenTree::Ident(id) if id == "struct" => {
                    if let (Some(TokenTree::Ident(name)), Some(TokenTree::Group(body))) =
                        (tts.get(i + 1), tts.get(i + 2))
                        && name == "Weights"
                    {
                        let body: Vec<TokenTree> = body.stream().into_iter().collect();
                        for w in body.windows(3) {
                            if let [
                                TokenTree::Ident(p),
                                TokenTree::Ident(f),
                                TokenTree::Punct(c),
                            ] = w
                                && p == "pub"
                                && c.as_char() == ':'
                            {
                                out.push(f.to_string());
                            }
                        }
                    }
                }
                TokenTree::Group(g) => walk(g.stream(), out),
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    walk(weights.clone(), &mut out);
    out
}

/// The model's `genfwd` module, when Metal runs every op its carrier calls; `weights` is the
/// model's `Weights` struct, whose tensors its forward reads, and `caps` its KV cap rungs.
pub(crate) fn module(
    cx: &ModelCx<'_>,
    weights: &TokenStream,
    caps: &[scratchy_target_metal::tape::ids::MaxBlocksPerSeq],
) -> TokenStream {
    let none = quote! {
        #[cfg(scratchy_target = "metal")]
        impl ::scratchy_target_metal::run::Forward for Weights {}
    };
    let Some(parts) = forward_parts::of(cx.arch) else {
        return none;
    };
    let calls = parts.body.split("ops::").skip(1).map(|s| {
        s.split('(')
            .next()
            .unwrap_or_default()
            .split("::<")
            .next()
            .unwrap_or_default()
    });
    let Some(attention) = cx.facts.attention() else {
        return none;
    };
    // The ops' kernels: bf16 activations, the int8 KV store.
    let covered = cx.facts.act_dtype() == scratchy_tensors::ActDtype::Bf16
        && scratchy_target_metal::MetalKvCodec::of(cx.facts.kv_codec()).is_int8();
    if !covered || calls.clone().any(|c| OPS.iter().all(|(o, _)| *o != c)) || parts.result.is_none() || parts.head.is_none() {
        return none;
    }
    // Every bound the model states, and every derived dim its rules reach.
    let mut bounds: BTreeMap<String, u64> = cx.model.bounds.clone();
    for d in DERIVED_DIMS.iter() {
        if !bounds.contains_key(d.name)
            && let Some(v) = d.rule.eval(&bounds)
        {
            bounds.insert(d.name.to_string(), v);
        }
    }
    // Each value's slot: its elements per row, at one row.
    let row = {
        let mut b = bounds.clone();
        b.insert("num_tokens".to_string(), 1);
        b
    };
    let width = |s: Shaped| {
        let dims = match s {
            Shaped::Local(id) => cx.inferred.locals.get(&LocalId(id)),
            Shaped::Nested(id, n) => cx.inferred.nested.get(&(LocalId(id), n)),
        }?;
        dims.iter().try_fold(1u64, |a, d| Some(a * eval_closed_dim(d, &row)?))
    };
    let placed = place(parts.flow, width, lands);
    let slots = placed.slots.iter();
    let slot_of = placed.calls.iter().map(|c| match c {
        Some(s) => {
            let s = *s as u32;
            quote! { Some(#s) }
        }
        None => quote! { None },
    });
    let hidden = match placed.hidden {
        Some((call, width)) => quote! { Some((#call, #width)) },
        None => quote! { None },
    };
    let aliased: Vec<&str> = parts.aliases.iter().map(|(n, _)| *n).collect();
    let dims: TokenStream = (bounds.iter())
        .filter(|(name, _)| !aliased.contains(&name.as_str()))
        .filter_map(|(name, v)| Some((marker(name), u32::try_from(*v).ok()?)))
        .filter(|(m, _)| syn::parse_str::<syn::Ident>(m).is_ok())
        .map(|(m, v)| {
            let m = tokens(&m);
            quote! {
                pub enum #m {}
                impl Dim for #m {
                    const N: u32 = #v;
                }
            }
        })
        .collect();
    let aliases: TokenStream = (parts.aliases.iter())
        .map(|(name, ty)| tokens(&format!("pub type {} = {ty};", marker(name))))
        .collect();
    let sets: TokenStream = (parts.sets.iter())
        .map(|s| {
            let m = tokens(&marker(s));
            let layers: Vec<u32> = (cx.model.layer_sets.get(*s))
                .map(|set| set.members().iter().map(|&l| l as u32).collect())
                .unwrap_or_default();
            quote! {
                pub enum #m {}
                impl LayerSet for #m {
                    const LAYERS: &'static [u32] = &[#(#layers),*];
                }
            }
        })
        .collect();
    // Each weight field's slots in the address table: one per layer when the body reads it at a
    // layer, else one.
    let layers = bounds.get("num_hidden_layers").copied().unwrap_or(1) as u32;
    let fields = struct_fields(weights);
    let mut slot = 0u32;
    let (mut decls, mut inits, mut pushes) = (Vec::new(), Vec::new(), Vec::new());
    // Each tensor the forward reads: its field, and the member holding its bytes.
    let mut tensors: Vec<(String, TokenStream)> = Vec::new();
    // Each weight a GEMM reads, once a layer: its bytes.
    let mut gemm_bytes: Vec<TokenStream> = Vec::new();
    for (field, ty) in parts.weights {
        let (f, t) = (tokens(field), tokens(ty));
        decls.push(quote! { pub #f: Decl<#t> });
        inits.push(quote! { #f: Decl::slot(#slot) });
        let n = if parts.layered.contains(field) {
            layers
        } else {
            1
        };
        if parts.gemms.contains(field) {
            gemm_bytes.push(match u64::from(n) {
                1 => quote! { <#t as Bytes>::BYTES },
                n => quote! { <#t as Bytes>::BYTES * #n },
            });
        }
        slot += n;
        let member = tokens(if ty.starts_with("W1") {
            "weight"
        } else {
            "codes"
        });
        // The tensor it is: its own field, or its part of a field packing it with another
        // (`<a>__fused__<b>`: `a` first, `b` after `a`'s bytes).
        let (held, after) = match fields.iter().find(|h| h == field) {
            Some(h) => (h.clone(), None),
            None => {
                let packed = (fields.iter())
                    .find(|h| h.split("__fused__").any(|p| p == *field))
                    .unwrap_or_else(|| {
                        panic!("forward: weight `{field}` is no field of `Weights`")
                    });
                let first = packed.split("__fused__").next().unwrap_or_default();
                let before = (parts.weights.iter())
                    .find(|(f, _)| *f == first)
                    .map(|(_, t)| *t)
                    .filter(|_| first != *field);
                (packed.clone(), before)
            }
        };
        let tensor = match tensors.iter().position(|(h, _)| *h == held) {
            Some(t) => {
                assert_eq!(
                    tensors[t].1.to_string(),
                    member.to_string(),
                    "forward: `{held}`'s parts are one tensor's"
                );
                t
            }
            None => {
                tensors.push((held.clone(), member));
                tensors.len() - 1
            }
        } as u32;
        let offset = match after {
            Some(t) => {
                let t = tokens(t);
                quote! { + <#t as Bytes>::BYTES }
            }
            None => quote! {},
        };
        pushes.push(quote! {
            for l in 0..#n {
                a.push(at(#tensor, l) #offset);
            }
        });
    }
    let gemm_sum = match gemm_bytes.is_empty() {
        true => quote! { 0 },
        false => quote! { #(#gemm_bytes)+* },
    };
    let body = tokens(parts.body);
    let result = tokens(parts.result.unwrap_or_default());
    let head = tokens(parts.head.unwrap_or_default());
    let scale = attention.scale().get();
    let page = attention.base().page().get();
    // A step at each bucket's rows.
    let buckets: Vec<u32> = (cx.workloads.num_tokens_points().into_iter())
        .filter_map(|m| u32::try_from(m).ok())
        .collect();
    let steps = (buckets.iter())
        .map(|m| {
            quote! {
                StepRow::of::<Consts, Rows<#m>>(Plays {
                    step: step::<Rows<#m>>,
                    head: head_step::<Rows<#m>>,
                })
            }
        });
    let tensor_arms = tensors.iter().enumerate().map(|(t, (held, member))| {
        let (t, held) = (t as u32, tokens(held));
        quote! { #t => tensor_addr(w.#held(l).#member), }
    });
    let caps = caps.iter().map(|c| c.get());
    quote! {
        /// The model's forward on Metal: its carrier's program over `run`'s ops.
        #[cfg(scratchy_target = "metal")]
        pub mod genfwd {
            use ::scratchy_target_metal::run::*;
            #dims
            #aliases
            #sets
            /// The model's scalars.
            pub enum Consts {}
            impl Model for Consts {
                const FACTS: ModelFacts =
                    <super::Weights as ::scratchy_forward_compiler::CanonicalParams>::FACTS;
                const SCALE: f32 = #scale;
                const PAGE: u32 = #page;
                const SLOTS: &'static [u64] = &[#(#slots),*];
                const CALLS: &'static [Option<u32>] = &[#(#slot_of),*];
                const HIDDEN: Option<(u32, u64)> = #hidden;
            }
            /// The weights the forward reads, each at its slots in [`addresses`]'.
            pub struct Weights {
                #(#decls,)*
            }
            pub const WEIGHTS: Weights = Weights {
                #(#inits,)*
            };
            /// The address of every slot, in order: tensor `t`'s layer `l` at `at(t, l)`.
            pub fn place(at: impl Fn(u32, u32) -> u64) -> ::std::vec::Vec<u64> {
                let mut a = ::std::vec::Vec::new();
                #(#pushes)*
                a
            }
            /// The address of every tensor the forward reads, in slot order.
            pub fn addresses(w: &super::Weights) -> ::std::vec::Vec<u64> {
                place(|t, l| match t {
                    #(#tensor_arms)*
                    _ => unreachable!("tensor {t} is no field the forward reads"),
                })
            }
            /// The forward's name: what its bake is registered by.
            pub const MODEL: &str = module_path!();
            /// The weight bytes a step reads: each weight a GEMM reads, once a layer.
            pub const WEIGHT_BYTES: ::scratchy_target_metal::tape::step::WeightBytes =
                ::scratchy_target_metal::tape::step::WeightBytes {
                    fixed: #gemm_sum,
                    per_row: 0,
                };
            /// The KV cap rungs a step runs at.
            pub const CAPS: &[::scratchy_target_metal::tape::ids::MaxBlocksPerSeq] =
                &[#(::scratchy_target_metal::tape::ids::MaxBlocksPerSeq(#caps)),*];
            /// The forward at `T` rows on `tr`, its logits landed at `logits`: its dispatches and
            /// fences.
            fn run<T: Dim, S: Sink>(tr: Run<'_, Consts, S>, logits: u64) -> (u32, u32) {
                let rows = tr.rows();
                let out = forward::<T, S>(&rows, &WEIGHTS, tr.inputs());
                tr.land(out, logits);
                tr.counts()
            }
            /// The forward's head at `T` rows on `tr`, over the final hidden states the step
            /// holds, its logits landed at `logits`: its dispatches and fences.
            fn run_head<T: Dim, S: Sink>(tr: Run<'_, Consts, S>, logits: u64) -> (u32, u32) {
                let rows = tr.rows();
                let out = head::<T, S>(&rows, &WEIGHTS);
                tr.land(out, logits);
                tr.counts()
            }
            /// One step of a bucket of `T` rows: the forward, its logits landed at `logits`.
            pub fn step<T: Dim>(parts: RunParts<'_>, logits: u64) -> (u32, u32) {
                run::<T, _>(Run::new(parts), logits)
            }
            /// One step of a bucket of `T` rows over final hidden states its caller hands in: the
            /// forward's head, its logits landed at `logits`.
            pub fn head_step<T: Dim>(parts: RunParts<'_>, logits: u64) -> (u32, u32) {
                run_head::<T, _>(Run::new(parts), logits)
            }
            /// Each bucket's step: its rows, its plays, and the bytes of its arena and hidden rows.
            pub const STEPS: &[StepRow] = &[#(#steps),*];
            /// Key every pipeline a step launches — at each bucket, KV cap rung and step a run
            /// on `keys`' device presents — in `keys`.
            pub fn bake(keys: &Keys) {
                let weights = place(Keys::weight);
                for &cap in CAPS {
                    #(
                        run::<Rows<#buckets>, _>(
                            Run::baking(keys, &weights, Step::baking(#buckets, cap.get())),
                            Keys::LOGITS,
                        );
                        run_head::<Rows<#buckets>, _>(
                            Run::baking(keys, &weights, Step::baking(#buckets, cap.get())),
                            Keys::LOGITS,
                        );
                    )*
                }
            }
            /// The forward at `T` rows.
            pub fn forward<T: Dim, S: Sink>(
                tr: &OnRows<'_, '_, Consts, S, T>,
                w: &Weights,
                inputs: Inputs<T>,
            ) -> Act<T, VocabSize, Gemm<impl Form>> {
                #body
                #result
            }
            /// The forward's head at `T` rows, over the final hidden states the step holds.
            pub fn head<T: Dim, S: Sink>(
                tr: &OnRows<'_, '_, Consts, S, T>,
                w: &Weights,
            ) -> Act<T, VocabSize, Gemm<impl Form>> {
                #head
                #result
            }
        }

        #[cfg(scratchy_target = "metal")]
        impl ::scratchy_target_metal::run::Forward for Weights {
            const RUNGS: Option<::scratchy_target_metal::run::ForwardRungs> =
                Some(::scratchy_target_metal::run::ForwardRungs {
                    model: genfwd::MODEL,
                    steps: genfwd::STEPS,
                    caps: genfwd::CAPS,
                    weights: genfwd::WEIGHT_BYTES,
                });

            fn binds(&self, rope: &RopeTables) -> Option<::scratchy_target_metal::run::Binds> {
                Some(::scratchy_target_metal::run::Binds {
                    addrs: genfwd::addresses(self),
                    rope: ::scratchy_target_metal::run::tensor_addr(rope.rotary.cos_sin_cache),
                })
            }
        }
    }
}
