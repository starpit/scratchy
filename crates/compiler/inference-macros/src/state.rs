// SPDX-License-Identifier: Apache-2.0
//! `state!`: a state's type.
//!
//! ```text
//! state! {
//!     Kv: Rows {
//!         layers: num_hidden_layers,
//!         parts: {
//!             keys: [num_key_value_heads, head_dim] {
//!                 codes: [num_key_value_heads, head_dim] of i8,
//!                 scales: [num_key_value_heads] of f32,
//!                 scratch staged: [num_key_value_heads, head_dim] of act,
//!             },
//!             values: [num_key_value_heads, head_dim] { … },
//!         },
//!         storage: Narrowest,
//!         retention: All,
//!         rollback: Truncate,
//!     }
//! }
//! ```
//!
//! - **Kind:** `Rows`, a state a step appends rows to, or `Fixed`, one value per sequence.
//! - **Parts:** each part's shape (one row's for `Rows`), then the buffers it is held in, each
//!   with its shape and element. A buffer is kept from one step to the next, each layer its
//!   own. A `scratch` one holds the part within one layer of one step: that layer's kernels
//!   write and read it, and the next layer is free to take its place, so coloring places it
//!   with the forward's values. An element is `i8`, `u32`, `f32`, `f16`, `bf16`, or a name the
//!   state is woven with, such as `act`, the checkpoint's own.
//! - **Paging** of a `Rows` state, `paging: { page: <rows>, chunk: <pages>, sequence: <pages> }`:
//!   its rows are held a page at a time, the pages a chunk at a time, and a sequence holds at
//!   most `sequence` pages. Each is a const of the state (`PAGE`, `CHUNK`, `SEQUENCE`), which the
//!   kernels that address its buffers compile in.
//! - **Retention** of a `Rows` state: `All`, or `Last(<rows>)` for a windowed one. A `Fixed`
//!   state states none.
//! - **Rollback:** `Truncate`, or `Checkpoints(<count>)`, the checkpoints a sequence keeps of a
//!   value it cannot truncate.
//!
//! One invocation per KIND of state, not per arch: every forward that takes a KV cache takes
//! the one `Kv`.
//!
//! It emits what an inference weaves in, independent of any arch:
//! - `KvFacts`, a trait with one const per bare name the declaration is written in
//!   (`NUM_HIDDEN_LAYERS`, `NUM_KEY_VALUE_HEADS`, `HEAD_DIM`). The type that weaves the state
//!   into an inference supplies them, from the checkpoint, the quant and the workload;
//! - `Kv<F: KvFacts>`, implementing `scratchy_inference::state::State`: its kind, storage,
//!   retention and rollback as the vocabulary types of that module, its layers, and the table
//!   of its parts' shapes (one row's for `Rows`, the whole value's for `Fixed`) and buffers,
//!   which the pool is sized from. Each part's shape is also a const named after the part;
//! - one type per buffer, `KvKeysCodes<F>`, implementing `scratchy_inference::state::Stored`: its
//!   element and its shape. A kernel that binds a state's buffer names this type, so a state
//!   that has no such buffer does not compile there.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{Error, Expr, Ident, Result, Token, braced, bracketed};

use crate::checkpoint::type_name;

struct Decl {
    name: Ident,
    kind: Ident,
    layers: Expr,
    parts: Vec<PartDecl>,
    /// `page`, `chunk` and `sequence`, each with its extent, where the state states its paging.
    paging: Vec<(Ident, Expr)>,
    storage: Ident,
    /// `All`, or `Last(<rows>)`. A `Fixed` state states none.
    retention: Option<Counted>,
    /// `Truncate`, or `Checkpoints(<count>)`.
    rollback: Counted,
}

/// One part: its shape, and the buffers it is held in.
struct PartDecl {
    name: Ident,
    shape: Vec<Expr>,
    stores: Vec<StoreDecl>,
}

/// One buffer of a part: `[scratch] name: [shape] of elem`.
struct StoreDecl {
    name: Ident,
    scratch: bool,
    shape: Vec<Expr>,
    elem: Ident,
}

fn parse_shape(input: ParseStream, of: &Ident) -> Result<Vec<Expr>> {
    let shape;
    bracketed!(shape in input);
    let dims = Punctuated::<Expr, Token![,]>::parse_terminated(&shape)?;
    match dims.is_empty() {
        true => Err(Error::new(of.span(), format!("`{of}` has no shape"))),
        false => Ok(dims.into_iter().collect()),
    }
}

impl Parse for StoreDecl {
    fn parse(input: ParseStream) -> Result<Self> {
        let first: Ident = input.parse()?;
        let (name, scratch) = match first == "scratch" && input.peek(Ident) {
            true => (input.parse()?, true),
            false => (first, false),
        };
        input.parse::<Token![:]>()?;
        let shape = parse_shape(input, &name)?;
        let of: Ident = input.parse()?;
        if of != "of" {
            return Err(Error::new(of.span(), "a buffer is `[shape] of <element>`"));
        }
        Ok(Self {
            name,
            scratch,
            shape,
            elem: input.parse()?,
        })
    }
}

/// A vocabulary word, with the count it takes: `All`, `Last(sliding_window)`.
struct Counted {
    word: Ident,
    count: Option<Expr>,
}

impl Parse for Counted {
    fn parse(input: ParseStream) -> Result<Self> {
        let word: Ident = input.parse()?;
        let count = match input.peek(syn::token::Paren) {
            true => {
                let inner;
                syn::parenthesized!(inner in input);
                Some(inner.parse()?)
            }
            false => None,
        };
        Ok(Self { word, count })
    }
}

impl Parse for Decl {
    fn parse(input: ParseStream) -> Result<Self> {
        let name: Ident = input.parse()?;
        input.parse::<Token![:]>()?;
        let kind: Ident = input.parse()?;
        let body;
        braced!(body in input);

        let (mut layers, mut parts, mut storage, mut retention, mut rollback) =
            (None, None, None, None, None);
        let mut paging: Option<Vec<(Ident, Expr)>> = None;
        while !body.is_empty() {
            let key: Ident = body.parse()?;
            body.parse::<Token![:]>()?;
            let twice = |set: bool| match set {
                true => Err(Error::new(key.span(), format!("`{key}` is stated twice"))),
                false => Ok(()),
            };
            match key.to_string().as_str() {
                "layers" => {
                    twice(layers.is_some())?;
                    layers = Some(body.parse()?);
                }
                "parts" => {
                    twice(parts.is_some())?;
                    let inner;
                    braced!(inner in body);
                    let mut found = Vec::new();
                    while !inner.is_empty() {
                        let name: Ident = inner.parse()?;
                        inner.parse::<Token![:]>()?;
                        let shape = parse_shape(&inner, &name)?;
                        let mut stores = Vec::new();
                        if inner.peek(syn::token::Brace) {
                            let held;
                            braced!(held in inner);
                            stores = Punctuated::<StoreDecl, Token![,]>::parse_terminated(&held)?
                                .into_iter()
                                .collect();
                        }
                        found.push(PartDecl {
                            name,
                            shape,
                            stores,
                        });
                        if !inner.is_empty() {
                            inner.parse::<Token![,]>()?;
                        }
                    }
                    parts = Some(found);
                }
                "paging" => {
                    twice(paging.is_some())?;
                    let inner;
                    braced!(inner in body);
                    let mut found: Vec<(Ident, Expr)> = Vec::new();
                    while !inner.is_empty() {
                        let unit: Ident = inner.parse()?;
                        inner.parse::<Token![:]>()?;
                        let known =
                            ["page", "chunk", "sequence"].contains(&unit.to_string().as_str());
                        if !known || found.iter().any(|(seen, _)| *seen == unit) {
                            return Err(Error::new(
                                unit.span(),
                                "a paging states `page`, `chunk` and `sequence`, each once",
                            ));
                        }
                        found.push((unit, inner.parse()?));
                        if !inner.is_empty() {
                            inner.parse::<Token![,]>()?;
                        }
                    }
                    if found.len() != 3 || kind != "Rows" {
                        return Err(Error::new(
                            key.span(),
                            "a `Rows` state's paging states `page`, `chunk` and `sequence`",
                        ));
                    }
                    paging = Some(found);
                }
                "storage" => {
                    twice(storage.is_some())?;
                    storage = Some(body.parse()?);
                }
                "retention" => {
                    twice(retention.is_some())?;
                    retention = Some(body.parse()?);
                }
                "rollback" => {
                    twice(rollback.is_some())?;
                    rollback = Some(body.parse()?);
                }
                _ => {
                    return Err(Error::new(
                        key.span(),
                        format!(
                            "`{key}` is not part of a state: layers, parts, paging, storage, retention, rollback"
                        ),
                    ));
                }
            }
            if !body.is_empty() {
                body.parse::<Token![,]>()?;
            }
        }
        let need = |what: &str| Error::new(name.span(), format!("`{name}` states no `{what}`"));
        let parts = parts.ok_or_else(|| need("parts"))?;
        if parts.is_empty() {
            return Err(need("parts"));
        }
        Ok(Self {
            layers: layers.ok_or_else(|| need("layers"))?,
            parts,
            paging: paging.unwrap_or_default(),
            storage: storage.ok_or_else(|| need("storage"))?,
            retention,
            rollback: rollback.ok_or_else(|| need("rollback"))?,
            name,
            kind,
        })
    }
}

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    let decl: Decl = syn::parse2(input)?;
    let Decl {
        name,
        kind,
        storage,
        ..
    } = &decl;
    // The names the declaration is written in: what the state reads of whatever it is woven
    // with.
    let mut reads: Vec<Ident> = Vec::new();
    let layers = of_facts(&decl.layers, &mut reads)?;

    let facts = format_ident!("{name}Facts");
    let mut paged = Vec::new();
    for (unit, extent) in &decl.paging {
        let ident = format_ident!("{}", unit.to_string().to_uppercase(), span = unit.span());
        let extent = of_facts(extent, &mut reads)?;
        let doc = match unit.to_string().as_str() {
            "page" => "The rows of one page.",
            "chunk" => "The pages of one chunk.",
            _ => "The most pages a sequence holds.",
        };
        paged.push(quote! {
            #[doc = #doc]
            pub const #ident: ::scratchy_inference::Extent = ::scratchy_inference::Extent::new(#extent);
        });
    }
    // The elements the declaration names that the state is woven with.
    let mut elems: Vec<Ident> = Vec::new();
    let (mut named, mut table, mut stored) = (Vec::new(), Vec::new(), Vec::new());
    for (
        part_at,
        PartDecl {
            name: part,
            shape,
            stores,
        },
    ) in decl.parts.iter().enumerate()
    {
        let ident = format_ident!("{}", part.to_string().to_uppercase(), span = part.span());
        let dims = (shape.iter())
            .map(|dim| of_facts(dim, &mut reads))
            .collect::<Result<Vec<_>>>()?;
        let rank = dims.len();
        let doc = format!("Part `{part}`'s shape.");
        named.push(quote! {
            #[doc = #doc]
            pub const #ident: [::scratchy_inference::Extent; #rank] =
                [#(::scratchy_inference::Extent::new(#dims)),*];
        });
        let (mut kept, mut scratch) = (Vec::new(), Vec::new());
        for store in stores {
            let ty = Ident::new(
                &format!(
                    "{name}{}{}",
                    type_name(&part.to_string()),
                    type_name(&store.name.to_string())
                ),
                store.name.span(),
            );
            let dims = (store.shape.iter())
                .map(|dim| of_facts(dim, &mut reads))
                .collect::<Result<Vec<_>>>()?;
            let elem = match store.elem.to_string().as_str() {
                "i8" | "u32" | "f32" | "f16" | "bf16" => crate::kernel::elem_type(&store.elem)?,
                woven => {
                    let fact = Ident::new(&type_name(woven), store.elem.span());
                    if !elems.contains(&fact) {
                        elems.push(fact.clone());
                    }
                    quote!(F::#fact)
                }
            };
            let life_doc = match store.scratch {
                true => "held within one layer of one step",
                false => "kept from one step to the next",
            };
            let (life, store_at) = match store.scratch {
                true => (quote!(Scratch), scratch.len()),
                false => (quote!(Kept), kept.len()),
            };
            let doc = format!("`{name}`'s `{part}.{}`: {life_doc}.", store.name);
            stored.push(quote! {
                #[doc = #doc]
                pub struct #ty<F>(::core::marker::PhantomData<F>);
                impl<F: #facts> ::scratchy_inference::state::Stored for #ty<F> {
                    type Elem = #elem;
                    const STORE: ::scratchy_inference::state::Store =
                        ::scratchy_inference::state::Store {
                            shape: &[#(::scratchy_inference::Extent::new(#dims)),*],
                            elem: ::scratchy_inference::state::Bytes::of::<#elem>(),
                        };
                    const AT: ::scratchy_inference::state::At = ::scratchy_inference::state::At {
                        part: #part_at,
                        life: ::scratchy_inference::state::Life::#life,
                        store: #store_at,
                    };
                }
            });
            let entry = quote!(<#ty<F> as ::scratchy_inference::state::Stored>::STORE);
            match store.scratch {
                true => scratch.push(entry),
                false => kept.push(entry),
            }
        }
        table.push(quote!(::scratchy_inference::state::Part {
            shape: &Self::#ident,
            kept: &[#(#kept),*],
            scratch: &[#(#scratch),*],
        }));
    }

    // The words that take a count each get a type that states it, from the facts.
    let mut counts = Vec::new();
    let retention = match (kind.to_string().as_str(), &decl.retention) {
        ("Fixed", None) => quote!(::scratchy_inference::state::Whole),
        ("Fixed", Some(stated)) => {
            return Err(Error::new(
                stated.word.span(),
                "a `Fixed` state keeps its one value: it states no `retention`",
            ));
        }
        (_, None) => {
            return Err(Error::new(
                name.span(),
                format!("`{name}` states no `retention`"),
            ));
        }
        (_, Some(Counted { word, count: None })) => quote!(::scratchy_inference::state::#word),
        (
            _,
            Some(Counted {
                word,
                count: Some(rows),
            }),
        ) => {
            let window = format_ident!("{name}Window");
            let rows = of_facts(rows, &mut reads)?;
            let doc = format!("The rows `{name}` keeps.");
            counts.push(quote! {
                #[doc = #doc]
                pub struct #window<F>(::core::marker::PhantomData<F>);
                impl<F: #facts> ::scratchy_inference::state::Window for #window<F> {
                    const ROWS: ::scratchy_inference::Extent = ::scratchy_inference::Extent::new(#rows);
                }
            });
            quote!(::scratchy_inference::state::#word<#window<F>>)
        }
    };
    let rollback = match &decl.rollback {
        Counted { word, count: None } => quote!(::scratchy_inference::state::#word),
        Counted {
            word,
            count: Some(count),
        } => {
            let kept = format_ident!("{name}Checkpoints");
            let count = of_facts(count, &mut reads)?;
            let doc = format!("The checkpoints `{name}` keeps for each sequence.");
            counts.push(quote! {
                #[doc = #doc]
                pub struct #kept<F>(::core::marker::PhantomData<F>);
                impl<F: #facts> ::scratchy_inference::state::Count for #kept<F> {
                    const COUNT: u64 = #count;
                }
            });
            quote!(::scratchy_inference::state::#word<#kept<F>>)
        }
    };
    let facts_doc = format!(
        "What the state `{name}` reads: one const per name its declaration is written in. A \
         state is woven into an inference by a type that supplies these, from the checkpoint, \
         the quant and the workload it runs at."
    );
    let fact_consts = reads.iter().map(|fact| {
        let doc = format!("`{}`.", fact.to_string().to_lowercase());
        quote!(#[doc = #doc] const #fact: u64;)
    });
    let fact_elems = elems.iter().map(|elem| {
        let doc = format!("The element `{}`.", elem.to_string().to_lowercase());
        quote!(#[doc = #doc] type #elem;)
    });
    let doc = format!(
        "The state `{name}`, at the facts `F` it is woven with. One kind of state: every forward \
         that takes one takes this type."
    );
    Ok(quote! {
        #[doc = #facts_doc]
        pub trait #facts {
            #(#fact_consts)*
            #(#fact_elems)*
        }

        #[doc = #doc]
        pub struct #name<F>(::core::marker::PhantomData<F>);

        impl<F: #facts> ::scratchy_inference::state::State for #name<F> {
            type Kind = ::scratchy_inference::state::#kind;
            type Storage = ::scratchy_inference::state::#storage;
            type Retention = #retention;
            type Rollback = #rollback;
            const LAYERS: ::scratchy_inference::Layers = ::scratchy_inference::Layers::new(#layers);
            const PARTS: &'static [::scratchy_inference::state::Part] = &[#(#table),*];
        }

        impl<F: #facts> #name<F> {
            #(#named)*
            #(#paged)*
        }

        #(#stored)*

        #(#counts)*
    })
}

/// An expression of the state's facts: a bare name is `F::NAME`, recorded in `reads`; integer
/// literals, `+ - * /` and parentheses pass through.
fn of_facts(e: &Expr, reads: &mut Vec<Ident>) -> Result<TokenStream> {
    match e {
        Expr::Path(p) if p.qself.is_none() && p.path.get_ident().is_some() => {
            let name = &p.path.segments[0].ident;
            let fact = Ident::new(&name.to_string().to_uppercase(), name.span());
            if !reads.contains(&fact) {
                reads.push(fact.clone());
            }
            Ok(quote!(F::#fact))
        }
        Expr::Lit(lit) if matches!(lit.lit, syn::Lit::Int(_)) => Ok(quote!(#lit)),
        Expr::Paren(inner) => {
            let inner = of_facts(&inner.expr, reads)?;
            Ok(quote!((#inner)))
        }
        Expr::Binary(b)
            if matches!(
                b.op,
                syn::BinOp::Add(_) | syn::BinOp::Sub(_) | syn::BinOp::Mul(_) | syn::BinOp::Div(_)
            ) =>
        {
            let (lhs, rhs) = (of_facts(&b.left, reads)?, of_facts(&b.right, reads)?);
            let op = &b.op;
            Ok(quote!(#lhs #op #rhs))
        }
        other => Err(Error::new_spanned(
            other,
            "a state's extent is a name, an integer, or `+ - * /` over them",
        )),
    }
}
