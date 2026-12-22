// SPDX-License-Identifier: Apache-2.0
//! `state!`: a state's type.
//!
//! ```text
//! state! {
//!     Kv: Rows {
//!         layers: num_hidden_layers,
//!         parts: {
//!             keys: [num_key_value_heads, head_dim],
//!             values: [num_key_value_heads, head_dim],
//!         },
//!         storage: Narrowest,
//!         retention: All,
//!         rollback: Truncate,
//!     }
//! }
//! ```
//!
//! - **Kind:** `Rows`, a state a step appends rows to, or `Fixed`, one value per sequence.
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
//!   of its parts' shapes (one row's for `Rows`, the whole value's for `Fixed`), which the pool
//!   is sized from. Each part's shape is also a const named after the part.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{Error, Expr, Ident, Result, Token, braced, bracketed};

struct Decl {
    name: Ident,
    kind: Ident,
    layers: Expr,
    parts: Vec<(Ident, Vec<Expr>)>,
    storage: Ident,
    /// `All`, or `Last(<rows>)`. A `Fixed` state states none.
    retention: Option<Counted>,
    /// `Truncate`, or `Checkpoints(<count>)`.
    rollback: Counted,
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
                        let part: Ident = inner.parse()?;
                        inner.parse::<Token![:]>()?;
                        let shape;
                        bracketed!(shape in inner);
                        let dims = Punctuated::<Expr, Token![,]>::parse_terminated(&shape)?;
                        if dims.is_empty() {
                            return Err(Error::new(part.span(), format!("`{part}` has no shape")));
                        }
                        found.push((part, dims.into_iter().collect()));
                        if !inner.is_empty() {
                            inner.parse::<Token![,]>()?;
                        }
                    }
                    parts = Some(found);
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
                            "`{key}` is not part of a state: layers, parts, storage, retention, rollback"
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

    let (mut named, mut table) = (Vec::new(), Vec::new());
    for (part, shape) in &decl.parts {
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
        table.push(quote!(::scratchy_inference::state::Part { shape: &Self::#ident }));
    }

    let facts = format_ident!("{name}Facts");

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
    let doc = format!(
        "The state `{name}`, at the facts `F` it is woven with. One kind of state: every forward \
         that takes one takes this type."
    );
    Ok(quote! {
        #[doc = #facts_doc]
        pub trait #facts {
            #(#fact_consts)*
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
        }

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
