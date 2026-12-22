// SPDX-License-Identifier: Apache-2.0
//! `state!`: what a forward takes beside its weights. A kind is declared once, by its parts'
//! shapes; each target then states the buffers it holds that kind in.
//!
//! ```text
//! state! {
//!     Kv: Rows {
//!         layers: num_hidden_layers,
//!         elem: act,
//!         parts: {
//!             keys: [num_key_value_heads, head_dim],
//!             values: [num_key_value_heads, head_dim],
//!         },
//!         paging: { page: page_rows, sequence: sequence_pages },
//!         storage: Narrowest,
//!         retention: All,
//!         rollback: Truncate,
//!     }
//! }
//! state! { Positions: Step { parts: { at: [tokens] } } }
//! ```
//!
//! - **Kind:** `Rows`, a state a step appends rows to; `Fixed`, a state of one value per
//!   sequence; or `Step`, a value the host writes each step (the step's tokens, where a state's
//!   rows are written). A `Step` states its parts and nothing else.
//! - **Parts:** each part's shape: one row's for `Rows`, the whole value's otherwise.
//! - **Elem:** the name of the element its values have before a storage narrows them. The state
//!   is woven with it (`act`: `KvFacts::Act`), and a target's buffers may be `of` it.
//! - **Paging** of a `Rows` state, `paging: { page: <rows>, sequence: <pages> }`: its rows are
//!   held a page at a time, and a sequence holds at most `sequence` pages. Each is a const of
//!   the state (`PAGE`, `SEQUENCE`), which the kernels that address it compile in.
//! - **Retention** of a `Rows` state: `All`, or `Last(<rows>)` for a windowed one.
//! - **Rollback:** `Truncate`, or `Checkpoints(<count>)`, the checkpoints a sequence keeps of a
//!   value it cannot truncate.
//!
//! One invocation per KIND, not per arch and not per target: every forward that takes a KV
//! cache takes the one `Kv`.
//!
//! It emits what an inference weaves in, independent of any arch:
//! - `KvFacts`, a trait with one const per bare name the declaration is written in
//!   (`NUM_HIDDEN_LAYERS`, `NUM_KEY_VALUE_HEADS`, `HEAD_DIM`) and one type per element name. The
//!   type that weaves the kind into an inference supplies them, from the checkpoint, the quant
//!   and the workload;
//! - `Kv<F: KvFacts>`, implementing `scratchy_inference::state::Parts` (its parts' shapes) and,
//!   for a state, `…::State`: its kind, storage, retention and rollback as the vocabulary types
//!   of that module, and its layers. Each part's shape is also a const named after the part.
//!
//! A kind says nothing of buffers. The kernels that read and write it are a target's, and so
//! is the layout they agree on, so each target states it beside its kernels:
//!
//! ```text
//! state! {
//!     stores of scratchy_models::state::Kv {
//!         keys: {
//!             codes: [num_key_value_heads, head_dim] of i8,
//!             scales: [num_key_value_heads] of f32,
//!             scratch staged: [num_key_value_heads, head_dim] of act,
//!         },
//!         values: { … },
//!     }
//! }
//! ```
//!
//! - Each part of the kind, then the buffers this target holds it in, each with its shape and
//!   element, in the kind's own names: a name the kind is not woven with does not compile. An
//!   element is `i8`, `u8`, `i32`, `u32`, `f32`, `f16`, `bf16`, or the kind's own (`act`).
//!   `row = latent + rope: { … }` states buffers that hold several parts together, under a name
//!   of their own.
//! - A buffer stated `by chunks of <rows>` (`scratch staged: [num_key_value_heads, head_dim] of
//!   act by chunks of 128 * page_rows`) is one a kernel binds as the table of its chunks'
//!   addresses, that many rows to a chunk, rather than as the buffer itself.
//! - A buffer is kept from one step to the next, each layer its own. A `scratch` one holds the
//!   part within one layer of one step: that layer's kernels write and read it, and the next
//!   layer is free to take its place, so coloring places it with the forward's values. A `Step`
//!   kind's buffers are the ones the host writes each step.
//!
//! It emits, in the target's crate:
//! - the kind and its facts again (`pub use`), so the target's kernels name both in one place;
//! - one type per buffer, `KvKeysCodes<F>`, implementing `scratchy_inference::state::Stored`: its
//!   element, its shape and its place. A kernel that binds a buffer names this type, so a kind
//!   this target holds no such buffer of does not compile there. A part held in one buffer is
//!   also that buffer by the part's name alone (`PositionsAt<F>`);
//! - `KvStores<F>`, implementing `scratchy_inference::state::Held`: the table of every part's
//!   buffers, which the pool is sized from. It is a build error unless it holds each of the
//!   kind's parts.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{Error, Expr, Ident, Result, Token, braced, bracketed};

use crate::checkpoint::type_name;

/// A kind of state, or of a step's value.
struct Decl {
    name: Ident,
    kind: Ident,
    /// Each part and its shape.
    parts: Vec<(Ident, Vec<Expr>)>,
    /// What a state states beside its parts. A `Step` states none of it.
    state: Option<StateDecl>,
}

struct StateDecl {
    layers: Expr,
    /// The name of its values' element.
    elem: Ident,
    /// `page` and `sequence`, each with its extent, where the state states its paging.
    paging: Vec<(Ident, Expr)>,
    storage: Ident,
    /// `All`, or `Last(<rows>)`. A `Fixed` state states none.
    retention: Option<Counted>,
    /// `Truncate`, or `Checkpoints(<count>)`.
    rollback: Counted,
}

/// The buffers a target holds a kind in.
struct Stores {
    kind: syn::Path,
    groups: Vec<Group>,
}

/// The buffers that hold one part, or several parts together: `keys: { … }`, or
/// `row = latent + rope: { … }`.
struct Group {
    name: Ident,
    parts: Vec<Ident>,
    stores: Vec<StoreDecl>,
}

/// One buffer of a part: `[scratch] name: [shape] of elem [by chunks]`.
struct StoreDecl {
    name: Ident,
    scratch: bool,
    shape: Vec<Expr>,
    elem: Ident,
    /// The rows of a chunk, where a kernel binds it as the table of its chunks.
    chunks: Option<Expr>,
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
        let elem: Ident = input.parse()?;
        let mut chunks = None;
        if input.peek(Ident) {
            let (by, what, of): (Ident, Ident, Ident) =
                (input.parse()?, input.parse()?, input.parse()?);
            if by != "by" || what != "chunks" || of != "of" {
                return Err(Error::new(
                    by.span(),
                    "after its element a buffer states only `by chunks of <rows>`",
                ));
            }
            chunks = Some(input.parse()?);
        }
        Ok(Self {
            name,
            scratch,
            shape,
            elem,
            chunks,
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

impl Parse for Stores {
    fn parse(input: ParseStream) -> Result<Self> {
        let kind: syn::Path = input.parse()?;
        let body;
        braced!(body in input);
        let mut groups: Vec<Group> = Vec::new();
        while !body.is_empty() {
            let name: Ident = body.parse()?;
            // `row = latent + rope`: buffers that hold several parts together.
            let parts = match body.peek(Token![=]) {
                true => {
                    body.parse::<Token![=]>()?;
                    let mut parts: Vec<Ident> = vec![body.parse()?];
                    while body.peek(Token![+]) {
                        body.parse::<Token![+]>()?;
                        parts.push(body.parse()?);
                    }
                    parts
                }
                false => vec![name.clone()],
            };
            let seen = |part: &Ident| groups.iter().any(|g| g.parts.contains(part));
            if let Some(twice) = parts.iter().find(|part| seen(part)) {
                return Err(Error::new(twice.span(), format!("`{twice}` is held twice")));
            }
            if groups.iter().any(|g| g.name == name) {
                return Err(Error::new(name.span(), format!("`{name}` is stated twice")));
            }
            body.parse::<Token![:]>()?;
            let held;
            braced!(held in body);
            let stores: Vec<StoreDecl> =
                Punctuated::<StoreDecl, Token![,]>::parse_terminated(&held)?
                    .into_iter()
                    .collect();
            if stores.is_empty() {
                return Err(Error::new(
                    name.span(),
                    format!("`{name}` is held in no buffer"),
                ));
            }
            groups.push(Group {
                name,
                parts,
                stores,
            });
            if !body.is_empty() {
                body.parse::<Token![,]>()?;
            }
        }
        if groups.is_empty() {
            return Err(Error::new_spanned(&kind, "it holds no part"));
        }
        Ok(Self { kind, groups })
    }
}

impl Parse for Decl {
    fn parse(input: ParseStream) -> Result<Self> {
        let name: Ident = input.parse()?;
        input.parse::<Token![:]>()?;
        let kind: Ident = input.parse()?;
        if !["Rows", "Fixed", "Step"].contains(&kind.to_string().as_str()) {
            return Err(Error::new(
                kind.span(),
                "a kind is `Rows`, `Fixed` or `Step`",
            ));
        }
        let body;
        braced!(body in input);

        let (mut layers, mut elem, mut parts, mut storage, mut retention, mut rollback) =
            (None, None, None, None, None, None);
        let mut paging: Option<Vec<(Ident, Expr)>> = None;
        while !body.is_empty() {
            let key: Ident = body.parse()?;
            body.parse::<Token![:]>()?;
            let twice = |set: bool| match set {
                true => Err(Error::new(key.span(), format!("`{key}` is stated twice"))),
                false => Ok(()),
            };
            if kind == "Step" && key != "parts" {
                return Err(Error::new(
                    key.span(),
                    "a `Step` is written whole each step: it states its `parts` and nothing else",
                ));
            }
            match key.to_string().as_str() {
                "layers" => {
                    twice(layers.is_some())?;
                    layers = Some(body.parse()?);
                }
                "elem" => {
                    twice(elem.is_some())?;
                    elem = Some(body.parse()?);
                }
                "parts" => {
                    twice(parts.is_some())?;
                    let inner;
                    braced!(inner in body);
                    let mut found: Vec<(Ident, Vec<Expr>)> = Vec::new();
                    while !inner.is_empty() {
                        let name: Ident = inner.parse()?;
                        if found.iter().any(|(seen, _)| *seen == name) {
                            return Err(Error::new(
                                name.span(),
                                format!("`{name}` is stated twice"),
                            ));
                        }
                        inner.parse::<Token![:]>()?;
                        let shape = parse_shape(&inner, &name)?;
                        found.push((name, shape));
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
                        let known = ["page", "sequence"].contains(&unit.to_string().as_str());
                        if !known || found.iter().any(|(seen, _)| *seen == unit) {
                            return Err(Error::new(
                                unit.span(),
                                "a paging states `page` and `sequence`, each once",
                            ));
                        }
                        found.push((unit, inner.parse()?));
                        if !inner.is_empty() {
                            inner.parse::<Token![,]>()?;
                        }
                    }
                    if found.len() != 2 || kind != "Rows" {
                        return Err(Error::new(
                            key.span(),
                            "a `Rows` state's paging states `page` and `sequence`",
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
                            "`{key}` is not part of a state: layers, elem, parts, paging, \
                             storage, retention, rollback"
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
        let state = match kind == "Step" {
            true => None,
            false => Some(StateDecl {
                layers: layers.ok_or_else(|| need("layers"))?,
                elem: elem.ok_or_else(|| need("elem"))?,
                paging: paging.unwrap_or_default(),
                storage: storage.ok_or_else(|| need("storage"))?,
                retention,
                rollback: rollback.ok_or_else(|| need("rollback"))?,
            }),
        };
        Ok(Self {
            name,
            kind,
            parts,
            state,
        })
    }
}

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    // `stores of <kind> { … }` is a target's buffers of a kind; anything else declares a kind.
    let stores = |input: ParseStream| -> Result<Option<Stores>> {
        let fork = input.fork();
        let leads = |word: &str| {
            fork.parse::<Ident>()
                .is_ok_and(|ident| ident == word && !fork.peek(Token![:]))
        };
        match leads("stores") && leads("of") {
            true => {
                input.parse::<Ident>()?;
                input.parse::<Ident>()?;
                Ok(Some(input.parse()?))
            }
            false => Ok(None),
        }
    };
    let parser = |input: ParseStream| -> Result<TokenStream> {
        match stores(input)? {
            Some(stores) => expand_stores(&stores),
            None => Ok(kind(&input.parse()?)?.0),
        }
    };
    syn::parse::Parser::parse2(parser, input)
}

/// A kind's types, and what it reads of whatever it is woven with.
fn kind(decl: &Decl) -> Result<(TokenStream, Reads)> {
    let Decl { name, kind, .. } = decl;
    // The names the declaration is written in: what the kind reads of whatever it is woven
    // with.
    let mut reads: Vec<Ident> = Vec::new();
    let facts = format_ident!("{name}Facts");

    let (mut named, mut table) = (Vec::new(), Vec::new());
    for (part, shape) in &decl.parts {
        let ident = format_ident!("{}", part.to_string().to_uppercase(), span = part.span());
        let dims = (shape.iter())
            .map(|dim| of_facts(dim, &quote!(F), &mut reads))
            .collect::<Result<Vec<_>>>()?;
        let rank = dims.len();
        let doc = format!("Part `{part}`'s shape.");
        named.push(quote! {
            #[doc = #doc]
            pub const #ident: [::scratchy_inference::Extent; #rank] =
                [#(::scratchy_inference::Extent::new(#dims)),*];
        });
        table.push(quote!(&Self::#ident));
    }

    let mut elems: Vec<Ident> = Vec::new();
    let mut counts = Vec::new();
    let mut state_impl = quote!();
    // A step's value is held once, whole, and is the host's to write.
    let (mut held_layers, mut held_rows) = (quote!(1), quote!(1));
    let (told, step_impl) = match &decl.state {
        Some(_) => (quote!(whole), quote!()),
        None => (
            quote!(written),
            quote!(impl<F: #facts> ::scratchy_inference::state::Step for #name<F> {}),
        ),
    };
    if let Some(state) = &decl.state {
        let layers = of_facts(&state.layers, &quote!(F), &mut reads)?;
        held_layers = layers.clone();
        elems.push(Ident::new(
            &type_name(&state.elem.to_string()),
            state.elem.span(),
        ));
        for (unit, extent) in &state.paging {
            let ident = format_ident!("{}", unit.to_string().to_uppercase(), span = unit.span());
            let extent = of_facts(extent, &quote!(F), &mut reads)?;
            let doc = match unit.to_string().as_str() {
                "page" => "The rows of one page.",
                _ => "The most pages a sequence holds.",
            };
            named.push(quote! {
                #[doc = #doc]
                pub const #ident: ::scratchy_inference::Extent =
                    ::scratchy_inference::Extent::new(#extent);
            });
        }
        // The words that take a count each get a type that states it, from the facts.
        let retention = match (kind.to_string().as_str(), &state.retention) {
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
            (_, Some(Counted { word, count: None })) => {
                quote!(::scratchy_inference::state::#word)
            }
            (
                _,
                Some(Counted {
                    word,
                    count: Some(rows),
                }),
            ) => {
                let window = format_ident!("{name}Window");
                let rows = of_facts(rows, &quote!(F), &mut reads)?;
                let doc = format!("The rows `{name}` keeps.");
                counts.push(quote! {
                    #[doc = #doc]
                    pub struct #window<F>(::core::marker::PhantomData<F>);
                    impl<F: #facts> ::scratchy_inference::state::Window for #window<F> {
                        const ROWS: ::scratchy_inference::Extent =
                            ::scratchy_inference::Extent::new(#rows);
                    }
                });
                quote!(::scratchy_inference::state::#word<#window<F>>)
            }
        };
        let rollback = match &state.rollback {
            Counted { word, count: None } => quote!(::scratchy_inference::state::#word),
            Counted {
                word,
                count: Some(count),
            } => {
                let kept = format_ident!("{name}Checkpoints");
                let count = of_facts(count, &quote!(F), &mut reads)?;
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
        // A state is held for every sequence of a step. The most rows a sequence holds: its
        // pages' where it is paged, else its window; a `Fixed` state's one value.
        let sequences = of_facts(&syn::parse_quote!(sequences), &quote!(F), &mut reads)?;
        held_rows = sequences.clone();
        if kind == "Rows" {
            let each = match (state.paging.is_empty(), &state.retention) {
                (false, _) => quote!(Self::PAGE.get() * Self::SEQUENCE.get()),
                (
                    true,
                    Some(Counted {
                        count: Some(rows), ..
                    }),
                ) => of_facts(rows, &quote!(F), &mut reads)?,
                (true, _) => {
                    return Err(Error::new(
                        name.span(),
                        format!(
                            "`{name}` keeps every row and states no `paging`: nothing bounds \
                             the rows a sequence holds"
                        ),
                    ));
                }
            };
            held_rows = quote!((#each) * #sequences);
        }
        let storage = &state.storage;
        state_impl = quote! {
            impl<F: #facts> ::scratchy_inference::state::State for #name<F> {
                type Kind = ::scratchy_inference::state::#kind;
                type Storage = ::scratchy_inference::state::#storage;
                type Retention = #retention;
                type Rollback = #rollback;
            }
        };
    }

    let facts_doc = format!(
        "What `{name}` reads: one const per name its declaration is written in. It is woven into \
         an inference by a type that supplies these, from the checkpoint, the quant and the \
         workload it runs at."
    );
    let fact_consts: Vec<TokenStream> = (reads.iter())
        .map(|fact| {
            let doc = format!("`{}`.", fact.to_string().to_lowercase());
            quote!(#[doc = #doc] const #fact: u64;)
        })
        .collect();
    let fact_elems: Vec<TokenStream> = (elems.iter())
        .map(|elem| {
            let doc = format!("The element `{}`.", elem.to_string().to_lowercase());
            quote!(#[doc = #doc] type #elem;)
        })
        .collect();
    let doc = match decl.state {
        Some(_) => format!(
            "The state `{name}`, at the facts `F` it is woven with. One kind of state: every \
             forward that takes one takes this type."
        ),
        None => format!(
            "`{name}`, a value the host writes each step, at the facts `F` it is woven with."
        ),
    };
    let emitted = quote! {
        #[doc = #facts_doc]
        pub trait #facts {
            #(#fact_consts)*
            #(#fact_elems)*
            /// Where a target's buffers of this kind start among the inference's.
            const HELD: ::scratchy_inference::state::Slot;
        }

        #[doc = #doc]
        pub struct #name<F>(::core::marker::PhantomData<F>);

        impl<F: #facts> ::scratchy_inference::state::Parts for #name<F> {
            const PARTS: &'static [&'static [::scratchy_inference::Extent]] = &[#(#table),*];
            const LAYERS: ::scratchy_inference::Layers =
                ::scratchy_inference::Layers::new(#held_layers);
            const ROWS: ::scratchy_inference::Extent =
                ::scratchy_inference::Extent::new(#held_rows);

            fn hold<S, H>(hold: &mut H)
            where
                S: ::scratchy_inference::state::Stored<Of = Self>,
                H: ::scratchy_inference::state::Hold,
            {
                hold.#told::<S>(<Self as ::scratchy_inference::state::Parts>::ROWS);
            }
        }

        #step_impl
        #state_impl

        impl<F: #facts> #name<F> {
            #(#named)*
        }

        #(#counts)*
    };
    let reads = Reads {
        kind: name.to_string(),
        facts: reads,
        elems,
    };
    Ok((emitted, reads))
}

/// What a kind reads of whatever it is woven with: each fact by name, and each element.
pub(crate) struct Reads {
    pub(crate) kind: String,
    pub(crate) facts: Vec<Ident>,
    pub(crate) elems: Vec<Ident>,
}

/// Every kind declared in the Rust files under `dir`, with what it reads: the declarations are
/// read as they are written. A target's buffers of a kind (`stores of …`) declare none.
pub(crate) fn kinds(dir: &std::path::Path) -> Result<Vec<Reads>> {
    let mut out = Vec::new();
    for written in crate::scan::invocations(dir, "state")? {
        let mut leading = written.tokens.clone().into_iter();
        let stores = matches!(
            (leading.next(), leading.next()),
            (Some(proc_macro2::TokenTree::Ident(first)), Some(proc_macro2::TokenTree::Ident(of)))
                if first == "stores" && of == "of"
        );
        if stores {
            continue;
        }
        let (_, reads) = syn::parse2(written.tokens)
            .and_then(|decl| kind(&decl))
            .map_err(|e| crate::scan::within(&written.file, e))?;
        out.push(reads);
    }
    Ok(out)
}

fn expand_stores(stores: &Stores) -> Result<TokenStream> {
    let kind = &stores.kind;
    let last = kind.segments.last().expect("a path has a segment");
    let name = &last.ident;
    let facts = {
        let mut path = kind.clone();
        let last = path.segments.last_mut().expect("a path has a segment");
        last.ident = format_ident!("{name}Facts");
        path
    };
    // Named by a path, the kind and its facts are named here too: a kernel of this crate reads
    // the kind and its buffers in one place.
    let again = match kind.segments.len() {
        1 => quote!(),
        _ => quote!(pub use #kind; pub use #facts;),
    };
    let woven = quote!(<F as #facts>);

    let (mut stored, mut table, mut held) = (Vec::new(), Vec::new(), Vec::new());
    let mut each: Vec<TokenStream> = Vec::new();
    let holds = format_ident!("{name}Stores");
    for (part_at, group) in stores.groups.iter().enumerate() {
        let (part, buffers) = (&group.name, &group.stores);
        for held_part in &group.parts {
            let ident = format_ident!(
                "{}",
                held_part.to_string().to_uppercase(),
                span = held_part.span()
            );
            held.push(quote!(<#name<F>>::#ident));
        }
        let (mut kept, mut scratch) = (Vec::new(), Vec::new());
        let (mut each_kept, mut each_scratch) = (Vec::new(), Vec::new());
        for store in buffers {
            let ty = Ident::new(
                &format!(
                    "{name}{}{}",
                    type_name(&part.to_string()),
                    type_name(&store.name.to_string())
                ),
                store.name.span(),
            );
            let dims = (store.shape.iter())
                .map(|dim| of_facts(dim, &woven, &mut Vec::new()))
                .collect::<Result<Vec<_>>>()?;
            let elem = match store.elem.to_string().as_str() {
                "i8" | "u8" | "i32" | "u32" | "f32" | "f16" | "bf16" => {
                    crate::kernel::elem_type(&store.elem)?
                }
                own => {
                    let own = Ident::new(&type_name(own), store.elem.span());
                    quote!(#woven::#own)
                }
            };
            let (life, life_doc, store_at) = match store.scratch {
                true => (
                    quote!(Scratch),
                    "held within one layer of one step",
                    scratch.len(),
                ),
                false => (quote!(Kept), "kept from one step to the next", kept.len()),
            };
            let rows = quote!(<#name<F> as ::scratchy_inference::state::Parts>::ROWS);
            let told = match &store.chunks {
                Some(chunk) => {
                    let chunk = of_facts(chunk, &woven, &mut Vec::new())?;
                    quote!(hold.chunks::<#ty<F>>(#rows, ::scratchy_inference::Extent::new(#chunk));)
                }
                None => quote! {
                    <#name<F> as ::scratchy_inference::state::Parts>::hold::<#ty<F>, H>(hold);
                },
            };
            let layers = match store.scratch {
                true => quote!(::scratchy_inference::Layers::new(1)),
                false => quote!(<#name<F> as ::scratchy_inference::state::Parts>::LAYERS),
            };
            let doc = format!("`{name}`'s `{part}.{}`: {life_doc}.", store.name);
            stored.push(quote! {
                #[doc = #doc]
                pub struct #ty<F>(::core::marker::PhantomData<F>);
                impl<F: #facts> ::scratchy_inference::state::Stored for #ty<F> {
                    type Of = #name<F>;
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
                    const SLOT: ::scratchy_inference::state::Slot = #woven::HELD.at(
                        <#holds<F> as ::scratchy_inference::state::Held>::PARTS,
                        Self::AT,
                    );
                    const LAYERS: ::scratchy_inference::Layers = #layers;
                }
            });
            // A part held in one buffer is that buffer, by the part's name alone.
            if buffers.len() == 1 {
                let alone = Ident::new(
                    &format!("{name}{}", type_name(&part.to_string())),
                    part.span(),
                );
                let doc = format!("`{name}`'s `{part}`, held in its one buffer.");
                stored.push(quote!(#[doc = #doc] pub type #alone<F> = #ty<F>;));
            }
            let entry = quote!(<#ty<F> as ::scratchy_inference::state::Stored>::STORE);
            match store.scratch {
                true => {
                    scratch.push(entry);
                    each_scratch.push(told);
                }
                false => {
                    kept.push(entry);
                    each_kept.push(told);
                }
            }
        }
        // A part's kept buffers and then its scratch ones: the order of their slots.
        each.extend(each_kept);
        each.extend(each_scratch);
        table.push(quote!(::scratchy_inference::state::Part {
            kept: &[#(#kept),*],
            scratch: &[#(#scratch),*],
        }));
    }

    let count = held.len();
    let doc = format!("The buffers this target holds `{name}` in.");
    let short = format!("`{name}` has a part these buffers do not hold");
    Ok(quote! {
        #again

        #(#stored)*

        #[doc = #doc]
        pub struct #holds<F>(::core::marker::PhantomData<F>);

        impl<F: #facts> ::scratchy_inference::state::Held for #holds<F> {
            const PARTS: &'static [::scratchy_inference::state::Part] = {
                // Each part held is one of the kind's, and every one of the kind's is held.
                let _ = (#(#held,)*);
                assert!(
                    <#name<F> as ::scratchy_inference::state::Parts>::PARTS.len() == #count,
                    #short
                );
                &[#(#table),*]
            };

            fn each<H: ::scratchy_inference::state::Hold>(hold: &mut H) {
                #(#each)*
            }
        }
    })
}

/// An expression of a kind's facts: a bare name is `NAME` of `woven`, recorded in `reads`;
/// integer literals, `+ - * /` and parentheses pass through.
fn of_facts(e: &Expr, woven: &TokenStream, reads: &mut Vec<Ident>) -> Result<TokenStream> {
    match e {
        Expr::Path(p) if p.qself.is_none() && p.path.get_ident().is_some() => {
            let name = &p.path.segments[0].ident;
            let fact = Ident::new(&name.to_string().to_uppercase(), name.span());
            if !reads.contains(&fact) {
                reads.push(fact.clone());
            }
            Ok(quote!(#woven::#fact))
        }
        // A path of several segments is a const the invoking crate names.
        Expr::Path(p) if p.qself.is_none() && p.path.segments.len() > 1 => Ok(quote!(#p)),
        Expr::Lit(lit) if matches!(lit.lit, syn::Lit::Int(_)) => Ok(quote!(#lit)),
        Expr::Paren(inner) => {
            let inner = of_facts(&inner.expr, woven, reads)?;
            Ok(quote!((#inner)))
        }
        Expr::Binary(b)
            if matches!(
                b.op,
                syn::BinOp::Add(_) | syn::BinOp::Sub(_) | syn::BinOp::Mul(_) | syn::BinOp::Div(_)
            ) =>
        {
            let (lhs, rhs) = (
                of_facts(&b.left, woven, reads)?,
                of_facts(&b.right, woven, reads)?,
            );
            let op = &b.op;
            Ok(quote!(#lhs #op #rhs))
        }
        other => Err(Error::new_spanned(
            other,
            "an extent is a name, a const's path, an integer, or `+ - * /` over them",
        )),
    }
}
