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
//!   rows are written). A `Step` states its parts, and the vocabulary its ids are of where a
//!   target reads one.
//! - **Parts:** each part's shape: one row's for `Rows`, the whole value's otherwise.
//! - **A part the point fixes**, of a `Step`: `bounds: [sequences + 1] = at * live /
//!   sequences` states the part's value, entry `at` of it as an expression of the kind's facts.
//!   A step is exactly its point, so such a part is the same at every step of it: it is placed
//!   once, when the kind is held, and nothing writes it after. The kind has it as a const
//!   function of the entry, by the part's name (`bounds(at)`).
//! - **Vocabulary** of a `Step`, optional: `vocabulary: vocab_size` says the ids its parts
//!   hold are of a vocabulary of that many tokens, a const of the kind (`VOCABULARY`): what
//!   writes them reads one past the last id there.
//! - **Live** of a `Step`, optional: `live: live` says how many of its rows a step runs, the
//!   first so many, a const of the kind (`LIVE`): a kernel whose value takes its rows from
//!   the kind states that it runs so many of them. `live: <n> of <m>` says of how many
//!   (`LIVE_OF`): a launch whose grid covers all `m` runs as many of its instances as cover
//!   the first `n`.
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
//! - `Kv<F: KvFacts>`, the kind's type. Each part's shape is a const named after the part
//!   (`KEYS`), and so are its paging (`PAGE`, `SEQUENCE`), its layers (`LAYERS`), the most rows
//!   of it that are held (`HELD`), those of them held before any step (`FIRST`: every row, or
//!   the first of a paged one, whose pages are held as a step reaches them), the rows a
//!   windowed one keeps (`WINDOW`) and the checkpoints one that cannot be truncated keeps
//!   (`CHECKPOINTS`). A kind that states no window has no `WINDOW`: what reads one does not
//!   compile against it.
//!
//! A kind says nothing of buffers. The kernels that read and write it are a target's, and so
//! is the layout they agree on, so each target states it beside its kernels:
//!
//! ```text
//! state! {
//!     stores of scratchy_models::state::Kv {
//!         keys: {
//!             raw codes: [num_key_value_heads, head_dim] of i8,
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
//! - A buffer stated `host` (`ids: { host ids: [tokens] of u32 }`) holds a part of a `Step`
//!   the host writes each step: the held kind gives its entries to write, in place
//!   (`held.ids_ids()`), and no other buffer has that door. It is a build error unless the
//!   buffers stated `host` are exactly those of the parts a step writes.
//! - A buffer stated `fixed` (`bounds: { fixed rows: [sequences + 1] of u32 }`) holds a part
//!   the point fixes: it is filled when the kind is held, from the kind's own function of the
//!   entry, and the host is given no way to write it. It is a build error unless the buffers
//!   stated `fixed` are exactly those of the parts the kind fixes.
//! - A buffer stated `fixed` beside the parts (`fixed consts: [4] of u32 = crate::consts(at,
//!   drawn)`) is the target's own: it holds no part of the kind, but what this target's
//!   kernels read of the point where their source reads it from a buffer. Entry `at` of it is
//!   an expression of the kind's facts, which may call a `const fn` by its path. It is filled
//!   when the kind is held, and the host is given no way to write it.
//! - A buffer stated `own` beside the parts (`own seen: [drawn, vocab_size] of u32`) is the
//!   target's kernels' alone: it holds no part of the kind, and only they write and read it.
//!   It is held zeroed and kept from step to step, with no door for the host.
//! - A buffer is kept from one step to the next, each layer its own. A `scratch` one holds the
//!   part within one layer of one step: that layer's kernels write and read it, and the next
//!   layer is free to take its place, so coloring places it with the forward's values. A `Step`
//!   kind's buffers are the ones the host writes each step.
//! - A state's buffers are its kernels' alone, and take memory as a step reaches their rows
//!   (`held.reach(gpu, through)`): a row reads zero until a kernel writes it. A buffer stated
//!   `raw` (`raw codes: [num_key_value_heads, head_dim] of i8`) reads whatever lay there
//!   instead, and is not zeroed: one whose rows a kernel reads only under another buffer's
//!   that reads zero, as a code is read times its scale.
//!
//! It emits, in the target's crate:
//! - the kind and its facts again (`pub use`), so the target's kernels name both in one place;
//! - one type per buffer, `KvKeysCodes<F>`, with its shape, its sizes, the rows it holds and
//!   how many of it are held as consts. A kernel that binds a buffer names this type, so a kind
//!   this target holds no such buffer of does not compile there. A part held in one buffer is
//!   also that buffer by the part's name alone (`PositionsAt<F>`);
//! - `KvStores<F>`, with the size of what is kept of the kind from step to step (`KEPT`), which
//!   the pool is sized from. It is a build error unless it holds each of the kind's parts;
//! - `KvHeld<F>`, the buffers themselves, one field each, made by the target's own primitive
//!   (`crate::launch`): what a forward takes as its `Kv`. A kernel that claims a `Kv` takes this
//!   type and binds each buffer by its name (`held.keys_codes(layer)`), so a state of another
//!   kind does not compile there. A state's buffers are held with the kind's first rows
//!   placed, and `held.reach(gpu, through)` places the rows a step reaches, all its buffers'
//!   in one growth: at least as many rows again as are placed, and a whole number of chunks
//!   where a buffer of the kind is bound by its chunks. A kind held in one buffer, which the host writes, is also
//!   held where another inference's kernels write a value of its element and its size
//!   (`TokensHeld::fed`): what one inference returns is then what the next takes, read where
//!   it was written, and a value of another element or size does not compile there.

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
    /// Each part of a `Step` the point fixes, with entry `at` of it.
    fixed: Vec<(Ident, Expr)>,
    /// How many tokens the vocabulary its ids are of has, where a `Step` states one.
    vocabulary: Option<Expr>,
    /// How many of its rows a step runs, where a `Step` states it, and of how many, where
    /// it states that.
    live: Option<(Expr, Option<Expr>)>,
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
    /// The buffers of the target's own, which the point fixes.
    own: Vec<Own>,
}

/// A buffer of the target's own: `fixed name: [shape] of elem = <entry>`, which the point
/// fixes, or `own name: [shape] of elem`, which its kernels alone write.
struct Own {
    name: Ident,
    shape: Vec<Expr>,
    elem: Ident,
    /// Entry `at` of one the point fixes.
    entry: Option<Expr>,
}

impl Parse for Own {
    fn parse(input: ParseStream) -> Result<Self> {
        let stated: Ident = input.parse()?;
        let name: Ident = input.parse()?;
        input.parse::<Token![:]>()?;
        let shape = parse_shape(input, &name)?;
        let of: Ident = input.parse()?;
        if of != "of" {
            return Err(Error::new(of.span(), "a buffer is `[shape] of <element>`"));
        }
        let elem: Ident = input.parse()?;
        let entry = match stated == "fixed" {
            true => {
                if !["u32", "i32"].contains(&elem.to_string().as_str()) {
                    return Err(Error::new(
                        elem.span(),
                        format!("`{name}` is fixed by the point: it is of `u32` or `i32`"),
                    ));
                }
                input.parse::<Token![=]>()?;
                Some(input.parse()?)
            }
            false => None,
        };
        Ok(Self {
            name,
            shape,
            elem,
            entry,
        })
    }
}

/// The buffers that hold one part, or several parts together: `keys: { … }`, or
/// `row = latent + rope: { … }`.
struct Group {
    name: Ident,
    parts: Vec<Ident>,
    stores: Vec<StoreDecl>,
}

/// One buffer of a part: `[scratch | raw | fixed | host] name: [shape] of elem [by chunks]`.
struct StoreDecl {
    name: Ident,
    scratch: bool,
    /// Whether its rows read whatever lay there until a kernel writes them, where another's
    /// read zero.
    raw: bool,
    /// It holds a part the point fixes: filled when the kind is held, never written after.
    fixed: bool,
    /// It holds a part of a step's value the host writes each step.
    host: bool,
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
        let stated = |word: &str| first == word && input.peek(Ident);
        let (scratch, fixed, host) = (stated("scratch"), stated("fixed"), stated("host"));
        let raw = stated("raw");
        let name = match scratch || fixed || host || raw {
            true => input.parse()?,
            false => first,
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
            raw,
            fixed,
            host,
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
        let mut own: Vec<Own> = Vec::new();
        while !body.is_empty() {
            // `fixed consts: …` or `own seen: …`: a buffer of the target's own.
            let leads = body.fork();
            let stated = leads.parse::<Ident>();
            if stated.is_ok_and(|word| word == "fixed" || word == "own") && leads.peek(Ident) {
                let buffer: Own = body.parse()?;
                let taken = groups.iter().any(|g| g.name == buffer.name)
                    || own.iter().any(|o| o.name == buffer.name);
                if taken {
                    return Err(Error::new(
                        buffer.name.span(),
                        format!("`{}` is stated twice", buffer.name),
                    ));
                }
                own.push(buffer);
                if !body.is_empty() {
                    body.parse::<Token![,]>()?;
                }
                continue;
            }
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
            if groups.iter().any(|g| g.name == name) || own.iter().any(|o| o.name == name) {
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
        Ok(Self { kind, groups, own })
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
        let mut fixed: Vec<(Ident, Expr)> = Vec::new();
        let mut vocabulary: Option<Expr> = None;
        let mut live: Option<(Expr, Option<Expr>)> = None;
        while !body.is_empty() {
            let key: Ident = body.parse()?;
            body.parse::<Token![:]>()?;
            let twice = |set: bool| match set {
                true => Err(Error::new(key.span(), format!("`{key}` is stated twice"))),
                false => Ok(()),
            };
            if kind == "Step" && key != "parts" && key != "vocabulary" && key != "live" {
                return Err(Error::new(
                    key.span(),
                    "a `Step` is written whole each step: it states its `parts`, the \
                     `vocabulary` of its ids and the rows of it that are `live`, and nothing \
                     else",
                ));
            }
            if kind != "Step" && key == "live" {
                return Err(Error::new(
                    key.span(),
                    "a state's rows are its kernels' to write: only a `Step` states how many \
                     of its rows are `live`",
                ));
            }
            if kind != "Step" && key == "vocabulary" {
                return Err(Error::new(
                    key.span(),
                    "a state's rows are its kernels' to write: only a `Step` states the \
                     `vocabulary` of its ids",
                ));
            }
            match key.to_string().as_str() {
                "vocabulary" => {
                    twice(vocabulary.is_some())?;
                    vocabulary = Some(body.parse()?);
                }
                "live" => {
                    twice(live.is_some())?;
                    let run: Expr = body.parse()?;
                    let of = match body.peek(Ident) {
                        true => {
                            let word: Ident = body.parse()?;
                            if word != "of" {
                                return Err(Error::new(
                                    word.span(),
                                    "expected `live: <n>` or `live: <n> of <m>`",
                                ));
                            }
                            Some(body.parse()?)
                        }
                        false => None,
                    };
                    live = Some((run, of));
                }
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
                        // `= <entry>`: a part the point fixes.
                        if inner.peek(Token![=]) {
                            let eq: Token![=] = inner.parse()?;
                            if kind != "Step" {
                                return Err(Error::new(
                                    eq.span,
                                    "a state's parts are what its steps write: only a `Step` \
                                     states a part the point fixes",
                                ));
                            }
                            fixed.push((name.clone(), inner.parse()?));
                        }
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
                            "`{key}` is not part of a kind: layers, elem, parts, paging, \
                             storage, retention, rollback, vocabulary, live"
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
            fixed,
            vocabulary,
            live,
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

    let mut named = Vec::new();
    for (part, shape) in &decl.parts {
        let ident = format_ident!("{}", part.to_string().to_uppercase(), span = part.span());
        // A part's shape is a const of the kind, beside the kind's own.
        let own = [
            "PARTS",
            "LAYERS",
            "HELD",
            "FIRST",
            "PAGE",
            "SEQUENCE",
            "WINDOW",
            "CHECKPOINTS",
            "FIXED",
            "WRITTEN",
            "VOCABULARY",
            "LIVE",
        ];
        if own.iter().any(|own| ident == own) {
            return Err(Error::new(
                part.span(),
                format!("`{part}` is a name of the kind's own: a part takes another"),
            ));
        }
        let dims = (shape.iter())
            .map(|dim| of_facts(dim, &quote!(F), &mut reads))
            .collect::<Result<Vec<_>>>()?;
        let rank = dims.len();
        let doc = format!("Part `{part}`'s shape.");
        named.push(quote! {
            #[doc = #doc]
            pub const #ident: [u64; #rank] = [#(#dims),*];
        });
    }
    let parts = decl.parts.len();
    // A part the point fixes is a function of its entry, by the part's name.
    for (part, entry) in &decl.fixed {
        let at = format_ident!("at");
        let value = of_facts_at(entry, &quote!(F), &mut reads, Some(&at))?;
        let doc = format!(
            "Entry `at` of part `{part}`, which the point fixes: the same at every step of it."
        );
        named.push(quote! {
            #[doc = #doc]
            pub const fn #part(at: u64) -> u64 {
                #value
            }
        });
    }
    if let Some(tokens) = &decl.vocabulary {
        let tokens = of_facts(tokens, &quote!(F), &mut reads)?;
        named.push(quote! {
            /// How many tokens the vocabulary its ids are of has: one past the last id.
            pub const VOCABULARY: u64 = #tokens;
        });
    }
    if let Some((live, of)) = &decl.live {
        let live = of_facts(live, &quote!(F), &mut reads)?;
        named.push(quote! {
            /// How many of its rows a step runs: the first so many.
            pub const LIVE: u64 = #live;
        });
        if let Some(of) = of {
            let of = of_facts(of, &quote!(F), &mut reads)?;
            named.push(quote! {
                /// Of how many a step runs the first `LIVE`.
                pub const LIVE_OF: u64 = #of;
            });
        }
    }
    let fixed = decl.fixed.len();
    // The parts of a step's value the host writes each step: those its point does not fix.
    let written = match decl.state {
        Some(_) => 0,
        None => decl.parts.len() - fixed,
    };

    let mut elems: Vec<Ident> = Vec::new();
    // A step's value is held once, whole.
    let (mut layers, mut rows) = (quote!(1), quote!(1));
    // Every row is held before any step, but those of a paged state.
    let mut first = quote!(Self::HELD);
    if let Some(state) = &decl.state {
        layers = of_facts(&state.layers, &quote!(F), &mut reads)?;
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
            named.push(quote!(#[doc = #doc] pub const #ident: u64 = #extent;));
        }
        if state.storage != "Narrowest" {
            return Err(Error::new(
                state.storage.span(),
                "a state's storage is `Narrowest`: the narrowest element the target's kernels \
                 read it in",
            ));
        }
        // The rows a windowed state keeps.
        let mut window = None;
        match (kind.to_string().as_str(), &state.retention) {
            ("Fixed", None) => {}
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
            (_, Some(Counted { word, count: None })) if word == "All" => {}
            (_, Some(Counted { word, count })) if word == "Last" && count.is_some() => {
                window = count.as_ref();
            }
            (_, Some(Counted { word, .. })) => {
                return Err(Error::new(
                    word.span(),
                    "a `Rows` state's retention is `All` or `Last(<rows>)`",
                ));
            }
        }
        if let Some(stated) = window {
            let kept = of_facts(stated, &quote!(F), &mut reads)?;
            let doc = format!("The rows `{name}` keeps: its last ones.");
            named.push(quote!(#[doc = #doc] pub const WINDOW: u64 = #kept;));
        }
        match &state.rollback {
            Counted { word, count: None } if word == "Truncate" => {}
            Counted {
                word,
                count: Some(count),
            } if word == "Checkpoints" => {
                let count = of_facts(count, &quote!(F), &mut reads)?;
                let doc = format!("The checkpoints `{name}` keeps for each sequence.");
                named.push(quote!(#[doc = #doc] pub const CHECKPOINTS: u64 = #count;));
            }
            Counted { word, .. } => {
                return Err(Error::new(
                    word.span(),
                    "a state's rollback is `Truncate` or `Checkpoints(<count>)`",
                ));
            }
        }
        // A state is held for every sequence of a step. The most rows a sequence holds: its
        // pages' where it is paged, else its window; a `Fixed` state's one value.
        let sequences = of_facts(&syn::parse_quote!(sequences), &quote!(F), &mut reads)?;
        rows = sequences.clone();
        if kind == "Rows" {
            let each = match (state.paging.is_empty(), window) {
                (false, _) => {
                    first = quote!(1);
                    quote!(Self::PAGE * Self::SEQUENCE)
                }
                (true, Some(_)) => quote!(Self::WINDOW),
                (true, None) => {
                    return Err(Error::new(
                        name.span(),
                        format!(
                            "`{name}` keeps every row and states no `paging`: nothing bounds \
                             the rows a sequence holds"
                        ),
                    ));
                }
            };
            rows = quote!((#each) * #sequences);
        }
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
        }

        #[doc = #doc]
        pub struct #name<F>(::core::marker::PhantomData<F>);

        impl<F: #facts> #name<F> {
            #(#named)*
            /// How many parts it has.
            pub const PARTS: usize = #parts;
            /// How many of them the point fixes: no step writes those.
            pub const FIXED: usize = #fixed;
            /// How many of them the host writes each step: a state's are its kernels' to write.
            pub const WRITTEN: usize = #written;
            /// How many layers each hold one. A step's value is held once.
            pub const LAYERS: u64 = #layers;
            /// The most rows of it that are held: for a state, every sequence's of a step (a
            /// paged one's pages times a page's rows, a windowed one's window, one for a
            /// `Fixed` one's value). One for a step's value, held whole.
            pub const HELD: u64 = #rows;
            /// The rows of it that are held before any step: every row of it, or the first
            /// of one held a page at a time, whose pages are held as a step reaches them.
            pub const FIRST: u64 = #first;
        }
    };
    let reads = Reads {
        kind: name.to_string(),
        kept: decl.state.is_some(),
        facts: reads,
        elems,
    };
    Ok((emitted, reads))
}

/// What a kind reads of whatever it is woven with: each fact by name, and each element.
pub(crate) struct Reads {
    pub(crate) kind: String,
    /// Whether it is kept from step to step: a state, where a step's value is written each.
    pub(crate) kept: bool,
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

    let (mut stored, mut held, mut kept) = (Vec::new(), Vec::new(), Vec::new());
    // The buffers themselves: a field each, how each is made, and where a kernel binds it.
    let (mut fields, mut made, mut bound) = (Vec::new(), Vec::new(), Vec::new());
    // The buffers that take memory as a step reaches their rows, a state's: each one's field,
    // and the type of each that is bound by its chunks.
    let (mut reached, mut chunked_tys) = (Vec::new(), Vec::new());
    // Each buffer the host writes a step's values in: its field, its type and its element.
    let mut written_in = Vec::new();
    let unlike = format!(
        "`{name}` is held alike at each point that steps it: a buffer of it differs between \
         the two weaves"
    );
    // What makes each buffer the same buffer under another weave, and the elements of the
    // weave's own the buffers are of.
    let (mut alike, mut own_elems): (Vec<TokenStream>, Vec<Ident>) = (Vec::new(), Vec::new());
    // The parts whose buffer is stated `fixed`: those the kind's point fixes, or the build fails.
    let mut fixed: Vec<&Ident> = Vec::new();
    // The parts whose buffer is stated `host`: those a step writes, or the build fails.
    let mut written = 0usize;
    for group in &stores.groups {
        let (part, buffers) = (&group.name, &group.stores);
        if let Some(store) = buffers.iter().find(|store| store.host) {
            let whole = buffers.iter().all(|store| store.host)
                && !buffers
                    .iter()
                    .any(|store| store.scratch || store.chunks.is_some());
            if !whole {
                return Err(Error::new(
                    store.name.span(),
                    format!(
                        "the host writes `{part}` each step: every buffer of it is `host`, \
                         kept and unchunked"
                    ),
                ));
            }
            written += group.parts.len();
        }
        if let Some(store) = buffers.iter().find(|store| store.fixed) {
            let alone = buffers.len() == 1 && group.parts.len() == 1 && group.parts[0] == *part;
            let whole = !store.scratch && store.chunks.is_none();
            let counted = ["u32", "i32"].contains(&store.elem.to_string().as_str());
            if !(alone && whole && counted) {
                return Err(Error::new(
                    store.name.span(),
                    format!(
                        "`{part}` is fixed by the point: it is held alone, in one buffer of \
                         `u32` or `i32`, kept and unchunked"
                    ),
                ));
            }
            fixed.push(part);
        }
        for held_part in &group.parts {
            let ident = format_ident!(
                "{}",
                held_part.to_string().to_uppercase(),
                span = held_part.span()
            );
            held.push(quote!(<#name<F>>::#ident));
        }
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
            let rank = dims.len();
            let elem = match store.elem.to_string().as_str() {
                "i8" | "u8" | "i32" | "u32" | "f32" | "f16" | "bf16" => {
                    crate::kernel::elem_type(&store.elem)?
                }
                own => {
                    let own = Ident::new(&type_name(own), store.elem.span());
                    if !own_elems.contains(&own) {
                        own_elems.push(own.clone());
                    }
                    quote!(#woven::#own)
                }
            };
            let chunked = store
                .chunks
                .is_some()
                .then(|| quote!(assert!(<#ty<F>>::CHUNK == <#ty<G>>::CHUNK, #unlike);));
            alike.push(quote! {
                assert!(
                    <#ty<F>>::ROWS == <#ty<G>>::ROWS && <#ty<F>>::LAYERS == <#ty<G>>::LAYERS,
                    #unlike
                );
                let mut axis = 0;
                while axis < #rank {
                    assert!(<#ty<F>>::SHAPE[axis] == <#ty<G>>::SHAPE[axis], #unlike);
                    axis += 1;
                }
                #chunked
            });
            let (life_doc, layers) = match store.scratch {
                true => ("held within one layer of one step", quote!(1)),
                false => ("kept from one step to the next", quote!(<#name<F>>::LAYERS)),
            };
            let chunk = match &store.chunks {
                Some(chunk) => {
                    let chunk = of_facts(chunk, &woven, &mut Vec::new())?;
                    quote! {
                        /// The rows of one chunk: a kernel binds it as the table of its chunks'
                        /// addresses.
                        pub const CHUNK: u64 = #chunk;
                    }
                }
                None => quote!(),
            };
            let doc = format!("`{name}`'s `{part}.{}`: {life_doc}.", store.name);
            stored.push(quote! {
                #[doc = #doc]
                pub struct #ty<F>(::core::marker::PhantomData<F>);
                impl<F: #facts> #ty<F> {
                    /// What it holds of one row; of the whole value where its kind has no rows.
                    pub const SHAPE: [u64; #rank] = [#(#dims),*];
                    /// The size of that.
                    pub const ROW_BYTES: u64 = {
                        let (mut bytes, mut axis) =
                            (::core::mem::size_of::<#elem>() as u64, 0);
                        while axis < #rank {
                            bytes *= Self::SHAPE[axis];
                            axis += 1;
                        }
                        bytes
                    };
                    /// The rows it holds.
                    pub const ROWS: u64 = <#name<F>>::HELD;
                    /// How many of it are held: one a layer of its kind where it is kept, one
                    /// the layers share where it is scratch.
                    pub const LAYERS: u64 = #layers;
                    /// The size of one of them.
                    pub const BYTES: u64 = Self::ROWS * Self::ROW_BYTES;
                    #chunk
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
            if !store.scratch {
                kept.push(quote!(<#ty<F>>::LAYERS * <#ty<F>>::BYTES));
            }
            let field = format_ident!("{part}_{}", store.name);
            let doc = format!(
                "Where a kernel binds `{part}.{}` at `layer`: the layer's own where it is kept, \
                 the one the layers share where it is scratch.",
                store.name
            );
            // A state's buffer is its kernels' alone: it takes memory as a step reaches
            // its rows.
            let zeroed = !store.raw;
            let reaches = quote! {
                impl<F: #facts> crate::Reached for #ty<F> {
                    const LAYERS: crate::launch::Layers =
                        crate::launch::Layers::new(<#ty<F>>::LAYERS);
                    const ROWS: crate::Rows = crate::Rows::new(<#ty<F>>::ROWS);
                    const ROW: crate::launch::Bytes =
                        crate::launch::Bytes::new(<#ty<F>>::ROW_BYTES);
                    const ZEROED: bool = #zeroed;
                }
            };
            match store.chunks {
                Some(_) => {
                    stored.push(quote! {
                        #reaches

                        impl<F: #facts> crate::Chunks for #ty<F> {
                            const CHUNK: crate::launch::Bytes = crate::launch::Bytes::new(
                                <#ty<F>>::CHUNK * <#ty<F>>::ROW_BYTES,
                            );
                        }
                    });
                    fields.push(quote!(#field: crate::launch::Chunked<#ty<F>>));
                    made.push(quote!(#field: crate::launch::Chunked::hold(gpu)?));
                    reached.push(field.clone());
                    chunked_tys.push(ty.clone());
                    // The layers share a scratch buffer's one table.
                    let (taken, layer) = match store.scratch {
                        true => (quote!(_layer), quote!(crate::launch::Layer::new(0))),
                        false => (quote!(layer), quote!(layer)),
                    };
                    bound.push(quote! {
                        #[doc = #doc]
                        pub fn #field(&self, #taken: crate::launch::Layer) -> crate::launch::Address {
                            self.#field.table(#layer)
                        }
                    });
                }
                None if !(store.fixed || store.host) => {
                    // The layers share a scratch buffer, so its one place is every layer's.
                    let (taken, layer) = match store.scratch {
                        true => (quote!(_layer), quote!(crate::launch::Layer::new(0))),
                        false => (quote!(layer), quote!(layer)),
                    };
                    stored.push(reaches);
                    fields.push(quote!(#field: crate::launch::Sparse<#ty<F>>));
                    made.push(quote!(#field: crate::launch::Sparse::hold(gpu)?));
                    reached.push(field.clone());
                    bound.push(quote! {
                        #[doc = #doc]
                        pub fn #field(&self, #taken: crate::launch::Layer) -> crate::launch::Address {
                            self.#field.layer(#layer)
                        }
                    });
                }
                None => {
                    // A step's value is held once: its one place is every layer's.
                    stored.push(quote! {
                        impl<F: #facts> crate::Holds<#ty<F>> for #ty<F> {
                            const BYTES: crate::launch::Bytes =
                                crate::launch::Bytes::new(<#ty<F>>::LAYERS * <#ty<F>>::BYTES);
                        }

                        impl<F: #facts> crate::Layered<#ty<F>> for #ty<F> {
                            const AT: crate::launch::Bytes = crate::launch::Bytes::new(0);
                            const STRIDE: crate::launch::Bytes =
                                crate::launch::Bytes::new(<#ty<F>>::BYTES);
                        }
                    });
                    fields.push(quote!(#field: crate::launch::Buffer<#ty<F>>));
                    made.push(match store.fixed {
                        false => quote!(#field: crate::launch::Buffer::hold::<#ty<F>>(gpu)?),
                        // What the point fixes is placed once, here: each entry is the kind's
                        // own function of it, and nothing writes the buffer after.
                        true => quote! {
                            #field: {
                                let mut held = crate::launch::Buffer::hold::<#ty<F>>(gpu)?;
                                let each = ::core::mem::size_of::<#elem>();
                                let entries = (<#ty<F>>::BYTES as usize) / each;
                                let placed = held.bytes().chunks_exact_mut(each).take(entries);
                                for (at, entry) in placed.enumerate() {
                                    let value = <#name<F>>::#part(at as u64) as #elem;
                                    entry.copy_from_slice(&value.to_ne_bytes());
                                }
                                held
                            }
                        },
                    });
                    bound.push(quote! {
                        #[doc = #doc]
                        pub fn #field(&self, layer: crate::launch::Layer) -> crate::launch::Address {
                            self.#field.layer::<#ty<F>>(layer)
                        }
                    });
                    if store.host {
                        written_in.push((field.clone(), ty.clone(), elem.clone()));
                        let door = format_ident!("write_{field}");
                        let doc = format!(
                            "`{part}.{}`'s entries, for the host to write a step's in place: \
                             where its kernels read them.",
                            store.name
                        );
                        bound.push(quote! {
                            #[doc = #doc]
                            pub fn #door(&mut self) -> &mut [#elem] {
                                let entries = (<#ty<F>>::BYTES as usize)
                                    / ::core::mem::size_of::<#elem>();
                                &mut self.#field.entries::<#elem>()[..entries]
                            }
                        });
                    }
                }
            }
            // A part held in one buffer is bound by the part's name alone.
            if buffers.len() == 1 {
                let doc = format!("Where a kernel binds `{part}`, held in its one buffer.");
                bound.push(quote! {
                    #[doc = #doc]
                    pub fn #part(&self, layer: crate::launch::Layer) -> crate::launch::Address {
                        self.#field(layer)
                    }
                });
            }
        }
    }

    // The target's own buffers: each filled once, when the kind is held, from its entries.
    for Own {
        name: buffer,
        shape,
        elem,
        entry,
    } in &stores.own
    {
        let ty = Ident::new(
            &format!("{name}{}", type_name(&buffer.to_string())),
            buffer.span(),
        );
        let dims = (shape.iter())
            .map(|dim| of_facts(dim, &woven, &mut Vec::new()))
            .collect::<Result<Vec<_>>>()?;
        let rank = dims.len();
        let elem = crate::kernel::elem_type(elem)?;
        alike.push(quote!(assert!(<#ty<F>>::BYTES == <#ty<G>>::BYTES, #unlike);));
        // What the point fixes is placed once, when the kind is held: each entry is the
        // buffer's own function of it. One the kernels write is held as it is made, zeroed.
        let (doc, entries, held) = match entry {
            Some(entry) => {
                let at = format_ident!("at");
                let value = of_facts_at(entry, &woven, &mut Vec::new(), Some(&at))?;
                alike.push(quote! {
                    let mut at = 0;
                    while at < <#ty<F>>::BYTES / ::core::mem::size_of::<#elem>() as u64 {
                        assert!(<#ty<F>>::entry(at) == <#ty<G>>::entry(at), #unlike);
                        at += 1;
                    }
                });
                let doc = format!(
                    "`{name}`'s `{buffer}`, this target's own: what its kernels read of the \
                     point, fixed by it."
                );
                let entries = quote! {
                    /// Entry `at` of it.
                    pub const fn entry(at: u64) -> u64 {
                        #value
                    }
                };
                let held = quote! {
                    #buffer: {
                        let mut held = crate::launch::Buffer::hold::<#ty<F>>(gpu)?;
                        let each = ::core::mem::size_of::<#elem>();
                        let entries = (<#ty<F>>::BYTES as usize) / each;
                        let placed = held.bytes().chunks_exact_mut(each).take(entries);
                        for (at, entry) in placed.enumerate() {
                            let value = <#ty<F>>::entry(at as u64) as #elem;
                            entry.copy_from_slice(&value.to_ne_bytes());
                        }
                        held
                    }
                };
                (doc, entries, held)
            }
            None => {
                let doc = format!(
                    "`{name}`'s `{buffer}`, this target's own: its kernels alone write and \
                     read it, from step to step."
                );
                let held = quote!(#buffer: crate::launch::Buffer::hold::<#ty<F>>(gpu)?);
                (doc, quote!(), held)
            }
        };
        stored.push(quote! {
            #[doc = #doc]
            pub struct #ty<F>(::core::marker::PhantomData<F>);
            impl<F: #facts> #ty<F> {
                /// Its shape.
                pub const SHAPE: [u64; #rank] = [#(#dims),*];
                /// Its size.
                pub const BYTES: u64 = {
                    let (mut bytes, mut axis) = (::core::mem::size_of::<#elem>() as u64, 0);
                    while axis < #rank {
                        bytes *= Self::SHAPE[axis];
                        axis += 1;
                    }
                    bytes
                };

                #entries
            }

            impl<F: #facts> crate::Holds<#ty<F>> for #ty<F> {
                const BYTES: crate::launch::Bytes = crate::launch::Bytes::new(<#ty<F>>::BYTES);
            }

            impl<F: #facts> crate::Layered<#ty<F>> for #ty<F> {
                const AT: crate::launch::Bytes = crate::launch::Bytes::new(0);
                const STRIDE: crate::launch::Bytes = crate::launch::Bytes::new(0);
            }
        });
        fields.push(quote!(#buffer: crate::launch::Buffer<#ty<F>>));
        made.push(held);
        let doc = format!("Where a kernel binds `{buffer}`, the same at every layer.");
        bound.push(quote! {
            #[doc = #doc]
            pub fn #buffer(&self, layer: crate::launch::Layer) -> crate::launch::Address {
                self.#buffer.layer::<#ty<F>>(layer)
            }
        });
    }

    // A kind held in one buffer, which the host writes, is also held where another
    // inference's kernels write a value of its element and its size: that value is this
    // kind there, read where it was written.
    let fed = match (&written_in[..], fields.len()) {
        ([(field, ty, elem)], 1) => {
            let unlike = format!(
                "a value fed as `{name}` is of its size: what one inference returns is what \
                 the next takes"
            );
            let doc = format!(
                "`{name}` held where the kernels of another inference write the value `T`, in \
                 `from`: what that one returns as `T`, the one that takes this reads where it \
                 was written, and nothing is copied. `T` is of `{name}`'s element and its \
                 size, or this does not build."
            );
            quote! {
                #[doc = #doc]
                pub fn fed<T>(from: &crate::launch::Buffer<T::In>) -> Self
                where
                    T: crate::Placed + crate::Value<Elem = #elem>,
                {
                    const {
                        assert!(
                            T::ROWS.get() * T::COLS.get() * ::core::mem::size_of::<#elem>() as u64
                                == <#ty<F>>::LAYERS * <#ty<F>>::BYTES,
                            #unlike
                        );
                    }
                    Self {
                        #field: from.part::<T, #ty<F>>(),
                        woven: ::core::marker::PhantomData,
                    }
                }
            }
        }
        _ => quote!(),
    };

    let same_elems = match own_elems.is_empty() {
        true => quote!(),
        false => quote!(<#(#own_elems = F::#own_elems),*>),
    };
    let count = held.len();
    let holds = format_ident!("{name}Stores");
    let held_ty = format_ident!("{name}Held");
    let held_doc = format!(
        "This target's buffers of `{name}`, held: what a forward takes as its `{name}`, and \
         what a kernel that claims one binds."
    );
    let doc = format!("The buffers this target holds `{name}` in.");
    let short = format!("`{name}` has a part these buffers do not hold");
    let fixed_count = fixed.len();
    // A state is held with its first rows placed, and places the rows a step reaches: every
    // buffer's in one growth. A step's value is held whole, as it is made.
    let (mapped_field, hold, reach) = match reached.is_empty() {
        true => (
            quote!(),
            quote! {
                /// Hold each buffer on `gpu`, at the sizes the kind is woven with.
                pub fn hold(gpu: &crate::launch::Gpu) -> Result<Self, crate::launch::Failure> {
                    Ok(Self {
                        #(#made,)*
                        woven: ::core::marker::PhantomData,
                    })
                }
            },
            quote!(),
        ),
        false => (
            quote! {
                /// How far its buffers are placed, and the heaps that back them.
                mapped: crate::launch::Mapped,
            },
            quote! {
                /// Hold each buffer on `gpu`, at the sizes the kind is woven with, the rows
                /// held before any step placed.
                pub fn hold(
                    gpu: &mut crate::launch::Gpu,
                ) -> Result<Self, crate::launch::Failure> {
                    let mut held = Self {
                        #(#made,)*
                        mapped: crate::launch::Mapped::none(),
                        woven: ::core::marker::PhantomData,
                    };
                    held.reach(gpu, crate::launch::Reach::new(<#name<F>>::FIRST))?;
                    Ok(held)
                }
            },
            quote! {
                /// The rows a growth places at the least: a chunk's, where a buffer of the
                /// kind is bound by its chunks.
                const GRANULE: u64 = {
                    let mut rows = 1;
                    #(if <#chunked_tys<F>>::CHUNK > rows {
                        rows = <#chunked_tys<F>>::CHUNK;
                    })*
                    rows
                };

                /// Place the rows a step reaches, where they are not placed: every buffer's
                /// in one growth, backed by one heap, in place and wired when this returns,
                /// and zeroed where a buffer's rows read zero until a kernel writes them.
                /// No step the device still runs names a row placed here.
                pub fn reach(
                    &mut self,
                    gpu: &mut crate::launch::Gpu,
                    through: crate::launch::Reach,
                ) -> Result<(), crate::launch::Failure> {
                    let growth = self.mapped.grown(
                        through,
                        crate::Rows::new(Self::GRANULE),
                        crate::Rows::new(<#name<F>>::HELD),
                    );
                    if growth.places_none() {
                        return Ok(());
                    }
                    let tiles = crate::launch::Tiles::NONE #(+ self.#reached.tiles(&growth))*;
                    let mut placing = gpu.placing(tiles)?;
                    #(self.#reached.place(gpu, &mut placing, &growth);)*
                    gpu.place(|on| {
                        #(self.#reached.zero(on, &growth);)*
                    })?;
                    self.mapped.took(placing, growth);
                    Ok(())
                }
            },
        ),
    };
    let unwritten = format!(
        "the buffers stated `host` are those of the parts of `{name}` a step writes, each of them"
    );
    let unfixed = format!(
        "the buffers stated `fixed` are those of the parts `{name}`'s point fixes, each of them"
    );
    Ok(quote! {
        #again

        #(#stored)*

        #[doc = #doc]
        pub struct #holds<F>(::core::marker::PhantomData<F>);

        impl<F: #facts> #holds<F> {
            /// The size of what is kept from one step to the next, every layer's: what the
            /// pool holds of this kind.
            pub const KEPT: u64 = {
                // Each part held is one of the kind's, and every one of the kind's is held.
                let _ = (#(#held,)*);
                assert!(<#name<F>>::PARTS == #count, #short);
                // Each buffer stated `fixed` is of a part the kind has a function of, and
                // every part the point fixes is held in one.
                assert!(<#name<F>>::FIXED == #fixed_count, #unfixed);
                // Each buffer stated `host` is of a part a step writes, and every such part
                // is held in ones the host writes.
                assert!(<#name<F>>::WRITTEN == #written, #unwritten);
                0 #(+ #kept)*
            };
        }

        #[doc = #held_doc]
        #[repr(C)]
        pub struct #held_ty<F> {
            #(#fields,)*
            #mapped_field
            woven: ::core::marker::PhantomData<F>,
        }

        impl<F: #facts> #held_ty<F> {
            #hold

            #reach

            /// These buffers as the kind woven with `G` holds them: the same buffers, where
            /// each is the same under `G`: its element, its shape, its rows, and how many of
            /// it are held. Where one is not, this does not build: what is kept from step to
            /// step is one state at every point that steps it.
            pub fn woven<G: #facts #same_elems>(&self) -> &#held_ty<G> {
                const {
                    #(#alike)*
                }
                // SAFETY: the two types are `repr(C)` structs of the same fields in the same
                // order, each a `repr(C)` buffer whose type differs only in a marker of no
                // size, so they are laid out alike; and every const a kernel reads a buffer
                // by is the same under `G` (asserted above), so it holds under `G` what it
                // holds here.
                unsafe { &*::core::ptr::from_ref(self).cast::<#held_ty<G>>() }
            }

            #fed

            #(#bound)*
        }
    })
}

/// An expression of a kind's facts: a bare name is `NAME` of `woven`, recorded in `reads`;
/// integer literals, `+ - * /` and parentheses pass through.
fn of_facts(e: &Expr, woven: &TokenStream, reads: &mut Vec<Ident>) -> Result<TokenStream> {
    of_facts_at(e, woven, reads, None)
}

/// [`of_facts`], of one entry of a part: `entry` is the name the expression calls it by,
/// which is the entry itself.
fn of_facts_at(
    e: &Expr,
    woven: &TokenStream,
    reads: &mut Vec<Ident>,
    entry: Option<&Ident>,
) -> Result<TokenStream> {
    match e {
        Expr::Path(p) if entry.is_some_and(|entry| p.path.is_ident(entry)) => Ok(quote!(#p)),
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
            let inner = of_facts_at(&inner.expr, woven, reads, entry)?;
            Ok(quote!((#inner)))
        }
        // A call of a const fn the invoking crate names by its path.
        Expr::Call(call) if matches!(&*call.func, Expr::Path(p) if p.qself.is_none() && p.path.segments.len() > 1) =>
        {
            let func = &call.func;
            let args = (call.args.iter())
                .map(|arg| of_facts_at(arg, woven, reads, entry))
                .collect::<Result<Vec<_>>>()?;
            Ok(quote!(#func(#(#args),*)))
        }
        Expr::Binary(b)
            if matches!(
                b.op,
                syn::BinOp::Add(_) | syn::BinOp::Sub(_) | syn::BinOp::Mul(_) | syn::BinOp::Div(_)
            ) =>
        {
            let (lhs, rhs) = (
                of_facts_at(&b.left, woven, reads, entry)?,
                of_facts_at(&b.right, woven, reads, entry)?,
            );
            let op = &b.op;
            Ok(quote!(#lhs #op #rhs))
        }
        other => Err(Error::new_spanned(
            other,
            "an extent is a name, a const's path, an integer, `+ - * /` over them, or a call \
             of a `const fn` by its path",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(tokens: TokenStream) -> String {
        expand(tokens)
            .expect_err("the declaration is refused")
            .to_string()
    }

    /// Only a step's value has a part its point fixes: a state's parts are what steps write.
    #[test]
    fn a_states_part_is_never_fixed_by_the_point() {
        let fixed = expand(quote! {
            Blocks: Step { parts: { bounds: [sequences + 1] = at * tokens / sequences } }
        })
        .expect("a step's part the point fixes")
        .to_string();
        assert!(fixed.contains("pub const fn bounds (at : u64) -> u64"));
        assert!(fixed.contains("pub const FIXED : usize = 1usize"));
        let refused = said(quote! {
            Kv: Rows {
                layers: num_hidden_layers,
                elem: act,
                parts: { keys: [head_dim] = at },
                paging: { page: page_rows, sequence: sequence_pages },
                storage: Narrowest,
                retention: All,
                rollback: Truncate,
            }
        });
        assert!(refused.contains("only a `Step` states a part the point fixes"));
    }

    /// The host's door is on a kept, unchunked buffer, and on every buffer of its part.
    #[test]
    fn the_host_writes_whole_parts() {
        let refused = said(quote! {
            stores of Tokens { ids: { host ids: [tokens] of u32, other: [tokens] of u32 } }
        });
        assert!(refused.contains("the host writes `ids` each step"));
        let held = expand(quote! { stores of Tokens { ids: { host ids: [tokens] of u32 } } })
            .expect("a step's buffer")
            .to_string();
        assert!(held.contains("pub fn write_ids_ids (& mut self) -> & mut [u32]"));
    }

    /// A kind the host writes in one buffer is also held where another inference's kernels
    /// write it; one held in several buffers, or in one no step writes, is not.
    #[test]
    fn a_kind_of_one_written_buffer_is_fed() {
        let held = expand(quote! { stores of Tokens { ids: { host ids: [tokens] of u32 } } })
            .expect("a step's buffer")
            .to_string();
        assert!(
            held.contains(
                "pub fn fed < T > (from : & crate :: launch :: Buffer < T :: In >) -> Self"
            )
        );
        assert!(held.contains("T : crate :: Placed + crate :: Value < Elem = u32 >"));
        let several = expand(quote! {
            stores of Blocks {
                pages: { host table: [sequences, sequence_pages] of u32 },
                used: { host rows: [sequences] of u32 },
                bounds: { fixed rows: [sequences + 1] of u32 },
                spans: { host ids: [sequence_pages, page_rows] of u32 },
            }
        })
        .expect("a step's buffers")
        .to_string();
        assert!(!several.contains("pub fn fed"));
    }

    /// A fixed buffer is its part's alone, of whole numbers, kept and unchunked.
    #[test]
    fn a_fixed_buffer_is_its_parts_one_buffer() {
        let refused = said(quote! {
            stores of Blocks { bounds: { fixed rows: [sequences + 1] of f32 } }
        });
        assert!(refused.contains("`bounds` is fixed by the point"));
        let refused = said(quote! {
            stores of Blocks {
                bounds: { fixed rows: [sequences + 1] of u32, more: [sequences] of u32 },
            }
        });
        assert!(refused.contains("`bounds` is fixed by the point"));
    }

    /// A target's own buffer is fixed by the point, entry by entry, and has no door.
    #[test]
    fn a_targets_own_buffer_is_fixed_by_the_point() {
        let held = expand(quote! {
            stores of Sampling {
                rows: { host indices: [sequences] of u32 },
                fixed consts: [2] of u32 = crate::consts(at, drawn),
            }
        })
        .expect("a buffer of the target's own")
        .to_string();
        assert!(held.contains("pub struct SamplingConsts"));
        assert!(held.contains("crate :: consts (at , < F as SamplingFacts > :: DRAWN)"));
        assert!(held.contains("pub fn consts (& self"));
        assert!(!held.contains("write_consts"));
        let refused = said(quote! {
            stores of Sampling {
                rows: { host indices: [sequences] of u32 },
                fixed consts: [2] of f32 = at,
            }
        });
        assert!(refused.contains("`consts` is fixed by the point"));
        let refused = said(quote! {
            stores of Sampling {
                rows: { host indices: [sequences] of u32 },
                fixed rows: [2] of u32 = at,
            }
        });
        assert!(refused.contains("`rows` is stated twice"));
        // One its kernels write has no entries and no door either.
        let held = expand(quote! {
            stores of Sampling {
                rows: { host indices: [sequences] of u32 },
                own seen: [drawn, vocab_size] of u32,
            }
        })
        .expect("a buffer of the target's kernels")
        .to_string();
        assert!(held.contains("pub struct SamplingSeen"));
        assert!(!held.contains("fn entry"));
        assert!(!held.contains("write_seen"));
    }

    /// A step's ids are of a vocabulary where it states one; a state's rows are no ids.
    #[test]
    fn a_step_states_the_vocabulary_of_its_ids() {
        let stated = expand(quote! {
            Sampling: Step { vocabulary: vocab_size, parts: { rows: [sequences] } }
        })
        .expect("a step's vocabulary")
        .to_string();
        assert!(stated.contains("pub const VOCABULARY : u64 = F :: VOCAB_SIZE"));
        assert!(stated.contains("const VOCAB_SIZE : u64"));
        let unstated = expand(quote! { Tokens: Step { parts: { ids: [tokens] } } })
            .expect("a step")
            .to_string();
        assert!(!unstated.contains("VOCABULARY"));
        let refused = said(quote! {
            Kv: Rows {
                layers: num_hidden_layers,
                elem: act,
                vocabulary: vocab_size,
                parts: { keys: [head_dim] },
                storage: Narrowest,
                rollback: Truncate,
            }
        });
        assert!(refused.contains("only a `Step` states the `vocabulary`"));
    }
}
