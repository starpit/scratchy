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
//! `Kv` becomes `Kv<C>`, a type over the arch's `Checkpoint` (the trait in scope where the macro
//! is invoked) implementing `scratchy_inference::state::State`. Its kind, storage, retention
//! and rollback are the vocabulary types of that module. Each part's shape (one row's for
//! `Rows`, the whole value's for `Fixed`) is a const named after the part. In `layers` and in a
//! shape, a bare name is a const of the checkpoint, `C::NAME`.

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
    retention: Ident,
    rollback: Ident,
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
            retention: retention.ok_or_else(|| need("retention"))?,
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
        retention,
        rollback,
        ..
    } = &decl;
    let layers = of_checkpoint(&decl.layers)?;
    let doc = format!("The state `{name}`, of a checkpoint `C`.");

    let mut parts = Vec::new();
    for (part, shape) in &decl.parts {
        let ident = format_ident!("{}", part.to_string().to_uppercase(), span = part.span());
        let dims = shape
            .iter()
            .map(of_checkpoint)
            .collect::<Result<Vec<_>>>()?;
        let rank = dims.len();
        let doc = format!("Part `{part}`'s shape.");
        parts.push(quote! {
            #[doc = #doc]
            pub const #ident: [::scratchy_inference::Extent; #rank] =
                [#(::scratchy_inference::Extent::new(#dims)),*];
        });
    }

    Ok(quote! {
        #[doc = #doc]
        pub struct #name<C>(::core::marker::PhantomData<C>);

        impl<C: Checkpoint> ::scratchy_inference::state::State for #name<C> {
            type Kind = ::scratchy_inference::state::#kind;
            type Storage = ::scratchy_inference::state::#storage;
            type Retention = ::scratchy_inference::state::#retention;
            type Rollback = ::scratchy_inference::state::#rollback;
            const LAYERS: ::scratchy_inference::Layers = ::scratchy_inference::Layers::new(#layers);
        }

        impl<C: Checkpoint> #name<C> {
            #(#parts)*
        }
    })
}

/// An expression of the checkpoint: a bare name is `C::NAME`; integer literals, `+ - * /` and
/// parentheses pass through.
fn of_checkpoint(e: &Expr) -> Result<TokenStream> {
    match e {
        Expr::Path(p) if p.qself.is_none() && p.path.get_ident().is_some() => {
            let name = &p.path.segments[0].ident;
            let konst = Ident::new(&name.to_string().to_uppercase(), name.span());
            Ok(quote!(C::#konst))
        }
        Expr::Lit(lit) if matches!(lit.lit, syn::Lit::Int(_)) => Ok(quote!(#lit)),
        Expr::Paren(inner) => {
            let inner = of_checkpoint(&inner.expr)?;
            Ok(quote!((#inner)))
        }
        Expr::Binary(b)
            if matches!(
                b.op,
                syn::BinOp::Add(_) | syn::BinOp::Sub(_) | syn::BinOp::Mul(_) | syn::BinOp::Div(_)
            ) =>
        {
            let (lhs, op, rhs) = (of_checkpoint(&b.left)?, &b.op, of_checkpoint(&b.right)?);
            Ok(quote!(#lhs #op #rhs))
        }
        other => Err(Error::new_spanned(
            other,
            "a state's extent is a checkpoint name, an integer, or `+ - * /` over them",
        )),
    }
}
