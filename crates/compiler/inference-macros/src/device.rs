// SPDX-License-Identifier: Apache-2.0
//! `device!`: one chip and its hardware facts.
//!
//! ```text
//! device! {
//!     AppleGpu<const GEN: u32, const ULTRA: bool> {
//!         SIMD: u64 = 32,
//!         MAX_THREADS: u64 = 1024,
//!         NAX: bool = GEN >= 17,
//!     }
//! }
//! ```
//!
//! Emits the device type, and the target's `Device` trait with one const per fact, which the
//! type implements with the declared expressions. A fact may be an expression of the type's
//! const parameters.

use proc_macro2::TokenStream;
use quote::quote;
use syn::parse::{Parse, ParseStream};
use syn::{Error, Expr, Generics, Ident, Result, Token, Type, braced};

struct Decl {
    name: Ident,
    generics: Generics,
    facts: Vec<(Ident, Type, Expr)>,
}

impl Parse for Decl {
    fn parse(input: ParseStream) -> Result<Self> {
        let name: Ident = input.parse()?;
        let generics: Generics = input.parse()?;
        let body;
        braced!(body in input);
        let mut facts: Vec<(Ident, Type, Expr)> = Vec::new();
        while !body.is_empty() {
            let fact: Ident = body.parse()?;
            if facts.iter().any(|(seen, ..)| *seen == fact) {
                return Err(Error::new(fact.span(), format!("`{fact}` is stated twice")));
            }
            body.parse::<Token![:]>()?;
            let ty: Type = body.parse()?;
            body.parse::<Token![=]>()?;
            let value: Expr = body.parse()?;
            facts.push((fact, ty, value));
            if !body.is_empty() {
                body.parse::<Token![,]>()?;
            }
        }
        if facts.is_empty() {
            return Err(Error::new(name.span(), format!("`{name}` states no fact")));
        }
        Ok(Self {
            name,
            generics,
            facts,
        })
    }
}

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    let Decl {
        name,
        generics,
        facts,
    } = syn::parse2(input)?;
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let declared = facts.iter().map(|(fact, ty, _)| {
        let doc = format!("The device's `{fact}`.");
        quote!(#[doc = #doc] const #fact: #ty;)
    });
    let stated = facts
        .iter()
        .map(|(fact, ty, value)| quote!(const #fact: #ty = #value;));
    let doc = format!("The device `{name}`.");
    Ok(quote! {
        /// The target's device: its hardware facts.
        pub trait Device {
            #(#declared)*
        }

        #[doc = #doc]
        pub struct #name #generics;

        impl #impl_generics Device for #name #ty_generics #where_clause {
            #(#stated)*
        }
    })
}
