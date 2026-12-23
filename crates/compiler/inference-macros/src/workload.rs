// SPDX-License-Identifier: Apache-2.0
//! `workload!`: the shapes a target runs an inference at.
//!
//! ```text
//! workload! {
//!     Step {
//!         TOKENS: [1, 2, 4, 8, 64, 512, 1024, 2048, 4096],
//!         SEQUENCES,
//!         SEQUENCE_PAGES,
//!         PAGE_ROWS = 16,
//!     }
//! }
//! ```
//!
//! A target states it once. Each line is a fact of a point, a count:
//! - `TOKENS: [..]` is an axis with the target's rungs, ascending: a point is at one of them;
//! - `SEQUENCES` is an axis the target states no rungs of;
//! - `PAGE_ROWS = 16` is the same at every point, and may be an expression of the axes.
//!
//! It emits the target's `Workload` trait with one const per fact, the point type
//! `Step<const TOKENS: u64, const SEQUENCES: u64, const SEQUENCE_PAGES: u64>` over its axes in
//! the order stated, which implements it, and each axis's rungs as `TOKENS_RUNGS` and, a
//! literal each, by the macro `tokens_rungs!`.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::{Error, Expr, Ident, LitInt, Result, Token, braced, bracketed};

/// How a fact of a point is stated.
enum Fact {
    /// An axis, and the rungs the target states of it, if any.
    Axis(Option<Vec<LitInt>>),
    /// The same at every point.
    Fixed(Expr),
}

struct Decl {
    name: Ident,
    facts: Vec<(Ident, Fact)>,
}

impl Parse for Decl {
    fn parse(input: ParseStream) -> Result<Self> {
        let name: Ident = input.parse()?;
        let body;
        braced!(body in input);
        let mut facts: Vec<(Ident, Fact)> = Vec::new();
        while !body.is_empty() {
            let fact: Ident = body.parse()?;
            if facts.iter().any(|(seen, _)| *seen == fact) {
                return Err(Error::new(fact.span(), format!("`{fact}` is stated twice")));
            }
            let stated = if body.peek(Token![:]) {
                body.parse::<Token![:]>()?;
                let list;
                bracketed!(list in body);
                let rungs: Vec<LitInt> = (list.parse_terminated(LitInt::parse, Token![,])?)
                    .into_iter()
                    .collect();
                if rungs.is_empty() {
                    return Err(Error::new(fact.span(), format!("`{fact}` states no rung")));
                }
                let mut below: Option<u64> = None;
                for rung in &rungs {
                    let at: u64 = rung.base10_parse()?;
                    if let Some(below) = below.filter(|below| at <= *below) {
                        return Err(Error::new(
                            rung.span(),
                            format!("`{fact}`'s rungs ascend: {at} follows {below}"),
                        ));
                    }
                    below = Some(at);
                }
                Fact::Axis(Some(rungs))
            } else if body.peek(Token![=]) {
                body.parse::<Token![=]>()?;
                Fact::Fixed(body.parse()?)
            } else {
                Fact::Axis(None)
            };
            facts.push((fact, stated));
            if !body.is_empty() {
                body.parse::<Token![,]>()?;
            }
        }
        if !facts.iter().any(|(_, fact)| matches!(fact, Fact::Axis(_))) {
            return Err(Error::new(name.span(), format!("`{name}` states no axis")));
        }
        Ok(Self { name, facts })
    }
}

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    let Decl { name, facts } = syn::parse2(input)?;
    let declared = facts.iter().map(|(fact, _)| {
        let doc = format!("The point's `{fact}`.");
        quote!(#[doc = #doc] const #fact: u64;)
    });
    let axes: Vec<&Ident> = (facts.iter())
        .filter(|(_, fact)| matches!(fact, Fact::Axis(_)))
        .map(|(axis, _)| axis)
        .collect();
    let stated = facts.iter().map(|(fact, stated)| match stated {
        Fact::Axis(_) => quote!(const #fact: u64 = #fact;),
        Fact::Fixed(value) => quote!(const #fact: u64 = #value;),
    });
    let rungs = facts.iter().filter_map(|(axis, stated)| {
        let Fact::Axis(Some(rungs)) = stated else {
            return None;
        };
        let (list, count) = (format_ident!("{axis}_RUNGS"), rungs.len());
        let doc = format!("The rungs of `{axis}` the target runs at.");
        let each = format_ident!("{}", list.to_string().to_lowercase());
        let each_doc = format!(
            "Each rung of `{axis}`, as a literal: `{each}! {{ visit! {{ with }} }}` is \
             `visit! {{ with R }}` once a rung `R`. A build's instantiations are named with it."
        );
        let d = proc_macro2::Punct::new('$', proc_macro2::Spacing::Alone);
        Some(quote! {
            #[doc = #doc]
            pub const #list: [u64; #count] = [#(#rungs),*];

            #[doc = #each_doc]
            #[macro_export]
            macro_rules! #each {
                (#d (#d visit:tt)::+ ! { #d (#d with:tt)* }) => {
                    #(#d (#d visit)::+! { #d (#d with)* #rungs })*
                };
            }
        })
    });
    // The point what is kept from step to step is held at: an axis with rungs is a step's,
    // and is at its first there; the others are the point's own.
    let kept = facts.iter().filter_map(|(axis, stated)| match stated {
        Fact::Axis(Some(rungs)) => rungs.first().map(|first| quote!(#first)),
        Fact::Axis(None) => Some(quote!(#axis)),
        Fact::Fixed(_) => None,
    });
    let doc = format!("A point of the target's workload: `{name}` at one value of each axis.");
    Ok(quote! {
        /// The target's workload: the facts of a point an inference runs at.
        pub trait Workload {
            #(#declared)*

            /// The point what is kept from step to step is held at: this one with each axis
            /// that has rungs at its first, so every rung of a step shares what is kept. A
            /// kind kept across steps is the same there as here, or it does not build.
            type Kept: Workload;
        }

        #[doc = #doc]
        pub struct #name<#(const #axes: u64),*>;

        impl<#(const #axes: u64),*> Workload for #name<#(#axes),*> {
            #(#stated)*

            type Kept = #name<#(#kept),*>;
        }

        #(#rungs)*
    })
}

/// The facts of a point, by name, as the one `workload!` of the Rust files under `dir` states
/// them.
pub(crate) fn facts(dir: &std::path::Path) -> Result<Vec<Ident>> {
    let mut stated = crate::scan::invocations(dir, "workload")?;
    let (Some(written), true) = (stated.pop(), stated.is_empty()) else {
        return Err(crate::scan::within(dir, "a target states one `workload!`"));
    };
    let decl: Decl =
        syn::parse2(written.tokens).map_err(|e| crate::scan::within(&written.file, e))?;
    Ok(decl.facts.into_iter().map(|(fact, _)| fact).collect())
}
