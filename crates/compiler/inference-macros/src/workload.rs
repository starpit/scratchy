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
//! - `TOKENS: [..] cover FewestRowsAStepAs(32)` also states how a count of the axis is run
//!   as steps at its rungs, as the objective of an optimisation solved here, at expansion:
//!   the steps that run the fewest rows, a step counted as so many rows more (what a step
//!   costs whatever its rows). A step is exactly a rung. One wider than what is left runs
//!   over what came before it too, where the target's kernels run a row again without
//!   writing it; where nothing came before, the count is run by rungs no wider than it;
//! - `SEQUENCES` is an axis the target states no rungs of;
//! - `PAGE_ROWS = 16` is the same at every point, and may be an expression of the axes.
//!
//! It emits the target's `Workload` trait with one const per fact, the point type
//! `Step<const TOKENS: u64, const SEQUENCES: u64, const SEQUENCE_PAGES: u64>` over its axes in
//! the order stated, which implements it, and each axis's rungs as `TOKENS_RUNGS` and, as
//! literals, by the macro `tokens_rungs!`. An axis that states its cover has, for each count
//! up to its widest rung, the rung of the first step that runs it: `TOKENS_COVER_WITHIN`
//! among the rungs no wider than the count, and `TOKENS_COVER_AMONG` among them all.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::{Error, Expr, Ident, LitInt, Result, Token, braced, bracketed, parenthesized};

/// How a fact of a point is stated.
enum Fact {
    /// An axis, and the rungs the target states of it, if any, with how many rows a step is
    /// counted as beside its own where the target states how a count is covered.
    Axis(Option<Vec<LitInt>>, Option<u64>),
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
                let cover = match body.peek(Ident) {
                    true => Some(cover(&body)?),
                    false => None,
                };
                Fact::Axis(Some(rungs), cover)
            } else if body.peek(Token![=]) {
                body.parse::<Token![=]>()?;
                Fact::Fixed(body.parse()?)
            } else {
                Fact::Axis(None, None)
            };
            facts.push((fact, stated));
            if !body.is_empty() {
                body.parse::<Token![,]>()?;
            }
        }
        if !facts.iter().any(|(_, fact)| matches!(fact, Fact::Axis(..))) {
            return Err(Error::new(name.span(), format!("`{name}` states no axis")));
        }
        Ok(Self { name, facts })
    }
}

/// `cover FewestRowsAStepAs(n)`: the objective a count of the axis is covered under, as the
/// rows a step is counted as beside its own.
fn cover(body: ParseStream) -> Result<u64> {
    let word: Ident = body.parse()?;
    if word != "cover" {
        return Err(Error::new(word.span(), "expected `cover <objective>`"));
    }
    let objective: Ident = body.parse()?;
    if objective != "FewestRowsAStepAs" {
        return Err(Error::new(
            objective.span(),
            "the objective is `FewestRowsAStepAs(rows)`",
        ));
    }
    let rows;
    parenthesized!(rows in body);
    rows.parse::<LitInt>()?.base10_parse()
}

/// For each count up to the widest rung, the rung of the first step of its cheapest cover:
/// among covers of rungs no wider than what is left (the first of the two lists), and among
/// those whose last step may be the rung next wider than what is left (the second). A cover
/// costs the rows its steps run and `a_step` rows more a step; of two that cost the same, the
/// one whose first step is wider. A count no rung is narrow enough for has no cover within,
/// and its entry is 0.
pub(crate) fn covers(rungs: &[u64], a_step: u64) -> (Vec<u64>, Vec<u64>) {
    let widest = rungs.last().map_or(0, |widest| *widest as usize);
    // The cost of a count's cheapest cover, and its first step's rung.
    let mut within = vec![(0u64, 0u64); widest + 1];
    let mut among = vec![(0u64, 0u64); widest + 1];
    for count in 1..=widest {
        let (mut cheapest, mut cheapest_among) = ((u64::MAX, 0u64), (u64::MAX, 0u64));
        for rung in rungs.iter().filter(|rung| **rung as usize <= count) {
            let left = count - *rung as usize;
            let step = rung + a_step;
            let cost = step.saturating_add(within[left].0);
            if cost <= cheapest.0 {
                cheapest = (cost, *rung);
            }
            let cost = step.saturating_add(among[left].0);
            if cost <= cheapest_among.0 {
                cheapest_among = (cost, *rung);
            }
        }
        if let Some(rung) = rungs.iter().find(|rung| **rung as usize > count)
            && rung + a_step < cheapest_among.0
        {
            cheapest_among = (rung + a_step, *rung);
        }
        within[count] = cheapest;
        among[count] = cheapest_among;
    }
    let first = |covers: &[(u64, u64)]| covers.iter().map(|(_, rung)| *rung).collect();
    (first(&within), first(&among))
}

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    let Decl { name, facts } = syn::parse2(input)?;
    let declared = facts.iter().map(|(fact, _)| {
        let doc = format!("The point's `{fact}`.");
        quote!(#[doc = #doc] const #fact: u64;)
    });
    let axes: Vec<&Ident> = (facts.iter())
        .filter(|(_, fact)| matches!(fact, Fact::Axis(..)))
        .map(|(axis, _)| axis)
        .collect();
    let stated = facts.iter().map(|(fact, stated)| match stated {
        Fact::Axis(..) => quote!(const #fact: u64 = #fact;),
        Fact::Fixed(value) => quote!(const #fact: u64 = #value;),
    });
    let rungs = facts.iter().filter_map(|(axis, stated)| {
        let Fact::Axis(Some(rungs), cover) = stated else {
            return None;
        };
        let cover = cover.map(|a_step| {
            let widths: Vec<u64> = (rungs.iter())
                .map(|rung| rung.base10_parse().unwrap_or(0))
                .collect();
            let (within, among) = covers(&widths, a_step);
            let counts = within.len();
            let (within_table, among_table) = (
                format_ident!("{axis}_COVER_WITHIN"),
                format_ident!("{axis}_COVER_AMONG"),
            );
            let within_doc = format!(
                "How a count of `{axis}` is run as steps at its rungs, each no wider than what \
                 is left: for each count up to the widest rung, the rung of the first step. \
                 The cover that runs the fewest rows, a step counted as {a_step} rows more."
            );
            let among_doc = format!(
                "How a count of `{axis}` is run as steps at its rungs, where the last may be \
                 the rung next wider than what is left, run over what came before it too: for \
                 each count up to the widest rung, the rung of the first step. The cover that \
                 runs the fewest rows, a step counted as {a_step} rows more."
            );
            quote! {
                #[doc = #within_doc]
                pub const #within_table: [u64; #counts] = [#(#within),*];

                #[doc = #among_doc]
                pub const #among_table: [u64; #counts] = [#(#among),*];
            }
        });
        let (list, count) = (format_ident!("{axis}_RUNGS"), rungs.len());
        let doc = format!("The rungs of `{axis}` the target runs at.");
        let each = format_ident!("{}", list.to_string().to_lowercase());
        let each_doc = format!(
            "The rungs of `{axis}`, as literals, ascending: `{each}! {{ visit! {{ with }} }}` is \
             `visit! {{ with R.. }}`. A build's instantiations are named with it."
        );
        let d = proc_macro2::Punct::new('$', proc_macro2::Spacing::Alone);
        Some(quote! {
            #[doc = #doc]
            pub const #list: [u64; #count] = [#(#rungs),*];

            #cover

            #[doc = #each_doc]
            #[macro_export]
            macro_rules! #each {
                (#d (#d visit:tt)::+ ! { #d (#d with:tt)* }) => {
                    #d (#d visit)::+! { #d (#d with)* #(#rungs)* }
                };
            }
        })
    });
    // The point what is kept from step to step is held at: an axis with rungs is a step's,
    // and is at its first there; the others are the point's own.
    let kept = facts.iter().filter_map(|(axis, stated)| match stated {
        Fact::Axis(Some(rungs), _) => rungs.first().map(|first| quote!(#first)),
        Fact::Axis(None, _) => Some(quote!(#axis)),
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

#[cfg(test)]
mod tests {
    use super::covers;

    /// Metal's rungs, a step counted as 32 rows: the first step of each count's cover.
    #[test]
    fn a_count_is_covered_by_the_steps_that_cost_the_least() {
        let rungs = [1, 2, 4, 8, 64, 512];
        let (within, among) = covers(&rungs, 32);
        // A rung's own count is one step of it, either way.
        for rung in rungs {
            assert_eq!(within[rung as usize], rung);
            assert_eq!(among[rung as usize], rung);
        }
        // Five rows: 4 then 1 within them (70), or the rung of 8 over three held rows (40).
        assert_eq!((within[5], among[5]), (4, 8));
        // Nine rows: 8 then 1 (73), cheaper than the rung of 64 over 55 held rows (96).
        assert_eq!((within[9], among[9]), (8, 8));
        // Sixty-three rows: seven of 8, then 4, 2, 1 within them, or the rung of 64 once.
        assert_eq!((within[63], among[63]), (8, 64));
        // Sixty-five: 64 then 1 (129), cheaper than the rung of 512 once (544).
        assert_eq!((within[65], among[65]), (64, 64));
        // Four hundred: six of 64 and two of 8 (656), dearer than the rung of 512 once.
        assert_eq!((within[400], among[400]), (64, 512));
    }

    /// Where no rung is one row, a count narrower than every rung has no cover within.
    #[test]
    fn a_count_narrower_than_every_rung_is_covered_by_the_narrowest_over_what_is_held() {
        let (within, among) = covers(&[4, 8], 32);
        assert_eq!((within[3], among[3]), (0, 4));
        assert_eq!((within[4], among[4]), (4, 4));
    }
}
