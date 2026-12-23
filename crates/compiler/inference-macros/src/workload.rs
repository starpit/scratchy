// SPDX-License-Identifier: Apache-2.0
//! `workload!`: the shapes a target runs an inference at.
//!
//! ```text
//! workload! {
//!     Step {
//!         TOKENS: [1, 2, 4, 8, 64, 512, 1024, 2048, 4096],
//!         LIVE: [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
//!             of TOKENS cover FewestRows,
//!         SEQUENCES,
//!         SEQUENCE_PAGES,
//!         PAGE_ROWS = 16,
//!     }
//! }
//! ```
//!
//! A target states it once. Each line is a fact of a point, a count:
//! - `TOKENS: [..]` is an axis with the target's rungs, ascending: a point is at one of them;
//! - `LIVE: [..] of TOKENS` is an axis that counts the rows of another a step runs. A point's
//!   `LIVE` lies in its `TOKENS`: above the rung of `TOKENS` below, and no more than
//!   `TOKENS`. A point elsewhere does not build. Every rung of `TOKENS` is one of `LIVE`'s;
//! - `cover FewestRows`, on such an axis, states how a count of rows is run, as the
//!   objective it is chosen under: as one step, at the narrowest rung of `TOKENS` that holds
//!   the count, of the fewest rows, which is the narrowest rung of `LIVE` that holds it. The
//!   rung of `TOKENS` a count runs at is so no outcome of the cover: what a target picks by
//!   a point's `TOKENS`, its kernels, is the same whatever rungs `LIVE` has. A step of more
//!   rows than the count runs rows beside them too, which the target's kernels run without
//!   writing: those that came before, and where they are too few, rows past the last;
//! - `SEQUENCES` is an axis the target states no rungs of;
//! - `PAGE_ROWS = 16` is the same at every point, and may be an expression of the axes.
//!
//! It emits the target's `Workload` trait with one const per fact, the point type
//! `Step<const TOKENS: u64, const LIVE: u64, const SEQUENCES: u64, const SEQUENCE_PAGES: u64>`
//! over its axes in the order stated, which implements it, and each axis's rungs as
//! `TOKENS_RUNGS` and, as literals, by the macro `tokens_rungs!`. The macro of an axis of
//! another gives each rung with the other's it lies in, `(64 16)`. An axis that states its
//! cover has, for each count up to its widest rung, the rung of the step that runs it:
//! `LIVE_COVER`.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::{Error, Expr, Ident, LitInt, Result, Token, braced, bracketed};

/// How a fact of a point is stated.
enum Fact {
    /// An axis, and the rungs the target states of it, if any, with the axis whose rows it
    /// counts those run of, where it does.
    Axis(Option<Vec<LitInt>>, Option<Ident>),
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
                let of = match body.peek(Ident) {
                    true => Some(of(&body)?),
                    false => None,
                };
                Fact::Axis(Some(rungs), of)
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
        // An axis of another counts the rows of one with rungs, each of which it has too.
        for (axis, stated) in &facts {
            let Fact::Axis(Some(rungs), Some(of)) = stated else {
                continue;
            };
            let Some((_, Fact::Axis(Some(held_in), None))) =
                facts.iter().find(|(fact, _)| fact == of)
            else {
                return Err(Error::new(
                    of.span(),
                    format!("`{axis}` is of an axis with rungs of its own, stated before it"),
                ));
            };
            let stated: Vec<u64> = rungs.iter().map(at).collect();
            if let Some(missing) = held_in.iter().find(|rung| !stated.contains(&at(rung))) {
                return Err(Error::new(
                    missing.span(),
                    format!(
                        "`{of}`'s rung of {missing} is no rung of `{axis}`: a count of rows no \
                         wider than it would run at a wider rung of `{of}`"
                    ),
                ));
            }
            if stated.last() != held_in.last().map(at).as_ref() {
                return Err(Error::new(
                    axis.span(),
                    format!("`{axis}`'s widest rung is `{of}`'s"),
                ));
            }
        }
        Ok(Self { name, facts })
    }
}

/// A rung's count.
fn at(rung: &LitInt) -> u64 {
    rung.base10_parse().unwrap_or(0)
}

/// `of AXIS cover FewestRows`: the axis whose rows this one counts those run of, and the
/// objective a count of rows is run under.
fn of(body: ParseStream) -> Result<Ident> {
    let word: Ident = body.parse()?;
    if word != "of" {
        return Err(Error::new(
            word.span(),
            "expected `of <axis> cover FewestRows`",
        ));
    }
    let of: Ident = body.parse()?;
    let (word, objective): (Ident, Ident) = (body.parse()?, body.parse()?);
    if word != "cover" || objective != "FewestRows" {
        return Err(Error::new(
            objective.span(),
            "the objective is `cover FewestRows`",
        ));
    }
    Ok(of)
}

/// For each count up to the widest rung, the narrowest rung that holds it.
pub(crate) fn covered(rungs: &[u64]) -> Vec<u64> {
    let widest = rungs.last().copied().unwrap_or(0);
    (0..=widest)
        .map(|count| *rungs.iter().find(|rung| **rung >= count).unwrap_or(&widest))
        .collect()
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
        // A point's count of the rows of another axis lies in its rung of that axis.
        Fact::Axis(_, Some(of)) => {
            let rungs = format_ident!("{of}_RUNGS");
            let message = format!(
                "a point's `{fact}` lies in its `{of}`: above the rung of `{of}` below, and no \
                 more than `{of}`"
            );
            quote! {
                const #fact: u64 = {
                    let mut below = 0;
                    let mut rung = 0;
                    while rung < #rungs.len() {
                        if #rungs[rung] < #of {
                            below = #rungs[rung];
                        }
                        rung += 1;
                    }
                    assert!(below < #fact && #fact <= #of, #message);
                    #fact
                };
            }
        }
        Fact::Axis(..) => quote!(const #fact: u64 = #fact;),
        Fact::Fixed(value) => quote!(const #fact: u64 = #value;),
    });
    let rungs = facts.iter().filter_map(|(axis, stated)| {
        let Fact::Axis(Some(rungs), of) = stated else {
            return None;
        };
        let widths: Vec<u64> = rungs.iter().map(at).collect();
        // The rungs of the axis this one counts rows of, where it does.
        let held_in = of.as_ref().and_then(|of| {
            facts.iter().find_map(|(fact, stated)| match stated {
                Fact::Axis(Some(rungs), _) if fact == of => {
                    Some(rungs.iter().map(at).collect::<Vec<u64>>())
                }
                _ => None,
            })
        });
        let cover = of.as_ref().map(|of| {
            let cover = covered(&widths);
            let (table, counts) = (format_ident!("{axis}_COVER"), cover.len());
            let doc = format!(
                "How a count of rows is run: for each count up to the widest rung, the rung of \
                 `{axis}` of the one step that runs it, the narrowest that holds it, at the \
                 narrowest rung of `{of}` that does. A rung wider than the count runs rows \
                 beside them too."
            );
            quote! {
                #[doc = #doc]
                pub const #table: [u64; #counts] = [#(#cover),*];
            }
        });
        let (list, count) = (format_ident!("{axis}_RUNGS"), rungs.len());
        let doc = format!("The rungs of `{axis}` the target runs at.");
        let each = format_ident!("{}", list.to_string().to_lowercase());
        let d = proc_macro2::Punct::new('$', proc_macro2::Spacing::Alone);
        // An axis of another gives each rung with the other's it lies in.
        let (each_doc, with) = match &held_in {
            Some(held_in) => {
                let within = widths.iter().map(|rung| {
                    let within = held_in.iter().find(|held| *held >= rung).unwrap_or(rung);
                    proc_macro2::Literal::u64_unsuffixed(*within)
                });
                (
                    format!(
                        "The rungs of `{axis}`, each after the rung it lies in, as literals, \
                         ascending: `{each}! {{ visit! {{ with }} }}` is `visit! {{ with (W R).. \
                         }}`. A build's instantiations are named with it."
                    ),
                    quote!(#((#within #rungs))*),
                )
            }
            None => (
                format!(
                    "The rungs of `{axis}`, as literals, ascending: `{each}! {{ visit! {{ with }} \
                     }}` is `visit! {{ with R.. }}`."
                ),
                quote!(#(#rungs)*),
            ),
        };
        Some(quote! {
            #[doc = #doc]
            pub const #list: [u64; #count] = [#(#rungs),*];

            #cover

            #[doc = #each_doc]
            #[macro_export]
            macro_rules! #each {
                (#d (#d visit:tt)::+ ! { #d (#d with:tt)* }) => {
                    #d (#d visit)::+! { #d (#d with)* #with }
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
    use super::{covered, expand};

    /// An axis that counts the rows of another a step runs has each of that one's rungs, so a
    /// count no wider than a rung runs at it, and ends where it does. A point's count lies in
    /// its rung of the other: the emitted const fails a build that names one elsewhere.
    #[test]
    fn the_rows_a_step_runs_lie_in_its_rung_of_rows() {
        let stated = |live: &str| {
            let source = format!("Step {{ TOKENS: [1, 8, 64], {live}, SEQUENCES }}");
            expand(source.parse().expect("tokens")).map(|emitted| emitted.to_string())
        };
        let emitted =
            stated("LIVE: [1, 8, 16, 32, 64] of TOKENS cover FewestRows").expect("it expands");
        assert!(emitted.contains("pub struct Step < const TOKENS : u64 , const LIVE : u64 ,"));
        assert!(emitted.contains("assert ! (below < LIVE && LIVE <= TOKENS ,"));
        // Each rung of the rows run, after the rung of rows it lies in.
        assert!(emitted.contains("(1 1) (8 8) (64 16) (64 32) (64 64)"));
        // What is kept is held at each axis's first rung.
        assert!(emitted.contains("type Kept = Step < 1 , 1 , SEQUENCES > ;"));
        let refused = |live: &str| match stated(live) {
            Ok(_) => panic!("`{live}` expands"),
            Err(refused) => refused.to_string(),
        };
        assert!(
            refused("LIVE: [1, 16, 64] of TOKENS cover FewestRows")
                .contains("`TOKENS`'s rung of 8 is no rung of `LIVE`")
        );
        assert!(
            refused("LIVE: [1, 8, 64, 128] of TOKENS cover FewestRows")
                .contains("`LIVE`'s widest rung is `TOKENS`'s")
        );
        assert!(
            refused("LIVE: [1, 8, 64] of SEQUENCES cover FewestRows")
                .contains("is of an axis with rungs of its own")
        );
        assert!(
            refused("LIVE: [1, 8, 64] of TOKENS cover Fastest")
                .contains("the objective is `cover FewestRows`")
        );
    }

    /// Metal's rows a step runs: a count is one step of the narrowest rung that holds it.
    #[test]
    fn a_count_is_run_by_the_narrowest_rung_that_holds_it() {
        let rungs = [1, 2, 4, 8, 16, 32, 64];
        let cover = covered(&rungs);
        for rung in rungs {
            assert_eq!(cover[rung as usize], rung);
        }
        assert_eq!(
            (cover[0], cover[3], cover[9], cover[17], cover[33]),
            (1, 4, 16, 32, 64)
        );
        assert_eq!(cover.len(), 65);
    }
}
