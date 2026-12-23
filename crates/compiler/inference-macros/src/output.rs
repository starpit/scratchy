// SPDX-License-Identifier: Apache-2.0
//! `output!`: what an inference returns from a forward's values, as generic Rust.
//!
//! ```text
//! output! {
//!     Generate(logits) -> Tokens { tokens = sample(logits, params) },
//!     kernels: target_kernels in "../kernels/src",
//!     objective: FewestKernelsThenValues,
//! }
//! ```
//!
//! - **`Generate(logits)`** names the output and the values it takes: values a forward returns
//!   under those names. It composes with any forward that returns them.
//! - **`-> Tokens`** is what it returns, `-> (Tokens, Logprobs)` for several: each is the value
//!   its body writes under that name in lower case (`tokens`).
//! - **The body** is its ops, `out = op(…)` with `;` between them, as a kernel's claim is
//!   written. A name it reads that it neither takes nor writes is the request's: a value the
//!   host writes each step, of the kind the kernel that reads it names (`params`).
//! - **`kernels`** and **`objective`** are as `forward!`'s: the target's `kernel!` declarations
//!   are the claim inventory, and the cover of the body's ops is chosen by the objective.
//!
//! What is emitted is generic over the type of each value it takes (`Logits`), what its kinds
//! are woven with, `S`, and the device `D`:
//! - **the function `generate`**, which launches the cover's kernels in order, each alternative
//!   under its `REQUIRES`, as a forward's are. It takes the target's launcher, the pipelines of
//!   the launches that run, the region, the buffer of what it returns, and its `Kinds`: the
//!   held buffers of each kind it reads (`params: &SamplingHeld<S>`);
//! - **the buffer `Answer<Logits, S, D>`** of what it returns: each value it returns lies
//!   there, one after another, where the host reads it. The region is its kernels' alone;
//! - **the struct `Returned`** and the function `returned`: each value it returns, read from
//!   that buffer under its name (`tokens`), at its own element;
//! - **a type per value** a kernel writes (`Generate0<Logits, S, D>`) and per value of a
//!   kernel's own, and an alias per value it returns (`Tokens`);
//! - **the region `Region<Logits, S, D>`**: where each of its values lies in the region of the
//!   forward whose values it takes. Those lie where the forward placed them (the target's
//!   `Placed`), live for as long as the output reads them; the forward's other values are dead
//!   by then, so the output's own lie among them, from the region's start. A value a kernel
//!   writes over one it takes lies there. A value it returns lies in no region: in `Answer`. Beside it, as a forward's: every launch as the
//!   device's compiler builds it, and the uses that wait for the launches before them.

use std::collections::HashMap;
use std::path::PathBuf;

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{Error, Ident, LitStr, Result, Token, braced, parenthesized};

use scratchy_forward_compiler_frontend::ast::{Ast, Expr, Stmt};

use crate::body::{Body, Held};
use crate::checkpoint::type_name;
use crate::cover::{self, Name};
use crate::kernel::{Arg, Op, Statement};

pub(crate) struct Invocation {
    pub(crate) name: Ident,
    /// The values it takes.
    pub(crate) takes: Vec<Ident>,
    /// What it returns: each one's type.
    pub(crate) returns: Vec<Ident>,
    pub(crate) body: Vec<Statement>,
    pub(crate) kernels: syn::Path,
    pub(crate) kernels_dir: LitStr,
    pub(crate) objective: Ident,
}

impl Parse for Invocation {
    fn parse(input: ParseStream) -> Result<Self> {
        let name: Ident = input.parse()?;
        let taken;
        parenthesized!(taken in input);
        let takes = Punctuated::<Ident, Token![,]>::parse_terminated(&taken)?;
        input.parse::<Token![->]>()?;
        let returns = match input.peek(syn::token::Paren) {
            true => {
                let returned;
                parenthesized!(returned in input);
                Punctuated::<Ident, Token![,]>::parse_terminated(&returned)?
                    .into_iter()
                    .collect()
            }
            false => vec![input.parse()?],
        };
        let ops;
        braced!(ops in input);
        let body = crate::kernel::parse_claim(&ops)?;
        let (mut kernels, mut objective) = (None, None);
        while !input.is_empty() {
            input.parse::<Token![,]>()?;
            if input.is_empty() {
                break;
            }
            let key: Ident = input.parse()?;
            input.parse::<Token![:]>()?;
            match key.to_string().as_str() {
                "kernels" => {
                    let path: syn::Path = input.parse()?;
                    input.parse::<Token![in]>()?;
                    kernels = Some((path, input.parse()?));
                }
                "objective" => objective = Some(input.parse()?),
                other => {
                    return Err(Error::new(
                        key.span(),
                        format!(
                            "unknown key `{other}`: an output states `kernels` and `objective`"
                        ),
                    ));
                }
            }
        }
        let missing = |key: &str| Error::new(name.span(), format!("the output states no `{key}`"));
        let (kernels, kernels_dir) = kernels.ok_or_else(|| missing("kernels"))?;
        Ok(Self {
            objective: objective.ok_or_else(|| missing("objective"))?,
            takes: takes.into_iter().collect(),
            returns,
            body,
            kernels,
            kernels_dir,
            name,
        })
    }
}

/// A type's name in lower case, its words apart: the name of the value that is of it.
pub(crate) fn lower(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_uppercase() && !out.is_empty() {
            out.push('_');
        }
        out.extend(c.to_lowercase());
    }
    out
}

/// A statement of the body as the front end's: an op's call, assigned to the name it writes.
fn statement(statement: &Statement) -> Stmt {
    fn call(op: &Op) -> Expr {
        let arg = |arg: &Arg| match arg {
            Arg::Named(name) => Expr::Var(name.clone()),
            Arg::Nested(op) => call(op),
        };
        Expr::Call {
            op: op.name.clone(),
            args: op.args.iter().map(arg).collect(),
            kwargs: (op.kwargs.iter())
                .map(|(key, value)| (key.clone(), arg(value)))
                .collect(),
        }
    }
    Stmt::Assign {
        target: statement.writes.clone(),
        value: call(&statement.op),
        line: None,
    }
}

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    Ok(expanded(&syn::parse2(input)?)?.tokens)
}

/// What a output's declaration expands to, and what composing it needs of it.
pub(crate) struct Expanded {
    pub(crate) tokens: TokenStream,
    /// The traits of what its kinds are woven with.
    pub(crate) facts: Vec<TokenStream>,
    /// Each kind its function takes, in order: its name, and the target's held buffers of it.
    pub(crate) takes: Vec<(Ident, TokenStream)>,
}

pub(crate) fn expanded(invocation: &Invocation) -> Result<Expanded> {
    let fail = |message: String| Error::new(invocation.name.span(), message);
    let manifest = std::env::var("CARGO_MANIFEST_DIR")
        .map_err(|e| fail(format!("CARGO_MANIFEST_DIR: {e}")))?;
    let manifest = PathBuf::from(manifest);
    let name = invocation.name.to_string();

    // What it returns is what its body writes under each type's name in lower case.
    let mut returned = Vec::new();
    for ty in &invocation.returns {
        let local = lower(&ty.to_string());
        let written = (invocation.body.iter()).find(|statement| statement.writes == local);
        match written {
            Some(statement) => returned.push((ty, statement.writes.clone())),
            None => {
                return Err(Error::new(
                    ty.span(),
                    format!("`{name}` returns `{ty}`, and nothing in it writes `{local}`"),
                ));
            }
        }
    }
    let ast = Ast {
        params: Vec::new(),
        statements: invocation.body.iter().map(statement).collect(),
        returns: returned.iter().map(|(_, local)| local.clone()).collect(),
    };

    let kernels_dir = manifest.join(invocation.kernels_dir.value());
    let inventory = crate::kernel::inventory(&kernels_dir)?;
    let patterns = cover::patterns(&inventory);
    let cover = match invocation.objective.to_string().as_str() {
        "FewestKernelsThenValues" => {
            cover::choose(&ast, &patterns, &cover::FewestKernelsThenValues)
        }
        other => {
            return Err(Error::new(
                invocation.objective.span(),
                format!("no objective `{other}`: a cover is chosen by `FewestKernelsThenValues`"),
            ));
        }
    }
    .map_err(|e| fail(format!("`{name}`: {e}")))?;

    // Each value it takes is a type parameter, named as the value is.
    let mut inputs = Vec::new();
    for (at, taken) in invocation.takes.iter().enumerate() {
        let ty = format_ident!("{}", type_name(&taken.to_string()), span = taken.span());
        if ["S", "D", "L", "RegionHeld"].contains(&ty.to_string().as_str()) {
            return Err(Error::new(
                taken.span(),
                format!("`{taken}` is `{ty}` as a type, which the output's own generics are"),
            ));
        }
        inputs.push((taken.to_string(), ty, at));
    }
    let taken: Vec<&Ident> = inputs.iter().map(|(_, ty, _)| ty).collect();
    let mut body = Body {
        span: invocation.name.span(),
        what: "output",
        kernels: &invocation.kernels,
        checkpoint: None,
        inventory: &inventory,
        patterns: &patterns,
        generics: quote!(#(#taken,)* S, D),
        params: Vec::new(),
        inputs: inputs.clone(),
        request: true,
        weights: Vec::new(),
        scalars: Vec::new(),
        number: false,
        facts: Vec::new(),
        takes: Vec::new(),
        launches: Vec::new(),
        claims: Vec::new(),
        covers: Vec::new(),
        choices: Vec::new(),
        accesses: Vec::new(),
        values: Vec::new(),
        // The values it takes are the region's first: each lies where it was written, live
        // from the output's start for as long as the output reads it.
        buffers: (taken.iter())
            .map(|ty| Held {
                ty: quote!(#ty),
                held: vec![quote!(true)],
                writes: Vec::new(),
                reads: Vec::new(),
                until: None,
                beyond: Vec::new(),
            })
            .collect(),
        shared: Vec::new(),
        scratch: Vec::new(),
        layered: false,
        after: Vec::new(),
        fills: Vec::new(),
        carried: Vec::new(),
        clock: 0,
        tables: format_ident!("Region"),
        answered: Vec::new(),
    };
    let emitted = body.block(&name, &cover.cuts[0].before, &HashMap::new())?;
    if let Some(fact) = body.scalars.first() {
        return Err(fail(format!(
            "`{name}` reads `{fact}`, a fact of a checkpoint: an output is of no checkpoint"
        )));
    }

    // What it returns: each value's type under the name it returns it as, live to its end.
    let generics = body.generics.clone();
    let mut aliases = Vec::new();
    for (ty, local) in &returned {
        let named = Name {
            path: vec![local.to_string()],
            at: None,
        };
        let (Some(value), Some(buffer)) = (emitted.named.get(&named), emitted.buffers.get(&named))
        else {
            return Err(Error::new(
                ty.span(),
                format!("`{name}` returns `{ty}`, and `{local}` is no value a kernel writes"),
            ));
        };
        body.buffers[*buffer].until = Some(body.clock - 1);
        body.answered.push(*buffer);
        let doc = format!("`{local}`, which `{name}` returns.");
        aliases.push(quote! {
            #[doc = #doc]
            pub type #ty<#generics> = #value;
        });
    }
    // What the host reads of a step: each value it returns, under its name.
    let read: Vec<(Ident, &Ident)> = (returned.iter())
        .map(|(ty, local)| (format_ident!("{local}", span = ty.span()), *ty))
        .collect();

    let kernels = &invocation.kernels;
    let facts = &body.facts;
    let woven = match facts.is_empty() {
        true => quote!(),
        false => quote!(S: #(#facts)+*,),
    };
    // Every value it takes lies in one region: the first's.
    let within = body.within();
    let placed = taken.iter().enumerate().map(|(at, taken)| match at {
        0 => quote!(#taken: #kernels::Placed,),
        _ => quote!(#taken: #kernels::Placed<In = #within>,),
    });
    let bounds = quote! {
        #(#placed)*
        #woven
        D: #kernels::Device,
    };
    let number = body.number.then(|| {
        quote! {
            /// A number the output writes, by its bits.
            pub struct Number<const BITS: u64>;

            impl<const BITS: u64> #kernels::Scalar for Number<BITS> {
                const VALUE: f64 = f64::from_bits(BITS);
            }
        }
    });
    let values = body.values(&bounds);
    let blocks = [(emitted.from, emitted.to)];
    let region = body.region(
        &name,
        &bounds,
        &HashMap::new(),
        &blocks,
        &HashMap::new(),
        None,
    )?;

    // A change to any file read here is a change to what is emitted.
    let tracked = (crate::scan::sources(&kernels_dir)?)
        .into_iter()
        .map(|path| {
            let path = path.to_string_lossy().into_owned();
            quote!(
                const _: &[u8] = include_bytes!(#path);
            )
        });

    let function = format_ident!("{}", lower(&name), span = invocation.name.span());
    let returned_doc = format!(
        "What a step of `{name}` returned: each value it returns, read where its kernels wrote \
         it."
    );
    let fields = read.iter().map(|(field, ty)| {
        let doc = format!("`{field}`, one entry after another.");
        quote! {
            #[doc = #doc]
            pub #field: &'r [<#ty<#generics> as #kernels::Value>::Elem],
        }
    });
    let reads = (read.iter()).map(|(field, ty)| quote!(#field: answer.read::<#ty<#generics>>(),));
    // What it returns lies in a buffer of its own, one value after another.
    let answered = &body.answered;
    let answers = answered.len();
    let unshared = format!(
        "a value `{name}` returns lies in a buffer of its own: no kernel writes it over another"
    );
    let answer_doc = format!(
        "The buffer of what a step of `{name}` returns: each value it returns, one after \
         another, where the host reads it."
    );
    let launches = &emitted.body;
    let (kinds, takes_kinds) = body.kinds();
    let doc = format!(
        "The output `{name}`: its kernels, launched in order after the forward whose values it \
         takes, at one weave and device."
    );
    let tokens = quote! {
        #(#tracked)*

        #number

        #values

        #(#aliases)*

        #region

        #[doc = #answer_doc]
        pub struct Answer<#generics>(::core::marker::PhantomData<(#generics,)>);

        impl<#generics> Answer<#generics>
        where
            #bounds
        {
            /// Each returned value's offset, in the order they are returned, and the
            /// buffer's size.
            pub const PLACED: ([u64; #answers], u64) = {
                // A value written over another lies where that one does: in the region.
                let (returned, shared) = ([#(#answered),*], Region::<#generics>::SHARED);
                let (mut at, mut with) = (0, 0);
                while at < #answers {
                    while with < shared.len() {
                        let (value, over, holds, _) = shared[with];
                        assert!(!(holds && (value == returned[at] || over == returned[at])), #unshared);
                        with += 1;
                    }
                    (at, with) = (at + 1, 0);
                }
                let sizes = Region::<#generics>::BUFFERS;
                let align = <D as #kernels::Device>::ALIGN;
                let (mut placed, mut end, mut at) = ([0u64; #answers], 0u64, 0);
                while at < #answers {
                    placed[at] = end.div_ceil(align) * align;
                    end = placed[at] + sizes[returned[at]].0;
                    at += 1;
                }
                (placed, end)
            };
        }

        /// Of the two buffers a step's values lie in, what it returns lies in the one the
        /// host reads.
        impl<'r, #generics, RegionHeld>
            #kernels::launch::Among<#kernels::launch::Lain<'r, RegionHeld, Answer<#generics>>>
            for Answer<#generics>
        {
            fn of<T: #kernels::Placed<In = Self>>(
                of: &#kernels::launch::Lain<'r, RegionHeld, Answer<#generics>>,
            ) -> #kernels::launch::Address {
                of.returned().of::<T>()
            }
        }

        #kinds

        #[doc = #returned_doc]
        pub struct Returned<'r, #generics>
        where
            #bounds
        {
            #(#fields)*
        }

        /// What the step last launched with `answer` returned.
        pub fn returned<#generics>(
            answer: &#kernels::launch::Buffer<Answer<#generics>>,
        ) -> Returned<'_, #generics>
        where
            #bounds
        {
            Returned { #(#reads)* }
        }

        #[doc = #doc]
        pub fn #function<#generics, RegionHeld>(
            on: &mut #kernels::launch::Launcher<'_>,
            pipelines: &[#kernels::launch::Pipeline],
            region: &mut RegionHeld,
            answer: &mut #kernels::launch::Buffer<Answer<#generics>>,
            #takes_kinds
        )
        where
            #bounds
            RegionHeld: #kernels::launch::Holding<#within>,
            for<'r> #within: #kernels::launch::Among<
                #kernels::launch::Lain<'r, RegionHeld, Answer<#generics>>,
            >,
        {
            let lain = #kernels::launch::Lain::new(&*region, &*answer);
            #(#launches)*
        }
    };
    Ok(Expanded {
        tokens,
        facts: body.facts,
        takes: body.takes,
    })
}
