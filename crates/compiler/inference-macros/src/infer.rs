// SPDX-License-Identifier: Apache-2.0
//! `infer!`: a forward, then an output on the values it returns.
//!
//! ```text
//! infer! { Chat = llama o Generate }
//! ```
//!
//! `o` is composition: `Chat` is the forward `llama` and then the output `Generate`. Each is
//! named as its own declaration names it, a `forward!` and an `output!` of the invoking crate,
//! which are read where they are written: `infer!` states nothing they state.
//!
//! It emits, generic over the checkpoint `C`, the quant `Q`, the point of the workload `W` and
//! the device `D`:
//! - **the weave `Woven<C, W>`**: what the kinds of the forward and of the output are woven
//!   with. Each kind's facts (`KvFacts`, as `state!` emits them) are implemented for it, each
//!   fact from the axis that states it: the point's where the target's `workload!` states a
//!   fact of that name, else the checkpoint's; a kind's `act` element is the checkpoint's. A
//!   fact neither states is a build error from rustc, at the checkpoint's type;
//! - **the buffers `Held<C, W>`** the target holds a step's kinds in, each kind's once, and
//!   `Held::hold`, which holds them. Each kind's buffers are its `AsRef` and `AsMut`. What
//!   is kept from step to step is the forward's own `Kept`, at the point every rung of a
//!   step shares: a step reads each kept kind there, under its own weave;
//! - **the function `chat`**, which calls the forward and then the output on the values the
//!   forward returns under the names the output takes. An output that takes a value its
//!   forward does not return does not compile. The output's first use waits for the forward's
//!   launches: that is its own region's `BARRIERS`, nothing stated here;
//! - **the type `Chat<C, Q, W, D>`**: it holds the forward's region (at the larger of where
//!   the forward's values end and where the output's do among them), the buffer of what the
//!   output returns and the weights' buffer, the target's `Holds` of each, so a buffer of any
//!   is held at that size and no other. The region is whatever the target holds it in
//!   (`launch::Holding`): a buffer of its own, or one the inferences of a model share.
//!   Its consts are how many launches the forward runs, and `LAUNCHES`, every launch of the
//!   two as the device's compiler builds it: the build's instance list. `built` reads, in a
//!   const, what a build's table holds for each of them. It implements the target's
//!   `Inference`, which a worker is generic over: what a step returned is the output's own
//!   `Returned`, each value it returns read under its name.

use std::path::PathBuf;

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::{Error, Ident, Result, Token};

use crate::checkpoint::type_name;

struct Invocation {
    name: Ident,
    forward: Ident,
    output: Ident,
}

impl Parse for Invocation {
    fn parse(input: ParseStream) -> Result<Self> {
        let name: Ident = input.parse()?;
        input.parse::<Token![=]>()?;
        let forward: Ident = input.parse()?;
        let composed: Ident = input.parse()?;
        if composed != "o" {
            return Err(Error::new(
                composed.span(),
                "an inference is `Name = forward o Output`",
            ));
        }
        let output: Ident = input.parse()?;
        if input.peek(Token![,]) {
            input.parse::<Token![,]>()?;
        }
        Ok(Self {
            name,
            forward,
            output,
        })
    }
}

/// The one declaration of `name!` under `src` that names itself `named`: what it states, the
/// module it is in, and its file.
fn declared<T: Parse>(
    src: &std::path::Path,
    name: &str,
    named: &Ident,
    is: impl Fn(&T) -> &Ident,
) -> Result<(T, Vec<String>, PathBuf)> {
    let mut found = Vec::new();
    for written in crate::scan::invocations(src, name)? {
        let stated: T =
            syn::parse2(written.tokens).map_err(|e| crate::scan::within(&written.file, e))?;
        if is(&stated) == named {
            found.push((stated, written.module, written.file));
        }
    }
    match (found.pop(), found.is_empty()) {
        (Some(only), true) => Ok(only),
        (None, _) => Err(Error::new(
            named.span(),
            format!(
                "no `{name}!` of this crate declares `{named}` ({})",
                src.display()
            ),
        )),
        (Some(_), false) => Err(Error::new(
            named.span(),
            format!("several `{name}!`s of this crate declare `{named}`"),
        )),
    }
}

/// The facts of each kind of `woven` (`KvFacts`, as `state!` emits them), implemented for the
/// weave `weave<C, W>`: each fact the point's where the target's `workload!` states a fact of
/// that name (`of_point`), else the checkpoint's, and a kind's `act` element the checkpoint's.
/// Beside them, the checkpoint's fields the weave reads.
pub(crate) fn weave(
    weave: &Ident,
    woven: &[TokenStream],
    kinds: &[crate::state::Reads],
    of_point: &[Ident],
    (checkpoint, kernels): (&syn::Path, &syn::Path),
    models: &std::path::Path,
    span: proc_macro2::Span,
) -> Result<(Vec<TokenStream>, std::collections::BTreeSet<String>)> {
    let fail = |message: String| Error::new(span, message);
    let mut weaves = Vec::new();
    // The checkpoint's fields its kinds are woven with.
    let mut woven_of_checkpoint = std::collections::BTreeSet::new();
    for facts in woven {
        let path: syn::Path = syn::parse2(facts.clone())?;
        let last = path.segments.last().map(|last| last.ident.to_string());
        let kind = last.as_deref().and_then(|last| last.strip_suffix("Facts"));
        let reads = kind.and_then(|kind| kinds.iter().find(|reads| reads.kind == kind));
        let Some(reads) = reads else {
            return Err(fail(format!(
                "`{}` is no kind `state!` declares under {}",
                facts.to_string().replace(' ', ""),
                models.display()
            )));
        };
        woven_of_checkpoint.extend(
            (reads.facts.iter())
                .filter(|fact| !of_point.contains(fact))
                .map(|fact| fact.to_string()),
        );
        let consts = reads
            .facts
            .iter()
            .map(|fact| match of_point.contains(fact) {
                true => quote!(const #fact: u64 = <W as #kernels::Workload>::#fact;),
                false => quote!(const #fact: u64 = <C as #checkpoint>::#fact;),
            });
        let mut elems = Vec::new();
        for elem in &reads.elems {
            if elem != "Act" {
                return Err(fail(format!(
                    "`{}` reads the element `{elem}`, which no axis of an inference states",
                    reads.kind
                )));
            }
            elems.push(quote!(type #elem = <C as #checkpoint>::Elem;));
        }
        weaves.push(quote! {
            impl<C: #checkpoint, W: #kernels::Workload> #facts for #weave<C, W> {
                #(#consts)*
                #(#elems)*
            }
        });
    }
    Ok((weaves, woven_of_checkpoint))
}

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    let invocation: Invocation = syn::parse2(input)?;
    let fail = |message: String| Error::new(invocation.name.span(), message);
    let manifest = std::env::var("CARGO_MANIFEST_DIR")
        .map_err(|e| fail(format!("CARGO_MANIFEST_DIR: {e}")))?;
    let manifest = PathBuf::from(manifest);
    let src = manifest.join("src");

    let (forward, forward_in, forward_file) = declared(
        &src,
        "forward",
        &invocation.forward,
        |stated: &crate::forward::Invocation| &stated.name,
    )?;
    let (output, output_in, output_file) = declared(
        &src,
        "output",
        &invocation.output,
        |stated: &crate::output::Invocation| &stated.name,
    )?;
    let (checkpoint, kernels) = (&forward.checkpoint, &forward.kernels);
    if quote!(#kernels).to_string() != {
        let kernels = &output.kernels;
        quote!(#kernels).to_string()
    } {
        return Err(fail(format!(
            "`{}` and `{}` are of two targets' kernels",
            forward.name, output.name
        )));
    }

    // The kinds the two read, and what each reads of what it is woven with.
    let (of_forward, of_output) = (
        crate::forward::expanded(&forward)?,
        crate::output::expanded(&output)?,
    );
    let mut woven: Vec<TokenStream> = Vec::new();
    for facts in of_forward.facts.iter().chain(&of_output.facts) {
        if !woven
            .iter()
            .any(|seen| seen.to_string() == facts.to_string())
        {
            woven.push(facts.clone());
        }
    }
    // The buffers the target holds each kind in, each kind's once: under the kind's name,
    // whatever name a body reads it by.
    let mut held: Vec<(Ident, TokenStream)> = Vec::new();
    let mut field = |path: &TokenStream| -> Result<Ident> {
        let kind: syn::Path = syn::parse2(path.clone())?;
        let last = kind.segments.last().map(|last| last.ident.to_string());
        let named = last.as_deref().and_then(|last| last.strip_suffix("Held"));
        let named = named.ok_or_else(|| fail(format!("`{path}` is no kind's held buffers")))?;
        let name = format_ident!("{}", crate::output::lower(named));
        if !held.iter().any(|(seen, _)| *seen == name) {
            held.push((name.clone(), path.clone()));
        }
        Ok(name)
    };
    let mut kinds_of = |takes: &[(Ident, TokenStream)]| -> Result<Vec<(Ident, Ident)>> {
        (takes.iter())
            .map(|(name, path)| field(path).map(|held| (name.clone(), held)))
            .collect()
    };
    let (forward_takes, output_takes) = (kinds_of(&of_forward.takes)?, kinds_of(&of_output.takes)?);
    let models = manifest.join(forward.dir.value()).join("src");
    let kernels_dir = manifest.join(forward.kernels_dir.value());
    let kinds = crate::state::kinds(&models)?;
    // A kind kept from step to step is held once, at the point every rung of a step shares
    // (`Workload::Kept`), and is each point's own there; a step's value is held at its point.
    let is_kept = |held: &Ident| {
        (kinds.iter()).any(|kind| kind.kept && *held == crate::output::lower(&kind.kind))
    };
    let passed = |takes: &[(Ident, Ident)]| -> Vec<TokenStream> {
        (takes.iter())
            .map(|(name, held)| match is_kept(held) {
                true => quote!(#name: kept.#held.woven::<Woven<C, W>>()),
                false => quote!(#name: &held.#held),
            })
            .collect()
    };
    let (forward_kinds, output_kinds) = (passed(&forward_takes), passed(&output_takes));
    let of_point = crate::workload::facts(&kernels_dir)?;
    let (weaves, woven_of_checkpoint) = weave(
        &format_ident!("Woven"),
        &woven,
        &kinds,
        &of_point,
        (checkpoint, kernels),
        &models,
        invocation.name.span(),
    )?;

    let module = |within: &[String]| {
        let within = within.iter().map(|name| format_ident!("{name}"));
        quote!(crate #(::#within)*)
    };
    let (forward_mod, output_mod) = (module(&forward_in), module(&output_in));
    // The output takes each value the forward returns under its name.
    let taken: Vec<TokenStream> = (output.takes.iter())
        .map(|taken| {
            let ty = format_ident!("{}", type_name(&taken.to_string()), span = taken.span());
            quote!(#forward_mod::#ty<C, Q, Woven<C, W>, D>)
        })
        .collect();
    let forward_fn = &forward.name;
    let output_fn = format_ident!("{}", crate::output::lower(&output.name.to_string()));
    let name = &invocation.name;
    let function = format_ident!(
        "{}",
        crate::output::lower(&name.to_string()),
        span = name.span()
    );
    let runs_at = crate::forward::runs_at(&forward, &of_forward.tying, &quote!(#forward_mod::));
    let bounds = quote! {
        #runs_at
        W: #kernels::Workload,
        D: #kernels::Device,
    };

    // A change to any file read here is a change to what is emitted.
    let read = [forward_file, output_file]
        .into_iter()
        .chain(crate::scan::sources(&models)?)
        .chain(crate::scan::sources(&kernels_dir)?);
    let mut tracked: Vec<String> = read
        .map(|path| path.to_string_lossy().into_owned())
        .collect();
    tracked.sort();
    tracked.dedup();

    let weave_doc = format!(
        "What `{name}` weaves its kinds with: a checkpoint and a point of the workload. Each \
         fact a kind reads is the point's where the workload states it, else the checkpoint's."
    );
    let held_doc = format!(
        "The buffers this target holds a step's values of `{name}` in, each kind's under its \
         name: the host writes a step's through them."
    );
    let function_doc = format!(
        "The inference `{name}`: the forward `{}`, then the output `{}` on the values it \
         returns. It takes the target's launcher, the pipelines of the launches that run (the \
         forward's, then the output's), the region, the buffer of what the step returns, the \
         weights' buffer and the held kinds.",
        forward.name, output.name
    );
    let type_doc = format!("`{name}` at one checkpoint, quant, point of the workload and device.");
    let (held_names, held_paths): (Vec<&Ident>, Vec<&TokenStream>) = (held.iter())
        .filter(|(name, _)| !is_kept(name))
        .map(|(name, path)| (name, path))
        .unzip();
    // A body that reads no kind takes none.
    let kinds = |module: &TokenStream, fields: &[TokenStream]| match fields.is_empty() {
        true => quote!(),
        false => quote!(#module::Kinds { #(#fields),* },),
    };
    let (forward_kinds, output_kinds) = (
        kinds(&forward_mod, &forward_kinds),
        kinds(&output_mod, &output_kinds),
    );
    let woven_reads = woven_of_checkpoint
        .iter()
        .map(|read| crate::checkpoint::is_ident(read));
    let quant = &forward.quant;
    let forward_region = quote!(#forward_mod::Region::<C, Q, Woven<C, W>, D>);
    // The forward's region at the point's `Whole`: where its launches are worked out.
    let whole = quote!(<W as #kernels::Workload>::Whole);
    let forward_whole = quote!(#forward_mod::Region::<C, Q, Woven<C, #whole>, D>);
    let forward_weights = quote!(#forward_mod::Weights::<C, Q, D>);
    let output_region = quote!(#output_mod::Region::<#(#taken,)* Woven<C, W>, D>);
    let output_answer = quote!(#output_mod::Answer::<#(#taken,)* Woven<C, W>, D>);
    // What it returns: the output's one value, or each of several.
    let returned: Vec<TokenStream> = (output.returns.iter())
        .map(|returned| quote!(#output_mod::#returned<#(#taken,)* Woven<C, W>, D>))
        .collect();
    let returns = match &returned[..] {
        [only] => quote!(#only),
        several => quote!((#(#several,)*)),
    };
    Ok(quote! {
        #(const _: &[u8] = include_bytes!(#tracked);)*

        #[doc = #weave_doc]
        pub struct Woven<C, W>(::core::marker::PhantomData<(C, W)>);

        #(#weaves)*

        /// The weave at the point's `Whole`: the forward's kernels and its values' places are
        /// worked out there, once for every point that has it.
        impl<C, W: #kernels::Workload> #kernels::Weave for Woven<C, W> {
            type Whole = Woven<C, #whole>;
        }

        #[doc = #held_doc]
        pub struct Held<C: #checkpoint, W: #kernels::Workload> {
            #(pub #held_names: #held_paths<Woven<C, W>>,)*
        }

        impl<C: #checkpoint, W: #kernels::Workload> Held<C, W> {
            /// Hold every kind's buffers on a device.
            pub fn hold(
                gpu: &#kernels::launch::Gpu,
            ) -> ::core::result::Result<Self, #kernels::launch::Failure> {
                Ok(Self {
                    #(#held_names: <#held_paths<Woven<C, W>>>::hold(gpu)?,)*
                })
            }
        }

        #(
            impl<C: #checkpoint, W: #kernels::Workload> ::core::convert::AsRef<#held_paths<Woven<C, W>>>
                for Held<C, W>
            {
                fn as_ref(&self) -> &#held_paths<Woven<C, W>> {
                    &self.#held_names
                }
            }

            impl<C: #checkpoint, W: #kernels::Workload> ::core::convert::AsMut<#held_paths<Woven<C, W>>>
                for Held<C, W>
            {
                fn as_mut(&mut self) -> &mut #held_paths<Woven<C, W>> {
                    &mut self.#held_names
                }
            }
        )*

        #[doc = #function_doc]
        pub fn #function<C, Q, W, D, RegionHeld>(
            on: &mut #kernels::launch::Launcher<'_>,
            pipelines: &[#kernels::launch::Pipeline],
            region: &mut RegionHeld,
            answer: &mut #kernels::launch::Buffer<#output_answer>,
            weights: &#kernels::launch::Buffer<#forward_weights>,
            kept: &#forward_mod::Kept<C, W::Kept>,
            held: &Held<C, W>,
        )
        where
            #bounds
            RegionHeld: #kernels::launch::Holding<#forward_region>,
        {
            let (forward, output) = pipelines.split_at(#name::<C, Q, W, D>::FORWARD);
            #forward_mod::#forward_fn::<C, Q, Woven<C, W>, D, RegionHeld>(
                on,
                forward,
                region,
                weights,
                #forward_kinds
            );
            #output_mod::#output_fn::<#(#taken,)* Woven<C, W>, D, RegionHeld>(
                on,
                output,
                region,
                answer,
                #output_kinds
            );
        }

        #[doc = #type_doc]
        pub struct #name<C, Q, W, D>(::core::marker::PhantomData<(C, Q, W, D)>);

        impl<C, Q, W, D> #name<C, Q, W, D>
        where
            #bounds
        {
            /// How many launches the forward runs: its pipelines are the first of the step's.
            pub const FORWARD: usize = {
                let places = #forward_whole::PLACES;
                places[places.len() - 1]
            };
            /// Every launch of the forward, then of the output, in order: whether this
            /// instantiation runs it, and what the device's compiler builds it from. The
            /// build compiles the ones that run, and a step's pipelines are those.
            pub const LAUNCHES: [&'static [(bool, #kernels::Key)]; 2] =
                [&#forward_whole::LAUNCHES, &#output_region::LAUNCHES];

            /// What the build `B` holds for each launch of `LAUNCHES`, and nothing for one
            /// that does not run: each is read from the build's table in a const, so an
            /// instantiation the build does not name does not build. The forward's are read
            /// once, by the instantiation at the point's `Whole`.
            pub const fn built<B: #kernels::Built>() -> [&'static [#kernels::launch::Library]; 2] {
                [
                    #name::<C, Q, #whole, D>::forward_built::<B>(),
                    const { &#kernels::built::<B, _>(&#output_region::LAUNCHES) },
                ]
            }

            /// What the build `B` holds for each launch of the forward.
            pub const fn forward_built<B: #kernels::Built>() -> &'static [#kernels::launch::Library]
            {
                const { &#kernels::built::<B, _>(&#forward_region::LAUNCHES) }
            }
        }

        /// What a worker holds for it and runs a step of it by, naming no arch.
        impl<C, Q, W, D> #kernels::Inference for #name<C, Q, W, D>
        where
            #bounds
        {
            type Point = W;
            type Region = #forward_region;
            type Answer = #output_answer;
            type Weights = #forward_weights;
            type Woven = Woven<C, W>;
            type Kept = #forward_mod::Kept<C, W::Kept>;
            type Held = Held<C, W>;
            type Returns = #returns;
            type Returned<'r> = #output_mod::Returned<'r, #(#taken,)* Woven<C, W>, D>;
            type Refused = #forward_mod::Refused;

            const FORWARD: usize = Self::FORWARD;
            const LAUNCHES: [&'static [(bool, #kernels::Key)]; 2] = Self::LAUNCHES;

            fn is(config: &::serde_json::Value) -> bool {
                #forward_mod::is::<C>(config)
                    #(&& <C as #checkpoint>::#woven_reads(config))*
                    && <Q as #quant::Quant>::is(config)
            }

            fn built<B: #kernels::Built>() -> [&'static [#kernels::launch::Library]; 2] {
                Self::built::<B>()
            }

            const KEPT: #kernels::launch::Bytes = #forward_mod::Kept::<C, W::Kept>::BYTES;

            fn keep(
                gpu: &mut #kernels::launch::Gpu,
            ) -> ::core::result::Result<Self::Kept, #kernels::launch::Failure> {
                #forward_mod::Kept::hold(gpu)
            }

            fn reach(
                gpu: &mut #kernels::launch::Gpu,
                kept: &mut Self::Kept,
                through: #kernels::launch::Reach,
            ) -> ::core::result::Result<(), #kernels::launch::Failure> {
                kept.reach(gpu, through)
            }

            fn hold(
                gpu: &#kernels::launch::Gpu,
            ) -> ::core::result::Result<Self::Held, #kernels::launch::Failure> {
                Held::hold(gpu)
            }

            fn load<Files: #kernels::Stored>(
                files: &[Files],
                into: &mut #kernels::launch::Buffer<Self::Weights>,
            ) -> ::core::result::Result<(), Self::Refused> {
                #forward_weights::load(files, into)
            }

            fn returned(
                answer: &#kernels::launch::Buffer<Self::Answer>,
            ) -> Self::Returned<'_> {
                #output_mod::returned::<#(#taken,)* Woven<C, W>, D>(answer)
            }

            fn step<RegionHeld: #kernels::launch::Holding<Self::Region>>(
                on: &mut #kernels::launch::Launcher<'_>,
                pipelines: &[#kernels::launch::Pipeline],
                region: &mut RegionHeld,
                answer: &mut #kernels::launch::Buffer<Self::Answer>,
                weights: &#kernels::launch::Buffer<Self::Weights>,
                kept: &Self::Kept,
                held: &Self::Held,
            ) {
                #function::<C, Q, W, D, RegionHeld>(on, pipelines, region, answer, weights, kept, held)
            }
        }

        /// It holds what a step returns at where the last of the output's returned values
        /// ends.
        impl<C, Q, W, D> #kernels::Holds<#output_answer> for #name<C, Q, W, D>
        where
            #bounds
        {
            const BYTES: #kernels::launch::Bytes =
                #kernels::launch::Bytes::new(#output_answer::PLACED.1);
        }

        /// It holds its one region at where the last of the forward's values ends, or the
        /// last of the output's among them.
        impl<C, Q, W, D> #kernels::Holds<#forward_region> for #name<C, Q, W, D>
        where
            #bounds
        {
            const BYTES: #kernels::launch::Bytes = {
                let (forward, output) = (#forward_whole::PLACED.1, #output_region::PLACED.1);
                #kernels::launch::Bytes::new(if forward > output { forward } else { output })
            };
        }

        /// It holds its weights' one buffer at the size the forward lays them in.
        impl<C, Q, W, D> #kernels::Holds<#forward_weights> for #name<C, Q, W, D>
        where
            #bounds
        {
            const BYTES: #kernels::launch::Bytes =
                #kernels::launch::Bytes::new(#forward_weights::LAID.1);
        }
    })
}
