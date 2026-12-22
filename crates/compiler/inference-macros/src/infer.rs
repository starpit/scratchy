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
//! - **the function `chat`**, which calls the forward and then the output on the values the
//!   forward returns under the names the output takes. An output that takes a value its
//!   forward does not return does not compile;
//! - **the type `Chat<C, Q, W, D>`**, implementing `scratchy_inference::Inference`: its step,
//!   its region's size (the larger of where the forward's values end and where the output's do
//!   among them), and the buffers the target holds its kinds in, each kind's after the ones
//!   woven before it: a buffer's place among them is a const of its type (`Stored::SLOT`).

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
    let (checkpoint, quant, kernels) = (&forward.checkpoint, &forward.quant, &forward.kernels);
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
    let mut woven: Vec<TokenStream> = Vec::new();
    for facts in (crate::forward::expanded(&forward)?.facts.into_iter())
        .chain(crate::output::expanded(&output)?.facts)
    {
        if !woven
            .iter()
            .any(|seen| seen.to_string() == facts.to_string())
        {
            woven.push(facts);
        }
    }
    let models = manifest.join(forward.dir.value()).join("src");
    let kernels_dir = manifest.join(forward.kernels_dir.value());
    let kinds = crate::state::kinds(&models)?;
    let of_point = crate::workload::facts(&kernels_dir)?;
    let mut weaves = Vec::new();
    // The buffers the target holds each kind in, in the weave's order: the order of their
    // slots.
    let mut held: Vec<TokenStream> = Vec::new();
    for facts in &woven {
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
        let stores = {
            let mut stores = path.clone();
            let last = stores.segments.last_mut().expect("a path has a segment");
            last.ident = format_ident!("{}Stores", reads.kind);
            quote!(#stores<Woven<C, W>>)
        };
        weaves.push(quote! {
            impl<C: #checkpoint, W: #kernels::Workload> #facts for Woven<C, W> {
                #(#consts)*
                #(#elems)*
                const HELD: ::scratchy_inference::state::Slot =
                    ::scratchy_inference::state::Slot::FIRST
                        #(.past(<#held as ::scratchy_inference::state::Held>::PARTS))*;
            }
        });
        held.push(stores);
    }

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
    let bounds = quote! {
        C: #checkpoint,
        Q: #quant::Quant<SchemeDefault = #quant::storage::Dense>,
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
    let function_doc = format!(
        "The inference `{name}`: the forward `{}`, then the output `{}` on the values it \
         returns.",
        forward.name, output.name
    );
    let type_doc = format!("`{name}` at one checkpoint, quant, point of the workload and device.");
    Ok(quote! {
        #(const _: &[u8] = include_bytes!(#tracked);)*

        #[doc = #weave_doc]
        pub struct Woven<C, W>(::core::marker::PhantomData<(C, W)>);

        #(#weaves)*

        #[doc = #function_doc]
        pub fn #function<C, Q, W, D, L>(launcher: &mut L)
        where
            #bounds
            L: ::scratchy_inference::kernel::Launch,
        {
            #forward_mod::#forward_fn::<C, Q, Woven<C, W>, D, L>(launcher);
            #output_mod::#output_fn::<#(#taken,)* Woven<C, W>, D, L>(launcher);
        }

        #[doc = #type_doc]
        pub struct #name<C, Q, W, D>(::core::marker::PhantomData<(C, Q, W, D)>);

        impl<C, Q, W, D> ::scratchy_inference::Inference for #name<C, Q, W, D>
        where
            #bounds
        {
            type Checkpoint = C;
            type Quant = Q;
            type Point = W;
            type Device = D;

            const REGION: ::scratchy_inference::state::Bytes =
                ::scratchy_inference::state::Bytes::new(::scratchy_inference::kernel::max(
                    #forward_mod::Region::<C, Q, Woven<C, W>, D>::PLACED.region.get(),
                    #output_mod::Region::<#(#taken,)* Woven<C, W>, D>::PLACED.region.get(),
                ));

            type Weights<B> = #forward_mod::Weights<C, Q, B>;

            const WEIGHTS: ::scratchy_inference::state::Bytes =
                #forward_mod::Weights::<C, Q, ()>::LAID.bytes;

            fn load<S, P>(
                source: &S,
                place: P,
            ) -> ::core::result::Result<
                Self::Weights<P::Buffer>,
                ::scratchy_inference::weights::Refused<P::Failed>,
            >
            where
                S: ::scratchy_inference::weights::Source,
                P: ::scratchy_inference::weights::Place<S::From>,
            {
                #forward_mod::Weights::<C, Q, P::Buffer>::load(source, place)
            }

            fn step<L: ::scratchy_inference::kernel::Launch>(launcher: &mut L) {
                #function::<C, Q, W, D, L>(launcher);
            }

            fn held<H: ::scratchy_inference::state::Hold>(hold: &mut H) {
                #(<#held as ::scratchy_inference::state::Held>::each(hold);)*
            }
        }
    })
}
