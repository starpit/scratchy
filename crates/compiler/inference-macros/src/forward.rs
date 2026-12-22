// SPDX-License-Identifier: Apache-2.0
//! `forward!`: a forward's `.py` as generic Rust.
//!
//! ```text
//! forward! {
//!     llama in "../../../../crates/models/arch",
//!     checkpoint: scratchy_models::llama::Checkpoint,
//!     quant: scratchy_quantizations,
//!     kernels: target_kernels in "../kernels/src",
//!     objective: FewestKernels,
//! }
//! ```
//!
//! - **`llama in "<dir>"`** is the forward `dsl/llama.py` of the models crate at `<dir>`, and
//!   its weights' shapes, `configs/llama/weights.json`. Paths are from the invoking crate.
//! - **`checkpoint`** is the arch's `Checkpoint` trait, and **`quant`** is where `Quant` and its
//!   storages are.
//! - **`kernels: <crate> in "<dir>"`** is the target's kernels and their sources. The `kernel!`
//!   declarations found there are the claim inventory: nothing else says what a kernel claims.
//! - **`objective`** is what the cover is chosen by ([`crate::cover::Objective`]). A forward
//!   names its own: there is no default.
//!
//! The forward's ops are covered by the inventory's claims at expansion. What is emitted is
//! generic over the checkpoint `C`, the quant `Q`, what the forward's states and step values
//! are woven with, `S` (the checkpoint's and the workload point's facts, by each kind's
//! `<Kind>Facts`), and the device `D`:
//! - **the function `llama`**, which launches the cover's kernels in order on a
//!   `scratchy_inference::kernel::Launch`. Each call names a kernel's own function with the
//!   types of what it reads and writes, and hands it the layer of each weight and state it
//!   reads: the kernel's function binds each buffer where its operand's type says it lies (a
//!   value at its const offset of the region, a weight at its layer's place in the weights'
//!   buffer, a state's buffer by its layer). A loop runs its iterations after its first
//!   layer's head and before its last layer's tail, as the cover cut it, so an iteration's
//!   launches read this layer's weights and, past the cut, the next one's;
//! - **alternatives under a const condition.** Where several kernels claim the same ops, each
//!   is called under its `REQUIRES`, a const of the instantiation, and the build fails unless
//!   exactly one holds;
//! - **a type per value** a kernel writes (`Each7<C, Q, S, D>`), whose element and extents are
//!   the shape the kernel states of it, one per value of a kernel's own, and an alias per value
//!   the forward returns (`Logits`). A value the forward carries around its loop has one
//!   shape: the build fails where an iteration writes another;
//! - **a type per weight** it reads (`SelfAttnQProj<C, Q>`), with the extents `weights.json`
//!   states and the checkpoint's element. A quant that stores a weight otherwise has no
//!   forward yet: `Q`'s default storage is dense;
//! - **the weights struct `Weights<C, Q, B>` and its loader**
//!   ([`scratchy_inference::weights`]). Where each weight lies in the one buffer `B` is a
//!   const: a weight read a layer at a time is the loop's count of tensors, a stride apart;
//!   one a kernel binds directly after another (`read gate + up`) lies there in every layer;
//!   one the arch says a checkpoint ties to another (`arch.json`'s `tied`, under a fact of the
//!   checkpoint) is the other's bytes. `Weights::load` is the one door: it reads a
//!   checkpoint's header once, checks each tensor that is a layer of a weight against the
//!   weight's type, and has it copied once, to its place. `arch.json` says how the arch's
//!   checkpoints name a weight's tensors (`decoder_safetensors_root`, `top_level_weights`),
//!   and the quant's storage gives the tensor's suffix;
//! - **a type per scalar** it reads: a fact of the checkpoint (`RmsNormEps<C>`), or a number
//!   the forward writes;
//! - **the region `Region<C, Q, S, D>`**, where each value lies
//!   ([`scratchy_inference::color`]). Every value a kernel writes, and each kernel's scratch,
//!   is listed with the uses it is live over, counted at expansion; whether the instantiation
//!   has it, and whether it lies in another's buffer, are the `REQUIRES` of the kernel that
//!   writes it so. A name carried around the loop is one buffer. `PLACED` is each value's
//!   offset and the region's size, a const of the instantiation, and the build fails where a
//!   kernel would write over a value still to be read.
//!
//! A name the forward reads that it does not write, take as a parameter or load as a weight is
//! a fact of the checkpoint, `C::NAME`, which rustc resolves.

use std::collections::HashMap;
use std::path::PathBuf;

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::{Error, Expr, Ident, LitStr, Result, Token};

use scratchy_forward_compiler_frontend::parse_python::parse_python_file;

use crate::body::{Body, Place, Share, Weight};
use crate::checkpoint::type_name;
use crate::cover::{self, Name};

pub(crate) struct Invocation {
    pub(crate) name: Ident,
    pub(crate) dir: LitStr,
    pub(crate) checkpoint: syn::Path,
    pub(crate) quant: syn::Path,
    pub(crate) kernels: syn::Path,
    pub(crate) kernels_dir: LitStr,
    pub(crate) objective: Ident,
}

impl Parse for Invocation {
    fn parse(input: ParseStream) -> Result<Self> {
        let name: Ident = input.parse()?;
        input.parse::<Token![in]>()?;
        let dir: LitStr = input.parse()?;
        let (mut checkpoint, mut quant, mut kernels, mut objective) = (None, None, None, None);
        while !input.is_empty() {
            input.parse::<Token![,]>()?;
            if input.is_empty() {
                break;
            }
            let key: Ident = input.parse()?;
            input.parse::<Token![:]>()?;
            match key.to_string().as_str() {
                "checkpoint" => checkpoint = Some(input.parse()?),
                "quant" => quant = Some(input.parse()?),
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
                            "unknown key `{other}`: a forward states `checkpoint`, `quant`, \
                             `kernels` and `objective`"
                        ),
                    ));
                }
            }
        }
        let missing = |key: &str| Error::new(name.span(), format!("the forward states no `{key}`"));
        let (kernels, kernels_dir) = kernels.ok_or_else(|| missing("kernels"))?;
        Ok(Self {
            checkpoint: checkpoint.ok_or_else(|| missing("checkpoint"))?,
            quant: quant.ok_or_else(|| missing("quant"))?,
            objective: objective.ok_or_else(|| missing("objective"))?,
            kernels,
            kernels_dir,
            name,
            dir,
        })
    }
}

/// An extent `weights.json` states, over the checkpoint's facts.
fn extent(stated: &Expr, checkpoint: &syn::Path) -> Result<TokenStream> {
    use syn::BinOp;
    match stated {
        Expr::Path(name) if name.path.get_ident().is_some() => {
            let fact = format_ident!("{}", name.path.segments[0].ident.to_string().to_uppercase());
            Ok(quote!(<C as #checkpoint>::#fact))
        }
        Expr::Lit(number) if matches!(number.lit, syn::Lit::Int(_)) => Ok(quote!(#number)),
        Expr::Paren(inner) => {
            let inner = extent(&inner.expr, checkpoint)?;
            Ok(quote!((#inner)))
        }
        Expr::Binary(binary)
            if matches!(
                binary.op,
                BinOp::Add(_) | BinOp::Sub(_) | BinOp::Mul(_) | BinOp::Div(_)
            ) =>
        {
            let (lhs, rhs) = (
                extent(&binary.left, checkpoint)?,
                extent(&binary.right, checkpoint)?,
            );
            let op = &binary.op;
            Ok(quote!(#lhs #op #rhs))
        }
        other => Err(Error::new_spanned(
            other,
            "an extent is a fact of the checkpoint, a number, or arithmetic on them",
        )),
    }
}

impl Body<'_> {
    /// The weights `weights.json` states, each with the extents it gives it: one is a row, two
    /// are rows and columns.
    fn weights(
        &mut self,
        stated: &serde_json::Value,
        from: &str,
        checkpoint: &syn::Path,
    ) -> Result<()> {
        let Some(stated) = stated.as_object() else {
            return Err(self.fail(format!("{from}: not an object")));
        };
        for (path, shape) in stated {
            // A key in underscores is a note on the others, not a weight.
            if path.starts_with("__") {
                continue;
            }
            let dims: Vec<String> = (shape.as_array().into_iter().flatten())
                .map(|dim| match dim {
                    serde_json::Value::String(text) => text.clone(),
                    other => other.to_string(),
                })
                .collect();
            let parsed = (dims.iter())
                .map(|dim| {
                    let stated: Expr = syn::parse_str(dim)
                        .map_err(|e| self.fail(format!("{from}: `{path}`: `{dim}`: {e}")))?;
                    extent(&stated, checkpoint)
                        .map_err(|e| self.fail(format!("{from}: `{path}`: `{dim}`: {e}")))
                })
                .collect::<Result<Vec<_>>>()?;
            let (rows, cols) = match parsed.as_slice() {
                [cols] => (quote!(1), cols.clone()),
                [rows, cols] => (rows.clone(), cols.clone()),
                _ => {
                    return Err(self.fail(format!(
                        "{from}: `{path}` has {} extents: a weight of one or two has a type",
                        parsed.len()
                    )));
                }
            };
            self.weights.push(Weight {
                ty: format_ident!("{}", type_name(path)),
                stated: dims.join(", "),
                path: path.clone(),
                rows,
                cols,
                read: false,
                layered: false,
            });
        }
        Ok(())
    }
}

/// A weight's path as a checkpoint spells it: a segment's trailing `_<digits>` is a segment of
/// its own.
fn spelled(path: &str) -> String {
    let segments = path
        .split('.')
        .map(|segment| match segment.rsplit_once('_') {
            Some((stem, digits))
                if !stem.is_empty()
                    && !digits.is_empty()
                    && digits.bytes().all(|digit| digit.is_ascii_digit()) =>
            {
                format!("{stem}.{digits}")
            }
            _ => segment.to_string(),
        });
    segments.collect::<Vec<_>>().join(".")
}

/// The forward's weights struct and its loader: where each weight it reads lies in the one
/// buffer, and the door a checkpoint's tensors come through to it.
///
/// `arch.json` says how the arch's checkpoints name a weight's tensors:
/// - `decoder_safetensors_root`: what the weights are under, `model` unless stated;
/// - `top_level_weights`: the weights that sit beside the root, not under it;
/// - `tied`: for a fact of the checkpoint, each weight that is another's bytes where it holds.
fn loader(
    forward: &Body,
    invocation: &Invocation,
    arch_json: &serde_json::Value,
    read: &[usize],
    layers: Option<&TokenStream>,
    arch_path: &std::path::Path,
) -> Result<TokenStream> {
    let (arch, checkpoint, quant) = (
        invocation.name.to_string(),
        &invocation.checkpoint,
        &invocation.quant,
    );
    let from = arch_path.display();
    // What names a tensor some other way is not read here: a build that needs it says so.
    for unread in [
        "decoder_safetensors_prefix",
        "weight_leaf_renames",
        "vision_safetensors_layout",
        "checkpoint_prefix",
        "borrows",
    ] {
        if arch_json.get(unread).is_some() {
            return Err(forward.fail(format!(
                "{from}: `{unread}` names tensors in a way `forward!` does not read yet"
            )));
        }
    }
    let root = match arch_json.get("decoder_safetensors_root") {
        None => "model",
        Some(root) => root.as_str().ok_or_else(|| {
            forward.fail(format!("{from}: `decoder_safetensors_root` is a string"))
        })?,
    };
    let under = match root.is_empty() {
        true => String::new(),
        false => format!("{root}."),
    };
    let beside: Vec<&str> = (arch_json.get("top_level_weights"))
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(serde_json::Value::as_str)
        .collect();
    let which = |path: &str| read.iter().position(|at| forward.weights[*at].path == path);

    // Each weight tied to another, and the checkpoint's fact it is tied under.
    let mut tied: Vec<(usize, usize, TokenStream)> = Vec::new();
    let stated = arch_json.get("tied").and_then(serde_json::Value::as_object);
    for (fact, pairs) in stated.into_iter().flatten() {
        let named = format_ident!("{}", fact.to_uppercase());
        for (weight, with) in pairs.as_object().into_iter().flatten() {
            let with = with.as_str().ok_or_else(|| {
                forward.fail(format!("{from}: `tied.{fact}.{weight}` names a weight"))
            })?;
            // A weight the forward does not read is tied to nothing here.
            if let (Some(weight), Some(with)) = (which(weight), which(with)) {
                tied.push((weight, with, quote!(<C as #checkpoint>::#named)));
            }
        }
    }

    let suffix = quote! {
        <<<Q as #quant::Quant>::SchemeDefault as #quant::storage::Stored>::Codes
            as #quant::storage::Named>::SUFFIX
    };
    let (mut each, mut arms, mut complete) = (Vec::new(), Vec::new(), Vec::new());
    for (index, at) in read.iter().enumerate() {
        let weight = &forward.weights[*at];
        let (ty, path) = (&weight.ty, &weight.path);
        let on_disk = spelled(path);
        let count = match (weight.layered, layers) {
            (true, Some(layers)) => layers.clone(),
            (true, None) => {
                return Err(forward.fail(format!(
                    "`{path}` is read a layer at a time, and `{arch}` has no loop"
                )));
            }
            (false, _) => quote!(1),
        };
        // Where it lies: after the one weight a kernel reads it after, or as the one weight
        // the checkpoint ties it to, else apart.
        let follows: Vec<usize> = (forward.after.iter())
            .filter(|(weight, _)| weight == at)
            .filter_map(|(_, of)| read.iter().position(|at| at == of))
            .collect();
        let tied_to: Vec<&(usize, usize, TokenStream)> =
            tied.iter().filter(|(tied, _, _)| *tied == index).collect();
        let (lies, ties) = match (follows.as_slice(), tied_to.as_slice()) {
            ([], []) => (
                quote!(::scratchy_inference::weights::Lies::Apart),
                quote!(false),
            ),
            ([of], []) => (
                quote!(::scratchy_inference::weights::Lies::After(#of)),
                quote!(false),
            ),
            ([], [(_, with, holds)]) => (
                quote! {
                    match #holds {
                        true => ::scratchy_inference::weights::Lies::As(#with),
                        false => ::scratchy_inference::weights::Lies::Apart,
                    }
                },
                quote!(#holds),
            ),
            _ => {
                return Err(forward.fail(format!(
                    "`{path}` lies in one place: after one weight a kernel reads it after, or \
                     as one weight its checkpoint ties it to"
                )));
            }
        };
        each.push(quote!(::scratchy_inference::weights::Weight {
            bytes: ::scratchy_inference::kernel::bytes::<#ty<C, Q>>(),
            layers: ::scratchy_inference::Layers::new(#count),
            lies: #lies,
        }));
        let is = match weight.layered {
            true => {
                let (prefix, stem) = (format!("{under}layers."), format!(".{on_disk}."));
                quote! {
                    ::scratchy_inference::weights::layer_of(tensor.name, #prefix, #stem, #suffix)
                }
            }
            false => {
                let stem = match beside.contains(&path.as_str()) {
                    true => format!("{on_disk}."),
                    false => format!("{under}{on_disk}."),
                };
                quote! {
                    ::scratchy_inference::weights::named(tensor.name, #stem, #suffix)
                        .then_some(::scratchy_inference::Layer::new(0))
                }
            }
        };
        arms.push(quote! {
            if let (false, Some(layer)) = (#ties, #is) {
                ::scratchy_inference::weights::admit::<#ty<C, Q>, _>(
                    #path,
                    tensor,
                    layer,
                    Self::WEIGHTS[#index].layers,
                )?;
                place
                    .place(tensor, from, Self::LAID.weights[#index].at(layer))
                    .map_err(::scratchy_inference::weights::Refused::Failed)?;
                found[#index] += 1;
                return Ok(());
            }
        });
        complete.push(quote! {
            if !(#ties) && found[#index] != Self::WEIGHTS[#index].layers.get() {
                return Err(::scratchy_inference::weights::Refused::Missing {
                    weight: #path,
                    found: found[#index],
                    layers: Self::WEIGHTS[#index].layers,
                });
            }
        });
    }
    let weights = read.len();
    let doc = format!(
        "The weights of `{arch}` at one checkpoint and quant, in the one buffer `B` its loader \
         fills: where each lies is a const, and [`Self::load`] is the one door a checkpoint's \
         tensors come through."
    );
    Ok(quote! {
        #[doc = #doc]
        pub struct Weights<C, Q, B> {
            buffer: B,
            of: ::core::marker::PhantomData<fn() -> (C, Q)>,
        }

        impl<C, Q, B> Weights<C, Q, B>
        where
            C: #checkpoint,
            <C as #checkpoint>::Elem: ::scratchy_inference::kernel::Element,
            Q: #quant::Quant<SchemeDefault = #quant::storage::Dense>,
        {
            /// Each weight the forward reads: a layer's bytes, its layers, and where it lies
            /// among the others at this checkpoint.
            pub const WEIGHTS: [::scratchy_inference::weights::Weight; #weights] = [#(#each),*];
            /// Where each weight lies, and the buffer's size.
            pub const LAID: ::scratchy_inference::weights::Layout<#weights> =
                ::scratchy_inference::weights::lay(
                    &Self::WEIGHTS,
                    ::scratchy_inference::color::ALIGN,
                );

            /// The buffer the weights lie in.
            pub fn buffer(&self) -> &B {
                &self.buffer
            }

            /// Load a checkpoint: each tensor that is a layer of a weight is checked against
            /// the weight's type and copied once, to its place. A checkpoint that lacks one,
            /// or holds one of another element or shape, is refused here and nowhere after.
            pub fn load<S, P>(
                source: &S,
                mut place: P,
            ) -> ::core::result::Result<Self, ::scratchy_inference::weights::Refused<P::Failed>>
            where
                S: ::scratchy_inference::weights::Source,
                P: ::scratchy_inference::weights::Place<S::From, Buffer = B>,
            {
                let mut found = [0u64; #weights];
                source.tensors(|tensor, from| {
                    #(#arms)*
                    Ok(())
                })?;
                #(#complete)*
                Ok(Self {
                    buffer: place.filled(),
                    of: ::core::marker::PhantomData,
                })
            }
        }
    })
}

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    Ok(expanded(&syn::parse2(input)?)?.tokens)
}

/// What a forward's declaration expands to, and what composing it needs of it.
pub(crate) struct Expanded {
    pub(crate) tokens: TokenStream,
    /// The traits of what its kinds are woven with.
    pub(crate) facts: Vec<TokenStream>,
}

pub(crate) fn expanded(invocation: &Invocation) -> Result<Expanded> {
    let fail = |message: String| Error::new(invocation.name.span(), message);
    let manifest = std::env::var("CARGO_MANIFEST_DIR")
        .map_err(|e| fail(format!("CARGO_MANIFEST_DIR: {e}")))?;
    let manifest = PathBuf::from(manifest);
    let arch = invocation.name.to_string();
    let models = manifest.join(invocation.dir.value());

    let source = models.join("dsl").join(format!("{arch}.py"));
    let text =
        std::fs::read_to_string(&source).map_err(|e| fail(format!("{}: {e}", source.display())))?;
    let ast = parse_python_file(&text)
        .map_err(|e| fail(format!("{}: {e}", source.display())))?
        .ast;
    let shapes = models.join("configs").join(&arch).join("weights.json");
    let stated = crate::checkpoint::read(&shapes).map_err(&fail)?;
    // An arch with nothing to declare has no `arch.json`.
    let arch_path = models.join("configs").join(&arch).join("arch.json");
    let arch_json = match arch_path.is_file() {
        true => crate::checkpoint::read(&arch_path).map_err(&fail)?,
        false => serde_json::Value::Null,
    };

    let kernels_dir = manifest.join(invocation.kernels_dir.value());
    let inventory = crate::kernel::inventory(&kernels_dir)?;
    let patterns = cover::patterns(&inventory);
    let cover = match invocation.objective.to_string().as_str() {
        "FewestKernels" => cover::choose(&ast, &patterns, &cover::FewestKernels),
        other => {
            return Err(Error::new(
                invocation.objective.span(),
                format!("no objective `{other}`: a cover is chosen by `FewestKernels`"),
            ));
        }
    }
    .map_err(|e| fail(format!("{}: {e}", source.display())))?;

    let mut forward = Body {
        span: invocation.name.span(),
        what: "forward",
        kernels: &invocation.kernels,
        inventory: &inventory,
        patterns: &patterns,
        generics: quote!(C, Q, S, D),
        params: (ast.params.iter())
            .map(|param| (param.name.to_string(), param.ty.to_string()))
            .collect(),
        inputs: Vec::new(),
        request: false,
        weights: Vec::new(),
        scalars: Vec::new(),
        number: false,
        facts: Vec::new(),
        values: Vec::new(),
        buffers: Vec::new(),
        shared: Vec::new(),
        scratch: Vec::new(),
        layered: false,
        after: Vec::new(),
        carried: Vec::new(),
        clock: 0,
    };
    forward.weights(
        &stated,
        &shapes.display().to_string(),
        &invocation.checkpoint,
    )?;

    let checkpoint = &invocation.checkpoint;
    let before = forward.block("Before", &cover.before, &HashMap::new())?;
    // The values the block before the loop named, and each block's uses.
    let first = before.buffers.clone();
    let mut blocks = vec![(before.from, before.to)];
    // The values an iteration hands the next.
    let mut around = HashMap::new();
    // How many times the loop runs: how many layers a weight read a layer at a time has.
    let layers = cover
        .looped
        .as_ref()
        .map(|looped| match looped.bound.parse::<u64>() {
            Ok(count) => quote!(#count),
            Err(_) => {
                let fact = format_ident!("{}", looped.bound.to_uppercase());
                quote!(<C as #checkpoint>::#fact)
            }
        });
    let (body, named, buffers) = match &cover.looped {
        None => (before.body, before.named, before.buffers),
        Some(looped) => {
            let each = forward.block("Each", &looped.each, &before.named)?;
            let last = forward.block("Last", &looped.last, &before.named)?;
            blocks.extend([(each.from, each.to), (last.from, last.to)]);
            // A value an iteration hands the next lies where the first was handed, live to
            // the iteration's end.
            for (name, value) in &each.buffers {
                if let Some(handed) = first.get(name) {
                    forward.shared.push(Share {
                        value: *value,
                        with: Place::Buffer(*handed),
                        holds: quote!(true),
                        at: each.to - 1,
                        kernel: None,
                    });
                    forward.buffers[*value].until = each.to - 1;
                    around.insert(name.clone(), *value);
                }
            }
            // A value read past the block that wrote it is live to that block's end, and in
            // each later block from its start to its last read there. One the iterations do
            // not hand on anew is the same value in every one of them: it is live over them
            // all.
            for (name, at) in forward.carried.clone() {
                let Some(handed) = first.get(&name) else {
                    continue;
                };
                let held = &mut forward.buffers[*handed];
                held.until = before.to - 1;
                let iterations = (each.from, each.to - 1);
                let mut live = Vec::new();
                match (at < each.to, around.contains_key(&name)) {
                    (true, true) => live.push((each.from, at)),
                    (true, false) => live.push(iterations),
                    (false, true) => live.push((last.from, at)),
                    (false, false) => live.extend([iterations, (last.from, at)]),
                }
                for (from, until) in live {
                    match held.beyond.iter_mut().find(|(start, _)| *start == from) {
                        Some((_, end)) => *end = until.max(*end),
                        None => held.beyond.push((from, until)),
                    }
                }
            }
            let bound = layers.clone().unwrap_or_default();
            // A value an iteration hands the next has the shape the first was handed.
            let carried = each.named.iter().filter_map(|(name, around)| {
                let first = before.named.get(name)?;
                let message = format!(
                    "`{}` has one shape around the loop over `{}`",
                    name.path.join("."),
                    looped.ivar
                );
                Some(quote!(
                    assert!(::scratchy_inference::kernel::same::<#around, #first>(), #message);
                ))
            });
            let (ahead, each_body, last_body) = (&before.body, &each.body, &last.body);
            let first = before.layered.then(|| quote!(let layer: u64 = 0;));
            let every = match each.layered {
                true => quote!(layer),
                false => quote!(_),
            };
            let end = last.layered.then(|| quote!(let layer: u64 = #bound - 1;));
            let ran = format!("the loop over `{}` runs at least once", looped.ivar);
            let body = vec![quote! {
                const {
                    assert!(#bound >= 1, #ran);
                    #(#carried)*
                }
                // The first layer's head, each layer's rest with the next one's head, and the
                // last layer's rest.
                {
                    #first
                    #(#ahead)*
                }
                for #every in 0..#bound - 1 {
                    #(#each_body)*
                }
                {
                    #end
                    #(#last_body)*
                }
            }];
            let (mut named, mut buffers) = (before.named, before.buffers);
            named.extend(last.named);
            buffers.extend(last.buffers);
            (body, named, buffers)
        }
    };

    // What it returns: a value's type by its name, or a state it took.
    let mut returned = Vec::new();
    for name in &ast.returns {
        let name_of = Name {
            path: vec![name.to_string()],
            at: None,
        };
        // What it returns is live to its end: the output reads it.
        if let Some(buffer) = buffers.get(&name_of) {
            forward.buffers[*buffer].until = forward.clock - 1;
        }
        let value = named.get(&name_of);
        match value {
            Some(value) => {
                let alias = format_ident!("{}", type_name(&name.to_string()));
                let doc = format!("`{name}`, which `{arch}` returns.");
                returned.push(quote! {
                    #[doc = #doc]
                    pub type #alias<C, Q, S, D> = #value;
                });
            }
            None if forward.params.iter().any(|(param, _)| name == param) => {}
            None => {
                return Err(fail(format!(
                    "{}: `{arch}` returns `{name}`, which it neither writes nor takes",
                    source.display()
                )));
            }
        }
    }

    let (quant, kernels) = (&invocation.quant, &invocation.kernels);
    let of_checkpoint = quote! {
        C: #checkpoint,
        <C as #checkpoint>::Elem: ::scratchy_inference::kernel::Element,
    };
    let of_quant = quote!(Q: #quant::Quant<SchemeDefault = #quant::storage::Dense>,);
    let facts = &forward.facts;
    let woven = match facts.is_empty() {
        true => quote!(),
        false => quote!(S: #(#facts)+*,),
    };

    // Which of the forward's weights each it reads is: those it does not read have no type.
    let read: Vec<usize> = (0..forward.weights.len())
        .filter(|at| forward.weights[*at].read)
        .collect();
    let loaded = loader(
        &forward,
        invocation,
        &arch_json,
        &read,
        layers.as_ref(),
        &arch_path,
    )?;
    let weights = forward
        .weights
        .iter()
        .filter(|weight| weight.read)
        .enumerate()
        .map(|(index, weight)| {
            let Weight { ty, rows, cols, .. } = weight;
            let doc = format!(
                "The weight `{}`: `[{}]` as its arch states it, of the checkpoint's element.",
                weight.path, weight.stated
            );
            quote! {
                #[doc = #doc]
                pub struct #ty<C, Q>(::core::marker::PhantomData<(C, Q)>);

                impl<C, Q> ::scratchy_inference::kernel::Value for #ty<C, Q>
                where
                    #of_checkpoint
                    #of_quant
                {
                    type Elem = <C as #checkpoint>::Elem;
                    const ROWS: ::scratchy_inference::Extent =
                        ::scratchy_inference::Extent::new(#rows);
                    const COLS: ::scratchy_inference::Extent =
                        ::scratchy_inference::Extent::new(#cols);
                }

                impl<C, Q> #ty<C, Q> {
                    /// Which of the forward's weights it is.
                    pub const WEIGHT: usize = #index;
                }

                impl<C, Q> ::scratchy_inference::kernel::Operand for #ty<C, Q>
                where
                    #of_checkpoint
                    #of_quant
                {
                    type Of = ::scratchy_inference::Layer;

                    fn bind<B: ::scratchy_inference::kernel::Bind>(
                        binds: &mut B,
                        index: ::scratchy_inference::kernel::Index,
                        of: ::scratchy_inference::Layer,
                    ) {
                        binds.weight(index, Weights::<C, Q, ()>::LAID.weights[#index].at(of));
                    }
                }
            }
        });
    let scalars = forward.scalars.iter().map(|fact| {
        let ty = format_ident!("{}", type_name(fact));
        let named = format_ident!("{}", fact.to_uppercase());
        let doc = format!("The checkpoint's `{fact}`, compiled into the kernels that read it.");
        quote! {
            #[doc = #doc]
            pub struct #ty<C>(::core::marker::PhantomData<C>);

            impl<C: #checkpoint> ::scratchy_inference::kernel::Scalar for #ty<C> {
                const VALUE: f64 = <C as #checkpoint>::#named as f64;
            }
        }
    });
    let number = forward.number.then(|| {
        quote! {
            /// A number the forward writes, by its bits.
            pub struct Number<const BITS: u64>;

            impl<const BITS: u64> ::scratchy_inference::kernel::Scalar for Number<BITS> {
                const VALUE: f64 = f64::from_bits(BITS);
            }
        }
    });
    let bounds = quote! {
        #of_checkpoint
        #of_quant
        #woven
        D: #kernels::Device,
    };
    let values = forward.values(&bounds);
    let region = forward.region(&arch, &bounds, &first, &blocks, &around)?;

    // A change to any file read here is a change to what is emitted.
    let read = [source.clone(), shapes]
        .into_iter()
        .chain(arch_path.is_file().then_some(arch_path))
        .chain(crate::scan::sources(&kernels_dir)?);
    let tracked = read.map(|path| {
        let path = path.to_string_lossy().into_owned();
        quote!(
            const _: &[u8] = include_bytes!(#path);
        )
    });

    let name = &invocation.name;
    let doc = format!(
        "The forward `{arch}`: its kernels, launched in order, at one checkpoint, quant, \
         weave and device."
    );
    let tokens = quote! {
        #(#tracked)*

        #(#weights)*

        #loaded

        #(#scalars)*

        #number

        #values

        #(#returned)*

        #region

        #[doc = #doc]
        pub fn #name<C, Q, S, D, L>(launcher: &mut L)
        where
            #of_checkpoint
            #of_quant
            #woven
            D: #kernels::Device,
            L: ::scratchy_inference::kernel::Launch,
        {
            #(#body)*
        }
    };
    Ok(Expanded {
        tokens,
        facts: forward.facts,
    })
}
