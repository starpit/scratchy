// SPDX-License-Identifier: Apache-2.0
//! `forward!`: a forward's `.py` as generic Rust.
//!
//! ```text
//! forward! {
//!     llama in "../../../../crates/models/arch",
//!     checkpoint: scratchy_models::llama::Checkpoint,
//!     quant: scratchy_quantizations in "../../../../crates/models/quantization/presets",
//!     kernels: target_kernels in "../kernels/src",
//!     objective: FewestKernelsThenValues,
//! }
//! ```
//!
//! - **`llama in "<dir>"`** is the forward `dsl/llama.py` of the models crate at `<dir>`, and
//!   its weights' shapes, `configs/llama/weights.json`. Paths are from the invoking crate.
//! - **`checkpoint`** is the arch's `Checkpoint` trait, and **`quant: <crate> in "<dir>"`** is
//!   where `Quant` and its storages are, and the presets `quant!` read them from: the keys
//!   their schemes state (`overrides`, `ignore`) are what a weight's path is matched against
//!   here, at expansion.
//! - **`kernels: <crate> in "<dir>"`** is the target's kernels and their sources. The `kernel!`
//!   declarations found there are the claim inventory: nothing else says what a kernel claims.
//! - **`objective`** is what the cover is chosen by ([`crate::cover::Objective`]). A forward
//!   names its own: there is no default.
//!
//! The forward's ops are covered by the inventory's claims at expansion. What is emitted is
//! generic over the checkpoint `C`, the quant `Q`, what the forward's states and step values
//! are woven with, `S` (the checkpoint's and the workload point's facts, by each kind's
//! `<Kind>Facts`), and the device `D`:
//! - **the function `llama`**, which launches the cover's kernels in order on the target's
//!   launcher. It takes the pipelines of the launches that run, the region as the target
//!   holds it (`launch::Holding`), the weights' buffer and its `Kinds`, the held buffers of
//!   each kind it reads. Each call names a
//!   kernel's own function with the types of what it reads and writes, and hands it where
//!   each operand lies: a value at its const offset of the region, a weight at its layer's
//!   place in the weights' buffer, a state's held buffers with the layer read. A use waits
//!   for the launches before it where the region's `BARRIERS` says so, a const of the
//!   instantiation. A loop runs its iterations after its first
//!   layer's head and before its last layer's tail, as the cover cut it, so an iteration's
//!   launches read this layer's weights and, past the cut, the next one's. Its first iteration
//!   is a block of its own (`First`): it is handed what the forward wrote before the loop, and
//!   every other what an iteration hands on, so the kernels that claim the one need not be
//!   those that claim the other;
//! - **alternatives under a const condition.** Where several kernels claim the same ops, each
//!   is called under its `REQUIRES`, a const of the instantiation, and the build fails unless
//!   exactly one holds;
//! - **a type per value** a kernel writes (`Each7<C, Q, S, D>`), whose element and extents are
//!   the shape the kernel states of it, one per value of a kernel's own, and an alias per value
//!   the forward returns (`Logits`). A value the forward carries around its loop has one
//!   shape, and past the first iteration is one kind of value: the build fails where an
//!   iteration writes another;
//! - **a type per weight** it reads (`SelfAttnQProj<C, Q>`), with the extents `weights.json`
//!   states. What it is stored as is what the kernels that read it say it is (`stored`):
//!   - a norm's gain is one tensor at the element the checkpoint states its gains in
//!     (`C::Scale`);
//!   - a `weight` or a `table` is stored as its storage's tensors, a type each
//!     (`SelfAttnQProjCodes<C, Q>`, `…Scale`, `…Offset`), with the element, the packing and
//!     the extents the storage states of it, over the weight's own extents. Its storage is a
//!     type of `Q`, `<Q as Stores<C>>::SelfAttnQProj`, resolved by the scheme's rules: an
//!     `ignore` entry its path ends with, else an `overrides` key its path ends with, else
//!     the scheme's default; a table by `tables` and `embedding`; and a weight the arch says a
//!     checkpoint ties to another (`arch.json`'s `tied`), under that fact of `C`, as the
//!     weight it is tied to. A scheme that states a module map or an `ignore` pattern has no
//!     reader here: the build fails on it;
//! - **the weights `Weights<C, Q, D>` and their loader**: where each tensor lies in the
//!   weights' one buffer is a const, laid by a const fn emitted here. A tensor read a layer at
//!   a time is the loop's count of tensors, a stride apart; one a kernel binds directly after
//!   another (`read gate.codes + up.codes`) lies there in every layer; a tied weight's tensors
//!   are the other's bytes; and a tensor a storage does not state has none. `Weights::load` is
//!   the one door: it reads each file's header once, checks each tensor that is a layer of a
//!   weight against its type, and fetches a file's tensors together, each copied once, to
//!   its place in the target's buffer, by as many threads and as many bytes a read as the
//!   device states (`FETCHERS`, `FETCHED`).
//!   `arch.json` says how the arch's checkpoints name a weight's tensors
//!   (`decoder_safetensors_root`, `top_level_weights`), and the storage gives the tensor's
//!   suffix. A tensor is taken as the checkpoint stores it; where its storage says a
//!   checkpoint's floats are cast to its element (a dense weight, to the activations'; a gain,
//!   to `C::Scale`), one stored in another float is cast as it is placed. A weight the forward
//!   writes with a kernel that fills what it claims (`rotary = rope_table(…)`) is no tensor:
//!   the loader has that kernel's function fill it, once, and the forward launches nothing for
//!   it;
//! - **a type per scalar** it reads: a fact of the checkpoint (`RmsNormEps<C>`), or a number
//!   the forward writes;
//! - **the region `Region<C, Q, S, D>`**, where each value lies, placed by const fns emitted
//!   here. Every value a kernel writes, and each kernel's scratch, is listed with the uses it
//!   is live over, counted at expansion; whether the instantiation has it, and whether it lies
//!   in another's buffer, are the `REQUIRES` of the kernel that writes it so. A name carried
//!   around the loop is one buffer. `PLACED` is each value's offset and the region's size, a
//!   const of the instantiation, and the build fails where a kernel would write over a value
//!   still to be read. Beside it: `LAUNCHES`, every launch as the device's compiler builds
//!   it, and `BARRIERS`, the uses that wait, from the same offsets and the kernels' roles;
//! - **what it keeps, `Kept<C, W>`**: the buffers of each kind of its states that is kept
//!   from step to step, each kind's under its name, woven with the checkpoint and a point of
//!   the workload (`KeptAt<C, W>`, as `infer!` weaves a step's kinds), and `Kept::hold`. It is
//!   the forward's, so every inference over the forward keeps the one type and steps one
//!   pool.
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

use crate::body::{Among, Body, Fill, Place, Share, Stated, Weight};
use crate::checkpoint::type_name;
use crate::cover::{self, Name};
use crate::kernel::Kept;

pub(crate) struct Invocation {
    pub(crate) name: Ident,
    pub(crate) dir: LitStr,
    pub(crate) checkpoint: syn::Path,
    pub(crate) quant: syn::Path,
    /// Where the quant's presets are, from the crate.
    pub(crate) quant_dir: LitStr,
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
                "quant" => {
                    let path: syn::Path = input.parse()?;
                    input.parse::<Token![in]>()?;
                    quant = Some((path, input.parse()?));
                }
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
        let (quant, quant_dir) = quant.ok_or_else(|| missing("quant"))?;
        Ok(Self {
            checkpoint: checkpoint.ok_or_else(|| missing("checkpoint"))?,
            quant,
            quant_dir,
            objective: objective.ok_or_else(|| missing("objective"))?,
            kernels,
            kernels_dir,
            name,
            dir,
        })
    }
}

/// An extent `weights.json` states, over the checkpoint's facts.
pub(crate) fn extent(stated: &Expr, checkpoint: &syn::Path) -> Result<TokenStream> {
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
                filled: false,
                kept: None,
                read_by: None,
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

/// One tensor of the forward's weights: a weight that is one tensor, or one of the tensors a
/// weight is stored as by its scheme.
struct Tensor {
    /// Which of the body's weights it is of, and which of that weight's tensors.
    weight: usize,
    role: usize,
    /// Its type's name, and what it is called where a checkpoint is refused for it.
    ty: Ident,
    named: String,
    /// Whether its storage states it, its name in the checkpoint after its weight's, and
    /// whether the checkpoint's floats are cast to its element: each a const of `C` and `Q`.
    stated: TokenStream,
    suffix: TokenStream,
    cast: TokenStream,
}

/// What each word of a tensor is XORed with as it is placed, a const of `C`, `Q` and `D`: the
/// top bit of each of its codes where they pack into words and the device holds codes of
/// their width signed (`Device::SIGNED_CODES`, a bit a width), else 0.
fn flip(kernels: &syn::Path, packs: &TokenStream) -> TokenStream {
    quote! {
        match #packs.bits() != 0
            && <D as #kernels::Device>::SIGNED_CODES >> #packs.bits() & 1 == 1
        {
            true => #packs.signs(),
            false => 0,
        }
    }
}

/// A weight the arch ties to another under a fact of the checkpoint: which of the body's
/// weights each is, and the fact, as the const it is.
struct Tied {
    weight: usize,
    with: usize,
    holds: TokenStream,
}

/// The forward's weights and their loader: where each tensor of the weights it reads lies in
/// the one buffer, and the door a checkpoint's tensors come through to it.
///
/// `arch.json` says how the arch's checkpoints name a weight's tensors, and which are one:
/// - `decoder_safetensors_root`: what the weights are under, `model` unless stated;
/// - `top_level_weights`: the weights that sit beside the root, not under it;
/// - `tied`: for a fact of the checkpoint, each weight that is another's bytes where it holds.
fn layout(
    forward: &Body,
    invocation: &Invocation,
    (arch_json, arch_path): (&serde_json::Value, &std::path::Path),
    tensors: &[Tensor],
    tied: &[Tied],
    layers: Option<&TokenStream>,
    bounds: &TokenStream,
) -> Result<TokenStream> {
    let (arch, kernels) = (invocation.name.to_string(), &invocation.kernels);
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
    // Which of the tensors a tensor of a weight is.
    let at_of = |weight: usize, role: usize| {
        (tensors.iter()).position(|tensor| (tensor.weight, tensor.role) == (weight, role))
    };

    let (mut each, mut arms, mut complete) = (Vec::new(), Vec::new(), Vec::new());
    let mut fills_at = Vec::new();
    for (index, tensor) in tensors.iter().enumerate() {
        let weight = &forward.weights[tensor.weight];
        let (ty, path, named) = (&tensor.ty, &weight.path, &tensor.named);
        let filled: Vec<&Fill> = (forward.fills.iter())
            .filter(|fill| fill.weight == tensor.weight)
            .collect();
        let count = match (weight.layered, layers) {
            (true, Some(layers)) => layers.clone(),
            (true, None) => {
                return Err(forward.fail(format!(
                    "`{path}` is read a layer at a time, and `{arch}` has no loop"
                )));
            }
            (false, _) => quote!(1),
        };
        // Where it lies: after the one tensor a kernel reads it after, or as the one tensor
        // the checkpoint ties it to, else apart. Each is the tensor's own place where none.
        let own = (tensor.weight, tensor.role);
        let follows: Vec<usize> = (forward.after.iter())
            .filter(|(tensor, _)| *tensor == own)
            .filter_map(|(_, (weight, role))| at_of(*weight, *role))
            .collect();
        let mut tied_to: Vec<(usize, &TokenStream)> = Vec::new();
        for Tied { with, holds, .. } in tied.iter().filter(|t| t.weight == tensor.weight) {
            let with = at_of(*with, tensor.role).ok_or_else(|| {
                forward.fail(format!(
                    "`{path}` is tied to `{}`, and the two are not stored as the same tensors",
                    forward.weights[*with].path
                ))
            })?;
            tied_to.push((with, holds));
        }
        if !filled.is_empty() && !(follows.is_empty() && tied_to.is_empty()) {
            return Err(forward.fail(format!(
                "`{path}` is filled at load: it lies apart, and is no other weight's bytes"
            )));
        }
        let (after, same) = match (follows.as_slice(), tied_to.as_slice()) {
            ([], []) => (quote!(#index), quote!(#index)),
            ([of], []) => (quote!(#of), quote!(#index)),
            ([], [(with, holds)]) => (quote!(#index), quote!(if #holds { #with } else { #index })),
            _ => {
                return Err(forward.fail(format!(
                    "`{named}` lies in one place: after one tensor a kernel reads it after, or \
                     as one tensor its checkpoint ties it to"
                )));
            }
        };
        each.push(quote! {
            (
                <#ty<C, Q> as #kernels::Value>::ROWS.get()
                    * <#ty<C, Q> as #kernels::Value>::COLS.get()
                    * ::core::mem::size_of::<<#ty<C, Q> as #kernels::Value>::Elem>() as u64,
                #count,
                #after,
                #same,
            )
        });
        // A weight a kernel fills is no tensor of the checkpoint: the kernel that claims it
        // fills it, once, where it lies.
        if !filled.is_empty() {
            for Fill {
                requires, fills, ..
            } in filled
            {
                fills_at.push(quote! {
                    if #requires {
                        into.fill::<#ty<C, Q>>(#kernels::launch::Layer::new(0), #fills);
                    }
                });
            }
            continue;
        }
        // Which layer of it a tensor is, by the tensor's name.
        let (on_disk, suffix) = (spelled(path), &tensor.suffix);
        let is = match weight.layered {
            true => {
                let (prefix, stem) = (format!("{under}layers."), format!(".{on_disk}."));
                quote!(Self::layer_of(name, #prefix, #stem, #suffix))
            }
            false => {
                let stem = match beside.contains(&path.as_str()) {
                    true => format!("{on_disk}."),
                    false => format!("{under}{on_disk}."),
                };
                quote!(Self::named(name, #stem, #suffix).then_some(0))
            }
        };
        // A tensor its storage does not state is none of the checkpoint's, and one tied to
        // another is the other's bytes: none of its own are placed.
        let (stated, cast) = (&tensor.stated, &tensor.cast);
        arms.push(quote! {
            if #stated
                && Self::TENSORS[#index].3 == #index
                && let Some(layer) = #is
            {
                Self::take::<#ty<C, Q>>(
                    #named,
                    tensor,
                    (layer, Self::TENSORS[#index].1),
                    #cast,
                    (from, &mut read),
                    (&mut *into, &mut fetches),
                )?;
                found[#index] += 1;
                continue;
            }
        });
        complete.push(quote! {
            if #stated
                && Self::TENSORS[#index].3 == #index
                && found[#index] != Self::TENSORS[#index].1
            {
                return Err(Refused::Missing { weight: #named });
            }
        });
    }
    // The checkpoint's element of each of the target's.
    let stored = (crate::kernel::elems().into_iter())
        .zip(["F16", "BF16", "F32", "U32", "I32", "I8", "U8"])
        .map(|(elem, dtype)| {
            let dtype = format_ident!("{dtype}");
            quote!(::safetensors::Dtype::#dtype => <#elem as #kernels::Elem>::IS == E::IS)
        });
    let count = tensors.len();
    let doc = format!(
        "The weights of `{arch}` at one checkpoint and quant, in their one buffer on a device: \
         where each of their tensors lies is a const, and [`Self::load`] is the one door a \
         checkpoint's tensors come through."
    );
    Ok(quote! {
        /// Why a checkpoint is not the forward's weights. The loader is the one door: what
        /// comes through it is the forward's weights, and nothing checks them again.
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub enum Refused {
            /// A file is no safetensors file.
            File,
            /// A tensor's element is not the one the weight is stored at.
            Elem { weight: &'static str },
            /// A tensor's extents are not the weight's.
            Shape { weight: &'static str },
            /// A tensor is of a layer the forward does not have.
            Layer { weight: &'static str },
            /// The checkpoint does not hold each layer of a weight once.
            Missing { weight: &'static str },
            /// A file's bytes were not read.
            Read { kind: ::std::io::ErrorKind },
        }

        impl ::core::fmt::Display for Refused {
            fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                match self {
                    Self::File => f.write_str("a file is no safetensors file"),
                    Self::Elem { weight } => {
                        write!(f, "`{weight}` is stored at another element")
                    }
                    Self::Shape { weight } => write!(f, "`{weight}` has other extents"),
                    Self::Layer { weight } => {
                        write!(f, "`{weight}` is of a layer the forward does not have")
                    }
                    Self::Missing { weight } => {
                        write!(f, "`{weight}` is not held once a layer")
                    }
                    Self::Read { kind } => write!(f, "a file's bytes were not read: {kind}"),
                }
            }
        }

        impl ::core::error::Error for Refused {}

        /// A layer of a tensor to bring from a checkpoint's file to where it lies in the
        /// weights' buffer: where its bytes start in the file, where they lie and how many
        /// they are, and the flip the buffer holds them under.
        struct Fetch {
            from: u64,
            at: usize,
            bytes: usize,
            flip: u32,
        }

        #[doc = #doc]
        pub struct Weights<C, Q, D>(::core::marker::PhantomData<(C, Q, D)>);

        impl<C, Q, D> Weights<C, Q, D>
        where
            #bounds
            D: #kernels::Device,
        {
            /// Each tensor of the weights the forward reads: a layer's bytes, its layers, the
            /// tensor a kernel reads it directly after, and the tensor whose bytes it is at
            /// this checkpoint. Each of the last two is the tensor itself where there is
            /// none. A tensor its weight's storage does not state has no bytes.
            pub const TENSORS: [(u64, u64, usize, usize); #count] = [#(#each),*];
            /// Each tensor's offset and the stride of its layers, and the buffer's size.
            pub const LAID: ([(u64, u64); #count], u64) =
                Self::lay(&Self::TENSORS, <D as #kernels::Device>::ALIGN);

            /// Load a checkpoint from its files, each a safetensors file: each tensor that
            /// is a layer of one of the weights' is checked against that tensor's type, by
            /// what the file's header says of it, and placed once, where the kernels read
            /// it. A checkpoint that lacks one, or holds one of another element or shape, is
            /// refused here and nowhere after. A weight a kernel fills from the checkpoint's
            /// facts is filled once, there too.
            ///
            /// A file's tensors are fetched together ([`Self::fetch`]), once its header has
            /// been checked.
            pub fn load<S: #kernels::Stored>(
                files: &[S],
                into: &mut #kernels::launch::Buffer<Self>,
            ) -> ::core::result::Result<(), Refused> {
                let mut found = [0u64; #count];
                for file in files {
                    let (header, tensors) =
                        ::safetensors::SafeTensors::read_metadata(file.file())
                            .map_err(|_| Refused::File)?;
                    // A file's tensors start after its header and the eight bytes that
                    // state the header's length.
                    let starts = (header + 8) as u64;
                    let mut read = file.reader().map_err(Self::unread)?;
                    let mut fetches = ::std::vec::Vec::new();
                    for (name, tensor) in tensors.tensors() {
                        let name = name.as_str();
                        let from = #kernels::launch::Bytes::new(
                            starts + tensor.data_offsets.0 as u64,
                        );
                        #(#arms)*
                    }
                    Self::fetch(file, &fetches, into.bytes()).map_err(Self::unread)?;
                }
                #(#complete)*
                #(#fills_at)*
                Ok(())
            }

            /// The layer a tensor's name states, where it is `prefix`, a layer, `stem`, then
            /// the `suffix` its storage gives the tensor.
            fn layer_of(name: &str, prefix: &str, stem: &str, suffix: &str) -> Option<u64> {
                let digits = (name.strip_prefix(prefix)?)
                    .strip_suffix(suffix)?
                    .strip_suffix(stem)?;
                let canonical = digits == "0" || !digits.starts_with('0');
                match canonical && digits.bytes().all(|digit| digit.is_ascii_digit()) {
                    true => digits.parse().ok(),
                    false => None,
                }
            }

            /// Whether a tensor's name is `stem`, then the `suffix` its storage gives it.
            fn named(name: &str, stem: &str, suffix: &str) -> bool {
                name.strip_suffix(suffix) == Some(stem)
            }

            /// Whether a checkpoint's element is the target's `E`.
            fn stored_as<E: #kernels::Elem>(dtype: ::safetensors::Dtype) -> bool {
                match dtype {
                    #(#stored,)*
                    _ => false,
                }
            }

            /// Bring each of `fetches` from `file` to where it lies in `held`, the weights'
            /// buffer, as the buffer holds it: as it is stored, or each word of four XOR its
            /// flip. The one copy that places a weight where the kernels read it, and as they
            /// read it.
            ///
            /// Each of the device's `FETCHERS` threads reads through a reader of its own into
            /// memory of its own, the device's `FETCHED` bytes of the buffer at a time, and
            /// copies from there. Nothing is read through a mapping of the file, so a mapped
            /// checkpoint is never resident beside the buffer it is loaded into; and nothing
            /// is read straight into the buffer, which is not memory every system reads a
            /// file into.
            fn fetch<S: #kernels::Stored + ?Sized>(
                file: &S,
                fetches: &[Fetch],
                held: &mut [u8],
            ) -> ::std::io::Result<()> {
                const {
                    assert!(
                        <D as #kernels::Device>::FETCHED > 0,
                        "a read brings some of the buffer"
                    )
                };
                let fetched = <D as #kernels::Device>::FETCHED as usize;
                let parts = ::std::sync::Mutex::new(held.chunks_mut(fetched).enumerate());
                ::std::thread::scope(|scope| {
                    let fetchers: ::std::vec::Vec<_> = (0..<D as #kernels::Device>::FETCHERS)
                        .map(|_| {
                            scope.spawn(|| -> ::std::io::Result<()> {
                                let mut read = file.reader()?;
                                let mut staged = ::std::vec![0u8; fetched];
                                loop {
                                    let part = (parts.lock())
                                        .unwrap_or_else(::std::sync::PoisonError::into_inner)
                                        .next();
                                    let Some((nth, held)) = part else {
                                        return Ok(());
                                    };
                                    // What of each fetch lies in this part of the buffer.
                                    let lies = nth * fetched..nth * fetched + held.len();
                                    for fetch in fetches {
                                        let (start, end) = (
                                            fetch.at.max(lies.start),
                                            (fetch.at + fetch.bytes).min(lies.end),
                                        );
                                        if start >= end {
                                            continue;
                                        }
                                        let staged = &mut staged[..end - start];
                                        let from = fetch.from + (start - fetch.at) as u64;
                                        read(#kernels::launch::Bytes::new(from), staged)?;
                                        let held =
                                            &mut held[start - lies.start..end - lies.start];
                                        if fetch.flip == 0 {
                                            held.copy_from_slice(staged);
                                            continue;
                                        }
                                        let (held, stored) = (
                                            held.as_chunks_mut::<4>().0,
                                            staged.as_chunks::<4>().0,
                                        );
                                        for (held, stored) in held.iter_mut().zip(stored) {
                                            *held = (u32::from_le_bytes(*stored) ^ fetch.flip)
                                                .to_le_bytes();
                                        }
                                    }
                                }
                            })
                        })
                        .collect();
                    (fetchers.into_iter()).try_for_each(|fetcher| {
                        (fetcher.join())
                            .unwrap_or_else(|panic| ::std::panic::resume_unwind(panic))
                    })
                })
            }

            /// Why a file's bytes were not read.
            fn unread(error: ::std::io::Error) -> Refused {
                Refused::Read { kind: error.kind() }
            }

            /// Take a tensor as a layer of `V`, one of the weights' tensors, to be placed
            /// where the kernels read it: the forward has the layer, the tensor's extents
            /// are `V`'s rows and columns (its columns alone where it is one row), and its
            /// element is `V`'s, whose bytes are fetched with its file's as the device holds
            /// them (as stored, or each word XOR `V`'s flip), or, where the checkpoint's
            /// floats are cast to `V`'s, a float, read here and each element cast as it is
            /// placed. `from` is where the tensor's bytes start in its file, and `read` a
            /// reader of that file.
            fn take<V>(
                weight: &'static str,
                tensor: &::safetensors::tensor::TensorInfo,
                (layer, layers): (u64, u64),
                cast: bool,
                (from, read): (
                    #kernels::launch::Bytes,
                    &mut impl FnMut(#kernels::launch::Bytes, &mut [u8]) -> ::std::io::Result<()>,
                ),
                (into, fetches): (
                    &mut #kernels::launch::Buffer<Self>,
                    &mut ::std::vec::Vec<Fetch>,
                ),
            ) -> ::core::result::Result<(), Refused>
            where
                V: #kernels::Value<Elem: #kernels::launch::Plain>
                    + #kernels::Layered<Self>
                    + #kernels::Held<Self>,
            {
                if layer >= layers {
                    return Err(Refused::Layer { weight });
                }
                // Where the layer lies in the weights' buffer.
                let at = (<V as #kernels::Layered<Self>>::AT.get()
                    + layer * <V as #kernels::Layered<Self>>::STRIDE.get())
                    as usize;
                let layer = #kernels::launch::Layer::new(layer);
                let (rows, cols) = (V::ROWS.get() as usize, V::COLS.get() as usize);
                let shaped = match tensor.shape.as_slice() {
                    [only] => rows == 1 && *only == cols,
                    [first, second] => (*first, *second) == (rows, cols),
                    _ => false,
                };
                if !shaped {
                    return Err(Refused::Shape { weight });
                }
                if Self::stored_as::<V::Elem>(tensor.dtype) {
                    const {
                        assert!(
                            <V as #kernels::Held<Self>>::FLIP.get() == 0
                                || (<V as #kernels::Layered<Self>>::AT.get().is_multiple_of(4)
                                    && <V as #kernels::Layered<Self>>::STRIDE
                                        .get()
                                        .is_multiple_of(4)
                                    && (V::ROWS.get()
                                        * V::COLS.get()
                                        * ::core::mem::size_of::<V::Elem>() as u64)
                                        .is_multiple_of(4)),
                            "a flipped tensor is whole words, and lies at one"
                        )
                    };
                    fetches.push(Fetch {
                        from: from.get(),
                        at,
                        bytes: rows * cols * ::core::mem::size_of::<V::Elem>(),
                        flip: <V as #kernels::Held<Self>>::FLIP.get(),
                    });
                    return Ok(());
                }
                let mut placed = false;
                if cast {
                    let mut stored =
                        ::std::vec![0u8; tensor.data_offsets.1 - tensor.data_offsets.0];
                    read(from, &mut stored).map_err(Self::unread)?;
                    into.fill::<V>(layer, |entries| {
                        placed = match tensor.dtype {
                            ::safetensors::Dtype::F16 => <V::Elem as #kernels::Elem>::cast(
                                stored.chunks_exact(2).map(|bytes| {
                                    ::half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
                                }),
                                entries,
                            ),
                            ::safetensors::Dtype::BF16 => <V::Elem as #kernels::Elem>::cast(
                                stored.chunks_exact(2).map(|bytes| {
                                    ::half::bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
                                }),
                                entries,
                            ),
                            ::safetensors::Dtype::F32 => <V::Elem as #kernels::Elem>::cast(
                                stored.chunks_exact(4).map(|bytes| {
                                    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
                                }),
                                entries,
                            ),
                            _ => false,
                        };
                    });
                }
                match placed {
                    true => Ok(()),
                    false => Err(Refused::Elem { weight }),
                }
            }

            /// Where each tensor lies:
            /// - a tensor a layer is that many of one size, a stride apart;
            /// - a tensor a kernel reads directly after another, as one buffer, lies there
            ///   layer by layer;
            /// - a tensor of a weight a checkpoint ties to another is the other's bytes.
            const fn lay<const N: usize>(
                weights: &[(u64, u64, usize, usize); N],
                align: u64,
            ) -> ([(u64, u64); N], u64) {
                let mut at = 0;
                while at < N {
                    let (bytes, layers, before, same) = weights[at];
                    assert!(
                        layers == weights[before].1,
                        "weights read as one buffer have as many layers"
                    );
                    assert!(
                        bytes == weights[same].0 && layers == weights[same].1,
                        "tied weights are one size"
                    );
                    assert!(
                        weights[same].3 == same,
                        "a weight is tied to one that has bytes of its own"
                    );
                    at += 1;
                }
                let (mut offsets, mut strides) = ([0u64; N], [0u64; N]);
                let mut size = 0u64;
                // A run starts at a weight that follows none and has bytes of its own.
                let mut first = 0;
                while first < N {
                    if weights[first].2 == first && weights[first].3 == first {
                        // The run's bytes a layer: the weights that follow one another from
                        // here.
                        let mut run = weights[first].0;
                        let mut last = first;
                        let mut next = 0;
                        while next < N {
                            if next != last && weights[next].2 == last {
                                offsets[next] = run;
                                run += weights[next].0;
                                last = next;
                                next = 0;
                            } else {
                                next += 1;
                            }
                        }
                        let stride = run.div_ceil(align) * align;
                        let base = size.div_ceil(align) * align;
                        // Every weight of the run, from the run's start.
                        let mut member = 0;
                        while member < N {
                            let mut head = member;
                            while weights[head].2 != head {
                                head = weights[head].2;
                            }
                            if head == first && weights[member].3 == member {
                                offsets[member] += base;
                                strides[member] = stride;
                            }
                            member += 1;
                        }
                        size = base + stride * weights[first].1;
                    }
                    first += 1;
                }
                let mut laid = [(0u64, 0u64); N];
                let mut at = 0;
                while at < N {
                    let same = weights[at].3;
                    laid[at] = (offsets[same], strides[same]);
                    at += 1;
                }
                (laid, size)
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
    /// The facts of the checkpoint its weights are tied under, each as the checkpoint's type
    /// for it: what a checkpoint it runs at answers.
    pub(crate) tying: Vec<Ident>,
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
    let arch = invocation.name.to_string();
    let models = manifest.join(invocation.dir.value());

    let source = models.join("dsl").join(format!("{arch}.py"));
    let text =
        std::fs::read_to_string(&source).map_err(|e| fail(format!("{}: {e}", source.display())))?;
    let ast = parse_python_file(&text)
        .map_err(|e| fail(format!("{}: {e}", source.display())))?
        .ast;
    let shapes = models.join("configs").join(&arch).join("weights.json");
    let stated = crate::checkpoint::read(&shapes).map_err(|e| fail(e.to_string()))?;
    // An arch with nothing to declare has no `arch.json`.
    let arch_path = models.join("configs").join(&arch).join("arch.json");
    let arch_json = match arch_path.is_file() {
        true => crate::checkpoint::read(&arch_path).map_err(|e| fail(e.to_string()))?,
        false => serde_json::Value::Null,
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
    .map_err(|e| fail(format!("{}: {e}", source.display())))?;

    let mut forward = Body {
        span: invocation.name.span(),
        what: "forward",
        kernels: &invocation.kernels,
        checkpoint: Some(&invocation.checkpoint),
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
        takes: Vec::new(),
        launches: Vec::new(),
        claims: Vec::new(),
        covers: Vec::new(),
        choices: Vec::new(),
        accesses: Vec::new(),
        values: Vec::new(),
        buffers: Vec::new(),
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
    forward.weights(
        &stated,
        &shapes.display().to_string(),
        &invocation.checkpoint,
    )?;

    let (checkpoint, kernels) = (&invocation.checkpoint, &invocation.kernels);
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
    // Each cut of the loop an instantiation may run, as its own uses and values: one for a
    // forward with no loop, and for a loop every cover of which one cut keeps whole.
    struct Emitted {
        stated: Stated,
        body: Vec<TokenStream>,
        /// The values the block before the loop named, each block's uses, and the values an
        /// iteration hands the next.
        first: HashMap<Name, usize>,
        blocks: Vec<(u32, u32)>,
        around: HashMap<Name, usize>,
        among: Option<Among>,
        /// The type of each value the forward returns, in order.
        returns: Vec<Option<TokenStream>>,
        launched: (usize, usize),
    }
    let several = cover.cuts.len() > 1;
    let mut cuts: Vec<Emitted> = Vec::new();
    for (at, cut) in cover.cuts.iter().enumerate() {
        forward.tables = match several {
            true => format_ident!("Cut{}", cut.head.to_string()),
            false => format_ident!("Region"),
        };
        let tag = |block: &str| match several {
            true => format!("Cut{}{block}", cut.head),
            false => block.to_string(),
        };
        let before = forward.block(&tag("Before"), &cut.before, &HashMap::new())?;
        // The values the block before the loop named, and each block's uses.
        let first = before.buffers.clone();
        let mut blocks = vec![(before.from, before.to)];
        // The values an iteration hands the next.
        let mut around = HashMap::new();
        let mut iteration = (0, 0);
        let (body, named, buffers) = match (&cover.looped, &cut.around) {
            (Some(looped), Some((each, last))) => {
                // The first iteration is handed what the block before the loop wrote, and every
                // other what an iteration hands on: two kinds of value, where a kernel's facts
                // of the one are not the other's. So the first is a block of its own, typed by
                // what it is handed, and the others are typed by what it hands on.
                let opening = forward.block(&tag("First"), each, &before.named)?;
                let mut handed = before.named.clone();
                for (name, value) in &opening.named {
                    if before.named.contains_key(name) {
                        handed.insert(name.clone(), value.clone());
                    }
                }
                let each = forward.block(&tag("Each"), each, &handed)?;
                let last = forward.block(&tag("Last"), last, &handed)?;
                blocks.extend([
                    (opening.from, opening.to),
                    (each.from, each.to),
                    (last.from, last.to),
                ]);
                iteration = (each.from, each.to);
                // A value an iteration hands the next lies where the first was handed, live to
                // the iteration's end.
                for block in [&opening, &each] {
                    for (name, value) in &block.buffers {
                        if let Some(handed) = first.get(name) {
                            forward.shared.push(Share {
                                value: *value,
                                with: Place::Buffer(*handed),
                                holds: quote!(true),
                                at: block.to - 1,
                                kernel: None,
                            });
                            forward.buffers[*value].until = Some(block.to - 1);
                            around.insert(name.clone(), *value);
                        }
                    }
                }
                // A value read past the block that wrote it is live to that block's end, and in
                // each later block from its start to its read there: where the use that reads it
                // runs. One the iterations do not hand on anew is the same value in every one of
                // them: it is live over them all, and over the blocks between its write and its
                // read.
                for (name, at) in forward.carried.clone() {
                    let Some(handed) = first.get(&name) else {
                        continue;
                    };
                    let held = &mut forward.buffers[*handed];
                    let iterations = (opening.from, each.to - 1);
                    let mut live: Vec<(u32, u32, Vec<u32>)> = (held.writes.iter())
                        .map(|written| (*written, before.to - 1, vec![*written, at]))
                        .collect();
                    let block = match at {
                        at if at < opening.to => &opening,
                        at if at < each.to => &each,
                        _ => &last,
                    };
                    match (around.contains_key(&name), at < opening.to, at < each.to) {
                        // Handed on anew: what the block reads is what it was handed.
                        (true, _, _) => live.push((block.from, at, vec![at])),
                        (false, true, _) => live.push((opening.from, at, vec![at])),
                        (false, false, true) => live.push((iterations.0, iterations.1, vec![at])),
                        (false, false, false) => live.extend([
                            (iterations.0, iterations.1, vec![at]),
                            (last.from, at, vec![at]),
                        ]),
                    }
                    held.beyond.extend(live);
                }
                let bound = layers.clone().unwrap_or_default();
                // A value the first iteration hands on has the shape it was handed, and one
                // every other iteration hands on is the kind of value it was handed.
                let shaped = |around: &TokenStream, first: &TokenStream| {
                    quote! {
                        <#around as #kernels::Value>::ROWS.get()
                            == <#first as #kernels::Value>::ROWS.get()
                            && <#around as #kernels::Value>::COLS.get()
                                == <#first as #kernels::Value>::COLS.get()
                            && <<#around as #kernels::Value>::Elem as #kernels::Elem>::IS
                                == <<#first as #kernels::Value>::Elem as #kernels::Elem>::IS
                    }
                };
                let carried = each.named.iter().filter_map(|(name, again)| {
                    let (first, opened) = (before.named.get(name)?, opening.named.get(name)?);
                    let named = name.path.join(".");
                    let shape = format!(
                        "`{named}` has one shape around the loop over `{}`",
                        looped.ivar
                    );
                    let kind = format!(
                        "`{named}` is one kind of value around the loop over `{}`, after its \
                         first iteration",
                        looped.ivar
                    );
                    let (once, every) = (shaped(opened, first), shaped(again, opened));
                    Some(quote! {
                        assert!(#once, #shape);
                        assert!(#every, #shape);
                        assert!(
                            <#again as #kernels::Value>::GATHERED
                                == <#opened as #kernels::Value>::GATHERED,
                            #kind
                        );
                    })
                });
                let (ahead, last_body) = (&before.body, &last.body);
                let (opening_body, each_body) = (&opening.body, &each.body);
                let first = before.layered.then(|| quote!(let layer: u64 = 0;));
                let opens = opening.layered.then(|| quote!(let layer: u64 = 0;));
                let every = match each.layered {
                    true => quote!(layer),
                    false => quote!(_),
                };
                let end = last.layered.then(|| quote!(let layer: u64 = #bound - 1;));
                let ran = format!(
                    "the loop over `{}` runs at least twice: its first iteration is handed what \
                     the forward wrote before it, and its last what an iteration hands on",
                    looped.ivar
                );
                let body = vec![quote! {
                    const {
                        assert!(#bound >= 2, #ran);
                        #(#carried)*
                    }
                    // The first layer's head; the first layer's rest with the second one's head;
                    // each later layer's rest with the next one's head; and the last layer's
                    // rest.
                    {
                        #first
                        #(#ahead)*
                    }
                    {
                        #opens
                        #(#opening_body)*
                    }
                    for #every in 1..#bound - 1 {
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
            _ => (before.body, before.named, before.buffers),
        };

        // What it returns: a value's type by its name, or a state it took.
        let mut returns = Vec::new();
        for name in &ast.returns {
            let name_of = Name {
                path: vec![name.to_string()],
                at: None,
            };
            // What it returns is live to its end: the output reads it.
            if let Some(buffer) = buffers.get(&name_of) {
                forward.buffers[*buffer].until = Some(forward.clock - 1);
            }
            let value = named.get(&name_of);
            if value.is_none() && !forward.params.iter().any(|(param, _)| name == param) {
                return Err(fail(format!(
                    "{}: `{arch}` returns `{name}`, which it neither writes nor takes",
                    source.display()
                )));
            }
            returns.push(value.cloned());
        }
        let among = several.then(|| Among {
            cut: at,
            iteration,
            uncut: cut.uncut.clone(),
        });
        cuts.push(Emitted {
            launched: forward.launched(),
            stated: forward.stated(),
            body,
            first,
            blocks,
            around,
            among,
            returns,
        });
    }

    let quant = &invocation.quant;
    let facts = &forward.facts;
    let woven = match facts.is_empty() {
        true => quote!(),
        false => quote!(S: #(#facts)+*,),
    };

    // Which of the forward's weights each it reads is: those it does not read have no type.
    let read: Vec<usize> = (0..forward.weights.len())
        .filter(|at| forward.weights[*at].read)
        .collect();
    let which = |path: &str| (read.iter().copied()).find(|at| forward.weights[*at].path == path);
    // Each weight tied to another, the checkpoint's fact it is tied under, and that fact as
    // the type the checkpoint has for it.
    let mut tied: Vec<Tied> = Vec::new();
    let mut whether: Vec<(usize, Ident)> = Vec::new();
    let stated = arch_json.get("tied").and_then(serde_json::Value::as_object);
    for (fact, pairs) in stated.into_iter().flatten() {
        let named = format_ident!("{}", fact.to_uppercase());
        for (weight, with) in pairs.as_object().into_iter().flatten() {
            let with = with.as_str().ok_or_else(|| {
                fail(format!(
                    "{}: `tied.{fact}.{weight}` names a weight",
                    arch_path.display()
                ))
            })?;
            // A weight the forward does not read is tied to nothing here.
            if let (Some(weight), Some(with)) = (which(weight), which(with)) {
                tied.push(Tied {
                    weight,
                    with,
                    holds: quote!(<C as #checkpoint>::#named),
                });
                whether.push((weight, format_ident!("Whether{}", type_name(fact))));
            }
        }
    }
    let mut tying: Vec<&Ident> = whether.iter().map(|(_, fact)| fact).collect();
    tying.sort();
    tying.dedup();
    let tying: Vec<Ident> = tying.into_iter().cloned().collect();
    let of_weights = runs_at(invocation, &tying, &quote!());

    // What a quant stores each weight as that its kernels read by its tensors: the storage
    // the preset states for it, by the scheme's own rules.
    let presets = manifest.join(invocation.quant_dir.value());
    let (keys, preset_files) = crate::quant::Keys::read(&presets)?;
    let q = quote!(<Q as #quant::Quant>);
    // The first of `keys` a preset states, else `last`.
    let first_stated = |keys: Vec<&Ident>, last: TokenStream| {
        (keys.into_iter().rev()).fold(
            last,
            |otherwise, key| quote!(<#q::#key as #quant::storage::Or>::Out<#otherwise>),
        )
    };
    let default = quote!(#q::SchemeDefault);
    // A module map, where a preset states one, is authoritative: what it does not list is
    // dense.
    let mapped = |otherwise: TokenStream| {
        quote! {
            <#q::SchemeModulesMap as #quant::scheme_modules::Map>::Of<
                #quant::storage::Unstated,
                #otherwise,
            >
        }
    };
    // An `ignore` entry keeps the weights whose path ends with it dense.
    let ignored = |path: &str| -> Vec<&Ident> {
        (keys.ignores.iter())
            .filter(|(entry, _)| path.ends_with(entry.as_str()))
            .map(|(_, ident)| ident)
            .collect()
    };
    // An override holds the weights whose path ends with its key; one that names a table
    // holds it where either ends with the other at a segment.
    let overridden = |path: &str| -> Vec<&Ident> {
        (keys.overrides.iter())
            .filter(|(key, _)| path.ends_with(key.as_str()))
            .map(|(_, ident)| ident)
            .collect()
    };
    let naming = |path: &str| -> Vec<&Ident> {
        (keys.overrides.iter())
            .filter(|(key, _)| {
                *key == path
                    || key.ends_with(&format!(".{path}"))
                    || path.ends_with(&format!(".{key}"))
            })
            .map(|(_, ident)| ident)
            .collect()
    };
    let stores = |at: usize| -> Option<TokenStream> {
        let weight = &forward.weights[at];
        let path = weight.path.as_str();
        match weight.kept? {
            Kept::NormGain => None,
            // A weight is at its override, else the default.
            Kept::Weight => Some(first_stated(
                ignored(path),
                mapped(first_stated(overridden(path), default.clone())),
            )),
            // A table is at the scheme's storages only where the scheme quantizes its
            // tables. One a head is tied to is the head's: at its override, else the
            // default. One that is not is the default's only where the scheme says the
            // embedding is quantized too.
            Kept::Table => {
                let untied = mapped(first_stated(
                    naming(path),
                    quote!(<#q::SchemeEmbedding as #quant::scheme_embedding::Embedding>::Of<#default>),
                ));
                let head = (tied.iter().zip(&whether))
                    .find(|(tie, _)| tie.with == at)
                    .map(|(_, (_, fact))| fact);
                let table = match head {
                    Some(fact) => {
                        let tied = mapped(first_stated(naming(path), default.clone()));
                        quote!(<<C as #checkpoint>::#fact as Tie>::Pick<#tied, #untied>)
                    }
                    None => untied,
                };
                Some(first_stated(
                    ignored(path),
                    quote!(<#q::SchemeTables as #quant::scheme_tables::Tables>::Of<#table>),
                ))
            }
        }
    };
    let unread = (keys.ignores.keys())
        .find(|entry| entry.starts_with("re:"))
        .map(|entry| format!("`scheme.ignore`'s `{entry}` names modules by a pattern"))
        .or_else(|| {
            (keys.modules.keys().next())
                .map(|key| format!("`scheme.modules.{key}` names a module of one layer"))
        });
    let mut storages: Vec<(usize, TokenStream)> = Vec::new();
    for at in read.iter().copied() {
        let Some(own) = stores(at) else {
            continue;
        };
        if let Some(unread) = &unread {
            return Err(fail(format!(
                "{}: {unread}, which `forward!` does not read yet",
                presets.display()
            )));
        }
        // A weight tied to another is the other's bytes where the fact holds: it is stored
        // as the other is.
        let tie = tied.iter().zip(&whether).find(|(tie, _)| tie.weight == at);
        let storage = match tie {
            None => own,
            Some((tie, (_, fact))) => {
                let (path, with) = (&forward.weights[at].path, &forward.weights[tie.with].path);
                let other = stores(tie.with).ok_or_else(|| {
                    fail(format!(
                        "`{path}` is tied to `{with}`, and only `{path}` is stored as its \
                         scheme's tensors"
                    ))
                })?;
                first_stated(
                    ignored(path),
                    quote!(<<C as #checkpoint>::#fact as Tie>::Pick<#other, #own>),
                )
            }
        };
        storages.push((at, storage));
    }
    let stored_tys: Vec<&Ident> = (storages.iter())
        .map(|(at, _)| &forward.weights[*at].ty)
        .collect();
    let stored_as: Vec<&TokenStream> = storages.iter().map(|(_, storage)| storage).collect();
    let stored_docs = storages
        .iter()
        .map(|(at, _)| format!("What `{}` is stored as.", forward.weights[*at].path));
    let (yes, no) = (beside(checkpoint, "Yes"), beside(checkpoint, "No"));
    let roles = [quote!(Codes), quote!(Scale), quote!(Offset)];
    let held = roles.iter().map(|role| {
        quote! {
            <<S as #quant::storage::Stored>::#role as #quant::storage::Role>::Held<
                <C as #checkpoint>::Scale,
                <C as #checkpoint>::Elem,
                #kernels::Unstated,
            >
        }
    });
    let held: Vec<TokenStream> = held.collect();
    let storing = quote! {
        /// Whether a fact of the checkpoint holds, as what a weight tied under it is stored
        /// as: as the weight it is tied to where it holds, else as its own scheme says.
        pub trait Tie {
            type Pick<Tied: #quant::storage::Stored, Own: #quant::storage::Stored>:
                #quant::storage::Stored;
        }

        impl Tie for #yes {
            type Pick<Tied: #quant::storage::Stored, Own: #quant::storage::Stored> = Tied;
        }

        impl Tie for #no {
            type Pick<Tied: #quant::storage::Stored, Own: #quant::storage::Stored> = Own;
        }

        /// The elements of the tensors a storage stores a weight as, at a checkpoint: each
        /// one the device's kernels read. The checkpoint's element is the one its
        /// checkpoints state scales in, the activation's the one its weights are stored as,
        /// and a tensor the storage does not state is of no element.
        pub trait Elems<C>: #quant::storage::Stored {
            type Codes: #kernels::Elem + #kernels::launch::Plain;
            type Scale: #kernels::Elem + #kernels::launch::Plain;
            type Offset: #kernels::Elem + #kernels::launch::Plain;
        }

        impl<C, S> Elems<C> for S
        where
            C: #checkpoint,
            S: #quant::storage::Stored,
            #(#held: #kernels::Elem + #kernels::launch::Plain,)*
        {
            #(type #roles = #held;)*
        }

        /// What a quant stores each weight as that the forward's kernels read by its
        /// tensors, at a checkpoint: the storage its preset states for the weight.
        pub trait Stores<C> {
            #(#[doc = #stored_docs] type #stored_tys: Elems<C>;)*
        }

        impl<C, Q> Stores<C> for Q
        where
            C: #checkpoint<#(#tying: Tie),*>,
            Q: #quant::Quant,
            #(#stored_as: Elems<C>,)*
        {
            #(type #stored_tys = #stored_as;)*
        }
    };

    // Each tensor of the weights it reads, and each weight's types.
    let dense_suffix = quote! {
        <<#quant::storage::Dense as #quant::storage::Stored>::Codes
            as #quant::storage::Role>::SUFFIX
    };
    let mut tensors: Vec<Tensor> = Vec::new();
    let mut weights = Vec::new();
    for at in read.iter().copied() {
        let weight = &forward.weights[at];
        let Weight { ty, rows, cols, .. } = weight;
        let states = match forward.fills.iter().any(|fill| fill.weight == at) {
            true => "the kernel that fills it states it",
            false => "its arch states it",
        };
        // One tensor's place: which of the tensors it is, and where it lies.
        let placed = |tensor: &Ident, index: usize, flip: TokenStream| {
            quote! {
                impl<C, Q, D> #kernels::Held<Weights<C, Q, D>> for #tensor<C, Q>
                where
                    #of_weights
                    D: #kernels::Device,
                {
                    const FLIP: #kernels::Flip = #kernels::Flip::new(#flip);
                }

                impl<C, Q> #tensor<C, Q>
                where
                    #of_weights
                {
                    /// Which of the weights' tensors it is.
                    pub const TENSOR: usize = #index;
                }

                impl<C, Q, D> #kernels::Layered<Weights<C, Q, D>> for #tensor<C, Q>
                where
                    #of_weights
                    D: #kernels::Device,
                {
                    const AT: #kernels::launch::Bytes =
                        #kernels::launch::Bytes::new(Weights::<C, Q, D>::LAID.0[#index].0);
                    const STRIDE: #kernels::launch::Bytes =
                        #kernels::launch::Bytes::new(Weights::<C, Q, D>::LAID.0[#index].1);
                }
            }
        };
        let Some(kept) = weight.kept.filter(|kept| kept.by_role()) else {
            // A weight that is one tensor: a norm's gain, at the element its checkpoints
            // state gains in, or a value like any other, at the activation's.
            let (elem, of) = match weight.kept {
                Some(_) => (
                    quote!(<C as #checkpoint>::Scale),
                    "the element its checkpoints state a norm's gain in",
                ),
                None => (quote!(<C as #checkpoint>::Elem), "the checkpoint's element"),
            };
            let doc = format!(
                "The weight `{}`: `[{}]` as {states}, of {of}.",
                weight.path, weight.stated
            );
            let place = placed(ty, tensors.len(), quote!(0));
            weights.push(quote! {
                #[doc = #doc]
                pub struct #ty<C, Q>(::core::marker::PhantomData<(C, Q)>);

                impl<C, Q> #kernels::Value for #ty<C, Q>
                where
                    #of_weights
                {
                    type Elem = #elem;
                    const ROWS: #kernels::Rows = #kernels::Rows::new(#rows);
                    const COLS: #kernels::Cols = #kernels::Cols::new(#cols);
                }

                #place
            });
            tensors.push(Tensor {
                weight: at,
                role: 0,
                ty: ty.clone(),
                named: weight.path.clone(),
                stated: quote!(true),
                suffix: dense_suffix.clone(),
                cast: quote!(true),
            });
            continue;
        };
        // A weight its scheme stores: the weight as its arch states it, and each tensor it
        // is stored as. A weight is stated its inputs then its outputs and stored an output
        // a row; a table is stored as stated, an entry a row.
        let (outputs, inputs) = match kept {
            Kept::Table => (rows, cols),
            _ => (cols, rows),
        };
        let storage = quote!(<Q as Stores<C>>::#ty);
        let doc = format!(
            "The weight `{}`: `[{}]` as {states}, stored as its quant's scheme stores a `{}`: \
             its tensors are [`{ty}Codes`], [`{ty}Scale`] and [`{ty}Offset`]. As a value it \
             has the checkpoint's element, whatever its codes are held in.",
            weight.path,
            weight.stated,
            kept.name()
        );
        weights.push(quote! {
            #[doc = #doc]
            pub struct #ty<C, Q>(::core::marker::PhantomData<(C, Q)>);

            impl<C, Q> #kernels::Value for #ty<C, Q>
            where
                #of_weights
            {
                type Elem = <C as #checkpoint>::Elem;
                const ROWS: #kernels::Rows = #kernels::Rows::new(#rows);
                const COLS: #kernels::Cols = #kernels::Cols::new(#cols);
            }
        });
        for (index, (role, role_ty)) in crate::kernel::roles().zip(&roles).enumerate() {
            let tensor = weight.role_ty(role);
            let of =
                quote!(<<#storage as #quant::storage::Stored>::#role_ty as #quant::storage::Role>);
            let doc = format!(
                "The `{role}` of `{}`, as it is stored: a row an output. It has no entries \
                 where the weight's storage states no `{role}`.",
                weight.path
            );
            let place = placed(&tensor, tensors.len(), flip(kernels, &quote!(#of::PACKS)));
            weights.push(quote! {
                #[doc = #doc]
                pub struct #tensor<C, Q>(::core::marker::PhantomData<(C, Q)>);

                impl<C, Q> #kernels::Value for #tensor<C, Q>
                where
                    #of_weights
                {
                    type Elem = <#storage as Elems<C>>::#role_ty;
                    const ROWS: #kernels::Rows = #kernels::Rows::new(match #of::STATED {
                        true => #of::ROWS.along(#outputs),
                        false => 0,
                    });
                    const COLS: #kernels::Cols = #kernels::Cols::new(match #of::STATED {
                        true => #of::PACKS.words(#of::COLS.along(#inputs)),
                        false => 0,
                    });
                }

                #place
            });
            tensors.push(Tensor {
                weight: at,
                role: index,
                ty: tensor,
                named: format!("{}.{role}", weight.path),
                stated: quote!(#of::STATED),
                suffix: quote!(#of::SUFFIX),
                cast: quote!(#of::CAST),
            });
        }
    }
    let laid = layout(
        &forward,
        invocation,
        (&arch_json, &arch_path),
        &tensors,
        &tied,
        layers.as_ref(),
        &of_weights,
    )?;
    let scalars = (forward.scalars.iter()).map(|fact| {
        let ty = format_ident!("{}", type_name(fact));
        let named = format_ident!("{}", fact.to_uppercase());
        let doc = format!("The checkpoint's `{fact}`, compiled into the kernels that read it.");
        quote! {
            #[doc = #doc]
            pub struct #ty<C>(::core::marker::PhantomData<C>);

            impl<C: #checkpoint> #kernels::Scalar for #ty<C> {
                const VALUE: f64 = <C as #checkpoint>::#named as f64;
            }
        }
    });
    let scalars: Vec<TokenStream> = scalars.collect();
    let number = forward.number.then(|| {
        quote! {
            /// A number the forward writes, by its bits.
            pub struct Number<const BITS: u64>;

            impl<const BITS: u64> #kernels::Scalar for Number<BITS> {
                const VALUE: f64 = f64::from_bits(BITS);
            }
        }
    });
    // What the forward's items are bound by: its weave, and its weave's `Whole`, where the
    // tables a step reads are worked out.
    let whole = |stated: TokenStream| crate::body::whole(kernels, stated);
    let woven_whole = whole(quote!(#woven));
    let bounds = quote! {
        #of_weights
        #woven
        S: #kernels::Weave,
        #woven_whole
        D: #kernels::Device,
    };
    // Each cut's values and its tables; and of several, the region the instantiation's runs
    // in.
    let (mut values, mut regions, mut bodies) = (Vec::new(), Vec::new(), Vec::new());
    let (mut tables, mut returns, mut launched) = (Vec::new(), Vec::new(), Vec::new());
    for cut in cuts {
        forward.resume(cut.stated);
        values.push(forward.values(&bounds));
        regions.push(forward.region(
            &arch,
            &bounds,
            &cut.first,
            &cut.blocks,
            &cut.around,
            cut.among.as_ref(),
        )?);
        tables.push(forward.tables.clone());
        bodies.push(cut.body);
        returns.push(cut.returns);
        launched.push(cut.launched);
    }
    // The value of the cut the instantiation runs: `stated` is it of each cut. `runs` is
    // the cut it runs.
    let of_the_cut = |runs: &TokenStream, stated: &dyn Fn(usize) -> TokenStream| {
        let last = stated(tables.len() - 1);
        (0..tables.len() - 1).rev().fold(last, |otherwise, cut| {
            let of = stated(cut);
            quote!(if #runs == #cut { #of } else { #otherwise })
        })
    };
    // Inside the region, which is worked out at the weave's `Whole`, the cut is its own;
    // what a step reads of it reads it there.
    let (own_cut, whole_cut) = (
        quote!(Region::<C, Q, S, D>::CUT),
        whole(quote!(Region::<C, Q, S, D>::CUT)),
    );
    let of_cut = |stated: &dyn Fn(usize) -> TokenStream| of_the_cut(&own_cut, stated);
    let of_whole_cut = |stated: &dyn Fn(usize) -> TokenStream| of_the_cut(&whole_cut, stated);
    // What it returns: each value under its name. Of several cuts, the one of the cut the
    // instantiation runs: one shape in each, lying where that cut places it.
    let mut returned = Vec::new();
    for (at, name) in ast.returns.iter().enumerate() {
        let Some(value) = &returns[0][at] else {
            continue;
        };
        let alias = format_ident!("{}", type_name(&name.to_string()));
        let doc = format!("`{name}`, which `{arch}` returns.");
        if !several {
            returned.push(quote! {
                #[doc = #doc]
                pub type #alias<C, Q, S, D> = #value;
            });
            continue;
        }
        let of = |cut: usize| returns[cut][at].clone().unwrap_or_default();
        let rows = of_whole_cut(&|cut| {
            let of = of(cut);
            quote!(<#of as #kernels::Value>::ROWS)
        });
        let cols = of_whole_cut(&|cut| {
            let of = of(cut);
            quote!(<#of as #kernels::Value>::COLS)
        });
        let live = of_whole_cut(&|cut| {
            let of = of(cut);
            quote!(<#of as #kernels::Value>::LIVE)
        });
        let lies = of_whole_cut(&|cut| {
            let of = of(cut);
            quote!(<#of as #kernels::Placed>::AT)
        });
        let same = of_whole_cut(&|cut| {
            let of = of(cut);
            quote! {
                <<#of as #kernels::Value>::Elem as #kernels::Elem>::IS
                    == <<#value as #kernels::Value>::Elem as #kernels::Elem>::IS
            }
        });
        let message = format!("`{name}` has one element however the loop of `{arch}` is cut");
        returned.push(quote! {
            #[doc = #doc]
            pub struct #alias<C, Q, S, D>(::core::marker::PhantomData<(C, Q, S, D)>);

            impl<C, Q, S, D> #kernels::Value for #alias<C, Q, S, D>
            where
                #bounds
            {
                type Elem = <#value as #kernels::Value>::Elem;
                const ROWS: #kernels::Rows = #rows;
                const COLS: #kernels::Cols = #cols;
                const LIVE: #kernels::Rows = #live;
            }

            impl<C, Q, S, D> #kernels::Placed for #alias<C, Q, S, D>
            where
                #bounds
            {
                type In = Region<C, Q, S, D>;
                const AT: #kernels::launch::Bytes = {
                    assert!(#same, #message);
                    #lies
                };
            }
        });
    }
    let values = quote!(#(#values)*);
    let region = match several {
        false => quote!(#(#regions)*),
        true => {
            let cut = (include_str!("cut.rs").parse::<TokenStream>())
                .map_err(|e| fail(format!("cut.rs: {e}")))?;
            let ivar = cover
                .looped
                .as_ref()
                .map_or("", |looped| looped.ivar.as_str());
            let heads: Vec<String> = (cover.cuts.iter())
                .map(|cut| cut.head.to_string())
                .collect();
            let doc = format!(
                "The one region of `{arch}` at one instantiation, which runs one cut of the \
                 loop over `{ivar}`: after {} of its statements. Each cut's values lie in it \
                 where that cut's consts say, and it is as large as the cut it runs.",
                heads.join(" or ")
            );
            let tied = format!(
                "two cuts of the loop over `{ivar}` of `{arch}` cost the same at this \
                 checkpoint, quant, weave and device and are two covers: the forward's \
                 objective does not say which runs"
            );
            let size = of_cut(&|cut| {
                let of = &tables[cut];
                quote!(#of::<C, Q, S, D>::PLACED.1)
            });
            let places = of_cut(&|cut| {
                let (of, (_, kernels)) = (&tables[cut], launched[cut]);
                quote!(#of::<C, Q, S, D>::PLACES[#kernels])
            });
            let launches = (tables.iter().zip(&launched)).flat_map(|(of, (launches, _))| {
                (0..*launches).map(move |at| quote!(#of::<C, Q, S, D>::LAUNCHES[#at]))
            });
            let total: usize = launched.iter().map(|(launches, _)| launches).sum();
            quote! {
                #(#regions)*

                #[doc = #doc]
                pub struct Region<C, Q, S, D>(::core::marker::PhantomData<(C, Q, S, D)>);

                impl<C, Q, S, D> Region<C, Q, S, D>
                where
                    #bounds
                {
                    /// Which cut of the loop this instantiation runs: the one whose
                    /// iteration its kernels cover at the least cost, and of those that are
                    /// one cover the shortest. Two covers of the least cost fail the build
                    /// here.
                    pub const CUT: usize = {
                        let (cut, tied) = Self::cut(&[#(#tables::<C, Q, S, D>::COVERED),*]);
                        assert!(!tied, #tied);
                        cut
                    };
                    /// The region's size: that of the cut it runs.
                    pub const PLACED: ([u64; 0], u64) = ([], #size);
                    /// Every launch of every cut, in order: whether this instantiation runs
                    /// it, and what the device's compiler builds it from. Those that run are
                    /// the launches of its cut.
                    pub const LAUNCHES: [(bool, #kernels::Key); #total] = [#(#launches),*];
                    /// How many launches this instantiation runs.
                    pub const PLACES: [usize; 1] = [#places];

                    #cut
                }
            }
        }
    };

    // A change to any file read here is a change to what is emitted.
    let read = [source.clone(), shapes]
        .into_iter()
        .chain(preset_files)
        .chain(arch_path.is_file().then_some(arch_path))
        .chain(crate::scan::sources(&kernels_dir)?);
    let tracked = read.map(|path| {
        let path = path.to_string_lossy().into_owned();
        quote!(
            const _: &[u8] = include_bytes!(#path);
        )
    });

    let body = match several {
        false => quote!(#(#(#bodies)*)*),
        true => {
            let cuts = bodies
                .iter()
                .enumerate()
                .map(|(cut, body)| quote!(if #whole_cut == #cut { #(#body)* }));
            quote!(#(#cuts)*)
        }
    };
    let name = &invocation.name;
    let doc = format!(
        "The forward `{arch}`: its kernels, launched in order, at one checkpoint, quant, \
         weave and device. It takes the target's launcher, the pipelines of the launches that \
         run, the region, the weights' buffer, and its `Kinds`: the held buffers of each kind \
         it reads."
    );
    let (kinds, takes_kinds) = forward.kinds();
    let tokens = quote! {
        #(#tracked)*

        #storing

        #(#weights)*

        #laid

        #(#scalars)*

        #number

        #values

        #(#returned)*

        #region

        #kinds

        /// Of the two buffers a step's values lie in, the region's values lie in the
        /// region, whatever holds it.
        impl<'r, C, Q, S, D, RegionHeld, Returned>
            #kernels::launch::Among<#kernels::launch::Lain<'r, RegionHeld, Returned>>
            for Region<C, Q, S, D>
        where
            RegionHeld: #kernels::launch::Holding<Region<C, Q, S, D>>,
        {
            fn of<T: #kernels::Placed<In = Self>>(
                of: &#kernels::launch::Lain<'r, RegionHeld, Returned>,
            ) -> #kernels::launch::Address {
                #kernels::launch::Holding::of::<T>(of.region())
            }
        }

        #[doc = #doc]
        pub fn #name<C, Q, S, D, RegionHeld>(
            on: &mut #kernels::launch::Launcher<'_>,
            pipelines: &[#kernels::launch::Pipeline],
            region: &mut RegionHeld,
            weights: &#kernels::launch::Buffer<Weights<C, Q, D>>,
            #takes_kinds
        )
        where
            #bounds
            RegionHeld: #kernels::launch::Holding<Region<C, Q, S, D>>,
        {
            #body
        }
    };
    // What a config read at run time is this forward's checkpoint by: each field of a
    // checkpoint the emitted code reads.
    let mut reads = std::collections::BTreeSet::new();
    crate::checkpoint::facts_read(tokens.clone(), "C", &mut reads);
    let reads = reads.iter().map(|read| crate::checkpoint::is_ident(read));
    let tokens = quote! {
        #tokens

        /// Whether a `config.json` read at run time states, as the checkpoint `C`'s own does,
        /// each field this forward and its weights read of a checkpoint. A field they do not
        /// read may differ: a checkpoint that states another token id is the same forward.
        pub fn is<C: #checkpoint>(config: &::serde_json::Value) -> bool {
            true #(&& C::#reads(config))*
        }
    };
    // What it keeps from step to step: each kind of its states that is kept, held once at the
    // point every rung of a step shares. Every inference over this forward steps these.
    let kinds = crate::state::kinds(&models.join("src"))?;
    let of_point = crate::workload::facts(&kernels_dir)?;
    let mut kept: Vec<(Ident, syn::Path)> = Vec::new();
    for (_, path) in &forward.takes {
        let held: syn::Path = syn::parse2(path.clone())?;
        let last = held.segments.last().map(|last| last.ident.to_string());
        let Some(kind) = last.as_deref().and_then(|last| last.strip_suffix("Held")) else {
            continue;
        };
        let field = format_ident!("{}", crate::output::lower(kind));
        let is_kept = kinds.iter().any(|reads| reads.kept && reads.kind == kind);
        if is_kept && !kept.iter().any(|(seen, _)| *seen == field) {
            kept.push((field, held));
        }
    }
    let kept_at = format_ident!("KeptAt");
    let named = |path: &syn::Path, suffix: &str| {
        let last = path.segments.last().map(|last| last.ident.to_string());
        let kind = last.as_deref().and_then(|last| last.strip_suffix("Held"));
        beside(path, &format!("{}{suffix}", kind.unwrap_or_default()))
    };
    let kept_facts: Vec<TokenStream> = (kept.iter())
        .map(|(_, path)| {
            let facts = named(path, "Facts");
            quote!(#facts)
        })
        .collect();
    let (weaves, _) = crate::infer::weave(
        &kept_at,
        &kept_facts,
        &kinds,
        &of_point,
        (checkpoint, kernels),
        &models,
        invocation.name.span(),
    )?;
    let kept_names: Vec<&Ident> = kept.iter().map(|(name, _)| name).collect();
    let kept_paths: Vec<&syn::Path> = kept.iter().map(|(_, path)| path).collect();
    // What is kept of each kept kind, every layer's: the pool's size.
    let kept_stores = kept.iter().map(|(_, path)| named(path, "Stores"));
    let weave_doc = format!(
        "What the kinds `{arch}` keeps are woven with where they are held: a checkpoint and a \
         point of the workload."
    );
    let kept_doc = format!(
        "The buffers this target keeps the states of `{arch}` in from step to step, each \
         kind's under its name: held once, and every rung of a step, of every inference over \
         `{arch}`, steps them."
    );
    let tokens = quote! {
        #tokens

        #[doc = #weave_doc]
        pub struct KeptAt<C, W>(::core::marker::PhantomData<(C, W)>);

        #(#weaves)*

        #[doc = #kept_doc]
        pub struct Kept<C: #checkpoint, W: #kernels::Workload> {
            #(pub #kept_names: #kept_paths<KeptAt<C, W>>,)*
        }

        impl<C: #checkpoint, W: #kernels::Workload> Kept<C, W> {
            /// The size of what is kept, every kind's: what the pool holds.
            pub const BYTES: #kernels::launch::Bytes =
                #kernels::launch::Bytes::new(0 #(+ <#kept_stores<KeptAt<C, W>>>::KEPT)*);

            /// Hold every kept kind's buffers on a device, the rows each holds before any
            /// step placed.
            pub fn hold(
                gpu: &mut #kernels::launch::Gpu,
            ) -> ::core::result::Result<Self, #kernels::launch::Failure> {
                Ok(Self {
                    #(#kept_names: <#kept_paths<KeptAt<C, W>>>::hold(gpu)?,)*
                })
            }

            /// Place the rows a step reaches of every kept kind, where they are not placed.
            pub fn reach(
                &mut self,
                gpu: &mut #kernels::launch::Gpu,
                through: #kernels::launch::Reach,
            ) -> ::core::result::Result<(), #kernels::launch::Failure> {
                #(self.#kept_names.reach(gpu, through)?;)*
                Ok(())
            }
        }
    };
    Ok(Expanded {
        tokens,
        tying,
        facts: forward.facts,
        takes: forward.takes,
    })
}

/// A path with its last name replaced: an item beside the one it names.
fn beside(path: &syn::Path, name: &str) -> syn::Path {
    let mut path = path.clone();
    let last = path.segments.last_mut().expect("a path has a segment");
    last.ident = Ident::new(name, last.ident.span());
    path
}

/// What a checkpoint and a quant answer for a forward to run at them, as the bounds on `C`
/// and `Q`: the checkpoint's elements are real, each fact its weights are tied under says
/// what a weight tied under it is stored as, and the quant stores each weight as tensors of
/// elements the device's kernels read. `within` is the forward's module, from where the
/// bounds are stated.
pub(crate) fn runs_at(
    invocation: &Invocation,
    tying: &[Ident],
    within: &TokenStream,
) -> TokenStream {
    let (checkpoint, quant, kernels) = (
        &invocation.checkpoint,
        &invocation.quant,
        &invocation.kernels,
    );
    quote! {
        C: #checkpoint<
            Elem: #kernels::Real,
            Scale: #kernels::Real
            #(, #tying: #within Tie)*
        >,
        Q: #quant::Quant + #within Stores<C>,
    }
}
