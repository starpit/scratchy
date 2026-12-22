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

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::{Error, Expr, Ident, LitStr, Result, Token};

use scratchy_forward_compiler_frontend::parse_python::parse_python_file;

use crate::checkpoint::type_name;
use crate::cover::{self, Covered, Name, Pattern, Src, Use};
use crate::kernel::{Arg, Decl, Op, Reads, Statement};

struct Invocation {
    name: Ident,
    dir: LitStr,
    checkpoint: syn::Path,
    quant: syn::Path,
    kernels: syn::Path,
    kernels_dir: LitStr,
    objective: Ident,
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

/// A weight of the arch: its type, and its extents as `weights.json` states them.
struct Weight {
    path: String,
    ty: Ident,
    stated: String,
    rows: TokenStream,
    cols: TokenStream,
    /// Whether the forward reads it, and whether a layer at a time.
    read: bool,
    layered: bool,
}

/// One kernel that claims a use.
struct Alternative<'a> {
    decl: &'a Decl,
    used: &'a Use,
    /// The name its claim's pattern gives each name of its own.
    names: HashMap<String, String>,
}

/// What an op of a block writes.
#[derive(Clone, Copy, PartialEq)]
enum Written {
    Value,
    /// A state a step on: its state's buffers, no value of its own.
    State,
}

/// Where a use stands: its block's name, what each of the block's ops writes, and the types of
/// the values the block before the loop named.
struct Site<'b> {
    tag: &'b str,
    written: &'b [Option<Written>],
    earlier: &'b HashMap<Name, TokenStream>,
}

/// A block as emitted: its launches, the type of the value each name has where it ends and
/// which of the region's values that is, and the uses it is.
struct Emitted {
    body: Vec<TokenStream>,
    /// Whether its launches name the loop's layer.
    layered: bool,
    named: HashMap<Name, TokenStream>,
    buffers: HashMap<Name, usize>,
    from: u32,
    to: u32,
}

/// A value that may lie in a buffer of its own.
struct Held {
    ty: TokenStream,
    /// The `REQUIRES` of the kernels that write it: the instantiation has it under any.
    held: Vec<TokenStream>,
    /// The use that writes it, and the uses that read it.
    written: u32,
    reads: Vec<u32>,
    /// The use it is live until whatever reads it: its block's last, for a value carried on.
    until: u32,
    /// The stretches of later blocks it is read over.
    beyond: Vec<(u32, u32)>,
}

/// Where a value written in place lies: in a value's buffer, or in that of a value the block
/// before the loop named.
enum Place {
    Buffer(usize),
    Carried(Name),
}

/// Two values in one buffer, where `holds`.
struct Share {
    value: usize,
    with: Place,
    holds: TokenStream,
    /// The use that writes it so, and the kernel that does.
    at: u32,
    kernel: Option<String>,
}

struct Forward<'a> {
    invocation: &'a Invocation,
    inventory: &'a [Decl],
    patterns: &'a [Pattern],
    /// The forward's parameters: each one's name and the kind it is annotated with.
    params: Vec<(String, String)>,
    weights: Vec<Weight>,
    /// The checkpoint's facts it reads as scalars.
    scalars: Vec<String>,
    /// Whether it reads a number it writes itself.
    number: bool,
    /// The traits of what its kinds are woven with.
    facts: Vec<TokenStream>,
    /// Each value a kernel writes: its type, the shape it has, what wrote it, and which of the
    /// region's values it is.
    values: Vec<(Ident, TokenStream, String, usize)>,
    /// Every value that may lie in a buffer of its own, in the order they are first written.
    buffers: Vec<Held>,
    shared: Vec<Share>,
    /// Each value of a kernel's own: its type, the shape its kernel gives it, and which of the
    /// region's values it is.
    scratch: Vec<(Ident, TokenStream, usize)>,
    /// Whether the block being emitted names the loop's layer.
    layered: bool,
    /// Each weight a kernel reads directly after another, as one buffer, with that other.
    after: Vec<(usize, usize)>,
    /// Each read of a value the block before the loop named: its name, and the use that reads.
    carried: Vec<(Name, u32)>,
    /// The uses emitted so far.
    clock: u32,
}

/// The name a claim's pattern gives each name of a kernel's own claim: the two differ only in
/// their names.
fn renamed(own: &[Statement], pattern: &[Statement]) -> HashMap<String, String> {
    fn op(own: &Op, pattern: &Op, out: &mut HashMap<String, String>) {
        let args = own.args.iter().zip(&pattern.args);
        let kwargs = (own.kwargs.iter().map(|(_, a)| a)).zip(pattern.kwargs.iter().map(|(_, a)| a));
        for pair in args.chain(kwargs) {
            match pair {
                (Arg::Named(own), Arg::Named(pattern)) => {
                    out.insert(own.to_string(), pattern.to_string());
                }
                (Arg::Nested(own), Arg::Nested(pattern)) => op(own, pattern, out),
                _ => {}
            }
        }
    }
    let mut out = HashMap::new();
    for (own, pattern) in own.iter().zip(pattern) {
        out.insert(own.writes.to_string(), pattern.writes.to_string());
        op(&own.op, &pattern.op, &mut out);
    }
    out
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

impl<'a> Forward<'a> {
    fn fail(&self, message: String) -> Error {
        Error::new(self.invocation.name.span(), message)
    }

    /// The weights `weights.json` states, each with the extents it gives it: one is a row, two
    /// are rows and columns.
    fn weights(&mut self, stated: &serde_json::Value, from: &str) -> Result<()> {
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
                    extent(&stated, &self.invocation.checkpoint)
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

    /// The kernels that claim a use: each kernel of its pattern, then of each other claim of
    /// the same ops.
    fn alternatives(&self, used: &'a Use) -> Result<Vec<Alternative<'a>>> {
        let (inventory, patterns) = (self.inventory, self.patterns);
        let mut out = Vec::new();
        for used in std::iter::once(used).chain(&used.others) {
            let pattern = &patterns[used.pattern];
            for kernel in &pattern.kernels {
                let decl = (inventory.iter())
                    .find(|decl| decl.name == kernel)
                    .ok_or_else(|| self.fail(format!("no kernel `{kernel}` is declared")))?;
                out.push(Alternative {
                    decl,
                    used,
                    names: renamed(&decl.claim, &pattern.claim),
                });
            }
        }
        Ok(out)
    }

    /// Where a kernel's items are: its module of the kernels crate.
    fn module(&self, decl: &Decl) -> TokenStream {
        let kernels = &self.invocation.kernels;
        let module = decl.module.iter().map(|name| format_ident!("{name}"));
        quote!(#kernels #(::#module)*)
    }

    /// Note the trait of what a kind is woven with: `S` implements it. A kernel names its kinds
    /// from its crate's root.
    fn woven(&mut self, facts: &syn::Path) -> Result<()> {
        let mut segments = facts.segments.iter();
        if !segments.next().is_some_and(|first| first.ident == "crate") {
            return Err(Error::new_spanned(
                facts,
                "a kernel names a kind from its crate's root: `crate::…`",
            ));
        }
        let kernels = &self.invocation.kernels;
        let facts = quote!(#kernels #(::#segments)*);
        if !self
            .facts
            .iter()
            .any(|seen| seen.to_string() == facts.to_string())
        {
            self.facts.push(facts);
        }
        Ok(())
    }

    /// Which layer `[layer]` is where a block's launch reads it: the loop's, the one after
    /// for what is the next iteration's, and the one there is for what has no layers.
    fn layer(&mut self, at: Option<&cover::Layer>) -> TokenStream {
        match at {
            None => quote!(::scratchy_inference::Layer::new(0)),
            Some(at) => {
                self.layered = true;
                match at.next {
                    false => quote!(::scratchy_inference::Layer::new(layer)),
                    true => quote!(::scratchy_inference::Layer::new(layer + 1)),
                }
            }
        }
    }

    /// The type a use hands a kernel for an operand it reads.
    fn read(
        &mut self,
        kernel: &Decl,
        operand: &str,
        reads: &Reads,
        src: &Src,
        site: &Site,
    ) -> Result<TokenStream> {
        let Site {
            tag,
            written,
            earlier,
        } = site;
        let spelled = |name: &Name| {
            let layer = name
                .at
                .as_ref()
                .map_or(String::new(), |at| format!("[{}]", at.ivar));
            format!("{}{layer}", name.path.join("."))
        };
        let at = format!("`{}`'s `{operand}`", kernel.name);
        match (reads, src) {
            (Reads::Value, Src::Op(op)) if written[*op] == Some(Written::Value) => {
                let ty = format_ident!("{tag}{op}");
                Ok(quote!(#ty<C, Q, S, D>))
            }
            (Reads::Value, Src::Name(name)) => {
                let dotted = name.path.join(".");
                let span = self.invocation.name.span();
                if let Some(weight) = self.weights.iter_mut().find(|w| w.path == dotted) {
                    let layered = name.at.is_some();
                    if weight.read && weight.layered != layered {
                        return Err(Error::new(
                            span,
                            format!("`{dotted}` is read a layer at a time and whole"),
                        ));
                    }
                    (weight.read, weight.layered) = (true, layered);
                    let ty = &weight.ty;
                    return Ok(quote!(#ty<C, Q>));
                }
                if let Some(value) = earlier.get(name) {
                    return Ok(value.clone());
                }
                let what = match self.params.iter().find(|(param, _)| *param == name.path[0]) {
                    Some((_, kind)) => format!("a `{kind}`"),
                    None => "no weight of the arch and no value the forward writes".to_string(),
                };
                Err(self.fail(format!(
                    "{at} is a value, and `{}` is {what}",
                    spelled(name)
                )))
            }
            (Reads::Scalar, Src::Name(name)) if name.path.len() == 1 && name.at.is_none() => {
                let fact = &name.path[0];
                if !self.scalars.contains(fact) {
                    self.scalars.push(fact.clone());
                }
                let ty = format_ident!("{}", type_name(fact));
                Ok(quote!(#ty<C>))
            }
            (Reads::Scalar, Src::Number(bits)) => {
                self.number = true;
                Ok(quote!(Number<#bits>))
            }
            (Reads::State { kind, facts }, Src::Name(name)) => {
                let param = self.params.iter().find(|(param, _)| *param == name.path[0]);
                match param {
                    Some((_, annotated)) if annotated == kind => {
                        self.woven(facts)?;
                        Ok(quote!(S))
                    }
                    Some((_, annotated)) => Err(self.fail(format!(
                        "{at} is a `{kind}`, and `{}` is a `{annotated}`",
                        spelled(name)
                    ))),
                    None => Err(self.fail(format!(
                        "{at} is a `{kind}`, and `{}` is no parameter of the forward",
                        spelled(name)
                    ))),
                }
            }
            (Reads::State { facts, .. }, Src::Op(op)) if written[*op] == Some(Written::State) => {
                self.woven(facts)?;
                Ok(quote!(S))
            }
            (Reads::Value, _) => Err(self.fail(format!(
                "{at} is a value: a weight, or what an op of the forward writes"
            ))),
            (Reads::Scalar, _) => Err(self.fail(format!(
                "{at} is a scalar: a fact of the checkpoint, or a number"
            ))),
            (Reads::State { kind, .. }, _) => Err(self.fail(format!(
                "{at} is a `{kind}`: a parameter of the forward, or the state an op of it writes"
            ))),
        }
    }

    /// One block: each use's launch, and the types of the values it writes. `earlier` is what
    /// the block before the loop named.
    fn block(
        &mut self,
        tag: &str,
        covered: &'a Covered,
        earlier: &HashMap<Name, TokenStream>,
    ) -> Result<Emitted> {
        let ops = &covered.block.ops;
        let uses = (covered.uses.iter())
            .map(|used| self.alternatives(used))
            .collect::<Result<Vec<_>>>()?;
        // What each op writes, by the kernels that claim it.
        let mut written: Vec<Option<Written>> = vec![None; ops.len()];
        for alternative in uses.iter().flatten() {
            for (at, (_, next)) in alternative.decl.claimed().iter().enumerate() {
                let op = alternative.used.writes[at].1;
                written[op] = Some(match next {
                    true => Written::State,
                    false => Written::Value,
                });
            }
        }

        let site = Site {
            tag,
            written: &written,
            earlier,
        };
        let mut body = Vec::new();
        let mut shaped: HashSet<usize> = HashSet::new();
        let from = self.clock;
        self.layered = false;
        // The layer of the state each op steps on.
        let mut stepped: HashMap<usize, TokenStream> = HashMap::new();
        // Which of the region's values each op's is.
        let mut buffer_of: Vec<Option<usize>> = vec![None; ops.len()];
        for alternatives in &uses {
            let now = self.clock;
            self.clock += 1;
            let first = alternatives[0].used.ops[0];
            let what = match ops[first].line {
                Some(line) => format!("`{}` at line {line}", ops[first].op),
                None => format!("`{}`", ops[first].op),
            };
            let (mut held, mut calls, mut agree, mut named) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for alternative in alternatives {
                let Alternative { decl, used, names } = alternative;
                let module = self.module(decl);
                let mut read = Vec::new();
                // Where each operand's value lies, for those that are the region's; and which
                // weight each is, for those that are weights.
                let mut places: HashMap<String, Place> = HashMap::new();
                let mut weighs: HashMap<String, usize> = HashMap::new();
                // Which of each operand the launch reads: a weight's or a state's layer, and
                // nothing for a value of the region.
                let mut of = Vec::new();
                let mut states: HashMap<String, TokenStream> = HashMap::new();
                for (operand, reads) in decl.reads()? {
                    let src = (names.get(&operand))
                        .and_then(|name| used.operands.iter().find(|(o, _)| o == name))
                        .map(|(_, src)| src)
                        .ok_or_else(|| {
                            self.fail(format!("`{}` reads no `{operand}` here", decl.name))
                        })?;
                    read.push(self.read(decl, &operand, &reads, src, &site)?);
                    match (&reads, src) {
                        (Reads::Scalar, _) => {}
                        (Reads::State { .. }, Src::Name(name)) => {
                            let layer = self.layer(name.at.as_ref());
                            states.insert(operand.clone(), layer.clone());
                            of.push(layer);
                        }
                        (Reads::State { .. }, Src::Op(op)) => {
                            let layer = stepped.get(op).cloned().ok_or_else(|| {
                                self.fail(format!(
                                    "`{}` reads `{operand}` for {what}, a state no kernel before \
                                     it stepped",
                                    decl.name
                                ))
                            })?;
                            states.insert(operand.clone(), layer.clone());
                            of.push(layer);
                        }
                        (Reads::Value, Src::Name(name))
                            if self.weights.iter().any(|w| w.path == name.path.join(".")) =>
                        {
                            of.push(self.layer(name.at.as_ref()));
                        }
                        _ => of.push(quote!(())),
                    }
                    match src {
                        Src::Op(op) => {
                            if let Some(buffer) = buffer_of[*op] {
                                self.buffers[buffer].reads.push(now);
                                places.insert(operand, Place::Buffer(buffer));
                            }
                        }
                        Src::Name(name) if earlier.contains_key(name) => {
                            self.carried.push((name.clone(), now));
                            places.insert(operand, Place::Carried(name.clone()));
                        }
                        Src::Name(name) => {
                            let dotted = name.path.join(".");
                            if let Some(weight) = self.weights.iter().position(|w| w.path == dotted)
                            {
                                weighs.insert(operand, weight);
                            }
                        }
                        _ => {}
                    }
                }
                for (operand, before) in decl.after() {
                    let (Some(weight), Some(of)) = (weighs.get(&operand), weighs.get(&before))
                    else {
                        return Err(self.fail(format!(
                            "`{}` reads `{operand}` directly after `{before}` for {what}, and \
                             the two are not weights",
                            decl.name
                        )));
                    };
                    if !self.after.contains(&(*weight, *of)) {
                        self.after.push((*weight, *of));
                    }
                }
                let mut args = read.clone();
                let mut shapes = Vec::new();
                // The values this kernel writes, by its own names for them.
                let mut own: Vec<(String, usize)> = Vec::new();
                for (at, (value, next)) in decl.claimed().into_iter().enumerate() {
                    if next {
                        continue;
                    }
                    let op = used.writes[at].1;
                    let ty = format_ident!("{tag}{op}");
                    let shape = decl.shape_ident(&value);
                    let shape = quote!(#module::#shape<#(#read),*>);
                    let buffer = match buffer_of[op] {
                        Some(buffer) => buffer,
                        None => {
                            self.buffers.push(Held {
                                ty: quote!(#ty<C, Q, S, D>),
                                held: Vec::new(),
                                written: now,
                                reads: Vec::new(),
                                until: now,
                                beyond: Vec::new(),
                            });
                            *buffer_of[op].insert(self.buffers.len() - 1)
                        }
                    };
                    own.push((value.clone(), buffer));
                    match shaped.insert(op) {
                        true => {
                            let wrote = match ops[op].line {
                                Some(line) => format!(
                                    "What `{}` writes at line {line}, as `{}` shapes it.",
                                    ops[op].op, decl.name
                                ),
                                None => format!(
                                    "What `{}` writes, as `{}` shapes it.",
                                    ops[op].op, decl.name
                                ),
                            };
                            self.values.push((ty.clone(), shape, wrote, buffer));
                        }
                        false => shapes.push(quote!(
                            ::scratchy_inference::kernel::same::<#shape, #ty<C, Q, S, D>>()
                        )),
                    }
                    args.push(quote!(#ty<C, Q, S, D>));
                }
                let mut scratch = Vec::new();
                for value in decl.scratch() {
                    let shape = decl.shape_ident(&value);
                    let shape = quote!(#module::#shape<#(#read),*>);
                    let ty = format_ident!("{tag}{first}{}", decl.shape_ident(&value));
                    self.buffers.push(Held {
                        ty: quote!(#ty<C, Q, S, D>),
                        held: Vec::new(),
                        written: now,
                        reads: Vec::new(),
                        until: now,
                        beyond: Vec::new(),
                    });
                    self.scratch
                        .push((ty.clone(), shape, self.buffers.len() - 1));
                    scratch.push(self.buffers.len() - 1);
                    own.push((value, self.buffers.len() - 1));
                    args.push(quote!(#ty<C, Q, S, D>));
                }
                // The state each step of its claim writes is its state operand's layer's.
                for (next, operand) in decl.steps() {
                    let claimed = decl.claimed();
                    let at = claimed.iter().position(|(value, _)| *value == next);
                    if let (Some(at), Some(layer)) = (at, states.get(&operand)) {
                        stepped.insert(used.writes[at].1, layer.clone());
                    }
                }
                let (ty, function) = (decl.type_ident(), &decl.name);
                let requires = quote!(
                    <#module::#ty<#(#args,)* D> as ::scratchy_inference::kernel::Kernel>::REQUIRES
                );
                // The instantiation has what this kernel writes where it runs, and a value it
                // writes in place lies where it says.
                for (_, buffer) in &own {
                    self.buffers[*buffer].held.push(requires.clone());
                }
                for (value, place) in decl.in_place() {
                    let Some((_, value)) = own.iter().find(|(name, _)| *name == value) else {
                        continue;
                    };
                    let with = match own.iter().find(|(name, _)| *name == place) {
                        Some((_, buffer)) => Place::Buffer(*buffer),
                        None => match places.remove(&place) {
                            Some(place) => place,
                            None => {
                                return Err(self.fail(format!(
                                    "`{}` writes in `{place}`'s buffer for {what}, and that is \
                                     no value of the forward's",
                                    decl.name
                                )));
                            }
                        },
                    };
                    self.shared.push(Share {
                        value: *value,
                        with,
                        holds: requires.clone(),
                        at: now,
                        kernel: Some(decl.name.to_string()),
                    });
                }
                if !shapes.is_empty() {
                    let message = format!(
                        "`{}` shapes what it writes for {what} as the kernel before it does",
                        decl.name
                    );
                    agree.push(quote!(assert!(!#requires || (#(#shapes)&&*), #message);));
                }
                calls.push(quote!(#module::#function::<#(#args,)* D, L>(launcher, (#(#of,)*));));
                held.push(requires);
                named.push(decl.name.to_string());
            }
            let message = match named.as_slice() {
                [only] => format!("`{only}` claims {what}"),
                several => format!("exactly one of {} claims {what}", several.join(", ")),
            };
            body.push(quote! {
                const {
                    assert!(0 #(+ #held as u32)* == 1, #message);
                    #(#agree)*
                }
                #(if #held { #calls })*
            });
        }

        let named = (covered.block.named())
            .filter(|(_, op)| written[*op] == Some(Written::Value))
            .map(|(name, op)| {
                let ty = format_ident!("{tag}{op}");
                (name.clone(), quote!(#ty<C, Q, S, D>))
            })
            .collect();
        let buffers = (covered.block.named())
            .filter_map(|(name, op)| Some((name.clone(), buffer_of[op]?)))
            .collect();
        Ok(Emitted {
            body,
            layered: self.layered,
            named,
            buffers,
            from,
            to: self.clock,
        })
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
    forward: &Forward,
    arch_json: &serde_json::Value,
    read: &[usize],
    layers: Option<&TokenStream>,
    arch_path: &std::path::Path,
) -> Result<TokenStream> {
    let invocation = forward.invocation;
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
    let invocation: Invocation = syn::parse2(input)?;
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
    let inventory = crate::kernel::inventory(&kernels_dir).map_err(&fail)?;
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

    let mut forward = Forward {
        invocation: &invocation,
        inventory: &inventory,
        patterns: &patterns,
        params: (ast.params.iter())
            .map(|param| (param.name.to_string(), param.ty.to_string()))
            .collect(),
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
    forward.weights(&stated, &shapes.display().to_string())?;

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
    let loaded = loader(&forward, &arch_json, &read, layers.as_ref(), &arch_path)?;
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
    let own = forward.scratch.iter().map(|(ty, shape, buffer)| {
        let doc = "A value of a kernel's own, as the kernel shapes it.".to_string();
        (ty, shape, doc, buffer)
    });
    let written =
        (forward.values.iter()).map(|(ty, shape, doc, buffer)| (ty, shape, doc.clone(), buffer));
    let values = written.chain(own).map(|(ty, shape, doc, buffer)| {
        quote! {
            #[doc = #doc]
            pub struct #ty<C, Q, S, D>(::core::marker::PhantomData<(C, Q, S, D)>);

            impl<C, Q, S, D> ::scratchy_inference::kernel::Value for #ty<C, Q, S, D>
            where
                #of_checkpoint
                #of_quant
                #woven
                D: #kernels::Device,
            {
                type Elem = <#shape as ::scratchy_inference::kernel::Value>::Elem;
                const ROWS: ::scratchy_inference::Extent =
                    <#shape as ::scratchy_inference::kernel::Value>::ROWS;
                const COLS: ::scratchy_inference::Extent =
                    <#shape as ::scratchy_inference::kernel::Value>::COLS;
            }

            impl<C, Q, S, D> #ty<C, Q, S, D> {
                /// Which of the region's values it is.
                pub const BUFFER: usize = #buffer;
            }

            impl<C, Q, S, D> ::scratchy_inference::kernel::Operand for #ty<C, Q, S, D>
            where
                #of_checkpoint
                #of_quant
                #woven
                D: #kernels::Device,
            {
                type Of = ();

                fn bind<B: ::scratchy_inference::kernel::Bind>(
                    binds: &mut B,
                    index: ::scratchy_inference::kernel::Index,
                    (): (),
                ) {
                    binds.value(index, const { Region::<C, Q, S, D>::PLACED.offsets[#buffer] });
                }
            }
        }
    });

    // The region: every value that may lie in a buffer of its own, and the values that share
    // one.
    let block_of = |at: u32| (blocks.iter()).position(|(from, to)| (*from..*to).contains(&at));
    let (mut shared, mut sound) = (Vec::new(), Vec::new());
    for share in &forward.shared {
        let Share {
            value, holds, at, ..
        } = share;
        let with = match &share.with {
            Place::Buffer(buffer) => Some(*buffer),
            Place::Carried(name) => first.get(name).copied(),
        };
        let Some(with) = with else {
            return Err(forward.fail(format!(
                "a kernel of `{arch}` writes over a value that lies in no buffer of the forward's"
            )));
        };
        if let Some(kernel) = &share.kernel {
            // What it writes over is read again: later in its block, in a later block, or by
            // the next iteration, which is handed nothing new in its place.
            let later = forward.buffers[with].reads.iter().any(|read| read > at)
                || (forward.carried.iter()).any(|(name, when)| {
                    first.get(name) == Some(&with)
                        && when > at
                        && (block_of(*at) == Some(0) || block_of(*when) == block_of(*at))
                });
            let again = matches!(
                &share.with,
                Place::Carried(name) if block_of(*at) == Some(1) && !around.contains_key(name)
            );
            if later || again {
                let message = format!("`{kernel}` writes over a value the forward reads after it");
                sound.push(quote!(assert!(!#holds, #message);));
            }
        }
        let in_place = share.kernel.is_some();
        shared.push(quote!(::scratchy_inference::color::Shared {
            value: #value,
            with: #with,
            holds: #holds,
            in_place: #in_place,
        }));
    }
    let held = forward.buffers.iter().map(|held| {
        let until = (held.reads.iter().copied())
            .chain([held.written, held.until])
            .max()
            .unwrap_or(held.written);
        let spans = std::iter::once((held.written, until))
            .chain(held.beyond.iter().copied())
            .map(|(from, until)| {
                quote!(::scratchy_inference::color::Span { from: #from, until: #until })
            });
        let (ty, conditions) = (&held.ty, &held.held);
        quote!(::scratchy_inference::color::Buffer {
            bytes: ::scratchy_inference::kernel::bytes::<#ty>(),
            live: &[#(#spans),*],
            held: false #(|| #conditions)*,
        })
    });
    let (values_held, values_shared) = (forward.buffers.len(), shared.len());
    let region_doc = format!(
        "Where each value of `{arch}` lies in its one region, at one checkpoint, quant, weave \
         and device: every offset and the region's size are consts."
    );
    let region = quote! {
        #[doc = #region_doc]
        pub struct Region<C, Q, S, D>(::core::marker::PhantomData<(C, Q, S, D)>);

        impl<C, Q, S, D> Region<C, Q, S, D>
        where
            #of_checkpoint
            #of_quant
            #woven
            D: #kernels::Device,
        {
            /// Every value that may lie in a buffer of its own, in the order they are first
            /// written: its size, the uses it is live over, and whether this instantiation
            /// has it.
            pub const BUFFERS: [::scratchy_inference::color::Buffer; #values_held] =
                [#(#held),*];
            /// The values that lie in one buffer: one written in place over another by the
            /// kernel that runs, or one name carried around the loop.
            pub const SHARED: [::scratchy_inference::color::Shared; #values_shared] =
                [#(#shared),*];
            /// Each value's offset, and the region's size.
            pub const PLACED: ::scratchy_inference::color::Colored<#values_held> = {
                #(#sound)*
                ::scratchy_inference::color::place(
                    &Self::BUFFERS,
                    &Self::SHARED,
                    ::scratchy_inference::color::ALIGN,
                )
            };
        }
    };

    // A change to any file read here is a change to what is emitted.
    let read = [source.clone(), shapes]
        .into_iter()
        .chain(arch_path.is_file().then_some(arch_path))
        .chain(crate::kernel::sources(&kernels_dir).map_err(&fail)?);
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
    Ok(quote! {
        #(#tracked)*

        #(#weights)*

        #loaded

        #(#scalars)*

        #number

        #(#values)*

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
    })
}
