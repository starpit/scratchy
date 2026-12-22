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
//!   types of what it reads and writes. A loop runs its iterations after its first layer's head
//!   and before its last layer's tail, as the cover cut it;
//! - **alternatives under a const condition.** Where several kernels claim the same ops, each
//!   is called under its `REQUIRES`, a const of the instantiation, and the build fails unless
//!   exactly one holds;
//! - **a type per value** a kernel writes (`Each7`), whose element and extents are the shape
//!   the kernel states of it, and an alias per value the forward returns (`Logits`). A value
//!   the forward carries around its loop has one shape: the build fails where an iteration
//!   writes another;
//! - **a type per weight** it reads (`SelfAttnQProj<C, Q>`), with the extents `weights.json`
//!   states and the checkpoint's element. A quant that stores a weight otherwise has no
//!   forward yet: `Q`'s default storage is dense;
//! - **a type per scalar** it reads: a fact of the checkpoint (`RmsNormEps<C>`), or a number
//!   the forward writes.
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
        let missing =
            |key: &str| Error::new(name.span(), format!("the forward states no `{key}`"));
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
    read: bool,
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

/// A block as emitted: its launches, and the type of the value each name has where it ends.
struct Emitted {
    body: Vec<TokenStream>,
    named: HashMap<Name, TokenStream>,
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
    /// Each value a kernel writes: its type, the shape it has, and what wrote it.
    values: Vec<(Ident, TokenStream, String)>,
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
        if !self.facts.iter().any(|seen| seen.to_string() == facts.to_string()) {
            self.facts.push(facts);
        }
        Ok(())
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
            let layer = name.at.as_ref().map_or(String::new(), |at| format!("[{}]", at.ivar));
            format!("{}{layer}", name.path.join("."))
        };
        let at = format!("`{}`'s `{operand}`", kernel.name);
        match (reads, src) {
            (Reads::Value, Src::Op(op)) if written[*op] == Some(Written::Value) => {
                let ty = format_ident!("{tag}{op}");
                Ok(quote!(#ty<C, Q, S>))
            }
            (Reads::Value, Src::Name(name)) => {
                let dotted = name.path.join(".");
                if let Some(weight) = self.weights.iter_mut().find(|w| w.path == dotted) {
                    weight.read = true;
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
            (Reads::State { facts, .. }, Src::Op(op))
                if written[*op] == Some(Written::State) =>
            {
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
        for alternatives in &uses {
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
                for (operand, reads) in decl.reads()? {
                    let src = (names.get(&operand))
                        .and_then(|name| used.operands.iter().find(|(o, _)| o == name))
                        .map(|(_, src)| src)
                        .ok_or_else(|| {
                            self.fail(format!("`{}` reads no `{operand}` here", decl.name))
                        })?;
                    read.push(self.read(decl, &operand, &reads, src, &site)?);
                }
                let mut args = read.clone();
                let mut shapes = Vec::new();
                for (at, (value, next)) in decl.claimed().into_iter().enumerate() {
                    if next {
                        continue;
                    }
                    let op = used.writes[at].1;
                    let ty = format_ident!("{tag}{op}");
                    let shape = decl.shape_ident(&value);
                    let shape = quote!(#module::#shape<#(#read),*>);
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
                            self.values.push((ty.clone(), shape, wrote));
                        }
                        false => shapes.push(quote!(
                            ::scratchy_inference::kernel::same::<#shape, #ty<C, Q, S>>()
                        )),
                    }
                    args.push(quote!(#ty<C, Q, S>));
                }
                for own in decl.scratch() {
                    let shape = decl.shape_ident(&own);
                    args.push(quote!(#module::#shape<#(#read),*>));
                }
                let (ty, function) = (decl.type_ident(), &decl.name);
                let requires = quote!(
                    <#module::#ty<#(#args,)* D> as ::scratchy_inference::kernel::Kernel>::REQUIRES
                );
                if !shapes.is_empty() {
                    let message = format!(
                        "`{}` shapes what it writes for {what} as the kernel before it does",
                        decl.name
                    );
                    agree.push(quote!(assert!(!#requires || (#(#shapes)&&*), #message);));
                }
                calls.push(quote!(#module::#function::<#(#args,)* D, L>(launcher);));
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
                (name.clone(), quote!(#ty<C, Q, S>))
            })
            .collect();
        Ok(Emitted { body, named })
    }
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
    let text = std::fs::read_to_string(&source)
        .map_err(|e| fail(format!("{}: {e}", source.display())))?;
    let ast = parse_python_file(&text)
        .map_err(|e| fail(format!("{}: {e}", source.display())))?
        .ast;
    let shapes = models.join("configs").join(&arch).join("weights.json");
    let stated = crate::checkpoint::read(&shapes).map_err(&fail)?;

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
    };
    forward.weights(&stated, &shapes.display().to_string())?;

    let checkpoint = &invocation.checkpoint;
    let before = forward.block("Before", &cover.before, &HashMap::new())?;
    let (body, named) = match &cover.looped {
        None => (before.body, before.named),
        Some(looped) => {
            let each = forward.block("Each", &looped.each, &before.named)?;
            let last = forward.block("Last", &looped.last, &before.named)?;
            let bound = match looped.bound.parse::<u64>() {
                Ok(count) => quote!(#count),
                Err(_) => {
                    let fact = format_ident!("{}", looped.bound.to_uppercase());
                    quote!(<C as #checkpoint>::#fact)
                }
            };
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
            let ran = format!("the loop over `{}` runs at least once", looped.ivar);
            let body = vec![quote! {
                const {
                    assert!(#bound >= 1, #ran);
                    #(#carried)*
                }
                #(#ahead)*
                for _ in 1..#bound {
                    #(#each_body)*
                }
                #(#last_body)*
            }];
            let mut named = before.named;
            named.extend(last.named);
            (body, named)
        }
    };

    // What it returns: a value's type by its name, or a state it took.
    let mut returned = Vec::new();
    for name in &ast.returns {
        let value = named.get(&Name {
            path: vec![name.to_string()],
            at: None,
        });
        match value {
            Some(value) => {
                let alias = format_ident!("{}", type_name(&name.to_string()));
                let doc = format!("`{name}`, which `{arch}` returns.");
                returned.push(quote! {
                    #[doc = #doc]
                    pub type #alias<C, Q, S> = #value;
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

    let weights = forward.weights.iter().filter(|weight| weight.read).map(|weight| {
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
    let values = forward.values.iter().map(|(ty, shape, doc)| {
        quote! {
            #[doc = #doc]
            pub struct #ty<C, Q, S>(::core::marker::PhantomData<(C, Q, S)>);

            impl<C, Q, S> ::scratchy_inference::kernel::Value for #ty<C, Q, S>
            where
                #of_checkpoint
                #of_quant
                #woven
            {
                type Elem = <#shape as ::scratchy_inference::kernel::Value>::Elem;
                const ROWS: ::scratchy_inference::Extent =
                    <#shape as ::scratchy_inference::kernel::Value>::ROWS;
                const COLS: ::scratchy_inference::Extent =
                    <#shape as ::scratchy_inference::kernel::Value>::COLS;
            }
        }
    });

    // A change to any file read here is a change to what is emitted.
    let read = [source.clone(), shapes]
        .into_iter()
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

        #(#scalars)*

        #number

        #(#values)*

        #(#returned)*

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
