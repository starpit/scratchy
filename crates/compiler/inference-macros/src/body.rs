// SPDX-License-Identifier: Apache-2.0
//! A body of ops as launches: what `forward!` and `output!` share. A body's ops are covered by
//! the inventory's claims; each use that may cover them becomes a launch of the kernels that
//! claim it, each under its `REQUIRES`, where the instantiation's cover has the use
//! (`SELECTED`); and each value they write a type, with where it lies in the region.

use std::collections::{HashMap, HashSet};

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{Error, Ident, Result};

use crate::checkpoint::type_name;
use crate::cover::{self, Covered, Name, Pattern, Src, Use};
use crate::kernel::{Arg, Decl, Kept, Op, Reads, Statement};

/// A weight of the arch: its type, and its extents as `weights.json` states them.
pub(crate) struct Weight {
    pub(crate) path: String,
    pub(crate) ty: Ident,
    pub(crate) stated: String,
    pub(crate) rows: TokenStream,
    pub(crate) cols: TokenStream,
    /// Whether the body reads it, and whether a layer at a time.
    pub(crate) read: bool,
    pub(crate) layered: bool,
    /// Whether a kernel fills it at load, where the others are the checkpoint's tensors.
    pub(crate) filled: bool,
    /// What the kernels that read it say it is stored as, and which said so first: a weight
    /// its scheme stores, a table, a norm's gain. None where they read it as a value like any
    /// other.
    pub(crate) kept: Option<Kept>,
    /// The kernel that first read it, by which the others are held to read it the same way.
    pub(crate) read_by: Option<String>,
}

impl Weight {
    /// The type of one of its tensors, by the tensor's role: `QProjCodes`.
    pub(crate) fn role_ty(&self, role: &str) -> Ident {
        format_ident!("{}{}", self.ty, type_name(role))
    }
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
    /// A weight its kernel fills at load, by which of the body's weights it is.
    Filled(usize),
}

/// The operand of the claim a use hands for what a kernel reads: the operand itself, or the one
/// a field is read of.
fn claimed<'r>(operand: &'r String, reads: &'r Reads) -> &'r String {
    match reads {
        Reads::Field { of, .. } | Reads::Role { of, .. } => of,
        _ => operand,
    }
}

/// A weight a kernel fills at load: which of the body's weights, the kernel's `REQUIRES`, and
/// the fill its declaration emits, at the use's types.
pub(crate) struct Fill {
    pub(crate) weight: usize,
    pub(crate) requires: TokenStream,
    pub(crate) fills: TokenStream,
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
pub(crate) struct Emitted {
    pub(crate) body: Vec<TokenStream>,
    /// Whether its launches name the loop's layer.
    pub(crate) layered: bool,
    pub(crate) named: HashMap<Name, TokenStream>,
    pub(crate) buffers: HashMap<Name, usize>,
    pub(crate) from: u32,
    pub(crate) to: u32,
}

/// A value that may lie in a buffer of its own.
pub(crate) struct Held {
    pub(crate) ty: TokenStream,
    /// Where the kernels that write it run: the instantiation has it under any.
    pub(crate) held: Vec<TokenStream>,
    /// The uses that write it, none for a value the body takes; and the uses of its block
    /// that read it. It is live from a write that runs to each read that does.
    pub(crate) writes: Vec<u32>,
    pub(crate) reads: Vec<u32>,
    /// The use it is live until whatever reads it: its block's last, for a value carried on.
    pub(crate) until: Option<u32>,
    /// The other stretches it is live over, each where every one of some uses runs: from a
    /// write to its block's end for a read past the block, and the uses of a later block it
    /// is read over.
    pub(crate) beyond: Vec<(u32, u32, Vec<u32>)>,
}

/// Where a value written in place lies: in a value's buffer, or in that of a value the block
/// before the loop named.
#[derive(Clone)]
pub(crate) enum Place {
    Buffer(usize),
    Carried(Name),
}

/// Two values in one buffer, where `holds`.
pub(crate) struct Share {
    pub(crate) value: usize,
    pub(crate) with: Place,
    pub(crate) holds: TokenStream,
    /// The use that writes it so, and the kernel that does.
    pub(crate) at: u32,
    pub(crate) kernel: Option<String>,
}

/// One cover of a choice of a body: the choice, the uses it is, and its cost.
pub(crate) struct Covers {
    pub(crate) choice: u32,
    pub(crate) uses: Vec<u32>,
    pub(crate) cost: u64,
}

/// A set of uses as a body's consts hold one: a bit a use, 64 a word, of `words` words.
fn uses_of(uses: impl IntoIterator<Item = u32>, words: usize) -> TokenStream {
    let mut held = vec![0u64; words];
    for at in uses {
        held[at as usize / 64] |= 1 << (at % 64);
    }
    quote!([#(#held),*])
}

/// Whether the set of uses `of` has the use `at`.
/// What is stated of the weave `S`, stated of its `Whole`: the same of the point at all there
/// is of each axis that counts part of another. A step's tables are read there, where every
/// point that has the same `Whole` reads the same ones.
pub(crate) fn whole(kernels: &syn::Path, stated: TokenStream) -> TokenStream {
    stated
        .into_iter()
        .map(|token| match token {
            proc_macro2::TokenTree::Ident(name) if name == "S" => {
                quote!(<S as #kernels::Weave>::Whole)
            }
            proc_macro2::TokenTree::Group(group) => {
                let inner = whole(kernels, group.stream());
                let mut inner = proc_macro2::Group::new(group.delimiter(), inner);
                inner.set_span(group.span());
                quote!(#inner)
            }
            other => quote!(#other),
        })
        .collect()
}

fn has_use(of: &TokenStream, at: u32) -> TokenStream {
    let (word, bit) = (at as usize / 64, at % 64);
    quote!((#of[#word] >> #bit & 1 == 1))
}

/// One kernel at one use: what it reads and writes, where it runs. What a launch must wait
/// for is read off these, as what lies where is read off the values' lives.
pub(crate) struct Access {
    /// The use it claims.
    pub(crate) at: u32,
    /// Where it runs: the instantiation's cover has its use, and its `REQUIRES` holds.
    pub(crate) runs: TokenStream,
    /// The region's values it reads, and those it writes.
    pub(crate) reads: Vec<Place>,
    pub(crate) writes: Vec<usize>,
    /// The kinds it reads, by the body's name for each, and those of them it steps.
    pub(crate) states: Vec<String>,
    pub(crate) steps: Vec<String>,
}

/// A body being emitted, and what its launches name.
pub(crate) struct Body<'a> {
    /// Where its errors point, and what it is called in them: a forward, or an output.
    pub(crate) span: Span,
    pub(crate) what: &'static str,
    /// The target's kernels crate.
    pub(crate) kernels: &'a syn::Path,
    /// The arch's `Checkpoint` trait, where the body has weights: a forward's.
    pub(crate) checkpoint: Option<&'a syn::Path>,
    pub(crate) inventory: &'a [Decl],
    pub(crate) patterns: &'a [Pattern],
    /// What its values' types are generic over, in order.
    pub(crate) generics: TokenStream,
    /// Its parameters that are kinds: each one's name and the kind it is annotated with.
    pub(crate) params: Vec<(String, String)>,
    /// Its parameters that are values another body wrote: each one's name, the type parameter
    /// it is, and which of the region's values.
    pub(crate) inputs: Vec<(String, Ident, usize)>,
    /// Whether a kind it reads and does not take is the request's: a step's value of the kind
    /// its kernel names.
    pub(crate) request: bool,
    pub(crate) weights: Vec<Weight>,
    /// The checkpoint's facts it reads as scalars.
    pub(crate) scalars: Vec<String>,
    /// Whether it reads a number it writes itself.
    pub(crate) number: bool,
    /// The traits of what its kinds are woven with.
    pub(crate) facts: Vec<TokenStream>,
    /// Each kind its function takes: the name it has in the body, and the target's held
    /// buffers of it, a type over what the kind is woven with.
    pub(crate) takes: Vec<(Ident, TokenStream)>,
    /// Each kernel of each use, in order: where it runs, and the type of each of its
    /// launches.
    pub(crate) launches: Vec<(TokenStream, Vec<TokenStream>)>,
    /// Each use, in order: whether a kernel claims it, the `REQUIRES` of any of its kernels.
    pub(crate) claims: Vec<TokenStream>,
    /// Every cover of every choice, a choice's together, and what a message calls each choice.
    pub(crate) covers: Vec<Covers>,
    pub(crate) choices: Vec<String>,
    /// What each of them reads and writes.
    pub(crate) accesses: Vec<Access>,
    /// Each value a kernel writes: its type, the shape it has, what wrote it, and which of the
    /// region's values it is.
    pub(crate) values: Vec<(Ident, TokenStream, String, usize)>,
    /// Every value that may lie in a buffer of its own, in the order they are first written.
    pub(crate) buffers: Vec<Held>,
    pub(crate) shared: Vec<Share>,
    /// Each value of a kernel's own: its type, the shape its kernel gives it, and which of the
    /// region's values it is.
    pub(crate) scratch: Vec<(Ident, TokenStream, usize)>,
    /// Whether the block being emitted names the loop's layer.
    pub(crate) layered: bool,
    /// Each weight a kernel reads directly after another, as one buffer, with that other.
    pub(crate) after: Vec<((usize, usize), (usize, usize))>,
    /// Each weight a kernel fills at load, a kernel that claims it at a time.
    pub(crate) fills: Vec<Fill>,
    /// Each read of a value the block before the loop named: its name, and the use that reads.
    pub(crate) carried: Vec<(Name, u32)>,
    /// The uses emitted so far.
    pub(crate) clock: u32,
    /// The type whose consts say where its values lie and which of its uses run: `Region`, or
    /// the cut's, for a forward an instantiation runs one of several cuts of.
    pub(crate) tables: Ident,
    /// The values an output returns, each as which of the region's values it is, in the
    /// order it returns them: they lie in the buffer of what a step returns (`Answer`),
    /// which the host reads, where every other value lies in the region.
    pub(crate) answered: Vec<usize>,
}

/// What one cut of a forward's loop states, where the forward has several: its uses, its
/// values and what they are covered by. A body states one cut at a time.
#[derive(Default)]
pub(crate) struct Stated {
    launches: Vec<(TokenStream, Vec<TokenStream>)>,
    claims: Vec<TokenStream>,
    covers: Vec<Covers>,
    choices: Vec<String>,
    accesses: Vec<Access>,
    values: Vec<(Ident, TokenStream, String, usize)>,
    buffers: Vec<Held>,
    shared: Vec<Share>,
    scratch: Vec<(Ident, TokenStream, usize)>,
    carried: Vec<(Name, u32)>,
    clock: u32,
    tables: Option<Ident>,
}

/// A cut among several: which of them it is, the uses of its iteration (the first, and the
/// one past the last), and which use of the body, however it is cut, each of those is.
pub(crate) struct Among {
    pub(crate) cut: usize,
    pub(crate) iteration: (u32, u32),
    pub(crate) uncut: Vec<u32>,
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

impl<'a> Body<'a> {
    pub(crate) fn fail(&self, message: String) -> Error {
        Error::new(self.span, message)
    }

    /// What it has stated of the cut `tables` names, which it gives up: it states the next
    /// from its first use.
    pub(crate) fn stated(&mut self) -> Stated {
        use std::mem::take;
        Stated {
            launches: take(&mut self.launches),
            claims: take(&mut self.claims),
            covers: take(&mut self.covers),
            choices: take(&mut self.choices),
            accesses: take(&mut self.accesses),
            values: take(&mut self.values),
            buffers: take(&mut self.buffers),
            shared: take(&mut self.shared),
            scratch: take(&mut self.scratch),
            carried: take(&mut self.carried),
            clock: take(&mut self.clock),
            tables: Some(self.tables.clone()),
        }
    }

    /// Take up what was stated of a cut, to emit its values and its tables.
    pub(crate) fn resume(&mut self, cut: Stated) {
        self.launches = cut.launches;
        self.claims = cut.claims;
        self.covers = cut.covers;
        self.choices = cut.choices;
        self.accesses = cut.accesses;
        self.values = cut.values;
        self.buffers = cut.buffers;
        self.shared = cut.shared;
        self.scratch = cut.scratch;
        self.carried = cut.carried;
        self.clock = cut.clock;
        if let Some(tables) = cut.tables {
            self.tables = tables;
        }
    }

    /// How many launches its uses state, of every kernel of each, and how many kernels.
    pub(crate) fn launched(&self) -> (usize, usize) {
        let launches = self.launches.iter().map(|(_, stages)| stages.len()).sum();
        (launches, self.launches.len())
    }

    /// The value the body takes that a name is, where it is one.
    fn input(&self, name: &Name) -> Option<&(String, Ident, usize)> {
        let [only] = name.path.as_slice() else {
            return None;
        };
        (self.inputs.iter()).find(|(input, _, _)| name.at.is_none() && input == only)
    }

    /// What is stated of the body's weave, stated of its `Whole`, where the body is a
    /// forward's: an output's tables are of the values it takes, which are a point's own.
    fn whole(&self, stated: TokenStream) -> TokenStream {
        match self.inputs.is_empty() {
            true => whole(self.kernels, stated),
            false => stated,
        }
    }

    /// The type of a value of the body's own.
    fn value(&self, ty: &Ident) -> TokenStream {
        let generics = &self.generics;
        quote!(#ty<#generics>)
    }

    /// The kernels that claim a use: each kernel of its pattern.
    fn alternatives(&self, used: &'a Use) -> Result<Vec<Alternative<'a>>> {
        let (inventory, patterns) = (self.inventory, self.patterns);
        let pattern = used.pattern(patterns);
        (pattern.kernels.iter())
            .map(|kernel| {
                let decl = (inventory.iter())
                    .find(|decl| decl.name == kernel)
                    .ok_or_else(|| self.fail(format!("no kernel `{kernel}` is declared")))?;
                Ok(Alternative {
                    decl,
                    used,
                    names: renamed(&decl.claim, &pattern.claim),
                })
            })
            .collect()
    }

    /// The weight an op of a block fills at load, by the kernel `decl` that fills it: a weight
    /// of the name the block gives what the op writes, with the extents the kernel states of
    /// it over the checkpoint's facts. Every kernel that fills it states the same.
    fn filled(&mut self, covered: &Covered, op: usize, decl: &Decl) -> Result<usize> {
        let at = match covered.block.ops[op].line {
            Some(line) => format!("`{}` at line {line}", covered.block.ops[op].op),
            None => format!("`{}`", covered.block.ops[op].op),
        };
        let (Some((rows, cols)), Some(checkpoint)) = (decl.filled(), self.checkpoint) else {
            return Err(self.fail(format!(
                "{at} is filled at load, and the {} has no weights",
                self.what
            )));
        };
        let named = (covered.block.named())
            .find(|(name, written)| *written == op && name.at.is_none() && name.path.len() == 1);
        let Some((name, _)) = named else {
            return Err(self.fail(format!(
                "{at} is filled at load: the {} names what it writes",
                self.what
            )));
        };
        let path = name.path[0].clone();
        let stated = format!("{}, {}", quote!(#rows), quote!(#cols));
        if let Some(weight) = self.weights.iter().position(|w| w.path == path) {
            // Each kernel that may claim the use fills the same weight, at the same extents.
            let Weight {
                filled, stated: is, ..
            } = &self.weights[weight];
            return match (*filled, *is == stated) {
                (true, true) => Ok(weight),
                (true, false) => Err(self.fail(format!(
                    "{at} fills `{path}` as `[{stated}]`, and `{path}` is filled as `[{is}]`"
                ))),
                (false, _) => Err(self.fail(format!(
                    "{at} fills `{path}`, and `{path}` is a weight of the checkpoint, `[{is}]`"
                ))),
            };
        }
        let extent = |stated: &syn::Expr| {
            crate::forward::extent(stated, checkpoint)
                .map_err(|e| self.fail(format!("`{}` fills `{path}`: {e}", decl.name)))
        };
        let (rows, cols) = (extent(rows)?, extent(cols)?);
        self.weights.push(Weight {
            ty: format_ident!("{}", type_name(&path)),
            stated,
            path,
            rows,
            cols,
            read: true,
            layered: false,
            filled: true,
            kept: None,
            read_by: None,
        });
        Ok(self.weights.len() - 1)
    }

    /// Where a kernel's items are: its module of the kernels crate.
    fn module(&self, decl: &Decl) -> TokenStream {
        let kernels = self.kernels;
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
        let kernels = self.kernels;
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

    /// Note a kind the body's function takes, under the body's name for it: the target's held
    /// buffers of the kind, beside the trait of what it is woven with.
    fn take(&mut self, name: &str, kind: &str, facts: &syn::Path) -> Result<Ident> {
        let taken = Ident::new(name, self.span);
        if !self.takes.iter().any(|(seen, _)| *seen == taken) {
            let mut held = facts.clone();
            let last = held.segments.last_mut().expect("a path has a segment");
            last.ident = format_ident!("{kind}Held");
            let segments = held.segments.iter().skip(1);
            let kernels = self.kernels;
            self.takes
                .push((taken.clone(), quote!(#kernels #(::#segments)*)));
        }
        Ok(taken)
    }

    /// Whose buffer the body's values lie in: its own region's, or that of the values it
    /// takes.
    pub(crate) fn within(&self) -> TokenStream {
        let kernels = self.kernels;
        match self.inputs.first() {
            Some((_, ty, _)) => quote!(<#ty as #kernels::Placed>::In),
            None => {
                let generics = &self.generics;
                quote!(Region<#generics>)
            }
        }
    }

    /// The kinds the body's function takes, as the one value it takes them in: the type, and
    /// the function's parameter of it. A body that takes none has neither.
    pub(crate) fn kinds(&self) -> (TokenStream, TokenStream) {
        if self.takes.is_empty() {
            return (quote!(), quote!());
        }
        let facts = &self.facts;
        let fields = self.takes.iter().map(|(name, held)| {
            let doc = format!("The buffers `{name}` is held in.");
            quote!(#[doc = #doc] pub #name: &'held #held<S>)
        });
        let doc = format!(
            "The kinds the {} reads, each as the buffers the target holds it in.",
            self.what
        );
        let kinds = quote! {
            #[doc = #doc]
            pub struct Kinds<'held, S>
            where
                S: #(#facts)+*,
            {
                #(#fields,)*
            }
        };
        (kinds, quote!(kinds: Kinds<'_, S>,))
    }

    /// Where a value lies. A forward's lie in its region, whatever holds it. An output's
    /// lie in the buffer their type says: the region of the forward whose values it takes,
    /// or what a step returns.
    fn lies(&self, value: &TokenStream) -> TokenStream {
        let kernels = self.kernels;
        match self.inputs.is_empty() {
            true => quote!(#kernels::launch::Holding::of::<#value>(&*region)),
            false => quote!(lain.of::<#value>()),
        }
    }

    /// Which layer `[layer]` is where a block's launch reads it: the loop's, the one after
    /// for what is the next iteration's, and the one there is for what has no layers.
    fn layer(&mut self, at: Option<&cover::Layer>) -> TokenStream {
        match at {
            None => quote!(0),
            Some(at) => {
                self.layered = true;
                match at.of {
                    cover::Iteration::This => quote!(layer),
                    cover::Iteration::Next => quote!((layer + 1)),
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
        // A weight an op of the block fills at load is read as the weight it is.
        if let (Reads::Value, Src::Op(op)) = (reads, src)
            && let Some(Written::Filled(weight)) = written[*op]
        {
            let ty = &self.weights[weight].ty;
            return Ok(quote!(#ty<C, Q>));
        }
        match (reads, src) {
            (Reads::Value, Src::Op(op)) if written[*op] == Some(Written::Value) => {
                let ty = format_ident!("{tag}{op}");
                Ok(self.value(&ty))
            }
            (Reads::Value | Reads::Kept(_) | Reads::Role { .. }, Src::Name(name))
                if self.weights.iter().any(|w| w.path == name.path.join(".")) =>
            {
                let dotted = name.path.join(".");
                let span = self.span;
                let kept = match reads {
                    Reads::Kept(kept) => Some(*kept),
                    Reads::Role { .. } => None,
                    _ => None,
                };
                let weight =
                    (self.weights.iter_mut().find(|w| w.path == dotted)).expect("it is a weight");
                let layered = name.at.is_some();
                if weight.read && weight.layered != layered {
                    return Err(Error::new(
                        span,
                        format!("`{dotted}` is read a layer at a time and whole"),
                    ));
                }
                // Every kernel that reads it says the same of how it is stored. A tensor of
                // it is read beside the operand it is a tensor of, which says.
                if !matches!(reads, Reads::Role { .. }) {
                    match &weight.read_by {
                        Some(first) if weight.kept != kept => {
                            let said = |kept: Option<Kept>| match kept {
                                Some(kept) => format!("a `{}`", kept.name()),
                                None => "a value like any other".to_string(),
                            };
                            return Err(Error::new(
                                span,
                                format!(
                                    "`{dotted}` is stored as {} to `{first}` and as {} to `{}`",
                                    said(weight.kept),
                                    said(kept),
                                    kernel.name
                                ),
                            ));
                        }
                        Some(_) => {}
                        None => {
                            weight.kept = kept;
                            weight.read_by = Some(kernel.name.to_string());
                        }
                    }
                }
                (weight.read, weight.layered) = (true, layered);
                let ty = match reads {
                    Reads::Role { role, .. } => weight.role_ty(role),
                    _ => weight.ty.clone(),
                };
                Ok(quote!(#ty<C, Q>))
            }
            (Reads::Value, Src::Name(name)) => {
                if let Some(value) = earlier.get(name) {
                    return Ok(value.clone());
                }
                if let Some((_, ty, _)) = self.input(name) {
                    return Ok(quote!(#ty));
                }
                let what = match self.params.iter().find(|(param, _)| *param == name.path[0]) {
                    Some((_, kind)) => format!("a `{kind}`"),
                    None => format!("no weight and no value the {} writes or takes", self.what),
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
            // A field of a fact is the fact the two name: `rope_scaling`'s `factor` is the
            // checkpoint's `rope_scaling_factor`.
            (Reads::Field { field, .. }, Src::Name(name))
                if name.path.len() == 1 && name.at.is_none() =>
            {
                let fact = format!("{}_{field}", name.path[0]);
                let ty = format_ident!("{}", type_name(&fact));
                if !self.scalars.contains(&fact) {
                    self.scalars.push(fact);
                }
                Ok(quote!(#ty<C>))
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
                    // A kind it reads and does not take: the request's, where it has one.
                    None if self.request && self.input(name).is_none() => {
                        self.woven(facts)?;
                        Ok(quote!(S))
                    }
                    None => Err(self.fail(format!(
                        "{at} is a `{kind}`, and `{}` is no parameter of the {}",
                        spelled(name),
                        self.what
                    ))),
                }
            }
            (Reads::State { facts, .. }, Src::Op(op)) if written[*op] == Some(Written::State) => {
                self.woven(facts)?;
                Ok(quote!(S))
            }
            (Reads::Value, _) => Err(self.fail(format!(
                "{at} is a value: a weight, or what an op of the {} writes",
                self.what
            ))),
            (Reads::Kept(kept), _) => Err(self.fail(format!(
                "{at} is stored as a `{}`: a weight of the checkpoint",
                kept.name()
            ))),
            (Reads::Role { of, role, .. }, _) => Err(self.fail(format!(
                "`{}` reads `{of}.{role}`, a tensor of a weight of the checkpoint",
                kernel.name
            ))),
            (Reads::Scalar, _) => Err(self.fail(format!(
                "{at} is a scalar: a fact of the checkpoint, or a number"
            ))),
            (Reads::Field { of, field }, _) => Err(self.fail(format!(
                "`{}` reads `{of}.{field}`, and `{of}` is no fact of the checkpoint here",
                kernel.name
            ))),
            (Reads::State { kind, .. }, _) => Err(self.fail(format!(
                "{at} is a `{kind}`: a parameter of the {}, or the state an op of it writes",
                self.what
            ))),
        }
    }

    /// One block: each use's launch, and the types of the values it writes. `earlier` is what
    /// the block before the loop named.
    pub(crate) fn block(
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
                written[op] = Some(match (next, &alternative.decl.fills) {
                    (true, _) => Written::State,
                    (false, None) => Written::Value,
                    (false, Some(_)) => {
                        Written::Filled(self.filled(covered, op, alternative.decl)?)
                    }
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
        // The block's choices, their uses numbered as the body's.
        for choice in &covered.choices {
            let named = u32::try_from(self.choices.len()).unwrap_or(u32::MAX);
            self.choices.push(choice.what.clone());
            for (uses, cost) in &choice.covers {
                let uses = (uses.iter())
                    .map(|at| from + u32::try_from(*at).unwrap_or(u32::MAX))
                    .collect();
                self.covers.push(Covers {
                    choice: named,
                    uses,
                    cost: *cost,
                });
            }
        }
        // The state each op steps on: the body's name for it, and its layer.
        let mut stepped: HashMap<usize, (Ident, TokenStream)> = HashMap::new();
        // Which of the region's values each op's is.
        let mut buffer_of: Vec<Option<usize>> = vec![None; ops.len()];
        let kernels = self.kernels;
        let generics = self.generics.clone();
        for (at, alternatives) in uses.iter().enumerate() {
            let now = self.clock;
            self.clock += 1;
            // Whether the instantiation's cover has the use.
            let tables = self.tables.clone();
            let selected = has_use(&quote!(#tables::<#generics>::SELECTED), now);
            let first = alternatives[0].used.ops[0];
            let what = match ops[first].line {
                Some(line) => format!("`{}` at line {line}", ops[first].op),
                None => format!("`{}`", ops[first].op),
            };
            let (mut held, mut calls, mut agree, mut named) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            // A use its kernels fill at load launches nothing: the loader fills the weight
            // with the one that claims it.
            if alternatives.iter().any(|a| a.decl.fills.is_some()) {
                let mut claims = Vec::new();
                for Alternative { decl, used, names } in alternatives {
                    let (Some(_), Some(Written::Filled(weight))) =
                        (&decl.fills, written[used.writes[0].1])
                    else {
                        return Err(self.fail(format!(
                            "{what} is filled at load by one kernel and launched by `{}`",
                            decl.name
                        )));
                    };
                    let module = self.module(decl);
                    let mut args = Vec::new();
                    for (operand, reads) in decl.reads()? {
                        let src = (names.get(claimed(&operand, &reads)))
                            .and_then(|name| used.operands.iter().find(|(o, _)| o == name))
                            .map(|(_, src)| src)
                            .ok_or_else(|| {
                                self.fail(format!("`{}` reads no `{operand}` here", decl.name))
                            })?;
                        args.push(self.read(decl, &operand, &reads, src, &site)?);
                    }
                    let filled = &mut self.weights[weight];
                    (filled.read, filled.layered) = (true, false);
                    let weight_ty = &filled.ty;
                    args.push(quote!(#weight_ty<C, Q>));
                    let ty = decl.type_ident();
                    let requires = quote!(<#module::#ty<#(#args),*>>::REQUIRES);
                    // One fill a kernel that claims it, however many cuts of a loop state
                    // the use.
                    let fills = quote!(<#module::#ty<#(#args),*>>::fill);
                    let stated = (self.fills.iter())
                        .any(|f| f.weight == weight && f.fills.to_string() == fills.to_string());
                    if !stated {
                        self.fills.push(Fill {
                            weight,
                            requires: requires.clone(),
                            fills,
                        });
                    }
                    claims.push(requires);
                    named.push(decl.name.to_string());
                }
                // What is filled at load is filled whatever covers the rest.
                let always = (covered.choices.iter())
                    .filter(|choice| choice.covers.iter().any(|(uses, _)| uses.contains(&at)))
                    .all(|choice| choice.covers.iter().all(|(uses, _)| uses.contains(&at)));
                if !always {
                    return Err(self.fail(format!(
                        "{what} is filled at load, and another claim covers it too"
                    )));
                }
                let message = match named.as_slice() {
                    [only] => format!("`{only}` claims {what}"),
                    several => format!("exactly one of {} claims {what}", several.join(", ")),
                };
                self.claims.push(quote!((false #(|| #claims)*)));
                body.push(quote! {
                    const { assert!(0 #(+ #claims as u32)* == 1, #message); }
                });
                continue;
            }
            for alternative in alternatives {
                let Alternative { decl, used, names } = alternative;
                let module = self.module(decl);
                let mut read = Vec::new();
                // Where each operand's value lies, for those that are the region's; and which
                // weight each is, for those that are weights.
                let mut places: HashMap<String, Place> = HashMap::new();
                let mut weighs: HashMap<String, (usize, usize)> = HashMap::new();
                // Where each operand lies, in the shim's order: a value's address, and a kind's
                // held buffers with the layer read.
                let mut of = Vec::new();
                let mut states: HashMap<String, (Ident, TokenStream)> = HashMap::new();
                let mut access = Access {
                    at: now,
                    runs: quote!(true),
                    reads: Vec::new(),
                    writes: Vec::new(),
                    states: Vec::new(),
                    steps: Vec::new(),
                };
                for (operand, reads) in decl.reads()? {
                    let src = (names.get(claimed(&operand, &reads)))
                        .and_then(|name| used.operands.iter().find(|(o, _)| o == name))
                        .map(|(_, src)| src)
                        .ok_or_else(|| {
                            self.fail(format!("`{}` reads no `{operand}` here", decl.name))
                        })?;
                    let ty = self.read(decl, &operand, &reads, src, &site)?;
                    read.push(ty.clone());
                    match (&reads, src) {
                        (Reads::Scalar | Reads::Field { .. }, _) => {}
                        // What is stored as its scheme's tensors has no buffer of its own,
                        // and a tensor no launch binds lies nowhere the kernel is told.
                        (Reads::Kept(kept), _) if kept.by_role() => {}
                        (Reads::Role { bound: false, .. }, _) => {}
                        (Reads::State { kind, facts }, Src::Name(name)) => {
                            let taken = self.take(&name.path[0], kind, facts)?;
                            let layer = self.layer(name.at.as_ref());
                            access.states.push(taken.to_string());
                            states.insert(operand.clone(), (taken.clone(), layer.clone()));
                            of.push(quote!(kinds.#taken));
                            of.push(quote!(#kernels::launch::Layer::new(#layer)));
                        }
                        (Reads::State { .. }, Src::Op(op)) => {
                            let (taken, layer) = stepped.get(op).cloned().ok_or_else(|| {
                                self.fail(format!(
                                    "`{}` reads `{operand}` for {what}, a state no kernel before \
                                     it stepped",
                                    decl.name
                                ))
                            })?;
                            access.states.push(taken.to_string());
                            states.insert(operand.clone(), (taken.clone(), layer.clone()));
                            of.push(quote!(kinds.#taken));
                            of.push(quote!(#kernels::launch::Layer::new(#layer)));
                        }
                        (Reads::Value | Reads::Kept(_) | Reads::Role { .. }, Src::Name(name))
                            if self.weights.iter().any(|w| w.path == name.path.join(".")) =>
                        {
                            let layer = self.layer(name.at.as_ref());
                            of.push(quote! {
                                weights.layer::<#ty>(#kernels::launch::Layer::new(#layer))
                            });
                        }
                        (Reads::Value, Src::Op(op))
                            if matches!(written[*op], Some(Written::Filled(_))) =>
                        {
                            of.push(quote! {
                                weights.layer::<#ty>(#kernels::launch::Layer::new(0))
                            });
                        }
                        _ => of.push(self.lies(&ty)),
                    }
                    match src {
                        Src::Op(op) => {
                            if let Some(Written::Filled(weight)) = written[*op] {
                                weighs.insert(operand.clone(), (weight, 0));
                            }
                            if let Some(buffer) = buffer_of[*op] {
                                self.buffers[buffer].reads.push(now);
                                access.reads.push(Place::Buffer(buffer));
                                places.insert(operand, Place::Buffer(buffer));
                            }
                        }
                        Src::Name(name) if earlier.contains_key(name) => {
                            self.carried.push((name.clone(), now));
                            access.reads.push(Place::Carried(name.clone()));
                            places.insert(operand, Place::Carried(name.clone()));
                        }
                        Src::Name(name) if self.input(name).is_some() => {
                            let buffer = self.input(name).map_or(0, |(_, _, buffer)| *buffer);
                            self.buffers[buffer].reads.push(now);
                            access.reads.push(Place::Buffer(buffer));
                            places.insert(operand, Place::Buffer(buffer));
                        }
                        Src::Name(name) => {
                            let dotted = name.path.join(".");
                            if let Some(weight) = self.weights.iter().position(|w| w.path == dotted)
                            {
                                // Which of the weight's tensors it is: its one, or the one
                                // of the role read.
                                let tensor = match &reads {
                                    Reads::Role { role, .. } => (crate::kernel::roles())
                                        .position(|known| known == role)
                                        .unwrap_or(0),
                                    _ => 0,
                                };
                                weighs.insert(operand, (weight, tensor));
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
                                ty: self.value(&ty),
                                held: Vec::new(),
                                writes: Vec::new(),
                                reads: Vec::new(),
                                until: None,
                                beyond: Vec::new(),
                            });
                            *buffer_of[op].insert(self.buffers.len() - 1)
                        }
                    };
                    if !self.buffers[buffer].writes.contains(&now) {
                        self.buffers[buffer].writes.push(now);
                    }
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
                        false => {
                            let value = self.value(&ty);
                            shapes.push(quote! {
                                (<#shape as #kernels::Value>::ROWS.get()
                                    == <#value as #kernels::Value>::ROWS.get()
                                    && <#shape as #kernels::Value>::COLS.get()
                                        == <#value as #kernels::Value>::COLS.get()
                                    && <<#shape as #kernels::Value>::Elem as #kernels::Elem>::IS
                                        == <<#value as #kernels::Value>::Elem as #kernels::Elem>::IS
                                    && <#shape as #kernels::Value>::GATHERED
                                        == <#value as #kernels::Value>::GATHERED)
                            });
                        }
                    }
                    let value = self.value(&ty);
                    of.push(self.lies(&value));
                    args.push(value);
                }
                let mut scratch = Vec::new();
                for value in decl.scratch() {
                    let shape = decl.shape_ident(&value);
                    let shape = quote!(#module::#shape<#(#read),*>);
                    // Two uses of one kernel that start at the same op cover other ops after
                    // it: a scratch value is named by every op its use covers.
                    let covered: Vec<String> = used.ops.iter().map(usize::to_string).collect();
                    let ty =
                        format_ident!("{tag}{}{}", covered.join("And"), decl.shape_ident(&value));
                    self.buffers.push(Held {
                        ty: self.value(&ty),
                        held: Vec::new(),
                        writes: vec![now],
                        reads: Vec::new(),
                        until: None,
                        beyond: Vec::new(),
                    });
                    self.scratch
                        .push((ty.clone(), shape, self.buffers.len() - 1));
                    scratch.push(self.buffers.len() - 1);
                    own.push((value, self.buffers.len() - 1));
                    let value = self.value(&ty);
                    of.push(self.lies(&value));
                    args.push(value);
                }
                // The state each step of its claim writes is its state operand's layer's.
                for (next, operand) in decl.steps() {
                    let claimed = decl.claimed();
                    let at = claimed.iter().position(|(value, _)| *value == next);
                    if let (Some(at), Some(state)) = (at, states.get(&operand)) {
                        stepped.insert(used.writes[at].1, state.clone());
                    }
                }
                for operand in decl.stepped() {
                    if let Some((taken, _)) = states.get(&operand) {
                        access.steps.push(taken.to_string());
                    }
                }
                let (ty, function) = (decl.type_ident(), &decl.name);
                let requires = quote!(<#module::#ty<#(#args,)* D> as #kernels::Kernel>::REQUIRES);
                let runs = quote!((#selected && #requires));
                access.runs = runs.clone();
                access.writes = own.iter().map(|(_, buffer)| *buffer).collect();
                // The instantiation has what this kernel writes where it runs, and a value it
                // writes in place lies where it says.
                for (_, buffer) in &own {
                    self.buffers[*buffer].held.push(runs.clone());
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
                                     no value of the {}'s",
                                    decl.name, self.what
                                )));
                            }
                        },
                    };
                    self.shared.push(Share {
                        value: *value,
                        with,
                        holds: runs.clone(),
                        at: now,
                        kernel: Some(decl.name.to_string()),
                    });
                }
                if !shapes.is_empty() {
                    let message = format!(
                        "`{}` shapes what it writes for {what} as the kernel before it does",
                        decl.name
                    );
                    agree.push(quote!(assert!(!#runs || (#(#shapes)&&*), #message);));
                }
                // Its launches' pipelines are the next of those the instantiation runs.
                let place = self.launches.len();
                let stages: Vec<TokenStream> = (decl.stage_idents().iter())
                    .map(|stage| quote!(#module::#stage<#(#args,)* D>))
                    .collect();
                // Where they are is a const of the instantiation, read where it is compiled:
                // a step reads no table.
                let pipelines = (0..stages.len()).map(|stage| {
                    let places = self.whole(quote!(#tables::<#generics>::PLACES));
                    quote!(&pipelines[const { #places[#place] + #stage }])
                });
                let (lies, fields) = (decl.lies_ident(), decl.lies());
                if fields.len() != of.len() {
                    return Err(self.fail(format!(
                        "`{}` takes {} places and {what} gives it {}",
                        decl.name,
                        fields.len(),
                        of.len()
                    )));
                }
                calls.push(quote! {
                    #module::#function::<#(#args,)* D>(
                        on,
                        [#(#pipelines),*],
                        #module::#lies { #(#fields: #of),* },
                    );
                });
                self.launches.push((runs, stages));
                self.accesses.push(access);
                held.push(requires);
                named.push(decl.name.to_string());
            }
            let message = match named.as_slice() {
                [only] => format!("`{only}` claims {what}"),
                several => format!("at most one of {} claims {what}", several.join(", ")),
            };
            self.claims.push(quote!((false #(|| #held)*)));
            // What runs, and what waits, is read at the weave's `Whole`: the launches
            // themselves are the step's own, whose grids its point cuts.
            let waits = has_use(&quote!(#tables::<#generics>::BARRIERS), now);
            let (selected, waits) = (self.whole(selected), self.whole(waits));
            let held: Vec<TokenStream> = held.into_iter().map(|held| self.whole(held)).collect();
            let agree = self.whole(quote!(#(#agree)*));
            body.push(quote! {
                const {
                    assert!(!#selected || 0 #(+ #held as u32)* == 1, #message);
                    #agree
                }
                if const { #selected } {
                    if const { #waits } {
                        on.barrier();
                    }
                    #(if const { #held } { #calls })*
                }
            });
        }

        let named = (covered.block.named())
            .filter(|(_, op)| written[*op] == Some(Written::Value))
            .map(|(name, op)| {
                let ty = format_ident!("{tag}{op}");
                (name.clone(), self.value(&ty))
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

impl Body<'_> {
    /// A type per value its kernels write, and per value of a kernel's own: its element and
    /// extents as its kernel shapes it, and where it lies: in the region, or, for a value an
    /// output returns, in the buffer of what a step returns. `bounds` is what the body's
    /// generics are bound by.
    pub(crate) fn values(&self, bounds: &TokenStream) -> TokenStream {
        let generics = &self.generics;
        let own = self.scratch.iter().map(|(ty, shape, buffer)| {
            let doc = "A value of a kernel's own, as the kernel shapes it.".to_string();
            (ty, shape, doc, buffer)
        });
        let written =
            (self.values.iter()).map(|(ty, shape, doc, buffer)| (ty, shape, doc.clone(), buffer));
        let kernels = self.kernels;
        let (within, tables) = (self.within(), &self.tables);
        let values = written.chain(own).map(|(ty, shape, doc, buffer)| {
            let (lies_in, at) = match self.answered.iter().position(|held| held == buffer) {
                Some(at) => (
                    quote!(Answer<#generics>),
                    quote!(Answer::<#generics>::PLACED.0[#at]),
                ),
                None => (
                    quote!(#within),
                    self.whole(quote!(#tables::<#generics>::PLACED.0[#buffer])),
                ),
            };
            quote! {
                #[doc = #doc]
                pub struct #ty<#generics>(::core::marker::PhantomData<(#generics,)>);

                impl<#generics> #kernels::Value for #ty<#generics>
                where
                    #bounds
                {
                    type Elem = <#shape as #kernels::Value>::Elem;
                    const ROWS: #kernels::Rows = <#shape as #kernels::Value>::ROWS;
                    const COLS: #kernels::Cols = <#shape as #kernels::Value>::COLS;
                    const LIVE: #kernels::Rows = <#shape as #kernels::Value>::LIVE;
                    const GATHERED: bool = <#shape as #kernels::Value>::GATHERED;
                }

                impl<#generics> #ty<#generics> {
                    /// Which of the region's values it is.
                    pub const BUFFER: usize = #buffer;
                }

                impl<#generics> #kernels::Placed for #ty<#generics>
                where
                    #bounds
                {
                    type In = #lies_in;
                    const AT: #kernels::launch::Bytes = #kernels::launch::Bytes::new(#at);
                }
            }
        });
        quote!(#(#values)*)
    }

    /// The region `Region`: every value that may lie in a buffer of its own, the values that
    /// share one, and where each lies. `first` is which value each name the block before a
    /// loop named is, `blocks` each block's uses, and `around` the values an iteration hands
    /// the next. A body that takes values another wrote places its own among them. `among` is
    /// which cut of several this is, where an instantiation runs one of them: the others'
    /// uses are none it runs, and their values none it has.
    pub(crate) fn region(
        &self,
        name: &str,
        bounds: &TokenStream,
        first: &HashMap<Name, usize>,
        blocks: &[(u32, u32)],
        around: &HashMap<Name, usize>,
        among: Option<&Among>,
    ) -> Result<TokenStream> {
        let (generics, what) = (&self.generics, self.what);
        // A set of uses is a bit a use, 64 a word, of as many words as hold the body's uses.
        let used = (self.clock as usize).div_ceil(64).max(1);
        let block_of = |at: u32| (blocks.iter()).position(|(from, to)| (*from..*to).contains(&at));
        let (mut shared, mut sound) = (Vec::new(), Vec::new());
        for share in &self.shared {
            let Share {
                value, holds, at, ..
            } = share;
            let with = match &share.with {
                Place::Buffer(buffer) => Some(*buffer),
                Place::Carried(name) => first.get(name).copied(),
            };
            let Some(with) = with else {
                return Err(self.fail(format!(
                    "a kernel of `{name}` writes over a value that lies in no buffer of the \
                     {what}'s"
                )));
            };
            if let Some(kernel) = &share.kernel {
                // What it writes over is read again: later in its block, in a later block, or
                // by the next iteration, which is handed nothing new in its place. The uses
                // that read it again, a bit a use: it is read where one of them runs.
                let block = self.buffers[with].reads.iter().filter(|read| *read > at);
                let carried = (self.carried.iter())
                    .filter(|(name, when)| {
                        first.get(name) == Some(&with)
                            && when > at
                            && (block_of(*at) == Some(0) || block_of(*when) == block_of(*at))
                    })
                    .map(|(_, when)| when);
                let later: Vec<u32> = block.chain(carried).copied().collect();
                // An iteration's block is the loop's first iteration or each of the others.
                let again = matches!(
                    &share.with,
                    Place::Carried(name)
                        if matches!(block_of(*at), Some(1 | 2)) && !around.contains_key(name)
                );
                if !later.is_empty() || again {
                    let message =
                        format!("`{kernel}` writes over a value the {what} reads after it");
                    let later = uses_of(later, used);
                    sound.push(quote! {
                        assert!(
                            !(#holds && (#again || Self::any_of(&Self::SELECTED, &#later))),
                            #message
                        );
                    });
                }
            }
            let in_place = share.kernel.is_some();
            shared.push(quote!((#value, #with, #holds, #in_place)));
        }
        let kernels = self.kernels;
        // A value is live over the uses from its write to its last read, and over each later
        // stretch it is read in: a bit a use.
        // Each stretch a value is live over, and the uses it is live over it where each runs:
        // from a write to itself, to each read of its block, and to the use it is live until;
        // and the stretches it is carried over. A value the body takes is written before its
        // first use.
        let mut stretches = Vec::new();
        for (value, held) in self.buffers.iter().enumerate() {
            let mut stretch = |from: u32, until: u32, needs: &[u32]| {
                if from <= until {
                    let needs = uses_of(needs.iter().copied(), used);
                    stretches.push(quote!((#value, #needs, #from, #until)));
                }
            };
            let taken = [(0, Vec::new())];
            let written: Vec<(u32, Vec<u32>)> =
                held.writes.iter().map(|w| (*w, vec![*w])).collect();
            let writes = match written.is_empty() {
                true => &taken[..],
                false => &written[..],
            };
            for (from, needs) in writes {
                stretch(*from, *from, needs);
                for read in &held.reads {
                    stretch(*from, *read, &[&needs[..], &[*read]].concat());
                }
                if let Some(until) = held.until {
                    stretch(*from, until, needs);
                }
            }
            for (from, until, needs) in &held.beyond {
                stretch(*from, *until, needs);
            }
        }
        let stretched = stretches.len();
        let held = self.buffers.iter().enumerate().map(|(value, held)| {
            let (ty, conditions) = (&held.ty, &held.held);
            quote! {
                (
                    <#ty as #kernels::Value>::ROWS.get()
                        * <#ty as #kernels::Value>::COLS.get()
                        * ::core::mem::size_of::<<#ty as #kernels::Value>::Elem>() as u64,
                    live[#value],
                    false #(|| #conditions)*,
                )
            }
        });
        let (values_held, values_shared) = (self.buffers.len(), shared.len());
        // The values it takes are the first listed, each where the body that wrote it placed
        // it.
        let given =
            (self.inputs.iter()).map(|(_, ty, _)| quote!(<#ty as #kernels::Placed>::AT.get()));
        let align = quote!(<D as #kernels::Device>::ALIGN);
        let placed = match self.inputs.is_empty() {
            true => quote!(Self::place(&Self::LAIN, &Self::SHARED, #align)),
            false => quote! {
                Self::place_among(&[#(#given),*], &Self::LAIN, &Self::SHARED, #align)
            },
        };
        // The values an output returns lie in no region: in the buffer of what a step
        // returns.
        let (answered, answers) = (&self.answered, self.answered.len());

        // Each kernel of each use: whether it runs, and every launch of it as the device's
        // compiler builds it.
        let launches: Vec<TokenStream> = (self.launches.iter())
            .flat_map(|(runs, stages)| {
                stages
                    .iter()
                    .map(move |stage| quote!((#runs, <#stage as #kernels::Kernel>::KEY)))
            })
            .collect();
        let launched = launches.len();
        let counted = (self.launches.iter()).map(|(runs, stages)| {
            let stages = stages.len();
            quote!((#runs, #stages))
        });
        let kernels_of = self.launches.len();

        // What each kernel reads and writes: a bit a value, 64 a word of as many words as
        // hold the body's values, and a bit a kind.
        let words = values_held.div_ceil(64).max(1);
        let set = |values: &[usize]| {
            let mut held = vec![0u64; words];
            for at in values {
                held[at / 64] |= 1 << (at % 64);
            }
            quote!([#(#held),*])
        };
        let mask =
            |bits: &mut dyn Iterator<Item = usize>| bits.fold(0u128, |mask, at| mask | 1 << at);
        let kind_of = |name: &String| (self.takes.iter()).position(|(taken, _)| taken == name);
        let mut accesses = Vec::new();
        for access in &self.accesses {
            let reads = (access.reads.iter()).filter_map(|place| match place {
                Place::Buffer(buffer) => Some(*buffer),
                Place::Carried(name) => first.get(name).copied(),
            });
            let reads = set(&reads.collect::<Vec<usize>>());
            let writes = set(&access.writes);
            let states = mask(&mut access.states.iter().filter_map(kind_of));
            let steps = mask(&mut access.steps.iter().filter_map(kind_of));
            let (at, runs) = (access.at, &access.runs);
            accesses.push(quote!((#at, #runs, #reads, #writes, #states, #steps)));
        }
        let accessed = accesses.len();
        // The first use of each block after the first: what runs there waits for the block
        // before it, and for the iteration before it.
        // A body that takes values lies in the region of the body that wrote them, whose
        // launches it follows: its own first use waits for them.
        let follows = usize::from(self.inputs.is_empty());
        let firsts = blocks.iter().skip(follows).map(|(from, _)| *from);

        let doc = match self.inputs.is_empty() {
            true => format!(
                "Where each value of `{name}` lies in its one region, at one instantiation: \
                 every offset and the region's size are consts."
            ),
            false => format!(
                "Where each value of `{name}` lies, at one instantiation, in the region of the \
                 forward whose values it takes: among those of them that are dead by then. \
                 Every offset is a const, and `PLACED.1` is where the last of its values ends."
            ),
        };
        let listed = match self.inputs.is_empty() {
            true => {
                "Every value that may lie in a buffer of its own, in the order they are \
                     first written: its size, the uses it is live over (a bit a use), and \
                     whether this instantiation has it."
            }
            false => {
                "The values it takes, then every value that may lie in a buffer of its \
                      own, in the order they are first written: its size, the uses it is live \
                      over (a bit a use), and whether this instantiation has it."
            }
        };
        let coloring = crate::color::functions(match self.inputs.is_empty() {
            true => crate::color::Region::Own,
            false => crate::color::Region::Taken,
        });
        let parsed = |source: &str, file: &str| {
            (source.parse::<TokenStream>()).map_err(|e| self.fail(format!("{file}: {e}")))
        };
        let selection = parsed(include_str!("selection.rs"), "selection.rs")?;
        // Which uses a kernel claims, every cover of every choice, and what is said where a
        // choice has no cover or two.
        if self.choices.len() > 128 {
            return Err(self.fail(format!(
                "`{name}` has {} choices: a {what} of at most 128 is covered",
                self.choices.len()
            )));
        }
        let claimed = (self.claims.iter().enumerate()).map(|(at, claims)| {
            let (word, bit) = (at / 64, at % 64);
            quote! {
                if #claims {
                    claims[#word] |= 1 << #bit;
                }
            }
        });
        let covers = self.covers.iter().map(|cover| {
            let Covers { choice, uses, cost } = cover;
            let uses = uses_of(uses.iter().copied(), used);
            quote!((#choice, #uses, #cost))
        });
        let covering = self.covers.len();
        let chosen = self.choices.iter().enumerate().map(|(choice, ops)| {
            let none = format!(
                "no kernels of this checkpoint, quant, weave and device cover {ops} of `{name}`"
            );
            let tied = format!(
                "two covers of {ops} of `{name}` cost the same at this checkpoint, quant, weave \
                 and device: the {what}'s objective does not say which runs"
            );
            quote! {
                assert!(none >> #choice & 1 == 0, #none);
                assert!(tied >> #choice & 1 == 0, #tied);
            }
        });
        let tables = &self.tables;
        // What a cut's tables are where the instantiation runs another: nothing is worked out
        // for it. Each instantiation evaluates every cut's tables, and runs one.
        let run = |of: TokenStream, otherwise: TokenStream| match among {
            None => of,
            Some(Among { cut, .. }) => {
                let generics = &self.generics;
                quote!(if Region::<#generics>::CUT == #cut { #of } else { #otherwise })
            }
        };
        let buffers = run(
            quote!({
                let stretches: [(usize, [u64; #used], u32, u32); #stretched] = [#(#stretches),*];
                let live = Self::lives::<#values_held, #used>(&stretches, &Self::SELECTED);
                [#(#held),*]
            }),
            quote!({ [(0, [0; #used], false); #values_held] }),
        );
        let placed = run(
            quote!({
                #(#sound)*
                #placed
            }),
            quote!({ ([0; #values_held], 0) }),
        );
        let barriers = run(
            quote!({
                Self::barriers(&Self::LIES, &Self::BUFFERS, &Self::ACCESSES, &[#(#firsts),*])
            }),
            quote!({ [0; #used] }),
        );
        let unrun = match among {
            None => "",
            Some(_) => " Of a cut the instantiation does not run: none.",
        };
        let listed = format!("{listed}{unrun}");
        let placing = format!("Each value's offset, and the region's size.{unrun}");
        let waiting = format!(
            "The uses that wait for what was launched before them, a bit a use: a use that \
             reads or writes what a launch since the last wait wrote, or writes what one \
             read, by where the values lie.{unrun}"
        );
        // The uses it runs: those of its covers, and none where the instantiation runs
        // another cut.
        let selected = match among {
            None => quote! {
                /// The uses this instantiation runs, a bit a use: of each choice, the cover of
                /// the least cost whose uses each have a kernel that claims them. A choice
                /// with no such cover, or two of the least cost, fails the build here.
                pub const SELECTED: [u64; #used] = {
                    let (uses, none, tied, _) =
                        Self::selected(&Self::COVERS, &Self::CLAIMS, &[0; #used]);
                    #(#chosen)*
                    uses
                };
            },
            Some(Among {
                cut,
                iteration: (from, to),
                uncut,
            }) => {
                let within = uses_of(*from..*to, used);
                let iteration = parsed(include_str!("iteration.rs"), "iteration.rs")?;
                let generics = &self.generics;
                quote! {
                    /// What this instantiation's kernels claim of the cut: of each choice, the
                    /// cover of the least cost whose uses each have a kernel that claims
                    /// them. Its uses (a bit a use), the choices with no such cover and those
                    /// with two of the least cost (a bit a choice), and what an iteration's
                    /// cost.
                    pub const CLAIMED: ([u64; #used], u128, u128, u64) =
                        Self::selected(&Self::COVERS, &Self::CLAIMS, &#within);
                    /// The cut as the instantiation chooses among the loop's: whether every
                    /// choice of it has a cover, what an iteration's cost, and an iteration's
                    /// uses however the loop is cut (a bit a use).
                    pub const COVERED: (bool, u64, u128) = (
                        Self::CLAIMED.1 == 0,
                        Self::CLAIMED.3,
                        Self::iteration(&Self::CLAIMED.0, #from, &[#(#uncut),*]),
                    );
                    /// The uses this instantiation runs, a bit a use: the cut's, where it is
                    /// the one the instantiation runs, and else none. A choice of the cut it
                    /// runs with no cover, or two of the least cost, fails the build here.
                    pub const SELECTED: [u64; #used] = if Region::<#generics>::CUT == #cut {
                        let (uses, none, tied, _) = Self::CLAIMED;
                        #(#chosen)*
                        uses
                    } else {
                        [0; #used]
                    };

                    #iteration
                }
            }
        };
        Ok(quote! {
            #[doc = #doc]
            pub struct #tables<#generics>(::core::marker::PhantomData<(#generics,)>);

            impl<#generics> #tables<#generics>
            where
                #bounds
            {
                /// The uses a kernel of this instantiation claims, a bit a use.
                pub const CLAIMS: [u64; #used] = {
                    let mut claims = [0u64; #used];
                    #(#claimed)*
                    claims
                };
                /// Every cover of every choice, a choice's covers together: the choice, its
                /// uses (a bit a use), and what the objective costs it.
                pub const COVERS: [(u32, [u64; #used], u64); #covering] = [#(#covers),*];
                #selected
                #[doc = #listed]
                pub const BUFFERS: [(u64, [u64; #used], bool); #values_held] = #buffers;
                /// The values as the region holds them: each but those the output returns,
                /// which lie in the buffer of what a step returns.
                pub const LAIN: [(u64, [u64; #used], bool); #values_held] = {
                    let returned: [usize; #answers] = [#(#answered),*];
                    let (mut lain, mut at) = (Self::BUFFERS, 0);
                    while at < #answers {
                        lain[returned[at]].2 = false;
                        at += 1;
                    }
                    lain
                };
                /// Where each value lies among them all: in the region, and a value the
                /// output returns past the region's end, one after another, as they lie in a
                /// buffer of their own that no value of the region shares a byte with.
                pub const LIES: [u64; #values_held] = {
                    let returned: [usize; #answers] = [#(#answered),*];
                    let (mut lies, mut end) = Self::PLACED;
                    let mut at = 0;
                    while at < #answers {
                        lies[returned[at]] = end;
                        end += Self::BUFFERS[returned[at]].0;
                        at += 1;
                    }
                    lies
                };
                /// The values that lie in one buffer: one written in place over another by the
                /// kernel that runs, or one name carried around the loop. Each is the value,
                /// the one it lies with, whether it does at this instantiation, and whether a
                /// kernel writes it there.
                pub const SHARED: [(usize, usize, bool, bool); #values_shared] = [#(#shared),*];
                #[doc = #placing]
                pub const PLACED: ([u64; #values_held], u64) = #placed;
                /// Every launch of every kernel of every use, in order: whether this
                /// instantiation runs it, and what the device's compiler builds it from. What
                /// a build compiles is the ones that run.
                pub const LAUNCHES: [(bool, #kernels::Key); #launched] = [#(#launches),*];
                /// Where each kernel's pipelines are among those of the launches that run, and
                /// last how many those are.
                pub const PLACES: [usize; #kernels_of + 1] = {
                    let kernels: [(bool, usize); #kernels_of] = [#(#counted),*];
                    let mut places = [0usize; #kernels_of + 1];
                    let mut at = 0;
                    while at < #kernels_of {
                        places[at + 1] = places[at] + if kernels[at].0 { kernels[at].1 } else { 0 };
                        at += 1;
                    }
                    places
                };
                /// What each kernel of each use reads and writes: its use, whether it runs,
                /// the values it reads and those it writes (a bit a value), the kinds it reads
                /// and those it steps (a bit a kind).
                pub const ACCESSES: [(u32, bool, [u64; #words], [u64; #words], u128, u128);
                    #accessed] =
                    [#(#accesses),*];
                #[doc = #waiting]
                pub const BARRIERS: [u64; #used] = #barriers;

                #selection

                #coloring
            }
        })
    }
}
