// SPDX-License-Identifier: Apache-2.0
//! A body of ops as launches: what `forward!` and `output!` share. A body's ops are covered by
//! the inventory's claims; each use becomes a launch of the kernels that claim it, each under
//! its `REQUIRES`, and each value they write a type, with where it lies in the region.

use std::collections::{HashMap, HashSet};

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{Error, Ident, Result};

use crate::checkpoint::type_name;
use crate::cover::{self, Covered, Name, Pattern, Src, Use};
use crate::kernel::{Arg, Decl, Op, Reads, Statement};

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
    /// The `REQUIRES` of the kernels that write it: the instantiation has it under any.
    pub(crate) held: Vec<TokenStream>,
    /// The use that writes it, and the uses that read it.
    pub(crate) written: u32,
    pub(crate) reads: Vec<u32>,
    /// The use it is live until whatever reads it: its block's last, for a value carried on.
    pub(crate) until: u32,
    /// The stretches of later blocks it is read over.
    pub(crate) beyond: Vec<(u32, u32)>,
}

/// Where a value written in place lies: in a value's buffer, or in that of a value the block
/// before the loop named.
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

/// A body being emitted, and what its launches name.
pub(crate) struct Body<'a> {
    /// Where its errors point, and what it is called in them: a forward, or an output.
    pub(crate) span: Span,
    pub(crate) what: &'static str,
    /// The target's kernels crate.
    pub(crate) kernels: &'a syn::Path,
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
    pub(crate) after: Vec<(usize, usize)>,
    /// Each read of a value the block before the loop named: its name, and the use that reads.
    pub(crate) carried: Vec<(Name, u32)>,
    /// The uses emitted so far.
    pub(crate) clock: u32,
    /// The wave each use is in: the uses between two fences, which touch nothing of one
    /// another's. A value is live over waves, so two that are live in one wave never share
    /// bytes.
    pub(crate) waves: Vec<u32>,
}

/// What a use reads or writes, as far as another use's touching it matters.
#[derive(Clone, PartialEq)]
enum Touch {
    /// A value of the region.
    Buffer(usize),
    /// A value an earlier block named.
    Carried(Name),
    /// A state, or a step's value, of the kind named.
    State(String),
}

impl Touch {
    fn of(place: &Place) -> Self {
        match place {
            Place::Buffer(buffer) => Self::Buffer(*buffer),
            Place::Carried(name) => Self::Carried(name.clone()),
        }
    }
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

    /// The value the body takes that a name is, where it is one.
    fn input(&self, name: &Name) -> Option<&(String, Ident, usize)> {
        let [only] = name.path.as_slice() else {
            return None;
        };
        (self.inputs.iter()).find(|(input, _, _)| name.at.is_none() && input == only)
    }

    /// The type of a value of the body's own.
    fn value(&self, ty: &Ident) -> TokenStream {
        let generics = &self.generics;
        quote!(#ty<#generics>)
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
                Ok(self.value(&ty))
            }
            (Reads::Value, Src::Name(name)) => {
                let dotted = name.path.join(".");
                let span = self.span;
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
            (Reads::Scalar, _) => Err(self.fail(format!(
                "{at} is a scalar: a fact of the checkpoint, or a number"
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
        // What the uses since the last fence read and wrote. A block begins behind a fence: it
        // follows another block, or itself around a loop.
        let (mut wave_reads, mut wave_writes): (Vec<Touch>, Vec<Touch>) = (Vec::new(), Vec::new());
        let mut begins = true;
        for alternatives in &uses {
            let now = self.clock;
            self.clock += 1;
            // What this use touches, whichever of its alternatives claims it.
            let (mut reads_now, mut writes_now): (Vec<Touch>, Vec<Touch>) =
                (Vec::new(), Vec::new());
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
                // The kind of each state operand.
                let mut kinds: HashMap<String, String> = HashMap::new();
                for (operand, reads) in decl.reads()? {
                    if let Reads::State { kind, .. } = &reads {
                        reads_now.push(Touch::State(kind.clone()));
                        kinds.insert(operand.clone(), kind.clone());
                    }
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
                                reads_now.push(Touch::Buffer(buffer));
                                places.insert(operand, Place::Buffer(buffer));
                            }
                        }
                        Src::Name(name) if earlier.contains_key(name) => {
                            self.carried.push((name.clone(), now));
                            reads_now.push(Touch::Carried(name.clone()));
                            places.insert(operand, Place::Carried(name.clone()));
                        }
                        Src::Name(name) if self.input(name).is_some() => {
                            let buffer = self.input(name).map_or(0, |(_, _, buffer)| *buffer);
                            self.buffers[buffer].reads.push(now);
                            reads_now.push(Touch::Buffer(buffer));
                            places.insert(operand, Place::Buffer(buffer));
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
                                ty: self.value(&ty),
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
                        false => {
                            let value = self.value(&ty);
                            shapes.push(quote!(
                                ::scratchy_inference::kernel::same::<#shape, #value>()
                            ));
                        }
                    }
                    args.push(self.value(&ty));
                }
                let mut scratch = Vec::new();
                for value in decl.scratch() {
                    let shape = decl.shape_ident(&value);
                    let shape = quote!(#module::#shape<#(#read),*>);
                    let ty = format_ident!("{tag}{first}{}", decl.shape_ident(&value));
                    self.buffers.push(Held {
                        ty: self.value(&ty),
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
                    args.push(self.value(&ty));
                }
                writes_now.extend(own.iter().map(|(_, buffer)| Touch::Buffer(*buffer)));
                // A state it steps, or writes a buffer of, is written.
                let stepped_here = decl.steps().into_iter().map(|(_, operand)| operand);
                for operand in stepped_here.chain(decl.writes_stores()?) {
                    if let Some(kind) = kinds.get(&operand) {
                        writes_now.push(Touch::State(kind.clone()));
                    }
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
                                     no value of the {}'s",
                                    decl.name, self.what
                                )));
                            }
                        },
                    };
                    writes_now.push(Touch::of(&with));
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
            // It runs with the uses since the last fence unless it reads what one of them
            // wrote, or writes what one of them read or wrote.
            let meets = |a: &[Touch], b: &[Touch]| a.iter().any(|touch| b.contains(touch));
            let fenced = begins
                || meets(&reads_now, &wave_writes)
                || meets(&writes_now, &wave_writes)
                || meets(&writes_now, &wave_reads);
            begins = false;
            let wave = match (self.waves.last(), fenced) {
                (None, _) => 0,
                (Some(wave), true) => wave + 1,
                (Some(wave), false) => *wave,
            };
            self.waves.push(wave);
            if fenced {
                wave_reads.clear();
                wave_writes.clear();
            }
            wave_reads.extend(reads_now);
            wave_writes.extend(writes_now);
            let fence =
                fenced.then(|| quote!(::scratchy_inference::kernel::Launch::fence(launcher);));
            body.push(quote! {
                const {
                    assert!(0 #(+ #held as u32)* == 1, #message);
                    #(#agree)*
                }
                #fence
                #(if #held { #calls })*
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
    /// extents as its kernel shapes it, and where it lies in the region. `bounds` is what the
    /// body's generics are bound by.
    pub(crate) fn values(&self, bounds: &TokenStream) -> TokenStream {
        let generics = &self.generics;
        let own = self.scratch.iter().map(|(ty, shape, buffer)| {
            let doc = "A value of a kernel's own, as the kernel shapes it.".to_string();
            (ty, shape, doc, buffer)
        });
        let written =
            (self.values.iter()).map(|(ty, shape, doc, buffer)| (ty, shape, doc.clone(), buffer));
        let values = written.chain(own).map(|(ty, shape, doc, buffer)| {
            quote! {
                #[doc = #doc]
                pub struct #ty<#generics>(::core::marker::PhantomData<(#generics,)>);

                impl<#generics> ::scratchy_inference::kernel::Value for #ty<#generics>
                where
                    #bounds
                {
                    type Elem = <#shape as ::scratchy_inference::kernel::Value>::Elem;
                    const ROWS: ::scratchy_inference::Extent =
                        <#shape as ::scratchy_inference::kernel::Value>::ROWS;
                    const COLS: ::scratchy_inference::Extent =
                        <#shape as ::scratchy_inference::kernel::Value>::COLS;
                }

                impl<#generics> #ty<#generics> {
                    /// Which of the region's values it is.
                    pub const BUFFER: usize = #buffer;
                }

                impl<#generics> ::scratchy_inference::kernel::Placed for #ty<#generics>
                where
                    #bounds
                {
                    const AT: ::scratchy_inference::state::Bytes =
                        Region::<#generics>::PLACED.offsets[#buffer];
                }

                impl<#generics> ::scratchy_inference::kernel::Operand for #ty<#generics>
                where
                    #bounds
                {
                    type Of = ();

                    fn bind<B: ::scratchy_inference::kernel::Bind>(
                        binds: &mut B,
                        index: ::scratchy_inference::kernel::Index,
                        (): (),
                    ) {
                        binds.value(index, <Self as ::scratchy_inference::kernel::Placed>::AT);
                    }
                }
            }
        });
        quote!(#(#values)*)
    }

    /// The region `Region`: every value that may lie in a buffer of its own, the values that
    /// share one, and where each lies. `first` is which value each name the block before a
    /// loop named is, `blocks` each block's uses, and `around` the values an iteration hands
    /// the next. A body that takes values another wrote places its own among them.
    pub(crate) fn region(
        &self,
        name: &str,
        bounds: &TokenStream,
        first: &HashMap<Name, usize>,
        blocks: &[(u32, u32)],
        around: &HashMap<Name, usize>,
    ) -> Result<TokenStream> {
        let (generics, what) = (&self.generics, self.what);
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
                // by the next iteration, which is handed nothing new in its place.
                let later = self.buffers[with].reads.iter().any(|read| read > at)
                    || (self.carried.iter()).any(|(name, when)| {
                        first.get(name) == Some(&with)
                            && when > at
                            && (block_of(*at) == Some(0) || block_of(*when) == block_of(*at))
                    });
                let again = matches!(
                    &share.with,
                    Place::Carried(name) if block_of(*at) == Some(1) && !around.contains_key(name)
                );
                if later || again {
                    let message =
                        format!("`{kernel}` writes over a value the {what} reads after it");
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
        let held = self.buffers.iter().map(|held| {
            let until = (held.reads.iter().copied())
                .chain([held.written, held.until])
                .max()
                .unwrap_or(held.written);
            // Live over waves: the uses of one wave run together.
            let spans = std::iter::once((held.written, until))
                .chain(held.beyond.iter().copied())
                .map(|(from, until)| {
                    let (from, until) = (self.waves[from as usize], self.waves[until as usize]);
                    quote!(::scratchy_inference::color::Span { from: #from, until: #until })
                });
            let (ty, conditions) = (&held.ty, &held.held);
            quote!(::scratchy_inference::color::Buffer {
                bytes: ::scratchy_inference::kernel::bytes::<#ty>(),
                live: &[#(#spans),*],
                held: false #(|| #conditions)*,
            })
        });
        let (values_held, values_shared) = (self.buffers.len(), shared.len());
        // The values it takes are the first listed, each where the body that wrote it placed
        // it.
        let given = self
            .inputs
            .iter()
            .map(|(_, ty, _)| quote!(<#ty as ::scratchy_inference::kernel::Placed>::AT));
        let placed = match self.inputs.is_empty() {
            true => quote! {
                ::scratchy_inference::color::place(
                    &Self::BUFFERS,
                    &Self::SHARED,
                    ::scratchy_inference::color::ALIGN,
                )
            },
            false => quote! {
                ::scratchy_inference::color::place_among(
                    &[#(#given),*],
                    &Self::BUFFERS,
                    &Self::SHARED,
                    ::scratchy_inference::color::ALIGN,
                )
            },
        };
        let doc = match self.inputs.is_empty() {
            true => format!(
                "Where each value of `{name}` lies in its one region, at one instantiation: \
                 every offset and the region's size are consts."
            ),
            false => format!(
                "Where each value of `{name}` lies, at one instantiation, in the region of the \
                 forward whose values it takes: among those of them that are dead by then. \
                 Every offset is a const, and `PLACED.region` is where the last of its values \
                 ends."
            ),
        };
        let listed = match self.inputs.is_empty() {
            true => {
                "Every value that may lie in a buffer of its own, in the order they are \
                     first written: its size, the uses it is live over, and whether this \
                     instantiation has it."
            }
            false => {
                "The values it takes, then every value that may lie in a buffer of its \
                      own, in the order they are first written: its size, the uses it is live \
                      over, and whether this instantiation has it."
            }
        };
        Ok(quote! {
            #[doc = #doc]
            pub struct Region<#generics>(::core::marker::PhantomData<(#generics,)>);

            impl<#generics> Region<#generics>
            where
                #bounds
            {
                #[doc = #listed]
                pub const BUFFERS: [::scratchy_inference::color::Buffer; #values_held] =
                    [#(#held),*];
                /// The values that lie in one buffer: one written in place over another by the
                /// kernel that runs, or one name carried around the loop.
                pub const SHARED: [::scratchy_inference::color::Shared; #values_shared] =
                    [#(#shared),*];
                /// Each value's offset, and the region's size.
                pub const PLACED: ::scratchy_inference::color::Colored<#values_held> = {
                    #(#sound)*
                    #placed
                };
            }
        })
    }
}
