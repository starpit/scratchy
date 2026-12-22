// SPDX-License-Identifier: Apache-2.0
//! `kernel!`: one kernel's own facts.
//!
//! ```text
//! kernel! {
//!     rmsnorm in "rmsnorm",
//!     symbols: {
//!         (elem(x), elem(w)) = (f16, f16) => rmsnorm_f16_s_f16_specialized,
//!         (elem(x), elem(w)) = (bf16, bf16) => rmsnorm_bf16_s_bf16_specialized,
//!     },
//!     claims: { y = rmsnorm(x, w, eps = eps) },
//!     const: {
//!         RMSNORM_M = rows(x),
//!         RMSNORM_HIDDEN_SIZE = cols(x),
//!         RMSNORM_EPS = eps,
//!         RMSNORM_WEIGHT_OFFSET = 0.0,
//!         RMSNORM_THREADS = min(D::MAX_THREADS, round_up(cols(x), D::SIMD)),
//!     },
//!     bind: { output = write y, input = read x, weight = read w },
//!     grid: [rows(x), 1, 1] of [RMSNORM_THREADS, 1, 1],
//! }
//! ```
//!
//! Nothing parses a kernel's source: the declaration is the kernel's facts. The grammar is no
//! target's. `in "rmsnorm"` names the library the kernel is in, a source file of its target's
//! kernels (a Metal shader, a Triton module), and each name of a symbol, a constant or a buffer
//! is the one that source gives it.
//!
//! - **`claims`** is the subtree it claims: one or more statements `out = op(…)`, `;` between
//!   them. An argument is an operand's name or a nested `op(…)`; a later statement may read a
//!   value an earlier one writes. `r = add(a, b); y = rmsnorm(r, w, eps = eps)` claims an add
//!   and the norm of its sum, and writes both. A positional operand is a value
//!   (`scratchy_inference::kernel::Value`), a keyword one a scalar (`…::Scalar`).
//! - **`shape`**, optional: `y = [rows, cols] of elem(x)` states a written value's extents and
//!   whose element it has; `of f32` (or `u32`, `i8`) states the element itself. A value with
//!   none has the shape and element of its op's first argument.
//! - **`symbols`** picks the symbol by the elements of the operands named on the left; the
//!   elements on the right are `f16`, `bf16` (`half`'s), `f32`, `u32`, `i32`, `i8` or `u8`. A
//!   source that states a symbol per count picks by it too: `(elem(q), kv.keys[1]) = (bf16, 64)
//!   => …_bd64` is the symbol at a head of 64. A use no line states has no symbol, and the
//!   kernel does not claim it.
//! - **`const`** lists the constants of the kernel's source, each under the name the source
//!   reads it by. A float literal, a scalar operand, `float(n)` or arithmetic on one of them is
//!   a float constant; `true` or `false` is a boolean; anything else is an unsigned integer.
//!   `NAME: int = …` states the kind where the source reads another (`int`, `uint`, `float`,
//!   `bool`). `NAME: uint = unset` is a constant of the source this kernel leaves unset: the
//!   source reads its `NAME_SET` as false.
//! - **`bind`** lists the buffers the kernel binds, each with its role: `read x`, `write y`, or
//!   `write y in x` for a value written in place, in `x`'s buffer. `read a + b` is one buffer the
//!   kernel reads two operands from, `b` directly after `a`. A buffer's name is its parameter's
//!   in the kernel's signature, and its place there is one past the buffer before it, from 0;
//!   `name @ 16 = …` states the place where the signature skips.
//! - **`grid`** is the launch: `[x, y, z]`, the instances of the kernel it runs along each axis,
//!   and after `of` the lanes each instance runs (`[rows(x), 1, 1] of [THREADS, 1, 1]`: one
//!   group of `THREADS` threads a row). An axis left out is 1, and a kernel whose instance is
//!   one program states no lanes: `grid: [1]`.
//! - **`state`**, optional: `kv: path::Kv` says the operand `kv` is of the kind `Kv`, as
//!   `state!` declares it: a state, or a value the host writes each step (`positions:
//!   path::Positions`). `kv: path::Kv => next` also says the claim's `next` is that state a step
//!   on, in the same buffers. The path is the target's own, where it states the buffers it
//!   holds the kind in (`state! { stores of … }`). The kernel binds those buffers by the names
//!   that declaration gives them, `read kv.keys.codes` or `write next.keys.codes`, each the
//!   type `state!` emits for it (`KvKeysCodes`), and a part held in one buffer by the part
//!   alone, `read positions.at`: a kind with no such buffer does not compile here. In an
//!   expression `kv.keys[1]` is an extent of a part and `kv.page` a unit of its paging. The
//!   kernel's type takes what the kind is woven with (`KvAt: KvFacts`) where a value operand's
//!   type would stand, and its `STORES` lists each buffer it binds.
//! - **`requires`**, optional: a condition of the use under which the kernel claims it.
//! - **`scratch`**, optional: `partials = [rows, cols] of f32` is a value of the kernel's own,
//!   outside the claim, which one of its launches writes and a later one reads.
//! - **`then`**, optional and repeatable: `then: { symbols: {…}, const: {…}, bind: {…}, grid: … }`
//!   is a further launch toward the claim, run directly after the one before it: another kernel
//!   of the same library, or with `then in "attention": {…}` of another, with its own symbol,
//!   constants, buffers and grid. It reads what the launches before it wrote.
//! - **Expressions:** `rows(v)` and `cols(v)` of a value operand, a scalar operand by its name,
//!   an earlier constant by its name, `D::FACT` of the device (the crate's `Device` trait),
//!   integers and floats, `float(n)` (a count as a float), `rsqrt(n)` (a float, one over its
//!   root), `+ - * / %`, comparisons with `&&` and `||`, `min`, `max`, `round_up`, `div_ceil`,
//!   `next_power_of_two` and `clamp`, a name in capitals (a const of the declaration's own
//!   file), and any other function, a `const fn` of that file.
//!
//! It emits, for `rmsnorm`:
//! - the type `Rmsnorm<X, W, Eps, Y, D>`, the kernel at one use, generic over the types of the
//!   operands it reads (in the claim's order), the values it writes, and the device. It
//!   implements `scratchy_inference::kernel::Kernel`, the kernel's entry in the claim inventory:
//!   its key (library, symbol, constants), grid, whether it claims the use (every launch
//!   states a symbol for the use's elements, and the use meets `requires`), and each buffer's
//!   operand and role, all consts computed from those types;
//! - the type `RmsnormY<X, W, Eps>`, the shape of the value it writes as a function of what it
//!   reads: the caller's value takes its element and extents from it;
//! - the function `rmsnorm`, generic the same way, which launches that use on a
//!   `scratchy_inference::kernel::Launch`;
//! - for a kernel with a `then`, the type `<Name>Then` of its second launch (`<Name>Then3` of
//!   its third, and so on), generic the same way, which the function launches after the one
//!   before it.

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{Error, Expr, Ident, Lit, LitStr, Result, Token, braced, bracketed, parenthesized};

use crate::checkpoint::type_name;

/// One operand of the claim.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Operand {
    Value,
    Scalar,
    /// A state, of the kind the declaration's `state` names.
    State,
}

/// `kv: Kv => next`: the operand `kv` is a state of the kind `Kv`, and the claim's `next` is
/// that state a step on, in the same buffers.
struct StateOf {
    operand: Ident,
    kind: syn::Path,
    next: Option<Ident>,
}

impl StateOf {
    /// The kind's path with its last name replaced.
    fn beside(&self, name: &str) -> syn::Path {
        let mut path = self.kind.clone();
        let last = path.segments.last_mut().expect("a path has a segment");
        last.ident = Ident::new(name, last.ident.span());
        path
    }

    fn kind_name(&self) -> String {
        let last = self.kind.segments.last().expect("a path has a segment");
        last.ident.to_string()
    }

    /// The trait of what the state is woven with, as `state!` names it.
    fn facts(&self) -> syn::Path {
        self.beside(&format!("{}Facts", self.kind_name()))
    }

    /// A buffer's type, as `state!` names it. A part held in one buffer is named alone.
    fn store(&self, part: &Ident, store: Option<&Ident>) -> syn::Path {
        let part = type_name(&part.to_string());
        let store = store.map_or(String::new(), |store| type_name(&store.to_string()));
        self.beside(&format!("{}{part}{store}", self.kind_name()))
    }
}

fn parse_states(input: ParseStream) -> Result<Vec<StateOf>> {
    let mut states = Vec::new();
    while !input.is_empty() {
        let operand: Ident = input.parse()?;
        input.parse::<Token![:]>()?;
        let kind: syn::Path = input.parse()?;
        let next = match input.peek(Token![=>]) {
            true => {
                input.parse::<Token![=>]>()?;
                Some(input.parse()?)
            }
            false => None,
        };
        states.push(StateOf {
            operand,
            kind,
            next,
        });
        if !input.is_empty() {
            input.parse::<Token![,]>()?;
        }
    }
    Ok(states)
}

struct Symbols {
    /// What picks the symbol: each an operand's element, or a count of the use.
    of: Vec<Picked>,
    /// Each arm: an element's name or a count for each, then the symbol.
    arms: Vec<(Vec<Pick>, Ident)>,
}

/// What a symbol is picked by.
enum Picked {
    /// `elem(x)`: an operand's element.
    Elem(Ident),
    /// Any other expression: a count of the use.
    Count(Expr),
}

/// One arm's value of a [`Picked`].
enum Pick {
    Elem(Ident),
    Count(syn::LitInt),
}

/// An op of the claimed subtree, over operands and nested ops.
#[derive(Clone)]
pub(crate) struct Op {
    pub name: Ident,
    pub args: Vec<Arg>,
    pub kwargs: Vec<(Ident, Arg)>,
}

#[derive(Clone)]
pub(crate) enum Arg {
    Named(Ident),
    Nested(Op),
}

/// One statement of the claim: the value an op writes.
#[derive(Clone)]
pub(crate) struct Statement {
    pub writes: Ident,
    pub op: Op,
}

/// A buffer's role.
enum Role {
    Read,
    /// Read from the buffer of the operand named, directly after it.
    ReadAfter(Ident),
    Write,
    /// Written in the buffer of the operand named.
    WriteIn(Ident),
}

struct Bind {
    buffer: Ident,
    /// The buffer index of the kernel's signature.
    index: u32,
    role: Role,
    operand: Ident,
    /// `operand.part.store`: the buffer of a state it binds, where the operand is one.
    store: Option<(Ident, Option<Ident>)>,
}

/// `y = [rows, cols] of elem(x)`: a written value's extents and whose element it has.
struct Shape {
    value: Ident,
    rows: Expr,
    cols: Expr,
    elem: ElemOf,
}

/// A stated element: an operand's, or the type itself.
enum ElemOf {
    Operand(Ident),
    Type(Ident),
}

fn parse_shapes(input: ParseStream) -> Result<Vec<Shape>> {
    let mut shapes = Vec::new();
    while !input.is_empty() {
        let value: Ident = input.parse()?;
        input.parse::<Token![=]>()?;
        let extents = exprs(input)?;
        let [rows, cols] = <[Expr; 2]>::try_from(extents)
            .map_err(|_| Error::new(value.span(), "a shape is `[rows, cols] of elem(x)`"))?;
        let of: Ident = input.parse()?;
        if of != "of" {
            return Err(Error::new(of.span(), "expected `[rows, cols] of elem(x)`"));
        }
        let elem = match input.parse::<Expr>()? {
            Expr::Path(p) if p.path.get_ident().is_some() => {
                ElemOf::Type(p.path.segments[0].ident.clone())
            }
            other => ElemOf::Operand(elem_of(&other)?),
        };
        shapes.push(Shape {
            value,
            rows,
            cols,
            elem,
        });
        if !input.is_empty() {
            input.parse::<Token![,]>()?;
        }
    }
    Ok(shapes)
}

/// One constant of a kernel's source.
struct Const {
    name: Ident,
    /// The kind it states: `int`, `uint`, `float` or `bool`.
    kind: Option<Ident>,
    /// Its value, or none where the kernel leaves it unset.
    value: Option<Expr>,
}

/// One launch: a kernel of the library, with its constants, buffers and grid.
struct Stage {
    library: LitStr,
    symbols: Symbols,
    constants: Vec<Const>,
    binds: Vec<Bind>,
    instances: Vec<Expr>,
    lanes: Vec<Expr>,
}

pub(crate) struct Decl {
    pub name: Ident,
    /// The module it is declared in, from the root of the sources it was read from. Empty for a
    /// declaration parsed alone.
    pub module: Vec<String>,
    library: LitStr,
    pub claim: Vec<Statement>,
    /// The operands it reads, in the claim's order.
    operands: Vec<(Ident, Operand)>,
    requires: Option<Expr>,
    /// The shapes it states of the values it writes.
    shapes: Vec<Shape>,
    /// The values of its own that one launch writes and a later one reads.
    scratch: Vec<Ident>,
    /// Which of its operands are states.
    states: Vec<StateOf>,
    /// Its launches, in order: the first, then each `then`.
    stages: Vec<Stage>,
}

/// The parts of a launch, as a declaration or its `then` states them.
#[derive(Default)]
struct StageParts {
    symbols: Option<Symbols>,
    constants: Option<Vec<Const>>,
    binds: Option<Vec<Bind>>,
    grid: Option<(Vec<Expr>, Vec<Expr>)>,
}

impl StageParts {
    /// Parse `key`'s value if it is a part of a launch; whether it was.
    fn take(&mut self, key: &Ident, input: ParseStream) -> Result<bool> {
        let twice = |set: bool| match set {
            true => Err(Error::new(key.span(), format!("`{key}` is stated twice"))),
            false => Ok(()),
        };
        match key.to_string().as_str() {
            "symbols" => {
                twice(self.symbols.is_some())?;
                let body;
                braced!(body in input);
                self.symbols = Some(parse_symbols(&body)?);
            }
            "const" => {
                twice(self.constants.is_some())?;
                let body;
                braced!(body in input);
                self.constants = Some(parse_constants(&body)?);
            }
            "bind" => {
                twice(self.binds.is_some())?;
                let body;
                braced!(body in input);
                self.binds = Some(parse_binds(&body)?);
            }
            "grid" => {
                twice(self.grid.is_some())?;
                let instances = axes(key, exprs(input)?)?;
                // A kernel whose instance is one program states no lanes.
                let lanes = match input.peek(Ident) {
                    true => {
                        let of: Ident = input.parse()?;
                        if of != "of" {
                            return Err(Error::new(of.span(), "expected `[instances] of [lanes]`"));
                        }
                        exprs(input)?
                    }
                    false => Vec::new(),
                };
                self.grid = Some((instances, axes(key, lanes)?));
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn stage(self, at: &Ident, library: LitStr) -> Result<Stage> {
        let need = |what: &str| Error::new(at.span(), format!("`{at}` states no `{what}`"));
        let (instances, lanes) = self.grid.ok_or_else(|| need("grid"))?;
        Ok(Stage {
            library,
            symbols: self.symbols.ok_or_else(|| need("symbols"))?,
            constants: self.constants.ok_or_else(|| need("const"))?,
            binds: self.binds.ok_or_else(|| need("bind"))?,
            instances,
            lanes,
        })
    }
}

/// A key of a declaration: an identifier, or `const`.
fn parse_key(input: ParseStream) -> Result<Ident> {
    let (key, within) = parse_key_in(input)?;
    match within {
        Some(library) => Err(Error::new(
            library.span(),
            format!("`{key}` is in the kernel's library: only a `then` names another"),
        )),
        None => Ok(key),
    }
}

/// A key, and the library it names: `then in "attention":`.
fn parse_key_in(input: ParseStream) -> Result<(Ident, Option<LitStr>)> {
    let key = match input.peek(Token![const]) {
        true => {
            let kw: Token![const] = input.parse()?;
            Ident::new("const", kw.span)
        }
        false => input.parse()?,
    };
    let within = match input.peek(Token![in]) {
        true => {
            input.parse::<Token![in]>()?;
            Some(input.parse()?)
        }
        false => None,
    };
    input.parse::<Token![:]>()?;
    Ok((key, within))
}

fn parse_constants(body: ParseStream) -> Result<Vec<Const>> {
    let mut found: Vec<Const> = Vec::new();
    while !body.is_empty() {
        let constant: Ident = body.parse()?;
        if found.iter().any(|seen| seen.name == constant) {
            return Err(Error::new(
                constant.span(),
                format!("`{constant}` is stated twice"),
            ));
        }
        let kind: Option<Ident> = match body.peek(Token![:]) {
            true => {
                body.parse::<Token![:]>()?;
                Some(body.parse()?)
            }
            false => None,
        };
        body.parse::<Token![=]>()?;
        let value: Expr = body.parse()?;
        let unset = matches!(&value, Expr::Path(p) if p.path.is_ident("unset"));
        if unset && kind.is_none() {
            return Err(Error::new(
                constant.span(),
                format!("`{constant}` is unset: state its kind, `{constant}: uint = unset`"),
            ));
        }
        found.push(Const {
            name: constant,
            kind,
            value: (!unset).then_some(value),
        });
        if !body.is_empty() {
            body.parse::<Token![,]>()?;
        }
    }
    Ok(found)
}

/// `elem(x)` → `x`.
fn elem_of(e: &Expr) -> Result<Ident> {
    match picked(e) {
        Picked::Elem(operand) => Ok(operand),
        Picked::Count(_) => Err(Error::new_spanned(e, "expected `elem(<operand>)`")),
    }
}

fn picked(e: &Expr) -> Picked {
    if let Expr::Call(call) = e
        && let Expr::Path(func) = &*call.func
        && func.path.is_ident("elem")
        && let Some(Expr::Path(arg)) = call.args.first()
        && call.args.len() == 1
        && let Some(operand) = arg.path.get_ident()
    {
        return Picked::Elem(operand.clone());
    }
    Picked::Count(e.clone())
}

fn parse_symbols(input: ParseStream) -> Result<Symbols> {
    let mut symbols = Symbols {
        of: Vec::new(),
        arms: Vec::new(),
    };
    let mut stated: Option<String> = None;
    while !input.is_empty() {
        let lhs: Expr = input.parse()?;
        let of: Vec<Picked> = match &lhs {
            Expr::Tuple(t) => t.elems.iter().map(picked).collect(),
            other => vec![picked(other)],
        };
        let spelled = quote!(#lhs).to_string();
        match &stated {
            None => {
                symbols.of = of;
                stated = Some(spelled);
            }
            Some(first) if *first != spelled => {
                return Err(Error::new_spanned(
                    &lhs,
                    "every arm picks by the same elements and counts",
                ));
            }
            Some(_) => {}
        }
        input.parse::<Token![=]>()?;
        let pick = |input: ParseStream| -> Result<Pick> {
            match input.peek(syn::LitInt) {
                true => Ok(Pick::Count(input.parse()?)),
                false => Ok(Pick::Elem(input.parse()?)),
            }
        };
        let picks: Vec<Pick> = if input.peek(syn::token::Paren) {
            let inner;
            parenthesized!(inner in input);
            Punctuated::<Pick, Token![,]>::parse_terminated_with(&inner, pick)?
                .into_iter()
                .collect()
        } else {
            vec![pick(input)?]
        };
        let fits = picks.len() == symbols.of.len()
            && (picks.iter().zip(&symbols.of)).all(|pair| {
                matches!(
                    pair,
                    (Pick::Elem(_), Picked::Elem(_)) | (Pick::Count(_), Picked::Count(_))
                )
            });
        if !fits {
            return Err(Error::new_spanned(
                &lhs,
                "an arm states an element for each `elem(..)` and a count for each other",
            ));
        }
        input.parse::<Token![=>]>()?;
        symbols.arms.push((picks, input.parse()?));
        if !input.is_empty() {
            input.parse::<Token![,]>()?;
        }
    }
    Ok(symbols)
}

/// An argument: a name, or a nested `op(…)`.
fn parse_arg(input: ParseStream) -> Result<Arg> {
    let name: Ident = input.parse()?;
    match input.peek(syn::token::Paren) {
        true => Ok(Arg::Nested(parse_op(name, input)?)),
        false => Ok(Arg::Named(name)),
    }
}

/// `name(a, op(b), key = s)`, after its name.
fn parse_op(name: Ident, input: ParseStream) -> Result<Op> {
    let args;
    parenthesized!(args in input);
    let mut op = Op {
        name,
        args: Vec::new(),
        kwargs: Vec::new(),
    };
    while !args.is_empty() {
        if args.peek(Ident) && args.peek2(Token![=]) && !args.peek2(Token![==]) {
            let key: Ident = args.parse()?;
            args.parse::<Token![=]>()?;
            op.kwargs.push((key, parse_arg(&args)?));
        } else if op.kwargs.is_empty() {
            op.args.push(parse_arg(&args)?);
        } else {
            return Err(args.error("a positional argument follows a keyword argument"));
        }
        if !args.is_empty() {
            args.parse::<Token![,]>()?;
        }
    }
    Ok(op)
}

/// `out = op(…)` statements, `;` between them.
pub(crate) fn parse_claim(input: ParseStream) -> Result<Vec<Statement>> {
    let mut claim = Vec::new();
    while !input.is_empty() {
        let writes: Ident = input.parse()?;
        input.parse::<Token![=]>()?;
        let name: Ident = input.parse()?;
        claim.push(Statement {
            writes,
            op: parse_op(name, input)?,
        });
        if !input.is_empty() {
            input.parse::<Token![;]>()?;
        }
    }
    match claim.is_empty() {
        true => Err(input.error("a kernel claims at least one op")),
        false => Ok(claim),
    }
}

/// The operands the claim reads, in its order: every name an op takes that no statement of the
/// claim writes. A keyword argument's name is a scalar, any other a value.
fn operands(claim: &[Statement]) -> Result<Vec<(Ident, Operand)>> {
    fn walk(op: &Op, written: &[&Ident], out: &mut Vec<(Ident, Operand)>) -> Result<()> {
        let args = op.args.iter().map(|a| (a, Operand::Value));
        let kwargs = op.kwargs.iter().map(|(_, a)| (a, Operand::Scalar));
        for (arg, kind) in args.chain(kwargs) {
            match arg {
                Arg::Nested(inner) => walk(inner, written, out)?,
                Arg::Named(name) if written.contains(&name) => {}
                Arg::Named(name) => match out.iter().find(|(seen, _)| seen == name) {
                    None => out.push((name.clone(), kind)),
                    Some((_, seen)) if *seen == kind => {}
                    Some(_) => {
                        return Err(Error::new(
                            name.span(),
                            format!("`{name}` is both a value and a scalar"),
                        ));
                    }
                },
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    let mut written: Vec<&Ident> = Vec::new();
    for statement in claim {
        walk(&statement.op, &written, &mut out)?;
        if written.contains(&&statement.writes) || out.iter().any(|(o, _)| *o == statement.writes) {
            return Err(Error::new(
                statement.writes.span(),
                format!("`{}` is named twice", statement.writes),
            ));
        }
        written.push(&statement.writes);
    }
    Ok(out)
}

/// A grid's three axes: the ones stated, then 1 for each left out.
fn axes(at: &Ident, mut stated: Vec<Expr>) -> Result<Vec<Expr>> {
    if stated.len() > 3 {
        return Err(Error::new(at.span(), "a grid has at most three axes"));
    }
    stated.resize(3, syn::parse_quote!(1));
    Ok(stated)
}

fn exprs(input: ParseStream) -> Result<Vec<Expr>> {
    let inner;
    bracketed!(inner in input);
    Ok(Punctuated::<Expr, Token![,]>::parse_terminated(&inner)?
        .into_iter()
        .collect())
}

fn parse_binds(input: ParseStream) -> Result<Vec<Bind>> {
    let mut binds: Vec<Bind> = Vec::new();
    while !input.is_empty() {
        let buffer: Ident = input.parse()?;
        let index = match input.peek(Token![@]) {
            true => {
                input.parse::<Token![@]>()?;
                input.parse::<syn::LitInt>()?.base10_parse()?
            }
            false => binds.last().map_or(0, |before| before.index + 1),
        };
        if binds.iter().any(|b| b.index == index) {
            return Err(Error::new(
                buffer.span(),
                format!("`{buffer}` is buffer {index}, which is bound already"),
            ));
        }
        input.parse::<Token![=]>()?;
        let role: Ident = input.parse()?;
        let operand: Ident = input.parse()?;
        let store = match input.peek(Token![.]) {
            true => {
                input.parse::<Token![.]>()?;
                let part: Ident = input.parse()?;
                let buffer = match input.peek(Token![.]) {
                    true => {
                        input.parse::<Token![.]>()?;
                        Some(input.parse()?)
                    }
                    false => None,
                };
                Some((part, buffer))
            }
            false => None,
        };
        if store.is_some() && (input.peek(Token![in]) || input.peek(Token![+])) {
            return Err(Error::new(
                operand.span(),
                "a state's buffer is bound `read s.part.buffer` or `write s.part.buffer`, or by \
                 `s.part` alone where the part is held in one",
            ));
        }
        let role = match (role.to_string().as_str(), input.peek(Token![in])) {
            ("read", false) => Role::Read,
            ("write", false) => Role::Write,
            ("write", true) => {
                input.parse::<Token![in]>()?;
                Role::WriteIn(input.parse()?)
            }
            _ => {
                return Err(Error::new(
                    role.span(),
                    "a buffer is bound `read x`, `write y` or `write y in x`",
                ));
            }
        };
        binds.push(Bind {
            buffer: buffer.clone(),
            index,
            role,
            operand,
            store,
        });
        // `read a + b`: the operands that follow in the same buffer.
        while input.peek(Token![+]) {
            let plus: Token![+] = input.parse()?;
            let Some(Bind {
                role: Role::Read | Role::ReadAfter(_),
                operand: before,
                ..
            }) = binds.last()
            else {
                return Err(Error::new(
                    plus.span,
                    "only a buffer the kernel reads holds several operands",
                ));
            };
            let role = Role::ReadAfter(before.clone());
            binds.push(Bind {
                buffer: buffer.clone(),
                index,
                role,
                operand: input.parse()?,
                store: None,
            });
        }
        if !input.is_empty() {
            input.parse::<Token![,]>()?;
        }
    }
    Ok(binds)
}

impl Parse for Decl {
    fn parse(input: ParseStream) -> Result<Self> {
        let name: Ident = input.parse()?;
        input.parse::<Token![in]>()?;
        let library: LitStr = input.parse()?;
        input.parse::<Token![,]>()?;

        let (mut claim, mut requires, mut shapes, mut scratch) = (None, None, None, None);
        let mut states = None;
        let mut first = StageParts::default();
        let mut then: Vec<(Ident, LitStr, StageParts)> = Vec::new();
        while !input.is_empty() {
            let (key, within) = parse_key_in(input)?;
            if let Some(library) = within.as_ref().filter(|_| key != "then") {
                return Err(Error::new(
                    library.span(),
                    format!("`{key}` is in the kernel's library: only a `then` names another"),
                ));
            }
            let twice = |set: bool| match set {
                true => Err(Error::new(key.span(), format!("`{key}` is stated twice"))),
                false => Ok(()),
            };
            if first.take(&key, input)? {
            } else {
                match key.to_string().as_str() {
                    "claims" => {
                        twice(claim.is_some())?;
                        let body;
                        braced!(body in input);
                        claim = Some(parse_claim(&body)?);
                    }
                    "state" => {
                        twice(states.is_some())?;
                        let body;
                        braced!(body in input);
                        states = Some(parse_states(&body)?);
                    }
                    "requires" => {
                        twice(requires.is_some())?;
                        requires = Some(input.parse()?);
                    }
                    "shape" => {
                        twice(shapes.is_some())?;
                        let body;
                        braced!(body in input);
                        shapes = Some(parse_shapes(&body)?);
                    }
                    "scratch" => {
                        twice(scratch.is_some())?;
                        let body;
                        braced!(body in input);
                        scratch = Some(parse_shapes(&body)?);
                    }
                    "then" => {
                        let body;
                        braced!(body in input);
                        let mut parts = StageParts::default();
                        while !body.is_empty() {
                            let part = parse_key(&body)?;
                            if !parts.take(&part, &body)? {
                                return Err(Error::new(
                                    part.span(),
                                    format!(
                                        "`{part}` is not part of a launch: symbols, const, bind, \
                                         grid"
                                    ),
                                ));
                            }
                            if !body.is_empty() {
                                body.parse::<Token![,]>()?;
                            }
                        }
                        let library = within.unwrap_or_else(|| library.clone());
                        then.push((key.clone(), library, parts));
                    }
                    _ => {
                        return Err(Error::new(
                            key.span(),
                            format!(
                                "`{key}` is not part of a kernel: symbols, claims, state, shape, \
                                 scratch, const, bind, requires, grid, then"
                            ),
                        ));
                    }
                }
            }
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
        }
        let need = |what: &str| Error::new(name.span(), format!("`{name}` states no `{what}`"));
        let claim = claim.ok_or_else(|| need("claims"))?;
        let mut stages = vec![first.stage(&name, library.clone())?];
        for (at, library, parts) in then {
            stages.push(parts.stage(&at, library)?);
        }
        let scratch = scratch.unwrap_or_default();
        let mut shapes = shapes.unwrap_or_default();
        let mut operands = operands(&claim)?;
        let states = states.unwrap_or_default();
        for state in &states {
            match operands.iter_mut().find(|(o, _)| *o == state.operand) {
                Some((_, kind)) => *kind = Operand::State,
                None => {
                    return Err(Error::new(
                        state.operand.span(),
                        format!("`{}` is no operand the kernel claims", state.operand),
                    ));
                }
            }
            if let Some(next) = &state.next
                && !claim.iter().any(|s| s.writes == *next)
            {
                return Err(Error::new(
                    next.span(),
                    format!("`{next}` is no value the claim writes"),
                ));
            }
        }
        for own in &scratch {
            let taken = operands.iter().any(|(o, _)| *o == own.value)
                || claim.iter().any(|s| s.writes == own.value);
            if taken {
                return Err(Error::new(
                    own.value.span(),
                    format!("`{}` is a value of the claim", own.value),
                ));
            }
        }
        let names = scratch.iter().map(|own| own.value.clone()).collect();
        shapes.extend(scratch);
        Ok(Self {
            library,
            operands,
            claim,
            requires,
            shapes,
            scratch: names,
            states,
            stages,
            name,
            module: Vec::new(),
        })
    }
}

/// An operand's type parameter: its name in UpperCamelCase.
fn param(operand: &Ident) -> Ident {
    format_ident!("{}", type_name(&operand.to_string()), span = operand.span())
}

/// What a use hands a kernel for an operand it reads.
pub(crate) enum Reads {
    Value,
    Scalar,
    /// A state or a step's value of the kind named, and the trait of what it is woven with.
    State {
        kind: String,
        facts: syn::Path,
    },
}

impl Decl {
    /// The operands it reads, in its type parameters' order.
    pub(crate) fn reads(&self) -> Result<Vec<(String, Reads)>> {
        (self.operands.iter())
            .map(|(name, kind)| {
                let reads = match kind {
                    Operand::Value => Reads::Value,
                    Operand::Scalar => Reads::Scalar,
                    Operand::State => {
                        let state = self.state(name)?;
                        Reads::State {
                            kind: state.kind_name(),
                            facts: state.facts(),
                        }
                    }
                };
                Ok((name.to_string(), reads))
            })
            .collect()
    }

    /// Each statement of its claim: the name it writes, and whether that is a state a step on,
    /// which is no value of its own. The values among them are its next type parameters.
    pub(crate) fn claimed(&self) -> Vec<(String, bool)> {
        (self.claim.iter())
            .map(|statement| {
                let next = (self.states.iter())
                    .any(|state| state.next.as_ref() == Some(&statement.writes));
                (statement.writes.to_string(), next)
            })
            .collect()
    }

    /// The values of its own, its last type parameters before the device.
    pub(crate) fn scratch(&self) -> Vec<String> {
        self.scratch.iter().map(Ident::to_string).collect()
    }

    /// Each value it writes in place, with the operand or the value whose buffer it writes it
    /// in.
    pub(crate) fn in_place(&self) -> Vec<(String, String)> {
        (self.stages.iter())
            .flat_map(|stage| &stage.binds)
            .filter(|bind| bind.store.is_none())
            .filter_map(|bind| match &bind.role {
                Role::WriteIn(place) => Some((bind.operand.to_string(), place.to_string())),
                _ => None,
            })
            .collect()
    }

    /// Each operand it reads directly after another, as one buffer, with that other.
    pub(crate) fn after(&self) -> Vec<(String, String)> {
        (self.stages.iter())
            .flat_map(|stage| &stage.binds)
            .filter_map(|bind| match &bind.role {
                Role::ReadAfter(before) => Some((bind.operand.to_string(), before.to_string())),
                _ => None,
            })
            .collect()
    }

    /// Each state a step on its claim writes, with the state operand it is a step on of.
    pub(crate) fn steps(&self) -> Vec<(String, String)> {
        (self.states.iter())
            .filter_map(|state| Some((state.next.as_ref()?.to_string(), state.operand.to_string())))
            .collect()
    }

    /// Its type's name.
    pub(crate) fn type_ident(&self) -> Ident {
        format_ident!("{}", type_name(&self.name.to_string()))
    }

    /// The name of the shape it emits for a value it writes.
    pub(crate) fn shape_ident(&self, value: &str) -> Ident {
        format_ident!("{}{}", self.type_ident(), type_name(value))
    }
}

impl Decl {
    /// Every operand: the ones it reads, the values it writes, then its scratch. The type
    /// parameters' order.
    fn all(&self) -> impl Iterator<Item = (&Ident, Operand)> {
        let read = self.operands.iter().map(|(name, kind)| (name, *kind));
        read.chain(self.written().map(|name| (name, Operand::Value)))
    }

    /// The values it writes: the claim's, then its scratch. A state a step on is no value of its
    /// own: it is its state's buffers.
    fn written(&self) -> impl Iterator<Item = &Ident> {
        (self.claim.iter().map(|s| &s.writes))
            .filter(|w| !self.states.iter().any(|s| s.next.as_ref() == Some(w)))
            .chain(&self.scratch)
    }

    /// The state `name` is: the operand, or the claim's name for it a step on.
    fn state(&self, name: &Ident) -> Result<&StateOf> {
        (self.states.iter())
            .find(|s| s.operand == *name || s.next.as_ref() == Some(name))
            .ok_or_else(|| Error::new(name.span(), format!("`{name}` is no state of the kernel")))
    }

    /// An operand's type parameter and its bound. A state's is what it is woven with.
    fn generic(&self, operand: &Ident, kind: Operand) -> Result<(Ident, TokenStream)> {
        let ty = param(operand);
        Ok(match kind {
            Operand::Value => (ty.clone(), quote!(#ty: ::scratchy_inference::kernel::Value)),
            Operand::Scalar => (
                ty.clone(),
                quote!(#ty: ::scratchy_inference::kernel::Scalar),
            ),
            Operand::State => {
                let facts = self.state(operand)?.facts();
                let ty = format_ident!("{ty}At");
                (ty.clone(), quote!(#ty: #facts))
            }
        })
    }

    fn operand(&self, name: &Ident) -> Option<Operand> {
        self.all().find(|(o, _)| *o == name).map(|(_, kind)| kind)
    }

    /// Where an operand sits among the type parameters.
    fn index(&self, name: &Ident) -> Result<usize> {
        self.all().position(|(o, _)| o == name).ok_or_else(|| {
            Error::new(
                name.span(),
                format!("`{name}` is no operand the kernel claims"),
            )
        })
    }

    fn value(&self, name: &Ident) -> Result<Ident> {
        match self.operand(name) {
            Some(Operand::Value) => Ok(param(name)),
            _ => Err(Error::new(
                name.span(),
                format!("`{name}` is no value the kernel claims"),
            )),
        }
    }

    /// An extent read off a state operand: `kv.page`, a unit of its paging, or `kv.keys[1]`, an
    /// extent of one of its parts.
    fn of_state(&self, e: &Expr) -> Result<TokenStream> {
        match e {
            // `kv.page`: a unit of a state's paging.
            Expr::Field(field) => {
                let (Expr::Path(base), syn::Member::Named(unit)) = (&*field.base, &field.member)
                else {
                    return Err(Error::new_spanned(e, "a field is of a state: `s.page`"));
                };
                let Some(name) = base.path.get_ident() else {
                    return Err(Error::new_spanned(e, "a field is of a state: `s.page`"));
                };
                let state = self.state(name)?;
                let (ty, _) = self.generic(&state.operand, Operand::State)?;
                let kind = &state.kind;
                let unit = format_ident!("{}", unit.to_string().to_uppercase(), span = unit.span());
                Ok(quote!(<#kind<#ty>>::#unit.get()))
            }
            // `kv.keys[1]`: an extent of a state's part.
            Expr::Index(at) => {
                let Expr::Field(field) = &*at.expr else {
                    return Err(Error::new_spanned(
                        e,
                        "an index is of a state's part: `s.part[n]`",
                    ));
                };
                let (Expr::Path(base), syn::Member::Named(part)) = (&*field.base, &field.member)
                else {
                    return Err(Error::new_spanned(
                        e,
                        "an index is of a state's part: `s.part[n]`",
                    ));
                };
                let Some(name) = base.path.get_ident() else {
                    return Err(Error::new_spanned(
                        e,
                        "an index is of a state's part: `s.part[n]`",
                    ));
                };
                let state = self.state(name)?;
                let (ty, _) = self.generic(&state.operand, Operand::State)?;
                let kind = &state.kind;
                let part = format_ident!("{}", part.to_string().to_uppercase(), span = part.span());
                let index = &at.index;
                Ok(quote!(<#kind<#ty>>::#part[#index].get()))
            }
            other => Err(Error::new_spanned(
                other,
                "expected `s.unit` or `s.part[n]`",
            )),
        }
    }

    /// An expression of the claimed values, the device and the launch's earlier constants.
    fn expr(&self, stage: &Stage, e: &Expr) -> Result<TokenStream> {
        use syn::BinOp;
        match e {
            Expr::Lit(lit) => Ok(quote!(#lit)),
            Expr::Paren(inner) => {
                let inner = self.expr(stage, &inner.expr)?;
                Ok(quote!((#inner)))
            }
            Expr::Unary(u) if matches!(u.op, syn::UnOp::Not(_)) => {
                let inner = self.expr(stage, &u.expr)?;
                Ok(quote!(!#inner))
            }
            Expr::Binary(b)
                if matches!(
                    b.op,
                    BinOp::Add(_)
                        | BinOp::Sub(_)
                        | BinOp::Mul(_)
                        | BinOp::Div(_)
                        | BinOp::Rem(_)
                        | BinOp::Eq(_)
                        | BinOp::Ne(_)
                        | BinOp::Lt(_)
                        | BinOp::Le(_)
                        | BinOp::Gt(_)
                        | BinOp::Ge(_)
                        | BinOp::And(_)
                        | BinOp::Or(_)
                ) =>
            {
                let (lhs, rhs) = (self.expr(stage, &b.left)?, self.expr(stage, &b.right)?);
                let op = &b.op;
                Ok(quote!(#lhs #op #rhs))
            }
            Expr::Field(_) | Expr::Index(_) => self.of_state(e),
            Expr::Path(p) if p.qself.is_none() => match p.path.segments.len() {
                1 => {
                    let name = &p.path.segments[0].ident;
                    match stage.constants.iter().find(|c| c.name == *name) {
                        Some(Const { value: Some(_), .. }) => return Ok(quote!(Self::#name)),
                        Some(Const { value: None, .. }) => {
                            return Err(Error::new(
                                name.span(),
                                format!("`{name}` is unset: it has no value to read"),
                            ));
                        }
                        None => {}
                    }
                    // A name in capitals that is no constant of the kernel is one of its file.
                    if self.operand(name).is_none() && *name == name.to_string().to_uppercase() {
                        return Ok(quote!(#name));
                    }
                    match self.operand(name) {
                        Some(Operand::Scalar) => {
                            let ty = param(name);
                            Ok(quote!(<#ty as ::scratchy_inference::kernel::Scalar>::VALUE))
                        }
                        _ => Err(Error::new(
                            name.span(),
                            format!("`{name}` is no scalar the kernel claims and no constant"),
                        )),
                    }
                }
                2 if p.path.segments[0].ident == "D" => {
                    let fact = &p.path.segments[1].ident;
                    Ok(quote!(<D as crate::Device>::#fact))
                }
                _ => Err(Error::new_spanned(p, "expected a name or `D::FACT`")),
            },
            Expr::Call(call) => {
                let Expr::Path(func) = &*call.func else {
                    return Err(Error::new_spanned(&call.func, "expected a function's name"));
                };
                let Some(func) = func.path.get_ident() else {
                    return Err(Error::new_spanned(func, "expected a function's name"));
                };
                let args: Vec<&Expr> = call.args.iter().collect();
                match (func.to_string().as_str(), args.as_slice()) {
                    (extent @ ("rows" | "cols"), [Expr::Path(v)])
                        if v.path.get_ident().is_some() =>
                    {
                        let ty = self.value(&v.path.segments[0].ident)?;
                        let extent = format_ident!("{}", extent.to_uppercase());
                        Ok(quote!(<#ty as ::scratchy_inference::kernel::Value>::#extent.get()))
                    }
                    // A count as a float, for a constant the kernel reads as one.
                    ("float", [n]) => {
                        let n = self.expr(stage, n)?;
                        Ok(quote!(((#n) as f64)))
                    }
                    ("min" | "max" | "round_up" | "div_ceil", [_, _])
                    | ("next_power_of_two" | "rsqrt", [_])
                    | ("clamp", [_, _, _]) => {
                        let args = (args.iter())
                            .map(|a| self.expr(stage, a))
                            .collect::<Result<Vec<_>>>()?;
                        Ok(quote!(::scratchy_inference::kernel::#func(#(#args),*)))
                    }
                    ("rows" | "cols" | "float" | "min" | "max" | "round_up" | "div_ceil", _)
                    | ("next_power_of_two" | "rsqrt" | "clamp", _) => Err(Error::new_spanned(
                        call,
                        "expected `rows(v)`, `cols(v)`, `float(n)`, `rsqrt(n)`, `min(a, b)`, \
                         `max(a, b)`, `round_up(n, to)`, `div_ceil(n, by)`, \
                         `next_power_of_two(n)` or `clamp(n, low, high)`",
                    )),
                    // Any other function is a `const fn` of the declaration's own file: a law
                    // of the target's that no expression here states.
                    _ => {
                        let args = (args.iter())
                            .map(|a| self.expr(stage, a))
                            .collect::<Result<Vec<_>>>()?;
                        Ok(quote!(#func(#(#args),*)))
                    }
                }
            }
            other => Err(Error::new_spanned(
                other,
                "not an expression a kernel is declared in",
            )),
        }
    }

    /// A constant's kind, by its expression's form: a float literal, a scalar operand, `float(n)`
    /// or arithmetic on one of them is a float, `true` or `false` a boolean, anything else an
    /// unsigned integer.
    fn constant(&self, stated: Option<&Ident>, e: Option<&Expr>) -> Result<(TokenStream, Ident)> {
        let kind = match stated.map(Ident::to_string).as_deref() {
            Some("uint") => ("u64", "Uint"),
            Some("int") => ("i64", "Int"),
            Some("float") => ("f64", "Float"),
            Some("bool") => ("bool", "Bool"),
            Some(_) => {
                return Err(Error::new_spanned(
                    stated,
                    "a constant is `uint`, `int`, `float` or `bool`",
                ));
            }
            None => match e {
                Some(e) => self.inferred(e),
                None => ("u64", "Uint"),
            },
        };
        let ty = Ident::new(kind.0, Span::call_site());
        Ok((quote!(#ty), Ident::new(kind.1, Span::call_site())))
    }

    fn inferred(&self, e: &Expr) -> (&'static str, &'static str) {
        match e {
            Expr::Lit(lit) if matches!(lit.lit, Lit::Float(_)) => ("f64", "Float"),
            Expr::Lit(lit) if matches!(lit.lit, Lit::Bool(_)) => ("bool", "Bool"),
            Expr::Path(p)
                if (p.path.get_ident())
                    .is_some_and(|name| self.operand(name) == Some(Operand::Scalar)) =>
            {
                ("f64", "Float")
            }
            Expr::Call(call)
                if matches!(
                    &*call.func,
                    Expr::Path(f) if f.path.is_ident("float") || f.path.is_ident("rsqrt")
                ) =>
            {
                ("f64", "Float")
            }
            Expr::Paren(inner) => self.inferred(&inner.expr),
            Expr::Binary(b)
                if matches!(
                    b.op,
                    syn::BinOp::Add(_)
                        | syn::BinOp::Sub(_)
                        | syn::BinOp::Mul(_)
                        | syn::BinOp::Div(_)
                ) && (self.inferred(&b.left).1 == "Float"
                    || self.inferred(&b.right).1 == "Float") =>
            {
                ("f64", "Float")
            }
            _ => ("u64", "Uint"),
        }
    }
}

/// An element type a declaration names.
pub(crate) fn elem_type(elem: &Ident) -> Result<TokenStream> {
    match elem.to_string().as_str() {
        "f16" => Ok(quote!(::half::f16)),
        "bf16" => Ok(quote!(::half::bf16)),
        "f32" => Ok(quote!(f32)),
        "u32" => Ok(quote!(u32)),
        "i32" => Ok(quote!(i32)),
        "i8" => Ok(quote!(i8)),
        "u8" => Ok(quote!(u8)),
        _ => Err(Error::new(
            elem.span(),
            "an element is `f16`, `bf16`, `f32`, `u32`, `i32`, `i8` or `u8`",
        )),
    }
}

/// The format an element's name states.
fn format_of(elem: &Ident) -> Result<TokenStream> {
    let format = match elem.to_string().as_str() {
        "f16" => "F16",
        "bf16" => "Bf16",
        "f32" => "F32",
        "u32" => "U32",
        "i32" => "I32",
        "i8" => "I8",
        "u8" => "U8",
        _ => {
            return Err(Error::new(
                elem.span(),
                "an element is `f16`, `bf16`, `f32`, `u32`, `i32`, `i8` or `u8`",
            ));
        }
    };
    let format = format_ident!("{format}");
    Ok(quote!(::scratchy_inference::kernel::Format::#format))
}

/// One launch's items: its type, its symbol, its constants and its `Kernel` impl. `earlier` are
/// the values the launches before it write, `launches` the types of the kernel's launches.
fn expand_stage(
    decl: &Decl,
    stage: &Stage,
    ty: &Ident,
    doc: &str,
    earlier: &[&Ident],
    launches: &[Ident],
) -> Result<TokenStream> {
    let library = &stage.library;

    // The symbol, by the formats of the operands `symbols` names: the one stated for them, or
    // none.
    let mut symbol_arms = Vec::new();
    for (picks, symbol) in &stage.symbols.arms {
        let picks = (picks.iter())
            .map(|pick| match pick {
                Pick::Elem(elem) => format_of(elem),
                Pick::Count(count) => {
                    let count: u64 = count.base10_parse()?;
                    Ok(quote!(#count))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let symbol = symbol.to_string();
        symbol_arms.push(quote!((#(#picks,)*) => (#symbol, true),));
    }
    let symbol_of = (stage.symbols.of.iter())
        .map(|picked| match picked {
            Picked::Elem(operand) => (decl.value(operand)).map(|ty| {
                quote! {
                    <<#ty as ::scratchy_inference::kernel::Value>::Elem
                        as ::scratchy_inference::kernel::Element>::FORMAT
                }
            }),
            Picked::Count(count) => decl.expr(stage, count),
        })
        .collect::<Result<Vec<_>>>()?;

    // One type parameter per operand: the ones it reads in the claim's order, the values it
    // writes, then its scratch.
    let mut params = Vec::new();
    let mut bounds = Vec::new();
    for (operand, kind) in decl.all() {
        let (ty, bound) = decl.generic(operand, kind)?;
        bounds.push(bound);
        params.push(ty);
    }
    let bounds = quote! {
        #(#bounds,)*
        D: crate::Device,
    };

    let mut consts = Vec::new();
    let mut compiled = Vec::new();
    let mut unset = Vec::new();
    for Const {
        name: constant,
        kind: stated,
        value,
    } in &stage.constants
    {
        let (const_ty, variant) = decl.constant(stated.as_ref(), value.as_ref())?;
        let source_name = constant.to_string();
        let Some(value) = value else {
            unset.push(quote! {
                ::scratchy_inference::kernel::Unset {
                    name: #source_name,
                    kind: ::scratchy_inference::kernel::Kind::#variant,
                }
            });
            continue;
        };
        let expr = decl.expr(stage, value)?;
        // An `int` constant is a count the kernel reads signed.
        let expr = match variant == "Int" {
            true => quote!((#expr) as i64),
            false => expr,
        };
        let doc = format!("The kernel's `{constant}`.");
        consts.push(quote!(#[doc = #doc] pub const #constant: #const_ty = #expr;));
        compiled.push(quote! {
            ::scratchy_inference::kernel::Constant {
                name: #source_name,
                value: ::scratchy_inference::kernel::Compiled::#variant(Self::#constant),
            }
        });
    }

    // Each buffer, in binding order: the operand it holds and its role.
    let mut bindings = Vec::new();
    let mut stores = Vec::new();
    for Bind {
        buffer,
        index,
        role,
        operand,
        store,
    } in &stage.binds
    {
        if let Some((part, store)) = store {
            let state = decl.state(operand)?;
            let at = decl.index(&state.operand)?;
            let (woven, _) = decl.generic(&state.operand, Operand::State)?;
            let ty = state.store(part, store.as_ref());
            let role = match role {
                Role::Read => quote!(Read),
                _ => quote!(Write),
            };
            let name = buffer.to_string();
            stores.push(quote! {
                ::scratchy_inference::kernel::StoreBinding {
                    name: #name,
                    index: #index,
                    operand: #at,
                    at: <#ty<#woven> as ::scratchy_inference::state::Stored>::AT,
                    role: ::scratchy_inference::kernel::Role::#role,
                }
            });
            continue;
        }
        decl.value(operand)?;
        let at = decl.index(operand)?;
        let written = decl.written().any(|w| w == operand);
        // A launch reads what the claim reads, and what a launch before it wrote.
        let readable = !written || earlier.contains(&operand);
        let role = match role {
            Role::Read | Role::ReadAfter(_) if !readable => {
                return Err(Error::new(
                    operand.span(),
                    format!("`{buffer}` reads `{operand}`, which the kernel writes"),
                ));
            }
            Role::Read => quote!(::scratchy_inference::kernel::Role::Read),
            Role::ReadAfter(before) => {
                let of = decl.index(before)?;
                quote!(::scratchy_inference::kernel::Role::ReadAfter { of: #of })
            }
            Role::Write | Role::WriteIn(_) if !written => {
                return Err(Error::new(
                    operand.span(),
                    format!("`{buffer}` writes `{operand}`, which the kernel does not write"),
                ));
            }
            Role::Write => quote!(::scratchy_inference::kernel::Role::Write),
            Role::WriteIn(place) => {
                decl.value(place)?;
                let of = decl.index(place)?;
                quote!(::scratchy_inference::kernel::Role::WriteInPlace { of: #of })
            }
        };
        let name = buffer.to_string();
        bindings.push(quote! {
            ::scratchy_inference::kernel::Binding {
                name: #name,
                index: #index,
                operand: #at,
                role: #role,
            }
        });
    }

    // `requires` is of the use, in the first launch's constants; and every launch states a
    // symbol for the use's elements.
    let requires = match &decl.requires {
        Some(condition) => decl.expr(&decl.stages[0], condition)?,
        None => quote!(true),
    };
    let stated = (launches.iter()).map(|launch| quote!(<#launch<#(#params,)* D>>::SYMBOL.1));
    let requires = quote!(#(#stated &&)* (#requires));
    let instances = (stage.instances.iter())
        .map(|e| decl.expr(stage, e))
        .collect::<Result<Vec<_>>>()?;
    let lanes = (stage.lanes.iter())
        .map(|e| decl.expr(stage, e))
        .collect::<Result<Vec<_>>>()?;

    Ok(quote! {
        #[doc = #doc]
        pub struct #ty<#(#params,)* D>(::core::marker::PhantomData<(#(#params,)* D)>);

        impl<#(#params,)* D> #ty<#(#params,)* D>
        where
            #bounds
        {
            /// The launch's symbol for the operands' elements, and whether it states one.
            pub const SYMBOL: (&'static str, bool) = match (#(#symbol_of,)*) {
                #(#symbol_arms)*
                _ => ("", false),
            };

            #(#consts)*
        }

        impl<#(#params,)* D> ::scratchy_inference::kernel::Kernel for #ty<#(#params,)* D>
        where
            #bounds
        {
            const KEY: ::scratchy_inference::kernel::Key = ::scratchy_inference::kernel::Key {
                library: #library,
                symbol: Self::SYMBOL.0,
                constants: &[#(#compiled),*],
                unset: &[#(#unset),*],
            };
            const GRID: ::scratchy_inference::kernel::Grid = ::scratchy_inference::kernel::Grid {
                instances: [#(#instances),*],
                lanes: [#(#lanes),*],
            };
            const REQUIRES: bool = #requires;
            const BINDINGS: &'static [::scratchy_inference::kernel::Binding] = &[#(#bindings),*];
            const STORES: &'static [::scratchy_inference::kernel::StoreBinding] = &[#(#stores),*];
        }
    })
}

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    let decl: Decl = syn::parse2(input)?;
    let Decl { name, library, .. } = &decl;
    let ty = format_ident!("{}", type_name(&name.to_string()), span = name.span());

    let claimed: Vec<String> = decl.claim.iter().map(|s| spell(&s.writes, &s.op)).collect();
    let claimed = claimed.join("; ");

    // Each launch, in order: the first is the kernel's type, the second its `Then`, the third
    // its `Then3`.
    let stage_types: Vec<Ident> = (0..decl.stages.len())
        .map(|at| match at {
            0 => ty.clone(),
            1 => format_ident!("{ty}Then"),
            _ => format_ident!("{ty}Then{}", at + 1),
        })
        .collect();
    let mut stages = Vec::new();
    let mut earlier: Vec<&Ident> = Vec::new();
    for (at, (stage, stage_ty)) in decl.stages.iter().zip(&stage_types).enumerate() {
        let doc = match at {
            0 => format!(
                "The kernel `{name}` of the library `{}`, at one use. It claims `{claimed}`.",
                library.value()
            ),
            1 => format!("The second launch of `{name}`, directly after its first."),
            _ => format!(
                "Launch {} of `{name}`, directly after the one before it.",
                at + 1
            ),
        };
        stages.push(expand_stage(
            &decl,
            stage,
            stage_ty,
            &doc,
            &earlier,
            &stage_types,
        )?);
        for bind in &stage.binds {
            if bind.store.is_none() && matches!(bind.role, Role::Write | Role::WriteIn(_)) {
                earlier.push(&bind.operand);
            }
        }
    }
    // Every value has a buffer in some launch. A value written in place shares its buffer with
    // the one it overwrites.
    let bound: Vec<&Ident> = (decl.stages.iter())
        .flat_map(|stage| &stage.binds)
        .filter(|bind| bind.store.is_none())
        .flat_map(|bind| match &bind.role {
            Role::WriteIn(place) => vec![&bind.operand, place],
            _ => vec![&bind.operand],
        })
        .collect();
    for (operand, kind) in decl.all() {
        if kind == Operand::Value && !bound.contains(&operand) {
            return Err(Error::new(
                operand.span(),
                format!("no buffer binds `{operand}`"),
            ));
        }
    }

    let mut params = Vec::new();
    let mut bounds = Vec::new();
    for (operand, kind) in decl.all() {
        let (ty, bound) = decl.generic(operand, kind)?;
        bounds.push(bound);
        params.push(ty);
    }

    // Each value it writes has a shape: the one stated, else its op's first value operand's.
    let (read, read_bounds): (Vec<Ident>, Vec<TokenStream>) = (decl.operands.iter())
        .map(|(operand, kind)| decl.generic(operand, *kind))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();
    let shape_ty = |value: &Ident| format_ident!("{ty}{}", param(value));
    // A value operand as a type the shapes can name: a read operand's parameter, or a written
    // value's shape.
    let shaped = |operand: &Ident| -> Result<TokenStream> {
        if decl.written().any(|w| w == operand) {
            let shape = shape_ty(operand);
            return Ok(quote!(#shape<#(#read),*>));
        }
        let ty = decl.value(operand)?;
        Ok(quote!(#ty))
    };
    let mut shapes = Vec::new();
    for written in decl.written() {
        let shape = shape_ty(written);
        let (elem, rows, cols) = match decl.shapes.iter().find(|s| s.value == *written) {
            Some(stated) => {
                let elem = match &stated.elem {
                    ElemOf::Type(elem) => elem_type(elem)?,
                    ElemOf::Operand(operand) => {
                        let of = shaped(operand)?;
                        quote!(<#of as ::scratchy_inference::kernel::Value>::Elem)
                    }
                };
                let rows = shape_expr(&decl, &stated.rows, &shaped)?;
                let cols = shape_expr(&decl, &stated.cols, &shaped)?;
                (
                    elem,
                    quote!(::scratchy_inference::Extent::new(#rows)),
                    quote!(::scratchy_inference::Extent::new(#cols)),
                )
            }
            None => {
                let statement = decl.claim.iter().find(|s| s.writes == *written);
                let first = statement.and_then(|statement| {
                    statement.op.args.iter().find_map(|a| match a {
                        Arg::Named(name) => Some(name),
                        Arg::Nested(_) => None,
                    })
                });
                let Some(first) = first else {
                    return Err(Error::new(
                        written.span(),
                        format!(
                            "`{written}` states no shape, and its op's first argument is no value to take one from"
                        ),
                    ));
                };
                let of = shaped(first)?;
                (
                    quote!(<#of as ::scratchy_inference::kernel::Value>::Elem),
                    quote!(<#of as ::scratchy_inference::kernel::Value>::ROWS),
                    quote!(<#of as ::scratchy_inference::kernel::Value>::COLS),
                )
            }
        };
        let doc = format!("The shape of `{written}`, which `{name}` writes, from what it reads.");
        shapes.push(quote! {
            #[doc = #doc]
            pub struct #shape<#(#read),*>(::core::marker::PhantomData<(#(#read,)*)>);

            impl<#(#read),*> ::scratchy_inference::kernel::Value for #shape<#(#read),*>
            where
                #(#read_bounds,)*
            {
                type Elem = #elem;
                const ROWS: ::scratchy_inference::Extent = #rows;
                const COLS: ::scratchy_inference::Extent = #cols;
            }
        });
    }
    if let Some(stray) = (decl.shapes.iter()).find(|s| !decl.written().any(|w| *w == s.value)) {
        return Err(Error::new(
            stray.value.span(),
            format!(
                "`{}` has a shape and the kernel does not write it",
                stray.value
            ),
        ));
    }

    // The function launches every launch, in order: it begins each, binds each buffer where
    // its operand lies, and runs it.
    let launch_bounds: Vec<TokenStream> = (stage_types.iter())
        .map(|stage| quote!(#stage<#(#params,)* D>: ::scratchy_inference::kernel::Kernel))
        .collect();
    // What says which of each operand a launch reads: a value's or a weight's own, and a
    // state's layer.
    let of = |operand: &Ident| format_ident!("of_{operand}");
    let (mut taken, mut taken_as) = (Vec::new(), Vec::new());
    let mut operand_bounds = Vec::new();
    for (operand, kind) in &decl.operands {
        let (ty, _) = decl.generic(operand, *kind)?;
        match kind {
            Operand::Value => {
                taken.push(of(operand));
                taken_as.push(quote!(<#ty as ::scratchy_inference::kernel::Operand>::Of));
                operand_bounds.push(quote!(#ty: ::scratchy_inference::kernel::Operand));
            }
            Operand::Scalar => {}
            Operand::State => {
                taken.push(of(operand));
                taken_as.push(quote!(::scratchy_inference::Layer));
            }
        }
    }
    for written in decl.written() {
        let ty = param(written);
        operand_bounds.push(quote!(#ty: ::scratchy_inference::kernel::Operand<Of = ()>));
    }
    let mut launches = Vec::new();
    for (stage, stage_ty) in decl.stages.iter().zip(&stage_types) {
        let mut bound = Vec::new();
        for bind in &stage.binds {
            let index = bind.index;
            let index = quote!(::scratchy_inference::kernel::Index::new(#index));
            if let Some((part, store)) = &bind.store {
                let state = decl.state(&bind.operand)?;
                let (woven, _) = decl.generic(&state.operand, Operand::State)?;
                let ty = state.store(part, store.as_ref());
                let layer = of(&state.operand);
                bound.push(quote! {
                    ::scratchy_inference::kernel::Bind::store::<#ty<#woven>>(
                        &mut binds,
                        #index,
                        #layer,
                    );
                });
                continue;
            }
            // An operand read directly after another is in that one's buffer.
            if matches!(bind.role, Role::ReadAfter(_)) {
                continue;
            }
            let ty = decl.value(&bind.operand)?;
            let which = match decl.written().any(|w| *w == bind.operand) {
                true => quote!(()),
                false => {
                    let name = of(&bind.operand);
                    quote!(#name)
                }
            };
            bound.push(quote! {
                <#ty as ::scratchy_inference::kernel::Operand>::bind(&mut binds, #index, #which);
            });
        }
        launches.push(quote! {
            let mut binds = ::scratchy_inference::kernel::Launch::launch::<
                #stage_ty<#(#params,)* D>,
            >(launcher);
            #(#bound)*
            ::scratchy_inference::kernel::Bind::run(binds);
        });
    }
    let launch_doc = format!(
        "Launch `{name}` at this use, `{claimed}`: each launch is begun, each buffer of its \
         signature is bound where its operand lies, and it is run. `of` says which of each \
         operand it reads, in the claim's order: a weight's or a state's layer, and nothing \
         for a value."
    );
    Ok(quote! {
        #(#stages)*

        #(#shapes)*

        #[doc = #launch_doc]
        pub fn #name<#(#params,)* D, L>(launcher: &mut L, (#(#taken,)*): (#(#taken_as,)*))
        where
            #(#bounds,)*
            #(#launch_bounds,)*
            #(#operand_bounds,)*
            L: ::scratchy_inference::kernel::Launch,
        {
            #(#launches)*
        }
    })
}

/// A statement as the declaration writes it, for the docs.
fn spell(writes: &Ident, op: &Op) -> String {
    fn arg(a: &Arg) -> String {
        match a {
            Arg::Named(name) => name.to_string(),
            Arg::Nested(op) => call(op),
        }
    }
    fn call(op: &Op) -> String {
        let args = op.args.iter().map(arg);
        let kwargs = op
            .kwargs
            .iter()
            .map(|(key, a)| format!("{key} = {}", arg(a)));
        let all: Vec<String> = args.chain(kwargs).collect();
        format!("{}({})", op.name, all.join(", "))
    }
    format!("{writes} = {}", call(op))
}

/// A shape's extent: integers, `+ - * /`, parentheses, `rows(v)` and `cols(v)` of a value the
/// kernel reads or writes, an extent of a state (`s.page`, `s.part[n]`), a const of the
/// declaration's file, and `min`, `max`, `round_up`, `div_ceil`, `clamp`.
fn shape_expr(
    decl: &Decl,
    e: &Expr,
    shaped: &dyn Fn(&Ident) -> Result<TokenStream>,
) -> Result<TokenStream> {
    use syn::BinOp;
    match e {
        Expr::Field(_) | Expr::Index(_) => decl.of_state(e),
        Expr::Path(p)
            if (p.path.get_ident())
                .is_some_and(|name| *name == name.to_string().to_uppercase()) =>
        {
            Ok(quote!(#p))
        }
        Expr::Lit(lit) if matches!(lit.lit, Lit::Int(_)) => Ok(quote!(#lit)),
        Expr::Paren(inner) => {
            let inner = shape_expr(decl, &inner.expr, shaped)?;
            Ok(quote!((#inner)))
        }
        Expr::Binary(b)
            if matches!(
                b.op,
                BinOp::Add(_) | BinOp::Sub(_) | BinOp::Mul(_) | BinOp::Div(_)
            ) =>
        {
            let (lhs, rhs) = (
                shape_expr(decl, &b.left, shaped)?,
                shape_expr(decl, &b.right, shaped)?,
            );
            let op = &b.op;
            Ok(quote!(#lhs #op #rhs))
        }
        Expr::Call(call) => {
            let func = match &*call.func {
                Expr::Path(func) => func.path.get_ident(),
                _ => None,
            };
            let args: Vec<&Expr> = call.args.iter().collect();
            match (func.map(Ident::to_string).as_deref(), args.as_slice()) {
                (Some(extent @ ("rows" | "cols")), [Expr::Path(v)])
                    if v.path.get_ident().is_some() =>
                {
                    let of = shaped(&v.path.segments[0].ident)?;
                    let extent = format_ident!("{}", extent.to_uppercase());
                    Ok(quote!(<#of as ::scratchy_inference::kernel::Value>::#extent.get()))
                }
                (Some("min" | "max" | "round_up" | "div_ceil"), [_, _])
                | (Some("clamp"), [_, _, _]) => {
                    let args = (args.iter())
                        .map(|a| shape_expr(decl, a, shaped))
                        .collect::<Result<Vec<_>>>()?;
                    Ok(quote!(::scratchy_inference::kernel::#func(#(#args),*)))
                }
                _ => Err(Error::new_spanned(
                    call,
                    "expected `rows(v)`, `cols(v)`, `min`, `max`, `round_up`, `div_ceil` or \
                     `clamp`",
                )),
            }
        }
        other => Err(Error::new_spanned(
            other,
            "not an extent a shape is stated in",
        )),
    }
}

/// Every `kernel!` declaration written in `source`, a Rust file's text: wherever `kernel! { … }`
/// stands, under any path and in any module.
pub(crate) fn declared(source: &str) -> Result<Vec<Decl>> {
    fn walk(tokens: TokenStream, module: &mut Vec<String>, out: &mut Vec<Decl>) -> Result<()> {
        use proc_macro2::{Delimiter, TokenTree};
        let tokens: Vec<TokenTree> = tokens.into_iter().collect();
        for (at, token) in tokens.iter().enumerate() {
            let TokenTree::Group(group) = token else {
                continue;
            };
            let invoked = at >= 2
                && matches!(&tokens[at - 2], TokenTree::Ident(name) if name == "kernel")
                && matches!(&tokens[at - 1], TokenTree::Punct(bang) if bang.as_char() == '!');
            if invoked && group.delimiter() == Delimiter::Brace {
                let mut decl: Decl = syn::parse2(group.stream())?;
                decl.module = module.clone();
                out.push(decl);
                continue;
            }
            // `mod name { … }`: what it declares is in that module.
            let inner = match (at >= 2).then(|| (&tokens[at - 2], &tokens[at - 1])) {
                Some((TokenTree::Ident(word), TokenTree::Ident(name))) if word == "mod" => {
                    Some(name.to_string())
                }
                _ => None,
            };
            let entered = inner.is_some();
            module.extend(inner);
            walk(group.stream(), module, out)?;
            if entered {
                module.pop();
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    walk(source.parse()?, &mut Vec::new(), &mut out)?;
    Ok(out)
}

/// The claim inventory: every `kernel!` declaration of the Rust files under `dir`, in the
/// files' order by path. The declarations are the scan: nothing reads a kernel's source.
pub(crate) fn inventory(dir: &std::path::Path) -> std::result::Result<Vec<Decl>, String> {
    let mut out = Vec::new();
    for path in sources(dir)? {
        let source =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut found = declared(&source).map_err(|e| format!("{}: {e}", path.display()))?;
        // The file's own module: its path under `dir`, a crate root or a `mod.rs` being its
        // directory's.
        let under = path.strip_prefix(dir).unwrap_or(&path).with_extension("");
        let mut file: Vec<String> = (under.iter())
            .map(|part| part.to_string_lossy().into_owned())
            .collect();
        if matches!(
            file.last().map(String::as_str),
            Some("lib" | "main" | "mod")
        ) {
            file.pop();
        }
        for decl in &mut found {
            decl.module = [file.clone(), std::mem::take(&mut decl.module)].concat();
        }
        out.extend(found);
    }
    Ok(out)
}

/// The Rust files under `dir`, in order by path.
pub(crate) fn sources(
    dir: &std::path::Path,
) -> std::result::Result<Vec<std::path::PathBuf>, String> {
    fn files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) -> std::io::Result<()> {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_dir() {
                files(&path, out)?;
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
        Ok(())
    }
    let mut paths = Vec::new();
    files(dir, &mut paths).map_err(|e| format!("{}: {e}", dir.display()))?;
    paths.sort();
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_files_declarations_are_found_wherever_they_stand() {
        let source = r#"
            //! A library's kernels.
            const ROWS: u64 = 4;
            scratchy_inference_macros::kernel! {
                first in "lib",
                symbols: { elem(x) = bf16 => first_bf16 },
                claims: { y = gemm(x, w) },
                shape: { y = [rows(x), rows(w)] of elem(x) },
                const: { M = rows(x) },
                bind: { out = write y, input = read x, weight = read w },
                grid: [rows(x), 1, 1] of [32, 1, 1],
            }
            mod inner {
                kernel! {
                    second in "lib",
                    symbols: { elem(x) = bf16 => second_bf16 },
                    claims: { y = silu(x) },
                    shape: { y = [rows(x), cols(x)] of elem(x) },
                    const: {},
                    bind: { out = write y, input = read x },
                    grid: [rows(x), 1, 1] of [32, 1, 1],
                }
            }
        "#;
        let found = declared(source).expect("both parse");
        let names: Vec<String> = found.iter().map(|d| d.name.to_string()).collect();
        assert_eq!(names, ["first", "second"]);
        assert!(found[0].module.is_empty());
        assert_eq!(found[1].module, ["inner"]);
        assert_eq!(
            spell(&found[1].claim[0].writes, &found[1].claim[0].op),
            "y = silu(x)"
        );
    }
}
