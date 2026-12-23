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
//!   (the target's `Value`, as `device!` emits it), a keyword one a scalar (its `Scalar`).
//! - **`shape`**, optional: `y = [rows, cols] of elem(x)` states a written value's extents and
//!   whose element it has; `of f32` (or `u32`, `i8`) states the element itself. A value with
//!   none has the shape and element of its op's first argument. An extent is an expression of
//!   the claimed values' extents: arithmetic, a const of the declaration's file, or a
//!   `const fn` of it.
//! - **`gathers`**, optional: `gathers: y` says the rows of `y`, which it writes, are gathered
//!   from a table, a row a token: rows no kernel computed from other rows. `gathered(v)` in an
//!   expression is whether a value operand's are, so a kernel that reads only rows a step
//!   computed says so in its `requires`.
//! - **`stored`**, optional: `w: weight` says the operand `w` is a weight a checkpoint stores,
//!   and how its storage is read, in the words a quant preset's scheme states storage by. A
//!   `weight` (a matmul's) or a `table` (an embedding's) is stored as its scheme's tensors,
//!   and the kernel reads it by them: `read w.codes`, `elem(w.scale)`, `rows(w.scale)`,
//!   `cols(w.codes)`, each tensor (`codes`, `scale`, `offset`) a value the use hands it after
//!   the claim's own (`WCodes`, `WScale`, `WOffset`). `w` itself stays the weight as its arch
//!   states it, so `cols(w)` is its outputs however it is stored. A tensor a storage does not
//!   state has the element `none`, and no buffer may bind it. A `norm_gain` is read whole, as
//!   `w`, at the element the checkpoint states its gains in. Every kernel that reads a weight
//!   says the same of it.
//! - **`symbols`** picks the symbol by the elements of the operands named on the left; the
//!   elements on the right are `f16`, `bf16` (`half`'s), `f32`, `u32`, `i32`, `i8` or `u8`, or
//!   `none`, the element of a tensor its weight's storage does not state. A source that states
//!   a symbol per count picks by it too: `(elem(q), kv.keys[1]) = (bf16, 64) => …_bd64` is the
//!   symbol at a head of 64. Where the source instantiates its symbols by a pattern, a line
//!   states the pattern once: `(elem(x), elem(w.scale), GROUP) = (f16 | bf16, f16 | bf16,
//!   32 | 64 | 128) => "qmv_{}_s_{}_gs_{}"` is every choice of the alternatives, each `{}` the
//!   next picker's choice and `{n}` picker `n`'s, so a picker the name does not spell picks
//!   without a place. A use no line states has no symbol, and the kernel does not claim it.
//! - **`const`** lists the constants of the kernel's source, each under the name the source
//!   reads it by. A float literal, a scalar operand, `float(n)` or arithmetic on one of them is
//!   a float constant; `true` or `false` is a boolean; anything else is an unsigned integer.
//!   `NAME: int = …` states the kind where the source reads another (`int`, `uint`, `float`,
//!   `bool`). `NAME: uint = unset` is a constant of the source this kernel leaves unset: the
//!   source reads its `NAME_SET` as false.
//! - **`bind`** lists the buffers the kernel binds, each with its role: `read x`, `write y`, or
//!   `write y in x` for a value written in place, in `x`'s buffer. `read a + b` is one buffer the
//!   kernel reads two operands from, `b` directly after `a`. A buffer's name is its parameter's
//!   in the kernel's signature (`in` too), and its place there is one past the buffer before
//!   it, from 0; `name @ 16 = …` states the place where the signature skips.
//! - **`grid`** is the launch: `[x, y, z]`, the instances of the kernel it runs along each axis,
//!   and after `of` the lanes each instance runs (`[rows(x), 1, 1] of [THREADS, 1, 1]`: one
//!   group of `THREADS` threads a row). An axis left out is 1, and a kernel whose instance is
//!   one program states no lanes: `grid: [1]`.
//! - **`live`**, optional: `live: [x]`, `live: [_, x]`: the value whose rows an axis of the
//!   grid covers. A step that runs fewer of the value's rows than it has (`Value::LIVE`)
//!   launches as many fewer instances along that axis, rounded up: `grid * live / rows`. An
//!   axis that covers no value's rows (`_`, or left out) runs its grid whatever the step runs.
//!   Nothing else a kernel states reads the rows a step runs: its symbol, its constants and
//!   whether it claims a use are of the rows its values have. A value written from no
//!   value's rows states whose it runs in its shape: `y = [s.ids[0], n] of elem(t) live s`,
//!   `s` a state of a kind that says how many of its rows a step runs. An axis may cover a
//!   state instead, `live: [s]`, of a kind that says how many a step runs of how many
//!   (`state!`'s `live: <n> of <m>`): it launches the instances that cover the first `n`.
//! - **`holds`**, optional, of a launch: a law of its grid, which a build that launches the
//!   kernel where it is false fails by. It alone reads the rows a step runs, `live(x)`, and
//!   `blocks.bounds(n)`, entry `n` of a part of a step's value its point fixes: `holds:
//!   live(q) == blocks.bounds(blocks.bounds[0] - 1)` is of a shader whose rows walk the
//!   bounds until one is past them, so the rows its grid runs end where the bounds do.
//!   Whether a kernel claims a use reads none of it.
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
//! - **`fills`**, in place of every part of a launch: `fills: { turn[lane] = …; table[pos, lane]
//!   = … }` states each entry of the one value the kernel claims, which the loader fills once
//!   where the kernels read it. Before the entry, a fact of a column, shared by the column's
//!   entries: it reads its column and the facts stated before it. What it reads are the
//!   checkpoint's facts, and it emits `<Name<..>>::fill` and `REQUIRES` alone.
//! - **Expressions:** `rows(v)` and `cols(v)` of a value operand, a scalar operand by its name
//!   and a field of one as `scaling.factor` (a scalar a use hands the kernel after the claim's
//!   own: of a checkpoint's fact `f`, its fact `f_factor`),
//!   an earlier constant by its name, `D::FACT` of the device (the crate's `Device` trait),
//!   integers and floats, `float(n)` (a count as a float), `rsqrt(n)` (a float, one over its
//!   root), `+ - * / %`, comparisons with `&&` and `||`, `min`, `max`, `round_up`, `div_ceil`,
//!   `next_power_of_two` and `clamp`, a name in capitals (a const of the declaration's own
//!   file), and any other function, a `const fn` of that file.
//!
//! It emits, for `rmsnorm`:
//! - the type `Rmsnorm<X, W, Eps, Y, D>`, the kernel at one use, generic over the types of the
//!   operands it reads (in the claim's order), the values it writes, and the device. It
//!   implements the target's `Kernel`: its library and symbol, each constant it sets by kind,
//!   its grid, and whether it claims the use (`requires`), all consts computed from those
//!   types. Its symbol is the one its `symbols` state for the use's elements: a use of other
//!   elements has no `Kernel`, an error from rustc;
//! - the type `RmsnormY<X, W, Eps>`, the shape of the value it writes as a function of what it
//!   reads: the caller's value takes its element and extents from it;
//! - the type `RmsnormLies`, where each operand of a use lies (a value's address, a state's
//!   held buffers and the layer read), and the function `rmsnorm`, generic as the kernel is,
//!   which launches that use on the target's launcher: each launch's pipeline set, each
//!   buffer bound, run over its grid, waiting between two of its launches where the second
//!   reads or writes what the first wrote;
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
    /// What picks the symbol: operands' elements, and counts of the use.
    of: Vec<Picker>,
    /// Each arm: an element's name or a count for each, then the symbol.
    arms: Vec<(Vec<Pick>, String)>,
}

/// What a symbol is picked by: the element of an operand, or a count of the use.
enum Picker {
    Elem(Ident),
    Count(Expr),
}

/// What an arm states for one picker: an element's name, or a count.
#[derive(Clone)]
enum Pick {
    Elem(Ident),
    Count(syn::LitInt),
}

impl Pick {
    /// As a symbol's template spells it.
    fn spelled(&self) -> String {
        match self {
            Self::Elem(elem) => elem.to_string(),
            Self::Count(count) => count.base10_digits().to_string(),
        }
    }
}

/// What `stored` says an operand is, in the words a quant's scheme has for it: a weight its
/// scheme stores, a table the forward gathers, or a norm's gain.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kept {
    Weight,
    Table,
    NormGain,
}

impl Kept {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Weight => "weight",
            Self::Table => "table",
            Self::NormGain => "norm_gain",
        }
    }

    /// Whether it is stored as its scheme's tensors, which a kernel reads by their roles.
    pub(crate) fn by_role(self) -> bool {
        matches!(self, Self::Weight | Self::Table)
    }
}

/// The roles of the tensors a weight is stored as, by which a kernel reads them: `w.codes`.
pub(crate) fn roles() -> impl Iterator<Item = &'static str> {
    (crate::quant::Role::OF_WEIGHT.into_iter()).map(crate::quant::Role::key)
}

/// The operand a tensor of a stored operand is: `w.codes` is `w_codes`.
fn role_operand(of: &Ident, role: &Ident) -> Ident {
    format_ident!("{of}_{role}", span = role.span())
}

/// The operand a value is named by: `x`, or `w.codes`, a tensor of a stored one.
fn value_ref(e: &Expr) -> Option<Ident> {
    match e {
        Expr::Path(p) => p.path.get_ident().cloned(),
        Expr::Field(read) => match (&*read.base, &read.member) {
            (Expr::Path(base), syn::Member::Named(role)) => {
                Some(role_operand(base.path.get_ident()?, role))
            }
            _ => None,
        },
        _ => None,
    }
}

fn parse_stored(input: ParseStream) -> Result<Vec<(Ident, Kept)>> {
    let mut stored: Vec<(Ident, Kept)> = Vec::new();
    while !input.is_empty() {
        let operand: Ident = input.parse()?;
        if stored.iter().any(|(seen, _)| *seen == operand) {
            return Err(Error::new(
                operand.span(),
                format!("`{operand}` is stated twice"),
            ));
        }
        input.parse::<Token![:]>()?;
        let kind: Ident = input.parse()?;
        let kind = [Kept::Weight, Kept::Table, Kept::NormGain]
            .into_iter()
            .find(|kept| kind == kept.name())
            .ok_or_else(|| {
                Error::new(
                    kind.span(),
                    "an operand is stored as a `weight`, a `table` or a `norm_gain`",
                )
            })?;
        stored.push((operand, kind));
        if !input.is_empty() {
            input.parse::<Token![,]>()?;
        }
    }
    Ok(stored)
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

/// `y = [rows, cols] of elem(x)`: a written value's extents and whose element it has. Then,
/// where its rows are read from no value, the state a step runs as many of them as: `live s`.
struct Shape {
    value: Ident,
    rows: Expr,
    cols: Expr,
    elem: ElemOf,
    live: Option<Ident>,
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
        let live = match input.peek(Ident) {
            true => {
                let word: Ident = input.parse()?;
                if word != "live" {
                    return Err(Error::new(
                        word.span(),
                        "expected `[rows, cols] of elem(x) live s`, `s` a state",
                    ));
                }
                Some(input.parse()?)
            }
            false => None,
        };
        shapes.push(Shape {
            value,
            rows,
            cols,
            elem,
            live,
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
    /// How the device's compiler builds the library, where not plainly: a const of the
    /// target's `launch::Build`.
    build: Option<syn::Path>,
    symbols: Symbols,
    constants: Vec<Const>,
    binds: Vec<Bind>,
    instances: Vec<Expr>,
    lanes: Vec<Expr>,
    /// The value whose rows each axis of the grid covers, where it covers one's: a step
    /// that runs fewer of the value's rows launches as many fewer instances along it.
    live: Vec<Option<Ident>>,
    /// The law of its grid: what holds of the rows it runs wherever the kernel is launched.
    holds: Option<Expr>,
    /// The names an entry reads, where what is translated is of an entry of what the kernel
    /// fills: its row, its column, a fact of its column. Nothing a launch states reads them.
    entry: Option<Vec<Ident>>,
}

/// What a declaration fills at load: the value, the names it gives an entry's row and column,
/// each fact of a column the entries of the column share (its name, the name it gives the
/// column, and the fact), and the entry, as real arithmetic over them and the checkpoint's
/// facts.
pub(crate) struct Fills {
    pub value: Ident,
    row: Ident,
    col: Ident,
    of_col: Vec<(Ident, Ident, Expr)>,
    entry: Expr,
}

pub(crate) struct Decl {
    pub name: Ident,
    /// The module it is declared in, from the root of the sources it was read from. Empty for a
    /// declaration parsed alone.
    pub module: Vec<String>,
    library: LitStr,
    pub claim: Vec<Statement>,
    /// The operands it reads, in the claim's order, and then each field it reads of a scalar
    /// one, a scalar of its own.
    operands: Vec<(Ident, Operand)>,
    /// The fields it reads of its scalar operands, `scaling.factor`: the operand each is, the
    /// operand it is a field of, and the field.
    fields: Vec<(Ident, Ident, Ident)>,
    /// What it says each operand it reads as a stored weight is.
    stored: Vec<(Ident, Kept)>,
    /// The tensors of its stored operands, `w.codes`: the operand each is, the operand it is a
    /// tensor of, and its role. Each is a value the use hands it, after the claim's.
    roles: Vec<(Ident, Ident, Ident)>,
    requires: Option<Expr>,
    /// The value it writes whose rows are gathered from a table.
    gathers: Option<Ident>,
    /// The shapes it states of the values it writes.
    shapes: Vec<Shape>,
    /// The values of its own that one launch writes and a later one reads.
    scratch: Vec<Ident>,
    /// Which of its operands are states.
    states: Vec<StateOf>,
    /// Its launches, in order: the first, then each `then`. None where it fills what it claims.
    stages: Vec<Stage>,
    /// What it fills once, at load, an entry at a time: it launches nothing, it states what it
    /// claims as `[rows, cols] of act`, over the checkpoint's facts, and what it reads are
    /// facts of the checkpoint.
    pub fills: Option<Fills>,
}

/// The parts of a launch, as a declaration or its `then` states them.
#[derive(Default)]
struct StageParts {
    build: Option<syn::Path>,
    symbols: Option<Symbols>,
    constants: Option<Vec<Const>>,
    binds: Option<Vec<Bind>>,
    grid: Option<(Vec<Expr>, Vec<Expr>)>,
    live: Option<Vec<Option<Ident>>>,
    holds: Option<Expr>,
}

impl StageParts {
    /// Whether it states no part of a launch.
    fn states_none(&self) -> bool {
        self.symbols.is_none()
            && self.build.is_none()
            && self.constants.is_none()
            && self.binds.is_none()
            && self.grid.is_none()
            && self.live.is_none()
            && self.holds.is_none()
    }

    /// Parse `key`'s value if it is a part of a launch; whether it was.
    fn take(&mut self, key: &Ident, input: ParseStream) -> Result<bool> {
        let twice = |set: bool| match set {
            true => Err(Error::new(key.span(), format!("`{key}` is stated twice"))),
            false => Ok(()),
        };
        match key.to_string().as_str() {
            "build" => {
                twice(self.build.is_some())?;
                self.build = Some(input.parse()?);
            }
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
            "live" => {
                twice(self.live.is_some())?;
                let mut live = (exprs(input)?.iter())
                    .map(|axis| match axis {
                        Expr::Infer(_) => Ok(None),
                        other => value_ref(other).map(Some).ok_or_else(|| {
                            Error::new_spanned(
                                other,
                                "an axis covers a value's rows, `x`, or none's, `_`",
                            )
                        }),
                    })
                    .collect::<Result<Vec<_>>>()?;
                if live.len() > 3 {
                    return Err(Error::new(key.span(), "a grid has at most three axes"));
                }
                live.resize(3, None);
                self.live = Some(live);
            }
            "holds" => {
                twice(self.holds.is_some())?;
                self.holds = Some(input.parse()?);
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
            build: self.build,
            symbols: self.symbols.ok_or_else(|| need("symbols"))?,
            constants: self.constants.ok_or_else(|| need("const"))?,
            binds: self.binds.ok_or_else(|| need("bind"))?,
            instances,
            lanes,
            live: self.live.unwrap_or_else(|| vec![None; 3]),
            holds: self.holds,
            entry: None,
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

/// `elem(x)` → `x`, and `elem(w.scale)` → the operand that tensor of `w` is.
fn elem_of(e: &Expr) -> Result<Ident> {
    if let Expr::Call(call) = e
        && let Expr::Path(func) = &*call.func
        && func.path.is_ident("elem")
        && let Some(arg) = call.args.first()
        && call.args.len() == 1
        && let Some(operand) = value_ref(arg)
    {
        return Ok(operand);
    }
    Err(Error::new_spanned(e, "expected `elem(<operand>)`"))
}

fn parse_symbols(input: ParseStream) -> Result<Symbols> {
    let mut symbols = Symbols {
        of: Vec::new(),
        arms: Vec::new(),
    };
    let mut stated: Option<String> = None;
    while !input.is_empty() {
        // What an arm picks by is every token before its `=`: parsed whole, an expression
        // would take the `=` and the picks after it as an assignment.
        let mut picked_by = TokenStream::new();
        while !input.is_empty() && !input.peek(Token![=]) {
            picked_by.extend([input.parse::<proc_macro2::TokenTree>()?]);
        }
        let lhs: Expr = syn::parse2(picked_by)?;
        // `elem(x)` picks by an operand's element; any other expression is a count of the use.
        let picker = |e: &Expr| match elem_of(e) {
            Ok(operand) => Picker::Elem(operand),
            Err(_) => Picker::Count(e.clone()),
        };
        let of: Vec<Picker> = match &lhs {
            Expr::Tuple(t) => t.elems.iter().map(picker).collect(),
            other => vec![picker(other)],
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
        // What an arm states for each picker: one, or several with `|` between them, which is
        // an arm for each.
        let one = |input: ParseStream| -> Result<Vec<Pick>> {
            let mut any = Vec::new();
            loop {
                any.push(match input.peek(syn::LitInt) {
                    true => Pick::Count(input.parse()?),
                    false => Pick::Elem(input.parse()?),
                });
                if !input.peek(Token![|]) {
                    return Ok(any);
                }
                input.parse::<Token![|]>()?;
            }
        };
        let picks: Vec<Vec<Pick>> = if input.peek(syn::token::Paren) {
            let inner;
            parenthesized!(inner in input);
            let mut picks = Vec::new();
            while !inner.is_empty() {
                picks.push(one(&inner)?);
                if !inner.is_empty() {
                    inner.parse::<Token![,]>()?;
                }
            }
            picks
        } else {
            vec![one(input)?]
        };
        if picks.len() != symbols.of.len() {
            return Err(Error::new_spanned(
                &lhs,
                "an arm states an element for each `elem(..)` and a count for each count",
            ));
        }
        for (picker, any) in symbols.of.iter().zip(&picks) {
            let agree = any.iter().all(|pick| {
                matches!(
                    (picker, pick),
                    (Picker::Elem(_), Pick::Elem(_)) | (Picker::Count(_), Pick::Count(_))
                )
            });
            if !agree {
                return Err(Error::new_spanned(
                    &lhs,
                    "an arm states an element for each `elem(..)` and a count for each count",
                ));
            }
        }
        input.parse::<Token![=>]>()?;
        // The symbol, or a template of it: each `{}` is what the arm states for the next
        // picker, as the arm spells it.
        let named = match input.peek(LitStr) {
            true => Named::Template(input.parse()?),
            false => Named::Outright(input.parse()?),
        };
        symbols_arm(&mut symbols, &picks, &named)?;
        if !input.is_empty() {
            input.parse::<Token![,]>()?;
        }
    }
    Ok(symbols)
}

/// What a line of `symbols` names: a symbol, or the pattern of several.
enum Named {
    Outright(Ident),
    Template(LitStr),
}

/// The arms one line of `symbols` states: one for each choice of what it states for each
/// picker. A symbol named outright is the symbol of every choice, so it states one choice; a
/// template spells each choice into its `{}`s, in the pickers' order.
fn symbols_arm(symbols: &mut Symbols, picks: &[Vec<Pick>], named: &Named) -> Result<()> {
    let mut choices: Vec<Vec<Pick>> = vec![Vec::new()];
    for any in picks {
        choices = (choices.iter())
            .flat_map(|chosen| {
                any.iter().map(move |pick| {
                    let mut chosen = chosen.clone();
                    chosen.push(pick.clone());
                    chosen
                })
            })
            .collect();
    }
    let template = match named {
        Named::Outright(symbol) if choices.len() == 1 => {
            symbols.arms.push((choices.remove(0), symbol.to_string()));
            return Ok(());
        }
        Named::Outright(symbol) => {
            return Err(Error::new(
                symbol.span(),
                "a symbol named outright is one choice's: several choices have a template, \
                 `\"name_{}_of_{}\"`",
            ));
        }
        Named::Template(template) => template,
    };
    // Each `{}` is the next picker's choice and `{n}` picker `n`'s, as the arm spells it.
    let spelling = template.value();
    let mut parts: Vec<(&str, Option<usize>)> = Vec::new();
    let (mut rest, mut next) = (spelling.as_str(), 0);
    while let Some((before, after)) = rest.split_once('{') {
        let Some((place, after)) = after.split_once('}') else {
            return Err(Error::new(template.span(), "a `{` of a template closes"));
        };
        let at = match place.is_empty() {
            true => next,
            false => place.parse().map_err(|_| {
                Error::new(
                    template.span(),
                    format!("`{{{place}}}` names no picker: a place is `{{}}` or `{{n}}`"),
                )
            })?,
        };
        if at >= picks.len() {
            return Err(Error::new(
                template.span(),
                format!(
                    "a template's place {at} is past the {} the arm picks by",
                    picks.len()
                ),
            ));
        }
        parts.push((before, Some(at)));
        (rest, next) = (after, at + 1);
    }
    parts.push((rest, None));
    for chosen in choices {
        let spelled: String = (parts.iter())
            .map(|(text, at)| match at {
                Some(at) => format!("{text}{}", chosen[*at].spelled()),
                None => text.to_string(),
            })
            .collect();
        symbols.arms.push((chosen, spelled));
    }
    Ok(())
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
        // A buffer has its parameter's name, which may be a word Rust keeps (`in`).
        let buffer = input.call(<Ident as syn::ext::IdentExt>::parse_any)?;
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
        if store.is_some() && input.peek(Token![in]) {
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
            let operand: Ident = input.parse()?;
            // `+ w.codes`: a tensor of a stored operand.
            let store = match input.peek(Token![.]) {
                true => {
                    input.parse::<Token![.]>()?;
                    Some((input.parse()?, None))
                }
                false => None,
            };
            binds.push(Bind {
                buffer: buffer.clone(),
                index,
                role,
                operand,
                store,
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
        let mut stored = None;
        let mut gathers: Option<Ident> = None;
        let mut fills: Option<Fills> = None;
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
                    "stored" => {
                        twice(stored.is_some())?;
                        let body;
                        braced!(body in input);
                        stored = Some(parse_stored(&body)?);
                    }
                    "requires" => {
                        twice(requires.is_some())?;
                        requires = Some(input.parse()?);
                    }
                    "gathers" => {
                        twice(gathers.is_some())?;
                        gathers = Some(input.parse()?);
                    }
                    "fills" => {
                        twice(fills.is_some())?;
                        let body;
                        braced!(body in input);
                        // `fact[col] = e;`, a fact of a column, any number of them; then
                        // `value[row, col] = e`, the entry.
                        let mut of_col = Vec::new();
                        fills = Some(loop {
                            let at;
                            let value: Ident = body.parse()?;
                            bracketed!(at in body);
                            let first: Ident = at.parse()?;
                            if at.is_empty() {
                                body.parse::<Token![=]>()?;
                                of_col.push((value, first, body.parse()?));
                                body.parse::<Token![;]>()?;
                                continue;
                            }
                            at.parse::<Token![,]>()?;
                            let col: Ident = at.parse()?;
                            body.parse::<Token![=]>()?;
                            let entry: Expr = body.parse()?;
                            break Fills {
                                value,
                                row: first,
                                col,
                                of_col,
                                entry,
                            };
                        });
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
                                "`{key}` is not part of a kernel: symbols, claims, state, stored, \
                                 gathers, shape, scratch, const, bind, requires, grid, live, \
                                 holds, then, fills"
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
        let mut stages = Vec::new();
        match &fills {
            // What is filled at load is launched by nothing, and is one value of the claim's.
            Some(fills) => {
                let launches = !first.states_none() || !then.is_empty();
                let more = states.is_some() || scratch.is_some();
                // Its shape is over the checkpoint's facts, at the activations' element: every
                // number it is made from is the checkpoint's.
                let shaped = match (claim.as_slice(), shapes.as_deref()) {
                    ([claimed], Some([shape])) => {
                        shape.value == claimed.writes
                            && fills.value == claimed.writes
                            && matches!(&shape.elem, ElemOf::Type(elem) if elem == "act")
                    }
                    _ => false,
                };
                if launches || more || !shaped {
                    return Err(Error::new(
                        fills.value.span(),
                        format!(
                            "`{name}` fills what it claims at load: it states one claim, its \
                             shape (`[rows, cols] of act`, over the checkpoint's facts), \
                             `fills` (an entry of what it claims) and `requires`, and nothing \
                             else"
                        ),
                    ));
                }
            }
            None => {
                stages.push(first.stage(&name, library.clone())?);
                for (at, library, parts) in then {
                    stages.push(parts.stage(&at, library)?);
                }
            }
        }
        let scratch = scratch.unwrap_or_default();
        let mut shapes = shapes.unwrap_or_default();
        let mut operands = operands(&claim)?;
        // What is filled at load reads no value of a step: its operands are the checkpoint's.
        if fills.is_some() {
            for (_, kind) in &mut operands {
                *kind = Operand::Scalar;
            }
        }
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
        // A field read of a scalar operand is a scalar the use hands it too, after the claim's.
        let mut fields: Vec<(Ident, Ident, Ident)> = Vec::new();
        {
            let scalar = |name: &Ident| {
                (operands.iter()).any(|(o, kind)| o == name && *kind == Operand::Scalar)
            };
            let mut read: Vec<&Expr> = requires.iter().collect();
            for stage in &stages {
                read.extend(stage.constants.iter().filter_map(|c| c.value.as_ref()));
                read.extend(stage.instances.iter().chain(&stage.lanes));
            }
            if let Some(fills) = &fills {
                read.extend(fills.of_col.iter().map(|(_, _, of)| of));
                read.push(&fills.entry);
            }
            for e in read {
                fields_read(e, &scalar, &mut fields);
            }
        }
        operands.extend(
            fields
                .iter()
                .map(|(own, _, _)| (own.clone(), Operand::Scalar)),
        );
        // What is stored is a value of the claim, and one stored as its scheme's tensors is
        // read by them: each is a value the use hands it too.
        let stored = stored.unwrap_or_default();
        let mut roles: Vec<(Ident, Ident, Ident)> = Vec::new();
        for (operand, kind) in &stored {
            let value = (operands.iter()).any(|(o, k)| o == operand && *k == Operand::Value);
            if !value || fills.is_some() {
                return Err(Error::new(
                    operand.span(),
                    format!("`{operand}` is no value the kernel reads"),
                ));
            }
            if kind.by_role() {
                for role in self::roles() {
                    let role = Ident::new(role, operand.span());
                    roles.push((role_operand(operand, &role), operand.clone(), role));
                }
            }
        }
        operands.extend(
            roles
                .iter()
                .map(|(own, _, _)| (own.clone(), Operand::Value)),
        );
        // A buffer that binds `w.codes` binds that tensor of `w`, where `w` is no state.
        for stage in &mut stages {
            let mut renamed: Option<Ident> = None;
            for bind in &mut stage.binds {
                if let (Role::ReadAfter(before), Some(to)) = (&mut bind.role, renamed.take()) {
                    *before = to;
                }
                let of_state = (states.iter())
                    .any(|s| s.operand == bind.operand || s.next.as_ref() == Some(&bind.operand));
                match (&bind.store, of_state) {
                    (Some((role, None)), false) => {
                        let own = role_operand(&bind.operand, role);
                        if !roles.iter().any(|(seen, _, _)| *seen == own) {
                            return Err(Error::new(
                                role.span(),
                                format!(
                                    "`{}.{role}` is a tensor of a stored operand: `stored` \
                                     says `{}` is a `weight` or a `table`, and its tensors are \
                                     its `codes`, its `scale` and its `offset`",
                                    bind.operand, bind.operand
                                ),
                            ));
                        }
                        (bind.operand, bind.store) = (own.clone(), None);
                        renamed = Some(own);
                    }
                    (Some(_), false) => {
                        return Err(Error::new(
                            bind.operand.span(),
                            format!("`{}` is no state of the kernel", bind.operand),
                        ));
                    }
                    (Some(_), true) if matches!(bind.role, Role::ReadAfter(_)) => {
                        return Err(Error::new(
                            bind.operand.span(),
                            "only values are read from one buffer, one directly after another",
                        ));
                    }
                    (None, _) => {
                        // What is stored as its scheme's tensors has no buffer of its own.
                        let by_role = (stored.iter())
                            .any(|(operand, kind)| *operand == bind.operand && kind.by_role());
                        if by_role {
                            return Err(Error::new(
                                bind.operand.span(),
                                format!(
                                    "`{}` is stored as its scheme's tensors: a buffer binds \
                                     one, `read {}.codes`",
                                    bind.operand, bind.operand
                                ),
                            ));
                        }
                    }
                    (Some(_), true) => {}
                }
            }
        }
        Ok(Self {
            library,
            operands,
            fields,
            stored,
            roles,
            claim,
            requires,
            gathers,
            shapes,
            scratch: names,
            states,
            stages,
            fills,
            name,
            module: Vec::new(),
        })
    }
}

/// The name of the scalar a field of a scalar operand is: `scaling.factor` is `scaling_factor`.
fn field_operand(of: &Ident, field: &Ident) -> Ident {
    format_ident!("{of}_{field}", span = field.span())
}

/// Whether `e` reads `name`.
fn names(e: &Expr, name: &Ident) -> bool {
    match e {
        Expr::Path(p) => p.path.is_ident(name),
        Expr::Field(read) => names(&read.base, name),
        Expr::Binary(b) => names(&b.left, name) || names(&b.right, name),
        Expr::Paren(inner) => names(&inner.expr, name),
        Expr::Unary(inner) => names(&inner.expr, name),
        Expr::Cast(inner) => names(&inner.expr, name),
        Expr::Call(call) => call.args.iter().any(|arg| names(arg, name)),
        Expr::MethodCall(call) => {
            names(&call.receiver, name) || call.args.iter().any(|arg| names(arg, name))
        }
        Expr::Index(at) => names(&at.expr, name) || names(&at.index, name),
        _ => false,
    }
}

/// Each field `e` reads of an operand `scalar` holds for, once, in the order read.
fn fields_read(e: &Expr, scalar: &dyn Fn(&Ident) -> bool, out: &mut Vec<(Ident, Ident, Ident)>) {
    match e {
        Expr::Field(read) => {
            let of = match &*read.base {
                Expr::Path(base) => base.path.get_ident().filter(|name| scalar(name)),
                _ => None,
            };
            match (of, &read.member) {
                (Some(of), syn::Member::Named(field)) => {
                    let own = field_operand(of, field);
                    if !out.iter().any(|(seen, _, _)| *seen == own) {
                        out.push((own, of.clone(), field.clone()));
                    }
                }
                _ => fields_read(&read.base, scalar, out),
            }
        }
        Expr::Binary(b) => {
            fields_read(&b.left, scalar, out);
            fields_read(&b.right, scalar, out);
        }
        Expr::Paren(inner) => fields_read(&inner.expr, scalar, out),
        Expr::Unary(inner) => fields_read(&inner.expr, scalar, out),
        Expr::Cast(inner) => fields_read(&inner.expr, scalar, out),
        Expr::Call(call) => call
            .args
            .iter()
            .for_each(|arg| fields_read(arg, scalar, out)),
        Expr::MethodCall(call) => {
            fields_read(&call.receiver, scalar, out);
            call.args
                .iter()
                .for_each(|arg| fields_read(arg, scalar, out));
        }
        Expr::Index(at) => {
            fields_read(&at.expr, scalar, out);
            fields_read(&at.index, scalar, out);
        }
        _ => {}
    }
}

/// An operand's type parameter: its name in UpperCamelCase.
fn param(operand: &Ident) -> Ident {
    format_ident!("{}", type_name(&operand.to_string()), span = operand.span())
}

/// What a use hands a kernel for an operand it reads.
pub(crate) enum Reads {
    Value,
    /// A value `stored` says is a weight of this kind. One stored as its scheme's tensors lies
    /// nowhere of its own: the kernel reads its tensors.
    Kept(Kept),
    /// The tensor of the stored operand `of` in the role `role`, and whether a launch binds it:
    /// one no launch binds lies nowhere the kernel is told.
    Role {
        of: String,
        role: String,
        bound: bool,
    },
    Scalar,
    /// The field `field` of the scalar operand `of`: the fact of that name of what `of` is.
    Field {
        of: String,
        field: String,
    },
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
                let field = self.fields.iter().find(|(own, _, _)| own == name);
                let kept = self.stored.iter().find(|(operand, _)| operand == name);
                let role = self.roles.iter().find(|(own, _, _)| own == name);
                let reads = match kind {
                    Operand::Value => match (kept, role) {
                        (Some((_, kept)), _) => Reads::Kept(*kept),
                        (None, Some((_, of, role))) => Reads::Role {
                            of: of.to_string(),
                            role: role.to_string(),
                            bound: self.placed(name),
                        },
                        (None, None) => Reads::Value,
                    },
                    Operand::Scalar => match field {
                        Some((_, of, field)) => Reads::Field {
                            of: of.to_string(),
                            field: field.to_string(),
                        },
                        None => Reads::Scalar,
                    },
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

    /// The type of each of its launches, in order: the first is the kernel's type, the second
    /// its `Then`, the third its `Then3`.
    pub(crate) fn stage_idents(&self) -> Vec<Ident> {
        let ty = self.type_ident();
        (0..self.stages.len())
            .map(|at| match at {
                0 => ty.clone(),
                1 => format_ident!("{ty}Then"),
                _ => format_ident!("{ty}Then{}", at + 1),
            })
            .collect()
    }

    /// The state operands it reads, and those of them a step on its claim writes.
    pub(crate) fn stepped(&self) -> Vec<String> {
        (self.states.iter())
            .filter(|state| state.next.is_some())
            .map(|state| state.operand.to_string())
            .collect()
    }

    /// Whether a value operand lies where the kernel is told: every one but an operand stored
    /// as its scheme's tensors, which has no buffer of its own, and a tensor of one that no
    /// launch binds.
    fn placed(&self, operand: &Ident) -> bool {
        let by_role = (self.stored.iter()).any(|(o, kind)| o == operand && kind.by_role());
        let role = self.roles.iter().any(|(own, _, _)| own == operand);
        let bound = (self.stages.iter())
            .flat_map(|stage| &stage.binds)
            .any(|bind| bind.store.is_none() && bind.operand == *operand);
        !by_role && (!role || bound)
    }

    /// The type of where its operands lie: what its function takes.
    pub(crate) fn lies_ident(&self) -> Ident {
        format_ident!("{}Lies", self.type_ident())
    }

    /// That type's fields, in order: a value's address under the value's name, and a state's
    /// held buffers under the state's name with the layer read as its `_layer`. A scalar lies
    /// nowhere.
    pub(crate) fn lies(&self) -> Vec<Ident> {
        let mut fields = Vec::new();
        for (operand, kind) in self.all() {
            match kind {
                Operand::Value if !self.placed(operand) => {}
                Operand::Value => fields.push(operand.clone()),
                Operand::Scalar => {}
                Operand::State => {
                    fields.push(operand.clone());
                    fields.push(format_ident!("{operand}_layer"));
                }
            }
        }
        fields
    }

    /// The extents of what it fills at load, rows then columns, over the checkpoint's facts:
    /// the value is at the activations' element.
    pub(crate) fn filled(&self) -> Option<(&Expr, &Expr)> {
        self.fills.as_ref()?;
        self.shapes.first().map(|shape| (&shape.rows, &shape.cols))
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
            Operand::Value => (ty.clone(), quote!(#ty: crate::Value)),
            Operand::Scalar => (ty.clone(), quote!(#ty: crate::Scalar)),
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
            // `kv.page`: a unit of a state's paging. `scaling.factor`: a field of a scalar.
            Expr::Field(field) => {
                let (Expr::Path(base), syn::Member::Named(unit)) = (&*field.base, &field.member)
                else {
                    return Err(Error::new_spanned(
                        e,
                        "a field is of a state or a scalar: `s.page`",
                    ));
                };
                let Some(name) = base.path.get_ident() else {
                    return Err(Error::new_spanned(
                        e,
                        "a field is of a state or a scalar: `s.page`",
                    ));
                };
                if let Some((own, _, _)) =
                    (self.fields.iter()).find(|(_, of, field)| of == name && field == unit)
                {
                    let ty = param(own);
                    return Ok(quote!(<#ty as crate::Scalar>::VALUE));
                }
                // How many rows a step runs reaches a kernel through its values alone, and
                // there only how far a launch's grid goes.
                if unit == "live" {
                    return Err(Error::new(
                        unit.span(),
                        "the rows a step runs are no fact a kernel is picked or built by: a \
                         written value states them (`shape: y = [..] of elem(x) live s`) and a \
                         grid's axis covers them (`live: [y]`)",
                    ));
                }
                let state = self.state(name)?;
                let (ty, _) = self.generic(&state.operand, Operand::State)?;
                let kind = &state.kind;
                let unit = format_ident!("{}", unit.to_string().to_uppercase(), span = unit.span());
                Ok(quote!(<#kind<#ty>>::#unit))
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
                Ok(quote!(<#kind<#ty>>::#part[#index]))
            }
            other => Err(Error::new_spanned(
                other,
                "expected `s.unit` or `s.part[n]`",
            )),
        }
    }

    /// A launch's law: an expression that may also read the rows of a value a step runs,
    /// `live(x)`, and an entry of a part of a step's value its point fixes, `s.part(n)`.
    fn law(&self, stage: &Stage, e: &Expr) -> Result<TokenStream> {
        match e {
            Expr::Paren(inner) => {
                let inner = self.law(stage, &inner.expr)?;
                Ok(quote!((#inner)))
            }
            Expr::Binary(b) => {
                let (lhs, rhs) = (self.law(stage, &b.left)?, self.law(stage, &b.right)?);
                let op = &b.op;
                Ok(quote!(#lhs #op #rhs))
            }
            Expr::Call(call) => {
                let args: Vec<&Expr> = call.args.iter().collect();
                match (&*call.func, args.as_slice()) {
                    (Expr::Path(func), [v])
                        if func.path.is_ident("live") && value_ref(v).is_some() =>
                    {
                        let ty = self.value(&value_ref(v).expect("it names a value"))?;
                        Ok(quote!(<#ty as crate::Value>::LIVE.get()))
                    }
                    _ => self.expr(stage, e),
                }
            }
            Expr::MethodCall(call) => {
                let args: Vec<&Expr> = call.args.iter().collect();
                let (Expr::Path(base), [entry]) = (&*call.receiver, args.as_slice()) else {
                    return Err(Error::new_spanned(
                        e,
                        "a call on a state is an entry of a part its point fixes: `s.part(n)`",
                    ));
                };
                let Some(name) = base.path.get_ident() else {
                    return Err(Error::new_spanned(
                        e,
                        "a call on a state is an entry of a part its point fixes: `s.part(n)`",
                    ));
                };
                let state = self.state(name)?;
                let (ty, _) = self.generic(&state.operand, Operand::State)?;
                let (kind, part) = (&state.kind, &call.method);
                let entry = self.expr(stage, entry)?;
                Ok(quote!(<#kind<#ty>>::#part(#entry)))
            }
            other => self.expr(stage, other),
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
            // What a step's point fixes of a value may be of the rows the step runs, which
            // no kernel is picked or built by.
            Expr::MethodCall(call) => Err(Error::new_spanned(
                call,
                "an entry of a part a step's point fixes is read by a launch's law alone: \
                 `holds: live(q) == s.part(n)`",
            )),
            Expr::Path(p) if p.qself.is_none() => match p.path.segments.len() {
                1 => {
                    let name = &p.path.segments[0].ident;
                    // What an entry reads by name: its row, its column, a fact of its column.
                    if stage.entry.as_ref().is_some_and(|read| read.contains(name)) {
                        return Ok(quote!(#name));
                    }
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
                            Ok(quote!(<#ty as crate::Scalar>::VALUE))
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
                    (extent @ ("rows" | "cols"), [v]) if value_ref(v).is_some() => {
                        let ty = self.value(&value_ref(v).expect("it names a value"))?;
                        let extent = format_ident!("{}", extent.to_uppercase());
                        Ok(quote!(<#ty as crate::Value>::#extent.get()))
                    }
                    // Whether a value's rows are gathered from a table.
                    ("gathered", [v]) if value_ref(v).is_some() => {
                        let ty = self.value(&value_ref(v).expect("it names a value"))?;
                        Ok(quote!(<#ty as crate::Value>::GATHERED))
                    }
                    // A count as a float, for a constant the kernel reads as one.
                    ("float", [n]) => {
                        let n = self.expr(stage, n)?;
                        Ok(quote!(((#n) as f64)))
                    }
                    // One of two, by a condition.
                    ("select", [condition, a, b]) => {
                        let condition = self.expr(stage, condition)?;
                        let (a, b) = (self.expr(stage, a)?, self.expr(stage, b)?);
                        Ok(quote!(if #condition { #a } else { #b }))
                    }
                    // Real functions, which no constant is made with: an entry of what a
                    // kernel fills at load is.
                    ("cos" | "sin", [x]) if stage.entry.is_some() => {
                        let x = self.expr(stage, x)?;
                        Ok(quote!(f64::#func(#x)))
                    }
                    ("pow", [x, y]) if stage.entry.is_some() => {
                        let (x, y) = (self.expr(stage, x)?, self.expr(stage, y)?);
                        Ok(quote!(f64::powf(#x, #y)))
                    }
                    ("cos" | "sin" | "pow", _) => Err(Error::new_spanned(
                        call,
                        "`cos(x)`, `sin(x)` and `pow(x, y)` are of an entry a kernel fills at \
                         load: no constant is made with them",
                    )),
                    ("min" | "max" | "round_up" | "div_ceil", [_, _])
                    | ("next_power_of_two" | "rsqrt", [_])
                    | ("clamp", [_, _, _]) => {
                        let args = (args.iter())
                            .map(|a| self.expr(stage, a))
                            .collect::<Result<Vec<_>>>()?;
                        math(func, &args)
                    }
                    ("rows" | "cols" | "gathered" | "float" | "min" | "max" | "round_up", _)
                    | ("div_ceil" | "next_power_of_two" | "rsqrt" | "clamp" | "select", _) => {
                        Err(Error::new_spanned(
                            call,
                            "expected `rows(v)`, `cols(v)`, `gathered(v)`, `float(n)`, \
                             `rsqrt(n)`, `min(a, b)`, \
                             `max(a, b)`, `round_up(n, to)`, `div_ceil(n, by)`, \
                             `next_power_of_two(n)`, `clamp(n, low, high)` or \
                             `select(condition, a, b)`",
                        ))
                    }
                    // The rows a step runs are no fact a kernel is picked or built by.
                    ("live", _) => Err(Error::new_spanned(
                        call,
                        "the rows of a value a step runs, `live(x)`, are read by a launch's \
                         law alone: `holds: live(q) == s.part(n)`",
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
            Some("ulong") => ("u64", "Ulong"),
            Some("int") => ("i64", "Int"),
            Some("float") => ("f64", "Float"),
            Some("bool") => ("bool", "Bool"),
            Some(_) => {
                return Err(Error::new_spanned(
                    stated,
                    "a constant is `uint`, `ulong`, `int`, `float` or `bool`",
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

/// Every element a value may have, in the order the target's `Elem::IS` tells them apart.
pub(crate) fn elems() -> [TokenStream; 7] {
    [
        quote!(::half::f16),
        quote!(::half::bf16),
        quote!(f32),
        quote!(u32),
        quote!(i32),
        quote!(i8),
        quote!(u8),
    ]
}

/// An element type a declaration names.
pub(crate) fn elem_type(elem: &Ident) -> Result<TokenStream> {
    let [f16, bf16, f32, u32, i32, i8, u8] = elems();
    match elem.to_string().as_str() {
        "f16" => Ok(f16),
        "bf16" => Ok(bf16),
        "f32" => Ok(f32),
        "u32" => Ok(u32),
        "i32" => Ok(i32),
        "i8" => Ok(i8),
        "u8" => Ok(u8),
        // What a tensor is of that its weight's storage does not state.
        "none" => Ok(quote!(crate::Unstated)),
        _ => Err(Error::new(
            elem.span(),
            "an element is `f16`, `bf16`, `f32`, `u32`, `i32`, `i8` or `u8`, or `none`",
        )),
    }
}

/// A function of counts a declaration is written in, as a const expression.
fn math(func: &Ident, args: &[TokenStream]) -> Result<TokenStream> {
    Ok(match (func.to_string().as_str(), args) {
        ("min", [a, b]) => quote!({
            let (a, b): (u64, u64) = (#a, #b);
            if a < b { a } else { b }
        }),
        ("max", [a, b]) => quote!({
            let (a, b): (u64, u64) = (#a, #b);
            if a > b { a } else { b }
        }),
        ("round_up", [n, to]) => quote!({
            let (n, to): (u64, u64) = (#n, #to);
            n.div_ceil(to) * to
        }),
        ("div_ceil", [n, by]) => quote!(u64::div_ceil(#n, #by)),
        ("next_power_of_two", [n]) => quote!(u64::next_power_of_two(#n)),
        ("clamp", [n, low, high]) => quote!({
            let (n, low, high): (u64, u64, u64) = (#n, #low, #high);
            let under = if n < high { n } else { high };
            if under > low { under } else { low }
        }),
        // `1 / sqrt(n)` as the single-precision value a kernel computes: the root is taken
        // exactly, of the count widened, and rounded once.
        ("rsqrt", [n]) => quote!({
            let n: u64 = #n;
            assert!(n > 0, "no root of zero");
            let wide = (n as u128) << 60;
            let root = wide.isqrt();
            let sticky = (root * root != wide) as u128;
            let root = (root | sticky) as f32 / (1u64 << 30) as f32;
            (1.0 / root) as f64
        }),
        _ => {
            return Err(Error::new(
                func.span(),
                "no function of counts by this name takes these arguments",
            ));
        }
    })
}

/// How a launch names a state's buffer: the accessor `state!` emits for it.
fn accessor(part: &Ident, store: Option<&Ident>) -> Ident {
    match store {
        Some(store) => format_ident!("{part}_{store}"),
        None => part.clone(),
    }
}

/// One launch's items: its type, its constants and its `Kernel` impl. `earlier` are the values
/// the launches before it write. The kernel's first launch is handed the launches after it
/// and the use's `requires`: whether the kernel takes a use is the first launch's to say.
fn expand_stage(
    decl: &Decl,
    stage: &Stage,
    ty: &Ident,
    doc: &str,
    earlier: &[&Ident],
    later: &[Ident],
    requires: Option<&Expr>,
) -> Result<TokenStream> {
    let library = &stage.library;

    // The symbol is picked by the elements of the operands `symbols` names, in a const: the
    // first arm whose elements are the use's. A use at elements no arm states is one the
    // kernel does not take.
    let picked = (stage.symbols.of.iter())
        .map(|picker| match picker {
            Picker::Elem(operand) => {
                let ty = decl.value(operand)?;
                Ok(quote!(<<#ty as crate::Value>::Elem as crate::Elem>::IS))
            }
            Picker::Count(count) => {
                let count = decl.expr(stage, count)?;
                Ok(quote!((#count)))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let mut arms = Vec::new();
    for (picks, symbol) in &stage.symbols.arms {
        let stated = (picks.iter())
            .map(|pick| match pick {
                Pick::Elem(elem) => {
                    let elem = elem_type(elem)?;
                    Ok(quote!(<#elem as crate::Elem>::IS))
                }
                Pick::Count(count) => Ok(quote!(#count)),
            })
            .collect::<Result<Vec<_>>>()?;
        arms.push(match stated.is_empty() {
            true => quote!({ (#symbol, true) }),
            false => quote! {
                if #(#picked == #stated)&&* { (#symbol, true) } else
            },
        });
    }
    // A symbol picked by no element is the one there is.
    let picks = match stage.symbols.of.is_empty() {
        true => quote!(#(#arms)*),
        false => quote!(#(#arms)* { ("", false) }),
    };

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

    let build = match &stage.build {
        Some(build) => quote!(#build),
        None => quote!(crate::launch::Build::PLAIN),
    };
    // Each constant it states a value for is a const, and an entry of the key by its kind.
    let mut consts = Vec::new();
    let (mut uints, mut ints, mut floats, mut bools) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut ulongs = Vec::new();
    for Const {
        name: constant,
        kind: stated,
        value,
    } in &stage.constants
    {
        let (const_ty, variant) = decl.constant(stated.as_ref(), value.as_ref())?;
        let Some(value) = value else {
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
        let source_name = constant.to_string();
        let entry = quote!((#source_name, Self::#constant));
        match variant.to_string().as_str() {
            "Uint" => uints.push(entry),
            "Ulong" => ulongs.push(entry),
            "Int" => ints.push(entry),
            "Float" => floats.push(entry),
            _ => bools.push(entry),
        }
    }

    // Each buffer binds a state's buffer, or a value the launch may read or write.
    for Bind {
        buffer,
        role,
        operand,
        store,
        ..
    } in &stage.binds
    {
        if store.is_some() {
            decl.state(operand)?;
            continue;
        }
        decl.value(operand)?;
        let written = decl.written().any(|w| w == operand);
        // A launch reads what the claim reads, and what a launch before it wrote.
        let readable = !written || earlier.contains(&operand);
        match role {
            Role::Read | Role::ReadAfter(_) if !readable => {
                return Err(Error::new(
                    operand.span(),
                    format!("`{buffer}` reads `{operand}`, which the kernel writes"),
                ));
            }
            Role::ReadAfter(before) => {
                decl.index(before)?;
            }
            Role::Write | Role::WriteIn(_) if !written => {
                return Err(Error::new(
                    operand.span(),
                    format!("`{buffer}` writes `{operand}`, which the kernel does not write"),
                ));
            }
            Role::WriteIn(place) => {
                decl.value(place)?;
            }
            Role::Read | Role::Write => {}
        }
    }

    // A use is one the kernel takes where every launch states a symbol for its elements and
    // it meets `requires`, which is of the use, in the first launch's constants.
    let requires = match requires {
        Some(condition) => {
            let condition = decl.expr(&decl.stages[0], condition)?;
            quote!(&& (#condition))
        }
        None => quote!(),
    };
    let later: Vec<TokenStream> = (later.iter())
        .map(|later| quote!(<#later<#(#params,)* D>>::PICKED.1))
        .collect();
    // An axis that covers a value's rows runs as many of its instances as cover the rows a
    // step runs: all of them where the step runs every row.
    let instances = (stage.instances.iter().zip(&stage.live))
        .map(|(e, live)| {
            let every = decl.expr(stage, e)?;
            match live {
                // A state's: as many as cover what a step reaches of it.
                Some(of) if decl.operand(of) == Some(Operand::State) => {
                    let state = decl.state(of)?;
                    let (ty, _) = decl.generic(&state.operand, Operand::State)?;
                    let kind = &state.kind;
                    Ok(quote! {
                        ((#every) * <#kind<#ty>>::LIVE).div_ceil(<#kind<#ty>>::LIVE_OF)
                    })
                }
                Some(of) => {
                    let ty = decl.value(of)?;
                    Ok(quote! {
                        ((#every) * <#ty as crate::Value>::LIVE.get())
                            .div_ceil(<#ty as crate::Value>::ROWS.get())
                    })
                }
                None => Ok(every),
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let lanes = (stage.lanes.iter())
        .map(|e| decl.expr(stage, e))
        .collect::<Result<Vec<_>>>()?;
    // The law of the grid holds wherever the kernel takes a use: its first launch says
    // whether it does.
    let holds = match &stage.holds {
        Some(law) => {
            let first = decl.type_ident();
            let message = format!(
                "`{}` is launched where its law does not hold: `{}`",
                decl.name,
                quote!(#law)
            );
            let law = decl.law(stage, law)?;
            quote! {
                assert!(
                    !<#first<#(#params,)* D> as crate::Kernel>::REQUIRES || (#law),
                    #message
                );
            }
        }
        None => quote!(),
    };

    Ok(quote! {
        #[doc = #doc]
        pub struct #ty<#(#params,)* D>(::core::marker::PhantomData<(#(#params,)* D)>);

        impl<#(#params,)* D> #ty<#(#params,)* D>
        where
            #bounds
        {
            #(#consts)*
            /// The symbol its `symbols` state for the use's elements, and whether they state
            /// one.
            pub const PICKED: (&'static str, bool) = #picks;
        }

        impl<#(#params,)* D> crate::Kernel for #ty<#(#params,)* D>
        where
            #bounds
        {
            const KEY: crate::Key = crate::Key {
                library: #library,
                symbol: Self::PICKED.0,
                uints: &[#(#uints),*],
                ulongs: &[#(#ulongs),*],
                ints: &[#(#ints),*],
                floats: &[#(#floats),*],
                bools: &[#(#bools),*],
                build: #build,
            };
            const REQUIRES: bool =
                Self::PICKED.1 #(&& #later)* #requires;
            const GRID: crate::launch::Grid = {
                #holds
                crate::launch::Grid::new([#(#instances),*], [#(#lanes),*])
            };
        }
    })
}

/// What a declaration that fills its claim emits: its type at one use, which says whether it
/// claims the use, and fills what it claims, each entry as the declaration states it.
fn expand_fill(decl: &Decl, fills: &Fills) -> Result<TokenStream> {
    let Decl { name, library, .. } = decl;
    let ty = format_ident!("{}", type_name(&name.to_string()), span = name.span());
    let claimed: Vec<String> = decl.claim.iter().map(|s| spell(&s.writes, &s.op)).collect();
    let doc = format!(
        "What `{name}` claims, `{}`, at one use: filled once, at load, where the kernels of the \
         library `{}` read it.",
        claimed.join("; "),
        library.value()
    );
    let (mut params, mut bounds) = (Vec::new(), Vec::new());
    for (operand, kind) in decl.all() {
        let (ty, bound) = decl.generic(operand, kind)?;
        params.push(ty);
        bounds.push(bound);
    }
    // It launches nothing, so neither its condition nor an entry reads a constant of a launch.
    let stage = |entry| Stage {
        library: library.clone(),
        build: None,
        symbols: Symbols {
            of: Vec::new(),
            arms: Vec::new(),
        },
        constants: Vec::new(),
        binds: Vec::new(),
        instances: Vec::new(),
        lanes: Vec::new(),
        live: Vec::new(),
        holds: None,
        entry,
    };
    let requires = match &decl.requires {
        Some(condition) => decl.expr(&stage(None), condition)?,
        None => quote!(true),
    };
    let Fills {
        value,
        row,
        col,
        of_col,
        entry,
    } = fills;
    // A fact of a column reads the column and the column's facts stated before it; an entry
    // reads its row, its column and each of the column's facts.
    let (mut facts, mut shared): (Vec<&Ident>, Vec<TokenStream>) = (Vec::new(), Vec::new());
    for (fact, column, of) in of_col {
        let mut read = vec![column.clone()];
        read.extend(facts.iter().map(|earlier| (*earlier).clone()));
        // It holds each earlier fact it names, at its column.
        let held: Vec<&Ident> = (facts.iter().copied())
            .filter(|earlier| names(of, earlier))
            .collect();
        let of = decl.expr(&stage(Some(read)), of)?;
        shared.push(quote! {
            let #fact: ::std::vec::Vec<f64> = (0..cols as u64)
                .map(|#column| {
                    #(let #held = #held[#column as usize];)*
                    #of
                })
                .collect();
        });
        facts.push(fact);
    }
    let mut read = vec![row.clone(), col.clone()];
    read.extend(facts.iter().map(|fact| (*fact).clone()));
    // An entry holds each fact of its column it names.
    let facts: Vec<&Ident> = (facts.into_iter())
        .filter(|fact| names(entry, fact))
        .collect();
    let entry = decl.expr(&stage(Some(read)), entry)?;
    let filled = decl.value(value)?;
    let fill_doc = format!(
        "Fill `{value}` where it lies: each entry as `{name}` states it of its row `{row}` and \
         its column `{col}`, computed in double precision and cast once, through single, to \
         the element. A column's facts are computed once, and the rows at once."
    );
    Ok(quote! {
        #[doc = #doc]
        pub struct #ty<#(#params),*>(::core::marker::PhantomData<(#(#params,)*)>);

        impl<#(#params),*> #ty<#(#params),*>
        where
            #(#bounds,)*
        {
            /// Whether the use is one it claims.
            pub const REQUIRES: bool = #requires;

            #[doc = #fill_doc]
            pub fn fill(#value: &mut [<#filled as crate::Value>::Elem])
            where
                <#filled as crate::Value>::Elem: crate::Real,
            {
                use ::rayon::prelude::*;
                let cols = <#filled as crate::Value>::COLS.get() as usize;
                #(#shared)*
                let rows = #value.par_chunks_exact_mut(cols).enumerate();
                rows.for_each(|(#row, entries)| {
                    let #row = #row as u64;
                    for (at, entry) in entries.iter_mut().enumerate() {
                        let #col = at as u64;
                        #(let #facts = #facts[at];)*
                        let real: f64 = #entry;
                        *entry = <<#filled as crate::Value>::Elem as crate::Real>::of(real as f32);
                    }
                });
            }
        }
    })
}

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    let decl: Decl = syn::parse2(input)?;
    if let Some(fills) = &decl.fills {
        return expand_fill(&decl, fills);
    }
    let Decl { name, library, .. } = &decl;
    let ty = format_ident!("{}", type_name(&name.to_string()), span = name.span());

    let claimed: Vec<String> = decl.claim.iter().map(|s| spell(&s.writes, &s.op)).collect();
    let claimed = claimed.join("; ");

    let stage_types = decl.stage_idents();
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
        // Whether the kernel takes a use is its first launch's to say.
        let (later, requires): (&[Ident], _) = match at {
            0 => (&stage_types[1..], decl.requires.as_ref()),
            _ => (&[], None),
        };
        stages.push(expand_stage(
            &decl, stage, stage_ty, &doc, &earlier, later, requires,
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
        let by_role = (decl.stored.iter()).any(|(o, kind)| o == operand && kind.by_role())
            || decl.roles.iter().any(|(own, _, _)| own == operand);
        if kind == Operand::Value && !bound.contains(&operand) && !by_role {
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
        let (elem, rows, cols, live) = match decl.shapes.iter().find(|s| s.value == *written) {
            Some(stated) => {
                let elem = match &stated.elem {
                    ElemOf::Type(elem) => elem_type(elem)?,
                    ElemOf::Operand(operand) => {
                        let of = shaped(operand)?;
                        quote!(<#of as crate::Value>::Elem)
                    }
                };
                let rows = shape_expr(&decl, &stated.rows, &shaped, Run::Every)?;
                let cols = shape_expr(&decl, &stated.cols, &shaped, Run::Every)?;
                // The rows a step runs: as stated, or the value's rows of the rows run of
                // each value they are read from.
                let live = match &stated.live {
                    Some(of) => {
                        let state = decl.state(of)?;
                        let (ty, _) = decl.generic(&state.operand, Operand::State)?;
                        let kind = &state.kind;
                        quote!(<#kind<#ty>>::LIVE)
                    }
                    None => shape_expr(&decl, &stated.rows, &shaped, Run::Live)?,
                };
                (elem, rows, cols, live)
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
                    quote!(<#of as crate::Value>::Elem),
                    quote!(<#of as crate::Value>::ROWS.get()),
                    quote!(<#of as crate::Value>::COLS.get()),
                    quote!(<#of as crate::Value>::LIVE.get()),
                )
            }
        };
        let gathered = decl.gathers.as_ref() == Some(written);
        let doc = format!("The shape of `{written}`, which `{name}` writes, from what it reads.");
        shapes.push(quote! {
            #[doc = #doc]
            pub struct #shape<#(#read),*>(::core::marker::PhantomData<(#(#read,)*)>);

            impl<#(#read),*> crate::Value for #shape<#(#read),*>
            where
                #(#read_bounds,)*
            {
                type Elem = #elem;
                const ROWS: crate::Rows = crate::Rows::new(#rows);
                const COLS: crate::Cols = crate::Cols::new(#cols);
                const LIVE: crate::Rows = crate::Rows::new(#live);
                const GATHERED: bool = #gathered;
            }
        });
    }
    if let Some(stray) = (decl.gathers.iter()).find(|g| !decl.claim.iter().any(|s| s.writes == **g))
    {
        return Err(Error::new(
            stray.span(),
            format!("`{stray}` is gathered and the kernel's claim does not write it"),
        ));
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

    // The shim launches every launch, in order: it sets each one's pipeline, binds each
    // buffer where its operand lies, and runs it over its grid.
    let launch_bounds: Vec<TokenStream> = (stage_types.iter())
        .map(|stage| quote!(#stage<#(#params,)* D>: crate::Kernel))
        .collect();
    // Where each operand lies: a value's address, and a state's buffers with the layer read.
    let layer = |operand: &Ident| format_ident!("{operand}_layer");
    let lies = decl.lies_ident();
    let (mut taken, mut woven) = (Vec::new(), Vec::new());
    for (operand, kind) in decl.all() {
        match kind {
            Operand::Value if !decl.placed(operand) => {}
            Operand::Value => {
                let doc = format!("Where `{operand}` lies.");
                taken.push(quote!(#[doc = #doc] pub #operand: crate::launch::Address));
            }
            Operand::Scalar => {}
            Operand::State => {
                let state = decl.state(operand)?;
                let (of, bound) = decl.generic(operand, Operand::State)?;
                let held = state.beside(&format!("{}Held", state.kind_name()));
                let layer = layer(operand);
                let doc = format!("The buffers `{operand}` is held in.");
                let layer_doc = format!("The layer of `{operand}` this use reads.");
                taken.push(quote!(#[doc = #doc] pub #operand: &'held #held<#of>));
                taken.push(quote!(#[doc = #layer_doc] pub #layer: crate::launch::Layer));
                woven.push((of, bound));
            }
        }
    }
    let (woven, woven_bounds): (Vec<Ident>, Vec<TokenStream>) = woven.into_iter().unzip();
    let held = match woven.is_empty() {
        true => quote!(),
        false => quote!('held,),
    };
    let anon = match woven.is_empty() {
        true => quote!(),
        false => quote!('_,),
    };
    let mut launches = Vec::new();
    // What the launches since the last barrier read and wrote: a value by its name, a state's
    // buffer by its state, part and name.
    let spelled = |bind: &Bind| match &bind.store {
        Some((part, store)) => {
            let state = decl.state(&bind.operand).map(|s| s.operand.to_string());
            let store = store.as_ref().map_or(String::new(), Ident::to_string);
            state.map(|state| format!("{state}.{part}.{store}"))
        }
        None => Ok(bind.operand.to_string()),
    };
    let (mut read, mut wrote): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
    for (stage_at, (stage, stage_ty)) in decl.stages.iter().zip(&stage_types).enumerate() {
        let mut bound = Vec::new();
        // A launch waits for the ones before it where it reads or writes what one of them
        // wrote, or writes what one of them read.
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        for bind in &stage.binds {
            let name = spelled(bind)?;
            match bind.role {
                Role::Read | Role::ReadAfter(_) => reads.push(name),
                Role::Write => writes.push(name),
                Role::WriteIn(ref place) => {
                    writes.push(name);
                    writes.push(place.to_string());
                }
            }
        }
        let waits = reads.iter().chain(&writes).any(|name| wrote.contains(name))
            || writes.iter().any(|name| read.contains(name));
        if waits {
            bound.push(quote!(on.barrier();));
            (read, wrote) = (Vec::new(), Vec::new());
        }
        read.extend(reads);
        wrote.extend(writes);
        for bind in &stage.binds {
            let index = proc_macro2::Literal::u64_unsuffixed(u64::from(bind.index));
            if let Some((part, store)) = &bind.store {
                let state = decl.state(&bind.operand)?;
                let (held, layer) = (&state.operand, layer(&state.operand));
                let buffer = accessor(part, store.as_ref());
                bound.push(quote!(on.bind::<#index>(lies.#held.#buffer(lies.#layer));));
                continue;
            }
            // An operand read directly after another is in that one's buffer.
            if matches!(bind.role, Role::ReadAfter(_)) {
                continue;
            }
            decl.value(&bind.operand)?;
            let address = &bind.operand;
            bound.push(quote!(on.bind::<#index>(lies.#address);));
        }
        let kernel = quote!(<#stage_ty<#(#params,)* D> as crate::Kernel>);
        launches.push(quote! {
            #(#bound)*
            on.kernel(pipelines[#stage_at]);
            on.run(#kernel::GRID);
        });
    }
    let count = decl.stages.len();
    let lies_doc = format!("Where each operand of a use of `{name}` lies.");
    let launch_doc = format!(
        "Launch `{name}` at this use, `{claimed}`: each launch's pipeline is set, each buffer of \
         its signature is bound where its operand lies, and it is run over its grid."
    );
    Ok(quote! {
        #(#stages)*

        #(#shapes)*

        #[doc = #lies_doc]
        pub struct #lies<#held #(#woven_bounds,)*> {
            #(#taken,)*
        }

        #[doc = #launch_doc]
        pub fn #name<#(#params,)* D>(
            on: &mut crate::launch::Launcher<'_>,
            pipelines: [&crate::launch::Pipeline; #count],
            lies: #lies<#anon #(#woven,)*>,
        )
        where
            #(#bounds,)*
            #(#launch_bounds,)*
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

/// Which of a value's rows an extent reads where it reads `rows(v)`: all it has, or those a
/// step runs.
#[derive(Clone, Copy)]
enum Run {
    Every,
    Live,
}

/// A shape's extent: integers, `+ - * /`, parentheses, `rows(v)` and `cols(v)` of a value the
/// kernel reads or writes, an extent of a state (`s.page`, `s.part[n]`), a const of the
/// declaration's file, `min`, `max`, `round_up`, `div_ceil`, `clamp`, and a `const fn` of the
/// declaration's file.
fn shape_expr(
    decl: &Decl,
    e: &Expr,
    shaped: &dyn Fn(&Ident) -> Result<TokenStream>,
    run: Run,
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
            let inner = shape_expr(decl, &inner.expr, shaped, run)?;
            Ok(quote!((#inner)))
        }
        Expr::Binary(b)
            if matches!(
                b.op,
                BinOp::Add(_) | BinOp::Sub(_) | BinOp::Mul(_) | BinOp::Div(_)
            ) =>
        {
            let (lhs, rhs) = (
                shape_expr(decl, &b.left, shaped, run)?,
                shape_expr(decl, &b.right, shaped, run)?,
            );
            let op = &b.op;
            Ok(quote!(#lhs #op #rhs))
        }
        Expr::Call(call) => {
            let Some(func) = (match &*call.func {
                Expr::Path(func) => func.path.get_ident(),
                _ => None,
            }) else {
                return Err(Error::new_spanned(
                    call,
                    "a shape calls a function by its name",
                ));
            };
            let args: Vec<&Expr> = call.args.iter().collect();
            match (func.to_string().as_str(), args.as_slice()) {
                (extent @ ("rows" | "cols"), [v]) if value_ref(v).is_some() => {
                    let of = shaped(&value_ref(v).expect("it names a value"))?;
                    let extent = match (extent, run) {
                        ("rows", Run::Live) => format_ident!("LIVE"),
                        _ => format_ident!("{}", extent.to_uppercase()),
                    };
                    Ok(quote!(<#of as crate::Value>::#extent.get()))
                }
                ("min" | "max" | "round_up" | "div_ceil", [_, _]) | ("clamp", [_, _, _]) => {
                    let args = (args.iter())
                        .map(|a| shape_expr(decl, a, shaped, run))
                        .collect::<Result<Vec<_>>>()?;
                    math(func, &args)
                }
                ("rows" | "cols" | "min" | "max" | "round_up" | "div_ceil" | "clamp", _) => {
                    Err(Error::new_spanned(
                        call,
                        "expected `rows(v)`, `cols(v)`, `min(a, b)`, `max(a, b)`, \
                         `round_up(n, to)`, `div_ceil(n, by)` or `clamp(n, low, high)`",
                    ))
                }
                // Any other function is a `const fn` of the declaration's own file, as in a
                // launch's expressions: an extent a law of the target's fixes.
                _ => {
                    let args = (args.iter())
                        .map(|a| shape_expr(decl, a, shaped, run))
                        .collect::<Result<Vec<_>>>()?;
                    Ok(quote!(#func(#(#args),*)))
                }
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
#[cfg(test)]
pub(crate) fn declared(source: &str) -> Result<Vec<Decl>> {
    (crate::scan::written(source, "kernel")?.into_iter())
        .map(|(module, tokens)| {
            let mut decl: Decl = syn::parse2(tokens)?;
            decl.module = module;
            Ok(decl)
        })
        .collect()
}

/// The claim inventory: every `kernel!` declaration of the Rust files under `dir`, in the
/// files' order by path. The declarations are the scan: nothing reads a kernel's source.
pub(crate) fn inventory(dir: &std::path::Path) -> Result<Vec<Decl>> {
    (crate::scan::invocations(dir, "kernel")?.into_iter())
        .map(|written| {
            let mut decl: Decl =
                syn::parse2(written.tokens).map_err(|e| crate::scan::within(&written.file, e))?;
            decl.module = written.module;
            Ok(decl)
        })
        .collect()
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

    /// A weight a checkpoint stores is read by its storage's tensors: each is a value the use
    /// hands the kernel after the claim's own, and a buffer binds one of them, never the weight.
    #[test]
    fn a_stored_weight_is_read_by_its_tensors() {
        let stated = |bind: &str| {
            let source = format!(
                r#"kernel! {{
                    qmv in "lib",
                    symbols: {{ (elem(x), elem(w.scale)) = (bf16, f16) => qmv_bf16_s_f16 }},
                    stored: {{ w: weight }},
                    claims: {{ y = gemm(x, w) }},
                    shape: {{ y = [rows(x), cols(w)] of elem(x) }},
                    const: {{ K = cols(x), N = cols(w), WORDS = cols(w.codes) }},
                    bind: {{ {bind}, x = read x, y = write y }},
                    grid: [cols(w), 1, 1] of [32, 1, 1],
                }}"#
            );
            declared(&source)
        };
        let found = stated("w = read w.codes, scales = read w.scale, biases = read w.offset")
            .expect("a weight read by its tensors parses");
        let read: Vec<String> = found[0]
            .operands
            .iter()
            .map(|(o, _)| o.to_string())
            .collect();
        assert_eq!(read, ["x", "w", "w_codes", "w_scale", "w_offset"]);
        let emitted = expand(
            "qmv in \"lib\",
            symbols: { (elem(x), elem(w.scale)) = (bf16, f16) => qmv_bf16_s_f16 },
            stored: { w: weight },
            claims: { y = gemm(x, w) },
            shape: { y = [rows(x), cols(w)] of elem(x) },
            const: { K = cols(x) },
            bind: { w = read w.codes, scales = read w.scale, x = read x, y = write y },
            grid: [cols(w), 1, 1] of [32, 1, 1],"
                .parse()
                .expect("tokens"),
        )
        .expect("it expands")
        .to_string();
        assert!(emitted.contains("pub struct Qmv < X , W , WCodes , WScale , WOffset , Y , D >"));
        // Where a use lies names the tensors a buffer binds, and neither the weight nor a
        // tensor no buffer binds.
        assert!(emitted.contains("pub w_codes : crate :: launch :: Address"));
        assert!(emitted.contains("pub w_scale : crate :: launch :: Address"));
        assert!(!emitted.contains("pub w_offset : crate :: launch :: Address"));
        assert!(!emitted.contains("pub w : crate :: launch :: Address"));

        let Err(whole) = stated("w = read w") else {
            panic!("a weight bound whole parses");
        };
        assert!(
            whole
                .to_string()
                .contains("is stored as its scheme's tensors")
        );
        let Err(unknown) = stated("w = read w.codes, g = read x.codes") else {
            panic!("a tensor of an operand that is not stored parses");
        };
        assert!(
            unknown
                .to_string()
                .contains("is a tensor of a stored operand")
        );
    }

    /// A value of the kernel's own may have an extent a law of the target's fixes, a `const fn`
    /// of the declaration's file as a launch's expressions call one; and a buffer has its
    /// parameter's name, even one Rust keeps.
    #[test]
    fn a_shape_calls_a_files_function_and_a_buffer_has_its_parameters_name() {
        let emitted = expand(
            "split in \"lib\",
            symbols: { elem(x) = bf16 => split_bf16 },
            claims: { y = gemm(x, w) },
            shape: { y = [rows(x), cols(w)] of elem(x) },
            scratch: { parts = [stretches(rows(x), cols(w)) * rows(x), cols(w)] of elem(x) },
            const: { M = rows(x) },
            bind: { w = read w, x = read x, y = write parts },
            grid: [cols(w), 1, stretches(rows(x), cols(w))] of [32, 1, 1],
            then: {
                symbols: { elem(x) = bf16 => sum_bf16 },
                const: { M = rows(x) },
                bind: { out = write y, in = read parts },
                grid: [rows(x), 1, 1] of [32, 1, 1],
            },"
            .parse()
            .expect("tokens"),
        )
        .expect("it expands")
        .to_string();
        assert!(emitted.contains("pub struct SplitParts < X , W >"));
        assert!(emitted.contains(
            "stretches (< X as crate :: Value > :: ROWS . get () , < W as crate :: Value > :: \
             COLS . get ()) * < X as crate :: Value > :: ROWS . get ()"
        ));
    }

    /// The rows a step runs reach a launch's grid and its law, and nothing a kernel is picked
    /// or built by: an axis that covers a value's rows is cut to those run, a written value
    /// runs as many rows as what its rows are read from, and a constant, a condition or a
    /// grid that would read them does not parse.
    #[test]
    fn the_rows_a_step_runs_cut_a_grid_and_pick_nothing() {
        let stated = |constant: &str, requires: &str, holds: &str| {
            let source = format!(
                "attend in \"lib\",
                symbols: {{ elem(q) = bf16 => attend_bf16 }},
                state: {{ ids: crate::state::Tokens, blocks: crate::state::Blocks }},
                claims: {{ y = attention(q, ids, blocks) }},
                shape: {{ y = [rows(q), cols(q)] of elem(q) }},
                const: {{ M = {constant} }},
                bind: {{ q = read q, bounds = read blocks.bounds, ids = read ids.ids, y = write y }},
                requires: {requires},
                grid: [cols(q), rows(q), 1] of [32, 1, 1],
                live: [_, q],
                holds: {holds},"
            );
            expand(source.parse().expect("tokens")).map(|emitted| emitted.to_string())
        };
        let law = "live(q) == blocks.bounds(blocks.bounds[0] - 1)";
        let emitted = stated("rows(q)", "rows(q) > 1", law).expect("it expands");
        // The axis that covers `q`'s rows runs the instances that cover those a step runs.
        assert!(emitted.contains(
            "((< Q as crate :: Value > :: ROWS . get ()) * < Q as crate :: Value > :: LIVE . \
             get ()) . div_ceil (< Q as crate :: Value > :: ROWS . get ())"
        ));
        // What it writes runs as many rows as the value its rows are read from.
        assert!(emitted.contains(
            "const LIVE : crate :: Rows = crate :: Rows :: new (< Q as crate :: Value > :: LIVE \
             . get ()) ;"
        ));
        // Its law fails the build wherever the kernel takes a use it does not hold at.
        assert!(emitted.contains(
            "assert ! (! < Attend < Q , IdsAt , BlocksAt , Y , D > as crate :: Kernel > :: \
             REQUIRES || (< Q as crate :: Value > :: LIVE . get () == < crate :: state :: Blocks \
             < BlocksAt >> :: bounds ("
        ));
        let refused = |constant: &str, requires: &str| match stated(constant, requires, law) {
            Ok(_) => panic!("`{constant}`, `{requires}` expands"),
            Err(refused) => refused.to_string(),
        };
        assert!(refused("ids.live", "rows(q) > 1").contains("no fact a kernel is picked or built"));
        assert!(refused("rows(q)", "ids.live > 1").contains("no fact a kernel is picked or built"));
        assert!(
            refused("rows(q)", "blocks.bounds(1) == rows(q)")
                .contains("is read by a launch's law alone")
        );
        assert!(refused("live(q)", "rows(q) > 1").contains("are read by a launch's law alone"));
        assert!(refused("rows(q)", "live(q) > 1").contains("are read by a launch's law alone"));
    }

    /// A line of `symbols` that states alternatives states every choice of them, each spelled
    /// into its template; a symbol named outright is one choice's.
    #[test]
    fn a_line_of_symbols_states_every_choice_of_its_pattern() {
        let parsed = |symbols: &str| {
            syn::parse::Parser::parse_str(parse_symbols, symbols).map(|symbols| {
                (symbols.arms.iter())
                    .map(|(_, symbol)| symbol.clone())
                    .collect::<Vec<String>>()
            })
        };
        let all = parsed(
            r#"(elem(x), elem(w.scale), GROUP) = (f16 | bf16, f16, 32 | 64) => "qmv_{}_s_{}_gs_{}",
               (elem(x), elem(w.scale), GROUP) = (bf16, bf16, 64) => qmv_wide"#,
        )
        .expect("a pattern and a symbol parse");
        assert_eq!(
            all,
            [
                "qmv_f16_s_f16_gs_32",
                "qmv_f16_s_f16_gs_64",
                "qmv_bf16_s_f16_gs_32",
                "qmv_bf16_s_f16_gs_64",
                "qmv_wide",
            ]
        );
        let Err(several) = parsed("elem(x) = f16 | bf16 => qmv") else {
            panic!("one symbol for two choices parses");
        };
        assert!(
            several
                .to_string()
                .contains("several choices have a template")
        );
        // A picker the name does not spell picks without a place.
        let placed = parsed(r#"(elem(x), elem(w), GROUP) = (f16, u32, 32 | 64) => "qmv_{2}_{0}""#)
            .expect("places by number parse");
        assert_eq!(placed, ["qmv_32_f16", "qmv_64_f16"]);
        let Err(past) = parsed(r#"(elem(x), GROUP) = (f16, 64) => "qmv_{}_{}_{}""#) else {
            panic!("a template of more places than pickers parses");
        };
        assert!(past.to_string().contains("is past the 2 the arm picks by"));
    }

    /// A declaration that fills what it claims launches nothing, and every operand it reads is a
    /// fact of the checkpoint: its type at a use says only whether it claims the use.
    #[test]
    fn what_is_filled_at_load_launches_nothing() {
        let decl: Decl = syn::parse_str(
            r#"table_of in "lib",
               claims: { table = table_of(base, width) },
               shape: { table = [reach, head_dim / 2] of act },
               requires: width == 64.0,
               fills: {
                   turn[lane] = pow(base, float(lane) / width);
                   table[at, lane] = cos(float(at) * turn)
               }"#,
        )
        .expect("parses");
        assert!(decl.stages.is_empty());
        assert!(
            decl.operands
                .iter()
                .all(|(_, kind)| matches!(kind, Operand::Scalar))
        );
        let fills = decl.fills.as_ref().expect("it fills");
        let emitted = expand_fill(&decl, fills).expect("expands").to_string();
        assert!(emitted.contains("pub struct TableOf < Base , Width , Table >"));
        assert!(emitted.contains("pub const REQUIRES : bool"));
        assert!(!emitted.contains("Launcher"));
        // It fills what it claims itself: an entry is the declaration's expression.
        assert!(
            emitted.contains("pub fn fill (table : & mut [< Table as crate :: Value > :: Elem])")
        );
        // A fact of a column is computed once, and an entry reads its column's.
        assert!(
            emitted.contains("map (| lane | { f64 :: powf (< Base as crate :: Scalar > :: VALUE")
        );
        assert!(emitted.contains("let turn = turn [at] ;"));
        assert!(emitted.contains("let real : f64 = f64 :: cos (((at) as f64) * turn) ;"));
    }

    /// A column's fact reads the facts stated before it, and a field of a scalar the kernel
    /// claims is a scalar the use hands it, after the claim's own.
    #[test]
    fn a_fill_reads_a_scalars_fields_and_a_columns_earlier_facts() {
        let decl: Decl = syn::parse_str(
            r#"table_of in "lib",
               claims: { table = table_of(base, stretch) },
               shape: { table = [reach, head_dim] of act },
               requires: stretch != 1.0 && stretch.low > 0.0,
               fills: {
                   plain[lane] = pow(base, float(lane));
                   turn[lane] = select(plain < stretch.high, plain, plain / stretch);
                   table[at, lane] = cos(float(at) * turn)
               }"#,
        )
        .expect("parses");
        let read: Vec<String> = decl.operands.iter().map(|(o, _)| o.to_string()).collect();
        assert_eq!(read, ["base", "stretch", "stretch_low", "stretch_high"]);
        let reads = decl.reads().expect("its operands");
        assert!(matches!(
            &reads[2],
            (own, Reads::Field { of, field })
                if own == "stretch_low" && of == "stretch" && field == "low"
        ));
        let fills = decl.fills.as_ref().expect("it fills");
        let emitted = expand_fill(&decl, fills).expect("expands").to_string();
        assert!(
            emitted.contains(
                "pub struct TableOf < Base , Stretch , StretchLow , StretchHigh , Table >"
            )
        );
        assert!(emitted.contains("< StretchLow as crate :: Scalar > :: VALUE > 0.0"));
        // The second fact reads the first at its column.
        assert!(emitted.contains("map (| lane | { let plain = plain [lane as usize] ;"));
        assert!(emitted.contains("< StretchHigh as crate :: Scalar > :: VALUE"));

        // A field of what is no scalar of the claim is no state's either.
        let refused = syn::parse_str::<Decl>(
            r#"t in "lib",
               claims: { table = table_of(base) },
               shape: { table = [reach, head_dim] of act },
               fills: { table[at, lane] = other.low }"#,
        )
        .and_then(|decl| expand_fill(&decl, decl.fills.as_ref().expect("it fills")));
        assert!(
            refused
                .expect_err("`other` is nothing the kernel claims")
                .to_string()
                .contains("`other` is no state of the kernel")
        );
    }

    /// What is filled at load states one claim, `fills` and `requires`: a launch's part beside
    /// them is refused where it is written.
    #[test]
    fn what_is_filled_at_load_states_no_launch() {
        let refused = |written: &str| match syn::parse_str::<Decl>(written) {
            Ok(_) => panic!("`{written}` parsed"),
            Err(error) => error.to_string(),
        };
        let says = "fills what it claims at load";
        let claims = "claims: { table = table_of(base) }";
        let shape = "shape: { table = [reach, head_dim] of act }";
        let fills = "fills: { table[at, lane] = base }";
        // A launch's part, no shape, a second claim, and an element that is not the
        // activations'.
        for written in [
            format!(r#"t in "lib", {claims}, {shape}, {fills}, grid: [1, 1, 1] of [1, 1, 1]"#),
            format!(r#"t in "lib", {claims}, {fills}"#),
            format!(
                r#"t in "lib", claims: {{ table = table_of(base); other = more(base) }},
                   {shape}, {fills}"#
            ),
            format!(
                r#"t in "lib", {claims}, shape: {{ table = [reach, head_dim] of bf16 }},
                   {fills}"#
            ),
            // An entry of a value it does not claim.
            format!(r#"t in "lib", {claims}, {shape}, fills: {{ other[at, lane] = base }}"#),
        ] {
            assert!(refused(&written).contains(says), "{written}");
        }
        // A real function is of an entry alone: no condition is made with one.
        let conditioned =
            format!(r#"t in "lib", {claims}, {shape}, {fills}, requires: cos(base) == 1.0"#);
        let decl: Decl = syn::parse_str(&conditioned).expect("parses");
        let fills = decl.fills.as_ref().expect("it fills");
        let refused = expand_fill(&decl, fills).expect_err("refused").to_string();
        assert!(
            refused.contains("no constant is made with them"),
            "{refused}"
        );
    }
}
