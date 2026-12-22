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
//! Nothing parses a shader: the declaration is the kernel's facts.
//!
//! - **`claims`** is the subtree it claims: one or more statements `out = op(…)`, `;` between
//!   them. An argument is an operand's name or a nested `op(…)`; a later statement may read a
//!   value an earlier one writes. `r = add(a, b); y = rmsnorm(r, w, eps = eps)` claims an add
//!   and the norm of its sum, and writes both. A positional operand is a value
//!   (`scratchy_inference::kernel::Value`), a keyword one a scalar (`…::Scalar`).
//! - **`shape`**, optional: `y = [rows, cols] of elem(x)` states a written value's extents and
//!   whose element it has. A value with none has the shape and element of its op's first
//!   argument.
//! - **`symbols`** picks the symbol by the element types named on the left; the types on the
//!   right are `f16`, `bf16` (`half`'s) or `f32`.
//! - **`const`** lists the constants of the kernel's shader, each under the name the shader
//!   reads it by. A float literal or a scalar operand is a float constant; `true` or `false` is
//!   a boolean; anything else is an unsigned integer. `NAME: int = …` states the kind where the
//!   shader reads another (`int`, `uint`, `float`, `bool`). `NAME: uint = unset` is a constant
//!   of the shader this kernel leaves unset: the shader reads its `NAME_SET` as false.
//! - **`bind`** lists the buffers the kernel binds, each with its role: `read x`, `write y`, or
//!   `write y in x` for a value written in place, in `x`'s buffer. `read a + b` is one buffer the
//!   kernel reads two operands from, `b` directly after `a`. A buffer's index is one past the
//!   buffer before it, from 0; `name @ 16 = …` states it where the kernel's signature skips.
//! - **`requires`**, optional: a condition of the use under which the kernel claims it.
//! - **Expressions:** `rows(v)` and `cols(v)` of a value operand, a scalar operand by its name,
//!   an earlier constant by its name, `D::FACT` of the device (the crate's `Device` trait),
//!   integers, `+ - * / %`, comparisons with `&&` and `||`, `min`, `max`, `round_up`,
//!   `div_ceil`, `next_power_of_two` and `clamp`, and a name in capitals, a const of the
//!   declaration's own file.
//!
//! It emits, for `rmsnorm`:
//! - the type `Rmsnorm<X, W, Eps, Y, D>`, the kernel at one use, generic over the types of the
//!   operands it reads (in the claim's order), the values it writes, and the device. It
//!   implements `scratchy_inference::kernel::Kernel`, the kernel's entry in the claim inventory:
//!   its key (library, symbol, constants), grid, whether the use meets `requires`, and each
//!   buffer's operand and role, all consts computed from those types;
//! - the type `RmsnormY<X, W, Eps>`, the shape of the value it writes as a function of what it
//!   reads: the caller's value takes its element and extents from it;
//! - the function `rmsnorm`, generic the same way, which launches that use on a
//!   `scratchy_inference::kernel::Launch`.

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
}

struct Symbols {
    /// The operands whose element types pick the symbol.
    of: Vec<Ident>,
    /// Each arm: the element types, then the symbol.
    arms: Vec<(Vec<Ident>, Ident)>,
}

/// An op of the claimed subtree, over operands and nested ops.
struct Op {
    name: Ident,
    args: Vec<Arg>,
    kwargs: Vec<(Ident, Arg)>,
}

enum Arg {
    Named(Ident),
    Nested(Op),
}

/// One statement of the claim: the value an op writes.
struct Statement {
    writes: Ident,
    op: Op,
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
}

/// `y = [rows, cols] of elem(x)`: a written value's extents and whose element it has.
struct Shape {
    value: Ident,
    rows: Expr,
    cols: Expr,
    elem: Ident,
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
        let elem = elem_of(&input.parse()?)?;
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

struct Decl {
    name: Ident,
    library: LitStr,
    symbols: Symbols,
    claim: Vec<Statement>,
    /// The operands it reads, in the claim's order.
    operands: Vec<(Ident, Operand)>,
    /// Each constant: its name, the kind it states (`int`, `uint`, `float`, `bool`), and its
    /// value, or none where the kernel leaves it unset.
    constants: Vec<(Ident, Option<Ident>, Option<Expr>)>,
    binds: Vec<Bind>,
    requires: Option<Expr>,
    /// The shapes it states of the values it writes.
    shapes: Vec<Shape>,
    groups: Vec<Expr>,
    threads: Vec<Expr>,
}

/// `elem(x)` → `x`.
fn elem_of(e: &Expr) -> Result<Ident> {
    if let Expr::Call(call) = e
        && let Expr::Path(func) = &*call.func
        && func.path.is_ident("elem")
        && let Some(Expr::Path(arg)) = call.args.first()
        && call.args.len() == 1
        && let Some(operand) = arg.path.get_ident()
    {
        return Ok(operand.clone());
    }
    Err(Error::new_spanned(e, "expected `elem(<operand>)`"))
}

fn parse_symbols(input: ParseStream) -> Result<Symbols> {
    let mut symbols = Symbols {
        of: Vec::new(),
        arms: Vec::new(),
    };
    while !input.is_empty() {
        let lhs: Expr = input.parse()?;
        let of = match &lhs {
            Expr::Tuple(t) => t.elems.iter().map(elem_of).collect::<Result<Vec<_>>>()?,
            other => vec![elem_of(other)?],
        };
        if symbols.arms.is_empty() {
            symbols.of = of;
        } else if symbols.of != of {
            return Err(Error::new_spanned(
                &lhs,
                "every arm picks by the same operands",
            ));
        }
        input.parse::<Token![=]>()?;
        let elems: Vec<Ident> = if input.peek(syn::token::Paren) {
            let inner;
            parenthesized!(inner in input);
            Punctuated::<Ident, Token![,]>::parse_terminated(&inner)?
                .into_iter()
                .collect()
        } else {
            vec![input.parse()?]
        };
        if elems.len() != symbols.of.len() {
            return Err(Error::new_spanned(&lhs, "one element type per operand"));
        }
        input.parse::<Token![=>]>()?;
        symbols.arms.push((elems, input.parse()?));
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
fn parse_claim(input: ParseStream) -> Result<Vec<Statement>> {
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

        let (mut symbols, mut claim, mut constants, mut binds, mut requires, mut grid) =
            (None, None, None, None, None, None);
        let mut shapes = None;
        while !input.is_empty() {
            let key = match input.peek(Token![const]) {
                true => {
                    let kw: Token![const] = input.parse()?;
                    Ident::new("const", kw.span)
                }
                false => input.parse()?,
            };
            input.parse::<Token![:]>()?;
            let twice = |set: bool| match set {
                true => Err(Error::new(key.span(), format!("`{key}` is stated twice"))),
                false => Ok(()),
            };
            match key.to_string().as_str() {
                "symbols" => {
                    twice(symbols.is_some())?;
                    let body;
                    braced!(body in input);
                    symbols = Some(parse_symbols(&body)?);
                }
                "claims" => {
                    twice(claim.is_some())?;
                    let body;
                    braced!(body in input);
                    claim = Some(parse_claim(&body)?);
                }
                "const" => {
                    twice(constants.is_some())?;
                    let body;
                    braced!(body in input);
                    let mut found: Vec<(Ident, Option<Ident>, Option<Expr>)> = Vec::new();
                    while !body.is_empty() {
                        let constant: Ident = body.parse()?;
                        if found.iter().any(|(seen, ..)| *seen == constant) {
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
                                format!(
                                    "`{constant}` is unset: state its kind, `{constant}: uint = unset`"
                                ),
                            ));
                        }
                        found.push((constant, kind, (!unset).then_some(value)));
                        if !body.is_empty() {
                            body.parse::<Token![,]>()?;
                        }
                    }
                    constants = Some(found);
                }
                "bind" => {
                    twice(binds.is_some())?;
                    let body;
                    braced!(body in input);
                    binds = Some(parse_binds(&body)?);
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
                "grid" => {
                    twice(grid.is_some())?;
                    let groups = exprs(input)?;
                    let of: Ident = input.parse()?;
                    if of != "of" {
                        return Err(Error::new(of.span(), "expected `[groups] of [threads]`"));
                    }
                    grid = Some((groups, exprs(input)?));
                }
                _ => {
                    return Err(Error::new(
                        key.span(),
                        format!(
                            "`{key}` is not part of a kernel: symbols, claims, shape, const, bind, \
                             requires, grid"
                        ),
                    ));
                }
            }
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
        }
        let need = |what: &str| Error::new(name.span(), format!("`{name}` states no `{what}`"));
        let claim = claim.ok_or_else(|| need("claims"))?;
        let (groups, threads) = grid.ok_or_else(|| need("grid"))?;
        if groups.len() != 3 || threads.len() != 3 {
            return Err(Error::new(
                name.span(),
                "a grid is `[x, y, z] of [x, y, z]`",
            ));
        }
        Ok(Self {
            library,
            symbols: symbols.ok_or_else(|| need("symbols"))?,
            operands: operands(&claim)?,
            claim,
            constants: constants.ok_or_else(|| need("const"))?,
            binds: binds.ok_or_else(|| need("bind"))?,
            requires,
            shapes: shapes.unwrap_or_default(),
            groups,
            threads,
            name,
        })
    }
}

/// An operand's type parameter: its name in UpperCamelCase.
fn param(operand: &Ident) -> Ident {
    format_ident!("{}", type_name(&operand.to_string()), span = operand.span())
}

impl Decl {
    /// Every operand, the ones it reads then the values it writes: the type parameters' order.
    fn all(&self) -> impl Iterator<Item = (&Ident, Operand)> {
        let read = self.operands.iter().map(|(name, kind)| (name, *kind));
        read.chain(self.claim.iter().map(|s| (&s.writes, Operand::Value)))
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

    /// An expression of the claimed values, the device and the earlier constants.
    fn expr(&self, e: &Expr) -> Result<TokenStream> {
        use syn::BinOp;
        match e {
            Expr::Lit(lit) => Ok(quote!(#lit)),
            Expr::Paren(inner) => {
                let inner = self.expr(&inner.expr)?;
                Ok(quote!((#inner)))
            }
            Expr::Unary(u) if matches!(u.op, syn::UnOp::Not(_)) => {
                let inner = self.expr(&u.expr)?;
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
                let (lhs, op, rhs) = (self.expr(&b.left)?, &b.op, self.expr(&b.right)?);
                Ok(quote!(#lhs #op #rhs))
            }
            Expr::Path(p) if p.qself.is_none() => match p.path.segments.len() {
                1 => {
                    let name = &p.path.segments[0].ident;
                    match self.constants.iter().find(|(c, ..)| c == name) {
                        Some((_, _, Some(_))) => return Ok(quote!(Self::#name)),
                        Some((_, _, None)) => {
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
                    ("min" | "max" | "round_up" | "div_ceil", [_, _])
                    | ("next_power_of_two", [_])
                    | ("clamp", [_, _, _]) => {
                        let args = (args.iter())
                            .map(|a| self.expr(a))
                            .collect::<Result<Vec<_>>>()?;
                        Ok(quote!(::scratchy_inference::kernel::#func(#(#args),*)))
                    }
                    _ => Err(Error::new_spanned(
                        call,
                        "expected `rows(v)`, `cols(v)`, `min(a, b)`, `max(a, b)`, \
                         `round_up(n, to)`, `div_ceil(n, by)`, `next_power_of_two(n)` or \
                         `clamp(n, low, high)`",
                    )),
                }
            }
            other => Err(Error::new_spanned(
                other,
                "not an expression a kernel is declared in",
            )),
        }
    }

    /// A constant's kind, by its expression's form: a float literal or a scalar operand is a
    /// float, `true` or `false` a boolean, anything else an unsigned integer.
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
            _ => ("u64", "Uint"),
        }
    }
}

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    let decl: Decl = syn::parse2(input)?;
    let Decl { name, library, .. } = &decl;
    let ty = format_ident!("{}", type_name(&name.to_string()), span = name.span());
    let symbol_trait = format_ident!("{ty}Symbol");

    // The symbol, by the element types of the operands `symbols` names.
    let mut symbol_impls = Vec::new();
    for (elems, symbol) in &decl.symbols.arms {
        let elems = (elems.iter())
            .map(|elem| match elem.to_string().as_str() {
                "f16" => Ok(quote!(::half::f16)),
                "bf16" => Ok(quote!(::half::bf16)),
                "f32" => Ok(quote!(f32)),
                _ => Err(Error::new(
                    elem.span(),
                    "an element is `f16`, `bf16` or `f32`",
                )),
            })
            .collect::<Result<Vec<_>>>()?;
        let symbol = symbol.to_string();
        symbol_impls.push(quote! {
            impl #symbol_trait for (#(#elems,)*) {
                const SYMBOL: &'static str = #symbol;
            }
        });
    }
    let symbol_of = (decl.symbols.of.iter())
        .map(|operand| {
            (decl.value(operand))
                .map(|ty| quote!(<#ty as ::scratchy_inference::kernel::Value>::Elem))
        })
        .collect::<Result<Vec<_>>>()?;

    // One type parameter per operand: the ones it reads in the claim's order, then the values
    // it writes.
    let mut params = Vec::new();
    let mut bounds = Vec::new();
    for (operand, kind) in decl.all() {
        let ty = param(operand);
        bounds.push(match kind {
            Operand::Value => quote!(#ty: ::scratchy_inference::kernel::Value),
            Operand::Scalar => quote!(#ty: ::scratchy_inference::kernel::Scalar),
        });
        params.push(ty);
    }
    let bounds = quote! {
        #(#bounds,)*
        D: crate::Device,
        (#(#symbol_of,)*): #symbol_trait,
    };

    let mut consts = Vec::new();
    let mut compiled = Vec::new();
    let mut unset = Vec::new();
    for (constant, stated, value) in &decl.constants {
        let (const_ty, variant) = decl.constant(stated.as_ref(), value.as_ref())?;
        let shader_name = constant.to_string();
        let Some(value) = value else {
            unset.push(quote! {
                ::scratchy_inference::kernel::Unset {
                    name: #shader_name,
                    kind: ::scratchy_inference::kernel::Kind::#variant,
                }
            });
            continue;
        };
        let expr = decl.expr(value)?;
        // An `int` constant is a count the kernel reads signed.
        let expr = match variant == "Int" {
            true => quote!((#expr) as i64),
            false => expr,
        };
        let doc = format!("The kernel's `{constant}`.");
        consts.push(quote!(#[doc = #doc] pub const #constant: #const_ty = #expr;));
        compiled.push(quote! {
            ::scratchy_inference::kernel::Constant {
                name: #shader_name,
                value: ::scratchy_inference::kernel::Compiled::#variant(Self::#constant),
            }
        });
    }

    // Each buffer, in binding order: the operand it holds and its role.
    let mut bindings = Vec::new();
    let mut bound = Vec::new();
    for Bind {
        buffer,
        index,
        role,
        operand,
    } in &decl.binds
    {
        decl.value(operand)?;
        let at = decl.index(operand)?;
        let written = decl.claim.iter().any(|s| s.writes == *operand);
        let role = match role {
            Role::Read if written => {
                return Err(Error::new(
                    operand.span(),
                    format!("`{buffer}` reads `{operand}`, which the kernel writes"),
                ));
            }
            Role::Read => quote!(::scratchy_inference::kernel::Role::Read),
            Role::ReadAfter(_) if written => {
                return Err(Error::new(
                    operand.span(),
                    format!("`{buffer}` reads `{operand}`, which the kernel writes"),
                ));
            }
            Role::ReadAfter(before) => {
                let of = decl.index(before)?;
                quote!(::scratchy_inference::kernel::Role::ReadAfter { of: #of })
            }
            Role::Write | Role::WriteIn(_) if !written => {
                return Err(Error::new(
                    operand.span(),
                    format!(
                        "`{buffer}` writes `{operand}`, which no statement of the claim writes"
                    ),
                ));
            }
            Role::Write => quote!(::scratchy_inference::kernel::Role::Write),
            Role::WriteIn(place) => {
                decl.value(place)?;
                let of = decl.index(place)?;
                // The value it overwrites lives in this buffer too.
                bound.push(place);
                quote!(::scratchy_inference::kernel::Role::WriteInPlace { of: #of })
            }
        };
        bindings.push(quote! {
            ::scratchy_inference::kernel::Binding { index: #index, operand: #at, role: #role }
        });
        bound.push(operand);
    }
    // Every value of the claim has a buffer.
    for (operand, kind) in decl.all() {
        if kind == Operand::Value && !bound.contains(&operand) {
            return Err(Error::new(
                operand.span(),
                format!("no buffer binds `{operand}`"),
            ));
        }
    }

    let requires = match &decl.requires {
        Some(condition) => decl.expr(condition)?,
        None => quote!(true),
    };
    let groups = decl
        .groups
        .iter()
        .map(|e| decl.expr(e))
        .collect::<Result<Vec<_>>>()?;
    let threads = decl
        .threads
        .iter()
        .map(|e| decl.expr(e))
        .collect::<Result<Vec<_>>>()?;

    let claimed: Vec<String> = decl.claim.iter().map(|s| spell(&s.writes, &s.op)).collect();
    let claimed = claimed.join("; ");
    // Each value it writes has a shape: the one stated, else its op's first value operand's.
    let read: Vec<Ident> = decl.operands.iter().map(|(o, _)| param(o)).collect();
    let read_bounds: Vec<TokenStream> = (decl.operands.iter())
        .map(|(operand, kind)| {
            let ty = param(operand);
            match kind {
                Operand::Value => quote!(#ty: ::scratchy_inference::kernel::Value),
                Operand::Scalar => quote!(#ty: ::scratchy_inference::kernel::Scalar),
            }
        })
        .collect();
    let shape_ty = |value: &Ident| format_ident!("{ty}{}", param(value));
    // A value operand as a type the shapes can name: a read operand's parameter, or a written
    // value's shape.
    let shaped = |operand: &Ident| -> Result<TokenStream> {
        if decl.claim.iter().any(|s| s.writes == *operand) {
            let shape = shape_ty(operand);
            return Ok(quote!(#shape<#(#read),*>));
        }
        let ty = decl.value(operand)?;
        Ok(quote!(#ty))
    };
    let mut shapes = Vec::new();
    for statement in &decl.claim {
        let written = &statement.writes;
        let shape = shape_ty(written);
        let (elem, rows, cols) = match decl.shapes.iter().find(|s| s.value == *written) {
            Some(stated) => {
                let of = shaped(&stated.elem)?;
                let rows = shape_expr(&stated.rows, &shaped)?;
                let cols = shape_expr(&stated.cols, &shaped)?;
                (
                    quote!(<#of as ::scratchy_inference::kernel::Value>::Elem),
                    quote!(::scratchy_inference::Extent::new(#rows)),
                    quote!(::scratchy_inference::Extent::new(#cols)),
                )
            }
            None => {
                let first = statement.op.args.iter().find_map(|a| match a {
                    Arg::Named(name) => Some(name),
                    Arg::Nested(_) => None,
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
    if let Some(stray) =
        (decl.shapes.iter()).find(|s| !decl.claim.iter().any(|c| c.writes == s.value))
    {
        return Err(Error::new(
            stray.value.span(),
            format!("`{}` has a shape and no statement writes it", stray.value),
        ));
    }

    let doc = format!(
        "The kernel `{name}` of `{}.metal`, at one use. It claims `{claimed}`.",
        library.value()
    );
    let symbol_doc = format!("`{name}`'s symbol, by its operands' element types.");
    let launch_doc = format!("Launch `{name}` at this use: `{claimed}`.");
    Ok(quote! {
        #[doc = #doc]
        pub struct #ty<#(#params,)* D>(::core::marker::PhantomData<(#(#params,)* D)>);

        #[doc = #symbol_doc]
        pub trait #symbol_trait {
            const SYMBOL: &'static str;
        }

        #(#symbol_impls)*

        impl<#(#params,)* D> #ty<#(#params,)* D>
        where
            #bounds
        {
            #(#consts)*
        }

        impl<#(#params,)* D> ::scratchy_inference::kernel::Kernel for #ty<#(#params,)* D>
        where
            #bounds
        {
            const KEY: ::scratchy_inference::kernel::Key = ::scratchy_inference::kernel::Key {
                library: #library,
                symbol: <(#(#symbol_of,)*) as #symbol_trait>::SYMBOL,
                constants: &[#(#compiled),*],
                unset: &[#(#unset),*],
            };
            const GRID: ::scratchy_inference::kernel::Grid = ::scratchy_inference::kernel::Grid {
                groups: [#(#groups),*],
                threads: [#(#threads),*],
            };
            const REQUIRES: bool = #requires;
            const BINDINGS: &'static [::scratchy_inference::kernel::Binding] = &[#(#bindings),*];
        }

        #(#shapes)*

        #[doc = #launch_doc]
        pub fn #name<#(#params,)* D, L>(launcher: &mut L)
        where
            #bounds
            L: ::scratchy_inference::kernel::Launch,
        {
            launcher.launch::<#ty<#(#params,)* D>>();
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
/// kernel reads or writes, and `min`, `max`, `round_up`.
fn shape_expr(e: &Expr, shaped: &dyn Fn(&Ident) -> Result<TokenStream>) -> Result<TokenStream> {
    use syn::BinOp;
    match e {
        Expr::Lit(lit) if matches!(lit.lit, Lit::Int(_)) => Ok(quote!(#lit)),
        Expr::Paren(inner) => {
            let inner = shape_expr(&inner.expr, shaped)?;
            Ok(quote!((#inner)))
        }
        Expr::Binary(b)
            if matches!(
                b.op,
                BinOp::Add(_) | BinOp::Sub(_) | BinOp::Mul(_) | BinOp::Div(_)
            ) =>
        {
            let (lhs, rhs) = (shape_expr(&b.left, shaped)?, shape_expr(&b.right, shaped)?);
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
                (Some("min" | "max" | "round_up"), [a, b]) => {
                    let (func, a, b) = (func, shape_expr(a, shaped)?, shape_expr(b, shaped)?);
                    Ok(quote!(::scratchy_inference::kernel::#func(#a, #b)))
                }
                _ => Err(Error::new_spanned(
                    call,
                    "expected `rows(v)`, `cols(v)`, `min`, `max` or `round_up`",
                )),
            }
        }
        other => Err(Error::new_spanned(
            other,
            "not an extent a shape is stated in",
        )),
    }
}
