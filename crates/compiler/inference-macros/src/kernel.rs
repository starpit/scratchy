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
//! It emits the type `Rmsnorm<X, W, Eps, Y, D>`, the kernel at one use, generic over the types of
//! the values it claims (in the claim's order, the value it writes last) and the device. It
//! implements `scratchy_inference::kernel::Kernel`: its key (library, symbol, constants), grid
//! and buffer roles are consts computed from those types by the declaration's expressions.
//!
//! - **`symbols`** picks the symbol by the element types named on the left; the types on the
//!   right are `f16`, `bf16` (`half`'s) or `f32`.
//! - **`claims`** names the operands: a positional one is a value
//!   (`scratchy_inference::kernel::Value`), a keyword one a scalar (`…::Scalar`).
//! - **`const`** lists the constants in the kernel's slot order, from slot 0. A float literal or
//!   a scalar operand is a float constant; `true` or `false` is a boolean; anything else is an
//!   unsigned integer.
//! - **`bind`** lists the buffers in the order the kernel binds them, each `read` or `write`.
//! - **Expressions:** `rows(v)` and `cols(v)` of a value operand, a scalar operand by its name,
//!   an earlier constant by its name, `D::FACT` of the device (the crate's `Device` trait),
//!   integers, `+ - * /`, and `min`, `max`, `round_up`.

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

struct Decl {
    name: Ident,
    library: LitStr,
    symbols: Symbols,
    /// The value the kernel writes.
    writes: Ident,
    /// The operands it reads, in the claim's order.
    operands: Vec<(Ident, Operand)>,
    constants: Vec<(Ident, Expr)>,
    binds: Vec<(Ident, Ident)>,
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

/// `y = op(a, b, key = s)`: the written value, then the operands read.
fn parse_claim(input: ParseStream) -> Result<(Ident, Vec<(Ident, Operand)>)> {
    let writes: Ident = input.parse()?;
    input.parse::<Token![=]>()?;
    let _op: Ident = input.parse()?;
    let args;
    parenthesized!(args in input);
    let mut operands: Vec<(Ident, Operand)> = Vec::new();
    while !args.is_empty() {
        let first: Ident = args.parse()?;
        let operand = match args.peek(Token![=]) {
            true => {
                args.parse::<Token![=]>()?;
                (args.parse()?, Operand::Scalar)
            }
            false => (first, Operand::Value),
        };
        if operands.iter().any(|(seen, _)| *seen == operand.0) || operand.0 == writes {
            return Err(Error::new(
                operand.0.span(),
                format!("`{}` is named twice", operand.0),
            ));
        }
        operands.push(operand);
        if !args.is_empty() {
            args.parse::<Token![,]>()?;
        }
    }
    Ok((writes, operands))
}

fn exprs(input: ParseStream) -> Result<Vec<Expr>> {
    let inner;
    bracketed!(inner in input);
    Ok(Punctuated::<Expr, Token![,]>::parse_terminated(&inner)?
        .into_iter()
        .collect())
}

impl Parse for Decl {
    fn parse(input: ParseStream) -> Result<Self> {
        let name: Ident = input.parse()?;
        input.parse::<Token![in]>()?;
        let library: LitStr = input.parse()?;
        input.parse::<Token![,]>()?;

        let (mut symbols, mut claim, mut constants, mut binds, mut grid) =
            (None, None, None, None, None);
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
                    let mut found: Vec<(Ident, Expr)> = Vec::new();
                    while !body.is_empty() {
                        let constant: Ident = body.parse()?;
                        body.parse::<Token![=]>()?;
                        found.push((constant, body.parse()?));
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
                    let mut found: Vec<(Ident, Ident)> = Vec::new();
                    while !body.is_empty() {
                        let _buffer: Ident = body.parse()?;
                        body.parse::<Token![=]>()?;
                        found.push((body.parse()?, body.parse()?));
                        if !body.is_empty() {
                            body.parse::<Token![,]>()?;
                        }
                    }
                    binds = Some(found);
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
                            "`{key}` is not part of a kernel: symbols, claims, const, bind, grid"
                        ),
                    ));
                }
            }
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
        }
        let need = |what: &str| Error::new(name.span(), format!("`{name}` states no `{what}`"));
        let (writes, operands) = claim.ok_or_else(|| need("claims"))?;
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
            writes,
            operands,
            constants: constants.ok_or_else(|| need("const"))?,
            binds: binds.ok_or_else(|| need("bind"))?,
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
    fn operand(&self, name: &Ident) -> Option<Operand> {
        if *name == self.writes {
            return Some(Operand::Value);
        }
        self.operands
            .iter()
            .find(|(o, _)| o == name)
            .map(|(_, kind)| *kind)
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
        match e {
            Expr::Lit(lit) => Ok(quote!(#lit)),
            Expr::Paren(inner) => {
                let inner = self.expr(&inner.expr)?;
                Ok(quote!((#inner)))
            }
            Expr::Binary(b)
                if matches!(
                    b.op,
                    syn::BinOp::Add(_)
                        | syn::BinOp::Sub(_)
                        | syn::BinOp::Mul(_)
                        | syn::BinOp::Div(_)
                ) =>
            {
                let (lhs, op, rhs) = (self.expr(&b.left)?, &b.op, self.expr(&b.right)?);
                Ok(quote!(#lhs #op #rhs))
            }
            Expr::Path(p) if p.qself.is_none() => match p.path.segments.len() {
                1 => {
                    let name = &p.path.segments[0].ident;
                    if self.constants.iter().any(|(c, _)| c == name) {
                        return Ok(quote!(Self::#name));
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
                    ("min" | "max" | "round_up", [a, b]) => {
                        let (a, b) = (self.expr(a)?, self.expr(b)?);
                        Ok(quote!(::scratchy_inference::kernel::#func(#a, #b)))
                    }
                    _ => Err(Error::new_spanned(
                        call,
                        "expected `rows(v)`, `cols(v)`, `min(a, b)`, `max(a, b)` or `round_up(n, to)`",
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
    fn constant(&self, e: &Expr) -> (TokenStream, Ident) {
        let kind = match e {
            Expr::Lit(lit) if matches!(lit.lit, Lit::Float(_)) => ("f64", "Float"),
            Expr::Lit(lit) if matches!(lit.lit, Lit::Bool(_)) => ("bool", "Bool"),
            Expr::Path(p)
                if (p.path.get_ident())
                    .is_some_and(|name| self.operand(name) == Some(Operand::Scalar)) =>
            {
                ("f64", "Float")
            }
            _ => ("u64", "Uint"),
        };
        let ty = Ident::new(kind.0, Span::call_site());
        (quote!(#ty), Ident::new(kind.1, Span::call_site()))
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
            decl.value(operand)
                .map(|ty| quote!(<#ty as ::scratchy_inference::kernel::Value>::Elem))
        })
        .collect::<Result<Vec<_>>>()?;

    // One type parameter per operand, in the claim's order, the written value last.
    let mut params = Vec::new();
    let mut bounds = Vec::new();
    for (operand, kind) in decl
        .operands
        .iter()
        .chain(std::iter::once(&(decl.writes.clone(), Operand::Value)))
    {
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
    for (slot, (constant, value)) in decl.constants.iter().enumerate() {
        let expr = decl.expr(value)?;
        let (const_ty, variant) = decl.constant(value);
        let slot =
            u32::try_from(slot).map_err(|_| Error::new(constant.span(), "too many constants"))?;
        let doc = format!("The kernel's `{constant}`, slot {slot}.");
        consts.push(quote!(#[doc = #doc] pub const #constant: #const_ty = #expr;));
        compiled.push(quote! {
            ::scratchy_inference::kernel::Constant {
                slot: #slot,
                value: ::scratchy_inference::kernel::Compiled::#variant(Self::#constant),
            }
        });
    }

    let mut roles = Vec::new();
    for (role, operand) in &decl.binds {
        decl.value(operand)?;
        roles.push(match role.to_string().as_str() {
            "read" => quote!(::scratchy_inference::kernel::Role::Read),
            "write" => quote!(::scratchy_inference::kernel::Role::Write),
            _ => {
                return Err(Error::new(
                    role.span(),
                    "a buffer is bound `read` or `write`",
                ));
            }
        });
    }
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

    let doc = format!(
        "The kernel `{name}` of `{}.metal`, at one use.",
        library.value()
    );
    let symbol_doc = format!("`{name}`'s symbol, by its operands' element types.");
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
            };
            const GRID: ::scratchy_inference::kernel::Grid = ::scratchy_inference::kernel::Grid {
                groups: [#(#groups),*],
                threads: [#(#threads),*],
            };
            const ROLES: &'static [::scratchy_inference::kernel::Role] = &[#(#roles),*];
        }
    })
}
