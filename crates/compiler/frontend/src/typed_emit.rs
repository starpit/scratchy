// SPDX-License-Identifier: Apache-2.0
//! THE TYPED-RUST EMIT PASS: a carrier's classified [`Program`] as a Rust function over the op
//! signatures in `typed_shapes`, so rustc type-checks the carrier's shapes.
//!
//! One emit rule per classified [`Stmt`] / [`Expr`] kind and one signature per op kind, named as the
//! op is (`OpKind::as_str`). It never names an arch: everything that differs between arches is the
//! carrier's own program and its `weights.json`. Each local `l<id>` is the classifier's
//! [`LocalId`], and each binding goes through `Trace::bind`, so running the function records the
//! shape every binding's type states.
//!
//! - A weight is a field of the carrier's `Weights`, typed by its `weights.json` declaration.
//! - Every op computing a value is handed the place its value takes: `ops::<op>(tr.at::<V>(), …)`,
//!   `V` the call's number, by which a target places it. The body's dataflow ([`Value`]) is what a
//!   target places by: the shape check's `at` is `tr` itself.
//! - A local's last read in the scope that binds it moves it (`l<id>`); every other read shares it
//!   (`l<id>.share()`) — so a value read once may be a kernel its reader fuses, and rustc rejects a
//!   read after the move ([`Moves`]).
//! - A loop's carried variable is `mut`, reassigned from its last binding at the body's end: the
//!   body's carry is the loop's own type. The body runs once (`Trace::loop_once`).
//! - An `if` runs both arms; each merge is `Trace::merge(then, else)`, whose one type parameter is
//!   the law that both arms bind it alike.
//! - Each binding's line ends in a comment naming its carrier file and line, so rustc's error at a
//!   line names the DSL line it came from.
//!
//! This module is compiled twice from this one file: into the crate, and into the crate's build
//! script (`build.rs`), which runs it over every carrier before the crate compiles.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;

use crate::bundles::Bundle;
use crate::classified::{BoolPred, Expr, LM_HEAD_ROLE, LocalId, OpKind, Program, Stmt};
use crate::dim::{DERIVED_DIMS, DerivedRule, Dim, canonical_add, canonical_mul};
use crate::hf_config::ParamExpr;
use crate::weights_manifest::WeightsManifest;

/// The bounds the op signatures in `typed_shapes` name themselves, beside those a `weights.json`
/// declares. Config vocabulary, shared by every arch.
pub const SIGNATURE_BOUNDS: [&str; 15] = [
    "backbone_hidden_size",
    "global_head_dim",
    "head_dim",
    "hidden_size",
    "kv_lora_rank",
    "num_attention_heads",
    "num_global_key_value_heads",
    "num_key_value_heads",
    "num_tokens",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
    "vision_embed_dim",
    "vision_in_features",
    "vision_rope_half_dim",
];

/// The input widths each carrier names in its own scope, in `Inputs`' parameter order (`Px`,
/// `Rh`, `Bh`, `Ve`): a carrier's arch.json may derive any of them.
const INPUT_BOUNDS: [&str; 4] = [
    "vision_in_features",
    "vision_rope_half_dim",
    "backbone_hidden_size",
    "vision_embed_dim",
];

/// The marker type a bound is spelled as: its name in UpperCamelCase (`head_dim` → `HeadDim`).
pub fn marker(bound: &str) -> String {
    bound
        .split('_')
        .filter(|w| !w.is_empty())
        .map(|w| {
            let mut c = w.chars();
            c.next()
                .map(|f| f.to_ascii_uppercase().to_string() + c.as_str())
                .unwrap_or_default()
        })
        .collect()
}

/// A dim as a type, and every bound it names into `bounds`. A product or sum is written in the
/// canonical order its `Dim::Mul` or `Dim::Add` already has, nested to the right.
pub fn dim_type(dim: &Dim, bounds: &mut BTreeSet<String>) -> Result<String, String> {
    match dim {
        Dim::Bound(name) => {
            bounds.insert(name.clone());
            Ok(marker(name))
        }
        Dim::Mul(parts) | Dim::Add(parts) => {
            let (op, empty) = match dim {
                Dim::Mul(_) => ("Mul", "an empty product"),
                _ => ("Add", "an empty sum"),
            };
            let types = (parts.iter())
                .map(|f| dim_type(f, bounds))
                .collect::<Result<Vec<_>, _>>()?;
            let (last, rest) = types.split_last().ok_or(empty)?;
            Ok(rest
                .iter()
                .rev()
                .fold(last.clone(), |acc, t| format!("{op}<{t}, {acc}>")))
        }
        Dim::Lit(n) => Ok(format!("Lit<{n}>")),
        Dim::Div(n, d) => Ok(format!(
            "Div<{}, {}>",
            dim_type(n, bounds)?,
            dim_type(d, bounds)?
        )),
        Dim::FloorDiv(n, d) => Ok(format!(
            "FloorDiv<{}, {}>",
            dim_type(n, bounds)?,
            dim_type(d, bounds)?
        )),
        Dim::CeilDiv(n, d) => Ok(format!(
            "CeilDiv<{}, {}>",
            dim_type(n, bounds)?,
            dim_type(d, bounds)?
        )),
        Dim::Min(a, b) => Ok(format!(
            "Min<{}, {}>",
            dim_type(a, bounds)?,
            dim_type(b, bounds)?
        )),
    }
}

/// One carrier to emit.
pub struct Carrier<'a> {
    /// The module its function is emitted in: the carrier's file stem, `-` as `_`.
    pub module: &'a str,
    /// Its arch: the carrier's `def` name, which `typed_program` keys it by.
    pub arch: &'a str,
    /// Its file, as error comments name it.
    pub file: &'a str,
    /// Its text, whose lines the comments quote.
    pub source: &'a str,
    /// Its classified program.
    pub program: &'a Program,
    /// Its arch's `weights.json`.
    pub manifest: &'a WeightsManifest,
    /// What its configs and arch.json say about its derived dims.
    pub facts: &'a CarrierFacts,
}

/// What a carrier's configs and arch.json say about the derived dims its weights name: each gated
/// rule's flag, resolved over every one of its configs (`Err` naming the configs on each side when
/// they disagree), its arch.json `params` `expr` formulas, and the weight bundles its program
/// passes whole to an op, derived from its configs (`Err` when they cannot be, or disagree).
#[derive(Debug)]
pub struct CarrierFacts {
    pub gated: BTreeMap<String, Result<u64, String>>,
    pub exprs: BTreeMap<String, ParamExpr>,
    pub bundles: Result<BTreeMap<String, Bundle>, String>,
}

impl Default for CarrierFacts {
    /// No configs: no flags, formulas or bundles.
    fn default() -> Self {
        Self {
            gated: BTreeMap::new(),
            exprs: BTreeMap::new(),
            bundles: Ok(BTreeMap::new()),
        }
    }
}

/// A carrier's typed program, in the parts every target's module is assembled from: the shape
/// check's ([`emit`]) and each target's forward, which runs the same body over its own ops.
#[derive(Clone, Debug, Default)]
pub struct Parts {
    /// Each weight field and its type, in field order.
    pub weights: Vec<(String, String)>,
    /// Each weight field the program reads at a layer: it holds one tensor per layer.
    pub layered: BTreeSet<String>,
    /// Each weight field a GEMM reads: the weights a forward reads whole.
    pub gemms: BTreeSet<String>,
    /// Each derived dim the program names, and its type (`KvDim` → `Mul<HeadDim, NumKeyValueHeads>`).
    pub aliases: BTreeMap<String, String>,
    /// Each config layer set a predicate names (`draft_capture_layers`).
    pub sets: Vec<String>,
    /// The program, statement for statement, over `tr`, `w` and `inputs`.
    pub body: String,
    /// Each local's name, by `LocalId`.
    pub locals: Vec<String>,
    /// The value the program ends on, its last statement's (`logits`): the forward's result,
    /// an expression after the body.
    pub result: Option<String>,
    /// The forward's head: the statements after the one binding its final hidden states (the
    /// value the head weight's GEMM reads, [`Landing::Hidden`]), that local first bound to
    /// `tr.hidden()` — what runs before [`Parts::result`] over hidden states the caller hands in.
    pub head: Option<String>,
    /// Every value an op computes, in the order the body computes them ([`Value`]).
    pub flow: Vec<Value>,
}

/// A call the body makes: the body's calls are numbered in the order it computes them, so a
/// call's number is also when it computes (`tr.at::<call>()`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Call(u32);

impl std::fmt::Display for Call {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

/// A value the body computes, as a target places it: one result of a call, the call's results in
/// order (a tuple's elements).
#[derive(Clone, Debug)]
pub struct Value {
    /// Its op (`ops::<op>`).
    pub op: String,
    /// The call it is a result of.
    pub call: Call,
    /// The value each operand reads, where an operand is one.
    pub operands: Vec<Option<usize>>,
    /// Its shape in the trace: a local's, or a statement's nested value's.
    pub shape: ShapeKey,
    /// From when it lives: its call, or the start of the loop that carries it.
    pub at: Call,
    /// When it is last read (when computed, if never). A read in a loop its call is outside of
    /// lasts to that loop's end, and a value a loop carries is held over the whole loop.
    pub last: Call,
    /// Where it lands: among the values a target places, or outside them.
    pub lands: Landing,
}

/// Where a value lands: among the values a target places, or outside them, as one of the
/// forward's outputs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Landing {
    /// Among the values a target places.
    #[default]
    Placed,
    /// The body's result: where the forward lands its logits.
    Result,
    /// Its final hidden states, the head's input ([`Parts::head`]): where the forward lands them.
    Hidden,
}

/// Where the trace keys a value's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShapeKey {
    Local(LocalId),
    Nested(LocalId, u32),
}

/// The body's dataflow as it is emitted ([`Value`]).
#[derive(Default)]
struct Flow {
    values: RefCell<Vec<Value>>,
    /// Each value's loop depth.
    depths: RefCell<Vec<usize>>,
    /// Each local's value.
    bound: RefCell<HashMap<LocalId, usize>>,
    /// The next call.
    calls: Cell<Call>,
    /// The loops the emit is in: each its start, and the values read in it whose call is outside.
    loops: RefCell<Vec<(Call, Vec<usize>)>>,
    /// The value the last operand emitted reads, where it reads one.
    produced: Cell<Option<usize>>,
}

impl Flow {
    /// A call of `op` reading `operands`, whose results' shapes are `shapes`: its number.
    fn call(&self, op: &str, operands: Vec<Option<usize>>, shapes: &[ShapeKey]) -> Call {
        let call = self.calls.get();
        let at = call;
        self.calls.set(Call(call.0 + 1));
        let depth = self.loops.borrow().len();
        for &v in operands.iter().flatten() {
            self.read(v, at, depth);
        }
        let mut values = self.values.borrow_mut();
        self.produced.set(Some(values.len()));
        for shape in shapes {
            values.push(Value {
                op: op.to_string(),
                call,
                operands: operands.clone(),
                shape: *shape,
                at,
                last: at,
                lands: Landing::Placed,
            });
            self.depths.borrow_mut().push(depth);
        }
        call
    }

    fn read(&self, v: usize, at: Call, depth: usize) {
        let mut values = self.values.borrow_mut();
        values[v].last = values[v].last.max(at);
        let d = self.depths.borrow()[v];
        if depth > d {
            self.loops.borrow_mut()[d].1.push(v);
        }
    }

    /// The value local `id` holds, read now.
    fn local(&self, id: LocalId) -> Option<usize> {
        self.bound.borrow().get(&id).copied()
    }

    fn bind(&self, id: LocalId, v: Option<usize>) {
        if let Some(v) = v {
            self.bound.borrow_mut().insert(id, v);
        }
    }

    fn enter(&self) {
        self.loops.borrow_mut().push((self.calls.get(), Vec::new()));
    }

    /// The loop ends: every value read in it from outside lasts to its end, and each value it
    /// carries (`carried`, each local's last binding in it) is held over all of it.
    fn exit(&self, carried: &[LocalId]) {
        let (start, outside) = self.loops.borrow_mut().pop().expect("a loop entered");
        let end = Call(self.calls.get().0.saturating_sub(1)).max(start);
        let mut values = self.values.borrow_mut();
        for v in outside {
            values[v].last = values[v].last.max(end);
        }
        for v in carried.iter().filter_map(|t| self.bound.borrow().get(t).copied()) {
            values[v].at = values[v].at.min(start);
            values[v].last = values[v].last.max(end);
        }
    }
}

/// The carrier's module: its `Weights`, typed from its manifest, and `forward`, its program over
/// the signatures. Every bound a weight names goes into `bounds`.
pub fn emit(c: &Carrier<'_>, base_bounds: &mut BTreeSet<String>) -> Result<String, String> {
    let p = parts(c, base_bounds)?;
    let weights: String = (p.weights.iter())
        .map(|(f, ty)| format!("        pub {f}: {ty},\n"))
        .collect();
    let init: String = (p.weights.iter())
        .map(|(f, _)| format!("            {f}: Fresh::fresh(),\n"))
        .collect();
    let sets: String = (p.sets.iter())
        .map(|s| format!("        {},\n", marker(s)))
        .collect();
    let sets = match sets.is_empty() {
        true => String::new(),
        false => format!("    layer_sets! {{\n{sets}    }}\n\n"),
    };
    let types: String = (p.aliases.iter())
        .map(|(name, ty)| {
            format!(
                "    /// `{name}`, a derived dim.\n    pub type {} = {ty};\n",
                marker(name)
            )
        })
        .collect();
    let rows: String = (p.aliases.keys())
        .map(|name| {
            format!(
                "            ({name:?}, <{} as DimType>::dim()),\n",
                marker(name)
            )
        })
        .collect();
    let aliases = format!(
        "{types}\n    /// Each derived dim's type, as the dim it states (for the tests: every one must equal \
         the\n    /// config loader's value under each config's bounds).\n    #[cfg(test)]\n    \
         pub fn derived_dims() -> Vec<(&'static str, Dim)> {{\n        vec![\n{rows}        ]\n    }}\n\n"
    );
    Ok(format!(
        "/// `{file}`, typed: its weights as `weights.json` declares them (its bundles as its configs\n\
         /// derive them), and its program over the op signatures.\n\
         pub mod {module} {{\n\
         \x20   use super::*;\n\n{aliases}{sets}\
         \x20   /// The weights it reads, at their declared shapes.\n\
         \x20   pub struct Weights {{\n{weights}    }}\n\n\
         \x20   /// `{file}`'s program, statement for statement.\n\
         \x20   pub fn forward<T: DimType>(tr: &Trace) {{\n\
         \x20       tr.program(&[{locals}]);\n\
         \x20       let inputs = Inputs::<T, {input_widths}>::declared();\n\
         \x20       let w = Weights {{\n{init}        }};\n{body}    }}\n\
         }}\n",
        file = c.file,
        module = c.module,
        body = match &p.result {
            Some(r) => format!("{}        let _ = {r};\n", p.body),
            None => p.body,
        },
        input_widths = INPUT_BOUNDS.map(marker).join(", "),
        locals = (p.locals.iter())
            .map(|l| format!("{l:?}"))
            .collect::<Vec<_>>()
            .join(", "),
    ))
}

/// The carrier's [`Parts`]. Every base bound they name goes into `base_bounds`.
pub fn parts(c: &Carrier<'_>, base_bounds: &mut BTreeSet<String>) -> Result<Parts, String> {
    let mut named: BTreeSet<String> = BTreeSet::new();
    let bounds = &mut named;
    let bundles = (c.facts.bundles.as_ref()).map_err(|e| format!("{}: {e}", c.file))?;
    let mut cx = Cx {
        c,
        bundles,
        reads: HashSet::new(),
        named: HashSet::new(),
        carried: HashSet::new(),
        fields: BTreeMap::new(),
        bounds: BTreeSet::new(),
        sets: BTreeSet::new(),
        layered: BTreeSet::new(),
        gemms: BTreeSet::new(),
        moves: HashSet::new(),
        read_at: Cell::new(0),
        flow: Flow::default(),
        out: String::new(),
    };
    cx.scan(&c.program.statements);
    // The program's result: its last statement's value, when that binds a call (a regroup or a
    // dim cast states a type, so binds), which a target's forward returns.
    let statements = &c.program.statements;
    let (lead, last) = match statements.split_last() {
        Some((Stmt::Assign { target, value }, lead))
            if matches!(value, Expr::Call { op, .. } if *op != OpKind::Reshape)
                && !c.program.dim_casts.contains_key(target) =>
        {
            (lead, Some((*target, value)))
        }
        _ => (&statements[..], None),
    };
    cx.moves = Moves::of(lead, last.map(|(_, value)| value));
    let mut weights = Vec::new();
    for id in c.program.weights.ids() {
        let path = c.program.weights.path(id);
        let dotted = path.join(".");
        let field = field_name(path);
        // A bundle: one field per role, each at its derived shape.
        let typed: Vec<(String, &crate::dim::Shape)> = match bundles.get(&dotted) {
            Some(bundle) => (bundle.kind.roles().iter())
                .zip(&bundle.roles)
                .map(|(role, shape)| (format!("{field}_{}", role.name()), shape))
                .collect(),
            None => {
                let declared = c.manifest.lookup(path).ok_or_else(|| {
                    format!(
                        "{}: the weight `{dotted}` has no `weights.json` declaration to type it by",
                        c.file
                    )
                })?;
                vec![(field.clone(), declared)]
            }
        };
        for (field, declared) in typed {
            let ty = weight_type(declared, bounds)
                .map_err(|e| format!("{}: weight `{dotted}` (`{field}`): {e}", c.file))?;
            if let Some(other) = cx.fields.insert(field.clone(), dotted.clone()) {
                return Err(format!(
                    "{}: the weights `{other}` and `{dotted}` both spell the field `{field}`",
                    c.file
                ));
            }
            weights.push((field, ty));
        }
    }
    // The head's input: the statement binding it, the head the ones after.
    let split = head_input(c.program, statements);
    let backbone = split.map_or(lead.len(), |(s, _)| s + 1);
    cx.stmts(&lead[..backbone], 2)?;
    let mark = cx.out.len();
    cx.stmts(&lead[backbone..], 2)?;
    let head = split.map(|(_, hidden)| {
        if let Some(v) = cx.flow.local(hidden) {
            cx.flow.values.borrow_mut()[v].lands = Landing::Hidden;
        }
        format!("        let {} = tr.hidden();\n{}", cx.binder(hidden), &cx.out[mark..])
    });
    let result = match last {
        Some((target, value)) => {
            let text = format!("tr.bind({}, {})", target.0, cx.top(value, &[target])?);
            if let Some(v) = cx.flow.produced.get() {
                cx.flow.values.borrow_mut()[v].lands = Landing::Result;
            }
            Some(text)
        }
        None => None,
    };
    named.append(&mut cx.bounds);
    // The inputs' widths, which a carrier's arch.json may derive (`Inputs`' `Px`, `Rh`).
    named.extend(INPUT_BOUNDS.map(str::to_string));
    let aliases = carrier_aliases(c, named, base_bounds)?;
    Ok(Parts {
        weights,
        layered: cx.layered,
        gemms: cx.gemms,
        aliases,
        sets: cx.sets.into_iter().collect(),
        body: cx.out,
        locals: (c.program.locals.ids())
            .map(|id| c.program.locals.name(id).to_string())
            .collect(),
        result,
        head: head.filter(|_| last.is_some()),
        flow: cx.flow.values.into_inner(),
    })
}

/// The marker of every base bound in `bounds` and in [`SIGNATURE_BOUNDS`]: every derived dim is a
/// type alias in the module of the carrier that names it ([`carrier_aliases`]).
pub fn emit_markers(bounds: &BTreeSet<String>) -> Result<String, String> {
    let all: BTreeSet<&str> = (bounds.iter().map(String::as_str))
        .chain(SIGNATURE_BOUNDS)
        .collect();
    let rows: String = (all.iter())
        .map(|b| format!("    {} => {b:?},\n", marker(b)))
        .collect();
    Ok(format!("bounds! {{\n{rows}}}\n"))
}

/// The carrier's derived dims among `named` (and every derived dim their rules read), each a type
/// alias for its rule (`type KvDim = Mul<HeadDim, NumKeyValueHeads>;`); every base bound they read
/// goes into `base`. A derived dim is one of [`DERIVED_DIMS`] (a gated one by the carrier's
/// resolved flag) or one of its arch.json `expr` params.
fn carrier_aliases(
    c: &Carrier<'_>,
    named: BTreeSet<String>,
    base: &mut BTreeSet<String>,
) -> Result<BTreeMap<String, String>, String> {
    let mut aliases: BTreeMap<String, String> = BTreeMap::new();
    let mut pending: Vec<String> = named.into_iter().collect();
    while let Some(name) = pending.pop() {
        if aliases.contains_key(&name) || base.contains(&name) {
            continue;
        }
        let dim = if let Some(d) = DERIVED_DIMS.iter().find(|d| d.name == name) {
            Some(rule_dim(c, &name, &d.rule)?)
        } else if let Some(e) = c.facts.exprs.get(&name) {
            Some(expr_dim(c, &name, e)?)
        } else {
            None
        };
        match dim {
            Some(dim) => {
                let mut reads = BTreeSet::new();
                let ty = dim_type(&dim, &mut reads)?;
                pending.extend(reads);
                aliases.insert(name, ty);
            }
            None => {
                base.insert(name);
            }
        }
    }
    Ok(aliases)
}

/// A [`DERIVED_DIMS`] rule as a dim, a gated rule's arm chosen by the carrier's resolved flag.
fn rule_dim(c: &Carrier<'_>, name: &str, rule: &DerivedRule) -> Result<Dim, String> {
    Ok(match rule {
        DerivedRule::Bound(b) => Dim::Bound(b.to_string()),
        DerivedRule::Lit(n) => Dim::Lit(*n),
        DerivedRule::Mul(factors) => canonical_mul(
            (factors.iter())
                .map(|f| rule_dim(c, name, f))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        DerivedRule::Gated { flag, on, off } => {
            let value = (c.facts.gated.get(*flag))
                .ok_or_else(|| format!("{}: `{name}`'s flag `{flag}` was not resolved", c.file))?
                .clone()
                .map_err(|why| format!("{}: `{name}`: {why}", c.file))?;
            rule_dim(c, name, if value != 0 { on } else { off })?
        }
        DerivedRule::Add(terms) => canonical_add(
            (terms.iter())
                .map(|t| rule_dim(c, name, t))
                .collect::<Result<Vec<_>, _>>()?,
        ),
    })
}

/// An arch.json `expr` param as a dim ([`ParamExpr::dim`]). A difference or a root is refused by
/// name: a dim the types cannot hold is never approximated.
fn expr_dim(c: &Carrier<'_>, name: &str, e: &ParamExpr) -> Result<Dim, String> {
    e.dim().ok_or_else(|| {
        format!(
            "{}: the arch.json param `{name}` (`{e:?}`) is a dim the types cannot hold \
             (a difference or root)",
            c.file
        )
    })
}

/// `typed_program`: each emitted carrier's traced function, by its arch.
pub fn emit_dispatch(carriers: &[(String, String)]) -> String {
    let derived_arms: String = (carriers.iter())
        .map(|(arch, module)| format!("        {arch:?} => Some({module}::derived_dims()),\n"))
        .collect();
    let arms: String = (carriers.iter())
        .map(|(arch, module)| {
            format!("        {arch:?} => Some({module}::forward::<NumTokens>),\n")
        })
        .collect();
    format!(
        "/// The traced function of the carrier whose arch is `arch`, if the emit pass typed it.\n\
         pub fn typed_program(arch: &str) -> Option<fn(&Trace)> {{\n\
         \x20   match arch {{\n{arms}        _ => None,\n    }}\n}}\n\n\
         /// The derived dims of the carrier whose arch is `arch`, each as its type states it.\n\
         #[cfg(test)]\n\
         pub fn derived_dims_of(arch: &str) -> Option<Vec<(&'static str, Dim)>> {{\n\
         \x20   match arch {{\n{derived_arms}        _ => None,\n    }}\n}}\n"
    )
}

/// The bound a row count is spelled by in a DSL shape: the typed program's row type `T`.
const ROWS: &str = "num_tokens";

/// An op the DSL calls at more than one arity, each arity its own signature: `(op, arity, the
/// signature's name)`. Any other arity is the op's own name.
const ARITY_FORMS: [(OpKind, usize, &str); 3] = [
    // `attention(q, k, v)`: an encoder's, with no KV cache or block table.
    (OpKind::Attention, 3, "encoder_attention"),
    // `moe_block(router_in, expert_in, moe)`: a latent MoE's, its experts on their own input.
    (OpKind::Moe, 3, "latent_moe_block"),
    // `draft_conv(x, dynamic, base, residual)`: the finishing stage, onto a residual.
    (OpKind::DraftConv, 4, "draft_conv_residual"),
];

/// A weight's type at its declared shape: `W1<D>`, `W2<K, N>`, or an expert bank's `W3<E, K, N>`.
fn weight_type(
    declared: &crate::dim::Shape,
    bounds: &mut BTreeSet<String>,
) -> Result<String, String> {
    let dims = (declared.iter())
        .map(|d| dim_type(d, bounds))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(match dims.as_slice() {
        [d] => format!("W1<{d}>"),
        [k, n] => format!("W2<{k}, {n}>"),
        [e, k, n] => format!("W3<{e}, {k}, {n}>"),
        _ => {
            return Err(format!(
                "rank {}; the typed emit has ranks 1 to 3",
                dims.len()
            ));
        }
    })
}

/// A weight's field in `Weights`: its dotted path, `_`-joined, in snake case (a checkpoint's
/// `attn.Wo` is `attn_wo`). [`emit`] refuses two weights that spell one field.
/// The head's input among the program's top-level `statements`: the local the head weight's GEMM
/// reads ([`LM_HEAD_ROLE`]), and the statement binding it last before that GEMM. `None` for a
/// program that reads no head weight (an encoder).
fn head_input(program: &Program, statements: &[Stmt]) -> Option<(usize, LocalId)> {
    fn reads(program: &Program, e: &Expr) -> Option<LocalId> {
        match e {
            Expr::Call { op, args } => {
                let head = match (op, args.as_slice()) {
                    (OpKind::Gemm, [Expr::Local(x), Expr::Weight { id, index: None }, ..])
                        if program.weights.path(*id).join(".") == LM_HEAD_ROLE =>
                    {
                        Some(*x)
                    }
                    _ => None,
                };
                head.or_else(|| args.iter().find_map(|a| reads(program, a)))
            }
            Expr::Mul { lhs, rhs } => reads(program, lhs).or_else(|| reads(program, rhs)),
            _ => None,
        }
    }
    let (at, hidden) = (statements.iter().enumerate()).find_map(|(i, s)| match s {
        Stmt::Assign { value, .. } => reads(program, value).map(|x| (i, x)),
        _ => None,
    })?;
    let bound = statements[..at].iter().rposition(
        |s| matches!(s, Stmt::Assign { target, .. } if *target == hidden),
    )?;
    Some((bound, hidden))
}

fn field_name<S: AsRef<str>>(path: &[S]) -> String {
    let parts: Vec<&str> = path.iter().map(AsRef::as_ref).collect();
    parts.join("_").to_ascii_lowercase()
}

/// Whether `e` is a scalar operand (it has no shape).
fn is_scalar(e: &Expr) -> bool {
    matches!(
        e,
        Expr::ScalarLit(_) | Expr::SqrtBound { .. } | Expr::ConfigScalar { .. }
    )
}

struct Cx<'a, 'c> {
    c: &'a Carrier<'c>,
    /// The weight bundles the program passes whole to an op, derived from its configs.
    bundles: &'a BTreeMap<String, Bundle>,
    /// Every local some expression reads.
    reads: HashSet<LocalId>,
    /// Every local the emitted code names: those read, a loop's carried-out bindings, and an
    /// `if`'s arm results.
    named: HashSet<LocalId>,
    /// Every local a loop carries out of an iteration (its pre-loop binding).
    carried: HashSet<LocalId>,
    /// Each weight field, by the dotted path it spells.
    fields: BTreeMap<String, String>,
    /// Every bound a statement's annotated type names (a reshape target's, an `as_dim`'s width).
    bounds: BTreeSet<String>,
    /// Every config layer set a predicate names (`draft_capture_layers`).
    sets: BTreeSet<String>,
    /// Every weight field the program reads at a layer (`input_layernorm[layer]`).
    layered: BTreeSet<String>,
    /// Every weight field a GEMM reads (`gemm(x, self_attn.q_proj[layer])`).
    gemms: BTreeSet<String>,
    /// The reads that move their local, by their place in the body's reads ([`Moves`]).
    moves: HashSet<usize>,
    /// The next read's place in the body's reads.
    read_at: Cell<usize>,
    flow: Flow,
    out: String,
}

/// Which reads of a local move it, each read numbered in the order the body names locals.
///
/// Every binding of a local is an instance, bound in a scope (the body, a loop's body, an `if`'s
/// arm). An instance's last read moves it when it is in the instance's own scope and nothing the
/// emitter writes reads the instance after it: a loop reads its carried variable's pre-loop value
/// in its first iteration and its carry's last binding at the body's end, and an `if`'s arm passes
/// on its finals. A carried variable is bound afresh in the loop's body (it is reassigned at the
/// body's end), so its last read there moves it.
#[derive(Default)]
struct Moves {
    scopes: Vec<u32>,
    next_scope: u32,
    /// Each local's current instance.
    current: HashMap<LocalId, usize>,
    instances: Vec<Instance>,
    reads: usize,
}

/// A binding of a local: its scope, whether code the emitter writes reads it after the body
/// does, and its reads — each its place in the body's reads and its scope.
struct Instance {
    scope: u32,
    held: bool,
    reads: Vec<(usize, u32)>,
}

impl Moves {
    /// The moving reads of `stmts`, then of `last`, the result's value.
    fn of(stmts: &[Stmt], last: Option<&Expr>) -> HashSet<usize> {
        let mut m = Self {
            scopes: vec![0],
            next_scope: 1,
            ..Self::default()
        };
        m.stmts(stmts);
        if let Some(e) = last {
            m.expr(e);
        }
        (m.instances.iter())
            .filter(|i| !i.held)
            .filter_map(|i| i.reads.last().filter(|(_, s)| *s == i.scope))
            .map(|(at, _)| *at)
            .collect()
    }

    fn scope(&self) -> u32 {
        *self.scopes.last().expect("the body's scope")
    }

    fn bind(&mut self, id: LocalId) {
        self.current.insert(id, self.instances.len());
        self.instances.push(Instance {
            scope: self.scope(),
            held: false,
            reads: Vec::new(),
        });
    }

    /// `id`'s current instance is read by code the emitter writes, after every read of the body's.
    fn hold(&mut self, id: LocalId) {
        if let Some(&i) = self.current.get(&id) {
            self.instances[i].held = true;
        }
    }

    fn enter(&mut self) {
        self.scopes.push(self.next_scope);
        self.next_scope += 1;
    }

    fn stmts(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            match s {
                Stmt::Assign { target, value } => {
                    self.expr(value);
                    self.bind(*target);
                }
                Stmt::AssignTuple { targets, value } => {
                    self.expr(value);
                    targets.iter().for_each(|t| self.bind(*t));
                }
                Stmt::For {
                    body, loop_carry, ..
                } => {
                    loop_carry.iter().for_each(|(outer, _)| self.hold(*outer));
                    self.enter();
                    loop_carry.iter().for_each(|(outer, _)| self.bind(*outer));
                    self.stmts(body);
                    loop_carry.iter().for_each(|(_, top)| self.hold(*top));
                    self.scopes.pop();
                    for (outer, top) in loop_carry {
                        self.bind(*outer);
                        self.hold(*outer);
                        self.bind(*top);
                    }
                }
                Stmt::If {
                    then_body,
                    else_body,
                    merge_carry,
                    ..
                } => {
                    self.enter();
                    self.stmts(then_body);
                    merge_carry.iter().for_each(|(_, t, _)| self.hold(*t));
                    self.scopes.pop();
                    self.enter();
                    self.stmts(else_body);
                    merge_carry.iter().for_each(|(_, _, e)| self.hold(*e));
                    self.scopes.pop();
                    merge_carry.iter().for_each(|(m, ..)| self.bind(*m));
                }
            }
        }
    }

    fn expr(&mut self, e: &Expr) {
        match e {
            Expr::Local(id) => {
                let at = self.reads;
                self.reads += 1;
                let scope = self.scope();
                if let Some(&i) = self.current.get(id) {
                    self.instances[i].reads.push((at, scope));
                }
            }
            Expr::Call { args, .. } => args.iter().for_each(|a| self.expr(a)),
            Expr::Mul { lhs, rhs } => {
                self.expr(lhs);
                self.expr(rhs);
            }
            _ => {}
        }
    }
}

impl Cx<'_, '_> {
    fn scan(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            match s {
                Stmt::Assign { value, .. } | Stmt::AssignTuple { value, .. } => {
                    self.scan_expr(value)
                }
                Stmt::For {
                    body, loop_carry, ..
                } => {
                    self.scan(body);
                    for (outer, top) in loop_carry {
                        self.carried.insert(*outer);
                        self.named.insert(*outer);
                        self.named.insert(*top);
                    }
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    merge_carry,
                } => {
                    let ivar = match cond {
                        BoolPred::Modulo { ivar, .. }
                        | BoolPred::NotModulo { ivar, .. }
                        | BoolPred::Less { ivar, .. }
                        | BoolPred::In { ivar, .. } => *ivar,
                    };
                    self.reads.insert(ivar);
                    self.named.insert(ivar);
                    self.scan(then_body);
                    self.scan(else_body);
                    for (_, then_final, else_final) in merge_carry {
                        self.named.insert(*then_final);
                        self.named.insert(*else_final);
                    }
                }
            }
        }
    }

    fn scan_expr(&mut self, e: &Expr) {
        match e {
            Expr::Local(id) => {
                self.reads.insert(*id);
                self.named.insert(*id);
            }
            Expr::Call { op, args } => {
                if *op == OpKind::Gemm {
                    for a in args {
                        if let Expr::Weight { id, .. } = a {
                            (self.gemms).insert(field_name(self.c.program.weights.path(*id)));
                        }
                    }
                }
                args.iter().for_each(|a| self.scan_expr(a))
            }
            Expr::Weight {
                id: weight,
                index: Some(id),
            } => {
                self.reads.insert(*id);
                self.named.insert(*id);
                (self.layered).insert(field_name(self.c.program.weights.path(*weight)));
            }
            Expr::Extern {
                index: Some(id), ..
            } => {
                self.reads.insert(*id);
                self.named.insert(*id);
            }
            Expr::Mul { lhs, rhs } => {
                self.scan_expr(lhs);
                self.scan_expr(rhs);
            }
            _ => {}
        }
    }

    /// `let mut l<id>` for a carried local, `let l<id>` for a named one, `let _` for one nothing
    /// names (its shape is still recorded).
    fn binder(&self, id: LocalId) -> String {
        if self.carried.contains(&id) {
            format!("mut l{}", id.0)
        } else if self.named.contains(&id) {
            format!("l{}", id.0)
        } else {
            "_".to_string()
        }
    }

    /// The comment naming the carrier line that binds `id`.
    fn origin(&self, id: LocalId) -> String {
        let name = self.c.program.locals.name(id);
        match self.c.program.locals.line(id) {
            Some(line) => {
                let text = (self.c.source.lines().nth(line as usize - 1))
                    .map(str::trim)
                    .unwrap_or("");
                format!(" // {}:{line}: {text}", self.c.file)
            }
            None => format!(" // {}: `{name}`, inserted by the compiler", self.c.file),
        }
    }

    fn stmts(&mut self, stmts: &[Stmt], depth: usize) -> Result<(), String> {
        for s in stmts {
            self.stmt(s, depth)?;
        }
        Ok(())
    }

    fn line(&mut self, depth: usize, text: &str) {
        let _ = writeln!(self.out, "{}{text}", "    ".repeat(depth));
    }

    fn stmt(&mut self, s: &Stmt, depth: usize) -> Result<(), String> {
        match s {
            Stmt::Assign {
                target,
                value: Expr::Call { op, args },
            } if *op == OpKind::Reshape => {
                let text = self.regroup(*target, args)?;
                self.line(depth, &text);
            }
            // `x = as_dim(y, <bound>)`: `y`'s rows, typed at the stated width.
            Stmt::Assign {
                target,
                value: Expr::Local(source),
            } if self.c.program.dim_casts.contains_key(target) => {
                let ty = dim_type(&self.c.program.dim_casts[target], &mut self.bounds)?;
                let source_text = self.read(*source);
                let operand = self.flow.local(*source);
                let call = self.flow.call("as_dim", vec![operand], &[ShapeKey::Local(*target)]);
                self.flow.bind(*target, self.flow.produced.get());
                let text = format!(
                    "let {}: Act<T, {ty}, _> = tr.bind({}, ops::as_dim(tr.at::<{call}>(), {source_text}));{}",
                    self.binder(*target),
                    target.0,
                    self.origin(*target)
                );
                self.line(depth, &text);
            }
            Stmt::Assign { target, value } => {
                let e = self.top(value, &[*target])?;
                self.flow.bind(*target, self.flow.produced.get());
                let text = format!(
                    "let {} = tr.bind({}, {e});{}",
                    self.binder(*target),
                    target.0,
                    self.origin(*target)
                );
                self.line(depth, &text);
            }
            Stmt::AssignTuple {
                targets,
                value: Expr::Call { op, args },
            } if *op == OpKind::Split => {
                let text = self.split(targets, args)?;
                self.line(depth, &text);
            }
            Stmt::AssignTuple { targets, value } => {
                let first = targets.first().ok_or("an empty tuple assignment")?;
                let e = self.top(value, targets)?;
                if let Some(v) = self.flow.produced.get() {
                    for (i, t) in targets.iter().enumerate() {
                        self.flow.bind(*t, Some(v + i));
                    }
                }
                let binders: Vec<String> = targets.iter().map(|t| self.binder(*t)).collect();
                let ids: Vec<String> = targets.iter().map(|t| t.0.to_string()).collect();
                let text = format!(
                    "let ({}) = tr.bind_tuple([{}], {e});{}",
                    binders.join(", "),
                    ids.join(", "),
                    self.origin(*first)
                );
                self.line(depth, &text);
            }
            Stmt::For {
                ivar,
                start,
                end,
                body,
                loop_carry,
            } => {
                let start = match start {
                    crate::classified::Bound::Lit(n) => *n,
                    crate::classified::Bound::Sym(name) => {
                        return Err(format!(
                            "{}: a loop from the bound `{name}`; the typed emit starts loops at \
                             a literal",
                            self.c.file
                        ));
                    }
                };
                let end = self.bound_type(end);
                let binder = match self.named.contains(ivar) {
                    true => format!("l{}", ivar.0),
                    false => "_".to_string(),
                };
                self.line(
                    depth,
                    &format!("for {binder} in tr.range::<{end}>({start}) {{"),
                );
                self.flow.enter();
                self.stmts(body, depth + 1)?;
                let tops: Vec<LocalId> = loop_carry.iter().map(|(_, top)| *top).collect();
                self.flow.exit(&tops);
                for (outer, top) in loop_carry {
                    self.line(depth + 1, &format!("l{} = l{};", outer.0, top.0));
                }
                self.line(depth, "}");
                // After the loop its carried-out bindings are the carried variables' last values.
                for (outer, top) in loop_carry {
                    if self.reads.contains(top) {
                        self.line(depth, &format!("let l{} = l{};", top.0, outer.0));
                    }
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                merge_carry,
            } => {
                let finals = |pick: fn(&(LocalId, LocalId, LocalId)) -> LocalId| {
                    let ids: Vec<String> = (merge_carry.iter())
                        .map(|m| format!("l{}", pick(m).0))
                        .collect();
                    format!("({},)", ids.join(", "))
                };
                let merges: Vec<String> = (merge_carry.iter())
                    .map(|(m, ..)| format!("m{}", m.0))
                    .collect();
                let cond = self.predicate(cond);
                self.line(
                    depth,
                    &format!("let ({},) = tr.branch({cond},", merges.join(", ")),
                );
                self.line(depth + 1, "|| {");
                self.stmts(then_body, depth + 2)?;
                self.line(depth + 2, &finals(|m| m.1));
                self.line(depth + 1, "},");
                self.line(depth + 1, "|| {");
                self.stmts(else_body, depth + 2)?;
                self.line(depth + 2, &finals(|m| m.2));
                self.line(depth + 1, "},");
                self.line(depth, ");");
                for (m, then_final, else_final) in merge_carry {
                    let arms = vec![self.flow.local(*then_final), self.flow.local(*else_final)];
                    self.flow.call("merge", arms, &[ShapeKey::Local(*m)]);
                    self.flow.bind(*m, self.flow.produced.get());
                    let text = format!(
                        "let {} = tr.bind({}, m{});{}",
                        self.binder(*m),
                        m.0,
                        m.0,
                        self.origin(*m)
                    );
                    self.line(depth, &text);
                }
            }
        }
        Ok(())
    }

    /// A DSL `reshape` as the structural regrouping its target names, annotated with the target's
    /// type so rustc checks it against the source's: splitting a product axis into the rows
    /// (`[num_tokens · H.., Hd]`, [`split_heads`]) or merging it back (`[num_tokens, Hd · H..]`,
    /// `merge_heads`); grouping `M` rows into one (`[num_tokens / M, X]`, `group_rows`) or back
    /// (`[num_tokens, E]`, `ungroup_rows`). Any other target is refused: a new kind of regrouping
    /// is a new structural signature, never a value check.
    fn regroup(&mut self, target: LocalId, args: &[Expr]) -> Result<String, String> {
        let [source] = args else {
            return Err(format!("{}: reshape takes one source", self.c.file));
        };
        let dims = (self.c.program.reshape_targets.get(&target))
            .ok_or_else(|| format!("{}: a reshape with no target shape", self.c.file))?;
        let rows = Dim::Bound(ROWS.to_string());
        let mut bounds = std::mem::take(&mut self.bounds);
        let refuse = || {
            format!(
                "{}: reshape to {dims:?} at{} is no structural regrouping the typed emit knows \
                 (split a product axis into the rows, or merge it back)",
                self.c.file,
                self.origin(target)
            )
        };
        let (op, ty) = match dims.as_slice() {
            // [rows · H.., Hd]: split.
            [Dim::Mul(prefix), hd] if prefix.contains(&rows) => {
                let heads: Vec<Dim> = prefix.iter().filter(|d| **d != rows).cloned().collect();
                let heads = dim_type(&canonical_mul(heads), &mut bounds)?;
                let hd = dim_type(hd, &mut bounds)?;
                ("split_heads", format!("Act<Mul<{heads}, T>, {hd}, _>"))
            }
            // [rows / M, X]: M consecutive rows become one.
            [Dim::Div(n, m), x] if **n == rows => {
                let m = dim_type(m, &mut bounds)?;
                let x = dim_type(x, &mut bounds)?;
                ("group_rows", format!("Act<Div<T, {m}>, {x}, _>"))
            }
            // [rows, Hd · H..]: merge back.
            [r, product @ Dim::Mul(_)] if *r == rows => (
                "merge_heads",
                format!("Act<T, {}, _>", dim_type(product, &mut bounds)?),
            ),
            // [rows, E]: grouped rows back to one per row (`group_rows`' inverse).
            [r, e] if *r == rows => (
                "ungroup_rows",
                format!("Act<T, {}, _>", dim_type(e, &mut bounds)?),
            ),
            _ => return Err(refuse()),
        };
        self.bounds = bounds;
        let source = self.expr(source, &mut Nest::of(target))?;
        let operand = self.flow.produced.take();
        let call = self.flow.call(op, vec![operand], &[ShapeKey::Local(target)]);
        self.flow.bind(target, self.flow.produced.get());
        Ok(format!(
            "let {}: {ty} = tr.bind({}, ops::{op}(tr.at::<{call}>(), {source}));{}",
            self.binder(target),
            target.0,
            self.origin(target)
        ))
    }

    /// A DSL `(a, b) = split(x, [wa, wb])`, typed at its widths: `x` must be `wa + wb` wide, in
    /// [`canonical_add`]'s order (the type every sum of those widths is written as), so rustc
    /// holds the split to `x`'s width.
    fn split(&mut self, targets: &[LocalId], args: &[Expr]) -> Result<String, String> {
        let ([a, b], [source]) = (targets, args) else {
            return Err(format!(
                "{}: split binds two parts of one source",
                self.c.file
            ));
        };
        let width = |part: &LocalId| {
            (self.c.program.split_widths.get(part))
                .cloned()
                .ok_or_else(|| format!("{}: a split part with no width", self.c.file))
        };
        let (wa, wb) = (width(a)?, width(b)?);
        let sum = canonical_add(vec![wa.clone(), wb.clone()]);
        // The order the sum's type writes the parts in, which the split's `SumOf` law names.
        let order = match &sum {
            Dim::Add(parts) if parts[..] == [wa.clone(), wb.clone()] => "InOrder",
            _ => "Reversed",
        };
        let mut bounds = std::mem::take(&mut self.bounds);
        let types = (
            dim_type(&wa, &mut bounds)?,
            dim_type(&wb, &mut bounds)?,
            dim_type(&sum, &mut bounds)?,
        );
        self.bounds = bounds;
        let (ta, tb, ts) = types;
        let source = self.expr(source, &mut Nest::of(*a))?;
        let operand = self.flow.produced.take();
        let shapes = [ShapeKey::Local(*a), ShapeKey::Local(*b)];
        let call = self.flow.call("split", vec![operand], &shapes);
        let v = self.flow.produced.get();
        self.flow.bind(*a, v);
        self.flow.bind(*b, v.map(|v| v + 1));
        Ok(format!(
            "let ({}, {}) = tr.bind_tuple([{}, {}], ops::split::<_, {ta}, {tb}, {ts}, {order}>(tr.at::<{call}>(), {source}));{}",
            self.binder(*a),
            self.binder(*b),
            a.0,
            b.0,
            self.origin(*a)
        ))
    }

    /// A statement's value, binding locals `targets` (a tuple's, or one): its operands each go
    /// through [`Self::expr`], so the trace records every nested value under the first. The value
    /// it computes is [`Flow::produced`].
    fn top(&self, e: &Expr, targets: &[LocalId]) -> Result<String, String> {
        let target = *targets.first().ok_or("a statement binds a local")?;
        let mut nest = Nest::of(target);
        self.flow.produced.set(None);
        match e {
            Expr::Call { .. } | Expr::Mul { .. } => self.value(e, &mut nest, Some(targets)),
            _ => self.expr(e, &mut nest),
        }
    }

    /// The call of `op` over `operands` as a value of the statement `nest` records: the statement's
    /// own (its `targets`), or its next nested one. Its number.
    fn record(
        &self,
        op: &str,
        operands: Vec<Option<usize>>,
        nest: &Nest,
        targets: Option<&[LocalId]>,
    ) -> Call {
        let shapes: Vec<ShapeKey> = match targets {
            Some(ts) => ts.iter().map(|t| ShapeKey::Local(*t)).collect(),
            None => vec![ShapeKey::Nested(nest.target, nest.next)],
        };
        self.flow.call(op, operands, &shapes)
    }

    /// `e`, an operand inside a statement: a call or product is recorded as the statement's next
    /// nested value, after its own operands.
    fn expr(&self, e: &Expr, nest: &mut Nest) -> Result<String, String> {
        match e {
            Expr::Call { .. } | Expr::Mul { .. } => {
                let value = self.value(e, nest, None)?;
                let n = nest.next;
                nest.next += 1;
                Ok(format!("tr.nested({}, {n}, {value})", nest.target.0))
            }
            _ => self.value(e, nest, None),
        }
    }

    /// A loop or predicate bound as a type: a literal's `Lit<n>`, a config bound's marker (named
    /// into the carrier's bounds).
    fn bound_type(&mut self, b: &crate::classified::Bound) -> String {
        match b {
            crate::classified::Bound::Lit(n) => format!("Lit<{n}>"),
            crate::classified::Bound::Sym(name) => {
                let name = name.to_string();
                self.bounds.insert(name.clone());
                marker(&name)
            }
        }
    }

    /// An `if`'s predicate, as the run's answer to it over its loop variable (`l<id>`, a `u32`):
    /// each bound a type ([`Self::bound_type`]), a named layer set its marker (named into the
    /// carrier's sets).
    fn predicate(&mut self, cond: &BoolPred) -> String {
        match cond {
            BoolPred::Modulo {
                ivar,
                divisor,
                remainder,
            }
            | BoolPred::NotModulo {
                ivar,
                divisor,
                remainder,
            } => {
                let eq = matches!(cond, BoolPred::Modulo { .. });
                let (d, r) = (self.bound_type(divisor), self.bound_type(remainder));
                format!("tr.modulo::<{d}, {r}>(l{}, {eq})", ivar.0)
            }
            BoolPred::Less { ivar, bound } => {
                format!("tr.less::<{}>(l{})", self.bound_type(bound), ivar.0)
            }
            BoolPred::In { ivar, members } => match members {
                crate::ast::InSet::Lit(set) => {
                    let set: Vec<String> = set.iter().map(u64::to_string).collect();
                    format!("tr.in_lits(&[{}], l{})", set.join(", "), ivar.0)
                }
                crate::ast::InSet::Named(name) => {
                    let name = name.to_string();
                    let m = marker(&name);
                    self.sets.insert(name);
                    format!("tr.in_set::<{m}>(l{})", ivar.0)
                }
            },
        }
    }

    /// A read of local `id`: moved at its last ([`Moves`]), else shared — the local still its own.
    fn read(&self, id: LocalId) -> String {
        let at = self.read_at.get();
        self.read_at.set(at + 1);
        match self.moves.contains(&at) {
            true => format!("l{}", id.0),
            false => format!("l{}.share()", id.0),
        }
    }

    /// `e`'s text: a call's or product's the statement's own value when `targets` are its locals.
    fn value(
        &self,
        e: &Expr,
        nest: &mut Nest,
        targets: Option<&[LocalId]>,
    ) -> Result<String, String> {
        self.flow.produced.set(None);
        let (name, args): (&str, Vec<&Expr>) = match e {
            Expr::Local(id) => {
                self.flow.produced.set(self.flow.local(*id));
                return Ok(self.read(*id));
            }
            Expr::Extern { kind, index } => {
                return Ok(match index {
                    Some(layer) => format!("tr.indexed(inputs.{}, l{})", kind.name(), layer.0),
                    None => format!("inputs.{}", kind.name()),
                });
            }
            Expr::Weight { id, index } => {
                let path = self.c.program.weights.path(*id);
                let field = field_name(path);
                return Ok(match self.bundles.get(&path.join(".")) {
                    // A bundle is its kind's constructor over its roles: its signature relates
                    // them. It is no weight of the program's (its roles are the checkpoint's).
                    Some(bundle) => {
                        use crate::bundles::{BundleArg, BundleRole, args, constructor};
                        let role = |r: &BundleRole| format!("w.{field}_{}", r.name());
                        let args: Vec<String> = (args(bundle.kind).iter())
                            .map(|arg| match arg {
                                BundleArg::Role(r) => role(r),
                                BundleArg::Part(ctor, parts) => {
                                    let parts: Vec<String> = parts.iter().map(role).collect();
                                    format!("ops::{ctor}(tr, {})", parts.join(", "))
                                }
                            })
                            .collect();
                        format!("ops::{}(tr, {})", constructor(bundle.kind), args.join(", "))
                    }
                    None => {
                        let layer = match index {
                            Some(l) => format!("Some(l{})", l.0),
                            None => "None".to_string(),
                        };
                        format!("tr.weight({}, {layer}, w.{field})", id.0)
                    }
                });
            }
            // A sum with a scalar operand offsets the tensor (Gemma's `(1 + w)` norm weight).
            Expr::Call { op, args }
                if *op == OpKind::Add
                    && let [a, b] = args.as_slice()
                    && (is_scalar(a) || is_scalar(b)) =>
            {
                let (x, s) = if is_scalar(b) { (a, b) } else { (b, a) };
                ("offset", vec![x, s])
            }
            Expr::Call { op, args } => {
                let name = (ARITY_FORMS.iter())
                    .find(|(o, arity, _)| o == op && *arity == args.len())
                    .map_or(op.as_str(), |(_, _, name)| name);
                (name, args.iter().collect())
            }
            // A product with a scalar operand scales the tensor; two tensors multiply elementwise.
            Expr::Mul { lhs, rhs } => match (is_scalar(lhs), is_scalar(rhs)) {
                (false, true) => ("scale", vec![&**lhs, &**rhs]),
                (true, false) => ("scale", vec![&**rhs, &**lhs]),
                _ => ("mul", vec![&**lhs, &**rhs]),
            },
            Expr::ScalarLit(f) => return Ok(format!("tr.scalar(ScalarArg::Lit({f:?}))")),
            Expr::SqrtBound { name, bf16 } => {
                return Ok(format!(
                    "tr.scalar(ScalarArg::SqrtBound {{ name: {:?}, bf16: {bf16} }})",
                    name.to_string()
                ));
            }
            Expr::ConfigScalar { name, recip } => {
                return Ok(format!(
                    "tr.scalar(ScalarArg::Config {{ name: {:?}, recip: {recip} }})",
                    name.to_string()
                ));
            }
        };
        // `ops::<name>` over its operands (each read's value, where it reads one, left in
        // `produced`), handed the place of the value it computes.
        let (mut texts, mut operands) = (Vec::new(), Vec::new());
        for a in args {
            texts.push(self.expr(a, nest)?);
            operands.push(self.flow.produced.take());
        }
        let call = self.record(name, operands, nest, targets);
        Ok(format!("ops::{name}(tr.at::<{call}>(), {})", texts.join(", ")))
    }
}

/// Where a statement's nested values are recorded: its target, and the next value's place.
struct Nest {
    target: LocalId,
    next: u32,
}

impl Nest {
    fn of(target: LocalId) -> Self {
        Self { target, next: 0 }
    }
}
