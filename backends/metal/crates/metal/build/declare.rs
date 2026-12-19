// SPDX-License-Identifier: Apache-2.0
//! The kernels' declarations, translated (`kernels_generated.rs`, included by `src/run/kernels.rs`):
//! every `SCRATCHY_DECLARE` a baked shader states is one candidate for the ops it claims, and each
//! claimed pattern of ops becomes one generated function choosing among its candidates and
//! launching the one chosen. Nothing else lists a declared kernel, restates its ABI, or picks it.
//!
//! A declaration, in the shader that instantiates the kernel (`baked.h` compiles it to nothing):
//!
//! ```text
//! SCRATCHY_DECLARE(FusedAddRmsnorm,
//!     symbol(fused_add_rmsnorm_{act}_s_{gain}_specialized),
//!     claims(rmsnorm(add(residual, delta) -> residual, weight) -> delta),
//!     requires(rows <= 5),
//!     priority(1),
//!     bind(FUSED_ARN_M = rows, FUSED_ARN_EPS = eps),
//!     grid(rows, 1, 1),
//!     threads(FUSED_ARN_THREADS, 1, 1),
//!     scale(x),
//!     writes(kv_cache_k))
//! ```
//!
//! - `symbol`: its instantiations, each `{name}` an element (`f16`, `bf16`) the op's facts name.
//! - `claims`: the ops it runs, as the op's pattern over its own buffers: each leaf a buffer the
//!   op's inputs bind, positionally; `op(…) -> b` the buffer that op's value lands in — over the
//!   leaf `b` where `b` is one, else a fresh value; `-> b = a` lands in buffer `b`, bound over leaf
//!   `a`; an inner op with no `->` is one a fused kernel never stores. A buffer named twice is
//!   one input, bound once; a leaf `_` is an input the kernel reads through another (a packed
//!   weight's second half), bound to nothing. Every kernel claiming one pattern (its buffer names
//!   aside) is a candidate for it.
//! - `requires`: conditions on the op's facts; `priority` orders the candidates of one pattern —
//!   the first, highest, whose conditions hold runs. An instantiation the facts name that the
//!   shader lacks fails its conditions too. One pattern's candidates never share a priority, and a
//!   one-op pattern's last candidate has no condition: every op has a kernel.
//! - `bind`: each constant it reads, and each buffer the claim does not bind, from the op's facts.
//! - `grid`, `threads`: its threadgroups and a threadgroup's threads.
//! - `scale` (optional): the grid axis scaled to the step's live rows; `scale(x, seqs(z))` also
//!   sets axis `z` to its sequences.
//! - `writes` (optional): buffers it writes through (chunk tables); every buffer the signature
//!   declares non-`const` and every claimed output is written.
//! - `bind(NAME = when(condition, expression))`: an optional constant, bound only where the
//!   condition holds. `bind` may repeat; a clause may be an object-like macro naming clauses (one
//!   constant set several kernels of a shader share).
//! - `scratch(Kind = bytes)`, `scratch_rows(Kind = bytes)` (optional): what it needs of the scratch
//!   buffer of a kind (`ScratchKind`), in all or for each row its step brings — reported at each
//!   launch to its run's sink, which a bake records and a pool sizes its workers' scratch by.
//! - `before(Step, …)`, `after(Step, …)`: the launches a candidate runs around its own, each a
//!   declaration that claims nothing (a step), `Step(a = b, …)` its name `a` read as `b`. A
//!   claim's buffers bind by name in every launch; any other is the op's fact.
//!
//! Every pattern's function takes the facts of its outermost op (`<Op>Facts`): one struct for
//! every kernel claiming that op, fused or not.
//!
//! Expressions: integers, `+ - * / %`, comparisons, `&& || !`, parentheses, `max`, `min`, `multiple_of`,
//! `div_ceil`, `next_pow2`, `clamp`, and names: a bound constant (its value), `<NAME>_SET` for an
//! optional one (whether bound), `step.<name>` a fact of the step ([`STEP`]: in a condition or a
//! grid, never in what keys a launch), else one of the op's facts — a `u32`, a `bool` where it
//! stands as a condition, an `f32`/`i32`/`bool` bound whole to a constant of that type, a `Span`
//! bound to a buffer, an `Elem` naming a symbol's element.
//!
//! A pattern whose conditions read the step chooses once for each step its run presents
//! (`Run::steps`): a run's own, one; a bake's, every value of those facts — so the bake keys every
//! kernel some step can choose.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// The element tags a symbol's `{name}` stands for, and the `Elem` each is.
const ELEMS: [(&str, &str); 2] = [("f16", "F16"), ("bf16", "Bf16")];

/// What a step is, as a declaration reads it (`step.<name>`): each a fact of the step, never of the
/// model, with its type and what it is. A step's facts choose a kernel and size its launch but never
/// key it — no constant, symbol or buffer reads one — and a condition reads only its `bool`s, every
/// value of which the bake takes ([`write_kernels_rs`]'s `StepView::every`).
const STEP: [(&str, &str, &str); 5] = [
    ("decode", "bool", "Every sequence brings one row."),
    ("one_seq", "bool", "It runs one sequence."),
    ("unrotated", "bool", "Some sequence's block table holds an unrotated (bit-31) block."),
    ("gathers", "bool", "It samples fewer rows than it runs: its sampled rows are gathered."),
    ("seqs", "u32", "Its sequences."),
];

/// Where an expression may read the step (`step.<name>`).
#[derive(Clone, Copy, PartialEq)]
enum Steps {
    /// Nowhere: a constant, a symbol, a buffer — what keys a launch.
    No,
    /// Its `bool`s: a condition.
    Bools,
    /// Any of it: a grid.
    Any,
}

/// Write `kernels_generated.rs`: one function per pattern the `baked` shaders' kernels claim, and
/// per op the facts its kernels read.
pub fn write_kernels_rs(out_dir: &Path, shader_dir: &Path, baked: &[PathBuf]) {
    let mut kernels: Vec<Candidate> = Vec::new();
    for shader in baked {
        let library = shader.file_stem().and_then(|s| s.to_str()).unwrap();
        let mut unit = Unit::default();
        let tokens = unit.read(shader, &[shader_dir, out_dir]);
        let tokens = unit.expand(tokens.into());
        let mut instances = unit.instances.clone();
        instances.extend(plain_kernels(&tokens).map(|k| (k.clone(), k)));
        for decl in std::mem::take(&mut unit.declared) {
            kernels.push(Candidate::new(&decl, library, &unit, &instances, &tokens));
        }
    }
    let mut names = HashSet::new();
    for c in &kernels {
        assert!(names.insert(c.name.clone()), "two kernels are declared `{}`", c.name);
    }
    let (candidates, steps): (Vec<Candidate>, Vec<Candidate>) =
        kernels.into_iter().partition(|c| c.claim.is_some());
    let steps: HashMap<String, Candidate> = steps.into_iter().map(|s| (s.name.clone(), s)).collect();
    for step in steps.keys() {
        assert!(
            candidates.iter().any(|c| c.before.iter().chain(&c.after).any(|u| u.step == *step)),
            "step `{step}` claims nothing and no candidate runs it"
        );
    }
    let mut groups: BTreeMap<String, Vec<Candidate>> = BTreeMap::new();
    for c in candidates {
        groups.entry(c.claim().shape()).or_default().push(c);
    }
    let mut facts: BTreeMap<String, Facts> = BTreeMap::new();
    let mut code = String::new();
    for (shape, mut group) in groups {
        group.sort_by_key(|c| std::cmp::Reverse(c.priority));
        let op = facts.entry(group[0].claim().op().to_owned()).or_default();
        emit_group(&shape, &group, &steps, op, &mut code);
    }
    let mut s = String::from(
        "// SPDX-License-Identifier: Apache-2.0\n\
         // Auto-generated by `scratchy-target-metal/build.rs` from the shaders' `SCRATCHY_DECLARE`s.\n",
    );
    for (op, f) in &facts {
        let fields: String = f.0.iter().map(|(n, t)| format!("    pub {n}: {t},\n")).collect();
        let _ = write!(
            s,
            "\n/// What the kernels claiming `{op}` read of the op.\n\
             #[derive(Clone, Copy, Debug)]\n\
             pub struct {}Facts {{\n{fields}}}\n",
            camel(op)
        );
    }
    let fields: String = (STEP.iter())
        .map(|(n, t, doc)| format!("    /// {doc}\n    pub {n}: {t},\n"))
        .collect();
    let bools: Vec<&str> = STEP.iter().filter(|(_, t, _)| *t == "bool").map(|(n, _, _)| *n).collect();
    let every: String = (bools.iter().enumerate())
        .map(|(i, n)| format!("            {n}: b & {} != 0,\n", 1u32 << i))
        .collect();
    let _ = write!(
        s,
        "\n/// What a step is, as the kernels' declarations read it (`step.<name>`).\n\
         #[derive(Clone, Copy, Debug)]\n\
         pub struct StepView {{\n{fields}}}\n\n\
         impl StepView {{\n    \
             /// Every value of its conditions' facts, the rest `self`'s: each step a bake keys.\n    \
             pub fn every(self) -> impl Iterator<Item = Self> {{\n        \
                 (0..1u32 << {n}).map(move |b| Self {{\n{every}            ..self\n        }})\n    \
             }}\n}}\n",
        n = bools.len(),
    );
    s.push_str(&code);
    std::fs::write(out_dir.join("kernels_generated.rs"), s).expect("write kernels_generated.rs");
}

/// A claimed pattern: a buffer, or an op over patterns — landing in a buffer, or (an inner op a
/// fused kernel never stores) nowhere. A buffer named twice is one input, bound once.
#[derive(Clone, Debug)]
enum Pattern {
    Leaf(String),
    Op {
        op: String,
        args: Vec<Pattern>,
        /// The buffer its value lands in, and the leaf that buffer is bound over (itself, where
        /// it is a leaf; `None` for a fresh value).
        out: Option<(String, Option<String>)>,
    },
}

impl Pattern {
    fn parse(t: &mut VecDeque<String>, here: &str) -> Self {
        let name = t.pop_front().unwrap_or_else(|| panic!("{here}: a claim ends early"));
        if t.front().is_none_or(|n| n != "(") {
            return Self::Leaf(name);
        }
        t.pop_front();
        let mut args = vec![Self::parse(t, here)];
        loop {
            match t.pop_front().as_deref() {
                Some(",") => args.push(Self::parse(t, here)),
                Some(")") => break,
                other => panic!("{here}: `{other:?}` in a claim"),
            }
        }
        let lands = t.front().is_some_and(|a| a == "-") && t.get(1).is_some_and(|a| a == ">");
        let out = lands.then(|| {
            t.drain(..2);
            let buffer = t.pop_front().unwrap_or_else(|| panic!("{here}: `->` names a buffer"));
            let over = t.front().is_some_and(|a| a == "=").then(|| {
                t.pop_front();
                t.pop_front().unwrap_or_else(|| panic!("{here}: `= leaf`"))
            });
            (buffer, over)
        });
        Self::Op { op: name, args, out }
    }

    /// The pattern with its buffers named by first appearance (`a`, `b`, …): what its candidates
    /// share.
    fn shape(&self) -> String {
        self.shape_with(&mut Vec::new())
    }

    fn shape_with(&self, seen: &mut Vec<String>) -> String {
        match self {
            Self::Leaf(l) => {
                let i = seen.iter().position(|x| x == l && l != "_").unwrap_or_else(|| {
                    seen.push(l.clone());
                    seen.len() - 1
                });
                char::from(b'a' + i as u8).to_string()
            }
            Self::Op { op, args, .. } => {
                let args: Vec<String> = args.iter().map(|a| a.shape_with(seen)).collect();
                format!("{op}({})", args.join(", "))
            }
        }
    }

    /// Its leaves, each once, in order of first appearance.
    fn leaves(&self, out: &mut Vec<String>) {
        match self {
            Self::Leaf(l) if l == "_" || !out.contains(l) => out.push(l.clone()),
            Self::Leaf(_) => {}
            Self::Op { args, .. } => args.iter().for_each(|a| a.leaves(out)),
        }
    }

    /// Its ops' landing buffers, innermost first.
    fn outs(&self, out: &mut Vec<(String, Option<String>)>) {
        if let Self::Op { args, out: o, .. } = self {
            args.iter().for_each(|a| a.outs(out));
            out.extend(o.clone());
        }
    }

    /// Its outermost op.
    fn op(&self) -> &str {
        match self {
            Self::Leaf(l) => l,
            Self::Op { op, .. } => op,
        }
    }

    /// The generated function's name: its ops, outermost first.
    fn function(&self) -> String {
        match self {
            Self::Leaf(_) => String::new(),
            Self::Op { op, args, .. } => {
                let inner: Vec<String> = args.iter().map(Self::function).filter(|f| !f.is_empty()).collect();
                std::iter::once(op.clone()).chain(inner).collect::<Vec<_>>().join("_")
            }
        }
    }
}

/// A kernel-signature buffer: its name, index, and whether the kernel writes it.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Buffer {
    name: String,
    index: u32,
    written: bool,
}

/// A `SCRATCHY_CONSTANT`: its slot, whether optional, its Rust type and `ConstantValue` constructor.
#[derive(Clone, Debug, PartialEq)]
struct Constant {
    slot: u32,
    optional: bool,
    rust: &'static str,
    ctor: &'static str,
}

/// A constant or buffer a kernel binds: `NAME = expression`, or `NAME = when(condition,
/// expression)`, an optional constant bound only where the condition holds.
struct Bind {
    lhs: String,
    when: Option<Vec<String>>,
    rhs: Vec<String>,
}

/// A step a candidate runs before or after its own kernel: its name, and each of its names
/// renamed to one of the candidate's.
struct Use {
    step: String,
    renames: Vec<(String, String)>,
}

/// One declared kernel: a candidate for the pattern it claims, or a step (no claim) candidates run
/// before or after their own kernel.
struct Candidate {
    library: String,
    name: String,
    symbol: String,
    holes: Vec<String>,
    /// Its instantiations: the element of each hole, and the symbol.
    instances: Vec<(Vec<&'static str>, String)>,
    claim: Option<Pattern>,
    requires: Vec<Vec<String>>,
    priority: i64,
    binds: Vec<Bind>,
    grid: Vec<Vec<String>>,
    threads: Vec<Vec<String>>,
    scale: Option<(String, Option<String>)>,
    writes: Vec<String>,
    /// What it needs of each scratch buffer it declares: per row its step brings, the kind, the
    /// bytes.
    scratch: Vec<(bool, String, Vec<String>)>,
    buffers: Vec<Buffer>,
    /// Each constant it binds: its declaration.
    constants: Vec<(String, Constant)>,
    before: Vec<Use>,
    after: Vec<Use>,
}

impl Candidate {
    fn new(
        args: &[Vec<String>],
        library: &str,
        unit: &Unit,
        kernels: &[(String, String)],
        tokens: &[String],
    ) -> Self {
        let [name] = &args[0][..] else {
            panic!("{library}.metal: a declaration names its item first: {:?}", args[0]);
        };
        let here = format!("{library}.metal `{name}`");
        let mut clauses: HashMap<String, Vec<Vec<String>>> = HashMap::new();
        for clause in &args[1..] {
            let (key, inner) = clause
                .split_first()
                .unwrap_or_else(|| panic!("{here}: an empty clause"));
            let mut inner: VecDeque<String> = inner.iter().cloned().collect();
            assert!(
                inner.front().is_some_and(|t| t == "(") && inner.back().is_some_and(|t| t == ")"),
                "{here}: clause `{key}` is `{key}(…)`"
            );
            let args = take_args(&mut inner);
            match clauses.entry(key.clone()) {
                std::collections::hash_map::Entry::Occupied(mut e) if key == "bind" => e.get_mut().extend(args),
                std::collections::hash_map::Entry::Occupied(_) => panic!("{here}: clause `{key}` twice"),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(args);
                }
            }
        }
        let mut take = |key: &str| clauses.remove(key);
        let symbol = take("symbol")
            .unwrap_or_else(|| panic!("{here}: no `symbol(…)`"))
            .concat()
            .concat();
        let claim = take("claims").map(|c| {
            let mut t: VecDeque<String> = c.concat().into();
            let p = Pattern::parse(&mut t, &here);
            assert!(t.is_empty(), "{here}: `{t:?}` past its claim");
            assert!(
                matches!(p, Pattern::Op { out: Some(_), .. }),
                "{here}: it claims an op, landing in a buffer (`-> b`)"
            );
            p
        });
        let requires = take("requires").unwrap_or_default();
        let priority = take("priority").map_or(0, |p| {
            p.concat().concat().parse().unwrap_or_else(|_| panic!("{here}: `priority(n)`"))
        });
        let binds: Vec<Bind> = (take("bind").unwrap_or_default().into_iter())
            .map(|b| {
                let eq = b.iter().position(|t| t == "=");
                let eq = eq.unwrap_or_else(|| panic!("{here}: `bind(NAME = expression)`: {b:?}"));
                let (lhs, rhs) = (b[..eq].concat(), b[eq + 1..].to_vec());
                if rhs.first().is_none_or(|w| w != "when") {
                    return Bind { lhs, when: None, rhs };
                }
                let mut inner: VecDeque<String> = rhs[1..].iter().cloned().collect();
                let parts = take_args(&mut inner);
                let ([cond, value], true) = (&parts[..], inner.is_empty()) else {
                    panic!("{here}: `{lhs} = when(condition, expression)`");
                };
                Bind {
                    lhs,
                    when: Some(cond.clone()),
                    rhs: value.clone(),
                }
            })
            .collect();
        let three = |v: Option<Vec<Vec<String>>>, key: &str| {
            let v = v.unwrap_or_else(|| panic!("{here}: no `{key}(…)`"));
            assert_eq!(v.len(), 3, "{here}: `{key}` is three expressions");
            v
        };
        let grid = three(take("grid"), "grid");
        let threads = three(take("threads"), "threads");
        let scale = take("scale").map(|s| match &s[..] {
            [axis] => (axis.concat(), None),
            [axis, set] if set.len() == 4 && set[0] == "seqs" => (axis.concat(), Some(set[2].clone())),
            other => panic!("{here}: `scale(x)` or `scale(x, seqs(z))`: {other:?}"),
        });
        let writes: Vec<String> = take("writes").unwrap_or_default().iter().map(|w| w.concat()).collect();
        let needs = |v: Option<Vec<Vec<String>>>, rows: bool| -> Vec<(bool, String, Vec<String>)> {
            (v.unwrap_or_default().into_iter())
                .map(|n| match &n[..] {
                    [kind, eq, bytes @ ..] if eq == "=" && !bytes.is_empty() => {
                        assert!(
                            ["SplitK", "Moe", "RopedK"].contains(&kind.as_str()),
                            "{here}: `{kind}` is no `ScratchKind`"
                        );
                        (rows, kind.clone(), bytes.to_vec())
                    }
                    other => panic!("{here}: `scratch(Kind = bytes)`: {other:?}"),
                })
                .collect()
        };
        let mut scratch = needs(take("scratch"), false);
        scratch.extend(needs(take("scratch_rows"), true));
        let uses = |v: Option<Vec<Vec<String>>>| -> Vec<Use> {
            (v.unwrap_or_default().into_iter())
                .map(|u| {
                    let (step, rest) = u.split_first().unwrap_or_else(|| panic!("{here}: an empty step"));
                    let mut rest: VecDeque<String> = rest.iter().cloned().collect();
                    let renames = if rest.is_empty() {
                        Vec::new()
                    } else {
                        (take_args(&mut rest).into_iter())
                            .map(|r| match &r[..] {
                                [a, eq, b] if eq == "=" => (a.clone(), b.clone()),
                                other => panic!("{here}: `{step}(name = name, …)`: {other:?}"),
                            })
                            .collect()
                    };
                    Use {
                        step: step.clone(),
                        renames,
                    }
                })
                .collect()
        };
        let (before, after) = (uses(take("before")), uses(take("after")));
        assert!(clauses.is_empty(), "{here}: unknown clauses {:?}", clauses.keys());
        assert!(
            claim.is_some() || (requires.is_empty() && before.is_empty() && after.is_empty()),
            "{here}: a step (no `claims`) has no conditions and no steps of its own"
        );

        // The symbol's holes and its instantiations.
        let mut parts = vec![String::new()];
        let mut holes = Vec::new();
        let mut rest = symbol.as_str();
        while let Some(open) = rest.find('{') {
            let close = rest[open..].find('}').map(|c| open + c).expect("a hole closes");
            parts.last_mut().unwrap().push_str(&rest[..open]);
            holes.push(rest[open + 1..close].to_owned());
            parts.push(String::new());
            rest = &rest[close + 1..];
        }
        parts.last_mut().unwrap().push_str(rest);
        let mut instances = Vec::new();
        let mut functions = Vec::new();
        for combo in 0..ELEMS.len().pow(holes.len() as u32) {
            let elems: Vec<(&str, &'static str)> = (0..holes.len())
                .map(|h| ELEMS[combo / ELEMS.len().pow(h as u32) % ELEMS.len()])
                .collect();
            let mut sym = parts[0].clone();
            for (h, (tag, _)) in elems.iter().enumerate() {
                sym.push_str(tag);
                sym.push_str(&parts[h + 1]);
            }
            if let Some((_, f)) = kernels.iter().find(|(s, _)| *s == sym) {
                instances.push((elems.iter().map(|e| e.1).collect(), sym));
                functions.push(f.clone());
            }
        }
        assert!(!instances.is_empty(), "{here}: the shader instantiates no `{symbol}`");
        let buffers = signature(tokens, &functions[0], &here);
        for (f, (_, sym)) in functions.iter().zip(&instances).skip(1) {
            assert_eq!(signature(tokens, f, &here), buffers, "{here}: `{sym}` binds other buffers");
        }
        let has = |b: &str| buffers.iter().any(|x| x.name == b);
        for b in &writes {
            assert!(has(b), "{here}: `{b}` is no buffer of its signature");
        }
        if let Some(claim) = &claim {
            let (mut leaves, mut outs) = (Vec::new(), Vec::new());
            claim.leaves(&mut leaves);
            claim.outs(&mut outs);
            for (_, over) in &outs {
                if let Some(l) = over {
                    assert!(leaves.contains(l), "{here}: `= {l}` is no leaf of its claim");
                }
            }
        }
        let mut constants = Vec::new();
        for bind in &binds {
            if has(&bind.lhs) {
                assert!(bind.when.is_none(), "{here}: buffer `{}` is bound `when`", bind.lhs);
                continue;
            }
            let k = unit.constants.get(&bind.lhs).unwrap_or_else(|| {
                panic!("{here}: `{}` is neither a buffer nor a `SCRATCHY_CONSTANT` of its shader", bind.lhs)
            });
            assert!(
                bind.when.is_none() || k.optional,
                "{here}: `{}` is bound `when` but is no `SCRATCHY_CONSTANT_OPTIONAL`",
                bind.lhs
            );
            constants.push((bind.lhs.clone(), k.clone()));
        }
        Self {
            library: library.into(),
            name: name.clone(),
            symbol,
            holes,
            instances,
            claim,
            requires,
            priority,
            binds,
            grid,
            threads,
            scale,
            writes,
            scratch,
            buffers,
            constants,
            before,
            after,
        }
    }

    fn here(&self) -> String {
        format!("{}.metal `{}`", self.library, self.name)
    }

    fn claim(&self) -> &Pattern {
        self.claim.as_ref().expect("a candidate claims a pattern")
    }

    /// Whether every element combination its holes name is instantiated.
    fn total_instances(&self) -> bool {
        self.instances.len() == ELEMS.len().pow(self.holes.len() as u32)
    }

    /// Its launches in order — its steps before, itself, its steps after — each with its renames.
    fn stages<'a>(&'a self, steps: &'a HashMap<String, Candidate>) -> Vec<(&'a Candidate, &'a [(String, String)])> {
        let step = |u: &'a Use| {
            let s = (steps.get(&u.step)).unwrap_or_else(|| panic!("{}: no step `{}`", self.here(), u.step));
            (s, &u.renames[..])
        };
        let mut v: Vec<_> = self.before.iter().map(step).collect();
        v.push((self, &[][..]));
        v.extend(self.after.iter().map(step));
        v
    }
}

/// The facts an op's candidates read, each with its type.
#[derive(Default)]
struct Facts(BTreeMap<String, &'static str>);

impl Facts {
    fn note(&mut self, name: &str, ty: &'static str, here: &str) {
        if let Some(old) = self.0.insert(name.to_owned(), ty) {
            assert_eq!(old, ty, "{here}: fact `{name}` is a `{old}` and a `{ty}`");
        }
    }
}

/// `name`, renamed.
fn renamed(name: &str, renames: &[(String, String)]) -> String {
    (renames.iter().find(|(a, _)| a == name)).map_or_else(|| name.to_owned(), |(_, b)| b.clone())
}

/// What a name in a kernel's expression is: the kernel's, under a candidate's renames.
struct Scope<'a> {
    c: &'a Candidate,
    renames: &'a [(String, String)],
}

impl Scope<'_> {
    /// The constant `name` binds unconditionally, if it binds one.
    fn constant(&self, name: &str) -> Option<&Bind> {
        let bind = (self.c.binds.iter()).find(|b| b.lhs == name && self.c.constants.iter().any(|(n, _)| n == name))?;
        assert!(bind.when.is_none(), "{}: `{name}` is bound only `when`: no expression reads it", self.c.here());
        Some(bind)
    }

    /// `e` in Rust, of type `ty` (`u32`, `bool`): its names the kernel's constants, the op's facts
    /// and, where `steps` allows, the step's.
    fn expr(&self, e: &[String], ty: &'static str, steps: Steps, facts: &mut Facts) -> String {
        let here = self.c.here();
        let e: Vec<String> = e.iter().map(|t| renamed(t, self.renames)).collect();
        let e = step_terms(&merge_literals(&e));
        let mut out = String::new();
        let mut prev_word = false;
        // Each open parenthesis: whether it opens a call's arguments (each a `u32`).
        let mut parens: Vec<bool> = Vec::new();
        for (i, t) in e.iter().enumerate() {
            let call = e.get(i + 1).is_some_and(|n| n == "(");
            match t.as_str() {
                "(" => parens.push(i > 0 && e[i - 1].starts_with(|c: char| c.is_ascii_alphabetic())),
                ")" => {
                    parens.pop();
                }
                _ => {}
            }
            let in_call = parens.last().copied().unwrap_or(false);
            let word = t.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_');
            let piece = if !word {
                assert!(
                    "+-*/%<>=!&|(),".contains(t.as_str()) && t.len() == 1,
                    "{here}: `{t}` in an expression"
                );
                if t == "," { ", ".into() } else { t.clone() }
            } else if t.starts_with(|c: char| c.is_ascii_digit()) || t == "true" || t == "false" {
                t.clone()
            } else if let Some(name) = t.strip_prefix("step.") {
                let (_, sty, _) = (STEP.iter().find(|(n, _, _)| *n == name))
                    .unwrap_or_else(|| panic!("{here}: a step has no `{name}`"));
                match steps {
                    Steps::No => panic!("{here}: `{t}` keys a launch: a step's facts choose and size one"),
                    Steps::Bools => assert_eq!(*sty, "bool", "{here}: a condition reads `{t}`, no `bool`: the bake takes each value a condition reads"),
                    Steps::Any => {}
                }
                t.clone()
            } else if call {
                match t.as_str() {
                    "max" | "min" | "div_ceil" | "clamp" => format!("u32::{t}"),
                    "next_pow2" => "u32::next_power_of_two".into(),
                    "multiple_of" => "u32::is_multiple_of".into(),
                    f => panic!("{here}: no function `{f}`"),
                }
            } else if self.constant(t).is_some() {
                let (_, k) = self.c.constants.iter().find(|(n, _)| n == t).unwrap();
                assert_eq!(k.rust, "u32", "{here}: `{t}` in an expression is no uint");
                local(t)
            } else if let Some(n) = t.strip_suffix("_SET") {
                let bound = self.constant(n).is_some();
                if ty == "u32" { u32::from(bound).to_string() } else { bound.to_string() }
            } else {
                let prev = i.checked_sub(1).map(|p| e[p].as_str());
                let next = e.get(i + 1).map(String::as_str);
                let lone_prev = prev.is_none_or(|p| ["(", ",", "&", "|", "!"].contains(&p));
                let lone_next = next.is_none_or(|n| [")", ",", "&", "|"].contains(&n));
                let lone = lone_prev && lone_next && !in_call;
                let fact_ty = if ty == "bool" && lone { "bool" } else { "u32" };
                facts.note(t, fact_ty, &here);
                format!("f.{t}")
            };
            if word && prev_word {
                out.push(' ');
            }
            prev_word = word;
            out.push_str(&piece);
        }
        out
    }

    /// The constant `bind` binds, its value in Rust.
    fn value(&self, bind: &Bind, k: &Constant, facts: &mut Facts) -> String {
        let here = self.c.here();
        let rhs: Vec<String> = bind.rhs.iter().map(|t| renamed(t, self.renames)).collect();
        let rhs = merge_literals(&rhs);
        match k.rust {
            "u32" => self.expr(&rhs, "u32", Steps::No, facts),
            "i32" => match &rhs[..] {
                [one] if one.chars().all(|c| c.is_ascii_digit()) => one.clone(),
                _ => format!("({}) as i32", self.expr(&rhs, "u32", Steps::No, facts)),
            },
            ty => match &rhs[..] {
                [one] if one.starts_with(|c: char| c.is_ascii_digit()) || one == "true" || one == "false" => one.clone(),
                [one] => {
                    assert!(one != "step", "{here}: `{}` keys a launch: a step's facts choose and size one", bind.lhs);
                    facts.note(one, ty, &here);
                    format!("f.{one}")
                }
                _ => panic!("{here}: `{}` (a `{ty}`) binds one fact or literal", bind.lhs),
            },
        }
    }
}

/// `e` with each `step . <name>` one term, `step.<name>`.
fn step_terms(e: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for t in e {
        if out.len() >= 2 && out[out.len() - 1] == "." && out[out.len() - 2] == "step" {
            out.truncate(out.len() - 2);
            out.push(format!("step.{t}"));
        } else {
            out.push(t.clone());
        }
    }
    out
}

/// `e` with each `<digits> . <digits>` one literal.
fn merge_literals(e: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for t in e {
        let digits = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit());
        if out.len() >= 2 && out[out.len() - 1] == "." && digits(&out[out.len() - 2]) && digits(t) {
            out.pop();
            let int = out.pop().unwrap();
            out.push(format!("{int}.{t}"));
        } else {
            out.push(t.clone());
        }
    }
    out
}

/// A constant's local in a candidate's launch.
fn local(name: &str) -> String {
    format!("c_{}", name.to_ascii_lowercase())
}

/// Emit one pattern's function choosing among `group` (by priority), and each candidate's
/// launches; the facts they read noted in `facts`, the facts of the pattern's outermost op.
fn emit_group(shape: &str, group: &[Candidate], steps: &HashMap<String, Candidate>, facts: &mut Facts, s: &mut String) {
    let claim = group[0].claim();
    let function = claim.function();
    let mut leaves = Vec::new();
    claim.leaves(&mut leaves);
    let mut outs = Vec::new();
    claim.outs(&mut outs);
    let (n_in, n_out) = (leaves.len(), outs.len());
    for pair in group.windows(2) {
        assert!(
            pair[0].priority != pair[1].priority,
            "`{shape}`: `{}` and `{}` share priority {}",
            pair[0].here(),
            pair[1].here(),
            pair[0].priority
        );
    }
    let facts_ty = format!("{}Facts", camel(claim.op()));
    let mut bodies = String::new();
    let mut branches: Vec<(Vec<String>, String)> = Vec::new();
    let last = group.len() - 1;
    let single = matches!(claim, Pattern::Op { args, .. } if args.iter().all(|a| matches!(a, Pattern::Leaf(_))));
    for (i, c) in group.iter().enumerate() {
        let here = c.here();
        let scope = Scope { c, renames: &[] };
        let mut conds: Vec<String> = (c.requires.iter())
            .map(|r| scope.expr(r, "bool", Steps::Bools, facts))
            .collect();
        let stages = c.stages(steps);
        for (k, renames) in &stages {
            let holes: Vec<String> = k.holes.iter().map(|h| renamed(h, renames)).collect();
            for h in &holes {
                facts.note(h, "Elem", &here);
            }
            if !k.total_instances() {
                let pats: Vec<String> = (k.instances.iter())
                    .map(|(elems, _)| {
                        let e: Vec<String> = elems.iter().map(|e| format!("Elem::{e}")).collect();
                        format!("({},)", e.join(", "))
                    })
                    .collect();
                let holes: Vec<String> = holes.iter().map(|h| format!("f.{h}")).collect();
                conds.push(format!("matches!(({},), {})", holes.join(", "), pats.join(" | ")));
            }
        }
        let call = format!("{function}_{}(run, step, f, ins, fresh)", c.name.to_ascii_lowercase());
        if conds.is_empty() {
            assert_eq!(i, last, "`{shape}`: `{here}` has no condition, so no candidate past it runs");
        } else if i == last {
            assert!(!single, "`{shape}`: its last candidate `{here}` has conditions: an op with no kernel");
        }
        branches.push((conds, call));
        emit_candidate(c, &stages, &function, &facts_ty, facts, &mut bodies);
    }
    let total = branches.last().is_some_and(|(conds, _)| conds.is_empty());
    let ret = if total { format!("[Out; {n_out}]") } else { format!("Option<[Out; {n_out}]>") };
    // A choice the step's facts make runs once a step: each value a bake keys, its own on a run.
    let stepped = group.iter().any(|c| c.requires.iter().flatten().any(|t| t == "step"));
    let value = |call: &str| if total { call.to_owned() } else { format!("Some({call})") };
    let mut chain = String::new();
    for (conds, call) in &branches {
        if conds.is_empty() {
            if chain.is_empty() {
                chain.push_str(&value(call));
            } else {
                let _ = write!(chain, "{{\n        {}\n    }}", value(call));
            }
        } else {
            let cond = match &conds[..] {
                [one] => one.clone(),
                _ => conds.iter().map(|c| format!("({c})")).collect::<Vec<_>>().join(" && "),
            };
            let _ = write!(chain, "if {cond} {{\n        {}\n    }} else ", value(call));
        }
    }
    if !total {
        chain.push_str("{\n        None\n    }");
    }
    let chain = match (stepped, total) {
        (false, _) => format!("let step = run.view();\n    {chain}"),
        (true, true) => format!(
            "let mut out = None;\n    \
             for step in run.steps() {{\n        \
                 out = Some({chain});\n    \
             }}\n    \
             out.expect(\"a run presents a step\")"
        ),
        (true, false) => format!(
            "let (mut out, mut every) = (None, true);\n    \
             for step in run.steps() {{\n        \
                 let o = {chain};\n        \
                 every &= o.is_some();\n        \
                 out = o.or(out);\n    \
             }}\n    \
             out.filter(|_| every)"
        ),
    };
    let order: Vec<String> = group.iter().map(|c| format!("`{}` ({})", c.name, c.priority)).collect();
    let _ = write!(
        s,
        "\n/// `{shape}`, its {n_in} inputs bound to `ins`: the first of its kernels by priority — {order} —\n\
         /// whose conditions `f` meets, launched; each op's value where it landed, innermost first.\n\
         pub fn {function}<M, S: Sink>(\n    run: &Run<'_, M, S>,\n    f: &{facts_ty},\n    ins: [Span; {n_in}],\n    \
         fresh: &mut dyn FnMut() -> Span,\n) -> {ret} {{\n    {chain}\n}}\n{bodies}",
        order = order.join(", "),
    );
}

/// Emit candidate `c`'s launches, `stages` (its steps' and its own): `<function>_<name>`.
fn emit_candidate(
    c: &Candidate,
    stages: &[(&Candidate, &[(String, String)])],
    function: &str,
    facts_ty: &str,
    facts: &mut Facts,
    s: &mut String,
) {
    let here = c.here();
    let mut leaves = Vec::new();
    c.claim().leaves(&mut leaves);
    let mut outs = Vec::new();
    c.claim().outs(&mut outs);
    // Each name the claim binds: its span, and (a fresh value) its local, placed where a launch
    // first binds it.
    let mut spans: HashMap<String, String> = HashMap::new();
    for (i, l) in leaves.iter().enumerate().filter(|(_, l)| *l != "_") {
        spans.insert(l.clone(), format!("ins[{i}]"));
    }
    let mut out_values = Vec::new();
    let mut unplaced: Vec<String> = Vec::new();
    for (b, over) in &outs {
        let over = over.clone().or_else(|| leaves.contains(b).then(|| b.clone()));
        match over {
            Some(l) => {
                let i = leaves.iter().position(|x| *x == l).unwrap();
                spans.insert(b.clone(), format!("ins[{i}]"));
                out_values.push(format!("Out::Over({i})"));
            }
            None => {
                let v = format!("out_{}", b.to_ascii_lowercase());
                spans.insert(b.clone(), v.clone());
                unplaced.push(b.clone());
                out_values.push(format!("Out::Fresh({v})"));
            }
        }
    }
    let fresh = !unplaced.is_empty();
    let claimed: Vec<&String> = outs.iter().map(|o| &o.0).collect();
    let mut bound: HashSet<String> = HashSet::new();
    let mut body = String::new();
    for (k, renames) in stages {
        let khere = k.here();
        let scope = Scope { c: k, renames };
        let mut block = String::new();
        let (mut fixed, mut optional) = (Vec::new(), Vec::new());
        let mut buffer_binds: HashMap<&str, String> = HashMap::new();
        for bind in &k.binds {
            let Some((_, konst)) = k.constants.iter().find(|(n, _)| *n == bind.lhs) else {
                let [fact] = &bind.rhs[..] else {
                    panic!("{khere}: buffer `{}` binds one name", bind.lhs);
                };
                buffer_binds.insert(&bind.lhs, renamed(fact, renames));
                continue;
            };
            let value = scope.value(bind, konst, facts);
            let ctor = |v: &str| format!("C::{}({}, {v})", konst.ctor, konst.slot);
            match &bind.when {
                None => {
                    let _ = writeln!(block, "        let {}: {} = {value};", local(&bind.lhs), konst.rust);
                    fixed.push(ctor(&local(&bind.lhs)));
                }
                Some(cond) => {
                    let cond = scope.expr(cond, "bool", Steps::No, facts);
                    optional.push(format!("({cond}).then(|| {})", ctor(&value)));
                }
            }
        }
        let mut buffers = Vec::new();
        for b in &k.buffers {
            let name = renamed(&b.name, renames);
            let target = if spans.contains_key(&name) {
                assert!(
                    !buffer_binds.contains_key(b.name.as_str()),
                    "{khere}: buffer `{}` is the claim's `{name}`",
                    b.name
                );
                name
            } else if let Some(t) = buffer_binds.get(b.name.as_str()) {
                t.clone()
            } else {
                continue;
            };
            let span = match spans.get(&target) {
                Some(span) => {
                    if let Some(p) = unplaced.iter().position(|u| *u == target) {
                        unplaced.remove(p);
                        let _ = writeln!(body, "    let {span} = fresh();");
                    }
                    bound.insert(target.clone());
                    span.clone()
                }
                None => {
                    facts.note(&target, "Span", &khere);
                    format!("f.{target}")
                }
            };
            let written = b.written || k.writes.contains(&b.name) || claimed.contains(&&target);
            buffers.push(format!("({}, {span}, {written})", b.index));
        }
        let three = |e: &[Vec<String>], facts: &mut Facts| {
            let v: Vec<String> = e.iter().map(|x| scope.expr(x, "u32", Steps::Any, facts)).collect();
            format!("({}, {}, {})", v[0], v[1], v[2])
        };
        let grid = three(&k.grid, facts);
        let threads = three(&k.threads, facts);
        let axis = |a: &str| match a {
            "x" => "MScaleAxis::X",
            "y" => "MScaleAxis::Y",
            "z" => "MScaleAxis::Z",
            a => panic!("{khere}: axis `{a}`"),
        };
        let scaling = match &k.scale {
            None => "None".to_owned(),
            Some((a, set)) => format!(
                "Some(MScaling {{ axis: {}, bucket_m: BucketM(run.step.rows), set_axis: {} }})",
                axis(a),
                set.as_ref().map_or("None".into(), |z| format!("Some(crate::tape::lowered::SetAxis::Seqs({}))", axis(z)))
            ),
        };
        let symbol = if k.holes.is_empty() {
            format!("{:?}", k.instances[0].1)
        } else {
            let holes: Vec<String> = k.holes.iter().map(|h| format!("f.{}", renamed(h, renames))).collect();
            let mut arms = String::new();
            for (elems, sym) in &k.instances {
                let e: Vec<String> = elems.iter().map(|e| format!("Elem::{e}")).collect();
                let _ = write!(arms, "\n            ({},) => {sym:?},", e.join(", "));
            }
            if !k.total_instances() {
                arms.push_str("\n            _ => unreachable!(\"its conditions name an instantiation\"),");
            }
            format!("match ({},) {{{arms}\n        }}", holes.join(", "))
        };
        let constants = if optional.is_empty() {
            format!("&[{}]", fixed.join(", "))
        } else {
            let _ = writeln!(
                block,
                "        let constants: Vec<C> = [{}].into_iter().chain([{}].into_iter().flatten()).collect();",
                fixed.join(", "),
                optional.join(", ")
            );
            "&constants".to_owned()
        };
        for (rows, kind, bytes) in &k.scratch {
            let need = if *rows { "Rows" } else { "Total" };
            let bytes = scope.expr(bytes, "u32", Steps::No, facts);
            let _ = writeln!(block, "        run.scratch(ScratchNeed::{need}(ScratchKind::{kind}, {bytes}), step);");
        }
        let _ = write!(
            body,
            "    // `{library}.metal`'s `{symbol_pattern}`.\n    {{\n\
             {block}        let function = {symbol};\n        \
             run.dispatch(Dispatch {{\n            \
                 library: {library:?},\n            \
                 function,\n            \
                 constants: {constants},\n            \
                 threadgroups: {grid},\n            \
                 threads: {threads},\n            \
                 buffers: &[{buffers}],\n            \
                 scaling: {scaling},\n        \
             }});\n    }}\n",
            library = k.library,
            symbol_pattern = k.symbol,
            buffers = buffers.join(", "),
        );
    }
    for name in spans.keys() {
        assert!(bound.contains(name), "{here}: its claim's `{name}` is no buffer of its launches");
    }
    let fresh_param = if fresh { "fresh" } else { "_fresh" };
    let reads_step = stages.iter().any(|(k, _)| {
        !k.scratch.is_empty() || k.grid.iter().chain(&k.threads).flatten().any(|t| t == "step")
    });
    let step_param = if reads_step { "step" } else { "_step" };
    let _ = write!(
        s,
        "\n/// `{shape}` by `{name}`.\n\
         fn {function}_{lower}<M, S: Sink>(\n    run: &Run<'_, M, S>,\n    {step_param}: StepView,\n    f: &{facts_ty},\n    \
         ins: [Span; {n_in}],\n    {fresh_param}: &mut dyn FnMut() -> Span,\n) -> [Out; {n_out}] {{\n\
         {body}    [{outs}]\n}}\n",
        shape = c.claim().shape(),
        name = c.name,
        lower = c.name.to_ascii_lowercase(),
        n_in = leaves.len(),
        n_out = outs.len(),
        outs = out_values.join(", "),
    );
}

/// `snake_case` as `CamelCase`.
fn camel(s: &str) -> String {
    s.split('_')
        .map(|w| {
            let mut c = w.chars();
            c.next().map_or(String::new(), |f| f.to_ascii_uppercase().to_string() + c.as_str())
        })
        .collect()
}

/// The buffers of `function`'s signature: its first definition's `[[buffer(n)]]` parameters.
fn signature(tokens: &[String], function: &str, here: &str) -> Vec<Buffer> {
    let at = (0..tokens.len().saturating_sub(2))
        .find(|&i| tokens[i] == "void" && tokens[i + 1] == function && tokens[i + 2] == "(")
        .unwrap_or_else(|| panic!("{here}: no definition of `{function}`"));
    let mut input: VecDeque<String> = tokens[at + 2..].iter().cloned().collect();
    let mut buffers: Vec<Buffer> = Vec::new();
    for param in take_args(&mut input) {
        let Some(b) = param.windows(4).position(|w| w[0] == "buffer" && w[1] == "(" && w[3] == ")")
        else {
            continue;
        };
        let index: u32 = param[b + 2]
            .parse()
            .unwrap_or_else(|_| panic!("{here}: `{function}`'s buffer index `{}`", param[b + 2]));
        let open = param.iter().position(|t| t == "[").expect("an attribute opens");
        let name = param[open - 1].clone();
        let written = param.iter().any(|t| t == "device") && !param.iter().any(|t| t == "const");
        assert!(
            !buffers.iter().any(|o| o.index == index || o.name == name),
            "{here}: `{function}` binds `{name}` / buffer {index} twice"
        );
        buffers.push(Buffer {
            name,
            index,
            written,
        });
    }
    buffers
}

/// A `#define`: its parameters (`None` for an object-like macro) and its body's tokens.
struct Macro {
    params: Option<Vec<String>>,
    body: Vec<String>,
}

/// One shader's translation unit, preprocessed as far as its declarations need: its macros
/// expanded (`##` pasting, `__VA_ARGS__`), every `#if` branch taken; its kernel instantiations,
/// constants and declarations recorded.
#[derive(Default)]
struct Unit {
    macros: HashMap<String, Macro>,
    seen: HashSet<PathBuf>,
    /// Each `SCRATCHY_KERNEL(symbol, function<…>)`: its symbol and function.
    instances: Vec<(String, String)>,
    /// Each `SCRATCHY_CONSTANT[_OPTIONAL](type, name, slot)`, by name.
    constants: BTreeMap<String, Constant>,
    /// Each `SCRATCHY_DECLARE`'s arguments, as written.
    declared: Vec<Vec<Vec<String>>>,
    expansions: usize,
}

impl Unit {
    /// `file`'s tokens outside directives, its quoted includes' read in place (each once); its
    /// `#define`s and `#undef`s applied.
    fn read(&mut self, file: &Path, dirs: &[&Path]) -> Vec<String> {
        if !self.seen.insert(file.to_path_buf()) {
            return Vec::new();
        }
        let src = std::fs::read_to_string(file)
            .unwrap_or_else(|e| panic!("read {} failed: {e}", file.display()));
        let mut tokens = Vec::new();
        for line in strip_comments(&src.replace("\\\n", "")).lines() {
            let Some(directive) = line.trim_start().strip_prefix('#') else {
                tokens.extend(tokenize(line));
                continue;
            };
            let directive = directive.trim_start();
            let word = directive.split(|c: char| !c.is_ascii_alphanumeric()).next();
            let rest = directive[word.map_or(0, str::len)..].trim_start();
            match word {
                Some("define") => self.define(rest),
                Some("undef") => {
                    self.macros.remove(rest.trim());
                }
                Some("include") => {
                    if let Some(path) = super::resolve(file, rest, dirs) {
                        tokens.extend(self.read(&path, dirs));
                    }
                }
                _ => {}
            }
        }
        tokens
    }

    fn define(&mut self, def: &str) {
        let name_len = def
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(def.len());
        let (name, rest) = def.split_at(name_len);
        let (params, body) = match rest.strip_prefix('(') {
            Some(rest) => {
                let (params, body) = rest
                    .split_once(')')
                    .expect("a macro's parameter list closes");
                let params = params.split(',').map(|p| p.trim().to_owned());
                (Some(params.filter(|p| !p.is_empty()).collect()), body)
            }
            None => (None, rest),
        };
        let body = tokenize(body);
        self.macros.insert(name.to_owned(), Macro { params, body });
    }

    /// `input` with every macro expanded; each instantiation, constant and declaration recorded.
    fn expand(&mut self, mut input: VecDeque<String>) -> Vec<String> {
        let mut out = Vec::new();
        while let Some(tok) = input.pop_front() {
            self.expansions += 1;
            assert!(
                self.expansions < 50_000_000,
                "a shader's macros do not terminate"
            );
            let call = input.front().is_some_and(|t| t == "(");
            match tok.as_str() {
                "SCRATCHY_DECLARE" if call => {
                    // A clause may be an object-like macro naming clauses: its clauses, in place.
                    let mut args = Vec::new();
                    for arg in take_args(&mut input) {
                        match &arg[..] {
                            [m] if self.macros.get(m).is_some_and(|x| x.params.is_none()) => {
                                let body = self.expand(VecDeque::from(arg.clone()));
                                let mut wrapped: VecDeque<String> =
                                    std::iter::once("(".to_owned()).chain(body).chain([")".to_owned()]).collect();
                                args.extend(take_args(&mut wrapped));
                            }
                            _ => args.push(arg),
                        }
                    }
                    self.declared.push(args);
                    continue;
                }
                "SCRATCHY_KERNEL" if call => {
                    let mut args = take_args(&mut input).into_iter();
                    let sym = self.expand(args.next().unwrap_or_default().into()).concat();
                    let function = self.expand(args.next().unwrap_or_default().into());
                    let function = function.first().cloned().unwrap_or_default();
                    self.instances.push((sym, function));
                    continue;
                }
                "SCRATCHY_CONSTANT" | "SCRATCHY_CONSTANT_OPTIONAL" if call => {
                    let args: Vec<String> = (take_args(&mut input).into_iter())
                        .map(|a| self.expand(a.into()).concat())
                        .collect();
                    let [ty, name, slot] = &args[..] else {
                        panic!("{tok}{args:?}: three arguments")
                    };
                    let (rust, ctor) = match ty.as_str() {
                        "uint" => ("u32", "uint"),
                        "int" => ("i32", "int"),
                        "float" => ("f32", "float"),
                        "bool" => ("bool", "boolean"),
                        t => panic!("{name}: a constant of type `{t}`"),
                    };
                    let k = Constant {
                        slot: slot.parse().unwrap_or_else(|_| panic!("{name}: slot `{slot}`")),
                        optional: tok == "SCRATCHY_CONSTANT_OPTIONAL",
                        rust,
                        ctor,
                    };
                    if let Some(old) = self.constants.insert(name.clone(), k.clone()) {
                        assert_eq!(old, k, "`{name}` is declared twice, differently");
                    }
                    continue;
                }
                _ => {}
            }
            let body = match self.macros.get(&tok) {
                Some(Macro { params: None, body }) => body.clone(),
                Some(Macro {
                    params: Some(params),
                    body,
                }) if call => {
                    let (params, body) = (params.clone(), body.clone());
                    let args = take_args(&mut input);
                    self.substitute(&params, &body, args)
                }
                _ => {
                    out.push(tok);
                    continue;
                }
            };
            for t in body.into_iter().rev() {
                input.push_front(t);
            }
        }
        out
    }

    /// A function-like macro's body with `args` for its `params`: an argument beside `##` as
    /// written, any other expanded first; then each `##` pasted.
    fn substitute(
        &mut self,
        params: &[String],
        body: &[String],
        mut args: Vec<Vec<String>>,
    ) -> Vec<String> {
        if params.last().is_some_and(|p| p == "...") && args.len() >= params.len() {
            let rest = args.split_off(params.len() - 1);
            args.push(rest.join(&",".to_owned()));
        }
        let arg = |t: &str| {
            let at = params
                .iter()
                .position(|p| p == t || (p == "..." && t == "__VA_ARGS__"));
            at.map(|i| args.get(i).cloned().unwrap_or_default())
        };
        let mut out: Vec<String> = Vec::new();
        let mut paste = false;
        for (i, tok) in body.iter().enumerate() {
            if tok == "##" {
                paste = true;
                continue;
            }
            let beside_paste = paste || body.get(i + 1).is_some_and(|t| t == "##");
            let mut toks = match arg(tok) {
                Some(raw) if beside_paste => raw,
                Some(raw) => self.expand(raw.into()),
                None => vec![tok.clone()],
            }
            .into_iter();
            if std::mem::take(&mut paste)
                && let (Some(last), Some(first)) = (out.last_mut(), toks.next())
            {
                last.push_str(&first);
            }
            out.extend(toks);
        }
        out
    }
}

/// The plain kernels `tokens` define — `kernel void <name>(`, `[[kernel…]] void <name>(` — a
/// template's apart.
fn plain_kernels(tokens: &[String]) -> impl Iterator<Item = String> + '_ {
    let t = |i: usize| tokens.get(i).map_or("", String::as_str);
    (0..tokens.len())
        .filter(move |&i| t(i) == "kernel")
        .filter_map(move |i| {
            let attribute = i >= 2 && (t(i - 2), t(i - 1)) == ("[", "[");
            let mut j = i + 1;
            while attribute && j < tokens.len() && (t(j), t(j + 1)) != ("]", "]") {
                j += 1;
            }
            j += if attribute { 2 } else { 0 };
            let template = i
                .checked_sub(if attribute { 3 } else { 1 })
                .is_some_and(|b| t(b) == ">");
            (!template && t(j) == "void" && t(j + 2) == "(").then(|| t(j + 1).to_owned())
        })
}

/// The parenthesized arguments `input` starts with, split at their top-level commas.
fn take_args(input: &mut VecDeque<String>) -> Vec<Vec<String>> {
    input.pop_front();
    let (mut args, mut depth) = (vec![Vec::new()], 0);
    while let Some(tok) = input.pop_front() {
        match tok.as_str() {
            ")" if depth == 0 => return args,
            "," if depth == 0 => args.push(Vec::new()),
            _ => {
                depth += usize::from(tok == "(");
                depth -= usize::from(tok == ")");
                args.last_mut().unwrap().push(tok);
            }
        }
    }
    panic!("a macro call's arguments do not close")
}

/// `src` with its `//` and `/* */` comments blanked (not inside a string or character literal).
fn strip_comments(src: &str) -> String {
    let (mut out, mut chars) = (String::with_capacity(src.len()), src.chars().peekable());
    while let Some(c) = chars.next() {
        match (c, chars.peek()) {
            ('/', Some('/')) => {
                chars.by_ref().find(|&c| c == '\n');
                out.push('\n');
            }
            ('/', Some('*')) => {
                chars.next();
                let mut prev = ' ';
                for c in chars.by_ref() {
                    if c == '\n' {
                        out.push('\n');
                    }
                    if (prev, c) == ('*', '/') {
                        break;
                    }
                    prev = c;
                }
                out.push(' ');
            }
            ('"' | '\'', _) => {
                out.push(c);
                while let Some(d) = chars.next_if(|&d| d != '\n') {
                    out.push(d);
                    if d == '\\' {
                        out.extend(chars.next());
                    } else if d == c {
                        break;
                    }
                }
            }
            _ => out.push(c),
        }
    }
    out
}

/// `line`'s preprocessing tokens: words (identifiers and numbers), `##`, string literals and single
/// punctuation.
fn tokenize(line: &str) -> Vec<String> {
    let (mut out, mut chars) = (Vec::new(), line.char_indices().peekable());
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    while let Some((i, c)) = chars.next() {
        let mut end = i + c.len_utf8();
        match c {
            _ if c.is_whitespace() => continue,
            _ if word(c) => {
                while let Some(&(j, d)) = chars.peek().filter(|(_, d)| word(*d)) {
                    end = j + d.len_utf8();
                    chars.next();
                }
            }
            '#' if chars.next_if(|&(_, d)| d == '#').is_some() => end += 1,
            '"' => {
                while let Some((j, d)) = chars.next() {
                    end = j + d.len_utf8();
                    if d == '\\' {
                        chars.next();
                    } else if d == '"' {
                        break;
                    }
                }
            }
            _ => {}
        }
        out.push(line[i..end].to_owned());
    }
    out
}
