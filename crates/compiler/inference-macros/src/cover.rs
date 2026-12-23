// SPDX-License-Identifier: Apache-2.0
//! The cover: which kernels claim a forward's ops.
//!
//! The forward's AST is matched against the `kernel!` claims. Which kernels claim a use is a
//! const of the instantiation (their `requires`), so what is settled here is every way the
//! claims cover the ops, and what the forward's [`Objective`] costs each. An instantiation
//! runs the cover of the least cost whose uses each have a kernel that claims them
//! (`selection.rs`, a const fn beside the region): rustc evaluates it. Two such covers of the least cost fail the build there,
//! and so does an instantiation none is claimed at. An op no kernel claims at all is a build
//! error here.
//!
//! - **Alternatives.** Kernels that state one claim are one pattern here, and one use where
//!   it matches: which of them runs is their `requires`. Two claims of the same ops (one
//!   keeping a value its own that the other writes) are two covers.
//! - **A value inside a claim** (a nested op's) is the kernel's own: it lies nowhere, and every
//!   op that reads it is covered by a use that computes it too. So an op may be nested by each
//!   of the uses that read its value, and by those alone. A claim that writes one nested op
//!   twice reads its value twice. A value a claim's statement writes is one the forward may
//!   read.
//! - **A choice** is a set of ops no use reaches out of, with every way the uses cover each of
//!   its ops: once, or nested by several. The choices of a block are independent.
//! - **A loop** runs its body once a layer, so a claim may reach from the end of one iteration
//!   into the start of the next (an add and the next layer's norm). The body is cut after its
//!   first `head` statements: the head of layer 0 runs before the loop, each iteration runs the
//!   rest and the next layer's head, and the last runs the rest and what follows the loop. The
//!   first iteration is covered as the others are and emitted apart from them (`forward`). A
//!   cut keeps whole the uses it does not split, so which cut an instantiation runs is its
//!   own too: the one whose iteration costs least, and of those of one cover the shortest.
//!   The cuts settled here are those with a cover no shorter cut has.

use std::collections::HashMap;

use scratchy_forward_compiler_frontend::ast::{Ast, BoundExpr, Expr, Stmt};
use syn::Result;

use crate::kernel::{Arg, Op, Statement};

/// One claim, and the kernels that state it.
pub(crate) struct Pattern {
    pub kernels: Vec<String>,
    pub claim: Vec<Statement>,
}

/// The inventory's claims: each claim once, with the kernels that state it. Two claims are one
/// where they differ only in the names they give their values.
pub(crate) fn patterns(inventory: &[crate::kernel::Decl]) -> Vec<Pattern> {
    /// A claim with its values named by where they first appear.
    fn spelled(claim: &[Statement]) -> String {
        fn name(of: &syn::Ident, seen: &mut Vec<String>) -> String {
            let of = of.to_string();
            let at = seen.iter().position(|s| *s == of).unwrap_or_else(|| {
                seen.push(of);
                seen.len() - 1
            });
            format!("v{at}")
        }
        fn op(op: &Op, seen: &mut Vec<String>) -> String {
            let mut arg = |a: &Arg| match a {
                Arg::Named(of) => name(of, seen),
                Arg::Nested(inner) => op_(inner, seen),
            };
            let mut all: Vec<String> = op.args.iter().map(&mut arg).collect();
            all.extend(
                op.kwargs
                    .iter()
                    .map(|(key, a)| format!("{key} = {}", arg(a))),
            );
            format!("{}({})", op.name, all.join(", "))
        }
        fn op_(inner: &Op, seen: &mut Vec<String>) -> String {
            op(inner, seen)
        }
        let mut seen = Vec::new();
        let statements: Vec<String> = (claim.iter())
            .map(|s| {
                let call = op(&s.op, &mut seen);
                format!("{} = {call}", name(&s.writes, &mut seen))
            })
            .collect();
        statements.join("; ")
    }
    let mut out: Vec<(String, Pattern)> = Vec::new();
    for decl in inventory {
        let claim = spelled(&decl.claim);
        match out.iter_mut().find(|(seen, _)| *seen == claim) {
            Some((_, pattern)) => pattern.kernels.push(decl.name.to_string()),
            None => out.push((
                claim,
                Pattern {
                    kernels: vec![decl.name.to_string()],
                    claim: decl.claim.clone(),
                },
            )),
        }
    }
    out.into_iter().map(|(_, pattern)| pattern).collect()
}

/// What a forward's cover is chosen by. A use costs what the objective says, a cover costs the
/// sum of its uses, and the cover of least cost is taken. A forward names its objective: there
/// is no default.
pub(crate) trait Objective {
    /// What one use of a claim costs.
    fn cost(&self, pattern: &Pattern, used: &Use) -> u64;
}

/// The cover of the fewest kernels and, of those of as few, the one that writes the fewest
/// values: a use costs one kernel, whatever it claims, and then a value each statement of its
/// claim. A value a claim nests is one no kernel writes.
pub(crate) struct FewestKernelsThenValues;

impl FewestKernelsThenValues {
    /// What one kernel costs, over any count of values a block's cover writes.
    const KERNEL: u64 = 1 << 32;
}

impl Objective for FewestKernelsThenValues {
    fn cost(&self, pattern: &Pattern, _: &Use) -> u64 {
        Self::KERNEL + pattern.claim.len() as u64
    }
}

/// What an op reads.
#[derive(Clone, PartialEq, Debug)]
pub(crate) enum Src {
    /// The value the block's op at this place writes.
    Op(usize),
    /// A name no op of the block writes: a parameter, a weight, a config fact, or a value an
    /// earlier block wrote.
    Name(Name),
    /// A number written in the forward.
    Number(u64),
}

/// A dotted name, and the layer it is read at.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Name {
    pub path: Vec<String>,
    pub at: Option<Layer>,
}

/// Which iteration of a loop a statement runs in, where a block is built for one.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Iteration {
    /// The block's own.
    This,
    /// The one after: its `[layer]` is the layer after.
    Next,
}

/// Whether an op a claim matches is the claim's own statement or nested in one.
#[derive(Clone, Copy)]
enum Depth {
    Statement,
    Nested,
}

/// `[layer]`: the loop's variable, and which iteration's it is.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Layer {
    pub ivar: String,
    pub of: Iteration,
}

/// One op of a block.
#[derive(Clone, Debug)]
pub(crate) struct Node {
    pub op: String,
    pub args: Vec<Src>,
    pub kwargs: Vec<(String, Src)>,
    pub line: Option<u32>,
}

/// A run of ops that execute one after another.
#[derive(Default)]
pub(crate) struct Block {
    pub ops: Vec<Node>,
    /// Where each op is written: its statement's place in the block, and its place in the
    /// statement.
    written: Vec<(usize, usize)>,
    statements: usize,
    /// The name each op's value has where the block ends, for those that have one.
    named: HashMap<Name, usize>,
    /// The names it reads that it doesn't write.
    reads: Vec<Name>,
}

/// One kernel's use: the ops it covers and what its claim's names stand for.
#[derive(Clone, Debug)]
pub(crate) struct Use {
    pattern: usize,
    /// The ops it covers, ascending.
    pub ops: Vec<usize>,
    /// What each operand of the claim is.
    pub operands: Vec<(String, Src)>,
    /// The op whose value each statement of the claim writes.
    pub writes: Vec<(String, usize)>,
    /// The ops it covers that a nested op of the claim matches: their values are its own.
    inner: Vec<usize>,
}

impl Use {
    /// The claim it is a use of.
    pub(crate) fn pattern<'p>(&self, patterns: &'p [Pattern]) -> &'p Pattern {
        &patterns[self.pattern]
    }
}

/// Ops no use reaches out of, and every way the uses cover them.
pub(crate) struct Choice {
    /// Each cover: its uses, by their place among the block's, and what the forward's
    /// objective costs them. The least cost first.
    pub covers: Vec<(Vec<usize>, u64)>,
    /// Its ops, as a message names them.
    pub what: String,
}

/// A block and the uses that may cover it.
pub(crate) struct Covered {
    pub block: Block,
    /// Every use of some cover, in the order they run.
    pub uses: Vec<Use>,
    /// The block's choices: each op is of one.
    pub choices: Vec<Choice>,
}

/// Every way a forward is covered.
pub(crate) struct Cover {
    /// The loop, where the forward has one.
    pub looped: Option<Looped>,
    /// Each cut of the loop an instantiation may run, the shortest first: one, of no head,
    /// for a forward with no loop.
    pub cuts: Vec<Cut>,
}

pub(crate) struct Looped {
    pub ivar: String,
    /// The loop's bound, as the forward writes it.
    pub bound: String,
}

/// How many of a loop's first statements a cut runs ahead of it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Head(usize);

impl std::fmt::Display for Head {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

/// A forward cut after its loop's first `head` statements.
pub(crate) struct Cut {
    pub head: Head,
    /// What runs before the loop: the statements ahead of it and layer 0's head. All of a
    /// forward with no loop.
    pub before: Covered,
    /// One iteration but the last (the rest of this layer and the next layer's head), and the
    /// last with what follows the loop.
    pub around: Option<(Covered, Covered)>,
    /// Which use of the body, however it is cut, each use of an iteration is: a number across
    /// the forward's cuts.
    pub uncut: Vec<u32>,
}

impl Block {
    /// The op whose value each name has where the block ends.
    pub(crate) fn named(&self) -> impl Iterator<Item = (&Name, usize)> {
        self.named.iter().map(|(name, op)| (name, *op))
    }

    fn src(&mut self, e: &Expr, of: Iteration) -> Result<Src> {
        Ok(match e {
            Expr::Var(name) => self.name(vec![name.to_string()], None),
            Expr::Path(path) => self.name(path.iter().map(|s| s.to_string()).collect(), None),
            Expr::Index { target, index } => {
                let path = match target.as_ref() {
                    Expr::Var(name) => vec![name.to_string()],
                    Expr::Path(path) => path.iter().map(|s| s.to_string()).collect(),
                    _ => return Err(crate::said("an index is of a name")),
                };
                let at = Layer {
                    ivar: index.to_string(),
                    of,
                };
                self.name(path, Some(at))
            }
            Expr::Call { op, args, kwargs } => {
                let args = (args.iter())
                    .map(|a| self.src(a, of))
                    .collect::<Result<_>>()?;
                let kwargs = (kwargs.iter())
                    .map(|(k, a)| Ok((k.to_string(), self.src(a, of)?)))
                    .collect::<Result<_>>()?;
                self.push(op.to_string(), args, kwargs)
            }
            Expr::Mul { lhs, rhs } => {
                let args = vec![self.src(lhs, of)?, self.src(rhs, of)?];
                self.push("mul".to_string(), args, Vec::new())
            }
            Expr::Add { lhs, rhs } => {
                let args = vec![self.src(lhs, of)?, self.src(rhs, of)?];
                self.push("add".to_string(), args, Vec::new())
            }
            Expr::ScalarLit(number) => Src::Number(number.to_bits()),
            Expr::SqrtBound { .. }
            | Expr::ConfigScalar { .. }
            | Expr::Reshape { .. }
            | Expr::Split { .. } => {
                return Err(crate::said("this form has no cover yet"));
            }
        })
    }

    fn name(&mut self, path: Vec<String>, at: Option<Layer>) -> Src {
        let name = Name { path, at };
        match self.named.get(&name) {
            Some(op) => Src::Op(*op),
            None => {
                if !self.reads.contains(&name) {
                    self.reads.push(name.clone());
                }
                Src::Name(name)
            }
        }
    }

    fn push(&mut self, op: String, args: Vec<Src>, kwargs: Vec<(String, Src)>) -> Src {
        self.ops.push(Node {
            op,
            args,
            kwargs,
            line: None,
        });
        Src::Op(self.ops.len() - 1)
    }

    /// One statement, of the iteration `of`.
    fn statement(&mut self, statement: &Stmt, of: Iteration) -> Result<()> {
        let (name, value, line) = match statement {
            Stmt::Assign {
                target,
                value,
                line,
            } => (
                Name {
                    path: vec![target.to_string()],
                    at: None,
                },
                value,
                line,
            ),
            Stmt::AssignIndex {
                target,
                index,
                value,
                line,
            } => (
                Name {
                    path: vec![target.to_string()],
                    at: Some(Layer {
                        ivar: index.to_string(),
                        of,
                    }),
                },
                value,
                line,
            ),
            Stmt::AssignTuple { .. } | Stmt::If { .. } | Stmt::For { .. } => {
                return Err(crate::said("this statement has no cover yet"));
            }
        };
        let first = self.ops.len();
        match self.src(value, of)? {
            Src::Op(op) => {
                for node in &mut self.ops[first..] {
                    node.line = *line;
                }
                let statement = self.statements;
                (self.written).extend((0..self.ops.len() - first).map(|place| (statement, place)));
                self.statements += 1;
                self.named.insert(name, op);
                Ok(())
            }
            _ => Err(crate::said(format!(
                "`{}` names another value: a statement is an op",
                name.path.join(".")
            ))),
        }
    }

    /// Whether anything past the block reads op `at`'s value: it has a name a later block reads
    /// or the forward returns, or it is a layer's state.
    fn kept(&self, at: usize, live: &[Name]) -> bool {
        (self.named.iter())
            .any(|(name, op)| *op == at && (name.at.is_some() || live.contains(name)))
    }
}

/// A claim matched at some ops of a block.
struct Match<'a> {
    block: &'a Block,
    live: &'a [Name],
    ops: Vec<usize>,
    operands: Vec<(String, Src)>,
    writes: Vec<(String, usize)>,
    /// The ops matched by a nested op: their values are the kernel's own.
    inner: Vec<usize>,
}

impl Match<'_> {
    fn op(&mut self, pattern: &Op, at: usize, depth: Depth) -> bool {
        let node = &self.block.ops[at];
        let same = pattern.name == node.op
            && node.args.len() == pattern.args.len()
            && node.kwargs.len() == pattern.kwargs.len()
            && (node.kwargs.iter().zip(&pattern.kwargs)).all(|((a, _), (b, _))| *b == a);
        if !same {
            return false;
        }
        match (self.ops.contains(&at), depth) {
            // A nested op the claim writes again: the same value, read again.
            (true, Depth::Nested) if self.inner.contains(&at) => {}
            (true, _) => return false,
            (false, Depth::Statement) => self.ops.push(at),
            (false, Depth::Nested) => {
                self.ops.push(at);
                self.inner.push(at);
            }
        }
        let args = node.args.iter().zip(&pattern.args);
        let kwargs = (node.kwargs.iter())
            .zip(&pattern.kwargs)
            .map(|((_, s), (_, a))| (s, a));
        args.chain(kwargs).all(|(src, arg)| self.arg(arg, src))
    }

    fn arg(&mut self, arg: &Arg, src: &Src) -> bool {
        match (arg, src) {
            (Arg::Nested(inner), Src::Op(at)) => self.op(inner, *at, Depth::Nested),
            (Arg::Nested(_), _) => false,
            (Arg::Named(name), src) => {
                let name = name.to_string();
                if let Some((_, written)) = self.writes.iter().find(|(w, _)| *w == name) {
                    return *src == Src::Op(*written);
                }
                match self.operands.iter().find(|(o, _)| *o == name) {
                    Some((_, bound)) => bound == src,
                    None => {
                        self.operands.push((name, src.clone()));
                        true
                    }
                }
            }
        }
    }

    /// Whether the match is one a kernel can run: nothing past the block reads a value that is
    /// the kernel's own, no operand is an op it covers, and no op outside it lies between two
    /// of its ops. Which ops of the block may read a value of its own is the cover's to hold
    /// ([`covers`]).
    fn sound(&self) -> bool {
        let covered = |at: &usize| self.ops.contains(at);
        let own = (self.inner.iter()).all(|inner| !self.block.kept(*inner, self.live));
        let apart =
            (self.operands.iter()).all(|(_, src)| !matches!(src, Src::Op(at) if covered(at)));
        // An op outside the match that reads one of its values, however far downstream.
        let mut after = vec![false; self.block.ops.len()];
        let mut between = false;
        for (at, node) in self.block.ops.iter().enumerate() {
            let fed = (node.args.iter().chain(node.kwargs.iter().map(|(_, s)| s)))
                .any(|s| matches!(s, Src::Op(from) if after[*from] || covered(from)));
            match covered(&at) {
                true => {
                    between |= (node.args.iter().chain(node.kwargs.iter().map(|(_, s)| s)))
                        .any(|s| matches!(s, Src::Op(from) if after[*from]))
                }
                false => after[at] = fed,
            }
        }
        own && apart && !between
    }
}

/// Every way `pattern` matches in `block`. A claim's statements are in the forward's order: each
/// matches an op after the one the statement before it matched, so a claim of ops that read
/// the same operand matches a set of them once, not once an order.
fn matches(block: &Block, live: &[Name], at: usize, pattern: &Pattern) -> Vec<Use> {
    fn rest<'a>(found: Match<'a>, claim: &[Statement], out: &mut Vec<Match<'a>>) {
        let Some((statement, later)) = claim.split_first() else {
            out.push(found);
            return;
        };
        let after = found.writes.last().map_or(0, |(_, before)| before + 1);
        for root in after..found.block.ops.len() {
            let mut next = Match {
                block: found.block,
                live: found.live,
                ops: found.ops.clone(),
                operands: found.operands.clone(),
                writes: found.writes.clone(),
                inner: found.inner.clone(),
            };
            if next.op(&statement.op, root, Depth::Statement) {
                next.writes.push((statement.writes.to_string(), root));
                rest(next, later, out);
            }
        }
    }
    let empty = Match {
        block,
        live,
        ops: Vec::new(),
        operands: Vec::new(),
        writes: Vec::new(),
        inner: Vec::new(),
    };
    let mut found = Vec::new();
    rest(empty, &pattern.claim, &mut found);
    (found.into_iter())
        .filter(Match::sound)
        .map(|m| {
            let mut ops = m.ops;
            ops.sort_unstable();
            Use {
                pattern: at,
                ops,
                operands: m.operands,
                writes: m.writes,
                inner: m.inner,
            }
        })
        .collect()
}

fn at_line(node: &Node) -> String {
    match node.line {
        Some(line) => format!(" (line {line})"),
        None => String::new(),
    }
}

/// The most covers a choice may have: more is a build error, not a longer build.
const MOST_COVERS: usize = 64;

/// Every way the uses `within` cover `ops`, each as the uses it is of. A cover has each op in
/// one use, or nested by several; and each value that is a use's own is read only by ops of
/// uses that nest it too.
fn covers(
    block: &Block,
    uses: &[(Use, u64)],
    within: &[usize],
    ops: &[usize],
) -> Result<Vec<Vec<usize>>> {
    fn reads(node: &Node, at: usize) -> bool {
        (node.args.iter().chain(node.kwargs.iter().map(|(_, s)| s))).any(|s| *s == Src::Op(at))
    }
    struct Search<'a> {
        block: &'a Block,
        uses: &'a [(Use, u64)],
        within: &'a [usize],
        ops: &'a [usize],
        chosen: Vec<usize>,
        found: Vec<Vec<usize>>,
    }
    impl Search<'_> {
        /// Whether each value of a chosen use's own is read by the ops of uses that nest it.
        fn whole(&self) -> bool {
            let of = |at: usize| &self.uses[at].0;
            self.chosen.iter().all(|used| {
                of(*used).inner.iter().all(|own| {
                    let mut readers = (self.block.ops.iter().enumerate())
                        .filter(|(_, node)| reads(node, *own))
                        .map(|(reader, _)| reader);
                    readers.all(|reader| {
                        let mut by = (self.chosen.iter())
                            .filter(|other| of(**other).ops.contains(&reader))
                            .peekable();
                        by.peek().is_some() && by.all(|other| of(*other).ops.contains(own))
                    })
                })
            })
        }

        fn rest(&mut self) -> Result<()> {
            let covered = |op: &usize| {
                self.chosen
                    .iter()
                    .any(|at| self.uses[*at].0.ops.contains(op))
            };
            let Some(first) = self.ops.iter().copied().find(|op| !covered(op)) else {
                let mut cover = self.chosen.clone();
                cover.sort_unstable();
                if self.whole() && !self.found.contains(&cover) {
                    if self.found.len() == MOST_COVERS {
                        let node = &self.block.ops[self.ops[0]];
                        return Err(crate::said(format!(
                            "the kernels' claims cover `{}`{} and the ops with it more than \
                             {MOST_COVERS} ways",
                            node.op,
                            at_line(node)
                        )));
                    }
                    self.found.push(cover);
                }
                return Ok(());
            };
            for at in self.within {
                let candidate = &self.uses[*at].0;
                // An op two uses cover is nested by both.
                let beside = candidate.ops.iter().all(|op| {
                    self.chosen.iter().all(|other| {
                        let other = &self.uses[*other].0;
                        !other.ops.contains(op)
                            || (other.inner.contains(op) && candidate.inner.contains(op))
                    })
                });
                if candidate.ops.contains(&first) && beside {
                    self.chosen.push(*at);
                    self.rest()?;
                    self.chosen.pop();
                }
            }
            Ok(())
        }
    }
    let mut search = Search {
        block,
        uses,
        within,
        ops,
        chosen: Vec::new(),
        found: Vec::new(),
    };
    search.rest()?;
    Ok(search.found)
}

/// The uses that may cover `block`, in the order they run, and its choices.
fn cover(
    block: Block,
    live: &[Name],
    patterns: &[Pattern],
    objective: &impl Objective,
) -> Result<Covered> {
    let uses: Vec<(Use, u64)> = (patterns.iter().enumerate())
        .flat_map(|(at, pattern)| matches(&block, live, at, pattern))
        .map(|used| {
            let cost = objective.cost(&patterns[used.pattern], &used);
            (used, cost)
        })
        .collect();
    for (at, node) in block.ops.iter().enumerate() {
        if !uses.iter().any(|(u, _)| u.ops.contains(&at)) {
            return Err(crate::said(format!(
                "no kernel claims `{}`{}",
                node.op,
                at_line(node)
            )));
        }
    }
    // The ops of one choice: those a use covers together, and so on.
    let mut choice_of: Vec<usize> = (0..block.ops.len()).collect();
    for (used, _) in &uses {
        let joined: Vec<usize> = used.ops.iter().map(|op| choice_of[*op]).collect();
        let first = joined.iter().copied().min().unwrap_or(0);
        for of in &mut choice_of {
            if joined.contains(of) {
                *of = first;
            }
        }
    }
    let mut found: Vec<(Vec<Vec<usize>>, String)> = Vec::new();
    for first in 0..block.ops.len() {
        if choice_of[first] != first {
            continue;
        }
        let ops: Vec<usize> = (0..block.ops.len())
            .filter(|op| choice_of[*op] == first)
            .collect();
        let within: Vec<usize> = (0..uses.len())
            .filter(|at| choice_of[uses[*at].0.ops[0]] == first)
            .collect();
        let (from, to) = (&block.ops[first], &block.ops[ops[ops.len() - 1]]);
        let what = match ops.len() {
            1 => format!("`{}`{}", from.op, at_line(from)),
            _ => format!(
                "`{}`{} to `{}`{}",
                from.op,
                at_line(from),
                to.op,
                at_line(to)
            ),
        };
        let covers = covers(&block, &uses, &within, &ops)?;
        if covers.is_empty() {
            return Err(crate::said(format!(
                "the kernels' claims overlap: no choice of them covers {what}"
            )));
        }
        found.push((covers, what));
    }
    // In the order they run: a use after every use whose value it reads, else as the forward
    // writes them. A use of no cover is none of the block's.
    let reads = |u: &Use, of: &Use| {
        u.ops.iter().any(|at| {
            let node = &block.ops[*at];
            (node.args.iter().chain(node.kwargs.iter().map(|(_, s)| s))).any(|s| {
                matches!(s, Src::Op(from)
                    if of.writes.iter().any(|(_, written)| written == from)
                        && !u.ops.contains(from))
            })
        })
    };
    let mut left: Vec<usize> = (0..uses.len())
        .filter(|at| {
            found
                .iter()
                .any(|(covers, _)| covers.iter().any(|c| c.contains(at)))
        })
        .collect();
    left.sort_by_key(|at| uses[*at].0.ops[0]);
    let mut order: Vec<usize> = Vec::new();
    while !left.is_empty() {
        let ready = (0..left.len())
            .find(|at| {
                (left.iter().enumerate())
                    .all(|(o, other)| o == *at || !reads(&uses[left[*at]].0, &uses[*other].0))
            })
            .expect("a sound match has no op outside it between two of its ops");
        order.push(left.remove(ready));
    }
    let place = |at: &usize| order.iter().position(|kept| kept == at).unwrap_or(0);
    let choices = (found.into_iter())
        .map(|(covers, what)| {
            let mut covers: Vec<(Vec<usize>, u64)> = (covers.iter())
                .map(|cover| {
                    let mut placed: Vec<usize> = cover.iter().map(place).collect();
                    placed.sort_unstable();
                    (placed, cover.iter().map(|at| uses[*at].1).sum())
                })
                .collect();
            covers.sort_by(|a, b| (a.1, &a.0).cmp(&(b.1, &b.0)));
            Choice { covers, what }
        })
        .collect();
    Ok(Covered {
        uses: order.iter().map(|at| uses[*at].0.clone()).collect(),
        block,
        choices,
    })
}

fn block(statements: &[(&Stmt, Iteration)]) -> Result<Block> {
    let mut block = Block::default();
    for (statement, of) in statements {
        block.statement(statement, *of)?;
    }
    Ok(block)
}

fn now(statements: &[Stmt]) -> Vec<(&Stmt, Iteration)> {
    statements.iter().map(|s| (s, Iteration::This)).collect()
}

fn next(statements: &[Stmt]) -> Vec<(&Stmt, Iteration)> {
    statements.iter().map(|s| (s, Iteration::Next)).collect()
}

/// A use however the loop is cut: its claim and the ops it covers, an op as its statement of
/// the body and its place in it.
type Uncut = (usize, Vec<(usize, usize)>);

impl Covered {
    /// Its uses however the loop is cut, in their order. `head` is the cut the block was built
    /// at, of a body of `body` statements.
    fn uncut(&self, head: usize, body: usize) -> Vec<Uncut> {
        (self.uses.iter())
            .map(|used| {
                let mut ops: Vec<_> = (used.ops.iter())
                    .map(|op| {
                        let (statement, place) = self.block.written[*op];
                        ((head + statement) % body, place)
                    })
                    .collect();
                ops.sort_unstable();
                (used.pattern, ops)
            })
            .collect()
    }
}

/// Whether a cover of `each`, a cut's iteration, is one no cut of `shorter` has: it has, for
/// each of them, a use that cut splits.
fn new_cover(each: &Covered, uses: &[Uncut], shorter: &[&[Uncut]]) -> bool {
    // The cuts a cover of each choice has a use the cut splits, a bit a cut.
    let escapes = |cover: &[usize]| {
        (shorter.iter().enumerate())
            .filter(|(_, of)| cover.iter().any(|at| !of.contains(&uses[*at])))
            .fold(0u128, |all, (cut, _)| all | 1 << cut)
    };
    let all = (0..shorter.len()).fold(0u128, |all, cut| all | 1 << cut);
    let mut reached = vec![0u128];
    for choice in &each.choices {
        let mut next: Vec<u128> = Vec::new();
        for (cover, _) in &choice.covers {
            let escaped = escapes(cover);
            for so_far in &reached {
                if !next.contains(&(so_far | escaped)) {
                    next.push(so_far | escaped);
                }
            }
        }
        reached = next;
    }
    reached.contains(&all)
}

/// Every way `patterns` cover `ast`, and what `objective` costs each.
pub(crate) fn choose(ast: &Ast, patterns: &[Pattern], objective: &impl Objective) -> Result<Cover> {
    let returns: Vec<Name> = (ast.returns.iter())
        .map(|name| Name {
            path: vec![name.to_string()],
            at: None,
        })
        .collect();
    let mut loops = (ast.statements.iter().enumerate()).filter_map(|(at, s)| match s {
        Stmt::For {
            ivar, end, body, ..
        } => Some((at, ivar, end, body)),
        _ => None,
    });
    let Some((at, ivar, end, body)) = loops.next() else {
        return Ok(Cover {
            looped: None,
            cuts: vec![Cut {
                head: Head(0),
                before: cover(block(&now(&ast.statements))?, &returns, patterns, objective)?,
                around: None,
                uncut: Vec::new(),
            }],
        });
    };
    if loops.next().is_some() {
        return Err(crate::said("a forward of several loops has no cover yet"));
    }
    if body.len() > 128 {
        return Err(crate::said(
            "a loop of more than 128 statements has no cover yet",
        ));
    }
    let (ahead, behind) = (&ast.statements[..at], &ast.statements[at + 1..]);

    // The three blocks of a cut after the body's first `head` statements.
    let cut = |head: usize| -> Result<[Block; 3]> {
        let before = [now(ahead), now(&body[..head])].concat();
        let each = [now(&body[head..]), next(&body[..head])].concat();
        let last = [now(&body[head..]), now(behind)].concat();
        Ok([block(&before)?, block(&each)?, block(&last)?])
    };
    // What a later block may read of an earlier one's values: the names any block reads that
    // it doesn't write, and what the forward returns.
    let live = |blocks: &[Block; 3]| -> Vec<Name> {
        (blocks.iter().flat_map(|b| b.reads.iter().cloned()))
            .chain(returns.iter().cloned())
            .collect()
    };
    // Each cut whose iteration is covered, with its uses however the loop is cut.
    let mut covered: Vec<(usize, Covered, Vec<Uncut>)> = Vec::new();
    let mut refused = None;
    for head in 0..body.len() {
        let blocks = cut(head)?;
        let live = live(&blocks);
        let [_, each, _] = blocks;
        match cover(each, &live, patterns, objective) {
            Ok(each) => {
                let uses = each.uncut(head, body.len());
                covered.push((head, each, uses));
            }
            Err(e) => refused = refused.or(Some(e)),
        }
    }
    if covered.is_empty() {
        return Err(refused.unwrap_or_else(|| crate::said("a loop's body is empty")));
    }
    // A cut is one an instantiation may run where it has a cover no shorter cut has.
    let mut kept: Vec<usize> = Vec::new();
    for (at, (_, each, uses)) in covered.iter().enumerate() {
        let shorter: Vec<&[Uncut]> = (covered[..at].iter())
            .map(|(_, _, uses)| uses.as_slice())
            .collect();
        if new_cover(each, uses, &shorter) {
            kept.push(at);
        }
    }
    // The uses of the kept cuts' iterations, numbered across them.
    let mut numbered: Vec<Uncut> = Vec::new();
    let mut cuts = Vec::new();
    for at in kept {
        let (head, _, uses) = &covered[at];
        let uncut = (uses.iter())
            .map(|used| {
                let at = numbered
                    .iter()
                    .position(|seen| seen == used)
                    .unwrap_or_else(|| {
                        numbered.push(used.clone());
                        numbered.len() - 1
                    });
                u32::try_from(at).unwrap_or(u32::MAX)
            })
            .collect();
        let blocks = cut(*head)?;
        let live = live(&blocks);
        let [before, each, last] = blocks;
        cuts.push(Cut {
            head: Head(*head),
            before: cover(before, &live, patterns, objective)?,
            around: Some((
                cover(each, &live, patterns, objective)?,
                cover(last, &live, patterns, objective)?,
            )),
            uncut,
        });
    }
    if numbered.len() > 128 {
        return Err(crate::said(format!(
            "the loop over `{ivar}` has {} uses across its cuts: at most 128 are compared",
            numbered.len()
        )));
    }
    let bound = match end {
        BoundExpr::Ident(name) => name.to_string(),
        BoundExpr::Lit(count) => count.to_string(),
    };
    Ok(Cover {
        looped: Some(Looped {
            ivar: ivar.to_string(),
            bound,
        }),
        cuts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use scratchy_forward_compiler_frontend::parse_python::parse_python_file;
    use syn::parse::Parser;

    fn pattern(kernel: &str, claim: &str) -> Pattern {
        Pattern {
            kernels: vec![kernel.to_string()],
            claim: crate::kernel::parse_claim
                .parse_str(claim)
                .expect("a claim"),
        }
    }

    /// `dsl/llama.py`, as the models crate carries it.
    fn llama() -> Ast {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/arch/dsl/llama.py"
        );
        let text = std::fs::read_to_string(path).expect("llama.py");
        parse_python_file(&text).expect("llama.py parses").ast
    }

    /// The claims of the kernels declared so far, and one op each for those not yet declared.
    fn claims() -> Vec<Pattern> {
        vec![
            pattern("embed", "y = embed(ids, table)"),
            pattern("rmsnorm", "y = rmsnorm(x, w, eps = eps)"),
            pattern("add_rmsnorm", "r = add(a, b); y = rmsnorm(r, w, eps = eps)"),
            pattern("gemm", "y = gemm(x, w)"),
            pattern("gate_up", "y = mul(silu(gemm(x, gate)), gemm(x, up))"),
            pattern("silu_mul", "y = mul(silu(gate), up)"),
            pattern("residual_add", "y = add(delta, residual)"),
            pattern("rope_table", "y = rope_table(theta, dim, scaling)"),
            pattern("rope", "y = rope(x, positions, table)"),
            pattern("append", "y = append(state, k, v, slots)"),
            pattern("attention", "y = attention(q, state, blocks)"),
        ]
    }

    include!("selection.rs");
    include!("iteration.rs");
    include!("cut.rs");

    /// The words of a set of a block's uses here: a bit a use, 64 a word.
    const WORDS: usize = 4;

    /// A block's tables as its region has them, and what an instantiation takes of them
    /// where the kernels `claims` holds of claim their uses: the uses it runs (a bit a use),
    /// the choices none of whose covers is claimed, those two of whose claimed covers cost
    /// the least, and what it costs.
    fn chosen(
        covered: &Covered,
        patterns: &[Pattern],
        claims: &dyn Fn(&str) -> bool,
    ) -> ([u64; WORDS], u128, u128, u64) {
        assert!(
            covered.uses.len() <= 64 * WORDS,
            "a block's uses fit the set"
        );
        let bits = |uses: &mut dyn Iterator<Item = usize>| {
            uses.fold([0u64; WORDS], |mut all, at| {
                all[at / 64] |= 1 << (at % 64);
                all
            })
        };
        let choices: Vec<(u32, [u64; WORDS], u64)> = (covered.choices.iter().enumerate())
            .flat_map(|(choice, of)| {
                (of.covers.iter()).map(move |(uses, cost)| {
                    (choice as u32, bits(&mut uses.iter().copied()), *cost)
                })
            })
            .collect();
        let claimed = (covered.uses.iter().enumerate())
            .filter(|(_, used)| claims(&patterns[used.pattern].kernels[0]))
            .map(|(at, _)| at);
        selected(
            &choices,
            &bits(&mut claimed.into_iter()),
            &[u64::MAX; WORDS],
        )
    }

    /// The kernels of the uses an instantiation runs of a block, in order, with the choices
    /// it has no cover of and those it has two of.
    fn taken(
        covered: &Covered,
        patterns: &[Pattern],
        claims: impl Fn(&str) -> bool,
    ) -> (Vec<String>, u128, u128) {
        let (uses, none, tied, _) = chosen(covered, patterns, &claims);
        let run = (covered.uses.iter().enumerate())
            .filter(|(at, _)| uses[at / 64] >> (at % 64) & 1 == 1)
            .map(|(_, used)| patterns[used.pattern].kernels[0].clone())
            .collect();
        (run, none, tied)
    }

    /// The kernels an instantiation runs where every kernel claims its uses.
    fn kernels(covered: &Covered, patterns: &[Pattern]) -> Vec<String> {
        let (run, none, tied) = taken(covered, patterns, |_| true);
        assert_eq!((none, tied), (0, 0), "{run:?}");
        run
    }

    /// The cut of its loop an instantiation runs where the kernels `claims` holds of claim
    /// their uses, and whether two cuts tie.
    fn cut_of<'c>(
        cover: &'c Cover,
        patterns: &[Pattern],
        claims: impl Fn(&str) -> bool,
    ) -> (&'c Cut, bool) {
        let cuts: Vec<(bool, u64, u128)> = (cover.cuts.iter())
            .map(|cut| {
                let (each, last) = cut.around.as_ref().expect("a loop");
                let claimed = [&cut.before, each, last]
                    .iter()
                    .all(|block| chosen(block, patterns, &claims).1 == 0);
                let (uses, _, _, cost) = chosen(each, patterns, &claims);
                (claimed, cost, iteration(&uses, 0, &cut.uncut))
            })
            .collect();
        let (at, tied) = cut(&cuts);
        (&cover.cuts[at], tied)
    }

    #[test]
    fn kernels_that_state_one_claim_are_one_pattern() {
        let declare = |name: &str, claim: &str| {
            format!(
                "kernel! {{ {name} in \"lib\", symbols: {{ elem(x) = bf16 => {name}_bf16 }}, \
                 claims: {{ {claim} }}, shape: {{ y = [rows(x), rows(x)] of elem(x) }}, \
                 const: {{}}, bind: {{ out = write y, input = read x }}, \
                 grid: [1, 1, 1] of [32, 1, 1] }}"
            )
        };
        let source = [
            declare("row", "y = gemm(x, w)"),
            declare("gated", "y = silu(gemm(x, w))"),
            declare("tile", "y = gemm(x, weight)"),
        ]
        .join("\n");
        let inventory = crate::kernel::declared(&source).expect("they parse");
        let kernels: Vec<Vec<String>> = patterns(&inventory)
            .into_iter()
            .map(|p| p.kernels)
            .collect();
        assert_eq!(kernels, [vec!["row", "tile"], vec!["gated"]]);
    }

    #[test]
    fn llama_is_cut_after_its_first_norm() {
        let patterns = claims();
        let cover = choose(&llama(), &patterns, &FewestKernelsThenValues).expect("a cover");
        let looped = cover.looped.as_ref().expect("llama loops over its layers");
        assert_eq!(
            (looped.ivar.as_str(), looped.bound.as_str()),
            ("layer", "num_hidden_layers")
        );
        // Two cuts have a cover no shorter one has: none, and after the norm, which keeps
        // whole the add at an iteration's end with the next layer's norm.
        let heads: Vec<usize> = cover.cuts.iter().map(|cut| cut.head.0).collect();
        assert_eq!(heads, [0, 1]);
        let (cut, tied) = cut_of(&cover, &patterns, |_| true);
        assert_eq!((cut.head, tied), (Head(1), false));
        assert_eq!(
            kernels(&cut.before, &patterns),
            ["rope_table", "embed", "rmsnorm"]
        );
        // One iteration: the add at its end and the next layer's norm are one kernel.
        let each = [
            "gemm",
            "rope",
            "gemm",
            "rope",
            "gemm",
            "append",
            "attention",
            "gemm",
            "add_rmsnorm",
            "gate_up",
            "gemm",
            "add_rmsnorm",
        ];
        let (iteration, last) = cut.around.as_ref().expect("a loop");
        assert_eq!(kernels(iteration, &patterns), each);
        // The last: its add and the final norm are one kernel, then the head.
        assert_eq!(kernels(last, &patterns), [&each[..], &["gemm"]].concat());
        // Where no kernel adds and norms at once, the two cuts are one cover, and the loop is
        // not cut.
        let (cut, tied) = cut_of(&cover, &patterns, |kernel| kernel != "add_rmsnorm");
        assert_eq!((cut.head, tied), (Head(0), false));
    }

    #[test]
    fn the_next_layers_norm_reads_the_next_layers_gain() {
        let patterns = claims();
        let cover = choose(&llama(), &patterns, &FewestKernelsThenValues).expect("a cover");
        let (each, _) = cover.cuts[1].around.as_ref().expect("a loop");
        let gain = |used: &Use| {
            let (_, src) = used
                .operands
                .iter()
                .find(|(o, _)| o == "w")
                .expect("a gain");
            match src {
                Src::Name(name) => (name.path.join("."), name.at.clone().expect("a layer").of),
                other => panic!("a gain is a weight, not {other:?}"),
            }
        };
        let fused: Vec<_> = (each.uses.iter())
            .filter(|u| patterns[u.pattern].kernels[0] == "add_rmsnorm")
            .map(gain)
            .collect();
        assert_eq!(
            fused,
            [
                ("post_attention_layernorm".to_string(), Iteration::This),
                ("input_layernorm".to_string(), Iteration::Next)
            ]
        );
    }

    #[test]
    fn an_op_no_kernel_claims_is_an_error() {
        let mut patterns = claims();
        patterns.retain(|p| p.kernels[0] != "rope");
        let refused = choose(&llama(), &patterns, &FewestKernelsThenValues)
            .err()
            .expect("no cover");
        assert!(
            refused
                .to_string()
                .starts_with("no kernel claims `rope` (line "),
            "{refused}"
        );
    }

    #[test]
    fn two_claimed_covers_of_the_least_cost_are_a_tie() {
        let mut patterns = claims();
        // Without the fused kernel, a gated product is three kernels two ways: the two
        // projections and `silu_mul`, or the gated projection, the other and a product.
        patterns.retain(|p| p.kernels[0] != "gate_up");
        patterns.push(pattern("gated", "y = silu(gemm(x, w))"));
        patterns.push(pattern("mul", "y = mul(a, b)"));
        let cover = choose(&llama(), &patterns, &FewestKernelsThenValues).expect("its covers");
        let (each, _) = cover.cuts[0].around.as_ref().expect("a loop");
        let (_, none, tied) = taken(each, &patterns, |_| true);
        assert_eq!(none, 0);
        assert_eq!(tied.count_ones(), 1);
        let product = &each.choices[tied.trailing_zeros() as usize];
        assert!(
            product.what.starts_with("`gemm` (line "),
            "{}",
            product.what
        );
        // Where one of the two has a kernel that does not claim, the other is the cover.
        let (run, none, tied) = taken(each, &patterns, |kernel| kernel != "mul");
        assert_eq!((none, tied), (0, 0));
        assert!(run.contains(&"silu_mul".to_string()) && !run.contains(&"gated".to_string()));
        // And where neither is claimed, nothing covers the product.
        let (_, none, _) = taken(each, &patterns, |kernel| {
            !["mul", "silu_mul"].contains(&kernel)
        });
        assert_eq!(
            none,
            1 << each
                .choices
                .iter()
                .position(|c| c.what == product.what)
                .unwrap_or(0)
        );
    }

    #[test]
    fn a_value_read_outside_a_claim_is_not_the_kernels_own() {
        // `gate` is read twice, so the fused kernel can't keep it to itself.
        let text = "@forward\ndef f(x: Rows):\n    gate = silu(gemm(x, a))\n    y = gate * gemm(x, b)\n    z = add(y, gate)\n    return z\n";
        let ast = parse_python_file(text).expect("parses").ast;
        let mut patterns = claims();
        patterns.push(pattern("silu", "y = silu(x)"));
        patterns.push(pattern("mul", "y = mul(a, b)"));
        let cover = choose(&ast, &patterns, &FewestKernelsThenValues).expect("a cover");
        assert_eq!(
            kernels(&cover.cuts[0].before, &patterns),
            ["gemm", "silu", "gemm", "mul", "residual_add"]
        );
    }

    /// A claim that keeps the roped rows its own and one that writes them cover the same ops
    /// where nothing else reads them: two covers of one choice. Of the two as one kernel each,
    /// the one that writes fewer values runs where it has a kernel that claims, and the other
    /// where it alone has.
    #[test]
    fn two_claims_of_the_same_ops_are_two_covers() {
        let mut patterns = claims();
        patterns.retain(|p| !["rope", "append", "attention"].contains(&p.kernels[0].as_str()));
        patterns.push(pattern(
            "one_row",
            "next = append(state, rope(k, positions, table), v, slots); \
             y = attention(rope(q, positions, table), next, blocks)",
        ));
        patterns.push(pattern(
            "rows",
            "qr = rope(q, positions, table); kr = rope(k, positions, table); \
             next = append(state, kr, v, slots); y = attention(qr, next, blocks)",
        ));
        let cover = choose(&llama(), &patterns, &FewestKernelsThenValues).expect("a cover");
        let (each, _) = cover.cuts[1].around.as_ref().expect("a loop");
        let attention = |kernel: &str| {
            (each.uses.iter())
                .find(|u| patterns[u.pattern].kernels[0] == kernel)
                .expect("the attention's use")
        };
        assert_eq!(attention("one_row").ops.len(), 4);
        assert_eq!(attention("rows").ops, attention("one_row").ops);
        // Three projections, the attention, its output's, two fused norms, the MLP and its
        // output's.
        for (claimed, runs) in [("rows", "one_row"), ("one_row", "rows")] {
            let but = |kernel: &str| claimed == "rows" || kernel != "one_row";
            let (run, none, tied) = taken(each, &patterns, but);
            assert_eq!((none, tied), (0, 0), "{runs}");
            assert_eq!(run.len(), 9);
            assert_eq!(run.iter().filter(|kernel| *kernel == runs).count(), 1);
        }
    }

    /// The claims of kernels that compute the norm of what they read, and add what they
    /// compute to what is there.
    fn folds() -> Vec<Pattern> {
        let mut patterns = claims();
        patterns.push(pattern("normed", "y = gemm(rmsnorm(x, g, eps = eps), w)"));
        patterns.push(pattern("added", "y = add(gemm(x, w), r)"));
        patterns.push(pattern(
            "gated_normed",
            "y = mul(silu(gemm(rmsnorm(x, g, eps = eps), gate)), \
             gemm(rmsnorm(x, g, eps = eps), up))",
        ));
        patterns
    }

    /// A norm three projections read is nested by each of them, where each has a kernel that
    /// computes it: no kernel writes it, and the loop is not cut. A claim that writes it twice
    /// reads it twice.
    #[test]
    fn a_value_is_nested_by_each_use_that_reads_it() {
        let patterns = folds();
        let cover = choose(&llama(), &patterns, &FewestKernelsThenValues).expect("its covers");
        let (cut, tied) = cut_of(&cover, &patterns, |_| true);
        assert_eq!((cut.head, tied), (Head(0), false));
        let each = [
            "normed",
            "normed",
            "normed",
            "rope",
            "rope",
            "append",
            "attention",
            "added",
            "gated_normed",
            "added",
        ];
        let (iteration, last) = cut.around.as_ref().expect("a loop");
        assert_eq!(kernels(iteration, &patterns), each);
        assert_eq!(kernels(last, &patterns), [&each[..], &["normed"]].concat());
        assert_eq!(kernels(&cut.before, &patterns), ["rope_table", "embed"]);
    }

    /// A claim of three projections of one value takes the three in the forward's order,
    /// once: one kernel runs them where three would, and no order of them ties with another.
    #[test]
    fn a_claims_statements_match_in_the_forwards_order() {
        let mut patterns = claims();
        patterns.push(pattern(
            "three",
            "a = gemm(x, wa); b = gemm(x, wb); c = gemm(x, wc)",
        ));
        let cover = choose(&llama(), &patterns, &FewestKernelsThenValues).expect("its covers");
        let (cut, tied) = cut_of(&cover, &patterns, |_| true);
        assert!(!tied);
        let (iteration, _) = cut.around.as_ref().expect("a loop");
        let ran = kernels(iteration, &patterns);
        assert_eq!(ran.iter().filter(|kernel| *kernel == "three").count(), 1);
        let matched = (iteration.uses.iter())
            .filter(|used| patterns[used.pattern].kernels == ["three"])
            .count();
        assert_eq!(matched, 1);
    }

    /// Where the kernels that compute a norm themselves claim nothing, the same forward runs
    /// the kernels that read one, cut after its first norm: the cover is the instantiation's.
    #[test]
    fn the_cover_is_the_cheapest_the_instantiations_kernels_claim() {
        let patterns = folds();
        let cover = choose(&llama(), &patterns, &FewestKernelsThenValues).expect("its covers");
        let heads: Vec<usize> = cover.cuts.iter().map(|cut| cut.head.0).collect();
        assert_eq!(heads, [0, 1]);
        let dense = |kernel: &str| !["normed", "added", "gated_normed"].contains(&kernel);
        let (cut, tied) = cut_of(&cover, &patterns, dense);
        assert_eq!((cut.head, tied), (Head(1), false));
        let (iteration, _) = cut.around.as_ref().expect("a loop");
        let (run, none, tied) = taken(iteration, &patterns, dense);
        assert_eq!((none, tied), (0, 0));
        let each = [
            "gemm",
            "rope",
            "gemm",
            "rope",
            "gemm",
            "append",
            "attention",
            "gemm",
            "add_rmsnorm",
            "gate_up",
            "gemm",
            "add_rmsnorm",
        ];
        assert_eq!(run, each);
        // Where the norm has kernels that compute it and the add none that adds, the loop
        // cut after its norm and the loop not cut run as many kernels. The loop not cut
        // writes fewer values, a norm in each kernel that reads it where the cut one writes
        // each add's sum and its norm, and it runs.
        let unadded = |kernel: &str| kernel != "added";
        let (cut, tied) = cut_of(&cover, &patterns, unadded);
        assert_eq!((cut.head, tied), (Head(0), false));
        let (iteration, _) = cut.around.as_ref().expect("a loop");
        let (run, none, tied) = taken(iteration, &patterns, unadded);
        assert_eq!((none, tied), (0, 0));
        let each = [
            "normed",
            "normed",
            "normed",
            "rope",
            "rope",
            "append",
            "attention",
            "gemm",
            "residual_add",
            "gated_normed",
            "gemm",
            "residual_add",
        ];
        assert_eq!(run, each);
    }
}
