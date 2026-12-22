// SPDX-License-Identifier: Apache-2.0
//! The cover: which kernels claim a forward's ops.
//!
//! The forward's AST is matched against the `kernel!` claims. Every op is covered exactly once,
//! and of the covers that do, the one the forward's [`Objective`] costs least is taken. Two
//! covers of the least cost are a build error, and so is an op no kernel claims.
//!
//! - **Alternatives.** Kernels that state one claim are one pattern here, and two claims of the
//!   same ops (one keeping a value its own that the other writes) are one choice of the cover:
//!   which kernel runs is their `requires`, a const condition rustc settles per instantiation.
//! - **A value inside a claim** (a nested op's) is the kernel's own: no op outside the claim may
//!   read it. A value a claim's statement writes is one the forward may read.
//! - **A loop** runs its body once a layer, so a claim may reach from the end of one iteration
//!   into the start of the next (an add and the next layer's norm). The body is cut after its
//!   first `head` statements: the head of layer 0 runs before the loop, each iteration runs the
//!   rest and the next layer's head, and the last runs the rest and what follows the loop. The
//!   cut taken is the one whose iteration costs least. Where several cost as little they must
//!   be one cover, the same kernels over the same ops, and the shortest head is taken; two
//!   covers of the least cost are a build error here too.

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

/// The cover of the fewest kernels: every use costs one, whatever it claims.
pub(crate) struct FewestKernels;

impl Objective for FewestKernels {
    fn cost(&self, _: &Pattern, _: &Use) -> u64 {
        1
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
    /// The other claims of the same ops, each a use of its own pattern: which of them runs is
    /// their `requires`.
    pub others: Vec<Use>,
}

impl Use {
    /// The claim it is a use of.
    pub(crate) fn pattern<'p>(&self, patterns: &'p [Pattern]) -> &'p Pattern {
        &patterns[self.pattern]
    }
}

/// A block and the kernels that cover it, in the order they run.
pub(crate) struct Covered {
    pub block: Block,
    pub uses: Vec<Use>,
    /// What the forward's objective costs them.
    cost: u64,
    /// Another cover that costs as little, where there is one.
    tied: Option<String>,
}

/// A forward's cover.
pub(crate) struct Cover {
    /// What runs before the loop: the statements ahead of it and layer 0's head.
    pub before: Covered,
    /// The loop, where the forward has one.
    pub looped: Option<Looped>,
}

pub(crate) struct Looped {
    pub ivar: String,
    /// The loop's bound, as the forward writes it.
    pub bound: String,
    /// One iteration but the last: the rest of this layer and the next layer's head.
    pub each: Covered,
    /// The last iteration, and what follows the loop.
    pub last: Covered,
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
        if !same || self.ops.contains(&at) {
            return false;
        }
        self.ops.push(at);
        if let Depth::Nested = depth {
            self.inner.push(at);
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

    /// Whether the match is one a kernel can run: no op outside it reads a value that is the
    /// kernel's own, no operand is an op it covers, and no op outside it lies between two of
    /// its ops.
    fn sound(&self) -> bool {
        let covered = |at: &usize| self.ops.contains(at);
        let reads = |node: &Node, at: usize| {
            (node.args.iter().chain(node.kwargs.iter().map(|(_, s)| s))).any(|s| *s == Src::Op(at))
        };
        let own = self.inner.iter().all(|inner| {
            !self.block.kept(*inner, self.live)
                && (self.block.ops.iter().enumerate())
                    .all(|(at, node)| covered(&at) || !reads(node, *inner))
        });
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

/// Every way `pattern` matches in `block`.
fn matches(block: &Block, live: &[Name], at: usize, pattern: &Pattern) -> Vec<Use> {
    fn rest<'a>(found: Match<'a>, claim: &[Statement], out: &mut Vec<Match<'a>>) {
        let Some((statement, later)) = claim.split_first() else {
            out.push(found);
            return;
        };
        for root in 0..found.block.ops.len() {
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
                others: Vec::new(),
            }
        })
        .collect()
}

/// The cheapest of the uses that cover every op not yet covered exactly once: what they cost,
/// which they are, and whether another choice costs as little.
type Cheapest = Option<(u64, Vec<usize>, bool)>;

fn cheapest(
    uses: &[(Use, u64)],
    covered: &mut Vec<bool>,
    memo: &mut HashMap<Vec<bool>, Cheapest>,
) -> Cheapest {
    let Some(first) = covered.iter().position(|c| !c) else {
        return Some((0, Vec::new(), false));
    };
    if let Some(known) = memo.get(covered) {
        return known.clone();
    }
    let mut best: Cheapest = None;
    for (at, (candidate, cost)) in uses.iter().enumerate() {
        if !candidate.ops.contains(&first) || candidate.ops.iter().any(|op| covered[*op]) {
            continue;
        }
        candidate.ops.iter().for_each(|op| covered[*op] = true);
        let tail = cheapest(uses, covered, memo);
        candidate.ops.iter().for_each(|op| covered[*op] = false);
        let Some((rest, mut chosen, tied)) = tail else {
            continue;
        };
        chosen.push(at);
        best = match best {
            Some((least, kept, _)) if least == rest + cost => Some((least, kept, true)),
            Some(kept) if kept.0 < rest + cost => Some(kept),
            _ => Some((rest + cost, chosen, tied)),
        };
    }
    memo.insert(covered.clone(), best.clone());
    best
}

fn at_line(node: &Node) -> String {
    match node.line {
        Some(line) => format!(" (line {line})"),
        None => String::new(),
    }
}

/// The kernels that cover `block`, in the order they run.
fn cover(
    block: Block,
    live: &[Name],
    patterns: &[Pattern],
    objective: &impl Objective,
) -> Result<Covered> {
    let mut uses: Vec<(Use, u64)> = Vec::new();
    for used in
        (patterns.iter().enumerate()).flat_map(|(at, pattern)| matches(&block, live, at, pattern))
    {
        let cost = objective.cost(&patterns[used.pattern], &used);
        // Two claims of the same ops are one choice of the cover.
        let same = (uses.iter_mut())
            .find(|(kept, _)| kept.ops == used.ops && kept.pattern != used.pattern);
        match same {
            Some((kept, kept_cost)) if *kept_cost == cost => kept.others.push(used),
            Some((kept, kept_cost)) => {
                return Err(crate::said(format!(
                    "{} and {} claim the same ops{}, and the objective costs one {kept_cost} \
                     and the other {cost}",
                    patterns[kept.pattern].kernels.join("/"),
                    patterns[used.pattern].kernels.join("/"),
                    at_line(&block.ops[used.ops[0]]),
                )));
            }
            None => uses.push((used, cost)),
        }
    }
    for (at, node) in block.ops.iter().enumerate() {
        if !uses.iter().any(|(u, _)| u.ops.contains(&at)) {
            return Err(crate::said(format!(
                "no kernel claims `{}`{}",
                node.op,
                at_line(node)
            )));
        }
    }
    let mut covered = vec![false; block.ops.len()];
    let Some((cost, chosen, tied)) = cheapest(&uses, &mut covered, &mut HashMap::new()) else {
        return Err(crate::said(
            "the kernels' claims overlap: no choice of them covers every op once",
        ));
    };
    let mut uses: Vec<Use> = chosen.into_iter().map(|at| uses[at].0.clone()).collect();
    let tied = tied.then(|| {
        let named: Vec<String> = (uses.iter())
            .map(|u| patterns[u.pattern].kernels.join("/"))
            .collect();
        format!("two covers cost {cost} each; one is {}", named.join(", "))
    });
    // In the order they run: a use after every use whose value it reads, else as the forward
    // writes them.
    let reads = |u: &Use, of: &Use| {
        u.ops.iter().any(|at| {
            let node = &block.ops[*at];
            (node.args.iter().chain(node.kwargs.iter().map(|(_, s)| s))).any(
                |s| matches!(s, Src::Op(from) if of.ops.contains(from) && !u.ops.contains(from)),
            )
        })
    };
    uses.sort_by_key(|u| u.ops[0]);
    let mut ordered: Vec<Use> = Vec::new();
    while !uses.is_empty() {
        let ready = (0..uses.len())
            .find(|at| {
                (uses.iter().enumerate()).all(|(o, other)| o == *at || !reads(&uses[*at], other))
            })
            .expect("a sound match has no op outside it between two of its ops");
        ordered.push(uses.remove(ready));
    }
    Ok(Covered {
        block,
        uses: ordered,
        cost,
        tied,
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

impl Covered {
    /// The cover, where no other costs as little.
    fn only(self) -> Result<Self> {
        match self.tied {
            Some(tie) => Err(crate::said(tie)),
            None => Ok(self),
        }
    }

    /// One iteration's cover however the loop is cut: each use's claim and the ops it covers,
    /// an op as its statement of the body and its place in it. `head` is the cut the block
    /// was built at, of a body of `body` statements.
    fn uncut(&self, head: usize, body: usize) -> Vec<(usize, Vec<(usize, usize)>)> {
        let mut uses: Vec<_> = (self.uses.iter())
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
            .collect();
        uses.sort_unstable();
        uses
    }
}

/// The cover of `ast` by `patterns` that `objective` costs least.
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
            before: cover(block(&now(&ast.statements))?, &returns, patterns, objective)?.only()?,
            looped: None,
        });
    };
    if loops.next().is_some() {
        return Err(crate::said("a forward of several loops has no cover yet"));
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
    let mut cuts: Vec<(usize, Covered)> = Vec::new();
    let mut refused = None;
    for head in 0..body.len() {
        let blocks = cut(head)?;
        let live = live(&blocks);
        let [_, each, _] = blocks;
        match cover(each, &live, patterns, objective) {
            Ok(covered) => cuts.push((head, covered)),
            Err(e) => refused = refused.or(Some(e)),
        }
    }
    let Some(least) = cuts.iter().map(|(_, covered)| covered.cost).min() else {
        return Err(refused.unwrap_or_else(|| crate::said("a loop's body is empty")));
    };
    cuts.retain(|(_, covered)| covered.cost == least);
    if let Some(tie) = cuts.iter().find_map(|(_, covered)| covered.tied.clone()) {
        return Err(crate::said(tie));
    }
    let (head, taken) = &cuts[0];
    let other =
        (cuts.iter()).find(|(h, c)| c.uncut(*h, body.len()) != taken.uncut(*head, body.len()));
    if let Some((other, _)) = other {
        return Err(crate::said(format!(
            "two covers cost {least} each: the loop cut after {head} of its statements, and \
             after {other}"
        )));
    }
    let head = *head;
    let blocks = cut(head)?;
    let live = live(&blocks);
    let [before, each, last] = blocks;
    let bound = match end {
        BoundExpr::Ident(name) => name.to_string(),
        BoundExpr::Lit(count) => count.to_string(),
    };
    Ok(Cover {
        before: cover(before, &live, patterns, objective)?.only()?,
        looped: Some(Looped {
            ivar: ivar.to_string(),
            bound,
            each: cover(each, &live, patterns, objective)?.only()?,
            last: cover(last, &live, patterns, objective)?.only()?,
        }),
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

    fn kernels(covered: &Covered, patterns: &[Pattern]) -> Vec<String> {
        (covered.uses.iter())
            .map(|u| patterns[u.pattern].kernels[0].clone())
            .collect()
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
        let cover = choose(&llama(), &patterns, &FewestKernels).expect("a cover");
        assert_eq!(
            kernels(&cover.before, &patterns),
            ["rope_table", "embed", "rmsnorm"]
        );
        let looped = cover.looped.expect("llama loops over its layers");
        assert_eq!(
            (looped.ivar.as_str(), looped.bound.as_str()),
            ("layer", "num_hidden_layers")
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
        assert_eq!(kernels(&looped.each, &patterns), each);
        assert_eq!(looped.each.cost, 12);
        // The last: its add and the final norm are one kernel, then the head.
        let last = [&each[..], &["gemm"]].concat();
        assert_eq!(kernels(&looped.last, &patterns), last);
    }

    #[test]
    fn the_next_layers_norm_reads_the_next_layers_gain() {
        let patterns = claims();
        let cover = choose(&llama(), &patterns, &FewestKernels).expect("a cover");
        let each = cover.looped.expect("a loop").each;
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
        let refused = choose(&llama(), &patterns, &FewestKernels)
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
    fn two_covers_of_one_cost_are_an_error() {
        let mut patterns = claims();
        // Without the fused kernel, a gated product is three kernels two ways: the two
        // projections and `silu_mul`, or the gated projection, the other and a product.
        patterns.retain(|p| p.kernels[0] != "gate_up");
        patterns.push(pattern("gated", "y = silu(gemm(x, w))"));
        patterns.push(pattern("mul", "y = mul(a, b)"));
        let refused = choose(&llama(), &patterns, &FewestKernels)
            .err()
            .expect("a tie");
        assert!(
            refused.to_string().starts_with("two covers cost "),
            "{refused}"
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
        let cover = choose(&ast, &patterns, &FewestKernels).expect("a cover");
        assert_eq!(
            kernels(&cover.before, &patterns),
            ["gemm", "silu", "gemm", "mul", "residual_add"]
        );
    }

    /// A claim that keeps the roped rows its own and one that writes them cover the same ops
    /// where nothing else reads them: one choice, not two covers.
    #[test]
    fn two_claims_of_the_same_ops_are_one_choice() {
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
        let cover = choose(&llama(), &patterns, &FewestKernels).expect("a cover");
        let looped = cover.looped.expect("llama loops over its layers");
        let attention = (looped.each.uses.iter())
            .find(|u| patterns[u.pattern].kernels[0] == "one_row")
            .expect("the attention's use");
        assert_eq!(attention.ops.len(), 4);
        let others: Vec<&str> = (attention.others.iter())
            .map(|u| patterns[u.pattern].kernels[0].as_str())
            .collect();
        assert_eq!(others, ["rows"]);
        assert_eq!(attention.others[0].ops, attention.ops);
        // Three projections, the attention, its output's, two fused norms, the MLP and its
        // output's.
        assert_eq!(looped.each.cost, 9);
    }
}
