//! ⭐ THE SHARED FOLD PASS'S DECISIONS, ON SPYRE'S NODES — which steps Spyre computes inside
//! another step's program, decided once by `scratchy_subtile::tape_folding::fold_tape` under
//! Spyre's table ([`SPYRE_FUSIONS`]), and read by every Spyre consumer of a node: the lowering,
//! which emits a fused program at its driver and nothing at a step it absorbed, and the layout,
//! whose buffer lifetimes follow what each program reads and writes ([`NodeFolds::accesses`]).
//!
//! The pass decides over the whole-op graph and its unrolled tape, keyed on the tape's source
//! ops. Spyre lowers another graph of the same ops (its matmuls cut by column block) through
//! another tape (the rolled one), so a decision reaches a node through the source op the node
//! computes ([`SubtileIR::op_output`]).
//!
//! A MoE block's folds are three programs (`kernels/moe.py`, [`MoeProgram`]): the route, the gate·up
//! activation and the down·combine. Their geometry is read off the block's own ops — the ops of the
//! construct the tape expanded the block from ([`LoweredDecode::op_expansion`]) — and the
//! `ExpertSort` between the route and the experts runs no program: a pair's rows are its token's
//! own, which each expert program reads where the sort reads them.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use ktir_superdsc::superdsc_opspec::Df;
use scratchy_subtile::extent::Extent;
use scratchy_subtile::handoff::{EmbedState, LoweredDecode};
use scratchy_subtile::ops::SubOpKind;
use scratchy_subtile::subtile_ir::{
    ExpertProj, RopeForm, SubOp, SubtileIR, SubtileId, SubtileNode, TensorId, TensorRegion,
    TensorShape, ValidatedGraph, insert_sources, lower_region,
};
use scratchy_subtile::subtile_tape::{Instr, SlotId, lower_dag_to_tape};
use scratchy_subtile::tape_folding::{
    FoldPattern, FusedShape, Fusion, FusionTable, GatedKernel, ModelFoldFacts, ROUTE_TAIL_STAGES,
    StepRole, TapeFolds, fold_tape,
};
use scratchy_triton_splice::{
    ExpertGeometry, ExpertGroup, MoeProgram, MoeTensors, PickNorm, Route, RouteGeometry,
    RoutedBanks, RoutedOperand, RoutedParameter, RouterRow,
};

/// A program Spyre runs for a fold: the table's command names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpyreFusion {
    /// `silu(gate) * up` as one program ([`SubOp::SiluMul`]'s).
    SiluMul,
    /// A routing: `moe_route`.
    MoeRoute,
    /// An expert activation with its gate and up projections: `moe_gate_up_*`.
    MoeGateUp,
    /// An expert combine with its unsort and down projection: `moe_down_*`.
    MoeDown,
}

/// ⭐ SPYRE'S FUSIONS, AS THE SHARED PASS READS THEM — a gated activation's `silu` into the
/// multiply it gates, then a MoE block's three programs. Spyre's gate and up projections stay
/// programs of their own ([`SPYRE_MODEL`]'s `fold_projections`), so the gated fold's
/// projection-folding form is never the one it takes; both forms name the one program the gated
/// multiply is.
pub const SPYRE_FUSIONS: FusionTable<SpyreFusion> = FusionTable {
    counted: &[],
    sweeps: &[SWEEP_GATED, SWEEP_EXPERTS],
    rows: None,
};

const SWEEP_GATED: &[FoldPattern<SpyreFusion>] = &[FoldPattern::Gated {
    mul: SubOpKind::Mul,
    activations: &[GatedKernel {
        activation: SubOpKind::Silu,
        split: SpyreFusion::SiluMul,
        fused: SpyreFusion::SiluMul,
    }],
}];

/// A MoE block's programs (`kernels/moe.py`): the gate·up activation, the down·combine, and the
/// route — its keys either the logits or the corrected sigmoid (`RouteSigmoidBias`), its scores
/// then scaled, normalized, scaled per expert and scaled last, each where the tape states it.
const SWEEP_EXPERTS: &[FoldPattern<SpyreFusion>] = &[
    FoldPattern::ExpertActivation {
        act: SubOpKind::ExpertGatedAct,
        matmul: SubOpKind::ExpertMatmul,
        kernel: SpyreFusion::MoeGateUp,
    },
    FoldPattern::ExpertCombined {
        combine: SubOpKind::ExpertCombine,
        unsort: SubOpKind::ExpertUnsort,
        matmul: SubOpKind::ExpertMatmul,
        kernel: SpyreFusion::MoeDown,
    },
    FoldPattern::Route {
        top_k: SubOpKind::RouteTopK,
        sort: SubOpKind::RouteArgsort,
        pre: &[SubOpKind::RouteSigmoidBias],
        gather: SubOpKind::RouteGatherScores,
        tail: &[
            &[SubOpKind::RouteScale],
            &[SubOpKind::RouteSoftmax, SubOpKind::RouteRenorm],
            &[SubOpKind::RouteExpertScale],
            &[SubOpKind::RouteScale],
        ],
        kernel: SpyreFusion::MoeRoute,
    },
];

/// The model facts the pass reads, as Spyre's programs take them: no projection folds into a
/// gated activation, no matvec takes its ends or its norm, no row programs, and no hidden state
/// read after the forward (Spyre compiles no multi-token head).
const SPYRE_MODEL: ModelFoldFacts = ModelFoldFacts {
    fold_projections: false,
    matvec_ends: false,
    matvec_norms: false,
    row_programs: false,
    hidden_out: false,
};

/// A fused program a node drives, of its own op's kind, by the operands it reads.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Fused {
    /// `silu(gate) * up` ([`SubOp::SiluMul`]: operand 0 the gate, operand 1 the up).
    SiluMul {
        gate: TensorRegion,
        up: TensorRegion,
    },
}

/// ⭐ ONE OF A MoE BLOCK'S PROGRAMS ON THE GRAPH — the program, the graph tensors it binds, the
/// ones it writes, and the buffers its kernel's compiler appended, minted as the graph's sources.
#[derive(Clone, Debug)]
pub struct MoeRun {
    program: MoeProgram,
    tensors: MoeTensors,
    writes: Vec<TensorRegion>,
    compiler_buffers: Vec<TensorId>,
    /// Each bound tensor at the format the kernel states it ([`MoeProgram::parameter_df`]).
    dfs: Vec<(u32, Df)>,
}

impl MoeRun {
    /// The program.
    pub fn program(&self) -> MoeProgram {
        self.program
    }

    /// ⭐ THE PROGRAM SPLICED — `moe.py`'s entry bound to this run's tensors and buffers
    /// ([`scratchy_triton_splice::lower_moe_program`]).
    pub fn lower<T: ktir_superdsc::collective::Tp>(
        &self,
        name: String,
    ) -> Result<Vec<ktir_superdsc::emit::EmittedOp<T>>, String> {
        let buffers: Vec<ktir_superdsc::ktir_node::BufferId> = (self.compiler_buffers.iter())
            .map(|t| ktir_superdsc::ktir_node::BufferId::new(t.index() as u32))
            .collect();
        scratchy_triton_splice::lower_moe_program(name, self.program, &self.tensors, &buffers)
    }

    /// The tensors the program reads: every bound tensor it does not write, and its compiler's
    /// buffers.
    fn reads(&self) -> impl Iterator<Item = TensorId> + '_ {
        (self.tensors.regions())
            .filter(|t| !self.writes.contains(t))
            .map(|t| t.tensor)
            .chain(self.compiler_buffers.iter().copied())
    }
}

/// What one program reads and writes, at its place in the graph's node order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Access {
    pub at: usize,
    pub reads: Vec<TensorId>,
    pub writes: Vec<TensorId>,
}

/// ⭐ THE FOLDS OF ONE GRAPH'S NODES — what each node lowers as, by node id. Minted with the
/// graph's other facts ([`crate::latent::GraphFacts::mint`]), after every other source insert,
/// since it holds node ids and tensor ids.
#[derive(Clone, Debug, Default)]
pub struct NodeFolds {
    /// The nodes computed inside another node's program, or that run none: they emit nothing,
    /// and their outputs never materialise.
    silent: BTreeSet<SubtileId>,
    /// The nodes that drive a fused program of their own op's kind.
    fused: BTreeMap<SubtileId, Fused>,
    /// The nodes that drive a MoE block's program.
    moe: BTreeMap<SubtileId, MoeRun>,
    /// Each minted source's load constant: the entries `load_consts_of_ir` lists beside the
    /// graph's own.
    load_consts: Vec<(u32, crate::wiring::LoadConst)>,
}

impl NodeFolds {
    /// ⭐ `ir`'S FOLDS — the shared pass over `tape`'s whole-op graph and unrolled tape, under
    /// [`SPYRE_FUSIONS`], each decision carried to the nodes of `ir` (a graph lowered from
    /// `tape`'s ops) that compute its op; each MoE program's kernel buffers minted into `ir` as
    /// sources, once per distinct program.
    pub fn mint<E: EmbedState, F: RopeForm>(
        tape: &LoweredDecode<E>,
        ir: &mut SubtileIR<F>,
    ) -> Result<Self, String> {
        // The pass reads the tape in its shared form: the same ops, bindings and tiles.
        let whole = LoweredDecode::new(
            tape.input.clone(),
            tape.bindings().to_vec(),
            tape.op_tiles.clone(),
            tape.norm_gain_add_tiles.clone(),
            tape.op_expansion.clone(),
            tape.unnamed_reads.clone(),
        )
        .map_err(|e| format!("the tape the folds read: {e:?}"))?;
        let graph = lower_region(&whole.input, std::num::NonZeroU32::MAX);
        let valid = ValidatedGraph::new(&graph)
            .map_err(|e| format!("the whole-op graph the folds read: {e}"))?;
        let unrolled = lower_dag_to_tape(&valid);
        let folds = fold_tape(&graph, &unrolled, &whole, &SPYRE_FUSIONS, SPYRE_MODEL)
            .map_err(|e| format!("the fold pass: {e}"))?;
        // The source op each step computes: the op whose output its node writes.
        let op_of: BTreeMap<TensorId, usize> = (graph.op_output.iter().enumerate())
            .map(|(op, t)| (*t, op))
            .collect();
        let source_ops: BTreeMap<SlotId, usize> = (unrolled.instrs().iter())
            .filter_map(|instr| match instr {
                Instr::Compute { node, writes, .. } => {
                    let op = op_of.get(&graph.nodes[node.index()].output.tensor)?;
                    Some((*writes, *op))
                }
                _ => None,
            })
            .collect();
        let writers = Writers::of(ir);
        let mut silent: BTreeSet<SubtileId> = (folds.absorbed_ops().iter())
            .chain(folds.epilogue_ops())
            .flat_map(|&(op, _)| writers.of_op(op))
            .collect();
        // A sort's pairs are its token's rows: it runs no program, and each expert program reads
        // what it reads.
        silent.extend(
            (ir.nodes.iter())
                .filter(|n| matches!(n.op, SubOp::ExpertSort { .. }))
                .map(|n| n.id),
        );
        let block = Block { tape, ir: &*ir };
        let mut gated: Vec<(SubtileId, SubtileId)> = Vec::new();
        let mut plans: Vec<MoePlan> = Vec::new();
        for (op, command) in Command::all(&folds, &source_ops)? {
            match command {
                Command::SiluMul { activation } => {
                    gated.extend(silu_mul_pairs(ir, &writers, op, activation)?);
                }
                Command::Route {
                    sort,
                    pre,
                    gather,
                    tail,
                } => {
                    let node = |op: usize| writers.only(op, "a route's step");
                    let mut stages = Vec::new();
                    for stage in tail {
                        stages.push(stage.map(node).transpose()?);
                    }
                    let nodes = RouteNodes {
                        top_k: node(op)?,
                        argsort: node(sort)?,
                        pre: pre.map(node).transpose()?,
                        gather: node(gather)?,
                        tail: stages,
                    };
                    plans.push(MoePlan::route(ir, nodes)?);
                }
                Command::GateUp { gate, up } => {
                    let nodes = MoeNodes::GateUp {
                        act: writers.only(op, "an expert activation")?,
                        gate: writers.only(gate, "an expert gate projection")?,
                        up: writers.only(up, "an expert up projection")?,
                        sort: writers.only(block.sort(op)?, "an expert sort")?,
                    };
                    plans.push(MoePlan {
                        program: MoeProgram::GateUp(block.experts(op)?, ExpertGroup::ONE),
                        nodes,
                    });
                }
                Command::Down { down } => {
                    let nodes = MoeNodes::Down {
                        combine: writers.only(op, "an expert combine")?,
                        down: writers.only(down, "an expert down projection")?,
                        sort: writers.only(block.sort(op)?, "an expert sort")?,
                    };
                    plans.push(MoePlan {
                        program: MoeProgram::Down(block.experts(op)?, ExpertGroup::ONE),
                        nodes,
                    });
                }
            }
        }
        // Each distinct program at its trip width, its kernel's buffers minted once; each expert
        // half's walk priced once, for both its programs.
        let mut distinct: Vec<Minted> = Vec::new();
        let mut walks: Vec<(ExpertGeometry, ExpertGroup)> = Vec::new();
        let mut of_plan: Vec<usize> = Vec::new();
        for plan in &plans {
            let at = match distinct.iter().position(|m| m.stated == plan.program) {
                Some(at) => at,
                None => {
                    distinct.push(Minted::of(plan.program, &mut walks)?);
                    distinct.len() - 1
                }
            };
            of_plan.push(at);
        }
        let shapes: Vec<TensorShape> = (distinct.iter())
            .flat_map(|m| m.consts.iter().map(|(shape, _)| *shape))
            .collect();
        let tids = insert_sources(ir, shapes);
        let mut next = tids.iter().copied();
        let mut load_consts = Vec::new();
        for m in &mut distinct {
            for (_, kind) in &m.consts {
                let t = next
                    .next()
                    .ok_or_else(|| "a minted buffer the insert placed no source for".to_string())?;
                m.buffers.push(t);
                load_consts.push((t.index() as u32, *kind));
            }
        }
        // Every operand read off the graph as it now is: the insert moved the op outputs' ids.
        let ir: &SubtileIR<F> = ir;
        let mut fused = BTreeMap::new();
        for (mul, silu) in gated {
            let (mul, silu) = (&ir.nodes[mul.index()], &ir.nodes[silu.index()]);
            let [gate] = silu.inputs.as_slice() else {
                return Err(format!(
                    "a gated fold's silu (node {}) reads {} operand(s), not one",
                    silu.id.index(),
                    silu.inputs.len()
                ));
            };
            let ups: Vec<&TensorRegion> =
                (mul.inputs.iter()).filter(|r| **r != silu.output).collect();
            let [up] = ups.as_slice() else {
                return Err(format!(
                    "a gated fold's multiply (node {}) reads its silu and {} other operand(s), \
                     not one",
                    mul.id.index(),
                    ups.len()
                ));
            };
            fused.insert(
                mul.id,
                Fused::SiluMul {
                    gate: *gate,
                    up: **up,
                },
            );
        }
        let mut moe = BTreeMap::new();
        for (plan, at) in plans.iter().zip(of_plan) {
            let m = &distinct[at];
            let (driver, tensors, writes) = plan.nodes.tensors(ir, m.program)?;
            let dfs = (m.parameters.iter())
                .filter(|p| !matches!(p, RoutedParameter::Compiler(_)))
                .map(|p| {
                    let tid = tensors.parameter(p)?.tensor.index() as u32;
                    Ok((tid, m.program.parameter_df(p)?))
                })
                .collect::<Result<Vec<_>, String>>()?;
            moe.insert(
                driver,
                MoeRun {
                    program: m.program,
                    tensors,
                    writes,
                    compiler_buffers: m.buffers.clone(),
                    dfs,
                },
            );
        }
        Ok(Self {
            silent,
            fused,
            moe,
            load_consts,
        })
    }

    /// ⭐ HOW `node` RUNS AS A NODE — as itself, or as the fused program of its own kind it
    /// drives, stated as the node that program is (its operands the ones it reads); `None` where
    /// it runs inside another node's program, runs none, or drives a MoE block's program
    /// ([`Self::moe`]).
    pub fn run_as<'n, F: RopeForm>(
        &self,
        node: &'n SubtileNode<F>,
    ) -> Option<Cow<'n, SubtileNode<F>>> {
        if self.silent.contains(&node.id) || self.moe.contains_key(&node.id) {
            return None;
        }
        Some(match self.fused.get(&node.id) {
            None => Cow::Borrowed(node),
            Some(Fused::SiluMul { gate, up }) => Cow::Owned(SubtileNode {
                id: node.id,
                op: SubOp::SiluMul,
                inputs: vec![*gate, *up],
                output: node.output,
            }),
        })
    }

    /// The MoE program `node` drives, if it drives one.
    pub fn moe(&self, node: SubtileId) -> Option<&MoeRun> {
        self.moe.get(&node)
    }

    /// Every MoE program, by its driver.
    pub fn moe_runs(&self) -> impl Iterator<Item = (SubtileId, &MoeRun)> {
        self.moe.iter().map(|(d, r)| (*d, r))
    }

    /// Every node of `ir` that runs as a node, by its position, as it runs.
    pub fn runs<'a, F: RopeForm>(
        &'a self,
        ir: &'a SubtileIR<F>,
    ) -> impl Iterator<Item = (usize, Cow<'a, SubtileNode<F>>)> + 'a {
        (ir.nodes.iter().enumerate()).filter_map(|(i, node)| Some((i, self.run_as(node)?)))
    }

    /// ⭐ WHAT EVERY PROGRAM READS AND WRITES, IN NODE ORDER — each node that runs as a node, and
    /// each MoE program at its driver: the accesses a buffer's lifetime follows.
    pub fn accesses<F: RopeForm>(&self, ir: &SubtileIR<F>) -> Vec<Access> {
        (ir.nodes.iter().enumerate())
            .filter_map(|(at, node)| {
                if let Some(run) = self.moe.get(&node.id) {
                    return Some(Access {
                        at,
                        reads: run.reads().collect(),
                        writes: run.writes.iter().map(|w| w.tensor).collect(),
                    });
                }
                let run = self.run_as(node)?;
                Some(Access {
                    at,
                    reads: run.inputs.iter().map(|r| r.tensor).collect(),
                    writes: vec![run.output.tensor],
                })
            })
            .collect()
    }

    /// Every MoE program's bound tensors at the format its kernel states them: the census every
    /// spliced kernel's operands are sized by.
    pub fn operand_dfs(&self) -> impl Iterator<Item = (u32, Df)> + '_ {
        self.moe.values().flat_map(|r| r.dfs.iter().copied())
    }

    /// ⭐ EVERY EXPERT BANK, AS THE CHECKPOINT STATES IT AND AS ITS PROGRAM'S KERNEL BINDS IT
    /// ([`ExpertGeometry::bank_rows`]) — its codes, and its per-channel scales where its weight
    /// type states them. THE ONE MINT of a bank: each is minted only over a tensor that is its
    /// stated rows, and a tensor that is not is refused here, naming both — so every reader of a
    /// bank's stated frame reads its tensor's elements.
    pub fn banks<F: RopeForm>(
        &self,
        ir: &SubtileIR<F>,
    ) -> Result<BTreeMap<u32, scratchy_triton_splice::BankRows>, String> {
        let mut banks = BTreeMap::new();
        for run in self.moe.values() {
            let Some((g, _)) = run.program.experts() else {
                continue;
            };
            for &op in run.program.operands() {
                let Some(b) = op.bank() else {
                    continue;
                };
                let rows = g.bank_rows(b)?;
                let (r, c) = rows.stated_shape();
                let codes = (
                    run.tensors.parameter(RoutedParameter::Operand(op))?,
                    rows,
                    (r, u64::from(c.get())),
                    "bank",
                );
                let scales = (run.tensors.parameter(RoutedParameter::Scale(op)).ok())
                    .map(|s| (s, rows.channels(), (r, 1), "scales"));
                for (region, rows, stated, what) in std::iter::once(codes).chain(scales) {
                    let tid = region.tensor.index() as u32;
                    let t = &ir.tensors[tid as usize];
                    if (t.rows.len() as u64, t.cols.len() as u64) != stated {
                        return Err(format!(
                            "the experts at {g:?}: `{}`'s {what} (t{tid}) is [{}, {}], but its {} \
                             experts' stated rows are [{}, {}]",
                            op.name(),
                            t.rows.len(),
                            t.cols.len(),
                            rows.experts(),
                            stated.0,
                            stated.1
                        ));
                    }
                    banks.insert(tid, rows);
                }
            }
        }
        Ok(banks)
    }

    /// ⭐ EACH EXPERT HALF'S ACTIVATIONS TENSOR AT THE FRAME ITS PROGRAMS BIND
    /// ([`ExpertGeometry::staged_act`], by the form and the walk both programs take), never the
    /// `[tokens, top_k · inter]` the tape states: the buffer holds what the kernels write and read.
    pub fn staged_frames(&self) -> Result<BTreeMap<u32, [u32; 2]>, String> {
        let mut staged = BTreeMap::new();
        for run in self.moe.values() {
            let (MoeProgram::GateUp(g, group), Some((_, act))) = (
                run.program,
                (run.tensors.operands.iter()).find(|(op, _)| *op == RoutedOperand::Act),
            ) else {
                continue;
            };
            staged.insert(act.tensor.index() as u32, g.staged_act(group)?);
        }
        Ok(staged)
    }

    /// ⭐ EVERY EXPERT PROGRAM'S BANKS ALLOCATED ROW-OUTERMOST, through the splice's one
    /// allocation ([`scratchy_triton_splice::allocate_moe_banks`]) against the program's own
    /// kernel, compiled once per distinct program.
    pub fn allocate_banks(
        &self,
        layout: &ktir_superdsc::placement::BundleLayout,
    ) -> Result<(), String> {
        let mut compiled: Vec<(MoeProgram, ktir_superdsc::ktir_node::KtirNode)> = Vec::new();
        for run in self.moe.values() {
            if run.program.experts().is_none() {
                continue;
            }
            let at = match compiled.iter().position(|(p, _)| *p == run.program) {
                Some(at) => at,
                None => {
                    let node = run.program.kernel().and_then(|k| k.program())?;
                    compiled.push((run.program, node));
                    compiled.len() - 1
                }
            };
            scratchy_triton_splice::allocate_moe_banks(
                &compiled[at].1,
                run.program,
                |p| run.tensors.parameter(p).map(|t| t.tensor.index() as u32),
                layout,
            )?;
        }
        Ok(())
    }

    /// Each minted source's load constant ([`Self::mint`]).
    pub fn load_consts(&self) -> &[(u32, crate::wiring::LoadConst)] {
        &self.load_consts
    }
}

/// The (multiply, silu) node pairs of a gated fold: Spyre cuts an elementwise op by column block,
/// so a gated fold is one program per block, each multiply block reading the silu block that
/// writes the region it reads.
fn silu_mul_pairs<F: RopeForm>(
    ir: &SubtileIR<F>,
    writers: &Writers,
    op: usize,
    activation: usize,
) -> Result<Vec<(SubtileId, SubtileId)>, String> {
    let silus: Vec<&SubtileNode<F>> = (writers.of_op(activation))
        .map(|id| &ir.nodes[id.index()])
        .collect();
    let muls: Vec<SubtileId> = writers.of_op(op).collect();
    if muls.is_empty() {
        return Err(format!(
            "a gated fold's multiply (source op {op}) is written by no node"
        ));
    }
    muls.into_iter()
        .map(|id| {
            let mul = &ir.nodes[id.index()];
            let mut gated = (mul.inputs.iter())
                .filter_map(|r| silus.iter().find(|s| s.output == *r).map(|s| s.id));
            match (gated.next(), gated.next()) {
                (Some(silu), None) => Ok((mul.id, silu)),
                _ => Err(format!(
                    "a gated fold's multiply (node {}) reads no single block of its silu \
                     (source op {activation})",
                    mul.id.index()
                )),
            }
        })
        .collect()
}

/// A route's steps on the graph, by role.
#[derive(Clone, Debug)]
struct RouteNodes {
    top_k: SubtileId,
    argsort: SubtileId,
    pre: Option<SubtileId>,
    gather: SubtileId,
    tail: Vec<Option<SubtileId>>,
}

/// A MoE program's steps on the graph, by role.
#[derive(Clone, Debug)]
enum MoeNodes {
    Route(RouteNodes),
    GateUp {
        act: SubtileId,
        gate: SubtileId,
        up: SubtileId,
        sort: SubtileId,
    },
    Down {
        combine: SubtileId,
        down: SubtileId,
        sort: SubtileId,
    },
}

impl MoeNodes {
    /// ⭐ THE GRAPH TENSORS THE PROGRAM BINDS, each off the step that states it, and the ones it
    /// writes — with its driver.
    fn tensors<F: RopeForm>(
        &self,
        ir: &SubtileIR<F>,
        program: MoeProgram,
    ) -> Result<(SubtileId, MoeTensors, Vec<TensorRegion>), String> {
        use RoutedOperand as O;
        let node = |id: SubtileId| &ir.nodes[id.index()];
        let input = |id: SubtileId, k: usize| {
            node(id).inputs.get(k).copied().ok_or_else(|| {
                format!(
                    "{:?} (node {}) states no operand {k}",
                    node(id).op,
                    id.index()
                )
            })
        };
        // A bank's bundle and the scales its weight type places
        // (`scratchy_subtile::lower::ExpertWeight::scale_operand`).
        let bank = |op: RoutedOperand, id: SubtileId, t: &mut MoeTensors| {
            let SubOp::ExpertMatmul { weight, .. } = node(id).op else {
                return Err(format!("node {} is not an expert projection", id.index()));
            };
            t.operands.push((op, input(id, 2)?));
            if let Some(k) = weight.scale_operand() {
                t.scales.push((op, input(id, k)?));
            }
            Ok::<(), String>(())
        };
        let mut t = MoeTensors {
            operands: Vec::new(),
            scales: Vec::new(),
        };
        let (driver, writes) = match self {
            MoeNodes::Route(r) => {
                let MoeProgram::Route(g) = program else {
                    return Err(format!("a route's steps run {program:?}"));
                };
                let logits = match r.pre {
                    Some(pre) => input(pre, 0)?,
                    None => input(r.argsort, 0)?,
                };
                let row = match g.route.row {
                    RouterRow::SigmoidBias => {
                        let pre = r.pre.ok_or_else(|| {
                            "a corrected-sigmoid route states no RouteSigmoidBias".to_string()
                        })?;
                        input(pre, 1)?
                    }
                    RouterRow::ExpertScale => {
                        let scale = (r.tail.iter().flatten().copied())
                            .find(|s| matches!(node(*s).op, SubOp::RouteExpertScale { .. }))
                            .ok_or_else(|| {
                                "a scaled route states no RouteExpertScale".to_string()
                            })?;
                        input(scale, 2)?
                    }
                };
                let picks = node(r.top_k).output;
                let last = (r.tail.iter().rev().flatten().next()).unwrap_or(&r.gather);
                let scores = node(*last).output;
                t.operands.extend([
                    (O::RouterLogits, logits),
                    (O::RouterRow, row),
                    (O::Picks, picks),
                    (O::Scores, scores),
                ]);
                (r.top_k, vec![picks, scores])
            }
            MoeNodes::GateUp {
                act,
                gate,
                up,
                sort,
            } => {
                t.operands.push((O::X, input(*sort, 0)?));
                if program.operands().contains(&O::Picks) {
                    t.operands.push((O::Picks, input(*sort, 1)?));
                }
                bank(O::Gate, *gate, &mut t)?;
                bank(O::Up, *up, &mut t)?;
                let out = node(*act).output;
                t.operands.push((O::Act, out));
                (*act, vec![out])
            }
            MoeNodes::Down {
                combine,
                down,
                sort,
            } => {
                t.operands.push((O::Act, input(*down, 0)?));
                t.operands.push((O::Picks, input(*sort, 1)?));
                t.operands.push((O::Scores, input(*combine, 1)?));
                bank(O::Down, *down, &mut t)?;
                let out = node(*combine).output;
                t.operands.push((O::Out, out));
                (*combine, vec![out])
            }
        };
        Ok((driver, t, writes))
    }
}

/// A MoE program to mint: its program at one expert a trip, and its steps.
struct MoePlan {
    program: MoeProgram,
    nodes: MoeNodes,
}

impl MoePlan {
    /// The route `nodes` computes: each stage off the step that states it.
    fn route<F: RopeForm>(ir: &SubtileIR<F>, nodes: RouteNodes) -> Result<Self, String> {
        let op = |id: SubtileId| &ir.nodes[id.index()].op;
        let stage = |s: usize| nodes.tail.get(s).copied().flatten();
        let scale_at = |s: usize| {
            stage(s).and_then(|id| match *op(id) {
                SubOp::RouteScale { scale } => Some(scale),
                _ => None,
            })
        };
        let expert_scale = stage(2).is_some();
        let row = match (nodes.pre.map(op), expert_scale) {
            (Some(SubOp::RouteSigmoidBias { .. }), false) => RouterRow::SigmoidBias,
            (None, true) => RouterRow::ExpertScale,
            (pre, expert_scale) => {
                return Err(format!(
                    "a route keyed by {pre:?}, {} a per-expert scale, reads no one router row \
                     `moe_route` takes",
                    if expert_scale { "with" } else { "without" }
                ));
            }
        };
        let norm = match stage(1).map(op) {
            None => PickNorm::Unstated,
            Some(SubOp::RouteSoftmax) => PickNorm::Softmax,
            Some(SubOp::RouteRenorm) => PickNorm::BySum,
            Some(other) => return Err(format!("a route normalizes its picks by {other:?}")),
        };
        let SubOp::RouteTopK { k } = *op(nodes.top_k) else {
            return Err("a route's driver is not its top-k".to_string());
        };
        let logits = match nodes.pre {
            Some(pre) => ir.nodes[pre.index()].inputs.first(),
            None => ir.nodes[nodes.argsort.index()].inputs.first(),
        }
        .ok_or_else(|| "a route's keys read no logits".to_string())?;
        let program = MoeProgram::Route(RouteGeometry {
            tokens: ir.nodes[nodes.top_k.index()].output.region.rows.len(),
            experts: logits.region.cols.len(),
            top_k: k.get(),
            route: Route {
                row,
                scale: scale_at(0),
                norm,
                last_scale: scale_at(3),
            },
        });
        Ok(MoePlan {
            program,
            nodes: MoeNodes::Route(nodes),
        })
    }
}

/// A distinct MoE program, minted once: at its trip width, its kernel's parameters, its compiler
/// buffers' shapes and load constants, and — once inserted — their sources.
struct Minted {
    /// The program as its steps state it, at one expert a trip.
    stated: MoeProgram,
    /// The program at its trip width ([`ExpertGeometry::walk`]).
    program: MoeProgram,
    parameters: scratchy_triton_splice::RoutedParameters,
    consts: Vec<(TensorShape, crate::wiring::LoadConst)>,
    buffers: Vec<TensorId>,
}

impl Minted {
    /// `stated` at its trip width: an expert program at its half's walk
    /// ([`ExpertGeometry::walk`]), read from `walks` where the half's other program priced it.
    fn of(
        stated: MoeProgram,
        walks: &mut Vec<(ExpertGeometry, ExpertGroup)>,
    ) -> Result<Self, String> {
        let program = match stated {
            MoeProgram::Route(_) => stated,
            MoeProgram::GateUp(g, _) | MoeProgram::Down(g, _) => {
                let group = match walks.iter().find(|(w, _)| *w == g) {
                    Some(&(_, group)) => group,
                    None => {
                        let group = g.walk()?;
                        walks.push((g, group));
                        group
                    }
                };
                stated.at_group(group)
            }
        };
        Ok(Minted {
            stated,
            program,
            parameters: program.parameters()?,
            consts: compiler_buffer_consts(program)?,
            buffers: Vec::new(),
        })
    }
}

/// ⭐ A PROGRAM'S COMPILER BUFFERS AS ITS CALLER STAGES THEM — each buffer the kernel of `program`
/// appended to its parameters, in their order, as the graph's source shape and its load constant,
/// at the frame the door reads that parameter at (the kernel's own region of it).
/// [`NodeFolds::mint`] inserts these; a test that runs the kernel on its own stages the same.
pub fn compiler_buffer_consts(
    program: MoeProgram,
) -> Result<Vec<(TensorShape, crate::wiring::LoadConst)>, String> {
    use ktir_superdsc::emit::lower_ktir_to_superdsc as lk;
    let node =
        (program.kernel().and_then(|k| k.program())).map_err(|e| format!("{program:?}: {e}"))?;
    let regions = lk::regions(&node).map_err(|e| format!("{e:?}"))?;
    let frame = |param: usize| -> Result<(u32, u32), String> {
        let tid = node
            .bindings
            .get(param)
            .ok_or_else(|| format!("{program:?}'s kernel has no parameter {param}"))?
            .get();
        regions
            .iter()
            .find(|r| r.tid == tid)
            .map(|r| (r.v_rows.get(), r.v_cols.get()))
            .ok_or_else(|| format!("{program:?}'s parameter {param} states no region"))
    };
    (program.parameters()?.iter().enumerate())
        .filter_map(|(at, p)| match p {
            RoutedParameter::Compiler(b) => Some((at, b)),
            RoutedParameter::Operand(_) | RoutedParameter::Scale(_) => None,
        })
        .map(|(at, b)| {
            let (rows, cols) = frame(at)?;
            Ok((
                TensorShape {
                    rows: Extent::lit(rows),
                    cols: Extent::lit(cols),
                },
                crate::wiring::LoadConst::CompilerBuffer {
                    contents: b.contents(),
                    rows,
                    cols,
                },
            ))
        })
        .collect()
}

/// ⭐ A MoE BLOCK, AS THE TAPE STATES IT — the ops of the construct one of its steps was expanded
/// from ([`LoweredDecode::op_expansion`]), each read for the fact it states.
struct Block<'t, E: EmbedState, F: RopeForm> {
    tape: &'t LoweredDecode<E>,
    ir: &'t SubtileIR<F>,
}

impl<E: EmbedState, F: RopeForm> Block<'_, E, F> {
    /// The ops of the construct op `i` was expanded from.
    fn group(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        let g = self
            .tape
            .op_expansion
            .get(i)
            .copied()
            .flatten()
            .map(|e| e.id);
        (0..self.tape.input.ops.len())
            .filter(move |&j| g.is_some() && self.tape.op_expansion[j].map(|e| e.id) == g)
    }

    /// The one `ExpertSort` of op `i`'s block.
    fn sort(&self, i: usize) -> Result<usize, String> {
        let sorts: Vec<usize> = (self.group(i))
            .filter(|&j| matches!(self.tape.input.ops[j].op, SubOp::ExpertSort { .. }))
            .collect();
        match sorts.as_slice() {
            [one] => Ok(*one),
            other => Err(format!(
                "the block of source op {i} states {} expert sort(s), not one",
                other.len()
            )),
        }
    }

    /// ⭐ THE EXPERT HALF OF OP `i`'S BLOCK — read off the block's own ops: the sort's experts and
    /// top-k, each projection's weight type, the up projection's width (the one every expert body
    /// has), the activation, and the combine's width and rows.
    fn experts(&self, i: usize) -> Result<ExpertGeometry, String> {
        let (mut experts, mut top_k, mut inter, mut hidden, mut act, mut tokens) =
            (None, None, None, None, None, None);
        let (mut gate, mut up, mut down) = (None, None, None);
        for j in self.group(i) {
            match self.tape.input.ops[j].op {
                SubOp::ExpertSort { experts: e, k, .. } => {
                    (experts, top_k) = (Some(e.get()), Some(k.get()));
                }
                SubOp::ExpertMatmul {
                    proj, n, weight, ..
                } => match proj {
                    ExpertProj::Gate => gate = Some(weight),
                    ExpertProj::Up => (up, inter) = (Some(weight), Some(n)),
                    ExpertProj::Down => down = Some(weight),
                },
                SubOp::ExpertGatedAct { act: a } => act = Some(a),
                SubOp::ExpertCombine { hidden: h, shared } => {
                    if let Some(width) = shared.0 {
                        return Err(format!(
                            "the block's combine adds a shared expert {width} wide, which \
                             `kernels/moe.py` does not compute"
                        ));
                    }
                    hidden = Some(h);
                    let combine = (self.ir.op_output.get(j))
                        .and_then(|t| (self.ir.nodes.iter()).find(|n| n.output.tensor == *t));
                    tokens = combine.map(|n| n.output.region.rows.len());
                }
                _ => {}
            }
        }
        let missing = |what: &str| format!("the block of source op {i} states no {what}");
        Ok(ExpertGeometry {
            tokens: tokens.ok_or_else(|| missing("combine on the graph"))?,
            hidden: hidden.ok_or_else(|| missing("combine"))?,
            inter: inter.ok_or_else(|| missing("up projection"))?,
            experts: experts.ok_or_else(|| missing("sort"))?,
            top_k: top_k.ok_or_else(|| missing("sort"))?,
            act: act.ok_or_else(|| missing("gated activation"))?,
            banks: RoutedBanks {
                gate: gate.ok_or_else(|| missing("gate projection"))?,
                up: up.ok_or_else(|| missing("up projection"))?,
                down: down.ok_or_else(|| missing("down projection"))?,
            },
        })
    }
}

/// A fold's program, by the source ops it reads past its driver's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Command {
    /// `silu(gate) * up`: the absorbed `silu` op.
    SiluMul { activation: usize },
    /// A routing: its argsort, its key step, its gather and its score stages.
    Route {
        sort: usize,
        pre: Option<usize>,
        gather: usize,
        tail: [Option<usize>; ROUTE_TAIL_STAGES],
    },
    /// An expert activation: its gate and up projections.
    GateUp { gate: usize, up: usize },
    /// An expert combine: its down projection (the unsort it absorbs reads the sort's pairs back
    /// into token order, which the program's per-token combine is already in).
    Down { down: usize },
}

impl Command {
    /// Every fold the tape's steps drive, by the source op of its driver.
    fn all(
        folds: &TapeFolds<SpyreFusion>,
        source_ops: &BTreeMap<SlotId, usize>,
    ) -> Result<Vec<(usize, Self)>, String> {
        let drivers: BTreeSet<SlotId> = folds.fusions().map(|(driver, _)| driver).collect();
        let op = |slot: SlotId, what: &str| {
            source_ops
                .get(&slot)
                .copied()
                .ok_or_else(|| format!("a fold's {what} computes no source op"))
        };
        let mut all = Vec::new();
        for driver in drivers {
            let fusion = match folds.role(driver) {
                StepRole::Drives(fusion) => fusion,
                StepRole::Kept | StepRole::Absorbed { .. } | StepRole::Epilogue { .. } => continue,
            };
            all.push((op(driver, "driver")?, Self::of(fusion, op)?));
        }
        Ok(all)
    }

    /// The program a fold of `fusion` is, its slots read as source ops.
    fn of(
        fusion: &Fusion<SpyreFusion>,
        op: impl Fn(SlotId, &str) -> Result<usize, String>,
    ) -> Result<Self, String> {
        match (fusion.kernel, fusion.shape) {
            (
                SpyreFusion::SiluMul,
                FusedShape::Gated {
                    activation,
                    gate: None,
                    up: None,
                },
            ) => Ok(Self::SiluMul {
                activation: op(activation, "activation")?,
            }),
            (
                SpyreFusion::MoeRoute,
                FusedShape::Route {
                    sort,
                    pre,
                    gather,
                    tail,
                },
            ) => {
                let mut stages = [None; ROUTE_TAIL_STAGES];
                for (at, t) in tail.into_iter().enumerate() {
                    stages[at] = t.map(|s| op(s, "score stage")).transpose()?;
                }
                Ok(Self::Route {
                    sort: op(sort, "argsort")?,
                    pre: pre.map(|p| op(p, "key step")).transpose()?,
                    gather: op(gather, "gather")?,
                    tail: stages,
                })
            }
            (SpyreFusion::MoeGateUp, FusedShape::ExpertGated { gate, up }) => Ok(Self::GateUp {
                gate: op(gate, "gate projection")?,
                up: op(up, "up projection")?,
            }),
            (SpyreFusion::MoeDown, FusedShape::ExpertCombined { down, .. }) => Ok(Self::Down {
                down: op(down, "down projection")?,
            }),
            (kernel, shape) => Err(format!(
                "the fold pass returned {kernel:?} as {shape:?}, which no Spyre program computes"
            )),
        }
    }
}

/// The nodes of a graph that write each source op's output tensor.
struct Writers {
    by_op: Vec<Vec<SubtileId>>,
}

impl Writers {
    fn of<F: RopeForm>(ir: &SubtileIR<F>) -> Self {
        let op_of: BTreeMap<TensorId, usize> = (ir.op_output.iter().enumerate())
            .map(|(op, t)| (*t, op))
            .collect();
        let mut by_op = vec![Vec::new(); ir.op_output.len()];
        for node in &ir.nodes {
            if let Some(&op) = op_of.get(&node.output.tensor) {
                by_op[op].push(node.id);
            }
        }
        Self { by_op }
    }

    fn of_op(&self, op: usize) -> impl Iterator<Item = SubtileId> + '_ {
        self.by_op.get(op).into_iter().flatten().copied()
    }

    /// The one node writing `op`'s output: a MoE program's steps are each one node.
    fn only(&self, op: usize, what: &str) -> Result<SubtileId, String> {
        match self.by_op.get(op).map(Vec::as_slice) {
            Some([node]) => Ok(*node),
            Some(nodes) => Err(format!(
                "{what} (source op {op}) is written by {} node(s), not one",
                nodes.len()
            )),
            None => Err(format!("{what} (source op {op}) is no op of the graph")),
        }
    }
}
