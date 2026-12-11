// SPDX-License-Identifier: Apache-2.0

//! THE MoE KERNEL THROUGH THE FRONT END AND THE EMULATOR: `kernels/moe.py`'s entry points — the
//! gathered and the persistent form of each route — against an f64 model of the tape's MoE block
//! (each routing `SubOp`'s doc, `subtile_ir.rs`).
//!
//! The weights are drawn as the CHECKPOINT's arrays (`gate_up_proj [E, 2I, H]`, `down_proj
//! [E, H, I]`, and the route's `[E]` row: `per_expert_scale` or the correction bias) and bound as
//! the tape's sources state them: the gate and up banks `[E·I, H]` (each expert's rows of
//! `gate_up_proj`, the gate's then the up's), the down bank `[E·H, I]` and the `[1, E]` row. The
//! f64 model reads the checkpoint arrays.

use std::collections::HashMap;

use ktir_core::arena::Arena;
use ktir_core::dtypes::DType;
use ktir_core::ir::IRFunction;
use triton_frontend::codegen::{self, ArgSpec, KernelSpec};
use triton_frontend::opt;
use triton_frontend::semantic::Val;
use triton_frontend::target::Target;

const SRC: &str = include_str!("../../../../kernels/moe.py");

#[derive(Clone, Copy)]
struct Geometry {
    tokens: usize,
    h: usize,
    i: usize,
    e: usize,
    k: usize,
}

/// The kernel's form, with the constexpr only the persistent one takes: `GROUP`, the experts it
/// walks a trip.
#[derive(Clone, Copy)]
enum Entry {
    Gathered,
    Persistent { group: usize },
}

/// The persistent entry one expert a trip.
const PERSISTENT: Entry = Entry::Persistent { group: 1 };

/// The block's route and its experts' activation: the pairs `kernels/moe.py` has an entry for.
#[derive(Clone, Copy)]
enum Block {
    /// `RouteScale` (a softmax temperature) → `RouteSoftmax` over the picks → `RouteExpertScale`,
    /// gelu experts.
    ScaledSoftmax,
    /// `RouteSigmoidBias` — the picks ordered by sigmoid plus bias, scored by the sigmoid alone —
    /// then `RouteRenorm` and `RouteScale` where the tape states each.
    CorrectedSigmoid {
        renorm: Renorm,
        scale: Option<f64>,
        act: Act,
    },
}

/// Whether the tape states `RouteRenorm`: the picks' scores divided by their sum.
#[derive(Clone, Copy, PartialEq)]
enum Renorm {
    Unstated,
    BySum,
}

/// `ExpertGatedAct`'s activation.
#[derive(Clone, Copy)]
enum Act {
    Gelu,
    Silu,
}

impl Block {
    fn kernel(self, entry: Entry) -> &'static str {
        match (self, entry) {
            (Block::ScaledSoftmax, Entry::Gathered) => "moe_gathered",
            (Block::ScaledSoftmax, Entry::Persistent { .. }) => "moe_persistent",
            (Block::CorrectedSigmoid { .. }, Entry::Gathered) => "moe_gathered_corrected_sigmoid",
            (Block::CorrectedSigmoid { .. }, Entry::Persistent { .. }) => {
                "moe_persistent_corrected_sigmoid"
            }
        }
    }

    /// The entry's pointer parameters, in its order: the sixth is the route's `[1, E]` row.
    fn ptrs(self) -> [&'static str; 7] {
        let row = match self {
            Block::ScaledSoftmax => "per_expert_scale",
            Block::CorrectedSigmoid { .. } => "correction_bias",
        };
        ["x", "router_logits", "gate", "up", "down", row, "out"]
    }

    /// The route's constexprs, as the splice binds them.
    fn constexprs(self) -> Vec<(&'static str, Val)> {
        match self {
            Block::ScaledSoftmax => vec![("ROUTE_SCALE", Val::Float(ROUTE_SCALE))],
            Block::CorrectedSigmoid { renorm, scale, act } => vec![
                ("RENORM", Val::Int(i128::from(renorm == Renorm::BySum))),
                ("ROUTE_SCALE", Val::Float(scale.unwrap_or(1.0))),
                (
                    "ACT",
                    Val::Str(
                        match act {
                            Act::Silu => "silu",
                            Act::Gelu => "gelu",
                        }
                        .to_string(),
                    ),
                ),
            ],
        }
    }

    fn act(self) -> Act {
        match self {
            Block::ScaledSoftmax => Act::Gelu,
            Block::CorrectedSigmoid { act, .. } => act,
        }
    }
}

/// The scaled-softmax route's `RouteScale` constant (a softmax temperature), as the op states it.
const ROUTE_SCALE: f64 = 0.25;

fn spec(entry: Entry, block: Block, g: Geometry) -> KernelSpec {
    let mut signature = HashMap::new();
    for p in block.ptrs() {
        signature.insert(
            p.to_string(),
            ArgSpec::parse("*fp16").expect("pointer spec"),
        );
    }
    let mut constexprs = HashMap::new();
    for (k, v) in [
        ("TOKENS", g.tokens),
        ("H", g.h),
        ("I", g.i),
        ("E", g.e),
        ("TOP_K", g.k),
    ] {
        signature.insert(
            k.to_string(),
            ArgSpec::parse("constexpr").expect("constexpr"),
        );
        constexprs.insert(k.to_string(), Val::Int(v as i128));
    }
    for (k, v) in block.constexprs() {
        signature.insert(
            k.to_string(),
            ArgSpec::parse("constexpr").expect("constexpr"),
        );
        constexprs.insert(k.to_string(), v);
    }
    // The device's fp16 stick, as the splice binds it.
    signature.insert(
        "STICK".to_string(),
        ArgSpec::parse("constexpr").expect("constexpr"),
    );
    constexprs.insert(
        "STICK".to_string(),
        Val::Int(i128::from(<ktir_superdsc::superdsc_opspec::Fp16 as ktir_superdsc::superdsc_opspec::DataFormat>::ELEMS_PER_STICK)),
    );
    if let Entry::Persistent { group } = entry {
        signature.insert(
            "GROUP".to_string(),
            ArgSpec::parse("constexpr").expect("constexpr"),
        );
        constexprs.insert("GROUP".to_string(), Val::Int(group as i128));
    }
    KernelSpec {
        kernel: block.kernel(entry).to_string(),
        signature,
        constexprs,
        file: "moe.py".to_string(),
    }
}

/// The lowered kernel and the buffers the compiler appended to its parameters.
fn lowered(
    entry: Entry,
    block: Block,
    g: Geometry,
) -> (IRFunction<'static>, Vec<triton_ktir::ir::CompilerBuffer>) {
    let mut tt = codegen::compile(SRC, &spec(entry, block, g), Target::spyre())
        .unwrap_or_else(|e| panic!("codegen refused the kernel: {e}"));
    opt::make_ttir(&mut tt).unwrap_or_else(|e| panic!("make_ttir refused: {e}"));
    let mut m =
        triton_ktir::from_ttir::convert(&tt).unwrap_or_else(|e| panic!("from_ttir refused: {e}"));
    triton_ktir::make_ktir(&mut m, &[1]).unwrap_or_else(|e| panic!("make_ktir refused: {e}"));
    triton_ktir::passes::to_ktir::run(&mut m, &[1])
        .unwrap_or_else(|e| panic!("to_ktir refused: {e}"));
    let f = triton_ktir::passes::to_ktir_emit::lower(&m, Arena::global())
        .unwrap_or_else(|e| panic!("to_ktir_emit refused: {e}"));
    (f, m.compiler_buffers.clone())
}

/// Round to f16 through the emulator's own codec.
fn f16(v: f64) -> f64 {
    let b = ktir_core::codec::encode(&[v as f32], DType::F16);
    ktir_core::codec::decode(&b, 1, DType::F16)[0] as f64
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self, scale: f64) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((self.0 >> 11) as f64) / ((1u64 << 53) as f64);
        f16((2.0 * u - 1.0) * scale)
    }
    fn fill(&mut self, n: usize, scale: f64) -> Vec<f64> {
        (0..n).map(|_| self.next(scale)).collect()
    }
}

/// One draw, in checkpoint order.
struct Checkpoint {
    g: Geometry,
    x: Vec<f64>,
    logits: Vec<f64>,
    gate_up_proj: Vec<f64>,
    down_proj: Vec<f64>,
    per_expert_scale: Vec<f64>,
    /// The corrected-sigmoid route's bias: as wide as the sigmoids it is added to, so it decides
    /// picks the sigmoids alone would not make.
    correction_bias: Vec<f64>,
}

impl Checkpoint {
    fn draw(g: Geometry, seed: u64) -> Self {
        let mut r = Lcg(seed);
        Self {
            g,
            x: r.fill(g.tokens * g.h, 1.0),
            logits: r.fill(g.tokens * g.e, 3.0),
            gate_up_proj: r.fill(g.e * 2 * g.i * g.h, 1.0 / (g.h as f64).sqrt()),
            down_proj: r.fill(g.e * g.h * g.i, 1.0 / (g.i as f64).sqrt()),
            per_expert_scale: (0..g.e).map(|_| r.next(1.0).abs() + 0.5).collect(),
            correction_bias: r.fill(g.e, 1.0),
        }
    }

    /// One `[E·I, H]` bank of `gate_up_proj`: each expert's `I` rows from row `first` of its
    /// `2I` (the gate's at 0, the up's at `I`), the rows the tape's gate or up source holds.
    fn bank(&self, first: usize) -> Vec<f64> {
        let Geometry { h, i, e, .. } = self.g;
        (0..e)
            .flat_map(|ex| {
                let at = (ex * 2 * i + first) * h;
                self.gate_up_proj[at..at + i * h].iter().copied()
            })
            .collect()
    }
}

fn gelu_tanh(x: f64) -> f64 {
    0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `RouteSigmoidBias`'s key — the sigmoid plus the expert's bias — at the kernel's precision:
/// the exponential in f32, then each step rounded to f16 as the emulator rounds it. The picks are
/// a comparison of these values, so two experts that tie at this precision tie here.
fn key(logit: f64, bias: f64) -> f64 {
    let r = |v: f32| f16(f64::from(v)) as f32;
    let e = r((-(logit as f32)).exp());
    let sig = r(1.0 / r(1.0 + e));
    f64::from(r(sig + bias as f32))
}

/// What [`reference`] computes: the block, or a control that must land far from it.
#[derive(Clone, Copy, PartialEq)]
enum Model {
    Block,
    /// Every selected expert moved to its neighbour.
    NeighbourExperts,
    /// The corrected-sigmoid route's picks ordered by the sigmoids alone.
    BiasLeftOut,
}

/// The `k` picks of `keys` in `torch.topk`'s order: descending, ties to the lower index — the
/// tape states no tie rule, and this is the reference kernel's.
fn top_k(keys: &[f64], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by(|&a, &b| keys[b].total_cmp(&keys[a]));
    order.truncate(k);
    order
}

/// The f64 model of the tape's block off the CHECKPOINT arrays. The scaled-softmax route: the top
/// `k` of the logits the kernel is handed (the f16 ones); their logits times `ROUTE_SCALE`, a
/// softmax over the `k`, each weight times its expert's `per_expert_scale`. The corrected-sigmoid
/// route: the top `k` of [`key`]; each pick's own sigmoid, divided by the picks' sum where the
/// tape states `RouteRenorm`, times `RouteScale`'s constant where it states one. Then
/// Σ_slot w · down_e(act(x·gate_e) ⊙ (x·up_e)) in slot order.
fn reference(c: &Checkpoint, block: Block, model: Model) -> Vec<f64> {
    let Geometry { tokens, h, i, e, k } = c.g;
    let shift = usize::from(model == Model::NeighbourExperts);
    let mut out = vec![0.0; tokens * h];
    for t in 0..tokens {
        let l: Vec<f64> = ktir_core::codec::f16_units_to_f32(&ktir_core::codec::f32_to_f16_units(
            &c.logits[t * e..(t + 1) * e]
                .iter()
                .map(|&v| v as f32)
                .collect::<Vec<_>>(),
        ))
        .into_iter()
        .map(f64::from)
        .collect();
        let (chosen, weights): (Vec<usize>, Vec<f64>) = match block {
            Block::ScaledSoftmax => {
                let chosen = top_k(&l, k);
                let s: Vec<f64> = chosen.iter().map(|&x| l[x] * ROUTE_SCALE).collect();
                let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let ex: Vec<f64> = s.iter().map(|v| (v - m).exp()).collect();
                let total: f64 = ex.iter().sum();
                let weights = chosen
                    .iter()
                    .zip(&ex)
                    .map(|(&sel, v)| v / total * c.per_expert_scale[sel])
                    .collect();
                (chosen, weights)
            }
            Block::CorrectedSigmoid { renorm, scale, .. } => {
                let keys: Vec<f64> = (0..e)
                    .map(|x| match model {
                        Model::BiasLeftOut => key(l[x], 0.0),
                        Model::Block | Model::NeighbourExperts => key(l[x], c.correction_bias[x]),
                    })
                    .collect();
                let chosen = top_k(&keys, k);
                let scores: Vec<f64> = chosen.iter().map(|&x| sigmoid(l[x])).collect();
                let total: f64 = match renorm {
                    Renorm::BySum => scores.iter().sum(),
                    Renorm::Unstated => 1.0,
                };
                let weights = scores
                    .iter()
                    .map(|v| v / total * scale.unwrap_or(1.0))
                    .collect();
                (chosen, weights)
            }
        };
        let xr = &c.x[t * h..(t + 1) * h];
        for (&sel, &w) in chosen.iter().zip(&weights) {
            let ex = (sel + shift) % e;
            let mut act = vec![0.0; i];
            for (ii, a) in act.iter_mut().enumerate() {
                let (mut gs, mut us) = (0.0, 0.0);
                for (hh, xv) in xr.iter().enumerate() {
                    gs += xv * c.gate_up_proj[(ex * 2 * i + ii) * h + hh];
                    us += xv * c.gate_up_proj[(ex * 2 * i + i + ii) * h + hh];
                }
                *a = us
                    * match block.act() {
                        Act::Gelu => gelu_tanh(gs),
                        Act::Silu => silu(gs),
                    };
            }
            for hh in 0..h {
                let d: f64 = act
                    .iter()
                    .enumerate()
                    .map(|(ii, a)| a * c.down_proj[(ex * h + hh) * i + ii])
                    .sum();
                out[t * h + hh] += w * d;
            }
        }
    }
    out
}

/// Each of `groups` groups of `[rows, cols]` row-major elements at the head of a `[rows_to,
/// cols_to]` group, the rest zero.
fn padded(
    v: &[f64],
    groups: usize,
    [rows, cols]: [usize; 2],
    [rows_to, cols_to]: [usize; 2],
) -> Vec<f64> {
    let mut out = vec![0.0; groups * rows_to * cols_to];
    for gr in 0..groups {
        for r in 0..rows {
            let src = (gr * rows + r) * cols;
            let dst = (gr * rows_to + r) * cols_to;
            out[dst..dst + cols].copy_from_slice(&v[src..src + cols]);
        }
    }
    out
}

/// The kernel bound at the intermediate `inter` (at least the checkpoint's), over the checkpoint's
/// banks with each expert's rows widened to it by zeros: the gate and up rows, the down columns.
fn executed_at(entry: Entry, block: Block, c: &Checkpoint, inter: usize) -> Vec<f64> {
    use ktir_emulator::interpreter::Arg;
    use ktir_emulator::latency::HardwareConfig;
    let g = Geometry { i: inter, ..c.g };
    let (f, compiler_buffers) = lowered(entry, block, g);
    let params: Vec<ktir_core::ir::Ssa> = f.arguments.iter().map(|(s, _)| *s).collect();
    let f16b = |v: &[f64]| {
        ktir_core::codec::encode(&v.iter().map(|&a| a as f32).collect::<Vec<_>>(), DType::F16)
    };
    let i = c.g.i;
    let gate_up = |first| padded(&c.bank(first), g.e, [i, g.h], [inter, g.h]);
    let down = padded(&c.down_proj, g.e, [g.h, i], [g.h, inter]);
    let router_row = match block {
        Block::ScaledSoftmax => &c.per_expert_scale,
        Block::CorrectedSigmoid { .. } => &c.correction_bias,
    };
    let mut bound: Vec<(Vec<u8>, Vec<usize>, DType)> = vec![
        (f16b(&c.x), vec![g.tokens, g.h], DType::F16),
        (f16b(&c.logits), vec![g.tokens, g.e], DType::F16),
        (f16b(&gate_up(0)), vec![g.e, g.i * g.h], DType::F16),
        (f16b(&gate_up(i)), vec![g.e, g.i * g.h], DType::F16),
        (f16b(&down), vec![g.e, g.h * g.i], DType::F16),
        (f16b(router_row), vec![1, g.e], DType::F16),
        (
            f16b(&vec![0.0; g.tokens * g.h]),
            vec![g.tokens, g.h],
            DType::F16,
        ),
    ];
    // The compiler's own index buffers (`spill_gather_indices`), from its list.
    bound.extend(
        compiler_buffers
            .iter()
            .map(triton_numeric::bound_compiler_buffer),
    );
    assert_eq!(
        bound.len(),
        params.len(),
        "every parameter is bound, each exactly once"
    );
    let args: Vec<(ktir_core::ir::Ssa, Arg)> = params
        .iter()
        .zip(bound)
        .map(|(&ssa, (data, shape, dtype))| (ssa, Arg::TensorBytes { data, shape, dtype }))
        .collect();
    let (raw, _latency) = ktir_emulator::interpreter::execute_function_with_latency(
        &f,
        &args,
        HardwareConfig::default(),
    )
    .unwrap_or_else(|e| panic!("the emulator refused the kernel: {e}"));
    raw.get(&params[6])
        .expect("`out` is written")
        .data
        .iter()
        .map(|&v| v as f64)
        .collect()
}

fn worst(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0f64, |a, v| a.max(v.abs())).max(1e-3);
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / scale)
        .fold(0.0, f64::max)
}

/// THE TOLERANCE, from the kernel's arithmetic: products, contraction results and the gelu are
/// rounded to f16 (relative step 2^-11) through about four roundings in sequence, so a few 1e-3 of
/// the output scale is the expected error; 2e-2 is an order of magnitude over it and an order of
/// magnitude under the control's distance (asserted ≥ 10×).
const TOLERANCE: f64 = 2e-2;

fn check(entry: Entry, g: Geometry, seed: u64) {
    check_at(entry, g, g.i, seed);
}

/// [`check`] with the kernel bound at the intermediate `inter` over zero-widened banks
/// ([`executed_at`]), against the reference at the checkpoint's own.
fn check_at(entry: Entry, g: Geometry, inter: usize, seed: u64) {
    check_block(entry, Block::ScaledSoftmax, g, inter, seed);
}

/// The entry `block` names, bound at the intermediate `inter`, against the reference and its
/// controls: the neighbour experts and, for the corrected-sigmoid route, the bias left out.
fn check_block(entry: Entry, block: Block, g: Geometry, inter: usize, seed: u64) {
    let c = Checkpoint::draw(g, seed);
    let got = executed_at(entry, block, &c, inter);
    let err = worst(&got, &reference(&c, block, Model::Block));
    let control = worst(&got, &reference(&c, block, Model::NeighbourExperts));
    let group = match entry {
        Entry::Gathered => String::new(),
        Entry::Persistent { group } => format!(" GROUP={group}"),
    };
    println!(
        "{} T={} H={} I={} (bound {inter}) E={} K={}{group}: worst {err:.3e}, control {control:.3e}",
        block.kernel(entry),
        g.tokens,
        g.h,
        g.i,
        g.e,
        g.k
    );
    assert!(
        err < TOLERANCE,
        "differs from the reference by {err:.3e} of the output scale"
    );
    assert!(
        control > 10.0 * TOLERANCE,
        "the control is only {control:.3e} away"
    );
    if let Block::CorrectedSigmoid { .. } = block {
        let unbiased = worst(&got, &reference(&c, block, Model::BiasLeftOut));
        println!("  the bias left out: {unbiased:.3e}");
        assert!(
            unbiased > 10.0 * TOLERANCE,
            "the picks ordered without the bias are only {unbiased:.3e} away"
        );
    }
}

/// The small geometry: TOP_K = 8 is Triton's gather floor.
const SMALL: Geometry = Geometry {
    tokens: 1,
    h: 128,
    i: 64,
    e: 16,
    k: 8,
};

#[test]
fn gathered_one_token() {
    check(Entry::Gathered, SMALL, 1);
}

/// Below the gather floor: the two picks ride one 8-row gather group whose six pad slots weigh 0.
#[test]
fn gathered_top2() {
    check(Entry::Gathered, Geometry { k: 2, ..SMALL }, 7);
}

/// Top-2 past the gathered form's tokens: the persistent form's route needs no gather.
#[test]
fn persistent_top2() {
    check(
        PERSISTENT,
        Geometry {
            tokens: 8,
            k: 2,
            ..SMALL
        },
        8,
    );
}

/// An intermediate bound wider than the checkpoint's, over banks widened by zeros: the pad lanes'
/// gate and up are 0, so their activation is gelu(0)·0 = 0, and the down's pad columns meet only
/// those zeros — the block's output is the checkpoint's.
#[test]
fn gathered_padded_intermediate() {
    check_at(Entry::Gathered, SMALL, 2 * SMALL.i, 9);
}

/// The persistent form over the same widened banks — at eight experts, top-2, so its three whole
/// `[E, H, I]` banks fit the emulator's per-core LX at the doubled intermediate.
#[test]
fn persistent_padded_intermediate() {
    check_at(
        PERSISTENT,
        Geometry {
            tokens: 8,
            e: 8,
            k: 2,
            ..SMALL
        },
        2 * SMALL.i,
        10,
    );
}

#[test]
fn gathered_two_tokens() {
    check(Entry::Gathered, Geometry { tokens: 2, ..SMALL }, 2);
}

/// Every axis several sticks (H = 3, I = 2), within the emulator's per-core LX budget: it holds each
/// op's whole tile on one core, and the three gathered `[8, H, I]` blocks are resident together.
#[test]
fn gathered_multi_stick() {
    check(
        Entry::Gathered,
        Geometry {
            tokens: 1,
            h: 192,
            i: 128,
            e: 16,
            k: 8,
        },
        3,
    );
}

/// The persistent form at eight tokens.
#[test]
fn persistent_eight_tokens() {
    check(PERSISTENT, Geometry { tokens: 8, ..SMALL }, 4);
}

/// The persistent form four experts a trip: each trip's route rows against the lane column, its
/// three batched dots, and the four running sums summed after the walk.
#[test]
fn persistent_grouped_eight_tokens() {
    check(
        Entry::Persistent { group: 4 },
        Geometry { tokens: 8, ..SMALL },
        11,
    );
}

#[test]
fn persistent_sixteen_tokens() {
    check(
        PERSISTENT,
        Geometry {
            tokens: 16,
            ..SMALL
        },
        5,
    );
}

// ── fp8 banks: the splice's own spec, codes with a scale per output channel ───────────────────

/// Round to e4m3 through the emulator's own codec.
fn e4m3(v: f64) -> f64 {
    ktir_core::codec::e4m3_to_f32(ktir_core::codec::f32_to_e4m3(v as f32)) as f64
}

/// Each `width`-element row of `v` as `llm-compressor`'s dynamic per-channel fp8 stores it: the
/// row's f16 scale (its amax over e4m3's 448) and its codes, the row over that scale in e4m3.
fn quantized_rows(v: &[f64], width: usize) -> (Vec<f64>, Vec<f64>) {
    let mut codes = Vec::with_capacity(v.len());
    let mut scales = Vec::with_capacity(v.len() / width);
    for row in v.chunks_exact(width) {
        let amax = row.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        let s = f16((amax / 448.0).max(f64::MIN_POSITIVE));
        codes.extend(row.iter().map(|x| e4m3((x / s).clamp(-448.0, 448.0))));
        scales.push(s);
    }
    (codes, scales)
}

/// Each expert's `rows` rows of `width` from row `first` of its `2·rows` in `v` — the rows the tape's
/// gate or up source holds of a `gate_up_proj`-ordered array.
fn bank_rows(v: &[f64], e: usize, rows: usize, width: usize, first: usize) -> Vec<f64> {
    (0..e)
        .flat_map(|ex| {
            let at = (ex * 2 * rows + first) * width;
            v[at..at + rows * width].iter().copied()
        })
        .collect()
}

/// THE BLOCK WITH EVERY BANK fp8 (`ExpertWeight::Fp8Dynamic`), compiled at the splice's OWN spec
/// ([`scratchy_triton_splice::routed_block_kernel`]) and executed on the emulator: each bank bound
/// as its e4m3 codes and its f16 scale per output channel, against the f64 model over the weights
/// those codes and scales state (codes · scale), so the comparison is the kernel's arithmetic and
/// never the quantization's. The arguments are bound in the module's own parameter order
/// ([`triton_ktir::ir::Module::parameters`]).
fn check_fp8(g: Geometry, seed: u64) {
    use ktir_emulator::interpreter::Arg;
    use ktir_emulator::latency::HardwareConfig;
    use scratchy_subtile::lower::ExpertWeight::Fp8Dynamic;
    use triton_frontend::ttir::KernelArg;
    use triton_ktir::ir::Parameter;
    let rg = scratchy_triton_splice::RoutedBlockGeometry {
        tokens: g.tokens as u32,
        hidden: g.h as u32,
        inter: g.i as u32,
        experts: g.e as u32,
        top_k: g.k as u32,
        route: scratchy_triton_splice::Route::ScaledSoftmax {
            scale: ROUTE_SCALE as f32,
        },
        act: scratchy_subtile::subtile_ir::GatedAct::Gelu,
        group: scratchy_triton_splice::ExpertGroup::ONE,
        banks: scratchy_triton_splice::RoutedBanks {
            gate: Fp8Dynamic,
            up: Fp8Dynamic,
            down: Fp8Dynamic,
        },
    };
    let inter = rg.bound_inter().unwrap_or_else(|e| panic!("{e}")) as usize;
    let k = scratchy_triton_splice::routed_block_kernel(rg).unwrap_or_else(|e| panic!("{e}"));
    let mut tt = codegen::compile(k.src, &k.spec, Target::spyre())
        .unwrap_or_else(|e| panic!("codegen refused the kernel: {e}"));
    opt::make_ttir(&mut tt).unwrap_or_else(|e| panic!("make_ttir refused: {e}"));
    let mut m =
        triton_ktir::from_ttir::convert(&tt).unwrap_or_else(|e| panic!("from_ttir refused: {e}"));
    triton_ktir::make_ktir(&mut m, &[1]).unwrap_or_else(|e| panic!("make_ktir refused: {e}"));
    triton_ktir::passes::to_ktir::run(&mut m, &[1])
        .unwrap_or_else(|e| panic!("to_ktir refused: {e}"));
    let f = triton_ktir::passes::to_ktir_emit::lower(&m, Arena::global())
        .unwrap_or_else(|e| panic!("to_ktir_emit refused: {e}"));

    let mut c = Checkpoint::draw(g, seed);
    let (Geometry { h, i, e, .. }, t) = (g, g.tokens);
    let (gu_codes, gu_scales) = quantized_rows(&c.gate_up_proj, h);
    let (d_codes, d_scales) = quantized_rows(&c.down_proj, i);
    let dequantized = |codes: &[f64], scales: &[f64], width: usize| -> Vec<f64> {
        codes
            .chunks_exact(width)
            .zip(scales)
            .flat_map(|(row, s)| row.iter().map(move |q| q * s))
            .collect()
    };
    c.gate_up_proj = dequantized(&gu_codes, &gu_scales, h);
    c.down_proj = dequantized(&d_codes, &d_scales, i);

    let f16b = |v: &[f64]| {
        ktir_core::codec::encode(&v.iter().map(|&a| a as f32).collect::<Vec<_>>(), DType::F16)
    };
    let e4m3b = |v: &[f64]| -> Vec<u8> {
        v.iter()
            .map(|&a| ktir_core::codec::f32_to_e4m3(a as f32))
            .collect()
    };
    // Each expert's gate or up rows widened to the bound intermediate by zero codes (scale 1),
    // and the down's columns by zero codes.
    let gate_up = |first: usize| {
        let codes = padded(&bank_rows(&gu_codes, e, i, h, first), e, [i, h], [inter, h]);
        let scales = padded(
            &bank_rows(&gu_scales, e, i, 1, first),
            e,
            [i, 1],
            [inter, 1],
        );
        let scales = scales
            .iter()
            .enumerate()
            .map(|(r, &s)| if r % inter < i { s } else { 1.0 })
            .collect::<Vec<_>>();
        (codes, scales)
    };
    let down_codes = padded(&d_codes, e, [h, i], [h, inter]);
    let operand = |name: &str| -> (Vec<u8>, Vec<usize>, DType) {
        match name {
            "x" => (f16b(&c.x), vec![t, h], DType::F16),
            "router_logits" => (f16b(&c.logits), vec![t, e], DType::F16),
            "gate" => (e4m3b(&gate_up(0).0), vec![e, inter * h], DType::Fp8E4m3),
            "up" => (e4m3b(&gate_up(i).0), vec![e, inter * h], DType::Fp8E4m3),
            "down" => (e4m3b(&down_codes), vec![e, h * inter], DType::Fp8E4m3),
            "per_expert_scale" => (f16b(&c.per_expert_scale), vec![1, e], DType::F16),
            "out" => (f16b(&vec![0.0; t * h]), vec![t, h], DType::F16),
            other => panic!("moe.py states no operand `{other}`"),
        }
    };
    let scales = |name: &str| -> (Vec<u8>, Vec<usize>, DType) {
        match name {
            "gate" => (f16b(&gate_up(0).1), vec![e, inter], DType::F16),
            "up" => (f16b(&gate_up(i).1), vec![e, inter], DType::F16),
            "down" => (f16b(&d_scales), vec![e, h], DType::F16),
            other => panic!("moe.py states no group-scaled `{other}`"),
        }
    };
    let name = |ix: triton_frontend::ttir::ParamIx| {
        *Block::ScaledSoftmax
            .ptrs()
            .get(ix.0 as usize)
            .unwrap_or_else(|| panic!("moe.py's parameter {} is no pointer", ix.0))
    };
    let mut out_at = None;
    let bound: Vec<(Vec<u8>, Vec<usize>, DType)> = m
        .parameters()
        .enumerate()
        .map(|(at, p)| match p {
            Parameter::Kernel(KernelArg::Param(ix)) => {
                if name(ix) == "out" {
                    out_at = Some(at);
                }
                operand(name(ix))
            }
            Parameter::Kernel(KernelArg::Scale { of, .. }) => scales(name(of)),
            Parameter::Compiler(b) => triton_numeric::bound_compiler_buffer(&b),
        })
        .collect();
    let params: Vec<ktir_core::ir::Ssa> = f.arguments.iter().map(|(s, _)| *s).collect();
    assert_eq!(
        bound.len(),
        params.len(),
        "every parameter is bound, each exactly once"
    );
    let args: Vec<(ktir_core::ir::Ssa, Arg)> = params
        .iter()
        .zip(bound)
        .map(|(&ssa, (data, shape, dtype))| (ssa, Arg::TensorBytes { data, shape, dtype }))
        .collect();
    let (raw, _latency) = ktir_emulator::interpreter::execute_function_with_latency(
        &f,
        &args,
        HardwareConfig::default(),
    )
    .unwrap_or_else(|e| panic!("the emulator refused the kernel: {e}"));
    let got: Vec<f64> = raw
        .get(&params[out_at.expect("moe.py binds `out`")])
        .expect("`out` is written")
        .data
        .iter()
        .map(|&v| v as f64)
        .collect();
    let err = worst(&got, &reference(&c, Block::ScaledSoftmax, Model::Block));
    let control = worst(
        &got,
        &reference(&c, Block::ScaledSoftmax, Model::NeighbourExperts),
    );
    println!(
        "{} fp8 T={t} H={h} I={i} (bound {inter}) E={e} K={}: worst {err:.3e}, control {control:.3e}",
        k.spec.kernel, g.k
    );
    assert!(
        err < TOLERANCE,
        "differs from the reference by {err:.3e} of the output scale"
    );
    assert!(
        control > 10.0 * TOLERANCE,
        "the control is only {control:.3e} away"
    );
}

/// The gathered form (one token) with every bank fp8.
#[test]
fn gathered_one_token_fp8() {
    check_fp8(SMALL, 21);
}

/// The persistent form (eight tokens) with every bank fp8.
#[test]
fn persistent_eight_tokens_fp8() {
    check_fp8(Geometry { tokens: 8, ..SMALL }, 22);
}

/// Every axis several sticks, the gathered form, every bank fp8.
#[test]
fn gathered_multi_stick_fp8() {
    check_fp8(
        Geometry {
            tokens: 1,
            h: 192,
            i: 128,
            e: 16,
            k: 8,
        },
        23,
    );
}

#[test]
fn persistent_multi_stick() {
    check(
        PERSISTENT,
        Geometry {
            tokens: 8,
            h: 192,
            i: 128,
            e: 16,
            k: 8,
        },
        6,
    );
}

/// The corrected-sigmoid route with both of its stated steps and silu experts: top-4 of 16, the
/// picks' sigmoids divided by their sum, times 1.8.
const RENORMED_SCALED_SILU: Block = Block::CorrectedSigmoid {
    renorm: Renorm::BySum,
    scale: Some(1.8),
    act: Act::Silu,
};

/// The corrected-sigmoid route with neither stated step, gelu experts: each pick weighs its own
/// sigmoid.
const BARE_GELU: Block = Block::CorrectedSigmoid {
    renorm: Renorm::Unstated,
    scale: None,
    act: Act::Gelu,
};

#[test]
fn corrected_sigmoid_gathered_one_token() {
    check_block(Entry::Gathered, RENORMED_SCALED_SILU, SMALL, SMALL.i, 12);
}

/// Top-4: the picks ride one 8-row gather group whose four pad slots weigh 0, and the sum the
/// scores are divided by is the four picks' alone.
#[test]
fn corrected_sigmoid_gathered_top4() {
    let g = Geometry { k: 4, ..SMALL };
    check_block(Entry::Gathered, RENORMED_SCALED_SILU, g, g.i, 13);
}

#[test]
fn corrected_sigmoid_gathered_two_tokens_bare() {
    let g = Geometry {
        tokens: 2,
        k: 4,
        ..SMALL
    };
    check_block(Entry::Gathered, BARE_GELU, g, g.i, 14);
}

#[test]
fn corrected_sigmoid_persistent_eight_tokens() {
    let g = Geometry {
        tokens: 8,
        k: 4,
        ..SMALL
    };
    check_block(PERSISTENT, RENORMED_SCALED_SILU, g, g.i, 15);
}

#[test]
fn corrected_sigmoid_persistent_grouped_eight_tokens() {
    let g = Geometry {
        tokens: 8,
        k: 4,
        ..SMALL
    };
    check_block(
        Entry::Persistent { group: 4 },
        RENORMED_SCALED_SILU,
        g,
        g.i,
        16,
    );
}

#[test]
fn corrected_sigmoid_persistent_bare() {
    let g = Geometry {
        tokens: 8,
        k: 4,
        ..SMALL
    };
    check_block(PERSISTENT, BARE_GELU, g, g.i, 17);
}
