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
//!
//! A float8 bank ([`Bank::Fp8`]) is those arrays as a per-channel float8 checkpoint stores them:
//! each output row's e4m3 codes and its 16-bit scale ([`Checkpoint::quantized`]). The f64 model
//! reads the values the codes and scales state. The emulator runs what the kernel spells — the
//! contraction against the codes, times the weight's scale — and not the activation quantizing
//! the device adds (`kernels/matmul_fp8.py`'s note), so these cases prove the function, the
//! banks' addressing and the scales' pairing, never the device's W8A8 rounding.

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

/// How the expert banks are stored.
#[derive(Clone, Copy, PartialEq)]
enum Bank {
    /// The checkpoint's 16-bit values.
    Fp16,
    /// e4m3 codes, each output row with its 16-bit scale.
    Fp8,
}

/// One kernel entry's block: its route and activation, over banks of one storage.
#[derive(Clone, Copy)]
struct Kernel {
    block: Block,
    bank: Bank,
}

impl Block {
    /// This block over 16-bit banks.
    const fn fp16(self) -> Kernel {
        Kernel {
            block: self,
            bank: Bank::Fp16,
        }
    }

    /// This block over float8 banks.
    const fn fp8(self) -> Kernel {
        Kernel {
            block: self,
            bank: Bank::Fp8,
        }
    }

    fn act(self) -> Act {
        match self {
            Block::ScaledSoftmax => Act::Gelu,
            Block::CorrectedSigmoid { act, .. } => act,
        }
    }

    /// The route's steps and the activation as the entries that take them as constexprs name
    /// them: `RENORM`, `ROUTE_SCALE`, `ACT`.
    fn stated(self) -> (Renorm, f64, Act) {
        match self {
            Block::ScaledSoftmax => (Renorm::Unstated, ROUTE_SCALE, Act::Gelu),
            Block::CorrectedSigmoid { renorm, scale, act } => (renorm, scale.unwrap_or(1.0), act),
        }
    }
}

impl Act {
    /// The kernel's `ACT` spelling.
    fn name(self) -> &'static str {
        match self {
            Act::Silu => "silu",
            Act::Gelu => "gelu",
        }
    }
}

impl Kernel {
    fn name(self, entry: Entry) -> &'static str {
        match (self.bank, self.block, entry) {
            (Bank::Fp16, Block::ScaledSoftmax, Entry::Gathered) => "moe_gathered",
            (Bank::Fp16, Block::ScaledSoftmax, Entry::Persistent { .. }) => "moe_persistent",
            (Bank::Fp16, Block::CorrectedSigmoid { .. }, Entry::Gathered) => {
                "moe_gathered_corrected_sigmoid"
            }
            (Bank::Fp16, Block::CorrectedSigmoid { .. }, Entry::Persistent { .. }) => {
                "moe_persistent_corrected_sigmoid"
            }
            (Bank::Fp8, _, Entry::Gathered) => "moe_gathered_fp8",
            (Bank::Fp8, _, Entry::Persistent { .. }) => "moe_persistent_fp8",
        }
    }

    /// The entry's pointer parameters and their types, in its order.
    fn ptrs(self) -> Vec<(&'static str, &'static str)> {
        match (self.bank, self.block) {
            (Bank::Fp16, block) => {
                let row = match block {
                    Block::ScaledSoftmax => "per_expert_scale",
                    Block::CorrectedSigmoid { .. } => "correction_bias",
                };
                ["x", "router_logits", "gate", "up", "down", row, "out"]
                    .into_iter()
                    .map(|p| (p, "*fp16"))
                    .collect()
            }
            (Bank::Fp8, _) => vec![
                ("x", "*fp16"),
                ("router_logits", "*fp16"),
                ("gate", "*fp8e4nv"),
                ("up", "*fp8e4nv"),
                ("down", "*fp8e4nv"),
                ("router_row", "*fp16"),
                ("gate_scale", "*fp16"),
                ("up_scale", "*fp16"),
                ("down_scale", "*fp16"),
                ("out", "*fp16"),
            ],
        }
    }

    /// The route's and the activation's constexprs, as the splice binds them.
    fn constexprs(self) -> Vec<(&'static str, Val)> {
        let (renorm, scale, act) = self.block.stated();
        let stated = [
            ("RENORM", Val::Int(i128::from(renorm == Renorm::BySum))),
            ("ROUTE_SCALE", Val::Float(scale)),
            ("ACT", Val::Str(act.name().to_string())),
        ];
        match (self.bank, self.block) {
            (Bank::Fp16, Block::ScaledSoftmax) => vec![("ROUTE_SCALE", Val::Float(ROUTE_SCALE))],
            (Bank::Fp16, Block::CorrectedSigmoid { .. }) => stated.into(),
            (Bank::Fp8, block) => {
                let route = match block {
                    Block::ScaledSoftmax => "scaled_softmax",
                    Block::CorrectedSigmoid { .. } => "corrected_sigmoid",
                };
                let mut all = vec![("ROUTE", Val::Str(route.to_string()))];
                all.extend(stated);
                all
            }
        }
    }
}

/// The scaled-softmax route's `RouteScale` constant (a softmax temperature), as the op states it.
const ROUTE_SCALE: f64 = 0.25;

fn spec(entry: Entry, kernel: Kernel, g: Geometry) -> KernelSpec {
    let mut signature = HashMap::new();
    for (p, ty) in kernel.ptrs() {
        signature.insert(p.to_string(), ArgSpec::parse(ty).expect("pointer spec"));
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
    for (k, v) in kernel.constexprs() {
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
        kernel: kernel.name(entry).to_string(),
        signature,
        constexprs,
        file: "moe.py".to_string(),
    }
}

/// The lowered kernel and the buffers the compiler appended to its parameters.
fn lowered(
    entry: Entry,
    kernel: Kernel,
    g: Geometry,
) -> (IRFunction<'static>, Vec<triton_ktir::ir::CompilerBuffer>) {
    let mut tt = codegen::compile(SRC, &spec(entry, kernel, g), Target::spyre())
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

    /// The checkpoint a per-channel float8 quantizer writes of this one — each output row of each
    /// projection as its e4m3 codes and one 16-bit scale, the row's largest magnitude over the
    /// format's 448 — as the VALUES those codes and scales state (`gate_up_proj` and `down_proj`
    /// each `code · scale`), beside the codes and the scales themselves, in the banks' order.
    fn quantized(&self) -> (Checkpoint, Fp8Banks) {
        let Geometry { h, i, e, .. } = self.g;
        // One projection's rows of `k` weights: the values, the codes and the scales.
        let rows = |w: &[f64], k: usize| {
            let (mut values, mut codes, mut scales) = (Vec::new(), Vec::new(), Vec::new());
            for row in w.chunks_exact(k) {
                let amax = row.iter().fold(0.0f64, |a, v| a.max(v.abs()));
                let scale = f16(amax / 448.0).max(f16(1.0 / 448.0 / 448.0));
                for &v in row {
                    let code = f64::from(ktir_core::codec::e4m3_to_f32(
                        ktir_core::codec::f32_to_e4m3((v / scale) as f32),
                    ));
                    codes.push(code);
                    values.push(code * scale);
                }
                scales.push(scale);
            }
            (values, codes, scales)
        };
        let (gate_up_proj, gate_up_codes, gate_up_scales) = rows(&self.gate_up_proj, h);
        let (down_proj, down, down_scale) = rows(&self.down_proj, i);
        // The gate's then the up's rows of each expert's `2I`, as [`Checkpoint::bank`] cuts them.
        let half = |v: &[f64], per_row: usize, first: usize| -> Vec<f64> {
            (0..e)
                .flat_map(|ex| {
                    let at = (ex * 2 * i + first) * per_row;
                    v[at..at + i * per_row].iter().copied()
                })
                .collect()
        };
        let banks = Fp8Banks {
            gate: half(&gate_up_codes, h, 0),
            up: half(&gate_up_codes, h, i),
            down,
            gate_scale: half(&gate_up_scales, 1, 0),
            up_scale: half(&gate_up_scales, 1, i),
            down_scale,
        };
        let values = Checkpoint {
            g: self.g,
            x: self.x.clone(),
            logits: self.logits.clone(),
            gate_up_proj,
            down_proj,
            per_expert_scale: self.per_expert_scale.clone(),
            correction_bias: self.correction_bias.clone(),
        };
        (values, banks)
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

/// A float8 checkpoint's banks as the kernel binds them: the `[E·I, H]` gate and up codes and the
/// `[E·H, I]` down codes (each a code's value), and each projection's scales, one row an expert
/// (`[E, I]`, `[E, I]`, `[E, H]`).
struct Fp8Banks {
    gate: Vec<f64>,
    up: Vec<f64>,
    down: Vec<f64>,
    gate_scale: Vec<f64>,
    up_scale: Vec<f64>,
    down_scale: Vec<f64>,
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
fn executed_at(
    entry: Entry,
    kernel: Kernel,
    c: &Checkpoint,
    fp8: Option<&Fp8Banks>,
    inter: usize,
) -> Vec<f64> {
    use ktir_emulator::interpreter::Arg;
    use ktir_emulator::latency::HardwareConfig;
    let g = Geometry { i: inter, ..c.g };
    let (f, compiler_buffers) = lowered(entry, kernel, g);
    let params: Vec<ktir_core::ir::Ssa> = f.arguments.iter().map(|(s, _)| *s).collect();
    let f16b = |v: &[f64]| {
        ktir_core::codec::encode(&v.iter().map(|&a| a as f32).collect::<Vec<_>>(), DType::F16)
    };
    let fp8b = |v: &[f64]| -> Vec<u8> {
        v.iter()
            .map(|&a| ktir_core::codec::f32_to_e4m3(a as f32))
            .collect()
    };
    let i = c.g.i;
    let router_row = match kernel.block {
        Block::ScaledSoftmax => &c.per_expert_scale,
        Block::CorrectedSigmoid { .. } => &c.correction_bias,
    };
    let x = (f16b(&c.x), vec![g.tokens, g.h], DType::F16);
    let logits = (f16b(&c.logits), vec![g.tokens, g.e], DType::F16);
    let row = (f16b(router_row), vec![1, g.e], DType::F16);
    let out = (
        f16b(&vec![0.0; g.tokens * g.h]),
        vec![g.tokens, g.h],
        DType::F16,
    );
    let mut bound: Vec<(Vec<u8>, Vec<usize>, DType)> = match fp8 {
        None => {
            let gate_up = |first| padded(&c.bank(first), g.e, [i, g.h], [inter, g.h]);
            let down = padded(&c.down_proj, g.e, [g.h, i], [g.h, inter]);
            vec![
                x,
                logits,
                (f16b(&gate_up(0)), vec![g.e, g.i * g.h], DType::F16),
                (f16b(&gate_up(i)), vec![g.e, g.i * g.h], DType::F16),
                (f16b(&down), vec![g.e, g.h * g.i], DType::F16),
                row,
                out,
            ]
        }
        Some(b) => {
            assert_eq!(inter, i, "a float8 bank is bound at its own intermediate");
            vec![
                x,
                logits,
                (fp8b(&b.gate), vec![g.e, g.i * g.h], DType::Fp8E4m3),
                (fp8b(&b.up), vec![g.e, g.i * g.h], DType::Fp8E4m3),
                (fp8b(&b.down), vec![g.e, g.h * g.i], DType::Fp8E4m3),
                row,
                (f16b(&b.gate_scale), vec![g.e, g.i], DType::F16),
                (f16b(&b.up_scale), vec![g.e, g.i], DType::F16),
                (f16b(&b.down_scale), vec![g.e, g.h], DType::F16),
                out,
            ]
        }
    };
    // `out` is the last parameter the kernel states; the compiler's buffers follow it.
    let out_at = bound.len() - 1;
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
    raw.get(&params[out_at])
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
    check_block(entry, Block::ScaledSoftmax.fp16(), g, inter, seed);
}

/// The entry `kernel` names, bound at the intermediate `inter`, against the reference and its
/// controls: the neighbour experts and, for the corrected-sigmoid route, the bias left out. Over
/// float8 banks the checkpoint is the drawn one quantized ([`Checkpoint::quantized`]).
fn check_block(entry: Entry, kernel: Kernel, g: Geometry, inter: usize, seed: u64) {
    let block = kernel.block;
    let drawn = Checkpoint::draw(g, seed);
    let (c, banks) = match kernel.bank {
        Bank::Fp16 => (drawn, None),
        Bank::Fp8 => {
            let (values, banks) = drawn.quantized();
            (values, Some(banks))
        }
    };
    let got = executed_at(entry, kernel, &c, banks.as_ref(), inter);
    let err = worst(&got, &reference(&c, block, Model::Block));
    let control = worst(&got, &reference(&c, block, Model::NeighbourExperts));
    let group = match entry {
        Entry::Gathered => String::new(),
        Entry::Persistent { group } => format!(" GROUP={group}"),
    };
    println!(
        "{} T={} H={} I={} (bound {inter}) E={} K={}{group}: worst {err:.3e}, control {control:.3e}",
        kernel.name(entry),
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
const RENORMED_SCALED_SILU_ROUTE: Block = Block::CorrectedSigmoid {
    renorm: Renorm::BySum,
    scale: Some(1.8),
    act: Act::Silu,
};

/// The corrected-sigmoid route with neither stated step, gelu experts: each pick weighs its own
/// sigmoid.
const BARE_GELU_ROUTE: Block = Block::CorrectedSigmoid {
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

const RENORMED_SCALED_SILU: Kernel = RENORMED_SCALED_SILU_ROUTE.fp16();
const BARE_GELU: Kernel = BARE_GELU_ROUTE.fp16();

/// The float8 entries: each form under each route, and both activations.
#[test]
fn fp8_gathered_scaled_softmax() {
    check_block(
        Entry::Gathered,
        Block::ScaledSoftmax.fp8(),
        SMALL,
        SMALL.i,
        18,
    );
}

#[test]
fn fp8_gathered_corrected_sigmoid_top4() {
    let g = Geometry { k: 4, ..SMALL };
    check_block(
        Entry::Gathered,
        RENORMED_SCALED_SILU_ROUTE.fp8(),
        g,
        g.i,
        19,
    );
}

/// Two tokens: each token's gathers read its own picks' codes and scales.
#[test]
fn fp8_gathered_two_tokens() {
    let g = Geometry {
        tokens: 2,
        k: 4,
        ..SMALL
    };
    check_block(Entry::Gathered, BARE_GELU_ROUTE.fp8(), g, g.i, 20);
}

#[test]
fn fp8_persistent_scaled_softmax() {
    let g = Geometry { tokens: 8, ..SMALL };
    check_block(PERSISTENT, Block::ScaledSoftmax.fp8(), g, g.i, 21);
}

#[test]
fn fp8_persistent_corrected_sigmoid() {
    let g = Geometry {
        tokens: 8,
        k: 4,
        ..SMALL
    };
    check_block(PERSISTENT, RENORMED_SCALED_SILU_ROUTE.fp8(), g, g.i, 22);
}

/// Four experts a trip: each trip's rows of codes and of scales are its own experts'.
#[test]
fn fp8_persistent_grouped() {
    let g = Geometry {
        tokens: 8,
        k: 4,
        ..SMALL
    };
    check_block(
        Entry::Persistent { group: 4 },
        RENORMED_SCALED_SILU_ROUTE.fp8(),
        g,
        g.i,
        23,
    );
}

/// Every axis several sticks, one expert a trip.
#[test]
fn fp8_persistent_multi_stick() {
    let g = Geometry {
        tokens: 8,
        h: 192,
        i: 128,
        e: 16,
        k: 8,
    };
    check_block(PERSISTENT, Block::ScaledSoftmax.fp8(), g, g.i, 24);
}
