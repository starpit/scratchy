// SPDX-License-Identifier: Apache-2.0

//! THE MoE PROGRAMS THROUGH THE FRONT END AND THE EMULATOR: `kernels/moe.py`'s three programs —
//! the route, the gate·up activation and the down·combine, each compiled as the bake compiles it
//! ([`MoeProgram::kernel`]) — run one after another on the emulator, each reading what the one
//! before it wrote, against an f64 model of the tape's MoE block (each routing `SubOp`'s doc,
//! `subtile_ir.rs`).
//!
//! The weights are drawn as the CHECKPOINT's arrays (`gate_up_proj [E, 2I, H]`, `down_proj
//! [E, H, I]`, and the route's `[E]` row: `per_expert_scale` or the correction bias) and bound as
//! the tape's sources state them: the gate and up banks `[E·I, H]` (each expert's rows of
//! `gate_up_proj`, the gate's then the up's), the down bank `[E·H, I]` and the `[1, E]` row. The
//! f64 model reads the checkpoint arrays.

use ktir_core::dtypes::DType;
use scratchy_subtile::subtile_ir::GatedAct;
use scratchy_triton_splice::{
    ExpertGeometry, ExpertGroup, MoeProgram, PickNorm, Route, RouteGeometry, RoutedBanks,
    RoutedOperand, RoutedParameter, RouterRow,
};
use triton_frontend::ttir::Activations;

#[derive(Clone, Copy)]
struct Geometry {
    tokens: usize,
    h: usize,
    i: usize,
    e: usize,
    k: usize,
}

/// The block's route and its experts' activation.
#[derive(Clone, Copy)]
struct Block {
    route: Route,
    act: GatedAct,
}

/// gemma-4's: `RouteScale` (a softmax temperature) → `RouteSoftmax` over the picks →
/// `RouteExpertScale`, gelu experts.
const SCALED_SOFTMAX: Block = Block {
    route: Route {
        row: RouterRow::ExpertScale,
        scale: Some(0.25),
        norm: PickNorm::Softmax,
        last_scale: None,
    },
    act: GatedAct::Gelu,
};

/// glm-4.7-flash's: `RouteSigmoidBias` — the picks ordered by sigmoid plus bias, scored by the
/// sigmoid alone — then `RouteRenorm` and `RouteScale` by 1.8, silu experts.
const RENORMED_SCALED_SILU: Block = Block {
    route: Route {
        row: RouterRow::SigmoidBias,
        scale: None,
        norm: PickNorm::BySum,
        last_scale: Some(1.8),
    },
    act: GatedAct::Silu,
};

/// The corrected-sigmoid route with neither stated step, gelu experts: each pick weighs its own
/// sigmoid.
const BARE_GELU: Block = Block {
    route: Route {
        row: RouterRow::SigmoidBias,
        scale: None,
        norm: PickNorm::Unstated,
        last_scale: None,
    },
    act: GatedAct::Gelu,
};

/// The form the expert programs take at a geometry ([`ExpertGeometry::gathered`]), with the
/// experts the persistent one walks a trip. Each case states the one it means, and the check
/// asserts the geometry takes it.
#[derive(Clone, Copy)]
enum Form {
    Gathered,
    Persistent { group: u32 },
}

/// The persistent form one expert a trip.
const PERSISTENT: Form = Form::Persistent { group: 1 };

/// Round to f16 through the emulator's own codec.
fn f16(v: f64) -> f64 {
    let b = ktir_core::codec::encode(&[v as f32], DType::F16);
    ktir_core::codec::decode(&b, 1, DType::F16)[0] as f64
}

/// Round to e4m3 through the emulator's own codec.
fn e4m3(v: f64) -> f64 {
    ktir_core::codec::e4m3_to_f32(ktir_core::codec::f32_to_e4m3(v as f32)) as f64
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
}

/// Each expert's `rows` rows of `width` from row `first` of its `2·rows` in `v` — the rows the
/// tape's gate or up source holds of a `gate_up_proj`-ordered array.
fn bank_rows(v: &[f64], e: usize, rows: usize, width: usize, first: usize) -> Vec<f64> {
    (0..e)
        .flat_map(|ex| {
            let at = (ex * 2 * rows + first) * width;
            v[at..at + rows * width].iter().copied()
        })
        .collect()
}

/// Each of `groups` groups of `[rows, cols]` row-major elements at the head of a `[rows_to,
/// cols_to]` group, the rest `fill`.
fn padded(
    v: &[f64],
    groups: usize,
    [rows, cols]: [usize; 2],
    [rows_to, cols_to]: [usize; 2],
    fill: f64,
) -> Vec<f64> {
    let mut out = vec![fill; groups * rows_to * cols_to];
    for gr in 0..groups {
        for r in 0..rows {
            let src = (gr * rows + r) * cols;
            let dst = (gr * rows_to + r) * cols_to;
            out[dst..dst + cols].copy_from_slice(&v[src..src + cols]);
        }
    }
    out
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

/// How the banks are stored: dense f16, or every bank fp8 (`ExpertWeight::Fp8Dynamic`) — its
/// codes and one f16 scale per output channel, as quantized from the drawn checkpoint.
enum Storage {
    Dense,
    Fp8 {
        gate_up: (Vec<f64>, Vec<f64>),
        down: (Vec<f64>, Vec<f64>),
    },
}

/// Which storage a case's banks take.
#[derive(Clone, Copy)]
enum Banks {
    Dense,
    Fp8,
}

impl Banks {
    /// How the banks take each contraction's activation: dense at its value; fp8 quantized per
    /// row, as the splice states every fp8 bank's activations — the checkpoint's own
    /// `input_activations: dynamic, token`.
    fn activations(self) -> Activations {
        match self {
            Banks::Dense => Activations::AtValue,
            Banks::Fp8 => Activations::DynamicPerRow,
        }
    }
}

impl Storage {
    /// The banks of `c` at `banks`, and `c` with each fp8 bank replaced by the weights its codes
    /// and scales state (codes · scale) — so the comparison is the kernels' arithmetic and never
    /// the quantization's.
    fn of(banks: Banks, c: &mut Checkpoint) -> Storage {
        match banks {
            Banks::Dense => Storage::Dense,
            Banks::Fp8 => {
                let Geometry { h, i, .. } = c.g;
                let gate_up = quantized_rows(&c.gate_up_proj, h);
                let down = quantized_rows(&c.down_proj, i);
                let dequantized = |(codes, scales): &(Vec<f64>, Vec<f64>), width: usize| {
                    codes
                        .chunks_exact(width)
                        .zip(scales)
                        .flat_map(|(row, s)| row.iter().map(move |q| q * s))
                        .collect::<Vec<f64>>()
                };
                c.gate_up_proj = dequantized(&gate_up, h);
                c.down_proj = dequantized(&down, i);
                // The activation on its own codes as well: each row its e4m3 codes at the scale
                // 2⁻⁹, its largest magnitude the codes' largest, so the row's codes are the same
                // at every precision its scale is taken at — the kernel's (the law through f16
                // rounds) and the reference's (`e4m3_row_scale` at f32) a few rounds apart move
                // each quotient a few rounds of itself, and every quotient is already a code. A
                // row drawn off the grid takes neighbouring codes wherever its quotient sits within
                // those rounds of a boundary, and each such code moves every gate and up it
                // reaches by a whole e4m3 step: the input's quantization, not the kernel's
                // arithmetic.
                let fmax = f64::from(ktir_core::codec::E4M3_FMAX);
                c.x =
                    c.x.chunks_exact(h)
                        .flat_map(|row| {
                            let amax = row.iter().fold(0.0f64, |a, x| a.max(x.abs()));
                            row.iter()
                                .map(move |x| e4m3(x / amax * fmax) * 2f64.powi(-9))
                        })
                        .collect();
                Storage::Fp8 { gate_up, down }
            }
        }
    }

    fn routed(&self) -> RoutedBanks {
        use scratchy_subtile::lower::ExpertWeight::Fp8Dynamic;
        match self {
            Storage::Dense => RoutedBanks::DENSE,
            Storage::Fp8 { .. } => RoutedBanks {
                gate: Fp8Dynamic,
                up: Fp8Dynamic,
                down: Fp8Dynamic,
            },
        }
    }
}

type Bound = (Vec<u8>, Vec<usize>, DType);

fn f16b(v: &[f64]) -> Vec<u8> {
    ktir_core::codec::encode(&v.iter().map(|&a| a as f32).collect::<Vec<_>>(), DType::F16)
}

fn e4m3b(v: &[f64]) -> Vec<u8> {
    v.iter()
        .map(|&a| ktir_core::codec::f32_to_e4m3(a as f32))
        .collect()
}

/// ⭐ ONE PROGRAM ON THE EMULATOR — its kernel compiled as the bake compiles it
/// ([`scratchy_triton_splice::PagedKernel::program`]), every parameter bound in the kernel's own
/// order ([`MoeProgram::parameters`]): each stated one by `bind`, each compiler buffer from its
/// list. Returns the values of `outs`.
fn run<const N: usize>(
    program: MoeProgram,
    bind: impl Fn(RoutedParameter) -> Bound,
    outs: [RoutedOperand; N],
) -> [Vec<f64>; N] {
    use ktir_emulator::interpreter::Arg;
    use ktir_emulator::latency::HardwareConfig;
    let params = program
        .parameters()
        .unwrap_or_else(|e| panic!("{program:?}: {e}"));
    let node = program
        .kernel()
        .and_then(|k| k.program())
        .unwrap_or_else(|e| panic!("{program:?}: {e}"));
    let ssas: Vec<ktir_core::ir::Ssa> = node.func.arguments.iter().map(|(s, _)| *s).collect();
    let bound: Vec<Bound> = params
        .iter()
        .map(|p| match p {
            RoutedParameter::Compiler(b) => triton_numeric::bound_compiler_buffer(&b),
            p => bind(p),
        })
        .collect();
    assert_eq!(
        bound.len(),
        ssas.len(),
        "every parameter is bound, each exactly once"
    );
    let args: Vec<(ktir_core::ir::Ssa, Arg)> = ssas
        .iter()
        .zip(bound)
        .map(|(&ssa, (data, shape, dtype))| (ssa, Arg::TensorBytes { data, shape, dtype }))
        .collect();
    let (raw, _latency) = ktir_emulator::interpreter::execute_function_with_latency(
        &node.func,
        &args,
        HardwareConfig::default(),
    )
    .unwrap_or_else(|e| panic!("the emulator refused {program:?}: {e}"));
    outs.map(|o| {
        let at = params.operand(o).unwrap_or_else(|e| panic!("{e}"));
        raw.get(&ssas[at])
            .unwrap_or_else(|| panic!("`{}` is written", o.name()))
            .data
            .iter()
            .map(|&v| v as f64)
            .collect()
    })
}

/// ⭐ THE BLOCK AS THE BAKE RUNS IT — the route, then the gate·up program over its picks, then the
/// down program over the activations and the route's scores, the expert programs stated at the
/// intermediate `inter` (at least the checkpoint's) and bound where the splice binds it
/// ([`ExpertGeometry::bound_inter`]), over the checkpoint's banks with each expert's rows widened
/// to that bound: zero rows of gate and up, zero columns of down, each pad channel's fp8 scale 1.
/// Returns the block's `[tokens, hidden]` output.
fn executed(block: Block, form: Form, banks: &Storage, c: &Checkpoint, inter: usize) -> Vec<f64> {
    use RoutedOperand as O;
    use RoutedParameter::{Operand, Scale};
    let Geometry {
        tokens: t,
        h,
        i,
        e,
        k,
    } = c.g;
    let route = MoeProgram::Route(RouteGeometry {
        tokens: t as u32,
        experts: e as u32,
        top_k: k as u32,
        route: block.route,
    });
    let experts = ExpertGeometry {
        tokens: t as u32,
        hidden: h as u32,
        inter: inter as u32,
        experts: e as u32,
        top_k: k as u32,
        act: block.act,
        banks: banks.routed(),
    };
    let group = match form {
        Form::Gathered => ExpertGroup::ONE,
        Form::Persistent { group } => {
            ExpertGroup::new(group, e as u32, ktir_superdsc::device_gen::BUILD_CORES)
                .unwrap_or_else(|| panic!("{group} experts a trip of {e}"))
        }
    };
    assert_eq!(
        experts.gathered(),
        matches!(form, Form::Gathered),
        "the case's form is the one its geometry takes ({experts:?})"
    );
    let inter = experts
        .bound_inter()
        .unwrap_or_else(|e| panic!("{experts:?}: {e}")) as usize;
    // Each pair's activations in the frame both expert programs bind them in.
    let act_frame: Vec<usize> = experts
        .staged_act(group)
        .unwrap_or_else(|e| panic!("{experts:?}: {e}"))
        .map(|d| d as usize)
        .to_vec();
    let row = match block.route.row {
        RouterRow::SigmoidBias => &c.correction_bias,
        RouterRow::ExpertScale => &c.per_expert_scale,
    };
    let zeros = |shape: Vec<usize>| (f16b(&vec![0.0; shape.iter().product()]), shape, DType::F16);
    let [picks, scores] = run(
        route,
        |p| match p {
            Operand(O::RouterLogits) => (f16b(&c.logits), vec![t, e], DType::F16),
            Operand(O::RouterRow) => (f16b(row), vec![1, e], DType::F16),
            Operand(O::Picks | O::Scores) => zeros(vec![t, k]),
            other => panic!("moe_route states no {other:?}"),
        },
        [O::Picks, O::Scores],
    );
    // Each expert's gate or up rows widened to the bound intermediate, and the down's columns.
    let gate_up = |first: usize| -> (Bound, Option<Bound>) {
        let widen = |v: &[f64], width: usize, fill: f64| {
            padded(
                &bank_rows(v, e, i, width, first),
                e,
                [i, width],
                [inter, width],
                fill,
            )
        };
        match banks {
            Storage::Dense => (
                (
                    f16b(&widen(&c.gate_up_proj, h, 0.0)),
                    vec![e, inter * h],
                    DType::F16,
                ),
                None,
            ),
            Storage::Fp8 {
                gate_up: (codes, scales),
                ..
            } => (
                (
                    e4m3b(&widen(codes, h, 0.0)),
                    vec![e, inter * h],
                    DType::Fp8E4m3,
                ),
                Some((f16b(&widen(scales, 1, 1.0)), vec![e, inter], DType::F16)),
            ),
        }
    };
    let down: (Bound, Option<Bound>) = match banks {
        Storage::Dense => (
            (
                f16b(&padded(&c.down_proj, e, [h, i], [h, inter], 0.0)),
                vec![e, h * inter],
                DType::F16,
            ),
            None,
        ),
        Storage::Fp8 {
            down: (codes, scales),
            ..
        } => (
            (
                e4m3b(&padded(codes, e, [h, i], [h, inter], 0.0)),
                vec![e, h * inter],
                DType::Fp8E4m3,
            ),
            Some((f16b(scales), vec![e, h], DType::F16)),
        ),
    };
    let scales_of = |bank: &(Bound, Option<Bound>), op: RoutedOperand| {
        bank.1
            .clone()
            .unwrap_or_else(|| panic!("`{}` is dense: its kernel reads no scales", op.name()))
    };
    let (gate, up) = (gate_up(0), gate_up(i));
    let [act] = run(
        MoeProgram::GateUp(experts, group),
        |p| match p {
            Operand(O::X) => (f16b(&c.x), vec![t, h], DType::F16),
            Operand(O::Picks) => (f16b(&picks), vec![t, k], DType::F16),
            Operand(O::Gate) => gate.0.clone(),
            Operand(O::Up) => up.0.clone(),
            Scale(O::Gate) => scales_of(&gate, O::Gate),
            Scale(O::Up) => scales_of(&up, O::Up),
            Operand(O::Act) => zeros(act_frame.clone()),
            other => panic!("moe_gate_up states no {other:?}"),
        },
        [O::Act],
    );
    let [out] = run(
        MoeProgram::Down(experts, group),
        |p| match p {
            Operand(O::Act) => (f16b(&act), act_frame.clone(), DType::F16),
            Operand(O::Picks) => (f16b(&picks), vec![t, k], DType::F16),
            Operand(O::Scores) => (f16b(&scores), vec![t, k], DType::F16),
            Operand(O::Down) => down.0.clone(),
            Scale(O::Down) => scales_of(&down, O::Down),
            Operand(O::Out) => zeros(vec![t, h]),
            other => panic!("moe_down states no {other:?}"),
        },
        [O::Out],
    );
    out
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

/// `RouteSigmoidBias`'s key — the sigmoid plus the expert's bias — at the route's precision: the
/// exponential in f32, then each step rounded to f16 as the emulator rounds it. The picks are a
/// comparison of these values, so two experts that tie at this precision tie here.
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

/// The f64 model of the tape's block off the CHECKPOINT arrays, over the f16 logits the route is
/// handed. The picks: the top `k` of the logits, or of [`key`] where the route's row is the
/// correction bias. Their scores: each pick's logit, or its own sigmoid; times `RouteScale`'s
/// constant; a softmax over the `k`, or divided by their sum; times each pick's expert's scale
/// where the row is the per-expert scale; times the last `RouteScale`'s. Then
/// Σ_slot w · down_e(act(x·gate_e) ⊙ (x·up_e)) in slot order, each contraction's activation taken
/// as the banks state it (`activations`, [`taken`]).
fn reference(c: &Checkpoint, block: Block, model: Model, activations: Activations) -> Vec<f64> {
    let Geometry { tokens, h, i, e, k } = c.g;
    let shift = usize::from(model == Model::NeighbourExperts);
    let r = block.route;
    let mut out = vec![0.0; tokens * h];
    for t in 0..tokens {
        let l: Vec<f64> = c.logits[t * e..(t + 1) * e]
            .iter()
            .map(|&v| f16(v))
            .collect();
        let keys: Vec<f64> = match r.row {
            RouterRow::ExpertScale => l.clone(),
            RouterRow::SigmoidBias => (0..e)
                .map(|x| match model {
                    Model::BiasLeftOut => key(l[x], 0.0),
                    Model::Block | Model::NeighbourExperts => key(l[x], c.correction_bias[x]),
                })
                .collect(),
        };
        let chosen = top_k(&keys, k);
        let mut w: Vec<f64> = chosen
            .iter()
            .map(|&x| match r.row {
                RouterRow::ExpertScale => l[x],
                RouterRow::SigmoidBias => sigmoid(l[x]),
            })
            .map(|v| v * f64::from(r.scale.unwrap_or(1.0)))
            .collect();
        match r.norm {
            PickNorm::Unstated => {}
            PickNorm::Softmax => {
                let m = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                w.iter_mut().for_each(|v| *v = (*v - m).exp());
                let total: f64 = w.iter().sum();
                w.iter_mut().for_each(|v| *v /= total);
            }
            PickNorm::BySum => {
                let total: f64 = w.iter().sum();
                w.iter_mut().for_each(|v| *v /= total);
            }
        }
        if r.row == RouterRow::ExpertScale {
            for (v, &x) in w.iter_mut().zip(&chosen) {
                *v *= c.per_expert_scale[x];
            }
        }
        w.iter_mut()
            .for_each(|v| *v *= f64::from(r.last_scale.unwrap_or(1.0)));
        let xr = &taken(activations, &c.x[t * h..(t + 1) * h]);
        for (&sel, &w) in chosen.iter().zip(&w) {
            let ex = (sel + shift) % e;
            let mut act = vec![0.0; i];
            for (ii, a) in act.iter_mut().enumerate() {
                let (mut gs, mut us) = (0.0, 0.0);
                for (hh, xv) in xr.iter().enumerate() {
                    gs += xv * c.gate_up_proj[(ex * 2 * i + ii) * h + hh];
                    us += xv * c.gate_up_proj[(ex * 2 * i + i + ii) * h + hh];
                }
                *a = us
                    * match block.act {
                        GatedAct::Gelu => gelu_tanh(gs),
                        GatedAct::Silu => silu(gs),
                        GatedAct::SwigluOai => panic!("no entry of moe.py computes SwiGLU-OAI"),
                    };
            }
            let act = taken(activations, &act);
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

/// A contraction's activation row as its banks take it ([`Activations`]): at its value, or
/// quantized per row — the row over its scale (the checkpoint's per-token law,
/// [`ktir_core::codec::e4m3_row_scale`]) rounded to e4m3, the contraction of those codes times the
/// scale, so the row it contracts is the codes times the scale.
fn taken(activations: Activations, row: &[f64]) -> Vec<f64> {
    match activations {
        Activations::AtValue => row.to_vec(),
        Activations::DynamicPerRow => {
            let amax = row.iter().fold(0.0f64, |a, x| a.max(x.abs()));
            let s = f64::from(ktir_core::codec::e4m3_row_scale(amax as f32));
            let fmax = f64::from(ktir_core::codec::E4M3_FMAX);
            row.iter()
                .map(|x| e4m3((x / s).clamp(-fmax, fmax)) * s)
                .collect()
        }
    }
}

/// The worst difference over the output scale. A value that is not finite on either side is the
/// worst there is: `f64::max` drops a NaN, which would read a NaN output as a perfect match.
fn worst(got: &[f64], want: &[f64]) -> f64 {
    if got.iter().chain(want).any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    let scale = want.iter().fold(0.0f64, |a, v| a.max(v.abs())).max(1e-3);
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / scale)
        .fold(0.0, f64::max)
}

/// THE TOLERANCE, from the kernels' arithmetic: products, contraction results, the activations and
/// the scores are rounded to f16 (relative step 2^-11) through about five roundings in sequence,
/// so a few 1e-3 of the output scale is the expected error; 2e-2 is an order of magnitude over it
/// and an order of magnitude under the control's distance (asserted ≥ 10×).
const TOLERANCE: f64 = 2e-2;

/// One case: `block`'s programs in `form` with `banks` storage, bound at the intermediate `inter`,
/// against the reference and its controls — the neighbour experts and, for the corrected-sigmoid
/// route, the bias left out.
struct Case {
    block: Block,
    form: Form,
    banks: Banks,
    g: Geometry,
    inter: usize,
}

impl Case {
    fn new(block: Block, form: Form, g: Geometry) -> Self {
        Case {
            block,
            form,
            banks: Banks::Dense,
            g,
            inter: g.i,
        }
    }

    fn fp8(self) -> Self {
        Case {
            banks: Banks::Fp8,
            ..self
        }
    }

    fn bound_at(self, inter: usize) -> Self {
        Case { inter, ..self }
    }

    fn check(self, seed: u64) {
        let Case {
            block,
            form,
            banks,
            g,
            inter,
        } = self;
        let mut c = Checkpoint::draw(g, seed);
        let storage = Storage::of(banks, &mut c);
        let got = executed(block, form, &storage, &c, inter);
        let activations = banks.activations();
        let err = worst(&got, &reference(&c, block, Model::Block, activations));
        let control = worst(
            &got,
            &reference(&c, block, Model::NeighbourExperts, activations),
        );
        let form = match form {
            Form::Gathered => "gathered".to_string(),
            Form::Persistent { group } => format!("persistent GROUP={group}"),
        };
        let stored = match banks {
            Banks::Dense => "dense",
            Banks::Fp8 => "fp8",
        };
        println!(
            "{:?} {:?} {form} {stored} T={} H={} I={} (bound {inter}) E={} K={}: worst {err:.3e}, \
             control {control:.3e}",
            block.route, block.act, g.tokens, g.h, g.i, g.e, g.k
        );
        assert!(
            err < TOLERANCE,
            "differs from the reference by {err:.3e} of the output scale"
        );
        assert!(
            control > 10.0 * TOLERANCE,
            "the control is only {control:.3e} away"
        );
        if block.route.row == RouterRow::SigmoidBias {
            let unbiased = worst(&got, &reference(&c, block, Model::BiasLeftOut, activations));
            println!("  the bias left out: {unbiased:.3e}");
            assert!(
                unbiased > 10.0 * TOLERANCE,
                "the picks ordered without the bias are only {unbiased:.3e} away"
            );
        }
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

/// Every axis several sticks (H = 3, I = 2), within the emulator's per-core LX budget: it holds
/// each op's whole tile on one core, and the gathered `[8, H, I]` blocks are resident together.
const MULTI_STICK: Geometry = Geometry {
    tokens: 1,
    h: 192,
    i: 128,
    e: 16,
    k: 8,
};

#[test]
fn gathered_one_token() {
    Case::new(SCALED_SOFTMAX, Form::Gathered, SMALL).check(1);
}

/// Below the gather floor: the two picks ride one 8-row gather group whose six pad slots weigh 0.
#[test]
fn gathered_top2() {
    Case::new(SCALED_SOFTMAX, Form::Gathered, Geometry { k: 2, ..SMALL }).check(7);
}

/// Top-2 past the gathered form's pairs: nine tokens' 18 pairs move more than the 16 experts.
#[test]
fn persistent_top2() {
    let g = Geometry {
        tokens: 9,
        k: 2,
        ..SMALL
    };
    Case::new(SCALED_SOFTMAX, PERSISTENT, g).check(8);
}

/// An intermediate bound wider than the checkpoint's, over banks widened by zeros: the pad lanes'
/// gate and up are 0, so their activation is act(0)·0 = 0, and the down's pad columns meet only
/// those zeros — the block's output is the checkpoint's.
#[test]
fn gathered_padded_intermediate() {
    Case::new(SCALED_SOFTMAX, Form::Gathered, SMALL)
        .bound_at(2 * SMALL.i)
        .check(9);
}

/// The persistent form over the same widened banks — at eight experts, top-2, so its whole banks
/// fit the emulator's per-core LX at the doubled intermediate.
#[test]
fn persistent_padded_intermediate() {
    let g = Geometry {
        tokens: 8,
        e: 8,
        k: 2,
        ..SMALL
    };
    Case::new(SCALED_SOFTMAX, PERSISTENT, g)
        .bound_at(2 * SMALL.i)
        .check(10);
}

#[test]
fn gathered_two_tokens() {
    Case::new(
        SCALED_SOFTMAX,
        Form::Gathered,
        Geometry { tokens: 2, ..SMALL },
    )
    .check(2);
}

#[test]
fn gathered_multi_stick() {
    Case::new(SCALED_SOFTMAX, Form::Gathered, MULTI_STICK).check(3);
}

/// The persistent form at eight tokens.
#[test]
fn persistent_eight_tokens() {
    Case::new(SCALED_SOFTMAX, PERSISTENT, Geometry { tokens: 8, ..SMALL }).check(4);
}

/// The persistent form four experts a trip: each trip's experts on a leading axis, their pairs'
/// rows selected per expert, and the trips' sums summed after the walk.
#[test]
fn persistent_grouped_eight_tokens() {
    Case::new(
        SCALED_SOFTMAX,
        Form::Persistent { group: 4 },
        Geometry { tokens: 8, ..SMALL },
    )
    .check(11);
}

#[test]
fn persistent_sixteen_tokens() {
    let g = Geometry {
        tokens: 16,
        ..SMALL
    };
    Case::new(SCALED_SOFTMAX, PERSISTENT, g).check(5);
}

#[test]
fn persistent_multi_stick() {
    let g = Geometry {
        tokens: 8,
        ..MULTI_STICK
    };
    Case::new(SCALED_SOFTMAX, PERSISTENT, g).check(6);
}

// ── fp8 banks: the splice's own spec, codes with a scale per output channel ───────────────────

#[test]
fn gathered_one_token_fp8() {
    Case::new(SCALED_SOFTMAX, Form::Gathered, SMALL)
        .fp8()
        .check(21);
}

#[test]
fn persistent_eight_tokens_fp8() {
    Case::new(SCALED_SOFTMAX, PERSISTENT, Geometry { tokens: 8, ..SMALL })
        .fp8()
        .check(22);
}

#[test]
fn gathered_multi_stick_fp8() {
    Case::new(SCALED_SOFTMAX, Form::Gathered, MULTI_STICK)
        .fp8()
        .check(23);
}

/// fp8 banks over an intermediate bound wider than the checkpoint's: each pad channel a zero code
/// at scale 1.
#[test]
fn gathered_padded_intermediate_fp8() {
    Case::new(SCALED_SOFTMAX, Form::Gathered, SMALL)
        .fp8()
        .bound_at(2 * SMALL.i)
        .check(24);
}

// ── the corrected-sigmoid route ────────────────────────────────────────────────────────────────

#[test]
fn corrected_sigmoid_gathered_one_token() {
    Case::new(RENORMED_SCALED_SILU, Form::Gathered, SMALL).check(12);
}

/// Top-4: the picks ride one 8-row gather group whose four pad slots weigh 0, and the sum the
/// scores are divided by is the four picks' alone.
#[test]
fn corrected_sigmoid_gathered_top4() {
    Case::new(
        RENORMED_SCALED_SILU,
        Form::Gathered,
        Geometry { k: 4, ..SMALL },
    )
    .check(13);
}

#[test]
fn corrected_sigmoid_gathered_two_tokens_bare() {
    let g = Geometry {
        tokens: 2,
        k: 4,
        ..SMALL
    };
    Case::new(BARE_GELU, Form::Gathered, g).check(14);
}

/// Eight tokens at top-4 of 16: 32 pairs, the persistent form.
const EIGHT_TOP4: Geometry = Geometry {
    tokens: 8,
    k: 4,
    ..SMALL
};

#[test]
fn corrected_sigmoid_persistent_eight_tokens() {
    Case::new(RENORMED_SCALED_SILU, PERSISTENT, EIGHT_TOP4).check(15);
}

#[test]
fn corrected_sigmoid_persistent_grouped_eight_tokens() {
    Case::new(
        RENORMED_SCALED_SILU,
        Form::Persistent { group: 4 },
        EIGHT_TOP4,
    )
    .check(16);
}

#[test]
fn corrected_sigmoid_persistent_bare() {
    Case::new(BARE_GELU, PERSISTENT, EIGHT_TOP4).check(17);
}

/// glm-4.7-flash's block as its checkpoint is stored — every bank fp8 — one token, top-4.
#[test]
fn corrected_sigmoid_gathered_top4_fp8() {
    Case::new(
        RENORMED_SCALED_SILU,
        Form::Gathered,
        Geometry { k: 4, ..SMALL },
    )
    .fp8()
    .check(18);
}

/// The same past the gathered form's pairs, four experts a trip.
#[test]
fn corrected_sigmoid_persistent_grouped_fp8() {
    Case::new(
        RENORMED_SCALED_SILU,
        Form::Persistent { group: 4 },
        EIGHT_TOP4,
    )
    .fp8()
    .check(19);
}
