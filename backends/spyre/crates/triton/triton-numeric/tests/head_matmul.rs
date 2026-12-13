// SPDX-License-Identifier: Apache-2.0

//! THE PER-HEAD MATMUL THROUGH THE FRONT END AND THE EMULATOR: `kernels/headmatmul.py`, compiled
//! at the splice's own statement ([`scratchy_triton_splice::head_matmul_kernel`]), against an f64
//! model of the tape's `HeadMatmul`: head `h` reads the first `K` of its `LANES` lanes through its
//! own `[N, K]` weights and writes its `N` lanes of the output.
//!
//! The weight is bound as the checkpoint holds it, `[HEADS, N, K]` (each head's `[out, in]` rows),
//! 16-bit or as float8 codes with one scale per output channel. The lanes of a head its kernel
//! does not read hold values that would show in the result, and every head's weights differ, so a
//! wrong window, a neighbour's row of the bank or a transposed read each miss.

use ktir_core::arena::Arena;
use ktir_core::dtypes::DType;
use scratchy_subtile::lower::GemmWeight;
use triton_frontend::codegen;
use triton_frontend::opt;
use triton_frontend::target::Target;
use triton_frontend::ttir::Activations;

#[derive(Clone, Copy)]
struct Geometry {
    rows: usize,
    heads: usize,
    lanes: usize,
    k: usize,
    n: usize,
}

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

/// Each `width`-element row of `v` as `llm-compressor`'s dynamic per-channel fp8 stores it: the
/// row's f16 scale (its amax over e4m3's 448) and its codes, the row over that scale in e4m3.
fn quantized_rows(v: &[f64], width: usize) -> (Vec<f64>, Vec<f64>) {
    let mut codes = Vec::with_capacity(v.len());
    let mut scales = Vec::with_capacity(v.len() / width);
    for row in v.chunks(width) {
        let amax = row.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        let s = f16((amax / 448.0).max(f64::MIN_POSITIVE));
        codes.extend(row.iter().map(|x| e4m3((x / s).clamp(-448.0, 448.0))));
        scales.push(s);
    }
    (codes, scales)
}

/// A contraction's activation row as its weight takes it ([`Activations`]): at its value, or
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

/// The f64 model: head `h` through the weights of head `(h + shift) % heads` — its own at a shift
/// of 0, a neighbour's (the control) at 1 — each head's row of `k` lanes taken as the weight
/// states it (`activations`, [`taken`]).
fn reference(
    g: Geometry,
    x: &[f64],
    w: &[f64],
    activations: Activations,
    shift: usize,
) -> Vec<f64> {
    let Geometry {
        rows,
        heads,
        lanes,
        k,
        n,
    } = g;
    let mut out = vec![0.0f64; rows * heads * n];
    for r in 0..rows {
        for h in 0..heads {
            let from = (h + shift) % heads;
            let at = r * heads * lanes + h * lanes;
            let row = taken(activations, &x[at..at + k]);
            for j in 0..n {
                out[r * heads * n + h * n + j] =
                    (0..k).map(|i| row[i] * w[(from * n + j) * k + i]).sum();
            }
        }
    }
    out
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

/// THE TOLERANCE, from the kernel's arithmetic: a contraction's result is rounded to f16 (relative
/// step 2^-11), and a float8 bank's is rounded once more after its scale, so about 1e-3 of the
/// output scale is the expected error; 2e-2 is an order of magnitude over it and an order of
/// magnitude under the control's distance (asserted ≥ 10×).
const TOLERANCE: f64 = 2e-2;

/// `headmatmul.py` at `g` with its weight stored as `weight`, executed on the emulator against the
/// f64 model over the weights the bound bytes state (a float8 bank's codes · scales), so the
/// comparison is the kernel's arithmetic and never the quantization's. The arguments are bound in
/// the module's own parameter order ([`triton_ktir::ir::Module::parameters`]).
fn check(g: Geometry, weight: GemmWeight, seed: u64) {
    use ktir_emulator::interpreter::Arg;
    use ktir_emulator::latency::HardwareConfig;
    use triton_frontend::ttir::KernelArg;
    use triton_ktir::ir::Parameter;
    let Geometry {
        rows,
        heads,
        lanes,
        k,
        n,
    } = g;
    let geometry = scratchy_triton_splice::HeadKernelGeometry::of(
        scratchy_triton_splice::QueryHeads::new(heads as u32),
        (heads * lanes) as u32,
        k as u32,
        (heads * n) as u32,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let kernel = scratchy_triton_splice::head_matmul_kernel(geometry, rows as u32, &weight)
        .unwrap_or_else(|e| panic!("{e}"));
    let mut tt = codegen::compile(kernel.src, &kernel.spec, Target::spyre())
        .unwrap_or_else(|e| panic!("codegen refused the kernel: {e}"));
    opt::make_ttir(&mut tt).unwrap_or_else(|e| panic!("make_ttir refused: {e}"));
    let mut m =
        triton_ktir::from_ttir::convert(&tt).unwrap_or_else(|e| panic!("from_ttir refused: {e}"));
    triton_ktir::make_ktir(&mut m, &[1]).unwrap_or_else(|e| panic!("make_ktir refused: {e}"));
    triton_ktir::passes::to_ktir::run(&mut m, &[1])
        .unwrap_or_else(|e| panic!("to_ktir refused: {e}"));
    let f = triton_ktir::passes::to_ktir_emit::lower(&m, Arena::global())
        .unwrap_or_else(|e| panic!("to_ktir_emit refused: {e}"));

    let mut rng = Lcg(seed);
    // The lanes past a head's first `k` are not its kernel's: large, so a read of one moves the
    // result past the tolerance.
    let mut x: Vec<f64> = (0..rows * heads * lanes)
        .map(|i| {
            let v = rng.next(0.25);
            if i % lanes < k { v } else { 8.0 }
        })
        .collect();
    // How the weight takes each head's row: a float8 bank quantizes it per row, as the checkpoint
    // states (`input_activations: dynamic, token`).
    let activations = match weight {
        GemmWeight::Fp8Dynamic => Activations::DynamicPerRow,
        GemmWeight::Dense | GemmWeight::Affine { .. } => Activations::AtValue,
    };
    // A quantized row on its own codes: each head's `k` lanes its e4m3 codes at the scale 2⁻⁹, its
    // largest magnitude the codes' largest, so its codes are the same at every precision its scale
    // is taken at (the kernel's through f16 rounds, the reference's at f32) — the comparison is the
    // kernel's arithmetic, never the input's quantization.
    if activations == Activations::DynamicPerRow {
        let fmax = f64::from(ktir_core::codec::E4M3_FMAX);
        for row in x.chunks_exact_mut(lanes) {
            let head = &mut row[..k];
            let amax = head.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            head.iter_mut()
                .for_each(|v| *v = e4m3(*v / amax * fmax) * 2f64.powi(-9));
        }
    }
    let drawn = rng.fill(heads * n * k, 0.125);
    let (codes, scales) = quantized_rows(&drawn, k);
    let f16b = |v: &[f64]| {
        ktir_core::codec::encode(&v.iter().map(|&a| a as f32).collect::<Vec<_>>(), DType::F16)
    };
    // The weights the bound bytes state, and the bytes: the draw itself at 16 bits, the codes
    // times their channel's scale at float8.
    let (w, bank, stored): (Vec<f64>, Vec<u8>, DType) = match weight {
        GemmWeight::Dense => (drawn.clone(), f16b(&drawn), DType::F16),
        GemmWeight::Fp8Dynamic => (
            codes
                .chunks(k)
                .zip(&scales)
                .flat_map(|(row, s)| row.iter().map(move |q| q * s))
                .collect(),
            codes
                .iter()
                .map(|&q| ktir_core::codec::f32_to_e4m3(q as f32))
                .collect(),
            DType::Fp8E4m3,
        ),
        GemmWeight::Affine { .. } => panic!("headmatmul.py states no affine bank"),
    };
    let operand = |ix: triton_frontend::ttir::ParamIx| -> (Vec<u8>, Vec<usize>, DType) {
        match ix.0 {
            0 => (f16b(&x), vec![rows, heads * lanes], DType::F16),
            1 => (bank.clone(), vec![heads, n * k], stored),
            2 => (
                f16b(&vec![0.0; rows * heads * n]),
                vec![rows, heads * n],
                DType::F16,
            ),
            other => panic!("headmatmul.py's parameter {other} is no pointer"),
        }
    };
    let out = triton_frontend::ttir::ParamIx(2);
    let mut out_at = None;
    let bound: Vec<(Vec<u8>, Vec<usize>, DType)> = m
        .parameters()
        .enumerate()
        .map(|(at, p)| match p {
            Parameter::Kernel(KernelArg::Param(ix)) => {
                if ix == out {
                    out_at = Some(at);
                }
                operand(ix)
            }
            Parameter::Kernel(KernelArg::Scale { of, .. }) => {
                assert_eq!(
                    of.0, 1,
                    "the bank is the kernel's one group-scaled parameter"
                );
                (f16b(&scales), vec![heads, n], DType::F16)
            }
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
        .get(&params[out_at.expect("headmatmul.py binds `desc_o`")])
        .expect("`desc_o` is written")
        .data
        .iter()
        .map(|&v| v as f64)
        .collect();
    let err = worst(&got, &reference(g, &x, &w, activations, 0));
    let control = worst(&got, &reference(g, &x, &w, activations, 1));
    println!(
        "head_matmul {stored:?} M={rows} HEADS={heads} LANES={lanes} K={k} N={n}: worst {err:.3e}, \
         control {control:.3e}"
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

/// A float8 weight is taken as its codes with one scale per output channel, a run of the head's
/// kernel depth along its row of the bank; a 16-bit one as `*fp16`.
#[test]
fn an_fp8_weight_is_taken_as_codes_with_a_scale_per_output_channel() {
    use triton_frontend::codegen::ArgSpec;
    use triton_frontend::ttir::{FloatKind, GroupScaled};
    let Geometry {
        rows,
        heads,
        lanes,
        k,
        n,
    } = ABSORB;
    let geometry = scratchy_triton_splice::HeadKernelGeometry::of(
        scratchy_triton_splice::QueryHeads::new(heads as u32),
        (heads * lanes) as u32,
        k as u32,
        (heads * n) as u32,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let stated = |weight| {
        scratchy_triton_splice::head_matmul_kernel(geometry, rows as u32, &weight)
            .unwrap_or_else(|e| panic!("{e}"))
            .spec
            .signature
            .get("desc_w")
            .cloned()
    };
    assert_eq!(
        stated(GemmWeight::Fp8Dynamic),
        Some(ArgSpec::Scaled(GroupScaled {
            codes: FloatKind::F8E4M3FN,
            value: FloatKind::F16,
            group: std::num::NonZeroU32::new(k as u32).expect("a depth is not zero"),
            activations: Activations::DynamicPerRow,
        }))
    );
    assert_eq!(
        stated(GemmWeight::Dense),
        Some(ArgSpec::parse("*fp16").expect("a signature spelling"))
    );
}

/// One stick a kernel row, two an output head.
const SMALL: Geometry = Geometry {
    rows: 1,
    heads: 4,
    lanes: 128,
    k: 64,
    n: 128,
};

/// GLM-4.7-flash's query absorption a head: the 192 un-rotated lanes of its 256 through `[192,
/// 512]`, a kernel depth that is whole 16-bit sticks and no whole float8 stick.
const ABSORB: Geometry = Geometry {
    rows: 2,
    heads: 4,
    lanes: 256,
    k: 192,
    n: 512,
};

/// GLM-4.7-flash's value decompression a head: its 512 latent lanes through `[512, 256]`.
const DECOMPRESS: Geometry = Geometry {
    rows: 2,
    heads: 4,
    lanes: 512,
    k: 512,
    n: 256,
};

#[test]
fn dense_small() {
    check(SMALL, GemmWeight::Dense, 1);
}

#[test]
fn dense_eight_rows() {
    check(Geometry { rows: 8, ..SMALL }, GemmWeight::Dense, 2);
}

#[test]
fn dense_query_absorption() {
    check(ABSORB, GemmWeight::Dense, 3);
}

#[test]
fn dense_value_decompression() {
    check(DECOMPRESS, GemmWeight::Dense, 4);
}

/// GLM-4.7-flash's own head count at decode, both of its per-head matmuls.
#[test]
fn dense_twenty_heads() {
    check(
        Geometry {
            rows: 1,
            heads: 20,
            ..ABSORB
        },
        GemmWeight::Dense,
        5,
    );
    check(
        Geometry {
            rows: 1,
            heads: 20,
            ..DECOMPRESS
        },
        GemmWeight::Dense,
        6,
    );
}

#[test]
fn fp8_small() {
    check(SMALL, GemmWeight::Fp8Dynamic, 11);
}

#[test]
fn fp8_eight_rows() {
    check(Geometry { rows: 8, ..SMALL }, GemmWeight::Fp8Dynamic, 12);
}

#[test]
fn fp8_query_absorption() {
    check(ABSORB, GemmWeight::Fp8Dynamic, 13);
}

#[test]
fn fp8_value_decompression() {
    check(DECOMPRESS, GemmWeight::Fp8Dynamic, 14);
}

/// GLM-4.7-flash's own head count at decode, both of its per-head matmuls.
#[test]
fn fp8_twenty_heads() {
    check(
        Geometry {
            rows: 1,
            heads: 20,
            ..ABSORB
        },
        GemmWeight::Fp8Dynamic,
        15,
    );
    check(
        Geometry {
            rows: 1,
            heads: 20,
            ..DECOMPRESS
        },
        GemmWeight::Fp8Dynamic,
        16,
    );
}
