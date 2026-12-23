// SPDX-License-Identifier: Apache-2.0
//! The launch primitive runs a declared kernel: `rmsnorm` at smollm2-135m's residual stream,
//! baked from its declaration's key, launched over its declaration's grid with its buffers
//! bound where the declaration says, against the same norm computed here.
//!
//! It needs a Metal 4 GPU. One launch, of one threadgroup.

use half::{bf16, f16};
use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_target_metal_kernels as metal;
use scratchy_target_metal_kernels::launch::{Buffer, Bytes, Gpu};
use scratchy_target_metal_kernels::rmsnorm::{Rmsnorm, RmsnormLies, rmsnorm};
use scratchy_target_metal_kernels::{AppleGpu, Holds, Kernel, Placed, Scalar, Value};

type C = Smollm2_135m;
type D = AppleGpu<17, false>;

const WIDTH: usize = C::HIDDEN_SIZE as usize;
/// The bytes of one row of the stream, at either two-byte element.
const ROW: u64 = C::HIDDEN_SIZE * 2;

/// The one buffer the launch reads and writes: the row normed, its gain, and the norm.
struct Held;
impl Holds<Held> for Held {
    const BYTES: Bytes = Bytes::new(3 * ROW);
}

/// One row of the residual stream, at the checkpoint's element.
struct Stream;
impl Value for Stream {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: metal::Rows = metal::Rows::new(1);
    const COLS: metal::Cols = metal::Cols::new(C::HIDDEN_SIZE);
}
impl Placed for Stream {
    type In = Held;
    const AT: Bytes = Bytes::new(0);
}

/// The norm's gain, read as f16 beside the bf16 stream, as main's tape reads it.
struct Gain;
impl Value for Gain {
    type Elem = f16;
    const ROWS: metal::Rows = metal::Rows::new(1);
    const COLS: metal::Cols = metal::Cols::new(C::HIDDEN_SIZE);
}
impl Placed for Gain {
    type In = Held;
    const AT: Bytes = Bytes::new(ROW);
}

/// The row, normed.
struct Normed;
impl Value for Normed {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: metal::Rows = metal::Rows::new(1);
    const COLS: metal::Cols = metal::Cols::new(C::HIDDEN_SIZE);
}
impl Placed for Normed {
    type In = Held;
    const AT: Bytes = Bytes::new(2 * ROW);
}

struct Eps;
impl Scalar for Eps {
    const VALUE: f64 = C::RMS_NORM_EPS;
}

type Use = Rmsnorm<Stream, Gain, Eps, Normed, D>;

#[test]
fn a_declared_kernel_runs_where_its_declaration_binds_it() {
    let row: Vec<f32> = (0..WIDTH)
        .map(|at| (at as f32 * 0.37).sin() * 3.0)
        .collect();
    let gain: Vec<f32> = (0..WIDTH).map(|at| 0.5 + (at % 7) as f32 * 0.25).collect();

    let mut gpu = Gpu::system().expect("a Metal 4 GPU");
    let mut held = Buffer::<Held>::hold::<Held>(&gpu).expect("the buffer");
    {
        let (stream, rest) = held.bytes().split_at_mut(ROW as usize);
        let (stream, _) = stream.as_chunks_mut::<2>();
        for (entry, value) in stream.iter_mut().zip(&row) {
            *entry = bf16::from_f32(*value).to_ne_bytes();
        }
        let (gains, _) = rest.as_chunks_mut::<2>();
        for (entry, value) in gains.iter_mut().zip(&gain) {
            *entry = f16::from_f32(*value).to_ne_bytes();
        }
    }
    gpu.wire(&held);

    let scratch = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let metallib = metal::bake::bake(&Use::KEY, scratch).expect("the kernel's metallib");
    let pipeline = gpu.pipeline(&metallib, &Use::KEY).expect("its pipeline");
    let lies = RmsnormLies {
        x: held.of::<Stream>(),
        w: held.of::<Gain>(),
        y: held.of::<Normed>(),
    };
    gpu.step(|on| rmsnorm::<Stream, Gain, Eps, Normed, D>(on, [&pipeline], lies))
        .expect("the step");

    // The same norm, on the values the kernel read: each rounded to its element.
    let read: Vec<f64> = row
        .iter()
        .map(|x| f64::from(bf16::from_f32(*x).to_f32()))
        .collect();
    let mean = read.iter().map(|x| x * x).sum::<f64>() / WIDTH as f64;
    let scale = 1.0 / (mean + C::RMS_NORM_EPS).sqrt();
    let (normed, _) = held.bytes()[2 * ROW as usize..3 * ROW as usize].as_chunks::<2>();
    for (at, entry) in normed.iter().enumerate() {
        let wrote = f64::from(bf16::from_ne_bytes(*entry).to_f32());
        let exact = read[at] * scale * f64::from(f16::from_f32(gain[at]).to_f32());
        // bf16 keeps eight bits: one rounding of the product, and the f32 arithmetic before it.
        let bound = exact.abs() * 2f64.powi(-8) + 1e-6;
        assert!(
            (wrote - exact).abs() <= bound,
            "lane {at}: wrote {wrote}, exact {exact}"
        );
    }
}
