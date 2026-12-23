// SPDX-License-Identifier: Apache-2.0
//! `kernel!`: each kernel instantiated at smollm2-135m, as its forward uses it. The symbols,
//! constants and grids expected are the ones main's baked tape for the model dispatches.

use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_target_metal_kernels as metal;
use scratchy_target_metal_kernels::argmax::{Argmax, ArgmaxTokens};
use scratchy_target_metal_kernels::attention::{
    AttentionDecodeRoped, AttentionDecodeRopedAttn, AttentionDecodeRopedPartials,
    AttentionDecodeRopedThen, AttentionDecodeRows, AttentionDecodeRowsAttn,
    AttentionDecodeRowsPartials, AttentionDecodeRowsThen, AttentionDecodeRowsThen3,
    AttentionPrefillNax, AttentionPrefillNaxRoped, AttentionPrefillNaxThen,
    AttentionPrefillNaxThen3, AttentionPrefillNaxThen4, AttentionPrefillNaxThen5,
};
use scratchy_target_metal_kernels::elementwise::ResidualAdd;
use scratchy_target_metal_kernels::embed::{Embed, EmbedY};
use scratchy_target_metal_kernels::fused_add_rmsnorm::AddRmsnorm;
use scratchy_target_metal_kernels::fused_gate_up_silu_mul::{GateUpRow, GateUpRowY, GateUpTile};
use scratchy_target_metal_kernels::gemm::{
    GemmBlocked, GemmNax, GemmTile, GemmTileF16, Gemv, GemvY,
};
use scratchy_target_metal_kernels::rmsnorm::Rmsnorm;
use scratchy_target_metal_kernels::rope::RopeAppend;
use scratchy_target_metal_kernels::row_program::AddRmsnormRows;
use scratchy_target_metal_kernels::sample_rows::{
    ArgmaxSampledRows, ArgmaxSampledRowsGathered, ArgmaxSampledRowsThen, ArgmaxSampledRowsTokens,
};
use scratchy_target_metal_kernels::sampling::{
    Drawn, DrawnCounts, DrawnHistogram, DrawnPartials, DrawnProbs, DrawnSampledRows,
    DrawnSampledRowsCounts, DrawnSampledRowsGathered, DrawnSampledRowsHistogram,
    DrawnSampledRowsPartials, DrawnSampledRowsProbs, DrawnSampledRowsStaged, DrawnSampledRowsThen,
    DrawnSampledRowsThen3, DrawnSampledRowsThen8, DrawnSampledRowsTokens, DrawnStaged, DrawnThen,
    DrawnThen3, DrawnThen4, DrawnThen5, DrawnThen6, DrawnThen7, DrawnTokens,
};
use scratchy_target_metal_kernels::silu_mul::SiluMul;
use scratchy_target_metal_kernels::state::{SamplingConsts, SamplingSeen};
use scratchy_target_metal_kernels::{AppleGpu, Kernel, Scalar, Step, Value, Workload};

type C = Smollm2_135m;

/// `K`'s kernel compiled from its shader with its key's constants compiled in: its symbol is
/// one its library instantiates, and each constant the shader reads is one the key sets.
fn baked<K: Kernel>() {
    let scratch = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let metallib = metal::bake::bake(&K::KEY, scratch);
    assert!(metallib.is_ok(), "{:?}: {:?}", K::KEY, metallib.err());
}

/// The residual stream at one token a step: `[1, hidden_size]` of the checkpoint's element.
struct Hidden;
impl Value for Hidden {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: metal::Rows = metal::Rows::new(1);
    const COLS: metal::Cols = metal::Cols::new(C::HIDDEN_SIZE);
}

/// A norm's gain: `[hidden_size]`. Main's tape reads it as f16 beside bf16 activations.
struct Gain;
impl Value for Gain {
    type Elem = half::f16;
    const ROWS: metal::Rows = metal::Rows::new(1);
    const COLS: metal::Cols = metal::Cols::new(C::HIDDEN_SIZE);
}

/// `eps=rms_norm_eps`, as `llama.py` writes it at each `rmsnorm`.
struct Eps;
impl Scalar for Eps {
    const VALUE: f64 = C::RMS_NORM_EPS;
}

type Norm = Rmsnorm<Hidden, Gain, Eps, Hidden, AppleGpu<17, false>>;

/// smollm2-135m is bf16 with f16 gains, 576 wide, eps 1e-5: the bf16/f16 kernel, its five
/// constants by name, and one threadgroup a row of 1024 threads, the power of two covering 576.
#[test]
fn rmsnorm_at_smollm2_135m() {
    baked::<Norm>();
    assert_eq!(<Norm as Kernel>::KEY.library, "rmsnorm");
    assert_eq!(
        <Norm as Kernel>::KEY.symbol,
        "rmsnorm_bf16_s_f16_specialized"
    );
    assert_eq!(
        <Norm as Kernel>::KEY.uints,
        [
            ("RMSNORM_M", 1),
            ("RMSNORM_HIDDEN_SIZE", 576),
            ("RMSNORM_THREADS", 1024),
        ]
    );
    assert_eq!(
        <Norm as Kernel>::KEY.floats,
        [("RMSNORM_EPS", 1e-5), ("RMSNORM_WEIGHT_OFFSET", 0.0)]
    );
    assert_eq!(<Norm as Kernel>::KEY.ints, []);
    assert_eq!(<Norm as Kernel>::KEY.bools, []);
    assert_eq!(
        (
            <Norm as Kernel>::GRID.instances(),
            <Norm as Kernel>::GRID.lanes()
        ),
        ([1, 1, 1], [1024, 1, 1])
    );
    // It states no `requires`: every use meets it.
    const { assert!(<Norm as Kernel>::REQUIRES) };
}

/// A kernel of a library that includes `shaders/kv_int8.h` states the codec's numbers
/// (`scratchy_layers::kv_int8`) before its own: main wrote them into a header its build
/// script generated. What is left is the kernel's own unsigned and real constants.
type Own = (
    &'static [(&'static str, u64)],
    &'static [(&'static str, f64)],
);
fn own(key: metal::Key) -> Own {
    assert_eq!(
        key.uints[..5],
        [
            ("KV_SIGN_SHIFT_1", 30),
            ("KV_SIGN_SHIFT_2", 27),
            ("KV_SIGN_LAST_SHIFT", 31),
            ("KV_MIN_HEAD_DIM", 64),
            ("KV_MAX_HEAD_DIM", 512),
        ]
    );
    assert_eq!(
        key.ulongs,
        [
            ("KV_SIGN_SEED", 0x9E37_79B9_7F4A_7C15),
            ("KV_SIGN_MUL_1", 0xBF58_476D_1CE4_E5B9),
            ("KV_SIGN_MUL_2", 0x94D0_49BB_1331_11EB),
        ]
    );
    assert_eq!(
        key.floats[..2],
        [("KV_MAX_CODE", 127.0), ("KV_MIN_CODE", -128.0)]
    );
    (&key.uints[5..], &key.floats[2..])
}

/// The bake refuses a key its shader does not hold: a symbol the library does not
/// instantiate, and a constant the shader reads that the key leaves unset.
#[test]
fn a_key_its_shader_does_not_hold_does_not_bake() {
    use metal::bake::{Failure, bake};
    let scratch = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let key = <Norm as Kernel>::KEY;
    assert!(bake(&key, scratch).is_ok());
    let unnamed = metal::Key {
        symbol: "rmsnorm_bf16_s_f16",
        ..key
    };
    assert!(matches!(bake(&unnamed, scratch), Err(Failure::Symbol)));
    let unset = metal::Key { floats: &[], ..key };
    assert!(matches!(bake(&unset, scratch), Err(Failure::Compile)));
}

/// `rope_theta`, `head_dim` and `rope_scaling` as `llama.py` hands them to `rope_table`.
struct Theta;
impl Scalar for Theta {
    const VALUE: f64 = C::ROPE_THETA;
}
struct Head;
impl Scalar for Head {
    const VALUE: f64 = C::HEAD_DIM as f64;
}
struct Scaling;
impl Scalar for Scaling {
    const VALUE: f64 = C::ROPE_SCALING;
}

/// smollm2-135m scales no frequency, so `rope_table` claims its table, and fills it as it is
/// declared: each position's cos then sin at the base 100000 over a head of 64, in bf16, every
/// entry the one main's loader holds for it. A checkpoint that scales its frequencies is not
/// this kernel's.
#[test]
fn the_rope_table_is_filled_from_the_checkpoints_base_and_head() {
    use scratchy_target_metal_kernels::rope::RopeTable;
    const { assert!(RopeTable::<Theta, Head, Scaling, Rotary>::REQUIRES) };
    struct Scaled;
    impl Scalar for Scaled {
        const VALUE: f64 = 32.0;
    }
    const { assert!(!RopeTable::<Theta, Head, Scaled, Rotary>::REQUIRES) };

    let (rows, dim) = (8192usize, 64usize);
    let mut table = vec![half::bf16::ZERO; rows * dim];
    RopeTable::<Theta, Head, Scaling, Rotary>::fill(&mut table);
    let bf16 = |x: f64| half::bf16::from_f32(x as f32).to_bits();
    for (pos, row) in table.chunks_exact(dim).enumerate() {
        for i in 0..dim / 2 {
            let angle = pos as f64 * (1.0 / 100000.0_f64.powf(2.0 * i as f64 / dim as f64));
            assert_eq!(row[i].to_bits(), bf16(angle.cos()), "cos at {pos}, {i}");
            assert_eq!(
                row[dim / 2 + i].to_bits(),
                bf16(angle.sin()),
                "sin at {pos}, {i}"
            );
        }
    }
}

/// llama-3.2-1b's config scales its rope (`rope_scaling`: factor 32, low 1, high 4, a first
/// context of 8192) at the base 500000 over a head of 64, to 131072 positions.
mod stretched {
    use super::{Checkpoint, Scalar, Value, metal};
    pub type C = scratchy_models::llama::Llama3_2_1b;
    pub struct Theta;
    impl Scalar for Theta {
        const VALUE: f64 = C::ROPE_THETA;
    }
    pub struct Head;
    impl Scalar for Head {
        const VALUE: f64 = C::HEAD_DIM as f64;
    }
    pub struct Scaling;
    impl Scalar for Scaling {
        const VALUE: f64 = C::ROPE_SCALING;
    }
    pub struct Low;
    impl Scalar for Low {
        const VALUE: f64 = C::ROPE_SCALING_LOW_FREQ_FACTOR;
    }
    pub struct High;
    impl Scalar for High {
        const VALUE: f64 = C::ROPE_SCALING_HIGH_FREQ_FACTOR;
    }
    pub struct First;
    impl Scalar for First {
        const VALUE: f64 = C::ROPE_SCALING_ORIGINAL_MAX_POSITION_EMBEDDINGS as f64;
    }
    pub struct Rotary;
    impl Value for Rotary {
        type Elem = <C as Checkpoint>::Elem;
        const ROWS: metal::Rows = metal::Rows::new(C::MAX_POSITION_EMBEDDINGS);
        const COLS: metal::Cols = metal::Cols::new(C::HEAD_DIM);
    }
}

/// Exactly one of the two tables claims a checkpoint's: the stretched one llama-3.2-1b's, the
/// plain one smollm2-135m's. The stretched table is filled as declared: every entry is the one
/// transformers' `llama3` scaling gives it (`_compute_llama3_parameters`), which is main's
/// loader's arithmetic, in bf16.
#[test]
fn the_rope_table_of_a_checkpoint_that_stretches_its_long_waves() {
    use scratchy_target_metal_kernels::rope::{RopeTable, RopeTableStretched};
    use stretched as s;
    type Stretched =
        RopeTableStretched<s::Theta, s::Head, s::Scaling, s::Low, s::High, s::First, s::Rotary>;
    const { assert!(Stretched::REQUIRES) };
    const { assert!(!RopeTable::<s::Theta, s::Head, s::Scaling, s::Rotary>::REQUIRES) };
    // smollm2-135m states no scaling: its fields are 0, and the plain table is its.
    struct Unstated;
    impl Scalar for Unstated {
        const VALUE: f64 = 0.0;
    }
    const {
        assert!(
            !RopeTableStretched::<Theta, Head, Scaling, Unstated, Unstated, Unstated, Rotary>::REQUIRES
        )
    };

    let (rows, dim) = (131072usize, 64usize);
    assert_eq!(<s::Rotary as Value>::ROWS.get(), rows as u64);
    let (base, factor, low, high, first) = (500000.0_f64, 32.0_f64, 1.0_f64, 4.0_f64, 8192.0_f64);
    let turns: Vec<f64> = (0..dim / 2)
        .map(|i| {
            let plain = 1.0 / base.powf(2.0 * i as f64 / dim as f64);
            let wave = 2.0 * std::f64::consts::PI / plain;
            let slowed = if wave > first / low {
                plain / factor
            } else {
                plain
            };
            let smooth = (first / wave - low) / (high - low);
            let medium = wave >= first / high && wave <= first / low;
            match medium {
                true => (1.0 - smooth) * slowed / factor + smooth * slowed,
                false => slowed,
            }
        })
        .collect();
    // The three bands are all in the table: the test would not tell them apart otherwise.
    let plain = |i: usize| 1.0 / base.powf(2.0 * i as f64 / dim as f64);
    assert_eq!(turns[0], plain(0));
    assert_eq!(turns[dim / 2 - 1], plain(dim / 2 - 1) / factor);
    assert!((0..dim / 2).any(|i| turns[i] != plain(i) && turns[i] != plain(i) / factor));

    let mut table = vec![half::bf16::ZERO; rows * dim];
    Stretched::fill(&mut table);
    let bf16 = |x: f64| half::bf16::from_f32(x as f32).to_bits();
    for (pos, row) in table.chunks_exact(dim).enumerate() {
        for (i, turn) in turns.iter().enumerate() {
            let angle = pos as f64 * turn;
            assert_eq!(row[i].to_bits(), bf16(angle.cos()), "cos at {pos}, {i}");
            assert_eq!(
                row[dim / 2 + i].to_bits(),
                bf16(angle.sin()),
                "sin at {pos}, {i}"
            );
        }
    }
}

type D = AppleGpu<17, false>;
/// The residual stream of a step of `ROWS` tokens.
struct Stream<const ROWS: u64>;
impl<const ROWS: u64> Value for Stream<ROWS> {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: metal::Rows = metal::Rows::new(ROWS);
    const COLS: metal::Cols = metal::Cols::new(C::HIDDEN_SIZE);
}

type AddNorm = AddRmsnorm<Stream<8>, Stream<8>, Gain, Eps, Stream<8>, Stream<8>, D>;
type AddNormRows<const ROWS: u64> =
    AddRmsnormRows<Stream<ROWS>, Stream<ROWS>, Gain, Eps, Stream<ROWS>, Stream<ROWS>, D>;

// An add and the norm of its sum run as a row program up to five rows and as the fused kernel
// past them: exactly one at every step.
const _: () = {
    assert!(<AddNormRows<1> as Kernel>::REQUIRES);
    assert!(<AddNormRows<5> as Kernel>::REQUIRES);
    assert!(!<AddNormRows<8> as Kernel>::REQUIRES);
    assert!(
        !<AddRmsnorm<Stream<5>, Stream<5>, Gain, Eps, Stream<5>, Stream<5>, D> as Kernel>::REQUIRES
    );
    assert!(<AddNorm as Kernel>::REQUIRES);
};

/// The embedding's rows at one token a step, as the forward's first add reads them.
type Embedded = EmbedY<Weave<Step<1, 1, 1, 128, 2048, 0, 0>>, Table, Table, Absent, Absent>;

// A row program reads rows a step computed. The add of the embedded rows is the fused
// kernel's at any count of rows, as it is on main's tape: exactly one at that use too.
const _: () = {
    assert!(<Embedded as Value>::GATHERED);
    assert!(!<Stream<1> as Value>::GATHERED);
    assert!(
        !<AddRmsnormRows<Stream<1>, Embedded, Gain, Eps, Stream<1>, Stream<1>, D> as Kernel>::REQUIRES
    );
    assert!(
        <AddRmsnorm<Stream<1>, Embedded, Gain, Eps, Stream<1>, Stream<1>, D> as Kernel>::REQUIRES
    );
};

/// A few rows' add and norm are one program of six instructions: both rows loaded, summed,
/// normed, the sum stored over the residual and the norm in a buffer of its own.
#[test]
fn a_few_rows_add_and_norm_are_a_row_program() {
    baked::<AddNormRows<1>>();
    assert_eq!(<AddNormRows<1> as Kernel>::KEY.library, "row_program");
    assert_eq!(
        <AddNormRows<1> as Kernel>::KEY.symbol,
        "row_program_bf16_s_f16"
    );
    assert_eq!(
        <AddNormRows<1> as Kernel>::KEY.uints,
        [
            ("RP_WIDTH", 576),
            ("RP_THREADS", 1024),
            ("RP_LEN", 6),
            ("RP_WORD_0", 0),
            ("RP_WORD_1", 272),
            ("RP_WORD_2", 4129),
            ("RP_WORD_3", 562),
            ("RP_WORD_4", 517),
            ("RP_WORD_5", 789),
        ]
    );
    assert_eq!(
        <AddNormRows<1> as Kernel>::KEY.floats,
        [
            ("RP_F_0", 0.0),
            ("RP_G_0", 0.0),
            ("RP_F_1", 0.0),
            ("RP_G_1", 0.0),
            ("RP_F_2", 0.0),
            ("RP_G_2", 0.0),
            ("RP_F_3", 1e-5),
            ("RP_G_3", 0.0),
            ("RP_F_4", 0.0),
            ("RP_G_4", 0.0),
            ("RP_F_5", 0.0),
            ("RP_G_5", 0.0),
        ]
    );
    assert_eq!(<AddNormRows<1> as Kernel>::KEY.ints, []);
    assert_eq!(<AddNormRows<1> as Kernel>::KEY.bools, []);
    assert_eq!(
        (
            <AddNormRows<4> as Kernel>::GRID.instances(),
            <AddNormRows<4> as Kernel>::GRID.lanes()
        ),
        ([4, 1, 1], [1024, 1, 1])
    );
}

/// `fused_add_rmsnorm` claims an add and the norm of its sum. It writes both in place: the sum
/// in the residual's buffer, the norm in the delta's.
#[test]
fn add_rmsnorm_claims_a_subtree_and_writes_in_place() {
    baked::<AddNorm>();
    assert_eq!(<AddNorm as Kernel>::KEY.library, "fused_add_rmsnorm");
    assert_eq!(
        <AddNorm as Kernel>::KEY.symbol,
        "fused_add_rmsnorm_bf16_s_f16_specialized"
    );
    assert_eq!(
        <AddNorm as Kernel>::KEY.uints,
        [
            ("FUSED_ARN_M", 8),
            ("FUSED_ARN_HIDDEN_SIZE", 576),
            ("FUSED_ARN_THREADS", 1024),
        ]
    );
    assert_eq!(
        <AddNorm as Kernel>::KEY.floats,
        [("FUSED_ARN_EPS", 1e-5), ("FUSED_ARN_WEIGHT_OFFSET", 0.0)]
    );
    assert_eq!(<AddNorm as Kernel>::KEY.ints, []);
    assert_eq!(<AddNorm as Kernel>::KEY.bools, []);
    assert_eq!(<AddNorm as Kernel>::GRID.lanes(), [1024, 1, 1]);
}

/// A dense weight's one tensor, as a checkpoint stores it: an output a row.
struct Codes<W>(std::marker::PhantomData<W>);
impl<W: Value> Value for Codes<W> {
    type Elem = W::Elem;
    const ROWS: metal::Rows = metal::Rows::new(W::COLS.get());
    const COLS: metal::Cols = metal::Cols::new(W::ROWS.get());
}

/// A tensor a weight's storage does not state: a dense weight's scale, and its offset.
struct Absent;
impl Value for Absent {
    type Elem = metal::Unstated;
    const ROWS: metal::Rows = metal::Rows::new(0);
    const COLS: metal::Cols = metal::Cols::new(0);
}

/// `q_proj`, as its arch states it: `[hidden_size, heads * head_dim]`, of the checkpoint's element.
struct QProj;
impl Value for QProj {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: metal::Rows = metal::Rows::new(C::HIDDEN_SIZE);
    const COLS: metal::Cols = metal::Cols::new(C::NUM_ATTENTION_HEADS * C::HEAD_DIM);
}

/// The residual stream of a 512-token prefill step.
struct Prompt;
impl Value for Prompt {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: metal::Rows = metal::Rows::new(512);
    const COLS: metal::Cols = metal::Cols::new(C::HIDDEN_SIZE);
}

/// A matmul's output takes its rows from the activation and its columns from the weight's
/// outputs: one token through `q_proj` is `[1, 576]`.
#[test]
fn a_gemm_writes_its_rows_by_the_weights_outputs() {
    type Y = GemvY<Hidden, QProj, Codes<QProj>, Absent, Absent>;
    assert_eq!(<Y as Value>::ROWS.get(), 1);
    assert_eq!(<Y as Value>::COLS.get(), 576);
}

/// One token: the matrix-vector kernel claims it, 144 threadgroups of four outputs.
#[test]
fn one_row_runs_the_gemv() {
    type Use = Gemv<
        Hidden,
        QProj,
        Codes<QProj>,
        Absent,
        Absent,
        GemvY<Hidden, QProj, Codes<QProj>, Absent, Absent>,
        D,
    >;
    baked::<Use>();
    assert_eq!(
        (<Use as Kernel>::KEY.library, <Use as Kernel>::KEY.symbol),
        ("gemm", "gemv_bf16_specialized")
    );
    assert_eq!(
        <Use as Kernel>::KEY.uints,
        [("GEMM_M", 1), ("GEMM_N", 576), ("GEMM_K", 576)]
    );
    assert_eq!(<Use as Kernel>::KEY.ints, []);
    assert_eq!(<Use as Kernel>::KEY.floats, []);
    assert_eq!(<Use as Kernel>::KEY.bools, []);
    assert_eq!(
        (
            <Use as Kernel>::GRID.instances(),
            <Use as Kernel>::GRID.lanes()
        ),
        ([144, 1, 1], [256, 1, 1])
    );
}

/// A step's residual stream stored as f16: `ROWS` rows of the checkpoint's width.
struct F16Rows<const ROWS: u64>;
impl<const ROWS: u64> Value for F16Rows<ROWS> {
    type Elem = half::f16;
    const ROWS: metal::Rows = metal::Rows::new(ROWS);
    const COLS: metal::Cols = metal::Cols::new(C::HIDDEN_SIZE);
}

/// `q_proj` held in f16, the element an f16 step's matmul reads its weight in.
struct QProjF16;
impl Value for QProjF16 {
    type Elem = half::f16;
    const ROWS: metal::Rows = <QProj as Value>::ROWS;
    const COLS: metal::Cols = <QProj as Value>::COLS;
}

/// Exactly one of the matmul's bodies claims a use, by its rows, its widths, its element and
/// the chip. One token is the matrix-vector kernel's on any chip, in either element. A 512-row
/// prefill of a 576-wide bf16 matmul is the matrix unit's where the chip has one (576 is nine
/// tiles of 64), and the blocked body's where it has none; in f16 it is the one f16 body's. A
/// body with no symbol for a use's elements does not claim it.
const _: () = {
    type Out<X, W> = GemvY<X, W, Codes<W>, Absent, Absent>;
    const fn claims<X: Value, W: Value, G: scratchy_target_metal_kernels::Device>() -> [bool; 5] {
        [
            <Gemv<X, W, Codes<W>, Absent, Absent, Out<X, W>, G> as Kernel>::REQUIRES,
            <GemmNax<X, W, Codes<W>, Absent, Absent, Out<X, W>, G> as Kernel>::REQUIRES,
            <GemmBlocked<X, W, Codes<W>, Absent, Absent, Out<X, W>, G> as Kernel>::REQUIRES,
            <GemmTile<X, W, Codes<W>, Absent, Absent, Out<X, W>, G> as Kernel>::REQUIRES,
            <GemmTileF16<X, W, Codes<W>, Absent, Absent, Out<X, W>, G> as Kernel>::REQUIRES,
        ]
    }
    const fn only(claims: [bool; 5], which: usize) -> bool {
        let mut i = 0;
        while i < 5 {
            if claims[i] != (i == which) {
                return false;
            }
            i += 1;
        }
        true
    }
    const fn none(claims: [bool; 5]) -> bool {
        only(claims, 5)
    }
    assert!(only(claims::<Hidden, QProj, AppleGpu<17, false>>(), 0));
    assert!(only(claims::<Hidden, QProj, AppleGpu<16, false>>(), 0));
    assert!(only(claims::<Prompt, QProj, AppleGpu<17, false>>(), 1));
    assert!(only(claims::<Prompt, QProj, AppleGpu<16, false>>(), 2));
    assert!(only(
        claims::<Rows8<576, Act>, QProj, AppleGpu<17, false>>(),
        0
    ));
    assert!(only(
        claims::<F16Rows<1>, QProjF16, AppleGpu<17, false>>(),
        0
    ));
    assert!(only(
        claims::<F16Rows<512>, QProjF16, AppleGpu<17, false>>(),
        4
    ));
    assert!(only(
        claims::<F16Rows<512>, QProjF16, AppleGpu<16, false>>(),
        4
    ));
    // A use no body states a symbol for has no symbol and no claim: a dense matmul reads its
    // weight in its activations' element.
    assert!(none(claims::<F16Rows<1>, QProj, AppleGpu<17, false>>()));
    assert!(none(claims::<Prompt, QProjF16, AppleGpu<17, false>>()));
    type Stray = GemmTileF16<Prompt, QProj, Codes<QProj>, Absent, Absent, Out<Prompt, QProj>, D>;
    assert!(!<Stray>::PICKED.1);
};

/// The matrix unit's body reads its dimensions as signed counts, K then N then M.
#[test]
fn the_matrix_units_gemm_states_signed_dimensions() {
    type Use = GemmNax<
        Prompt,
        QProj,
        Codes<QProj>,
        Absent,
        Absent,
        GemvY<Prompt, QProj, Codes<QProj>, Absent, Absent>,
        D,
    >;
    baked::<Use>();
    assert_eq!(<Use as Kernel>::KEY.build, metal::launch::Build::PRIMITIVES);
    assert_eq!(
        (<Use as Kernel>::KEY.library, <Use as Kernel>::KEY.symbol),
        ("quantized_qmm_nax", "gemm_nax_bf16_dense")
    );
    assert_eq!(
        <Use as Kernel>::KEY.ints,
        [("QMM_K", 576), ("QMM_N", 576), ("QMM_M", 512)]
    );
    assert_eq!(<Use as Kernel>::KEY.uints, []);
    assert_eq!(<Use as Kernel>::KEY.floats, []);
    assert_eq!(<Use as Kernel>::KEY.bools, []);
    assert_eq!(
        (
            <Use as Kernel>::GRID.instances(),
            <Use as Kernel>::GRID.lanes()
        ),
        ([9, 8, 1], [32, 2, 2])
    );
}

/// `embed_tokens`: `[vocab_size, hidden_size]`.
struct Table;
impl Value for Table {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: metal::Rows = metal::Rows::new(C::VOCAB_SIZE);
    const COLS: metal::Cols = metal::Cols::new(C::HIDDEN_SIZE);
}

/// A SwiGLU's gate or up at one token: `[1, intermediate_size]`.
struct Mlp;
impl Value for Mlp {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: metal::Rows = metal::Rows::new(1);
    const COLS: metal::Cols = metal::Cols::new(C::INTERMEDIATE_SIZE);
}

/// The embedding gathers a row of 576 a token of the step, of the table's element.
#[test]
fn embed_gathers_the_tables_rows() {
    type Ids = Weave<Step<1, 1, 1, 128, 2048, 0, 0>>;
    type Y = EmbedY<Ids, Table, Table, Absent, Absent>;
    assert_eq!(
        (<Y as Value>::ROWS.get(), <Y as Value>::COLS.get()),
        (1, 576)
    );
    type Wide = EmbedY<Weave<Step<64, 64, 1, 128, 2048, 0, 0>>, Table, Table, Absent, Absent>;
    assert_eq!(<Wide as Value>::ROWS.get(), 64);
    type Use = Embed<Ids, Table, Table, Absent, Absent, Y, D>;
    baked::<Use>();
    assert_eq!(
        (<Use as Kernel>::KEY.library, <Use as Kernel>::KEY.symbol),
        ("embed", "embed_bf16_specialized")
    );
    assert_eq!(
        <Use as Kernel>::KEY.uints,
        [("EMBED_M", 1), ("EMBED_HIDDEN_SIZE", 576)]
    );
    assert_eq!(<Use as Kernel>::KEY.ints, []);
    assert_eq!(<Use as Kernel>::KEY.floats, []);
    assert_eq!(<Use as Kernel>::KEY.bools, []);
}

/// The SwiGLU activation claims `silu(gate) * up` whole: 1536 elements a token, six
/// threadgroups of 256.
#[test]
fn silu_mul_claims_the_activation_and_the_product() {
    type Use = SiluMul<Mlp, Mlp, Mlp, D>;
    baked::<Use>();
    assert_eq!(
        (<Use as Kernel>::KEY.library, <Use as Kernel>::KEY.symbol),
        ("silu_mul", "silu_mul_bf16")
    );
    assert_eq!(<Use as Kernel>::KEY.uints[0].1, 1536);
    assert_eq!(<Use as Kernel>::GRID.instances(), [6, 1, 1]);
}

/// The residual add takes no constant and writes its sum in the residual's buffer.
#[test]
fn residual_add_writes_in_place() {
    type Use = ResidualAdd<Hidden, Hidden, Hidden, D>;
    baked::<Use>();
    assert_eq!(<Use as Kernel>::KEY.symbol, "residual_add_bf16_specialized");
    assert_eq!(<Use as Kernel>::KEY.uints, []);
    assert_eq!(<Use as Kernel>::KEY.ints, []);
    assert_eq!(<Use as Kernel>::KEY.floats, []);
    assert_eq!(<Use as Kernel>::KEY.bools, []);
    assert_eq!(<Use as Kernel>::GRID.instances(), [3, 1, 1]);
}

/// `mlp.gate_proj` or `mlp.up_proj`, as its arch states it: `[hidden_size, intermediate_size]`.
struct MlpProj;
impl Value for MlpProj {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: metal::Rows = metal::Rows::new(C::HIDDEN_SIZE);
    const COLS: metal::Cols = metal::Cols::new(C::INTERMEDIATE_SIZE);
}

/// One token's gated MLP is one kernel: both projections and the activation, 384 threadgroups
/// of four outputs, reading `gate_proj` and `up_proj` as one buffer.
#[test]
fn one_rows_gated_mlp_is_one_kernel_over_both_weights() {
    type Y = GateUpRowY<
        Hidden,
        MlpProj,
        MlpProj,
        Codes<MlpProj>,
        Absent,
        Absent,
        Codes<MlpProj>,
        Absent,
        Absent,
    >;
    assert_eq!(
        (<Y as Value>::ROWS.get(), <Y as Value>::COLS.get()),
        (1, 1536)
    );
    type Use = GateUpRow<
        Hidden,
        MlpProj,
        MlpProj,
        Codes<MlpProj>,
        Absent,
        Absent,
        Codes<MlpProj>,
        Absent,
        Absent,
        Y,
        D,
    >;
    baked::<Use>();
    assert_eq!(
        (<Use as Kernel>::KEY.library, <Use as Kernel>::KEY.symbol),
        (
            "fused_gate_up_silu_mul",
            "fused_gate_up_silu_mul_decode_bf16_specialized"
        )
    );
    assert_eq!(
        <Use as Kernel>::KEY.uints,
        [
            ("FUSED_MLP_DECODE_M", 1),
            ("FUSED_MLP_DECODE_N", 1536),
            ("FUSED_MLP_DECODE_K", 576),
        ]
    );
    assert_eq!(
        <Use as Kernel>::KEY.bools,
        [("FUSED_MLP_DECODE_IS_GELU", false)]
    );
    assert_eq!(<Use as Kernel>::KEY.ints, []);
    assert_eq!(<Use as Kernel>::KEY.floats, []);
    assert_eq!(
        (
            <Use as Kernel>::GRID.instances(),
            <Use as Kernel>::GRID.lanes()
        ),
        ([384, 1, 1], [256, 1, 1])
    );
}

/// A 512-row prefill's gated MLP runs the tiled body: 48 by 16 tiles of 32. Exactly one of the
/// two bodies claims a use.
#[test]
fn a_prefills_gated_mlp_runs_the_tiles() {
    type Y = GateUpRowY<
        Prompt,
        MlpProj,
        MlpProj,
        Codes<MlpProj>,
        Absent,
        Absent,
        Codes<MlpProj>,
        Absent,
        Absent,
    >;
    type Use = GateUpTile<
        Prompt,
        MlpProj,
        MlpProj,
        Codes<MlpProj>,
        Absent,
        Absent,
        Codes<MlpProj>,
        Absent,
        Absent,
        Y,
        D,
    >;
    baked::<Use>();
    assert_eq!(
        <Use as Kernel>::KEY.symbol,
        "fused_gate_up_silu_mul_gemm_steel_bf16_specialized"
    );
    assert_eq!(
        (
            <Use as Kernel>::GRID.instances(),
            <Use as Kernel>::GRID.lanes()
        ),
        ([48, 16, 1], [128, 1, 1])
    );
    const {
        assert!(<Use as Kernel>::REQUIRES);
        assert!(
            !<GateUpRow<
                Prompt,
                MlpProj,
                MlpProj,
                Codes<MlpProj>,
                Absent,
                Absent,
                Codes<MlpProj>,
                Absent,
                Absent,
                Y,
                D,
            > as Kernel>::REQUIRES
        );
        type One = GateUpRowY<
            Hidden,
            MlpProj,
            MlpProj,
            Codes<MlpProj>,
            Absent,
            Absent,
            Codes<MlpProj>,
            Absent,
            Absent,
        >;
        assert!(
            <GateUpRow<
                Hidden,
                MlpProj,
                MlpProj,
                Codes<MlpProj>,
                Absent,
                Absent,
                Codes<MlpProj>,
                Absent,
                Absent,
                One,
                D,
            > as Kernel>::REQUIRES
        );
        assert!(
            !<GateUpTile<
                Hidden,
                MlpProj,
                MlpProj,
                Codes<MlpProj>,
                Absent,
                Absent,
                Codes<MlpProj>,
                Absent,
                Absent,
                One,
                D,
            > as Kernel>::REQUIRES
        );
    };
}

/// What an inference weaves the kinds with at smollm2-135m and a point of the workload: each
/// fact a kind names is the checkpoint's or the point's.
struct Weave<W>(std::marker::PhantomData<W>);
impl<W: Workload> scratchy_target_metal_kernels::state::TokensFacts for Weave<W> {
    const TOKENS: u64 = W::TOKENS;
    const LIVE: u64 = W::LIVE;
}
impl<W: Workload> scratchy_target_metal_kernels::state::PositionsFacts for Weave<W> {
    const TOKENS: u64 = W::TOKENS;
}
impl<W: Workload> scratchy_target_metal_kernels::state::SlotsFacts for Weave<W> {
    const TOKENS: u64 = W::TOKENS;
}
impl<W: Workload> scratchy_target_metal_kernels::state::BlocksFacts for Weave<W> {
    const LIVE: u64 = W::LIVE;
    const SEQUENCES: u64 = W::SEQUENCES;
    const SEQUENCE_PAGES: u64 = W::SEQUENCE_PAGES;
    const REACHED: u64 = W::REACHED;
    const PAGE_ROWS: u64 = W::PAGE_ROWS;
}
impl<W: Workload> scratchy_target_metal_kernels::state::SamplingFacts for Weave<W> {
    const SEQUENCES: u64 = W::SEQUENCES;
    const DRAWN: u64 = W::DRAWN;
    const HISTORY: u64 = W::HISTORY;
    const VOCAB_SIZE: u64 = C::VOCAB_SIZE;
}
impl<W: Workload> scratchy_target_metal_kernels::state::KvFacts for Weave<W> {
    const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
    const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
    const HEAD_DIM: u64 = C::HEAD_DIM;
    type Act = <C as Checkpoint>::Elem;
    const PAGE_ROWS: u64 = W::PAGE_ROWS;
    const SEQUENCE_PAGES: u64 = W::SEQUENCE_PAGES;
    const SEQUENCES: u64 = W::SEQUENCES;
}

/// Eight rows of one sequence, as main runs it: pages of 16 rows, 128 pages a sequence.
type Woven = Weave<Step<8, 8, 1, 128, 2048, 0, 0>>;

/// A step of eight rows: each projection's output.
struct Rows8<const COLS: u64, E>(std::marker::PhantomData<E>);
impl<const COLS: u64, E: scratchy_target_metal_kernels::Elem> Value for Rows8<COLS, E> {
    type Elem = E;
    const ROWS: metal::Rows = metal::Rows::new(8);
    const COLS: metal::Cols = metal::Cols::new(COLS);
}
type Act = <C as Checkpoint>::Elem;

/// The rope table: a row a position, `head_dim` wide, its cosines then its sines.
struct Rotary;
impl Value for Rotary {
    type Elem = Act;
    const ROWS: metal::Rows = metal::Rows::new(C::MAX_POSITION_EMBEDDINGS);
    const COLS: metal::Cols = metal::Cols::new(C::HEAD_DIM);
}

/// Eight rows roped and appended, as main's eight-row tape dispatches it: nine query heads of
/// 64 threads a row, pages of 16 in chunks of 128, and every buffer of the state it writes.
#[test]
fn eight_rows_roped_and_appended() {
    type Q = Rows8<576, Act>;
    type K = Rows8<192, Act>;
    // The positions, the state and the slots are kinds: each takes what it is woven with.
    type Use = RopeAppend<Q, Woven, Rotary, K, Woven, K, Woven, Q, K, D>;
    assert_eq!(
        (<Use as Kernel>::KEY.library, <Use as Kernel>::KEY.symbol),
        ("rope", "rope_append_bf16_specialized")
    );
    baked::<Use>();
    assert_eq!(
        own(<Use as Kernel>::KEY).0,
        [
            ("ROPE_HEAD_DIM", 64),
            ("ROPE_NUM_Q_HEADS", 9),
            ("ROPE_NUM_KV_HEADS", 3),
            ("ROPE_ROT_DIM", 64),
            ("ROPE_BLOCK_SIZE", 16),
            ("ROPE_BLOCKS_PER_CHUNK", 128),
            ("ROPE_PAIR_OFF", 32),
            ("ROPE_ROPE_ON_READ", 1),
            ("ROPE_KV_INT8", 1),
        ]
    );
    assert_eq!(<Use as Kernel>::KEY.ints, []);
    assert_eq!(own(<Use as Kernel>::KEY).1, []);
    assert_eq!(<Use as Kernel>::KEY.bools, []);
    assert_eq!(
        (
            <Use as Kernel>::GRID.instances(),
            <Use as Kernel>::GRID.lanes()
        ),
        ([8, 9, 1], [64, 1, 1])
    );
    // A head of 64 is one the int8 store codes.
    const { assert!(<Use as Kernel>::REQUIRES) };
}

/// One row of a projection's output.
struct Row<const COLS: u64>;
impl<const COLS: u64> Value for Row<COLS> {
    type Elem = Act;
    const ROWS: metal::Rows = metal::Rows::new(1);
    const COLS: metal::Cols = metal::Cols::new(COLS);
}

/// One row a sequence, as main's one-row tape dispatches it at 128 pages a sequence, read
/// directly: the coded decode attention with the row's writer folded in, eight splits and the
/// threadgroup that writes, then the combine.
#[test]
fn one_row_is_roped_written_and_attended_in_two_launches() {
    // One row of one sequence.
    type Woven = Weave<Step<1, 1, 1, 128, 2048, 0, 0>>;
    // Type parameters: the state, the raw keys, the positions, the rope table, the raw values,
    // the slots, the queries and the blocks; then the output and the partials.
    type Q = Row<576>;
    type K = Row<192>;
    type Attn = AttentionDecodeRopedAttn<Woven, K, Woven, Rotary, K, Woven, Q, Woven>;
    type Partials = AttentionDecodeRopedPartials<Woven, K, Woven, Rotary, K, Woven, Q, Woven>;
    type Use = AttentionDecodeRoped<Woven, K, Woven, Rotary, K, Woven, Q, Woven, Attn, Partials, D>;
    type Then =
        AttentionDecodeRopedThen<Woven, K, Woven, Rotary, K, Woven, Q, Woven, Attn, Partials, D>;
    assert_eq!(
        (<Use as Kernel>::KEY.library, <Use as Kernel>::KEY.symbol),
        ("attention", "attention_decode_gqa_int8_bf16_specialized")
    );
    baked::<Use>();
    assert_eq!(
        own(<Use as Kernel>::KEY).0,
        [
            ("ATTN_HEAD_DIM", 64),
            ("ATTN_NUM_Q_HEADS", 9),
            ("ATTN_NUM_KV_HEADS", 3),
            ("ATTN_BLOCK_SIZE", 16),
            ("ATTN_MAX_BLOCKS_PER_SEQ", 128),
            ("ATTN_BLOCKS_PER_CHUNK", 0),
            ("ATTN_ROT_DIM", 64),
            ("ATTN_PAIR_OFF", 32),
            ("ATTN_ROPE_ON_READ", 1),
            ("ATTN_PAIR_CORESIDENT", 1),
            ("ATTN_KV_INT8", 1),
            ("ATTN_SPLITS_FC", 8),
            ("ATTN_COMBINE_GROUPS_FC", 2),
            ("ATTN_DECODE_HEADS_FC", 3),
            ("ATTN_DECODE_SG", 1),
            ("ATTN_FOLD_ROT_DIM", 64),
            ("ATTN_FOLD_PAIR_OFF", 32),
        ]
    );
    assert_eq!(<Use as Kernel>::KEY.ints, [("ATTN_WINDOW", 0)]);
    assert_eq!(own(<Use as Kernel>::KEY).1, [("ATTN_SCALE_FC", 0.125)]);
    assert_eq!(<Use as Kernel>::KEY.bools, []);
    assert_eq!(
        (
            <Use as Kernel>::GRID.instances(),
            <Use as Kernel>::GRID.lanes()
        ),
        ([1, 3, 9], [64, 1, 1])
    );
    const { assert!(<Use as Kernel>::REQUIRES) };
    // A head's maximum, sum and 64 outputs from each of 8 splits, for 9 heads, as `f32`.
    assert_eq!(<Partials as Value>::COLS.get(), 9 * 8 * 66);

    // The combine: one threadgroup a query head, which writes the output from the partials.
    assert_eq!(
        <Then as Kernel>::KEY.symbol,
        "attention_via_cache_v2_combine_bf16_specialized"
    );
    baked::<Then>();
    assert_eq!(
        own(<Then as Kernel>::KEY).0.len()
            + <Then as Kernel>::KEY.ints.len()
            + own(<Then as Kernel>::KEY).1.len()
            + <Then as Kernel>::KEY.bools.len(),
        15
    );
    assert_eq!(
        (
            <Then as Kernel>::GRID.instances(),
            <Then as Kernel>::GRID.lanes()
        ),
        ([1, 9, 1], [64, 1, 1])
    );
}

/// A step of `ROWS` rows: a projection's output.
struct Rows<const ROWS: u64, const COLS: u64>;
impl<const ROWS: u64, const COLS: u64> Value for Rows<ROWS, COLS> {
    type Elem = Act;
    const ROWS: metal::Rows = metal::Rows::new(ROWS);
    const COLS: metal::Cols = metal::Cols::new(COLS);
}

/// The rows attention at a step of `ROWS` rows over `SEQUENCES` sequences. Type parameters:
/// the queries, the positions, the rope table, the keys, the state, the values, the slots and
/// the blocks; then the roped queries and keys, the output and the partials.
type RowsUse<const ROWS: u64, const SEQUENCES: u64> = AttentionDecodeRows<
    Rows<ROWS, 576>,
    Weave<Step<ROWS, ROWS, SEQUENCES, 128, 2048, 0, 0>>,
    Rotary,
    Rows<ROWS, 192>,
    Weave<Step<ROWS, ROWS, SEQUENCES, 128, 2048, 0, 0>>,
    Rows<ROWS, 192>,
    Weave<Step<ROWS, ROWS, SEQUENCES, 128, 2048, 0, 0>>,
    Weave<Step<ROWS, ROWS, SEQUENCES, 128, 2048, 0, 0>>,
    Rows<ROWS, 576>,
    Rows<ROWS, 192>,
    Rows<ROWS, 576>,
    Rows<ROWS, 4752>,
    D,
>;

/// A step that runs 16 rows of the 64 its point holds: the residual stream.
struct Ran;
impl Value for Ran {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: metal::Rows = metal::Rows::new(64);
    const COLS: metal::Cols = metal::Cols::new(C::HIDDEN_SIZE);
    const LIVE: metal::Rows = metal::Rows::new(16);
}

/// A step that runs fewer rows than its point holds launches the same kernel, built with the
/// same constants, over a grid cut to the rows it runs along the axis that covers them: as
/// main scales a bucket's dispatch by a step's tokens. What a kernel writes runs as many rows
/// as what it reads.
#[test]
fn a_step_of_fewer_rows_cuts_a_grid_and_nothing_else() {
    type Every = Rmsnorm<Stream<64>, Gain, Eps, Stream<64>, D>;
    type Some = Rmsnorm<Ran, Gain, Eps, Ran, D>;
    assert_eq!(<Some as Kernel>::KEY, <Every as Kernel>::KEY);
    assert_eq!(<Every as Kernel>::GRID.instances(), [64, 1, 1]);
    assert_eq!(<Some as Kernel>::GRID.instances(), [16, 1, 1]);
    assert_eq!(
        <Some as Kernel>::GRID.lanes(),
        <Every as Kernel>::GRID.lanes()
    );
    type Normed = scratchy_target_metal_kernels::rmsnorm::RmsnormY<Ran, Gain, Eps>;
    const {
        assert!(<Normed as Value>::ROWS.get() == 64);
        assert!(<Normed as Value>::LIVE.get() == 16);
    };
}

/// Eight rows, as main's eight-row tape dispatches them at 128 pages a sequence, read directly:
/// the rows roped and appended, each scored over its sequence's coded keys in eight splits, and
/// the splits combined.
#[test]
fn eight_rows_are_appended_then_attended_in_three_launches() {
    type Q = Rows8<576, Act>;
    type K = Rows8<192, Act>;
    type Attn = AttentionDecodeRowsAttn<Q, Woven, Rotary, K, Woven, K, Woven, Woven>;
    type Partials = AttentionDecodeRowsPartials<Q, Woven, Rotary, K, Woven, K, Woven, Woven>;
    type Use =
        AttentionDecodeRows<Q, Woven, Rotary, K, Woven, K, Woven, Woven, Q, K, Attn, Partials, D>;
    type Scored = AttentionDecodeRowsThen<
        Q,
        Woven,
        Rotary,
        K,
        Woven,
        K,
        Woven,
        Woven,
        Q,
        K,
        Attn,
        Partials,
        D,
    >;
    type Combined = AttentionDecodeRowsThen3<
        Q,
        Woven,
        Rotary,
        K,
        Woven,
        K,
        Woven,
        Woven,
        Q,
        K,
        Attn,
        Partials,
        D,
    >;
    // The first launch is `rope_append`'s own.
    assert_eq!(
        (<Use as Kernel>::KEY.library, <Use as Kernel>::KEY.symbol),
        ("rope", "rope_append_bf16_specialized")
    );
    baked::<Use>();
    assert_eq!(
        own(<Use as Kernel>::KEY).0,
        [
            ("ROPE_HEAD_DIM", 64),
            ("ROPE_NUM_Q_HEADS", 9),
            ("ROPE_NUM_KV_HEADS", 3),
            ("ROPE_ROT_DIM", 64),
            ("ROPE_BLOCK_SIZE", 16),
            ("ROPE_BLOCKS_PER_CHUNK", 128),
            ("ROPE_PAIR_OFF", 32),
            ("ROPE_ROPE_ON_READ", 1),
            ("ROPE_KV_INT8", 1),
        ]
    );
    assert_eq!(<Use as Kernel>::KEY.ints, []);
    assert_eq!(own(<Use as Kernel>::KEY).1, []);
    assert_eq!(<Use as Kernel>::KEY.bools, []);
    assert_eq!(
        (
            <Use as Kernel>::GRID.instances(),
            <Use as Kernel>::GRID.lanes()
        ),
        ([8, 9, 1], [64, 1, 1])
    );
    const { assert!(<Use as Kernel>::REQUIRES) };

    // The second is of another library: it reads the roped queries, the rows the first staged
    // and coded, and each sequence's bounds in the step.
    assert_eq!(
        (
            <Scored as Kernel>::KEY.library,
            <Scored as Kernel>::KEY.symbol
        ),
        ("attention", "attention_decode_gqa_int8_bf16_specialized")
    );
    baked::<Scored>();
    assert_eq!(
        own(<Scored as Kernel>::KEY).0,
        [
            ("ATTN_HEAD_DIM", 64),
            ("ATTN_NUM_Q_HEADS", 9),
            ("ATTN_NUM_KV_HEADS", 3),
            ("ATTN_BLOCK_SIZE", 16),
            ("ATTN_MAX_BLOCKS_PER_SEQ", 128),
            ("ATTN_BLOCKS_PER_CHUNK", 0),
            ("ATTN_ROT_DIM", 64),
            ("ATTN_PAIR_OFF", 32),
            ("ATTN_ROPE_ON_READ", 1),
            ("ATTN_PAIR_CORESIDENT", 1),
            ("ATTN_ROW_QUERIES", 1),
            ("ATTN_KV_INT8", 1),
            ("ATTN_SPLITS_FC", 8),
            ("ATTN_COMBINE_GROUPS_FC", 2),
            ("ATTN_DECODE_HEADS_FC", 3),
            ("ATTN_DECODE_SG", 1),
        ]
    );
    assert_eq!(<Scored as Kernel>::KEY.ints, [("ATTN_WINDOW", 0)]);
    assert_eq!(own(<Scored as Kernel>::KEY).1, [("ATTN_SCALE_FC", 0.125)]);
    assert_eq!(<Scored as Kernel>::KEY.bools, []);
    assert_eq!(
        (
            <Scored as Kernel>::GRID.instances(),
            <Scored as Kernel>::GRID.lanes()
        ),
        ([8, 3, 8], [64, 1, 1])
    );

    // The third combines.
    assert_eq!(
        (
            <Combined as Kernel>::KEY.library,
            <Combined as Kernel>::KEY.symbol
        ),
        (
            "attention",
            "attention_via_cache_v2_combine_bf16_specialized"
        )
    );
    baked::<Combined>();
    assert_eq!(
        own(<Combined as Kernel>::KEY).0.len()
            + <Combined as Kernel>::KEY.ints.len()
            + own(<Combined as Kernel>::KEY).1.len()
            + <Combined as Kernel>::KEY.bools.len(),
        16
    );
    assert_eq!(
        (
            <Combined as Kernel>::GRID.instances(),
            <Combined as Kernel>::GRID.lanes()
        ),
        ([8, 9, 1], [64, 1, 1])
    );
    assert_eq!(<Partials as Value>::ROWS.get(), 8);
    assert_eq!(<Partials as Value>::COLS.get(), 9 * 8 * 66);
}

/// Which steps the rows attention claims: more than one row, and either few enough rows or one
/// row a sequence. One row is the folded kernel's, and a longer step of fewer sequences than
/// rows is a prefill.
const _: () = {
    assert!(!<RowsUse<1, 1> as Kernel>::REQUIRES);
    assert!(<RowsUse<2, 1> as Kernel>::REQUIRES);
    assert!(<RowsUse<32, 1> as Kernel>::REQUIRES);
    assert!(!<RowsUse<64, 1> as Kernel>::REQUIRES);
    assert!(<RowsUse<64, 64> as Kernel>::REQUIRES);
};

/// The prefill attention at a chunk of `ROWS` rows over `SEQUENCES` sequences, on the chip
/// `GEN`. Type parameters as the rows attention's, the scratch being the roped keys.
type PrefillUse<const ROWS: u64, const SEQUENCES: u64, const GEN: u32> = AttentionPrefillNax<
    Rows<ROWS, 576>,
    Weave<Step<ROWS, ROWS, SEQUENCES, 128, 2048, 0, 0>>,
    Rotary,
    Rows<ROWS, 192>,
    Weave<Step<ROWS, ROWS, SEQUENCES, 128, 2048, 0, 0>>,
    Rows<ROWS, 192>,
    Weave<Step<ROWS, ROWS, SEQUENCES, 128, 2048, 0, 0>>,
    Weave<Step<ROWS, ROWS, SEQUENCES, 128, 2048, 0, 0>>,
    Rows<ROWS, 576>,
    Rows<ROWS, 192>,
    Rows<ROWS, 576>,
    Rows<6144, 64>,
    AppleGpu<GEN, false>,
>;

/// A chunk of 512 rows of one sequence, as main's 512-row tape dispatches it on an M5 at 128
/// pages a sequence: the rows roped and appended, the stored keys and values staged from their
/// codes, the keys roped once into a scratch, and the matrix unit's attention. Main bakes the
/// staging's and the roping's page extents as placeholders and sets them each step to the
/// pages the sequence holds; here they are the pages of the rows the step's point reaches,
/// which are all a sequence may hold at this one.
#[test]
fn a_chunk_of_one_sequence_is_attended_in_five_launches() {
    type W = Weave<Step<512, 512, 1, 128, 2048, 0, 0>>;
    type Q = Rows<512, 576>;
    type K = Rows<512, 192>;
    type Roped = AttentionPrefillNaxRoped<Q, W, Rotary, K, W, K, W, W>;
    type StagedKeys = AttentionPrefillNaxThen<Q, W, Rotary, K, W, K, W, W, Q, K, Q, Roped, D>;
    type StagedValues = AttentionPrefillNaxThen3<Q, W, Rotary, K, W, K, W, W, Q, K, Q, Roped, D>;
    type RopedOnce = AttentionPrefillNaxThen4<Q, W, Rotary, K, W, K, W, W, Q, K, Q, Roped, D>;
    type Attended = AttentionPrefillNaxThen5<Q, W, Rotary, K, W, K, W, W, Q, K, Q, Roped, D>;
    assert_eq!(
        (
            <PrefillUse<512, 1, 17> as Kernel>::KEY.library,
            <PrefillUse<512, 1, 17> as Kernel>::KEY.symbol
        ),
        ("rope", "rope_append_bf16_specialized")
    );
    assert_eq!(
        <PrefillUse<512, 1, 17> as Kernel>::GRID.instances(),
        [512, 9, 1]
    );

    // The keys' staging, then the values': a threadgroup a page, a KV head and a sequence.
    let staged = [
        ("ATTN_HEAD_DIM", 64),
        ("ATTN_NUM_KV_HEADS", 3),
        ("ATTN_BLOCK_SIZE", 16),
        ("ATTN_MAX_BLOCKS_PER_SEQ", 128),
        ("ATTN_BLOCKS_PER_CHUNK", 128),
        ("ATTN_KV_INT8", 1),
    ];
    let staged_window = [("ATTN_WINDOW", 0)];
    assert_eq!(
        (
            <StagedKeys as Kernel>::KEY.library,
            <StagedKeys as Kernel>::KEY.symbol
        ),
        ("attention", "kv_stage_bf16")
    );
    baked::<StagedKeys>();
    assert_eq!(own(<StagedKeys as Kernel>::KEY).0, staged);
    assert_eq!(<StagedKeys as Kernel>::KEY.ints, staged_window);
    assert_eq!(own(<StagedKeys as Kernel>::KEY).1, []);
    assert_eq!(<StagedKeys as Kernel>::KEY.bools, []);
    baked::<StagedValues>();
    assert_eq!(own(<StagedValues as Kernel>::KEY).0, staged);
    assert_eq!(<StagedValues as Kernel>::KEY.ints, staged_window);
    assert_eq!(own(<StagedValues as Kernel>::KEY).1, []);
    assert_eq!(<StagedValues as Kernel>::KEY.bools, []);
    assert_eq!(
        (
            <StagedKeys as Kernel>::GRID.instances(),
            <StagedKeys as Kernel>::GRID.lanes()
        ),
        ([128, 3, 1], [512, 1, 1])
    );

    // The keys roped once: 3 KV heads of a page's 16 rows of 32 pairs are 24 threadgroups of
    // 64, a page.
    let roped = [
        ("NAXP_HEAD_DIM", 64),
        ("NAXP_NUM_Q_HEADS", 9),
        ("NAXP_NUM_KV_HEADS", 3),
        ("NAXP_BLOCK_SIZE", 16),
        ("NAXP_MAX_BLOCKS_PER_SEQ", 128),
        ("NAXP_BLOCKS_PER_CHUNK", 128),
        ("NAXP_ROT_DIM", 64),
        ("NAXP_PAIR_OFF", 32),
        ("NAXP_ROPE_ON_READ", 1),
    ];
    let roped_window = [("NAXP_WINDOW", 0)];
    let scale = [("NAXP_SCALE", 0.125)];
    assert_eq!(
        (
            <RopedOnce as Kernel>::KEY.library,
            <RopedOnce as Kernel>::KEY.symbol
        ),
        ("attention_steel_nax_paged", "rope_once_nax_bf16")
    );
    baked::<RopedOnce>();
    baked::<Attended>();
    assert_eq!(<RopedOnce as Kernel>::KEY.uints, roped);
    assert_eq!(<RopedOnce as Kernel>::KEY.ints, roped_window);
    assert_eq!(<RopedOnce as Kernel>::KEY.floats, scale);
    assert_eq!(<RopedOnce as Kernel>::KEY.bools, []);
    assert_eq!(
        (
            <RopedOnce as Kernel>::GRID.instances(),
            <RopedOnce as Kernel>::GRID.lanes()
        ),
        ([24, 128, 1], [64, 1, 1])
    );
    // The scratch is every row of every page of every KV head.
    assert_eq!(<Roped as Value>::ROWS.get(), 128 * 3 * 16);
    assert_eq!(<Roped as Value>::COLS.get(), 64);

    // The attention: the roping's constants and the tile, 8 tiles of 64 rows a query head.
    assert_eq!(
        (
            <Attended as Kernel>::KEY.library,
            <Attended as Kernel>::KEY.symbol
        ),
        ("attention_steel_nax_paged", "attention_nax_paged_bf16")
    );
    assert_eq!(<Attended as Kernel>::KEY.uints[..9], roped);
    assert_eq!(<Attended as Kernel>::KEY.ints, roped_window);
    assert_eq!(<Attended as Kernel>::KEY.floats, scale);
    assert_eq!(
        <Attended as Kernel>::KEY.uints[9..],
        [
            ("NAXP_TILE_BQ", 64),
            ("NAXP_TILE_BK", 32),
            ("NAXP_TILE_WM", 4),
            ("NAXP_TILE_WN", 1),
        ]
    );
    assert_eq!(<Attended as Kernel>::KEY.bools, []);
    assert_eq!(
        (
            <Attended as Kernel>::GRID.instances(),
            <Attended as Kernel>::GRID.lanes()
        ),
        ([8, 9, 1], [128, 1, 1])
    );
}

/// A step that reaches fewer rows of its sequence than the sequence may hold stages and
/// ropes the pages of those rows alone: the launches over a sequence's pages go as far as
/// the step reaches, and are the same kernels built from the same constants.
#[test]
fn a_step_stages_and_ropes_the_pages_it_reaches() {
    type Whole = Weave<Step<512, 512, 1, 128, 2048, 0, 0>>;
    type Reaches = Weave<Step<512, 512, 1, 128, 1024, 0, 0>>;
    type Q = Rows<512, 576>;
    type K = Rows<512, 192>;
    type Roped<W> = AttentionPrefillNaxRoped<Q, W, Rotary, K, W, K, W, W>;
    type StagedKeys<W> = AttentionPrefillNaxThen<Q, W, Rotary, K, W, K, W, W, Q, K, Q, Roped<W>, D>;
    type StagedValues<W> =
        AttentionPrefillNaxThen3<Q, W, Rotary, K, W, K, W, W, Q, K, Q, Roped<W>, D>;
    type RopedOnce<W> = AttentionPrefillNaxThen4<Q, W, Rotary, K, W, K, W, W, Q, K, Q, Roped<W>, D>;
    type Attended<W> = AttentionPrefillNaxThen5<Q, W, Rotary, K, W, K, W, W, Q, K, Q, Roped<W>, D>;
    // 1,024 rows are 64 pages of the 128.
    assert_eq!(
        <StagedKeys<Reaches> as Kernel>::GRID.instances(),
        [64, 3, 1]
    );
    assert_eq!(
        <StagedValues<Reaches> as Kernel>::GRID.instances(),
        [64, 3, 1]
    );
    assert_eq!(
        <RopedOnce<Reaches> as Kernel>::GRID.instances(),
        [24, 64, 1]
    );
    assert_eq!(<StagedKeys<Whole> as Kernel>::GRID.instances(), [128, 3, 1]);
    assert_eq!(<RopedOnce<Whole> as Kernel>::GRID.instances(), [24, 128, 1]);
    // Nothing else of them reads how far the step reaches.
    assert!(<StagedKeys<Reaches> as Kernel>::KEY.same(&<StagedKeys<Whole> as Kernel>::KEY));
    assert!(<StagedValues<Reaches> as Kernel>::KEY.same(&<StagedValues<Whole> as Kernel>::KEY));
    assert!(<RopedOnce<Reaches> as Kernel>::KEY.same(&<RopedOnce<Whole> as Kernel>::KEY));
    assert!(<Attended<Reaches> as Kernel>::KEY.same(&<Attended<Whole> as Kernel>::KEY));
    assert_eq!(
        <StagedKeys<Reaches> as Kernel>::GRID.lanes(),
        <StagedKeys<Whole> as Kernel>::GRID.lanes()
    );
    assert_eq!(
        <Attended<Reaches> as Kernel>::GRID.instances(),
        <Attended<Whole> as Kernel>::GRID.instances()
    );
    assert_eq!(
        <Roped<Reaches> as Value>::ROWS.get(),
        <Roped<Whole> as Value>::ROWS.get()
    );
}

/// Which steps the prefill attention claims: more rows than the rows attention takes whatever
/// their sequences, of one sequence, on a chip with the matrix unit. Each step of this workload
/// that some attention claims is claimed by one.
const _: () = {
    assert!(<PrefillUse<512, 1, 17> as Kernel>::REQUIRES);
    assert!(<PrefillUse<64, 1, 17> as Kernel>::REQUIRES);
    assert!(!<PrefillUse<64, 1, 16> as Kernel>::REQUIRES);
    assert!(!<PrefillUse<32, 1, 17> as Kernel>::REQUIRES);
    assert!(!<PrefillUse<64, 64, 17> as Kernel>::REQUIRES);
    assert!(!<RowsUse<64, 1> as Kernel>::REQUIRES);
    assert!(!<PrefillUse<64, 2, 17> as Kernel>::REQUIRES);
};

// A chunk of one sequence is the matrix unit's kernel's on a chip with the unit, and not on one
// without.
const _: () = {
    assert!(!<PrefillUse<512, 1, 16> as Kernel>::REQUIRES);
    assert!(<PrefillUse<512, 1, 17> as Kernel>::REQUIRES);
};

/// A step's logits: a row a token, `vocab_size` wide.
struct Logits<const ROWS: u64>;
impl<const ROWS: u64> Value for Logits<ROWS> {
    type Elem = Act;
    const ROWS: metal::Rows = metal::Rows::new(ROWS);
    const COLS: metal::Cols = metal::Cols::new(C::VOCAB_SIZE);
}

/// A step of one row a sequence samples every row: the greedy sample is `argmax` alone, a
/// group of 1024 threads a row, as main encodes it after the forward.
#[test]
fn a_step_that_samples_every_row_is_one_argmax() {
    type Sampled = Weave<Step<1, 1, 1, 128, 2048, 0, 0>>;
    type Tokens = ArgmaxTokens<Logits<1>, Sampled>;
    type Use = Argmax<Logits<1>, Sampled, Tokens, D>;
    baked::<Use>();
    assert_eq!(
        (<Use as Kernel>::KEY.library, <Use as Kernel>::KEY.symbol),
        ("argmax", "argmax_bf16")
    );
    assert_eq!(<Use as Kernel>::KEY.uints, [("ARGMAX_VOCAB", 49152)]);
    assert_eq!(<Use as Kernel>::KEY.ints, []);
    assert_eq!(<Use as Kernel>::KEY.floats, []);
    assert_eq!(<Use as Kernel>::KEY.bools, []);
    assert_eq!(
        (
            <Use as Kernel>::GRID.instances(),
            <Use as Kernel>::GRID.lanes()
        ),
        ([1, 1, 1], [1024, 1, 1])
    );
    // A token a sequence, each a `u32`.
    assert_eq!(
        <Tokens as Value>::ROWS.get()
            * <Tokens as Value>::COLS.get()
            * size_of::<<Tokens as Value>::Elem>() as u64,
        4
    );
    const {
        assert!(<Use as Kernel>::REQUIRES);
        // Four sequences of a row each sample every row too; eight rows of one do not.
        type Four = Weave<Step<4, 4, 4, 128, 2048, 0, 0>>;
        type FourTokens = ArgmaxTokens<Logits<4>, Four>;
        assert!(<Argmax<Logits<4>, Four, FourTokens, D> as Kernel>::REQUIRES);
        assert!(
            !<ArgmaxSampledRows<Logits<4>, Four, FourTokens, Logits<4>, D> as Kernel>::REQUIRES
        );
        type EightTokens = ArgmaxTokens<Logits<8>, Woven>;
        assert!(!<Argmax<Logits<8>, Woven, EightTokens, D> as Kernel>::REQUIRES);
    };
}

/// A step with rows it does not sample, as main's eight-row tape ends: the sampled rows'
/// logits are swapped to the front, a thread a column in groups of 256, and `argmax` then
/// reads them there.
#[test]
fn a_step_with_unsampled_rows_gathers_the_sampled_first() {
    type Gathered = ArgmaxSampledRowsGathered<Logits<8>, Woven>;
    type Tokens = ArgmaxSampledRowsTokens<Logits<8>, Woven>;
    type Use = ArgmaxSampledRows<Logits<8>, Woven, Tokens, Gathered, D>;
    baked::<Use>();
    assert_eq!(
        (<Use as Kernel>::KEY.library, <Use as Kernel>::KEY.symbol),
        ("sample_rows", "gather_sampled_rows_bf16_specialized")
    );
    assert_eq!(<Use as Kernel>::KEY.uints, [("GATHER_ROW_STRIDE", 49152)]);
    assert_eq!(<Use as Kernel>::KEY.ints, []);
    assert_eq!(<Use as Kernel>::KEY.floats, []);
    assert_eq!(<Use as Kernel>::KEY.bools, []);
    assert_eq!(
        (
            <Use as Kernel>::GRID.instances(),
            <Use as Kernel>::GRID.lanes()
        ),
        ([192, 1, 1], [256, 1, 1])
    );
    type Then = ArgmaxSampledRowsThen<Logits<8>, Woven, Tokens, Gathered, D>;
    baked::<Then>();
    assert_eq!(
        (<Then as Kernel>::KEY.library, <Then as Kernel>::KEY.symbol),
        ("argmax", "argmax_bf16")
    );
    type Alone = Argmax<Logits<1>, Weave<Step<1, 1, 1, 128, 2048, 0, 0>>, Tokens, D>;
    baked::<Alone>();
    assert_eq!(<Then as Kernel>::KEY.uints, <Alone as Kernel>::KEY.uints);
    assert_eq!(<Then as Kernel>::KEY.ints, <Alone as Kernel>::KEY.ints);
    assert_eq!(<Then as Kernel>::KEY.floats, <Alone as Kernel>::KEY.floats);
    assert_eq!(<Then as Kernel>::KEY.bools, <Alone as Kernel>::KEY.bools);
    // One sequence: one row is sampled, and one group scans it.
    assert_eq!(<Then as Kernel>::GRID.instances(), [1, 1, 1]);
    assert_eq!(
        <Tokens as Value>::ROWS.get()
            * <Tokens as Value>::COLS.get()
            * size_of::<<Tokens as Value>::Elem>() as u64,
        4
    );
    const { assert!(<Use as Kernel>::REQUIRES) };
}

/// One launch of main's sampler: its symbol in `sampling.metal`, the vocabulary its only
/// constant, and its groups of 256 threads.
macro_rules! stage {
    ($launch:ty, $symbol:literal, $groups:literal) => {{
        baked::<$launch>();
        assert_eq!(
            (
                <$launch as Kernel>::KEY.library,
                <$launch as Kernel>::KEY.symbol
            ),
            ("sampling", $symbol)
        );
        assert_eq!(<$launch as Kernel>::KEY.uints, [("SAMPLER_VOCAB", 49152)]);
        assert_eq!(<$launch as Kernel>::KEY.ints, []);
        assert_eq!(<$launch as Kernel>::KEY.floats, []);
        assert_eq!(<$launch as Kernel>::KEY.bools, []);
        assert_eq!(
            (
                <$launch as Kernel>::GRID.instances(),
                <$launch as Kernel>::GRID.lanes()
            ),
            ([$groups, 1, 1], [256, 1, 1])
        );
    }};
}

/// A step of one row that draws it: the row's largest logit as `argmax` writes it, then the
/// six launches of main's sampler in main's order. Every launch but the last runs the row as
/// the 32 slices the last has lanes for, a group a slice; the last runs a group a row.
#[test]
fn a_drawn_row_is_the_argmax_then_the_samplers_six_launches() {
    type Point = Weave<Step<1, 1, 1, 128, 2048, 1, 0>>;
    type Tokens = DrawnTokens<Logits<1>, Point>;
    type Probs = DrawnProbs<Logits<1>, Point>;
    type Partials = DrawnPartials<Logits<1>, Point>;
    type Histogram = DrawnHistogram<Logits<1>, Point>;
    type Counts = DrawnCounts<Logits<1>, Point>;
    type Staged = DrawnStaged<Logits<1>, Point>;
    type Use = Drawn<Logits<1>, Point, Tokens, Probs, Partials, Histogram, Counts, Staged, D>;
    baked::<Use>();
    assert_eq!(
        (<Use as Kernel>::KEY.library, <Use as Kernel>::KEY.symbol),
        ("argmax", "argmax_bf16")
    );
    assert_eq!(<Use as Kernel>::KEY.uints, [("ARGMAX_VOCAB", 49152)]);
    assert_eq!(
        (
            <Use as Kernel>::GRID.instances(),
            <Use as Kernel>::GRID.lanes()
        ),
        ([1, 1, 1], [1024, 1, 1])
    );
    stage!(
        DrawnThen<Logits<1>, Point, Tokens, Probs, Partials, Histogram, Counts, Staged, D>,
        "sample_softmax_reduce_bf16",
        32
    );
    stage!(
        DrawnThen3<Logits<1>, Point, Tokens, Probs, Partials, Histogram, Counts, Staged, D>,
        "sample_softmax_materialize",
        32
    );
    stage!(
        DrawnThen4<Logits<1>, Point, Tokens, Probs, Partials, Histogram, Counts, Staged, D>,
        "sample_descent_round_1",
        32
    );
    stage!(
        DrawnThen5<Logits<1>, Point, Tokens, Probs, Partials, Histogram, Counts, Staged, D>,
        "sample_descent_round_2",
        32
    );
    stage!(
        DrawnThen6<Logits<1>, Point, Tokens, Probs, Partials, Histogram, Counts, Staged, D>,
        "sample_count_compact",
        32
    );
    stage!(
        DrawnThen7<Logits<1>, Point, Tokens, Probs, Partials, Histogram, Counts, Staged, D>,
        "sample_finalize",
        1
    );
    // What the launches hold between them: a row's probabilities as `f32`, three words a
    // slice, three rounds of 2048 buckets a row, four words a slice, and a slice's candidates.
    let bytes = |rows: metal::Rows, cols: metal::Cols| rows.get() * cols.get() * 4;
    assert_eq!(
        bytes(<Probs as Value>::ROWS, <Probs as Value>::COLS),
        49152 * 4
    );
    assert_eq!(
        bytes(<Partials as Value>::ROWS, <Partials as Value>::COLS),
        32 * 3 * 4
    );
    assert_eq!(
        bytes(<Histogram as Value>::ROWS, <Histogram as Value>::COLS),
        3 * 2048 * 4
    );
    assert_eq!(
        bytes(<Counts as Value>::ROWS, <Counts as Value>::COLS),
        32 * 4 * 4
    );
    assert_eq!(
        bytes(<Staged as Value>::ROWS, <Staged as Value>::COLS),
        32 * 4 * 1024 * 4
    );
    const {
        assert!(<Use as Kernel>::REQUIRES);
        // The row is not `argmax`'s alone here, and a step that draws none is not this
        // kernel's.
        assert!(!<Argmax<Logits<1>, Point, Tokens, D> as Kernel>::REQUIRES);
        type Largest = Weave<Step<1, 1, 1, 128, 2048, 0, 0>>;
        assert!(
            !<Drawn<
                Logits<1>,
                Largest,
                DrawnTokens<Logits<1>, Largest>,
                DrawnProbs<Logits<1>, Largest>,
                DrawnPartials<Logits<1>, Largest>,
                DrawnHistogram<Logits<1>, Largest>,
                DrawnCounts<Logits<1>, Largest>,
                DrawnStaged<Logits<1>, Largest>,
                D,
            > as Kernel>::REQUIRES
        );
    };
}

/// A step with rows it does not sample that draws the one it does: the sampled rows' logits
/// are swapped to the front, `argmax` reads them there, and so does the sampler.
#[test]
fn a_drawn_row_of_a_wider_step_is_read_where_it_is_gathered() {
    type Point = Weave<Step<8, 8, 1, 128, 2048, 1, 0>>;
    type Tokens = DrawnSampledRowsTokens<Logits<8>, Point>;
    type Gathered = DrawnSampledRowsGathered<Logits<8>, Point>;
    type Probs = DrawnSampledRowsProbs<Logits<8>, Point>;
    type Partials = DrawnSampledRowsPartials<Logits<8>, Point>;
    type Histogram = DrawnSampledRowsHistogram<Logits<8>, Point>;
    type Counts = DrawnSampledRowsCounts<Logits<8>, Point>;
    type Staged = DrawnSampledRowsStaged<Logits<8>, Point>;
    type Use = DrawnSampledRows<
        Logits<8>,
        Point,
        Tokens,
        Gathered,
        Probs,
        Partials,
        Histogram,
        Counts,
        Staged,
        D,
    >;
    baked::<Use>();
    assert_eq!(
        (<Use as Kernel>::KEY.library, <Use as Kernel>::KEY.symbol),
        ("sample_rows", "gather_sampled_rows_bf16_specialized")
    );
    assert_eq!(
        (
            <Use as Kernel>::GRID.instances(),
            <Use as Kernel>::GRID.lanes()
        ),
        ([192, 1, 1], [256, 1, 1])
    );
    type Then = DrawnSampledRowsThen<
        Logits<8>,
        Point,
        Tokens,
        Gathered,
        Probs,
        Partials,
        Histogram,
        Counts,
        Staged,
        D,
    >;
    baked::<Then>();
    assert_eq!(
        (<Then as Kernel>::KEY.library, <Then as Kernel>::KEY.symbol),
        ("argmax", "argmax_bf16")
    );
    assert_eq!(<Then as Kernel>::GRID.instances(), [1, 1, 1]);
    stage!(
        DrawnSampledRowsThen3<
            Logits<8>,
            Point,
            Tokens,
            Gathered,
            Probs,
            Partials,
            Histogram,
            Counts,
            Staged,
            D,
        >,
        "sample_softmax_reduce_bf16",
        32
    );
    stage!(
        DrawnSampledRowsThen8<
            Logits<8>,
            Point,
            Tokens,
            Gathered,
            Probs,
            Partials,
            Histogram,
            Counts,
            Staged,
            D,
        >,
        "sample_finalize",
        1
    );
    const {
        assert!(<Use as Kernel>::REQUIRES);
        assert!(!<ArgmaxSampledRows<Logits<8>, Point, Tokens, Gathered, D> as Kernel>::REQUIRES);
    };
}

/// What the sampler's launches read of a point is the point's, never a step's: the slices of
/// a row (never none, over which their loops would not end), the rows drawn, and the tokens
/// of each history. Only a point whose penalties read a history counts one.
#[test]
fn what_the_sampler_reads_of_a_point_is_fixed_by_it() {
    type Largest = Weave<Step<1, 1, 1, 128, 2048, 0, 0>>;
    type Drew = Weave<Step<1, 1, 1, 128, 2048, 1, 0>>;
    type Penalized = Weave<Step<1, 1, 1, 128, 2048, 1, 1>>;
    let entries = |entry: fn(u64) -> u64| [entry(0), entry(1), entry(2), entry(3)];
    assert_eq!(entries(SamplingConsts::<Largest>::entry), [32, 0, 0, 0]);
    assert_eq!(entries(SamplingConsts::<Drew>::entry), [32, 1, 0, 0]);
    assert_eq!(
        entries(SamplingConsts::<Penalized>::entry),
        [32, 1, 2048, 2048]
    );
    assert_eq!(SamplingConsts::<Drew>::SHAPE, [4]);
    assert_eq!(SamplingSeen::<Largest>::SHAPE, [0, 49152]);
    assert_eq!(SamplingSeen::<Drew>::SHAPE, [0, 49152]);
    assert_eq!(SamplingSeen::<Penalized>::SHAPE, [1, 49152]);
}

/// The kernels that read a weight stored as MLX-affine codes, at llama-3.2-1b as
/// `mlx-community/Llama-3.2-1B-Instruct-4bit` stores it: 4-bit codes packed eight a `u32`, and an
/// f16 scale and offset for every 64 inputs. Each symbol, dimension and grid is the one main's
/// tape states for the same weight (main at `10100a03ac`, an M5).
mod affine {
    use super::{Absent, D, Weave, baked, metal};
    use scratchy_models::llama::{Checkpoint, Llama3_2_1b};
    use scratchy_target_metal_kernels::fused_add_rmsnorm::{
        AddRmsnormW4a8qPair, AddRmsnormW4a8qPairNormed, AddRmsnormW4a8qPairThen,
        AddRmsnormW4a8qPairThen3, AddRmsnormW4a8qPairXq,
    };
    use scratchy_target_metal_kernels::fused_gate_up_silu_mul::GateUpRow;
    use scratchy_target_metal_kernels::gemm::Gemv;
    use scratchy_target_metal_kernels::quantized_dequantize::{AffineEmbed, AffineEmbedY};
    use scratchy_target_metal_kernels::quantized_qmm::{
        AffineQmmT, AffineQmmTSplitk, AffineQmmTSplitkParts, AffineQmmTSplitkThen,
    };
    use scratchy_target_metal_kernels::quantized_qmm_nax::{
        AffineQmmSmallM, AffineQmmTNax, AffineQmmW4a8, AffineQmmW4a8Then, AffineQmmW4a8Three,
        AffineQmmW4a8ThreeThen, AffineQmmW4a8ThreeThen3, AffineQmmW4a8ThreeThen4,
        AffineQmmW4a8ThreeXq, AffineQmmW4a8Xq,
    };
    use scratchy_target_metal_kernels::quantized_qmv::{
        AffineQmvFast, AffineQmvFastAdded, AffineQmvFastNormed, AffineQmvFastY, AffineQmvGatedFast,
        AffineQmvGatedFastNormed, AffineQmvGatedFastY, AffineQmvWide, AffineQmvWideAdded,
    };
    use scratchy_target_metal_kernels::rmsnorm::{
        RmsnormW4a8q, RmsnormW4a8qNormed, RmsnormW4a8qThen, RmsnormW4a8qXq,
    };
    use scratchy_target_metal_kernels::{Elem, Kernel, Step, Value};
    use std::marker::PhantomData;

    type C = Llama3_2_1b;
    type Act = <C as Checkpoint>::Elem;

    /// A value of `ROWS` by `COLS` of `E`.
    struct Of<const ROWS: u64, const COLS: u64, E>(PhantomData<E>);
    impl<const ROWS: u64, const COLS: u64, E: Elem> Value for Of<ROWS, COLS, E> {
        type Elem = E;
        const ROWS: metal::Rows = metal::Rows::new(ROWS);
        const COLS: metal::Cols = metal::Cols::new(COLS);
    }

    /// One token's residual stream, and the gated MLP's output at one token.
    type Hidden = Of<1, { C::HIDDEN_SIZE }, Act>;
    type Mlp = Of<1, { C::INTERMEDIATE_SIZE }, Act>;

    /// A weight of `INPUTS` by `OUTPUTS`, with its three tensors: a row an output, of a word
    /// every eight inputs and a scale and an offset every 64.
    type Weight<const INPUTS: u64, const OUTPUTS: u64> = Of<INPUTS, OUTPUTS, Act>;
    type Codes<const WORDS: u64, const OUTPUTS: u64> = Of<OUTPUTS, WORDS, u32>;
    type Groups<const GROUPS: u64, const OUTPUTS: u64> = Of<OUTPUTS, GROUPS, half::f16>;

    type Matvec<X, const INPUTS: u64, const WORDS: u64, const GROUPS: u64, const OUTPUTS: u64> =
        AffineQmvFast<
            X,
            Weight<INPUTS, OUTPUTS>,
            Codes<WORDS, OUTPUTS>,
            Groups<GROUPS, OUTPUTS>,
            Groups<GROUPS, OUTPUTS>,
            AffineQmvFastY<
                X,
                Weight<INPUTS, OUTPUTS>,
                Codes<WORDS, OUTPUTS>,
                Groups<GROUPS, OUTPUTS>,
                Groups<GROUPS, OUTPUTS>,
            >,
            D,
        >;

    /// What a kernel that reads codes is built with on a chip with the matrix unit, which
    /// holds 4-bit codes signed: it flips each back as it reads it.
    const SIGNED: (&str, bool) = ("AFFINE_CODES_OFFSET8", true);

    fn stated<K: Kernel>() -> (
        &'static str,
        &'static str,
        Vec<(&'static str, i64)>,
        [u64; 3],
    ) {
        const { assert!(K::REQUIRES) }
        baked::<K>();
        assert_eq!(K::KEY.uints.len() + K::KEY.floats.len(), 0);
        assert_eq!(K::KEY.bools, [SIGNED]);
        (
            K::KEY.library,
            K::KEY.symbol,
            K::KEY.ints.to_vec(),
            K::GRID.instances(),
        )
    }

    const MATVEC: &str = "affine_qmv_fast_bf16_s_f16_gs_64_b_4_batch_0";

    /// A projection at one token is one matrix-vector kernel, a threadgroup every four outputs:
    /// `q_proj`, `k_proj`, `down_proj` and the head over the vocabulary.
    #[test]
    fn one_rows_projection_is_the_matvec_over_codes() {
        type Q = Matvec<Hidden, 2048, 256, 32, 2048>;
        assert_eq!(
            stated::<Q>(),
            (
                "quantized_qmv",
                MATVEC,
                vec![("IN_VEC_SIZE", 2048), ("OUT_VEC_SIZE", 2048)],
                [1, 512, 1]
            )
        );
        assert_eq!(<Q as Kernel>::GRID.lanes(), [32, 2, 1]);
        type K = Matvec<Hidden, 2048, 256, 32, 512>;
        assert_eq!(stated::<K>().3, [1, 128, 1]);
        type Down = Matvec<Mlp, 8192, 1024, 128, 2048>;
        assert_eq!(
            stated::<Down>().2,
            [("IN_VEC_SIZE", 8192), ("OUT_VEC_SIZE", 2048)]
        );
        type Head = Matvec<Hidden, 2048, 256, 32, 128_256>;
        assert_eq!(stated::<Head>().3, [1, 32_064, 1]);
    }

    /// One token's gated MLP is one kernel over both weights' codes: a threadgroup every four
    /// outputs, of four rows of 32 threads.
    #[test]
    fn one_rows_gated_mlp_is_one_kernel_over_both_weights_codes() {
        type W = Weight<2048, 8192>;
        type Use = AffineQmvGatedFast<
            Hidden,
            W,
            W,
            Codes<256, 8192>,
            Groups<32, 8192>,
            Groups<32, 8192>,
            Codes<256, 8192>,
            Groups<32, 8192>,
            Groups<32, 8192>,
            AffineQmvGatedFastY<
                Hidden,
                W,
                W,
                Codes<256, 8192>,
                Groups<32, 8192>,
                Groups<32, 8192>,
                Codes<256, 8192>,
                Groups<32, 8192>,
                Groups<32, 8192>,
            >,
            D,
        >;
        assert_eq!(
            stated::<Use>(),
            (
                "quantized_qmv",
                "affine_qmv_gated_fast_bf16_s_f16_gs_64_b_4",
                vec![
                    ("IN_VEC_SIZE", 2048),
                    ("OUT_VEC_SIZE", 8192),
                    ("GATED_ACT", 0)
                ],
                [1, 2048, 1]
            )
        );
        assert_eq!(<Use as Kernel>::GRID.lanes(), [32, 4, 1]);
    }

    /// The table's rows are gathered from its codes: a thread a byte of a row's codes, 1024
    /// bytes a row of 2048 entries.
    #[test]
    fn the_embedding_gathers_rows_of_codes() {
        type Ids = Weave<Step<1, 1, 1, 128, 2048, 0, 0>>;
        type Table = Of<{ C::VOCAB_SIZE }, { C::HIDDEN_SIZE }, Act>;
        type TableCodes = Codes<256, { C::VOCAB_SIZE }>;
        type TableGroups = Groups<32, { C::VOCAB_SIZE }>;
        type Y = AffineEmbedY<Ids, Table, TableCodes, TableGroups, TableGroups>;
        assert_eq!(
            (<Y as Value>::ROWS.get(), <Y as Value>::COLS.get()),
            (1, 2048)
        );
        type Use = AffineEmbed<Ids, Table, TableCodes, TableGroups, TableGroups, Y, D>;
        const { assert!(<Use as Kernel>::REQUIRES) }
        baked::<Use>();
        assert_eq!(
            (<Use as Kernel>::KEY.library, <Use as Kernel>::KEY.symbol),
            ("quantized_dequantize", "affine_embed_bf16_s_f16_gs_64_b_4")
        );
        assert_eq!(
            <Use as Kernel>::KEY.uints,
            [("AFFINE_EMBED_HIDDEN_SIZE", 2048)]
        );
        assert_eq!(
            (
                <Use as Kernel>::GRID.instances(),
                <Use as Kernel>::GRID.lanes()
            ),
            ([4, 1, 1], [256, 1, 1])
        );
    }

    /// A norm's gain as main's tape reads it, f16, and its epsilon.
    type Gain = Of<1, { C::HIDDEN_SIZE }, half::f16>;
    struct Eps;
    impl scratchy_target_metal_kernels::Scalar for Eps {
        const VALUE: f64 = C::RMS_NORM_EPS;
    }

    /// `K` compiles, with these floats and bools among its constants.
    fn ends<K: Kernel>(floats: &[(&str, f64)], bools: &[(&str, bool)]) {
        const { assert!(K::REQUIRES) }
        baked::<K>();
        assert_eq!((K::KEY.library, K::KEY.uints), ("quantized_qmv", &[][..]));
        assert_eq!(
            (K::KEY.floats, K::KEY.bools),
            (floats, &[&[SIGNED], bools].concat()[..])
        );
    }

    const NORMED: [(&str, f64); 2] = [("QMV_NORM_EPS", 1e-5), ("QMV_NORM_W_OFFSET", 0.0)];

    /// The same matvec computes the norm of what it reads, with the norm's epsilon compiled
    /// in and its gain bound, and adds into the residual stream it writes: the constants
    /// main's tape sets for `q_proj` and for `o_proj`.
    #[test]
    fn a_matvec_computes_the_norm_it_reads_and_adds_where_it_writes() {
        type W = Weight<2048, 2048>;
        type Normed = AffineQmvFastNormed<
            Hidden,
            Gain,
            Eps,
            W,
            Codes<256, 2048>,
            Groups<32, 2048>,
            Groups<32, 2048>,
            Hidden,
            D,
        >;
        ends::<Normed>(&NORMED, &[]);
        assert_eq!(<Normed as Kernel>::KEY.symbol, MATVEC);
        assert_eq!(
            <Normed as Kernel>::KEY.ints,
            [("IN_VEC_SIZE", 2048), ("OUT_VEC_SIZE", 2048)]
        );
        assert_eq!(<Normed as Kernel>::GRID.instances(), [1, 512, 1]);
        type Added = AffineQmvFastAdded<
            Hidden,
            W,
            Hidden,
            Codes<256, 2048>,
            Groups<32, 2048>,
            Groups<32, 2048>,
            Hidden,
            D,
        >;
        ends::<Added>(&[], &[("QMV_RESIDUAL", true)]);
        assert_eq!(<Added as Kernel>::KEY.symbol, MATVEC);
        assert_eq!(<Added as Kernel>::GRID.instances(), [1, 512, 1]);
        // A residual stream of another width is not one this row adds into.
        type Narrow = AffineQmvFastAdded<
            Hidden,
            W,
            Of<1, 512, Act>,
            Codes<256, 2048>,
            Groups<32, 2048>,
            Groups<32, 2048>,
            Of<1, 512, Act>,
            D,
        >;
        const { assert!(!<Narrow as Kernel>::REQUIRES) }
    }

    /// The gated MLP's kernel computes the norm both its projections read.
    #[test]
    fn the_gated_mlp_computes_the_norm_it_reads() {
        type W = Weight<2048, 8192>;
        type Use = AffineQmvGatedFastNormed<
            Hidden,
            Gain,
            Eps,
            W,
            W,
            Codes<256, 8192>,
            Groups<32, 8192>,
            Groups<32, 8192>,
            Codes<256, 8192>,
            Groups<32, 8192>,
            Groups<32, 8192>,
            Mlp,
            D,
        >;
        ends::<Use>(&NORMED, &[]);
        assert_eq!(
            <Use as Kernel>::KEY.symbol,
            "affine_qmv_gated_fast_bf16_s_f16_gs_64_b_4"
        );
        assert_eq!(
            <Use as Kernel>::KEY.ints,
            [
                ("IN_VEC_SIZE", 2048),
                ("OUT_VEC_SIZE", 8192),
                ("GATED_ACT", 0)
            ]
        );
        assert_eq!(
            (
                <Use as Kernel>::GRID.instances(),
                <Use as Kernel>::GRID.lanes()
            ),
            ([1, 2048, 1], [32, 4, 1])
        );
    }

    /// A step's `ROWS` rows of `COLS`.
    type Rows<const ROWS: u64, const COLS: u64> = Of<ROWS, COLS, Act>;
    /// A projection of `ROWS` rows by the wide kernel on a chip of `GEN`.
    type Wide<
        const ROWS: u64,
        const INPUTS: u64,
        const WORDS: u64,
        const GROUPS: u64,
        const OUTPUTS: u64,
        const GEN: u32,
    > = AffineQmvWide<
        Rows<ROWS, INPUTS>,
        Weight<INPUTS, OUTPUTS>,
        Codes<WORDS, OUTPUTS>,
        Groups<GROUPS, OUTPUTS>,
        Groups<GROUPS, OUTPUTS>,
        Rows<ROWS, OUTPUTS>,
        metal::AppleGpu<GEN, false>,
    >;
    /// The same projection added into the residual stream it is written to.
    type WideAdded<const ROWS: u64, const INPUTS: u64, const WORDS: u64, const GROUPS: u64> =
        AffineQmvWideAdded<
            Rows<ROWS, INPUTS>,
            Weight<INPUTS, 2048>,
            Rows<ROWS, 2048>,
            Codes<WORDS, 2048>,
            Groups<GROUPS, 2048>,
            Groups<GROUPS, 2048>,
            Rows<ROWS, 2048>,
            D,
        >;

    /// A wide kernel's symbol at `vectors` rows a threadgroup.
    fn wide(vectors: u32) -> String {
        format!("affine_qmv_wide_bf16_s_f16_gs_64_b_4_nv_{vectors}_kl_8_batch_0")
    }

    /// A projection of a few rows is the wide kernel, as main's tapes launch it: a threadgroup
    /// decodes a group of the weight once for the rows it takes, the step's rows spread over
    /// the fewest threadgroups of at most five, eight outputs each.
    #[test]
    fn a_few_rows_are_the_wide_kernel() {
        fn check<K: Kernel>(vectors: u32, ints: [i64; 3], grid: [u64; 3]) {
            let (library, symbol, stated, instances) = stated::<K>();
            assert_eq!((library, symbol), ("quantized_qmv", wide(vectors).as_str()));
            assert_eq!(
                stated,
                [
                    ("IN_VEC_SIZE", ints[0]),
                    ("OUT_VEC_SIZE", ints[1]),
                    ("QMV_WIDE_M", ints[2])
                ]
            );
            assert_eq!((instances, K::GRID.lanes()), (grid, [32, 2, 1]));
        }
        // Two rows: `q_proj`, `k_proj`, the MLP's gate and the head.
        check::<Wide<2, 2048, 256, 32, 2048, 17>>(2, [2048, 2048, 2], [1, 256, 1]);
        check::<Wide<2, 2048, 256, 32, 512, 17>>(2, [2048, 512, 2], [1, 64, 1]);
        check::<Wide<2, 2048, 256, 32, 8192, 17>>(2, [2048, 8192, 2], [1, 1024, 1]);
        check::<Wide<2, 2048, 256, 32, 128_256, 17>>(2, [2048, 128_256, 2], [1, 16_032, 1]);
        // Four rows and five are one threadgroup of rows.
        check::<Wide<4, 2048, 256, 32, 2048, 17>>(4, [2048, 2048, 4], [1, 256, 1]);
        check::<Wide<5, 8192, 1024, 128, 2048, 17>>(5, [8192, 2048, 5], [1, 256, 1]);
        // Eight are two of four, on a chip without the matrix unit: it holds the codes as
        // their checkpoint stores them, and the same kernel reads them so.
        type Stored = Wide<8, 2048, 256, 32, 2048, 16>;
        const { assert!(<Stored as Kernel>::REQUIRES) }
        baked::<Stored>();
        assert_eq!(
            <Stored as Kernel>::KEY.bools,
            [("AFFINE_CODES_OFFSET8", false)]
        );
        assert_eq!(<Stored as Kernel>::KEY.symbol, wide(4));
        assert_eq!(<Stored as Kernel>::GRID.instances(), [2, 256, 1]);
        // One row is the one-row kernel's, and the rows from which a matmul's tiles are ahead
        // are not a matvec's: eighteen of a square projection, ten of the MLP's.
        const { assert!(!<Wide<1, 2048, 256, 32, 2048, 17> as Kernel>::REQUIRES) }
        const { assert!(<Wide<17, 2048, 256, 32, 2048, 17> as Kernel>::REQUIRES) }
        const { assert!(!<Wide<18, 2048, 256, 32, 2048, 17> as Kernel>::REQUIRES) }
        const { assert!(<Wide<9, 2048, 256, 32, 8192, 16> as Kernel>::REQUIRES) }
        const { assert!(!<Wide<10, 2048, 256, 32, 8192, 16> as Kernel>::REQUIRES) }
        // On a chip with the matrix unit the rows it would read the weight twice for, up to
        // sixteen, are the unit's small tile's.
        const { assert!(!<Wide<6, 2048, 256, 32, 2048, 17> as Kernel>::REQUIRES) }
        const { assert!(!<Wide<16, 2048, 256, 32, 2048, 17> as Kernel>::REQUIRES) }
        // Generation 14 runs it, as main's one tape for generations 14 to 16 does; generation
        // 13, which main bakes its own tape for, has none.
        const { assert!(<Wide<2, 2048, 256, 32, 2048, 14> as Kernel>::REQUIRES) }
        const { assert!(!<Wide<2, 2048, 256, 32, 2048, 13> as Kernel>::REQUIRES) }
    }

    /// The wide kernel adds into the residual stream it writes while the rows are few enough
    /// that a step's row-wise ops run in registers: `o_proj` and `down_proj` of main's two-
    /// and four-row tapes.
    #[test]
    fn a_few_rows_add_where_they_write() {
        fn check<K: Kernel>(vectors: u32, ints: [i64; 3]) {
            ends::<K>(&[], &[("QMV_RESIDUAL", true)]);
            assert_eq!(K::KEY.symbol, wide(vectors));
            assert_eq!(
                K::KEY.ints,
                [
                    ("IN_VEC_SIZE", ints[0]),
                    ("OUT_VEC_SIZE", ints[1]),
                    ("QMV_WIDE_M", ints[2])
                ]
            );
            assert_eq!(
                (K::GRID.instances(), K::GRID.lanes()),
                ([1, 256, 1], [32, 2, 1])
            );
        }
        check::<WideAdded<2, 2048, 256, 32>>(2, [2048, 2048, 2]);
        check::<WideAdded<4, 8192, 1024, 128>>(4, [8192, 2048, 4]);
        const { assert!(<WideAdded<5, 2048, 256, 32> as Kernel>::REQUIRES) }
        const { assert!(!<WideAdded<8, 2048, 256, 32> as Kernel>::REQUIRES) }
    }

    /// A projection of `ROWS` rows by the matrix unit's small tile on a chip of `GEN`.
    type Small<
        const ROWS: u64,
        const INPUTS: u64,
        const WORDS: u64,
        const GROUPS: u64,
        const OUTPUTS: u64,
        const GEN: u32,
    > = AffineQmmSmallM<
        Rows<ROWS, INPUTS>,
        Weight<INPUTS, OUTPUTS>,
        Codes<WORDS, OUTPUTS>,
        Groups<GROUPS, OUTPUTS>,
        Groups<GROUPS, OUTPUTS>,
        Rows<ROWS, OUTPUTS>,
        metal::AppleGpu<GEN, false>,
    >;

    /// A projection of six to sixteen rows on a chip with the matrix unit is the unit's small
    /// tile, as main's eight-row tape for an M5 launches it: a threadgroup multiplies a tile
    /// of the step's rows by sixteen outputs, reading the signed codes from device memory, so
    /// the weight is read once where the wide kernel would read it twice or more.
    #[test]
    fn several_rows_are_the_matrix_units_small_tile() {
        fn check<K: Kernel>(tile: u32, ints: [i64; 3], grid: [u64; 3]) {
            const { assert!(K::REQUIRES) }
            baked::<K>();
            assert_eq!(
                (K::KEY.library, K::KEY.symbol),
                (
                    "quantized_qmm_nax",
                    format!("affine_qmm_small_m_bf16_s_f16_gs_64_b_4_tm_{tile}_tn_16_nsg_4")
                        .as_str()
                )
            );
            assert_eq!(
                K::KEY.ints,
                [("QMM_K", ints[0]), ("QMM_N", ints[1]), ("QMM_M", ints[2])]
            );
            assert_eq!(
                K::KEY.uints.len() + K::KEY.floats.len() + K::KEY.bools.len(),
                0
            );
            assert_eq!((K::GRID.instances(), K::GRID.lanes()), (grid, [128, 1, 1]));
        }
        // Eight rows, one tile of them: `q_proj`, `k_proj`, the MLP's gate and down, the head.
        check::<Small<8, 2048, 256, 32, 2048, 17>>(8, [2048, 2048, 8], [128, 1, 1]);
        check::<Small<8, 2048, 256, 32, 512, 17>>(8, [2048, 512, 8], [32, 1, 1]);
        check::<Small<8, 2048, 256, 32, 8192, 17>>(8, [2048, 8192, 8], [512, 1, 1]);
        check::<Small<8, 8192, 1024, 128, 2048, 17>>(8, [8192, 2048, 8], [128, 1, 1]);
        check::<Small<8, 2048, 256, 32, 128_256, 17>>(8, [2048, 128_256, 8], [8016, 1, 1]);
        // Six rows are a tile of eight; nine and sixteen one of sixteen.
        check::<Small<6, 2048, 256, 32, 2048, 17>>(8, [2048, 2048, 6], [128, 1, 1]);
        check::<Small<9, 2048, 256, 32, 8192, 17>>(16, [2048, 8192, 9], [512, 1, 1]);
        check::<Small<16, 2048, 256, 32, 2048, 17>>(16, [2048, 2048, 16], [128, 1, 1]);
        // Five rows are one threadgroup of the wide kernel, which reads the weight once, and
        // past sixteen a second tile of rows would read it again.
        const { assert!(!<Small<5, 2048, 256, 32, 2048, 17> as Kernel>::REQUIRES) }
        const { assert!(!<Small<17, 2048, 256, 32, 2048, 17> as Kernel>::REQUIRES) }
        // A chip without the unit has no such kernel, and outputs short of a tile of sixteen
        // are not its.
        const { assert!(!<Small<8, 2048, 256, 32, 2048, 16> as Kernel>::REQUIRES) }
        const { assert!(!<Small<8, 2048, 256, 32, 2040, 17> as Kernel>::REQUIRES) }
        const { assert!(<Wide<8, 2048, 256, 32, 2040, 17> as Kernel>::REQUIRES) }
    }

    /// A projection of whole tiles of 32 rows on a chip with the matrix unit is two launches,
    /// as main's 64-row tape has them: the activation quantized to int8, a chunk of 64 inputs
    /// of a row at its own scale, into a value of the kernel's own, the rows' int8 inputs and
    /// then a scale and a scaled sum a chunk; and the unit's int8 matmul of it by the weight's
    /// signed codes, a tile of rows by 128 outputs a threadgroup.
    #[test]
    fn whole_tiles_of_rows_are_quantized_then_multiplied_on_the_int8_lane() {
        type X = Rows<64, 2048>;
        type W = Weight<2048, 2048>;
        type Xq = AffineQmmW4a8Xq<X, W, Codes<256, 2048>, Groups<32, 2048>, Groups<32, 2048>>;
        assert_eq!(
            (<Xq as Value>::ROWS.get(), <Xq as Value>::COLS.get()),
            (64, 2048 + 32 * 8)
        );
        type Quant = AffineQmmW4a8<
            X,
            W,
            Codes<256, 2048>,
            Groups<32, 2048>,
            Groups<32, 2048>,
            Rows<64, 2048>,
            Xq,
            D,
        >;
        const { assert!(<Quant as Kernel>::REQUIRES) }
        baked::<Quant>();
        let key = <Quant as Kernel>::KEY;
        assert_eq!(
            (key.library, key.symbol, key.ints),
            (
                "quantized_qmm_nax",
                "affine_w4a8_quant_bf16",
                &[("QMM_K", 2048), ("QMM_M", 64)][..]
            )
        );
        assert_eq!(
            (
                <Quant as Kernel>::GRID.instances(),
                <Quant as Kernel>::GRID.lanes()
            ),
            ([2, 64, 1], [128, 1, 1])
        );
        type Matmul = AffineQmmW4a8Then<
            X,
            W,
            Codes<256, 2048>,
            Groups<32, 2048>,
            Groups<32, 2048>,
            Rows<64, 2048>,
            Xq,
            D,
        >;
        baked::<Matmul>();
        let key = <Matmul as Kernel>::KEY;
        assert_eq!(
            (key.library, key.symbol, key.ints),
            (
                "quantized_qmm_nax",
                "affine_qmm_w4a8_bf16_s_f16_gs_64_tn_128_nsg_4",
                &[("QMM_K", 2048), ("QMM_N", 2048), ("QMM_M", 64)][..]
            )
        );
        assert_eq!(
            (
                <Matmul as Kernel>::GRID.instances(),
                <Matmul as Kernel>::GRID.lanes()
            ),
            ([16, 2, 1], [128, 1, 1])
        );
        // Rows that are not whole tiles, a chip without the unit, and a narrow projection
        // are not its.
        type At<const ROWS: u64, const OUTPUTS: u64, const GEN: u32> = AffineQmmW4a8<
            Rows<ROWS, 2048>,
            Weight<2048, OUTPUTS>,
            Codes<256, OUTPUTS>,
            Groups<32, OUTPUTS>,
            Groups<32, OUTPUTS>,
            Rows<ROWS, OUTPUTS>,
            Of<ROWS, 2304, i8>,
            metal::AppleGpu<GEN, false>,
        >;
        const { assert!(<At<32, 512, 17> as Kernel>::REQUIRES) }
        const { assert!(<At<512, 128_256, 17> as Kernel>::REQUIRES) }
        const { assert!(!<At<40, 2048, 17> as Kernel>::REQUIRES) }
        const { assert!(!<At<16, 2048, 17> as Kernel>::REQUIRES) }
        const { assert!(!<At<64, 2048, 16> as Kernel>::REQUIRES) }
        const { assert!(!<At<64, 64, 17> as Kernel>::REQUIRES) }
    }

    /// Three projections of one activation quantize it once: `q_proj`, `k_proj` and `v_proj`
    /// of main's tape after the one pre-pass, each a matmul of its own weight's outputs.
    #[test]
    fn projections_of_one_activation_share_its_int8_rows() {
        type X = Rows<64, 2048>;
        type Q = Weight<2048, 2048>;
        type K = Weight<2048, 512>;
        type Xq = AffineQmmW4a8ThreeXq<
            X,
            Q,
            K,
            K,
            Codes<256, 2048>,
            Groups<32, 2048>,
            Groups<32, 2048>,
            Codes<256, 512>,
            Groups<32, 512>,
            Groups<32, 512>,
            Codes<256, 512>,
            Groups<32, 512>,
            Groups<32, 512>,
        >;
        macro_rules! launch {
            ($stage:ident) => {
                $stage<
                    X,
                    Q,
                    K,
                    K,
                    Codes<256, 2048>,
                    Groups<32, 2048>,
                    Groups<32, 2048>,
                    Codes<256, 512>,
                    Groups<32, 512>,
                    Groups<32, 512>,
                    Codes<256, 512>,
                    Groups<32, 512>,
                    Groups<32, 512>,
                    Rows<64, 2048>,
                    Rows<64, 512>,
                    Rows<64, 512>,
                    Xq,
                    D,
                >
            };
        }
        type Quant = launch!(AffineQmmW4a8Three);
        const { assert!(<Quant as Kernel>::REQUIRES) }
        assert_eq!(<Quant as Kernel>::KEY.symbol, "affine_w4a8_quant_bf16");
        fn matmul<K: Kernel>() -> (&'static str, i64, [u64; 3]) {
            baked::<K>();
            (K::KEY.symbol, K::KEY.ints[1].1, K::GRID.instances())
        }
        const MATMUL: &str = "affine_qmm_w4a8_bf16_s_f16_gs_64_tn_128_nsg_4";
        assert_eq!(
            [
                matmul::<launch!(AffineQmmW4a8ThreeThen)>(),
                matmul::<launch!(AffineQmmW4a8ThreeThen3)>(),
                matmul::<launch!(AffineQmmW4a8ThreeThen4)>()
            ],
            [
                (MATMUL, 2048, [16, 2, 1]),
                (MATMUL, 512, [4, 2, 1]),
                (MATMUL, 512, [4, 2, 1])
            ]
        );
    }

    /// A norm whose rows only projections of whole tiles read writes their int8 rows itself, as
    /// main's 512-row tape has it: the plain norm's kernel with the rows of the pre-pass's
    /// value as one more constant, a threadgroup a row, and then each projection's int8 matmul.
    /// The normed rows are a value of the kernel's own too.
    #[test]
    fn a_norm_only_projections_read_writes_their_int8_rows() {
        type X = Rows<64, 2048>;
        type W = Weight<2048, 2048>;
        type Normed = RmsnormW4a8qNormed<
            X,
            Gain,
            Eps,
            W,
            Codes<256, 2048>,
            Groups<32, 2048>,
            Groups<32, 2048>,
        >;
        type Xq =
            RmsnormW4a8qXq<X, Gain, Eps, W, Codes<256, 2048>, Groups<32, 2048>, Groups<32, 2048>>;
        assert_eq!(
            [
                (<Normed as Value>::ROWS.get(), <Normed as Value>::COLS.get()),
                (<Xq as Value>::ROWS.get(), <Xq as Value>::COLS.get())
            ],
            [(64, 2048), (64, 2048 + 32 * 8)]
        );
        macro_rules! launch {
            ($stage:ident) => {
                $stage<
                    X,
                    Gain,
                    Eps,
                    W,
                    Codes<256, 2048>,
                    Groups<32, 2048>,
                    Groups<32, 2048>,
                    Rows<64, 2048>,
                    Normed,
                    Xq,
                    D,
                >
            };
        }
        type Norm = launch!(RmsnormW4a8q);
        const { assert!(<Norm as Kernel>::REQUIRES) }
        baked::<Norm>();
        let key = <Norm as Kernel>::KEY;
        assert_eq!(
            (key.library, key.symbol, key.uints, key.floats),
            (
                "rmsnorm",
                "rmsnorm_w4a8q_bf16_s_f16_specialized",
                &[
                    ("RMSNORM_M", 64),
                    ("RMSNORM_HIDDEN_SIZE", 2048),
                    ("RMSNORM_THREADS", 1024),
                    ("RMSNORM_W4A8_ROWS", 64)
                ][..],
                &[("RMSNORM_EPS", 1e-5), ("RMSNORM_WEIGHT_OFFSET", 0.0)][..]
            )
        );
        assert_eq!(
            (
                <Norm as Kernel>::GRID.instances(),
                <Norm as Kernel>::GRID.lanes()
            ),
            ([64, 1, 1], [1024, 1, 1])
        );
        type Matmul = launch!(RmsnormW4a8qThen);
        baked::<Matmul>();
        let key = <Matmul as Kernel>::KEY;
        assert_eq!(
            (key.library, key.symbol, key.ints),
            (
                "quantized_qmm_nax",
                "affine_qmm_w4a8_bf16_s_f16_gs_64_tn_128_nsg_4",
                &[("QMM_K", 2048), ("QMM_N", 2048), ("QMM_M", 64)][..]
            )
        );
        assert_eq!(<Matmul as Kernel>::GRID.instances(), [16, 2, 1]);
        // Rows that are not whole tiles, a chip without the unit, and a row too wide to sit
        // beside the sum's partials in a threadgroup's memory are not its.
        type At<
            const ROWS: u64,
            const INPUTS: u64,
            const WORDS: u64,
            const GROUPS: u64,
            const GEN: u32,
        > = RmsnormW4a8q<
            Rows<ROWS, INPUTS>,
            Of<1, INPUTS, half::f16>,
            Eps,
            Weight<INPUTS, 2048>,
            Codes<WORDS, 2048>,
            Groups<GROUPS, 2048>,
            Groups<GROUPS, 2048>,
            Rows<ROWS, 2048>,
            Rows<ROWS, INPUTS>,
            Of<ROWS, 1, i8>,
            metal::AppleGpu<GEN, false>,
        >;
        const { assert!(<At<512, 8192, 1024, 128, 17> as Kernel>::REQUIRES) }
        const { assert!(!<At<40, 8192, 1024, 128, 17> as Kernel>::REQUIRES) }
        const { assert!(!<At<512, 8192, 1024, 128, 16> as Kernel>::REQUIRES) }
        const { assert!(!<At<512, 16_384, 2048, 256, 17> as Kernel>::REQUIRES) }
    }

    /// The add and norm that ends a layer's attention is read by two projections, and the one
    /// that ends a layer by the next layer's three: main's `fused_add_rmsnorm_w4a8q`, the sum
    /// written where the residual was and the normed rows where the addend was.
    #[test]
    fn an_add_and_norm_only_projections_read_writes_their_int8_rows() {
        type X = Rows<64, 2048>;
        type Up = Weight<2048, 8192>;
        macro_rules! of {
            ($stage:ident) => {
                $stage<
                    X,
                    X,
                    Gain,
                    Eps,
                    Up,
                    Up,
                    Codes<256, 8192>,
                    Groups<32, 8192>,
                    Groups<32, 8192>,
                    Codes<256, 8192>,
                    Groups<32, 8192>,
                    Groups<32, 8192>,
                >
            };
        }
        type Normed = of!(AddRmsnormW4a8qPairNormed);
        type Xq = of!(AddRmsnormW4a8qPairXq);
        macro_rules! launch {
            ($stage:ident) => {
                $stage<
                    X,
                    X,
                    Gain,
                    Eps,
                    Up,
                    Up,
                    Codes<256, 8192>,
                    Groups<32, 8192>,
                    Groups<32, 8192>,
                    Codes<256, 8192>,
                    Groups<32, 8192>,
                    Groups<32, 8192>,
                    X,
                    Rows<64, 8192>,
                    Rows<64, 8192>,
                    Normed,
                    Xq,
                    D,
                >
            };
        }
        type Norm = launch!(AddRmsnormW4a8qPair);
        const { assert!(<Norm as Kernel>::REQUIRES) }
        baked::<Norm>();
        let key = <Norm as Kernel>::KEY;
        assert_eq!(
            (key.library, key.symbol, key.uints),
            (
                "fused_add_rmsnorm",
                "fused_add_rmsnorm_w4a8q_bf16_s_f16_specialized",
                &[
                    ("FUSED_ARN_M", 64),
                    ("FUSED_ARN_HIDDEN_SIZE", 2048),
                    ("FUSED_ARN_THREADS", 1024),
                    ("FUSED_ARN_W4A8_ROWS", 64)
                ][..]
            )
        );
        assert_eq!(<Norm as Kernel>::GRID.instances(), [64, 1, 1]);
        fn matmul<K: Kernel>() -> (&'static str, i64, [u64; 3]) {
            baked::<K>();
            (K::KEY.symbol, K::KEY.ints[1].1, K::GRID.instances())
        }
        const MATMUL: &str = "affine_qmm_w4a8_bf16_s_f16_gs_64_tn_128_nsg_4";
        assert_eq!(
            [
                matmul::<launch!(AddRmsnormW4a8qPairThen)>(),
                matmul::<launch!(AddRmsnormW4a8qPairThen3)>()
            ],
            [(MATMUL, 8192, [64, 2, 1]); 2]
        );
    }

    /// Rows past a matvec's and short of the matrix unit's are the simdgroup matmul, a tile of
    /// 32 rows by 32 outputs a threadgroup, as main's tape for a chip without the unit has it.
    /// A projection with 512 tiles or more is one launch.
    #[test]
    fn rows_past_a_matvecs_are_the_simdgroup_matmul() {
        type At<const ROWS: u64, const OUTPUTS: u64, const GEN: u32> = AffineQmmT<
            Rows<ROWS, 2048>,
            Weight<2048, OUTPUTS>,
            Codes<256, OUTPUTS>,
            Groups<32, OUTPUTS>,
            Groups<32, OUTPUTS>,
            Rows<ROWS, OUTPUTS>,
            metal::AppleGpu<GEN, false>,
        >;
        type Up = At<64, 8192, 16>;
        const { assert!(<Up as Kernel>::REQUIRES) }
        baked::<Up>();
        let key = <Up as Kernel>::KEY;
        assert_eq!(
            (key.library, key.symbol, key.ints, key.bools),
            (
                "quantized_qmm",
                "affine_qmm_t_bf16_s_f16_gs_64_b_4_alN_true_batch_0",
                &[("QMM_K", 2048), ("QMM_N", 8192), ("QMM_M", 64)][..],
                &[("AFFINE_CODES_OFFSET8", false)][..]
            )
        );
        assert_eq!(
            (
                <Up as Kernel>::GRID.instances(),
                <Up as Kernel>::GRID.lanes()
            ),
            ([256, 2, 1], [32, 2, 2])
        );
        // Outputs that are not whole tiles are the kernel that guards its last tile.
        type Ragged = At<64, 16_400, 16>;
        const { assert!(<Ragged as Kernel>::REQUIRES) }
        baked::<Ragged>();
        assert_eq!(
            (
                <Ragged as Kernel>::KEY.symbol,
                <Ragged as Kernel>::GRID.instances()
            ),
            (
                "affine_qmm_t_bf16_s_f16_gs_64_b_4_alN_false_batch_0",
                [513, 2, 1]
            )
        );
        // Fewer rows are a matvec's, fewer tiles are split, and the matrix unit takes a tile
        // of rows or more; under one it leaves them here, where the codes are read signed.
        const { assert!(!<At<8, 8192, 16> as Kernel>::REQUIRES) }
        const { assert!(!<At<64, 2048, 16> as Kernel>::REQUIRES) }
        const { assert!(!<At<64, 8192, 17> as Kernel>::REQUIRES) }
        const { assert!(<At<24, 128_256, 17> as Kernel>::REQUIRES) }
        assert_eq!(<At<24, 128_256, 17> as Kernel>::KEY.bools, [SIGNED]);
    }

    /// A projection of few tiles is split along its inputs into stretches of whole groups, as
    /// many as bring its threadgroups to 512: each stretch's threadgroups write a matrix of
    /// the kernel's own value, and the second launch sums the stretches into the output.
    #[test]
    fn a_matmul_of_few_tiles_is_split_along_its_inputs_and_summed() {
        type X = Rows<64, 2048>;
        type W = Weight<2048, 512>;
        type Parts = AffineQmmTSplitkParts<X, W, Codes<256, 512>, Groups<32, 512>, Groups<32, 512>>;
        assert_eq!(
            (<Parts as Value>::ROWS.get(), <Parts as Value>::COLS.get()),
            (16 * 64, 512)
        );
        macro_rules! launch {
            ($stage:ident) => {
                $stage<
                    X,
                    W,
                    Codes<256, 512>,
                    Groups<32, 512>,
                    Groups<32, 512>,
                    Rows<64, 512>,
                    Parts,
                    metal::AppleGpu<16, false>,
                >
            };
        }
        type Split = launch!(AffineQmmTSplitk);
        const { assert!(<Split as Kernel>::REQUIRES) }
        baked::<Split>();
        let key = <Split as Kernel>::KEY;
        assert_eq!(
            (key.library, key.symbol, key.ints),
            (
                "quantized_qmm",
                "affine_qmm_t_splitk_bf16_s_f16_gs_64_b_4_alN_true",
                &[
                    ("QMM_K", 2048),
                    ("QMM_N", 512),
                    ("QMM_M", 64),
                    ("QMM_K_PARTITION_SIZE", 128)
                ][..]
            )
        );
        assert_eq!(
            (
                <Split as Kernel>::GRID.instances(),
                <Split as Kernel>::GRID.lanes()
            ),
            ([16, 2, 16], [32, 2, 2])
        );
        type Sum = launch!(AffineQmmTSplitkThen);
        baked::<Sum>();
        let key = <Sum as Kernel>::KEY;
        assert_eq!(
            (key.library, key.symbol, key.uints),
            (
                "quantized_splitk_reduce",
                "splitk_reduce_sum_bf16",
                &[("REDUCE_M", 64), ("REDUCE_N", 512), ("REDUCE_SPLIT_K", 16)][..]
            )
        );
        assert_eq!(
            (
                <Sum as Kernel>::GRID.instances(),
                <Sum as Kernel>::GRID.lanes()
            ),
            ([128, 1, 1], [256, 1, 1])
        );
    }

    /// Rows of a tile of the matrix unit's or more that are not whole tiles of the int8
    /// matmul's are the unit's matmul over the codes: a threadgroup a tile of 64 rows by 64
    /// outputs, four simdgroups two by two. Past two tiles of rows, with six tiles of outputs
    /// and sixteen steps of inputs, a fifth decodes the next tile while the four multiply.
    #[test]
    fn rows_short_of_whole_int8_tiles_are_the_matrix_units_matmul_over_codes() {
        type At<const ROWS: u64, const OUTPUTS: u64, const GEN: u32> = AffineQmmTNax<
            Rows<ROWS, 2048>,
            Weight<2048, OUTPUTS>,
            Codes<256, OUTPUTS>,
            Groups<32, OUTPUTS>,
            Groups<32, OUTPUTS>,
            Rows<ROWS, OUTPUTS>,
            metal::AppleGpu<GEN, false>,
        >;
        fn stated<K: Kernel>() -> (&'static str, [u64; 3], [u64; 3]) {
            const { assert!(K::REQUIRES) }
            baked::<K>();
            assert_eq!(K::KEY.library, "quantized_qmm_nax");
            assert_eq!(K::KEY.bools, [SIGNED]);
            (K::KEY.symbol, K::GRID.instances(), K::GRID.lanes())
        }
        assert_eq!(
            stated::<At<40, 2048, 17>>(),
            (
                "affine_qmm_t_nax_bf16_s_f16_gs_64_b_4_alN_true_batch_0",
                [32, 1, 1],
                [32, 2, 2]
            )
        );
        assert_eq!(
            <At<40, 2048, 17> as Kernel>::KEY.ints,
            [("QMM_K", 2048), ("QMM_N", 2048), ("QMM_M", 40)]
        );
        assert_eq!(
            stated::<At<136, 512, 17>>(),
            (
                "affine_qmm_t_nax_producer_bf16_s_f16_gs_64_b_4_alN_true_batch_0",
                [8, 3, 1],
                [32, 5, 1]
            )
        );
        // Five tiles of outputs keep the four simdgroups, and outputs that are not whole
        // tiles are the kernel that guards its last.
        assert_eq!(
            stated::<At<136, 320, 17>>(),
            (
                "affine_qmm_t_nax_bf16_s_f16_gs_64_b_4_alN_true_batch_0",
                [5, 3, 1],
                [32, 2, 2]
            )
        );
        assert_eq!(
            stated::<At<136, 2000, 17>>(),
            (
                "affine_qmm_t_nax_producer_bf16_s_f16_gs_64_b_4_alN_false_batch_0",
                [32, 3, 1],
                [32, 5, 1]
            )
        );
        // Whole tiles of the int8 matmul's are its own, fewer rows than a tile are the
        // simdgroup matmul's, a narrow projection keeps its one-row kernel, and a chip
        // without the unit has none of it.
        const { assert!(!<At<64, 2048, 17> as Kernel>::REQUIRES) }
        const { assert!(!<At<24, 2048, 17> as Kernel>::REQUIRES) }
        const { assert!(!<At<40, 64, 17> as Kernel>::REQUIRES) }
        const { assert!(!<At<40, 2048, 16> as Kernel>::REQUIRES) }
    }

    /// A narrow projection's few outputs give a kernel of row tiles a handful of threadgroups,
    /// so on a chip with the matrix unit its rows, up to 64, are the one-row kernel's, a
    /// threadgroup row a row; on a chip without it they are the wide kernel's.
    #[test]
    fn a_narrow_projections_rows_are_the_one_row_kernels() {
        type Narrow<const ROWS: u64, const OUTPUTS: u64, const GEN: u32> = AffineQmvFast<
            Rows<ROWS, 2048>,
            Weight<2048, OUTPUTS>,
            Codes<256, OUTPUTS>,
            Groups<32, OUTPUTS>,
            Groups<32, OUTPUTS>,
            Rows<ROWS, OUTPUTS>,
            metal::AppleGpu<GEN, false>,
        >;
        type At = Narrow<8, 64, 17>;
        assert_eq!(
            stated::<At>(),
            (
                "quantized_qmv",
                MATVEC,
                vec![("IN_VEC_SIZE", 2048), ("OUT_VEC_SIZE", 64)],
                [8, 16, 1]
            )
        );
        const { assert!(<Narrow<64, 48, 17> as Kernel>::REQUIRES) }
        const { assert!(!<Small<8, 2048, 256, 32, 64, 17> as Kernel>::REQUIRES) }
        const { assert!(!<Wide<4, 2048, 256, 32, 64, 17> as Kernel>::REQUIRES) }
        // A wider projection, more rows, or a chip without the unit: not the one-row kernel's.
        const { assert!(!<Narrow<8, 128, 17> as Kernel>::REQUIRES) }
        const { assert!(!<Narrow<65, 64, 17> as Kernel>::REQUIRES) }
        const { assert!(!<Narrow<8, 64, 16> as Kernel>::REQUIRES) }
        const { assert!(<Wide<8, 2048, 256, 32, 64, 16> as Kernel>::REQUIRES) }
    }

    /// A weight is read by the kernels of its storage alone: the dense matrix-vector kernel
    /// claims no weight stored as codes with a scale, and the kernel over codes claims no weight
    /// stored as the checkpoint's element.
    #[test]
    fn a_kernel_claims_only_the_storage_it_reads() {
        type W = Weight<2048, 2048>;
        type DenseOverCodes = Gemv<
            Hidden,
            W,
            Codes<256, 2048>,
            Groups<32, 2048>,
            Groups<32, 2048>,
            Of<1, 2048, Act>,
            D,
        >;
        const { assert!(!<DenseOverCodes as Kernel>::REQUIRES) }
        type CodesOverDense =
            AffineQmvFast<Hidden, W, Of<2048, 2048, Act>, Absent, Absent, Of<1, 2048, Act>, D>;
        const { assert!(!<CodesOverDense as Kernel>::REQUIRES) }
        type DenseGate = Of<8192, 2048, Act>;
        type GatedOverCodes = GateUpRow<
            Hidden,
            Weight<2048, 8192>,
            Weight<2048, 8192>,
            Codes<256, 8192>,
            Groups<32, 8192>,
            Groups<32, 8192>,
            Codes<256, 8192>,
            Groups<32, 8192>,
            Groups<32, 8192>,
            Mlp,
            D,
        >;
        const { assert!(!<GatedOverCodes as Kernel>::REQUIRES) }
        type GatedOverDense = AffineQmvGatedFast<
            Hidden,
            Weight<2048, 8192>,
            Weight<2048, 8192>,
            DenseGate,
            Absent,
            Absent,
            DenseGate,
            Absent,
            Absent,
            Mlp,
            D,
        >;
        const { assert!(!<GatedOverDense as Kernel>::REQUIRES) }
    }
}
