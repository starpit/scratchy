// SPDX-License-Identifier: Apache-2.0
//! `kernel!`: each kernel instantiated at smollm2-135m, as its forward uses it. The symbols,
//! constants and grids expected are the ones main's baked tape for the model dispatches.

use scratchy_inference::kernel::{
    Bind, Binding, Compiled, Constant, Grid, Index, Kernel, Key, Launch, Operand, Role, Scalar,
    StoreBinding, Value,
};
use scratchy_inference::state::{At, Bytes, Life, Stored};
use scratchy_inference::{Extent, Layer};
use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_target_metal_kernels::argmax::{Argmax, ArgmaxTokens, argmax};
use scratchy_target_metal_kernels::attention::{
    AttentionDecodeRoped, AttentionDecodeRopedAttn, AttentionDecodeRopedPartials,
    AttentionDecodeRopedThen, AttentionDecodeRows, AttentionDecodeRowsAttn,
    AttentionDecodeRowsPartials, AttentionDecodeRowsThen, AttentionDecodeRowsThen3,
    AttentionPrefillNax, AttentionPrefillNaxRoped, AttentionPrefillNaxThen,
    AttentionPrefillNaxThen3, AttentionPrefillNaxThen4, AttentionPrefillNaxThen5,
    AttentionPrefillSteel, AttentionPrefillSteelThen4, AttentionPrefillSteelThen5,
};
use scratchy_target_metal_kernels::bake::bake;
use scratchy_target_metal_kernels::elementwise::ResidualAdd;
use scratchy_target_metal_kernels::embed::{Embed, EmbedY};
use scratchy_target_metal_kernels::fused_add_rmsnorm::{AddRmsnorm, add_rmsnorm};
use scratchy_target_metal_kernels::fused_gate_up_silu_mul::{GateUpRow, GateUpRowY, GateUpTile};
use scratchy_target_metal_kernels::gemm::{
    GemmBlocked, GemmNax, GemmTile, GemmTileF16, Gemv, GemvY,
};
use scratchy_target_metal_kernels::rmsnorm::{Rmsnorm, rmsnorm};
use scratchy_target_metal_kernels::rope::RopeAppend;
use scratchy_target_metal_kernels::row_program::{AddRmsnormRows, add_rmsnorm_rows};
use scratchy_target_metal_kernels::sample_rows::{
    ArgmaxSampledRows, ArgmaxSampledRowsGathered, ArgmaxSampledRowsThen, ArgmaxSampledRowsTokens,
    argmax_sampled_rows,
};
use scratchy_target_metal_kernels::silu_mul::SiluMul;
use scratchy_target_metal_kernels::{AppleGpu, Step, Workload};

type C = Smollm2_135m;

/// `K`'s key, its kernel compiled from its shader with the key's constants compiled in: its
/// symbol is one its library instantiates, and each constant it sets is one the shader reads.
fn baked<K: Kernel>() -> Key {
    let compiled = bake(&[K::KEY]);
    assert_eq!(compiled.len(), 1);
    K::KEY
}

/// The residual stream at one token a step: `[1, hidden_size]` of the checkpoint's element.
struct Hidden;
impl Value for Hidden {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: Extent = Extent::new(1);
    const COLS: Extent = Extent::new(C::HIDDEN_SIZE);
}

/// A norm's gain: `[hidden_size]`. Main's tape reads it as f16 beside bf16 activations.
struct Gain;
impl Value for Gain {
    type Elem = half::f16;
    const ROWS: Extent = Extent::new(1);
    const COLS: Extent = Extent::new(C::HIDDEN_SIZE);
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
    let key = baked::<Norm>();
    assert_eq!(key.library, "rmsnorm");
    assert_eq!(key.symbol, "rmsnorm_bf16_s_f16_specialized");
    let named = |name, value| Constant { name, value };
    assert_eq!(
        key.constants,
        [
            named("RMSNORM_M", Compiled::Uint(1)),
            named("RMSNORM_HIDDEN_SIZE", Compiled::Uint(576)),
            named("RMSNORM_EPS", Compiled::Float(1e-5)),
            named("RMSNORM_WEIGHT_OFFSET", Compiled::Float(0.0)),
            named("RMSNORM_THREADS", Compiled::Uint(1024)),
        ]
    );
    assert!(key.unset.is_empty());
    assert_eq!(
        <Norm as Kernel>::GRID,
        Grid {
            instances: [1, 1, 1],
            lanes: [1024, 1, 1]
        }
    );
    // Buffers 0 to 2: `output` writes `y` (the fourth type parameter), `input` reads `x`,
    // `weight` reads `w`.
    let bound = |name, index, operand, role| Binding {
        name,
        index,
        operand,
        role,
    };
    assert_eq!(
        <Norm as Kernel>::BINDINGS,
        [
            bound("output", 0, 3, Role::Write),
            bound("input", 1, 0, Role::Read),
            bound("weight", 2, 1, Role::Read)
        ]
    );
    // It states no `requires`: every use meets it.
    const { assert!(<Norm as Kernel>::REQUIRES) };
}

/// Where a launch binds a buffer: in the region, in the weights, or a layer's buffer of a state.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Bound {
    Value(u64),
    Weight(u64),
    Store(At, u64),
}

/// What a launcher is handed: each launch's symbol and, in the order it binds them, each
/// buffer's place in the kernel's signature and where it is bound. And the launches run.
#[derive(Default)]
struct Launched {
    launches: Vec<(&'static str, Vec<(u32, Bound)>)>,
    ran: usize,
}

impl Launch for Launched {
    type Bind<'l> = &'l mut Launched;

    fn launch<K: Kernel>(&mut self) -> &mut Launched {
        self.launches.push((K::KEY.symbol, Vec::new()));
        self
    }

    fn fence(&mut self) {}
}

impl Launched {
    fn bound(&mut self, index: Index, bound: Bound) {
        let (_, binds) = self.launches.last_mut().expect("a launch is begun");
        binds.push((index.get(), bound));
    }
}

impl Bind for &mut Launched {
    fn value(&mut self, index: Index, at: Bytes) {
        self.bound(index, Bound::Value(at.get()));
    }

    fn weight(&mut self, index: Index, at: Bytes) {
        self.bound(index, Bound::Weight(at.get()));
    }

    fn store<S: Stored>(&mut self, index: Index, layer: Layer) {
        self.bound(index, Bound::Store(S::AT, layer.get()));
    }

    fn run(self) {
        self.ran += 1;
    }
}

/// A stand-in for a forward's value: it lies `AT` bytes into the region.
struct Lies<const AT: u64, V>(std::marker::PhantomData<V>);
impl<const AT: u64, V: Value> Value for Lies<AT, V> {
    type Elem = V::Elem;
    const ROWS: Extent = V::ROWS;
    const COLS: Extent = V::COLS;
}
impl<const AT: u64, V> Operand for Lies<AT, V> {
    type Of = ();

    fn bind<B: Bind>(binds: &mut B, index: Index, (): ()) {
        binds.value(index, Bytes::new(AT));
    }
}

/// A stand-in for a forward's weight a layer: a gain, each layer's directly after the last's.
impl Operand for Gain {
    type Of = Layer;

    fn bind<B: Bind>(binds: &mut B, index: Index, of: Layer) {
        binds.weight(index, Bytes::new(of.get() * C::HIDDEN_SIZE * 2));
    }
}

type D = AppleGpu<17, false>;
/// The residual stream of a step of `ROWS` tokens.
struct Stream<const ROWS: u64>;
impl<const ROWS: u64> Value for Stream<ROWS> {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: Extent = Extent::new(ROWS);
    const COLS: Extent = Extent::new(C::HIDDEN_SIZE);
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

/// A few rows' add and norm are one program of six instructions: both rows loaded, summed,
/// normed, the sum stored over the residual and the norm in a buffer of its own.
#[test]
fn a_few_rows_add_and_norm_are_a_row_program() {
    let key = baked::<AddNormRows<1>>();
    assert_eq!(key.library, "row_program");
    assert_eq!(key.symbol, "row_program_bf16_s_f16");
    let named = |name, value| Constant { name, value };
    assert_eq!(
        key.constants,
        [
            named("RP_WIDTH", Compiled::Uint(576)),
            named("RP_THREADS", Compiled::Uint(1024)),
            named("RP_LEN", Compiled::Uint(6)),
            named("RP_WORD_0", Compiled::Uint(0)),
            named("RP_F_0", Compiled::Float(0.0)),
            named("RP_G_0", Compiled::Float(0.0)),
            named("RP_WORD_1", Compiled::Uint(272)),
            named("RP_F_1", Compiled::Float(0.0)),
            named("RP_G_1", Compiled::Float(0.0)),
            named("RP_WORD_2", Compiled::Uint(4129)),
            named("RP_F_2", Compiled::Float(0.0)),
            named("RP_G_2", Compiled::Float(0.0)),
            named("RP_WORD_3", Compiled::Uint(562)),
            named("RP_F_3", Compiled::Float(1e-5)),
            named("RP_G_3", Compiled::Float(0.0)),
            named("RP_WORD_4", Compiled::Uint(517)),
            named("RP_F_4", Compiled::Float(0.0)),
            named("RP_G_4", Compiled::Float(0.0)),
            named("RP_WORD_5", Compiled::Uint(789)),
            named("RP_F_5", Compiled::Float(0.0)),
            named("RP_G_5", Compiled::Float(0.0)),
        ]
    );
    assert_eq!(
        <AddNormRows<4> as Kernel>::GRID,
        Grid {
            instances: [4, 1, 1],
            lanes: [1024, 1, 1]
        }
    );
    // Type parameters: a (the delta), b (the residual), w, eps, then r and y. The sum is stored
    // in the residual's buffer, the norm in one of its own.
    let bound = |name, index, operand, role| Binding {
        name,
        index,
        operand,
        role,
    };
    assert_eq!(
        <AddNormRows<1> as Kernel>::BINDINGS,
        [
            bound("in0", 0, 0, Role::Read),
            bound("in1", 1, 1, Role::Read),
            bound("out0", 4, 4, Role::WriteInPlace { of: 1 }),
            bound("out1", 5, 5, Role::Write),
            bound("g0", 7, 2, Role::Read),
        ]
    );
}

/// `fused_add_rmsnorm` claims an add and the norm of its sum. It writes both in place: the sum
/// in the residual's buffer, the norm in the delta's.
#[test]
fn add_rmsnorm_claims_a_subtree_and_writes_in_place() {
    let key = baked::<AddNorm>();
    assert_eq!(key.library, "fused_add_rmsnorm");
    assert_eq!(key.symbol, "fused_add_rmsnorm_bf16_s_f16_specialized");
    let named = |name, value| Constant { name, value };
    assert_eq!(
        key.constants,
        [
            named("FUSED_ARN_M", Compiled::Uint(8)),
            named("FUSED_ARN_HIDDEN_SIZE", Compiled::Uint(576)),
            named("FUSED_ARN_EPS", Compiled::Float(1e-5)),
            named("FUSED_ARN_WEIGHT_OFFSET", Compiled::Float(0.0)),
            named("FUSED_ARN_THREADS", Compiled::Uint(1024)),
        ]
    );
    assert_eq!(<AddNorm as Kernel>::GRID.lanes, [1024, 1, 1]);
    // Type parameters: a (the delta), b (the residual), w, eps, then r and y. `residual` holds
    // `r` in `b`'s buffer, `delta` holds `y` in `a`'s, `weight` reads `w`.
    let bound = |name, index, operand, role| Binding {
        name,
        index,
        operand,
        role,
    };
    assert_eq!(
        <AddNorm as Kernel>::BINDINGS,
        [
            bound("residual", 0, 4, Role::WriteInPlace { of: 1 }),
            bound("delta", 1, 5, Role::WriteInPlace { of: 0 }),
            bound("weight", 2, 2, Role::Read),
        ]
    );
}

/// Each kernel's function launches its use: it begins the launch with a type whose facts are
/// consts, binds each buffer of the kernel's signature where its operand lies, and runs it.
#[test]
fn a_kernels_function_launches_its_use() {
    // The sum's two operands at the region's start and 9216 bytes in, and layer 3's gain.
    type Delta = Lies<0, Stream<8>>;
    type Residual = Lies<9216, Stream<8>>;
    let mut launched = Launched::default();
    add_rmsnorm::<Delta, Residual, Gain, Eps, Residual, Delta, D, _>(
        &mut launched,
        ((), (), Layer::new(3)),
    );
    // The fused kernel writes the sum over the residual and the norm over the delta.
    assert_eq!(
        launched.launches,
        [(
            "fused_add_rmsnorm_bf16_s_f16_specialized",
            vec![
                (0, Bound::Value(9216)),
                (1, Bound::Value(0)),
                (2, Bound::Weight(3 * 1152))
            ]
        )]
    );

    // A row: the program reads the two, writes the sum over the second and the norm apart.
    type One<const AT: u64> = Lies<AT, Stream<1>>;
    let mut launched = Launched::default();
    add_rmsnorm_rows::<One<0>, One<1152>, Gain, Eps, One<1152>, One<2304>, D, _>(
        &mut launched,
        ((), (), Layer::new(0)),
    );
    rmsnorm::<Lies<0, Hidden>, Gain, Eps, Lies<1152, Hidden>, D, _>(
        &mut launched,
        ((), Layer::new(29)),
    );
    assert_eq!(
        launched.launches,
        [
            (
                "row_program_bf16_s_f16",
                vec![
                    (0, Bound::Value(0)),
                    (1, Bound::Value(1152)),
                    (4, Bound::Value(1152)),
                    (5, Bound::Value(2304)),
                    (7, Bound::Weight(0))
                ]
            ),
            (
                "rmsnorm_bf16_s_f16_specialized",
                vec![
                    (0, Bound::Value(1152)),
                    (1, Bound::Value(0)),
                    (2, Bound::Weight(29 * 1152))
                ]
            )
        ]
    );
    assert_eq!(launched.ran, 2);
}

/// `q_proj`, as its arch states it: `[hidden_size, heads * head_dim]`, of the checkpoint's element.
struct QProj;
impl Value for QProj {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: Extent = Extent::new(C::HIDDEN_SIZE);
    const COLS: Extent = Extent::new(C::NUM_ATTENTION_HEADS * C::HEAD_DIM);
}

/// The residual stream of a 512-token prefill step.
struct Prompt;
impl Value for Prompt {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: Extent = Extent::new(512);
    const COLS: Extent = Extent::new(C::HIDDEN_SIZE);
}

/// A matmul's output takes its rows from the activation and its columns from the weight's
/// outputs: one token through `q_proj` is `[1, 576]`.
#[test]
fn a_gemm_writes_its_rows_by_the_weights_outputs() {
    type Y = GemvY<Hidden, QProj>;
    assert_eq!(<Y as Value>::ROWS, Extent::new(1));
    assert_eq!(<Y as Value>::COLS, Extent::new(576));
}

/// One token: the matrix-vector kernel claims it, 144 threadgroups of four outputs.
#[test]
fn one_row_runs_the_gemv() {
    type Use = Gemv<Hidden, QProj, GemvY<Hidden, QProj>, D>;
    let key = baked::<Use>();
    assert_eq!((key.library, key.symbol), ("gemm", "gemv_bf16_specialized"));
    let named = |name, value| Constant { name, value };
    assert_eq!(
        key.constants,
        [
            named("GEMM_M", Compiled::Uint(1)),
            named("GEMM_N", Compiled::Uint(576)),
            named("GEMM_K", Compiled::Uint(576)),
        ]
    );
    assert_eq!(
        <Use as Kernel>::GRID,
        Grid {
            instances: [144, 1, 1],
            lanes: [256, 1, 1]
        }
    );
}

/// A step's residual stream stored as f16: `ROWS` rows of the checkpoint's width.
struct F16Rows<const ROWS: u64>;
impl<const ROWS: u64> Value for F16Rows<ROWS> {
    type Elem = half::f16;
    const ROWS: Extent = Extent::new(ROWS);
    const COLS: Extent = Extent::new(C::HIDDEN_SIZE);
}

/// Exactly one of the matmul's bodies claims a use, by its rows, its widths, its element and
/// the chip. One token is the matrix-vector kernel's on any chip, in either element. A 512-row
/// prefill of a 576-wide bf16 matmul is the matrix unit's where the chip has one (576 is nine
/// tiles of 64), and the blocked body's where it has none; in f16 it is the one f16 body's. A
/// body with no symbol for a use's element does not claim it.
const _: () = {
    type Out<X> = GemvY<X, QProj>;
    const fn claims<X: Value, G: scratchy_target_metal_kernels::Device>() -> [bool; 5] {
        [
            <Gemv<X, QProj, Out<X>, G> as Kernel>::REQUIRES,
            <GemmNax<X, QProj, Out<X>, G> as Kernel>::REQUIRES,
            <GemmBlocked<X, QProj, Out<X>, G> as Kernel>::REQUIRES,
            <GemmTile<X, QProj, Out<X>, G> as Kernel>::REQUIRES,
            <GemmTileF16<X, QProj, Out<X>, G> as Kernel>::REQUIRES,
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
    assert!(only(claims::<Hidden, AppleGpu<17, false>>(), 0));
    assert!(only(claims::<Hidden, AppleGpu<16, false>>(), 0));
    assert!(only(claims::<Prompt, AppleGpu<17, false>>(), 1));
    assert!(only(claims::<Prompt, AppleGpu<16, false>>(), 2));
    assert!(only(claims::<Rows8<576, Act>, AppleGpu<17, false>>(), 0));
    assert!(only(claims::<F16Rows<1>, AppleGpu<17, false>>(), 0));
    assert!(only(claims::<F16Rows<512>, AppleGpu<17, false>>(), 4));
    assert!(only(claims::<F16Rows<512>, AppleGpu<16, false>>(), 4));
    // A use no body states a symbol for has no symbol and no claim.
    assert!(!<GemmTileF16<Prompt, QProj, Out<Prompt>, D>>::SYMBOL.1);
};

/// The matrix unit's body reads its dimensions as signed counts, K then N then M.
#[test]
fn the_matrix_units_gemm_states_signed_dimensions() {
    type Use = GemmNax<Prompt, QProj, GemvY<Prompt, QProj>, D>;
    let key = baked::<Use>();
    assert_eq!(
        (key.library, key.symbol),
        ("quantized_qmm_nax", "gemm_nax_bf16_dense")
    );
    let named = |name, value| Constant { name, value };
    assert_eq!(
        key.constants,
        [
            named("QMM_K", Compiled::Int(576)),
            named("QMM_N", Compiled::Int(576)),
            named("QMM_M", Compiled::Int(512)),
        ]
    );
    assert_eq!(
        <Use as Kernel>::GRID,
        Grid {
            instances: [9, 8, 1],
            lanes: [32, 2, 2]
        }
    );
}

/// `embed_tokens`: `[vocab_size, hidden_size]`.
struct Table;
impl Value for Table {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: Extent = Extent::new(C::VOCAB_SIZE);
    const COLS: Extent = Extent::new(C::HIDDEN_SIZE);
}

/// A SwiGLU's gate or up at one token: `[1, intermediate_size]`.
struct Mlp;
impl Value for Mlp {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: Extent = Extent::new(1);
    const COLS: Extent = Extent::new(C::INTERMEDIATE_SIZE);
}

/// The embedding gathers a row of 576 a token of the step, of the table's element.
#[test]
fn embed_gathers_the_tables_rows() {
    type Ids = Weave<Step<1, 1, 128>>;
    type Y = EmbedY<Ids, Table>;
    assert_eq!(
        (<Y as Value>::ROWS, <Y as Value>::COLS),
        (Extent::new(1), Extent::new(576))
    );
    type Wide = EmbedY<Weave<Step<64, 1, 128>>, Table>;
    assert_eq!(<Wide as Value>::ROWS, Extent::new(64));
    type Use = Embed<Ids, Table, Y, D>;
    let key = baked::<Use>();
    assert_eq!(
        (key.library, key.symbol),
        ("embed", "embed_bf16_specialized")
    );
    let named = |name, value| Constant { name, value };
    assert_eq!(
        key.constants,
        [
            named("EMBED_M", Compiled::Uint(1)),
            named("EMBED_HIDDEN_SIZE", Compiled::Uint(576))
        ]
    );
    // The table is its one value operand; the ids are the step's, bound from its buffer.
    let places: Vec<(&str, u32)> = (<Use as Kernel>::STORES.iter())
        .map(|bound| (bound.name, bound.index))
        .collect();
    assert_eq!(places, [("indices", 2)]);
}

/// The SwiGLU activation claims `silu(gate) * up` whole: 1536 elements a token, six
/// threadgroups of 256.
#[test]
fn silu_mul_claims_the_activation_and_the_product() {
    type Use = SiluMul<Mlp, Mlp, Mlp, D>;
    let key = baked::<Use>();
    assert_eq!((key.library, key.symbol), ("silu_mul", "silu_mul_bf16"));
    assert_eq!(key.constants[0].value, Compiled::Uint(1536));
    assert_eq!(<Use as Kernel>::GRID.instances, [6, 1, 1]);
}

/// The residual add takes no constant and writes its sum in the residual's buffer.
#[test]
fn residual_add_writes_in_place() {
    type Use = ResidualAdd<Hidden, Hidden, Hidden, D>;
    let key = baked::<Use>();
    assert_eq!(key.symbol, "residual_add_bf16_specialized");
    assert!(key.constants.is_empty());
    // Type parameters: delta, residual, then y. `residual` holds `y` in `residual`'s buffer.
    let bound = |name, index, operand, role| Binding {
        name,
        index,
        operand,
        role,
    };
    assert_eq!(
        <Use as Kernel>::BINDINGS,
        [
            bound("residual", 0, 2, Role::WriteInPlace { of: 1 }),
            bound("delta", 1, 0, Role::Read)
        ]
    );
    assert_eq!(<Use as Kernel>::GRID.instances, [3, 1, 1]);
}

/// `mlp.gate_proj` or `mlp.up_proj`, as its arch states it: `[hidden_size, intermediate_size]`.
struct MlpProj;
impl Value for MlpProj {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: Extent = Extent::new(C::HIDDEN_SIZE);
    const COLS: Extent = Extent::new(C::INTERMEDIATE_SIZE);
}

/// One token's gated MLP is one kernel: both projections and the activation, 384 threadgroups
/// of four outputs, reading `gate_proj` and `up_proj` as one buffer.
#[test]
fn one_rows_gated_mlp_is_one_kernel_over_both_weights() {
    type Y = GateUpRowY<Hidden, MlpProj, MlpProj>;
    assert_eq!(
        (<Y as Value>::ROWS, <Y as Value>::COLS),
        (Extent::new(1), Extent::new(1536))
    );
    type Use = GateUpRow<Hidden, MlpProj, MlpProj, Y, D>;
    let key = baked::<Use>();
    assert_eq!(
        (key.library, key.symbol),
        (
            "fused_gate_up_silu_mul",
            "fused_gate_up_silu_mul_decode_bf16_specialized"
        )
    );
    let named = |name, value| Constant { name, value };
    assert_eq!(
        key.constants,
        [
            named("FUSED_MLP_DECODE_M", Compiled::Uint(1)),
            named("FUSED_MLP_DECODE_N", Compiled::Uint(1536)),
            named("FUSED_MLP_DECODE_K", Compiled::Uint(576)),
            named("FUSED_MLP_DECODE_IS_GELU", Compiled::Bool(false)),
        ]
    );
    assert_eq!(
        <Use as Kernel>::GRID,
        Grid {
            instances: [384, 1, 1],
            lanes: [256, 1, 1]
        }
    );
    // Type parameters: x, gate, up, then y. Buffer 2 holds `gate`, then `up` directly after it.
    let bound = |name, index, operand, role| Binding {
        name,
        index,
        operand,
        role,
    };
    assert_eq!(
        <Use as Kernel>::BINDINGS,
        [
            bound("output", 0, 3, Role::Write),
            bound("input", 1, 0, Role::Read),
            bound("weight", 2, 1, Role::Read),
            bound("weight", 2, 2, Role::ReadAfter { of: 1 }),
        ]
    );
}

/// A 512-row prefill's gated MLP runs the tiled body: 48 by 16 tiles of 32. Exactly one of the
/// two bodies claims a use.
#[test]
fn a_prefills_gated_mlp_runs_the_tiles() {
    type Y = GateUpRowY<Prompt, MlpProj, MlpProj>;
    type Use = GateUpTile<Prompt, MlpProj, MlpProj, Y, D>;
    assert_eq!(
        baked::<Use>().symbol,
        "fused_gate_up_silu_mul_gemm_steel_bf16_specialized"
    );
    assert_eq!(
        <Use as Kernel>::GRID,
        Grid {
            instances: [48, 16, 1],
            lanes: [128, 1, 1]
        }
    );
    const {
        assert!(<Use as Kernel>::REQUIRES);
        assert!(!<GateUpRow<Prompt, MlpProj, MlpProj, Y, D> as Kernel>::REQUIRES);
        type One = GateUpRowY<Hidden, MlpProj, MlpProj>;
        assert!(<GateUpRow<Hidden, MlpProj, MlpProj, One, D> as Kernel>::REQUIRES);
        assert!(!<GateUpTile<Hidden, MlpProj, MlpProj, One, D> as Kernel>::REQUIRES);
    };
}

/// What an inference weaves the kinds with at smollm2-135m and a point of the workload: each
/// fact a kind names is the checkpoint's or the point's.
struct Weave<W>(std::marker::PhantomData<W>);
impl<W: Workload> scratchy_target_metal_kernels::state::TokensFacts for Weave<W> {
    const HELD: scratchy_inference::state::Slot = scratchy_inference::state::Slot::FIRST;
    const TOKENS: u64 = W::TOKENS;
}
impl<W: Workload> scratchy_target_metal_kernels::state::PositionsFacts for Weave<W> {
    const HELD: scratchy_inference::state::Slot = scratchy_inference::state::Slot::FIRST;
    const TOKENS: u64 = W::TOKENS;
}
impl<W: Workload> scratchy_target_metal_kernels::state::SlotsFacts for Weave<W> {
    const HELD: scratchy_inference::state::Slot = scratchy_inference::state::Slot::FIRST;
    const TOKENS: u64 = W::TOKENS;
}
impl<W: Workload> scratchy_target_metal_kernels::state::BlocksFacts for Weave<W> {
    const HELD: scratchy_inference::state::Slot = scratchy_inference::state::Slot::FIRST;
    const SEQUENCES: u64 = W::SEQUENCES;
    const SEQUENCE_PAGES: u64 = W::SEQUENCE_PAGES;
    const PAGE_ROWS: u64 = W::PAGE_ROWS;
}
impl<W: Workload> scratchy_target_metal_kernels::state::SamplingFacts for Weave<W> {
    const HELD: scratchy_inference::state::Slot = scratchy_inference::state::Slot::FIRST;
    const SEQUENCES: u64 = W::SEQUENCES;
}
impl<W: Workload> scratchy_target_metal_kernels::state::KvFacts for Weave<W> {
    const HELD: scratchy_inference::state::Slot = scratchy_inference::state::Slot::FIRST;
    const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
    const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
    const HEAD_DIM: u64 = C::HEAD_DIM;
    type Act = <C as Checkpoint>::Elem;
    const PAGE_ROWS: u64 = W::PAGE_ROWS;
    const SEQUENCE_PAGES: u64 = W::SEQUENCE_PAGES;
    const SEQUENCES: u64 = W::SEQUENCES;
}

/// Eight rows of one sequence, as main runs it: pages of 16 rows, 128 pages a sequence.
type Woven = Weave<Step<8, 1, 128>>;

/// A step of eight rows: each projection's output.
struct Rows8<const COLS: u64, E>(std::marker::PhantomData<E>);
impl<const COLS: u64, E: scratchy_inference::kernel::Element> Value for Rows8<COLS, E> {
    type Elem = E;
    const ROWS: Extent = Extent::new(8);
    const COLS: Extent = Extent::new(COLS);
}
type Act = <C as Checkpoint>::Elem;

/// The rope table: a row a position, `head_dim` wide, its cosines then its sines.
struct Rotary;
impl Value for Rotary {
    type Elem = Act;
    const ROWS: Extent = Extent::new(C::MAX_POSITION_EMBEDDINGS);
    const COLS: Extent = Extent::new(C::HEAD_DIM);
}

/// Eight rows roped and appended, as main's eight-row tape dispatches it: nine query heads of
/// 64 threads a row, pages of 16 in chunks of 128, and every buffer of the state it writes.
#[test]
fn eight_rows_roped_and_appended() {
    type Q = Rows8<576, Act>;
    type K = Rows8<192, Act>;
    // The positions, the state and the slots are kinds: each takes what it is woven with.
    type Use = RopeAppend<Q, Woven, Rotary, K, Woven, K, Woven, Q, K, D>;
    let key = baked::<Use>();
    assert_eq!(
        (key.library, key.symbol),
        ("rope", "rope_append_bf16_specialized")
    );
    let named = |name, value| Constant {
        name,
        value: Compiled::Uint(value),
    };
    assert_eq!(
        key.constants,
        [
            named("ROPE_HEAD_DIM", 64),
            named("ROPE_NUM_Q_HEADS", 9),
            named("ROPE_NUM_KV_HEADS", 3),
            named("ROPE_ROT_DIM", 64),
            named("ROPE_BLOCK_SIZE", 16),
            named("ROPE_BLOCKS_PER_CHUNK", 128),
            named("ROPE_PAIR_OFF", 32),
            named("ROPE_ROPE_ON_READ", 1),
            named("ROPE_KV_INT8", 1),
        ]
    );
    assert_eq!(
        <Use as Kernel>::GRID,
        Grid {
            instances: [8, 9, 1],
            lanes: [64, 1, 1]
        }
    );
    // A head of 64 is one the int8 store codes.
    const { assert!(<Use as Kernel>::REQUIRES) };
    // The positions are the second operand and the slots the seventh, each read in its one
    // buffer. The state is the fifth: its staged rows at 6 and 7, then from 16 the keys' codes
    // and scales and the values'.
    let store = |name, index, operand, part, life, store, role| StoreBinding {
        name,
        index,
        operand,
        at: At { part, life, store },
        role,
    };
    assert_eq!(
        <Use as Kernel>::STORES,
        [
            store("positions", 4, 1, 0, Life::Kept, 0, Role::Read),
            store("slot_mapping", 5, 6, 0, Life::Kept, 0, Role::Read),
            store("kv_cache_k", 6, 4, 0, Life::Scratch, 0, Role::Write),
            store("kv_cache_v", 7, 4, 1, Life::Scratch, 0, Role::Write),
            store("kv_codes_k", 16, 4, 0, Life::Kept, 0, Role::Write),
            store("kv_scales_k", 17, 4, 0, Life::Kept, 1, Role::Write),
            store("kv_codes_v", 18, 4, 1, Life::Kept, 0, Role::Write),
            store("kv_scales_v", 19, 4, 1, Life::Kept, 1, Role::Write),
        ]
    );
    // The queries and the keys are rotated where they lie.
    assert_eq!(
        <Use as Kernel>::BINDINGS[..2],
        [
            Binding {
                name: "q_inout",
                index: 0,
                operand: 7,
                role: Role::WriteInPlace { of: 0 }
            },
            Binding {
                name: "k_inout",
                index: 1,
                operand: 8,
                role: Role::WriteInPlace { of: 3 }
            },
        ]
    );
}

/// One row of a projection's output.
struct Row<const COLS: u64>;
impl<const COLS: u64> Value for Row<COLS> {
    type Elem = Act;
    const ROWS: Extent = Extent::new(1);
    const COLS: Extent = Extent::new(COLS);
}

/// One row a sequence, as main's one-row tape dispatches it at 128 pages a sequence, read
/// directly: the coded decode attention with the row's writer folded in, eight splits and the
/// threadgroup that writes, then the combine.
#[test]
fn one_row_is_roped_written_and_attended_in_two_launches() {
    // One row of one sequence.
    type Woven = Weave<Step<1, 1, 128>>;
    // Type parameters: the state, the raw keys, the positions, the rope table, the raw values,
    // the slots, the queries and the blocks; then the output and the partials.
    type Q = Row<576>;
    type K = Row<192>;
    type Attn = AttentionDecodeRopedAttn<Woven, K, Woven, Rotary, K, Woven, Q, Woven>;
    type Partials = AttentionDecodeRopedPartials<Woven, K, Woven, Rotary, K, Woven, Q, Woven>;
    type Use = AttentionDecodeRoped<Woven, K, Woven, Rotary, K, Woven, Q, Woven, Attn, Partials, D>;
    type Then =
        AttentionDecodeRopedThen<Woven, K, Woven, Rotary, K, Woven, Q, Woven, Attn, Partials, D>;
    let key = baked::<Use>();
    assert_eq!(
        (key.library, key.symbol),
        ("attention", "attention_decode_gqa_int8_bf16_specialized")
    );
    let named = |name, value| Constant {
        name,
        value: Compiled::Uint(value),
    };
    assert_eq!(
        key.constants,
        [
            named("ATTN_HEAD_DIM", 64),
            named("ATTN_NUM_Q_HEADS", 9),
            named("ATTN_NUM_KV_HEADS", 3),
            Constant {
                name: "ATTN_SCALE_FC",
                value: Compiled::Float(0.125)
            },
            named("ATTN_BLOCK_SIZE", 16),
            named("ATTN_MAX_BLOCKS_PER_SEQ", 128),
            named("ATTN_BLOCKS_PER_CHUNK", 0),
            Constant {
                name: "ATTN_WINDOW",
                value: Compiled::Int(0)
            },
            named("ATTN_ROT_DIM", 64),
            named("ATTN_PAIR_OFF", 32),
            named("ATTN_ROPE_ON_READ", 1),
            named("ATTN_PAIR_CORESIDENT", 1),
            named("ATTN_KV_INT8", 1),
            named("ATTN_SPLITS_FC", 8),
            named("ATTN_COMBINE_GROUPS_FC", 2),
            named("ATTN_DECODE_HEADS_FC", 3),
            named("ATTN_DECODE_SG", 1),
            named("ATTN_FOLD_ROT_DIM", 64),
            named("ATTN_FOLD_PAIR_OFF", 32),
        ]
    );
    assert_eq!(
        <Use as Kernel>::GRID,
        Grid {
            instances: [1, 3, 9],
            lanes: [64, 1, 1]
        }
    );
    const { assert!(<Use as Kernel>::REQUIRES) };
    // A head's maximum, sum and 64 outputs from each of 8 splits, for 9 heads, as `f32`.
    assert_eq!(<Partials as Value>::COLS, Extent::new(9 * 8 * 66));
    // The values it binds: the query at 1, the rope table at 6 for the keys stored unrotated,
    // the partials at 16, the raw keys and values at 17 and 18, the rope table at 21 for the
    // row's own.
    let places: Vec<(&str, u32)> = (<Use as Kernel>::BINDINGS.iter())
        .map(|bound| (bound.name, bound.index))
        .collect();
    assert_eq!(
        places,
        [
            ("q", 1),
            ("cos_sin", 6),
            ("attn_partials", 16),
            ("fold_k", 17),
            ("fold_v", 18),
            ("fold_cos_sin", 21)
        ]
    );
    // What it binds of the state and of the host's values.
    let places: Vec<(&str, u32, Role)> = (<Use as Kernel>::STORES.iter())
        .map(|bound| (bound.name, bound.index, bound.role))
        .collect();
    assert_eq!(
        places,
        [
            ("seq_used_k", 2, Role::Read),
            ("block_table", 3, Role::Read),
            ("k_cache", 4, Role::Write),
            ("v_cache", 5, Role::Write),
            ("kv_codes_k", 7, Role::Write),
            ("kv_codes_v", 8, Role::Write),
            ("kv_scales_k", 9, Role::Write),
            ("kv_scales_v", 10, Role::Write),
            ("slot_mapping", 13, Role::Read),
            ("positions", 19, Role::Read),
        ]
    );

    // The combine: one threadgroup a query head, which writes the output from the partials.
    let key = baked::<Then>();
    assert_eq!(
        key.symbol,
        "attention_via_cache_v2_combine_bf16_specialized"
    );
    assert_eq!(key.constants.len(), 15);
    assert_eq!(
        <Then as Kernel>::GRID,
        Grid {
            instances: [1, 9, 1],
            lanes: [64, 1, 1]
        }
    );
    let places: Vec<(&str, u32, Role)> = (<Then as Kernel>::BINDINGS.iter())
        .map(|bound| (bound.name, bound.index, bound.role))
        .collect();
    assert_eq!(
        places,
        [
            ("output", 0, Role::Write),
            ("attn_partials", 16, Role::Read)
        ]
    );
}

/// A step of `ROWS` rows: a projection's output.
struct Rows<const ROWS: u64, const COLS: u64>;
impl<const ROWS: u64, const COLS: u64> Value for Rows<ROWS, COLS> {
    type Elem = Act;
    const ROWS: Extent = Extent::new(ROWS);
    const COLS: Extent = Extent::new(COLS);
}

/// The rows attention at a step of `ROWS` rows over `SEQUENCES` sequences. Type parameters:
/// the queries, the positions, the rope table, the keys, the state, the values, the slots and
/// the blocks; then the roped queries and keys, the output and the partials.
type RowsUse<const ROWS: u64, const SEQUENCES: u64> = AttentionDecodeRows<
    Rows<ROWS, 576>,
    Weave<Step<ROWS, SEQUENCES, 128>>,
    Rotary,
    Rows<ROWS, 192>,
    Weave<Step<ROWS, SEQUENCES, 128>>,
    Rows<ROWS, 192>,
    Weave<Step<ROWS, SEQUENCES, 128>>,
    Weave<Step<ROWS, SEQUENCES, 128>>,
    Rows<ROWS, 576>,
    Rows<ROWS, 192>,
    Rows<ROWS, 576>,
    Rows<ROWS, 4752>,
    D,
>;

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
    let named = |name, value| Constant {
        name,
        value: Compiled::Uint(value),
    };

    // The first launch is `rope_append`'s own.
    let key = baked::<Use>();
    assert_eq!(
        (key.library, key.symbol),
        ("rope", "rope_append_bf16_specialized")
    );
    assert_eq!(
        key.constants,
        [
            named("ROPE_HEAD_DIM", 64),
            named("ROPE_NUM_Q_HEADS", 9),
            named("ROPE_NUM_KV_HEADS", 3),
            named("ROPE_ROT_DIM", 64),
            named("ROPE_BLOCK_SIZE", 16),
            named("ROPE_BLOCKS_PER_CHUNK", 128),
            named("ROPE_PAIR_OFF", 32),
            named("ROPE_ROPE_ON_READ", 1),
            named("ROPE_KV_INT8", 1),
        ]
    );
    assert_eq!(
        <Use as Kernel>::GRID,
        Grid {
            instances: [8, 9, 1],
            lanes: [64, 1, 1]
        }
    );
    const { assert!(<Use as Kernel>::REQUIRES) };

    // The second is of another library: it reads the roped queries, the rows the first staged
    // and coded, and each sequence's bounds in the step.
    let key = baked::<Scored>();
    assert_eq!(
        (key.library, key.symbol),
        ("attention", "attention_decode_gqa_int8_bf16_specialized")
    );
    assert_eq!(
        key.constants,
        [
            named("ATTN_HEAD_DIM", 64),
            named("ATTN_NUM_Q_HEADS", 9),
            named("ATTN_NUM_KV_HEADS", 3),
            Constant {
                name: "ATTN_SCALE_FC",
                value: Compiled::Float(0.125)
            },
            named("ATTN_BLOCK_SIZE", 16),
            named("ATTN_MAX_BLOCKS_PER_SEQ", 128),
            named("ATTN_BLOCKS_PER_CHUNK", 0),
            Constant {
                name: "ATTN_WINDOW",
                value: Compiled::Int(0)
            },
            named("ATTN_ROT_DIM", 64),
            named("ATTN_PAIR_OFF", 32),
            named("ATTN_ROPE_ON_READ", 1),
            named("ATTN_PAIR_CORESIDENT", 1),
            named("ATTN_ROW_QUERIES", 1),
            named("ATTN_KV_INT8", 1),
            named("ATTN_SPLITS_FC", 8),
            named("ATTN_COMBINE_GROUPS_FC", 2),
            named("ATTN_DECODE_HEADS_FC", 3),
            named("ATTN_DECODE_SG", 1),
        ]
    );
    assert_eq!(
        <Scored as Kernel>::GRID,
        Grid {
            instances: [8, 3, 8],
            lanes: [64, 1, 1]
        }
    );
    // The roped queries are the ninth type parameter, in the buffer the first launch wrote.
    let places: Vec<(&str, u32, usize, Role)> = (<Scored as Kernel>::BINDINGS.iter())
        .map(|bound| (bound.name, bound.index, bound.operand, bound.role))
        .collect();
    assert_eq!(
        places,
        [
            ("q", 1, 8, Role::Read),
            ("cos_sin", 6, 2, Role::Read),
            ("attn_partials", 16, 11, Role::Write),
        ]
    );
    let places: Vec<(&str, u32, Role)> = (<Scored as Kernel>::STORES.iter())
        .map(|bound| (bound.name, bound.index, bound.role))
        .collect();
    assert_eq!(
        places,
        [
            ("seq_used_k", 2, Role::Read),
            ("block_table", 3, Role::Read),
            ("k_cache", 4, Role::Read),
            ("v_cache", 5, Role::Read),
            ("kv_codes_k", 7, Role::Read),
            ("kv_codes_v", 8, Role::Read),
            ("kv_scales_k", 9, Role::Read),
            ("kv_scales_v", 10, Role::Read),
            ("slot_mapping", 13, Role::Read),
            ("cu_seqlens_q", 23, Role::Read),
        ]
    );

    // The third combines.
    let key = baked::<Combined>();
    assert_eq!(
        (key.library, key.symbol),
        (
            "attention",
            "attention_via_cache_v2_combine_bf16_specialized"
        )
    );
    assert_eq!(key.constants.len(), 16);
    assert_eq!(
        <Combined as Kernel>::GRID,
        Grid {
            instances: [8, 9, 1],
            lanes: [64, 1, 1]
        }
    );
    assert_eq!(<Partials as Value>::ROWS, Extent::new(8));
    assert_eq!(<Partials as Value>::COLS, Extent::new(9 * 8 * 66));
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
    Weave<Step<ROWS, SEQUENCES, 128>>,
    Rotary,
    Rows<ROWS, 192>,
    Weave<Step<ROWS, SEQUENCES, 128>>,
    Rows<ROWS, 192>,
    Weave<Step<ROWS, SEQUENCES, 128>>,
    Weave<Step<ROWS, SEQUENCES, 128>>,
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
/// pages the sequence holds; here they are the pages a sequence may hold.
#[test]
fn a_chunk_of_one_sequence_is_attended_in_five_launches() {
    type W = Weave<Step<512, 1, 128>>;
    type Q = Rows<512, 576>;
    type K = Rows<512, 192>;
    type Roped = AttentionPrefillNaxRoped<Q, W, Rotary, K, W, K, W, W>;
    type StagedKeys = AttentionPrefillNaxThen<Q, W, Rotary, K, W, K, W, W, Q, K, Q, Roped, D>;
    type StagedValues = AttentionPrefillNaxThen3<Q, W, Rotary, K, W, K, W, W, Q, K, Q, Roped, D>;
    type RopedOnce = AttentionPrefillNaxThen4<Q, W, Rotary, K, W, K, W, W, Q, K, Q, Roped, D>;
    type Attended = AttentionPrefillNaxThen5<Q, W, Rotary, K, W, K, W, W, Q, K, Q, Roped, D>;
    let named = |name, value| Constant {
        name,
        value: Compiled::Uint(value),
    };
    let scale = Constant {
        name: "NAXP_SCALE",
        value: Compiled::Float(0.125),
    };
    let window = |name| Constant {
        name,
        value: Compiled::Int(0),
    };
    let stores = |bound: &'static [StoreBinding]| -> Vec<(&str, u32, Role)> {
        (bound.iter())
            .map(|bound| (bound.name, bound.index, bound.role))
            .collect()
    };
    let values = |bound: &'static [Binding]| -> Vec<(&str, u32, usize, Role)> {
        (bound.iter())
            .map(|bound| (bound.name, bound.index, bound.operand, bound.role))
            .collect()
    };

    let first = baked::<PrefillUse<512, 1, 17>>();
    assert_eq!(
        (first.library, first.symbol),
        ("rope", "rope_append_bf16_specialized")
    );
    assert_eq!(
        <PrefillUse<512, 1, 17> as Kernel>::GRID.instances,
        [512, 9, 1]
    );

    // The keys' staging, then the values': a threadgroup a page, a KV head and a sequence.
    let staged = [
        named("ATTN_HEAD_DIM", 64),
        named("ATTN_NUM_KV_HEADS", 3),
        named("ATTN_BLOCK_SIZE", 16),
        named("ATTN_MAX_BLOCKS_PER_SEQ", 128),
        named("ATTN_BLOCKS_PER_CHUNK", 128),
        window("ATTN_WINDOW"),
        named("ATTN_KV_INT8", 1),
    ];
    let key = baked::<StagedKeys>();
    assert_eq!((key.library, key.symbol), ("attention", "kv_stage_bf16"));
    assert_eq!(key.constants, staged);
    assert_eq!(baked::<StagedValues>().constants, staged);
    assert_eq!(
        <StagedKeys as Kernel>::GRID,
        Grid {
            instances: [128, 3, 1],
            lanes: [512, 1, 1]
        }
    );
    assert_eq!(
        stores(<StagedKeys as Kernel>::STORES),
        [
            ("cache", 0, Role::Write),
            ("block_table", 1, Role::Read),
            ("seq_used_k", 2, Role::Read),
            ("cu_seqlens_q", 3, Role::Read),
            ("slot_mapping", 4, Role::Read),
            ("codes", 5, Role::Read),
            ("scales", 6, Role::Read),
        ]
    );
    // The two differ in the part they stage.
    let part = |bound: &'static [StoreBinding]| bound[0].at.part;
    assert_eq!(
        (
            part(<StagedKeys as Kernel>::STORES),
            part(<StagedValues as Kernel>::STORES)
        ),
        (0, 1)
    );

    // The keys roped once: 3 KV heads of a page's 16 rows of 32 pairs are 24 threadgroups of
    // 64, a page.
    let roped = [
        named("NAXP_HEAD_DIM", 64),
        named("NAXP_NUM_Q_HEADS", 9),
        named("NAXP_NUM_KV_HEADS", 3),
        scale,
        named("NAXP_BLOCK_SIZE", 16),
        named("NAXP_MAX_BLOCKS_PER_SEQ", 128),
        named("NAXP_BLOCKS_PER_CHUNK", 128),
        window("NAXP_WINDOW"),
        named("NAXP_ROT_DIM", 64),
        named("NAXP_PAIR_OFF", 32),
        named("NAXP_ROPE_ON_READ", 1),
    ];
    let key = baked::<RopedOnce>();
    assert_eq!(
        (key.library, key.symbol),
        ("attention_steel_nax_paged", "rope_once_nax_bf16")
    );
    assert_eq!(key.constants, roped);
    assert_eq!(
        <RopedOnce as Kernel>::GRID,
        Grid {
            instances: [24, 128, 1],
            lanes: [64, 1, 1]
        }
    );
    // The scratch is the twelfth type parameter: every row of every page of every KV head.
    assert_eq!(
        values(<RopedOnce as Kernel>::BINDINGS),
        [
            ("k_scratch", 0, 11, Role::Write),
            ("cos_sin", 4, 2, Role::Read)
        ]
    );
    assert_eq!(<Roped as Value>::ROWS, Extent::new(128 * 3 * 16));
    assert_eq!(<Roped as Value>::COLS, Extent::new(64));

    // The attention: the roping's constants and the tile, 8 tiles of 64 rows a query head.
    let key = baked::<Attended>();
    assert_eq!(
        (key.library, key.symbol),
        ("attention_steel_nax_paged", "attention_nax_paged_bf16")
    );
    assert_eq!(key.constants[..11], roped);
    assert_eq!(
        key.constants[11..],
        [
            named("NAXP_TILE_BQ", 64),
            named("NAXP_TILE_BK", 32),
            named("NAXP_TILE_WM", 4),
            named("NAXP_TILE_WN", 1),
        ]
    );
    assert_eq!(
        <Attended as Kernel>::GRID,
        Grid {
            instances: [8, 9, 1],
            lanes: [128, 1, 1]
        }
    );
    assert_eq!(
        values(<Attended as Kernel>::BINDINGS),
        [
            ("O", 0, 10, Role::Write),
            ("Q", 1, 8, Role::Read),
            ("k_scratch", 7, 11, Role::Read),
        ]
    );
    assert_eq!(
        stores(<Attended as Kernel>::STORES),
        [
            ("cu_seqlens_q", 2, Role::Read),
            ("seq_used_k", 3, Role::Read),
            ("block_table", 4, Role::Read),
            ("k_cache", 5, Role::Read),
            ("v_cache", 6, Role::Read),
            ("span_ids", 8, Role::Read),
        ]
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

/// The same chunk on a chip without the matrix unit, as main's tape for an M1 dispatches a
/// 64-row chunk: the roping and the attention in the simdgroup body built at a head of 64, two
/// tiles of 32 rows a query head.
#[test]
fn a_chunk_is_attended_in_simdgroup_tiles_without_the_matrix_unit() {
    type M1 = AppleGpu<13, false>;
    type W = Weave<Step<64, 1, 128>>;
    type Q = Rows<64, 576>;
    type K = Rows<64, 192>;
    type Roped = Rows<6144, 64>;
    type Use = AttentionPrefillSteel<Q, W, Rotary, K, W, K, W, W, Q, K, Q, Roped, M1>;
    type RopedOnce = AttentionPrefillSteelThen4<Q, W, Rotary, K, W, K, W, W, Q, K, Q, Roped, M1>;
    type Attended = AttentionPrefillSteelThen5<Q, W, Rotary, K, W, K, W, W, Q, K, Q, Roped, M1>;
    const { assert!(<Use as Kernel>::REQUIRES) };
    let key = baked::<RopedOnce>();
    assert_eq!(
        (key.library, key.symbol),
        ("attention_steel_paged", "rope_once_steel_bf16_bd64_bs16")
    );
    let key = baked::<Attended>();
    assert_eq!(
        (key.library, key.symbol),
        (
            "attention_steel_paged",
            "attention_steel_paged_bf16_bq32_bk16_bd64_wm4_wn1_bs16"
        )
    );
    let names: Vec<&str> = key.constants.iter().map(|c| c.name).collect();
    assert_eq!(
        names,
        [
            "ATTN_PAGED_HEAD_DIM",
            "ATTN_PAGED_NUM_Q_HEADS",
            "ATTN_PAGED_NUM_KV_HEADS",
            "ATTN_PAGED_SCALE",
            "ATTN_PAGED_BLOCK_SIZE",
            "ATTN_PAGED_MAX_BLOCKS_PER_SEQ",
            "ATTN_PAGED_BLOCKS_PER_CHUNK",
            "ATTN_PAGED_WINDOW",
            "ATTN_PAGED_ROT_DIM",
            "ATTN_PAGED_PAIR_OFF",
            "ATTN_PAGED_ROPE_ON_READ",
            "ATTN_PAGED_DEBUG_MODE",
        ]
    );
    assert_eq!(
        <Attended as Kernel>::GRID,
        Grid {
            instances: [2, 9, 1],
            lanes: [128, 1, 1]
        }
    );
}

/// A chunk of one sequence is the matrix unit's kernel's or the simdgroup kernel's, by the
/// chip, never both.
const _: () = {
    type Steel<const GEN: u32> = AttentionPrefillSteel<
        Rows<512, 576>,
        Weave<Step<512, 1, 128>>,
        Rotary,
        Rows<512, 192>,
        Weave<Step<512, 1, 128>>,
        Rows<512, 192>,
        Weave<Step<512, 1, 128>>,
        Weave<Step<512, 1, 128>>,
        Rows<512, 576>,
        Rows<512, 192>,
        Rows<512, 576>,
        Rows<6144, 64>,
        AppleGpu<GEN, false>,
    >;
    assert!(<Steel<16> as Kernel>::REQUIRES && !<PrefillUse<512, 1, 16> as Kernel>::REQUIRES);
    assert!(!<Steel<17> as Kernel>::REQUIRES && <PrefillUse<512, 1, 17> as Kernel>::REQUIRES);
};

/// A step's logits: a row a token, `vocab_size` wide.
struct Logits<const ROWS: u64>;
impl<const ROWS: u64> Value for Logits<ROWS> {
    type Elem = Act;
    const ROWS: Extent = Extent::new(ROWS);
    const COLS: Extent = Extent::new(C::VOCAB_SIZE);
}

/// A step of one row a sequence samples every row: the greedy sample is `argmax` alone, a
/// group of 1024 threads a row, as main encodes it after the forward.
#[test]
fn a_step_that_samples_every_row_is_one_argmax() {
    type Sampled = Weave<Step<1, 1, 128>>;
    type Tokens = ArgmaxTokens<Logits<1>, Sampled>;
    type Use = Argmax<Logits<1>, Sampled, Tokens, D>;
    let key = baked::<Use>();
    assert_eq!((key.library, key.symbol), ("argmax", "argmax_bf16"));
    assert_eq!(
        key.constants,
        [Constant {
            name: "ARGMAX_VOCAB",
            value: Compiled::Uint(49152)
        }]
    );
    assert_eq!(
        <Use as Kernel>::GRID,
        Grid {
            instances: [1, 1, 1],
            lanes: [1024, 1, 1]
        }
    );
    // A token a sequence, each a `u32`.
    assert_eq!(scratchy_inference::kernel::bytes::<Tokens>(), Bytes::new(4));
    const {
        assert!(<Use as Kernel>::REQUIRES);
        // Four sequences of a row each sample every row too; eight rows of one do not.
        type Four = Weave<Step<4, 4, 128>>;
        type FourTokens = ArgmaxTokens<Logits<4>, Four>;
        assert!(<Argmax<Logits<4>, Four, FourTokens, D> as Kernel>::REQUIRES);
        assert!(
            !<ArgmaxSampledRows<Logits<4>, Four, FourTokens, Logits<4>, D> as Kernel>::REQUIRES
        );
        type EightTokens = ArgmaxTokens<Logits<8>, Woven>;
        assert!(!<Argmax<Logits<8>, Woven, EightTokens, D> as Kernel>::REQUIRES);
    };

    let mut launched = Launched::default();
    argmax::<Lies<26_304, Logits<1>>, Sampled, Lies<0, Tokens>, D, _>(
        &mut launched,
        ((), Layer::new(0)),
    );
    let (rows, count) = (
        <scratchy_target_metal_kernels::state::SamplingRows<Sampled> as Stored>::AT,
        <scratchy_target_metal_kernels::state::SamplingCount<Sampled> as Stored>::AT,
    );
    assert_ne!(rows, count);
    assert_eq!(
        launched.launches,
        [(
            "argmax_bf16",
            vec![
                (0, Bound::Value(26_304)),
                (1, Bound::Value(0)),
                (2, Bound::Store(count, 0))
            ]
        )]
    );
}

/// A step with rows it does not sample, as main's eight-row tape ends: the sampled rows'
/// logits are swapped to the front, a thread a column in groups of 256, and `argmax` then
/// reads them there.
#[test]
fn a_step_with_unsampled_rows_gathers_the_sampled_first() {
    type Gathered = ArgmaxSampledRowsGathered<Logits<8>, Woven>;
    type Tokens = ArgmaxSampledRowsTokens<Logits<8>, Woven>;
    type Use = ArgmaxSampledRows<Logits<8>, Woven, Tokens, Gathered, D>;
    let key = baked::<Use>();
    assert_eq!(
        (key.library, key.symbol),
        ("sample_rows", "gather_sampled_rows_bf16_specialized")
    );
    assert_eq!(
        key.constants,
        [Constant {
            name: "GATHER_ROW_STRIDE",
            value: Compiled::Uint(49152)
        }]
    );
    assert_eq!(
        <Use as Kernel>::GRID,
        Grid {
            instances: [192, 1, 1],
            lanes: [256, 1, 1]
        }
    );
    type Then = ArgmaxSampledRowsThen<Logits<8>, Woven, Tokens, Gathered, D>;
    let then = baked::<Then>();
    assert_eq!((then.library, then.symbol), ("argmax", "argmax_bf16"));
    assert_eq!(
        then.constants,
        baked::<Argmax<Logits<1>, Weave<Step<1, 1, 128>>, Tokens, D>>().constants
    );
    // One sequence: one row is sampled, and one group scans it.
    assert_eq!(<Then as Kernel>::GRID.instances, [1, 1, 1]);
    assert_eq!(scratchy_inference::kernel::bytes::<Tokens>(), Bytes::new(4));
    const { assert!(<Use as Kernel>::REQUIRES) };

    // The logits lie 26,304 bytes in: the gather writes them there, and `argmax` reads them
    // there.
    type At<V> = Lies<26_304, V>;
    let mut launched = Launched::default();
    argmax_sampled_rows::<At<Logits<8>>, Woven, Lies<0, Tokens>, At<Gathered>, D, _>(
        &mut launched,
        ((), Layer::new(0)),
    );
    let (rows, count) = (
        <scratchy_target_metal_kernels::state::SamplingRows<Woven> as Stored>::AT,
        <scratchy_target_metal_kernels::state::SamplingCount<Woven> as Stored>::AT,
    );
    assert_eq!(
        launched.launches,
        [
            (
                "gather_sampled_rows_bf16_specialized",
                vec![
                    (0, Bound::Value(26_304)),
                    (1, Bound::Store(rows, 0)),
                    (2, Bound::Store(count, 0))
                ]
            ),
            (
                "argmax_bf16",
                vec![
                    (0, Bound::Value(26_304)),
                    (1, Bound::Value(0)),
                    (2, Bound::Store(count, 0))
                ]
            )
        ]
    );
}
