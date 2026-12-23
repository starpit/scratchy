// SPDX-License-Identifier: Apache-2.0
//! `forward!` over `llama.py` at smollm2-135m: the kernels the generated forward launches, in
//! order, against the tapes main bakes for the same steps (main at `10100a03ac`, an M5).
//!
//! Where a launch differs from main's command, the test says so where it expects it:
//! - on a step of up to five rows, layer 0's first add and norm run as a row program like the
//!   other 59, where main's fold leaves that one pair to the fused kernel; and the last
//!   program stores its sum, which main's leaves out.

use scratchy_models::llama::Smollm2_135m;
use scratchy_quantizations::Dense;
use scratchy_target_metal_kernels::{AppleGpu, Step};
use scratchy_target_metal_models::llama::Region;

type C = Smollm2_135m;

/// What the inference weaves its kinds with at smollm2-135m and a point of the workload.
type Weave<W> = scratchy_target_metal_models::chat::Woven<C, W>;

/// The forward's region at a step of `TOKENS` rows of one sequence of 128 pages.
type At<const TOKENS: u64, const GEN: u32> =
    Region<C, Dense, Weave<Step<TOKENS, 1, 128>>, AppleGpu<GEN, false>>;

/// The symbols of the launches that run at a step, in the forward's order: the first layer's
/// head, a layer's rest with the next one's head, and the last layer's rest.
fn launched<const TOKENS: u64, const GEN: u32>() -> Vec<&'static str> {
    (At::<TOKENS, GEN>::LAUNCHES.iter())
        .filter(|(runs, _)| *runs)
        .map(|(_, key)| key.symbol)
        .collect()
}

/// The embedding and layer 0's norm, then `layer` twice (a layer and the last), then the head.
fn expect(all: &[&str], layer: &[&str], head: &str) {
    assert_eq!(all.len(), 2 + 2 * layer.len() + 1, "{all:?}");
    assert_eq!(all[0], "embed_bf16_specialized");
    assert_eq!(all[1], "rmsnorm_bf16_s_f16_specialized");
    for (at, launches) in all[2..all.len() - 1].chunks(layer.len()).enumerate() {
        assert_eq!(launches, layer, "block {at}");
    }
    assert_eq!(all[all.len() - 1], head);
}

/// One token: main's decode commands. A layer is ten: three projections, the attention over
/// the coded cache and its combine, the output projection, the add and norm as a row program,
/// the gated MLP as one kernel, its output projection, and the add with the next layer's norm
/// (the last layer's with the final norm).
#[test]
fn one_token_launches_mains_decode_tape() {
    let layer = [
        "gemv_bf16_specialized",
        "gemv_bf16_specialized",
        "gemv_bf16_specialized",
        "attention_decode_gqa_int8_bf16_specialized",
        "attention_via_cache_v2_combine_bf16_specialized",
        "gemv_bf16_specialized",
        "row_program_bf16_s_f16",
        "fused_gate_up_silu_mul_decode_bf16_specialized",
        "gemv_bf16_specialized",
        "row_program_bf16_s_f16",
    ];
    expect(&launched::<1, 17>(), &layer, "gemv_bf16_specialized");
}

/// Eight rows: main's commands. The rows are roped and appended by a launch of their own and
/// the adds and norms are the fused kernel.
#[test]
fn eight_rows_launch_mains_tape() {
    let layer = [
        "gemv_bf16_specialized",
        "gemv_bf16_specialized",
        "gemv_bf16_specialized",
        "rope_append_bf16_specialized",
        "attention_decode_gqa_int8_bf16_specialized",
        "attention_via_cache_v2_combine_bf16_specialized",
        "gemv_bf16_specialized",
        "fused_add_rmsnorm_bf16_s_f16_specialized",
        "fused_gate_up_silu_mul_gemm_steel_bf16_specialized",
        "gemv_bf16_specialized",
        "fused_add_rmsnorm_bf16_s_f16_specialized",
    ];
    expect(&launched::<8, 17>(), &layer, "gemv_bf16_specialized");
}

/// A chunk of 512 rows of one sequence on a chip with the matrix unit: the commands of main's
/// tape that run on such a step. The keys and values are staged, the keys roped once, and the
/// attention runs on the matrix unit.
#[test]
fn a_chunk_launches_mains_prefill_tape() {
    let layer = [
        "gemm_nax_bf16_dense",
        "gemm_bf16_blocked",
        "gemm_bf16_blocked",
        "rope_append_bf16_specialized",
        "kv_stage_bf16",
        "kv_stage_bf16",
        "rope_once_nax_bf16",
        "attention_nax_paged_bf16",
        "gemm_nax_bf16_dense",
        "fused_add_rmsnorm_bf16_s_f16_specialized",
        "fused_gate_up_silu_mul_gemm_steel_bf16_specialized",
        "gemm_nax_bf16_dense",
        "fused_add_rmsnorm_bf16_s_f16_specialized",
    ];
    expect(&launched::<512, 17>(), &layer, "gemm_nax_bf16_dense");
}

/// The rotary table is a weight no tensor of the checkpoint is: a row a position the
/// checkpoint may hold, a head wide, at the checkpoint's element, in the weights' one buffer.
/// The loader fills it, and no step launches anything for it.
#[test]
fn the_rotary_table_is_a_weight_the_loader_fills() {
    use scratchy_target_metal_kernels::launch::Bytes;
    use scratchy_target_metal_kernels::{Cols, Elem, Layered, Rows, Value};
    use scratchy_target_metal_models::llama::{Rotary, Weights};
    type Table = Rotary<C, Dense>;
    type Held = Weights<C, Dense, AppleGpu<17, false>>;
    assert_eq!(
        (<Table as Value>::ROWS, <Table as Value>::COLS),
        (Rows::new(8192), Cols::new(64))
    );
    assert_eq!(
        <<Table as Value>::Elem as Elem>::IS,
        <half::bf16 as Elem>::IS
    );
    // It lies in the weights' buffer, a table of 8192 rows of 64 two-byte lanes.
    let (bytes, layers, after, same) = Held::TENSORS[Table::TENSOR];
    assert_eq!((bytes, layers), (8192 * 64 * 2, 1));
    assert_eq!((after, same), (Table::TENSOR, Table::TENSOR));
    let at = <Table as Layered<Held>>::AT;
    assert_eq!(at, Bytes::new(Held::LAID.0[Table::TENSOR].0));
    assert!(Held::LAID.0[Table::TENSOR].0 + bytes <= Held::LAID.1);
    for tokens in [launched::<1, 17>(), launched::<8, 17>()] {
        assert!(tokens.iter().all(|symbol| !symbol.contains("rope_table")));
    }
}

/// The forward and its weights' loader, each as the one function it is at smollm2-135m: every
/// const of the instantiation is evaluated where it is named.
#[test]
fn the_forward_and_its_loader_are_functions_of_the_instantiation() {
    use scratchy_target_metal_models::llama::{Weights, llama};
    type D = AppleGpu<17, false>;
    let forward = llama::<C, Dense, Weave<Step<1, 1, 128>>, D> as fn(_, _, _, _, _);
    let load = Weights::<C, Dense, D>::load as fn(_, _) -> _;
    std::hint::black_box((forward, load));
}

/// llama-3.2-1b's config scales its rope, so the table that stretches the long waves claims
/// its `rope_table` and the plain one does not: the forward, its region and its loader are
/// each a function of the instantiation, and the table is its 131072 positions of a head of 64.
#[test]
fn a_checkpoint_that_scales_its_rope_has_its_table_from_the_kernel_that_claims_it() {
    use scratchy_models::llama::Llama3_2_1b;
    use scratchy_target_metal_kernels::{Cols, Rows, Value};
    use scratchy_target_metal_models::chat::Woven;
    use scratchy_target_metal_models::llama::{Rotary, Weights, llama};
    type D = AppleGpu<17, false>;
    type Table = Rotary<Llama3_2_1b, Dense>;
    assert_eq!(
        (<Table as Value>::ROWS, <Table as Value>::COLS),
        (Rows::new(131072), Cols::new(64))
    );
    let forward =
        llama::<Llama3_2_1b, Dense, Woven<Llama3_2_1b, Step<1, 1, 128>>, D> as fn(_, _, _, _, _);
    let load = Weights::<Llama3_2_1b, Dense, D>::load as fn(_, _) -> _;
    std::hint::black_box((forward, load));
    let launches = Region::<Llama3_2_1b, Dense, Woven<Llama3_2_1b, Step<1, 1, 128>>, D>::LAUNCHES;
    assert!(
        launches
            .iter()
            .all(|(_, key)| !key.symbol.contains("rope_table"))
    );
}

/// llama-3.2-1b under MLX affine at 4 bits in groups of 64, the storage of
/// `mlx-community/Llama-3.2-1B-Instruct-4bit`, at one token.
///
/// Each launch is one main's tape has for that checkpoint at one token (main at `10100a03ac`,
/// an M5), in main's order and with main's constants: its matvecs compute the norm of what
/// they read (`QMV_NORM_EPS`) and add into the residual stream (`QMV_RESIDUAL`), so no kernel
/// writes a norm and none only adds. Two things differ. Main sets `AFFINE_CODES_OFFSET8`, for
/// codes it rewrites when it loads them: the codes here lie as the checkpoint stores them. And
/// main launches `mm_embed_splice_bf16` after the embedding, which nothing here claims.
mod affine {
    use scratchy_models::llama::Llama3_2_1b;
    use scratchy_quantizations::MlxAffineB4G64;
    use scratchy_target_metal_kernels::{AppleGpu, Key, Step};
    use scratchy_target_metal_models::llama::Region;

    type C = Llama3_2_1b;
    type Weave = scratchy_target_metal_models::chat::Woven<C, Step<1, 1, 128>>;
    type At = Region<C, MlxAffineB4G64, Weave, AppleGpu<17, false>>;

    fn launched() -> Vec<Key> {
        (At::LAUNCHES.iter())
            .filter(|(runs, _)| *runs)
            .map(|(_, key)| *key)
            .collect()
    }

    const MATVEC: &str = "affine_qmv_fast_bf16_s_f16_gs_64_b_4_batch_0";
    const GATED: &str = "affine_qmv_gated_fast_bf16_s_f16_gs_64_b_4";
    /// A layer's projections and its attention, then its two halves' ends.
    const ATTENTION: [&str; 5] = [
        MATVEC,
        MATVEC,
        MATVEC,
        "attention_decode_gqa_int8_bf16_specialized",
        "attention_via_cache_v2_combine_bf16_specialized",
    ];
    const ENDS: [&str; 3] = [MATVEC, GATED, MATVEC];

    /// Eight launches a layer, as main's: the first layer's attention before the loop, each
    /// iteration a layer's ends and the next one's attention, then the last layer's ends and
    /// the head.
    #[test]
    fn one_token_launches_mains_kernels() {
        let all: Vec<&str> = launched().iter().map(|key| key.symbol).collect();
        let step = [
            &["affine_embed_bf16_s_f16_gs_64_b_4"][..],
            &ATTENTION,
            &ENDS,
            &ATTENTION,
            &ENDS,
            &[MATVEC],
        ]
        .concat();
        assert_eq!(all, step);
    }

    /// What a matvec is built from, past its symbol: its dimensions, the norm it computes, and
    /// whether it adds into what it writes.
    type Ends = (
        &'static [(&'static str, i64)],
        &'static [(&'static str, f64)],
        &'static [(&'static str, bool)],
    );

    fn ends(key: &Key) -> Ends {
        assert_eq!(
            (key.library, key.uints, key.ulongs),
            ("quantized_qmv", &[][..], &[][..])
        );
        (key.ints, key.floats, key.bools)
    }

    const NORMED: &[(&str, f64)] = &[("QMV_NORM_EPS", 1e-5), ("QMV_NORM_W_OFFSET", 0.0)];
    const ADDED: &[(&str, bool)] = &[("QMV_RESIDUAL", true)];

    /// Each kernel's constants are main's for the same weight: the table's width; a
    /// projection's inputs and outputs, with the norm's epsilon where it reads the residual
    /// stream and the add where it writes it; and the head's vocabulary.
    #[test]
    fn the_kernels_take_mains_constants() {
        let all = launched();
        assert_eq!(all[0].library, "quantized_dequantize");
        assert_eq!(all[0].uints, [("AFFINE_EMBED_HIDDEN_SIZE", 2048)]);
        let q: Ends = (
            &[("IN_VEC_SIZE", 2048), ("OUT_VEC_SIZE", 2048)],
            NORMED,
            &[],
        );
        let k: Ends = (&[("IN_VEC_SIZE", 2048), ("OUT_VEC_SIZE", 512)], NORMED, &[]);
        let o: Ends = (&[("IN_VEC_SIZE", 2048), ("OUT_VEC_SIZE", 2048)], &[], ADDED);
        let gated: Ends = (
            &[
                ("IN_VEC_SIZE", 2048),
                ("OUT_VEC_SIZE", 8192),
                ("GATED_ACT", 0),
            ],
            NORMED,
            &[],
        );
        let down: Ends = (&[("IN_VEC_SIZE", 8192), ("OUT_VEC_SIZE", 2048)], &[], ADDED);
        let head: Ends = (
            &[("IN_VEC_SIZE", 2048), ("OUT_VEC_SIZE", 128_256)],
            NORMED,
            &[],
        );
        // The first layer's projections, then an iteration: a layer's ends and the next
        // layer's projections.
        assert_eq!([1, 2, 3].map(|at| ends(&all[at])), [q, k, k]);
        assert_eq!([6, 7, 8].map(|at| ends(&all[at])), [o, gated, down]);
        assert_eq!([9, 10, 11].map(|at| ends(&all[at])), [q, k, k]);
        assert_eq!([14, 15, 16].map(|at| ends(&all[at])), [o, gated, down]);
        assert_eq!(ends(&all[17]), head);
    }

    /// The same forward at the same checkpoint stored dense runs the kernels that read a norm
    /// a kernel wrote: which claims cover it is the instantiation's.
    #[test]
    fn the_cover_is_the_instantiations() {
        type Dense = Region<C, scratchy_quantizations::Dense, Weave, AppleGpu<17, false>>;
        let dense: Vec<&str> = (Dense::LAUNCHES.iter())
            .filter(|(runs, _)| *runs)
            .map(|(_, key)| key.symbol)
            .collect();
        assert_eq!(dense.len(), 23);
        assert_eq!(
            dense
                .iter()
                .filter(|symbol| **symbol == "row_program_bf16_s_f16")
                .count(),
            4
        );
        assert!(dense.iter().all(|symbol| !symbol.starts_with("affine_")));
        // The loop is cut after its first norm where a kernel adds and norms at once, and not
        // cut where the norm is computed by the kernels that read it.
        assert_eq!((Dense::CUT, At::CUT), (1, 0));
    }
}
