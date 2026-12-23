// SPDX-License-Identifier: Apache-2.0
//! `forward!` over `llama.py` at smollm2-135m: the kernels the generated forward launches, in
//! order, against the tapes main bakes for the same steps (main at `10100a03ac`, an M5).
//!
//! Where a launch differs from main's command, the test says so where it expects it:
//! - on a step of up to five rows, the last row program stores its sum, which main's leaves
//!   out.

use scratchy_models::llama::Smollm2_135m;
use scratchy_quantizations::Dense;
use scratchy_target_metal_inferences::llama::Region;
use scratchy_target_metal_kernels::{AppleGpu, Step};

type C = Smollm2_135m;

/// What the inference weaves its kinds with at smollm2-135m and a point of the workload.
type Weave<W> = scratchy_target_metal_inferences::chat::Woven<C, W>;

/// The forward's region at a step of `TOKENS` rows of one sequence of 128 pages.
type At<const TOKENS: u64, const GEN: u32> =
    Region<C, Dense, Weave<Step<TOKENS, TOKENS, 1, 128, 2048, 0, 0>>, AppleGpu<GEN, false>>;

/// The symbols of the launches that run at a step, in the forward's order: the first layer's
/// head, the first layer's rest with the second one's head, a later layer's rest with the next
/// one's head, and the last layer's rest.
fn launched<const TOKENS: u64, const GEN: u32>() -> Vec<&'static str> {
    (At::<TOKENS, GEN>::LAUNCHES.iter())
        .filter(|(runs, _)| *runs)
        .map(|(_, key)| key.symbol)
        .collect()
}

/// The embedding and layer 0's norm, then the first layer as `first`, then `layer` twice (a
/// later layer and the last), then the head.
fn expect(all: &[&str], first: &[&str], layer: &[&str], head: &str) {
    assert_eq!(all.len(), 2 + 3 * layer.len() + 1, "{all:?}");
    assert_eq!(all[0], "embed_bf16_specialized");
    assert_eq!(all[1], "rmsnorm_bf16_s_f16_specialized");
    let blocks = all[2..all.len() - 1].chunks(layer.len());
    for (at, (launches, expected)) in blocks.zip([first, layer, layer]).enumerate() {
        assert_eq!(launches, expected, "block {at}");
    }
    assert_eq!(all[all.len() - 1], head);
}

/// One token: main's decode commands. A layer is ten: three projections, the attention over
/// the coded cache and its combine, the output projection, the add and norm as a row program,
/// the gated MLP as one kernel, its output projection, and the add with the next layer's norm
/// (the last layer's with the final norm). The first layer's first add reads the embedded row,
/// which no row program reads: it and its norm are the fused kernel, as on main.
#[test]
fn one_token_launches_mains_decode_tape() {
    let later = [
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
    let mut first = later;
    first[6] = "fused_add_rmsnorm_bf16_s_f16_specialized";
    expect(
        &launched::<1, 17>(),
        &first,
        &later,
        "gemv_bf16_specialized",
    );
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
    expect(
        &launched::<8, 17>(),
        &layer,
        &layer,
        "gemv_bf16_specialized",
    );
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
    expect(
        &launched::<512, 17>(),
        &layer,
        &layer,
        "gemm_nax_bf16_dense",
    );
}

/// The rotary table is a weight no tensor of the checkpoint is: a row a position the
/// checkpoint may hold, a head wide, at the checkpoint's element, in the weights' one buffer.
/// The loader fills it, and no step launches anything for it.
#[test]
fn the_rotary_table_is_a_weight_the_loader_fills() {
    use scratchy_target_metal_inferences::llama::{Rotary, Weights};
    use scratchy_target_metal_kernels::launch::Bytes;
    use scratchy_target_metal_kernels::{Cols, Elem, Layered, Rows, Value};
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
    use scratchy_target_metal_inferences::llama::{Weights, llama};
    use scratchy_target_metal_kernels::launch::Buffer;
    type D = AppleGpu<17, false>;
    let forward =
        llama::<C, Dense, Weave<Step<1, 1, 1, 128, 2048, 0, 0>>, D, Buffer<_>> as fn(_, _, _, _, _);
    let load = Weights::<C, Dense, D>::load::<&[u8]> as fn(_, _) -> _;
    std::hint::black_box((forward, load));
}

/// llama-3.2-1b's config scales its rope, so the table that stretches the long waves claims
/// its `rope_table` and the plain one does not: the forward, its region and its loader are
/// each a function of the instantiation, and the table is its 131072 positions of a head of 64.
#[test]
fn a_checkpoint_that_scales_its_rope_has_its_table_from_the_kernel_that_claims_it() {
    use scratchy_models::llama::Llama3_2_1b;
    use scratchy_target_metal_inferences::chat::Woven;
    use scratchy_target_metal_inferences::llama::{Rotary, Weights, llama};
    use scratchy_target_metal_kernels::launch::Buffer;
    use scratchy_target_metal_kernels::{Cols, Rows, Value};
    type D = AppleGpu<17, false>;
    type Table = Rotary<Llama3_2_1b, Dense>;
    assert_eq!(
        (<Table as Value>::ROWS, <Table as Value>::COLS),
        (Rows::new(131072), Cols::new(64))
    );
    let forward = llama::<
        Llama3_2_1b,
        Dense,
        Woven<Llama3_2_1b, Step<1, 1, 1, 128, 2048, 0, 0>>,
        D,
        Buffer<_>,
    > as fn(_, _, _, _, _);
    let load = Weights::<Llama3_2_1b, Dense, D>::load::<&[u8]> as fn(_, _) -> _;
    std::hint::black_box((forward, load));
    let launches = Region::<
        Llama3_2_1b,
        Dense,
        Woven<Llama3_2_1b, Step<1, 1, 1, 128, 2048, 0, 0>>,
        D,
    >::LAUNCHES;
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
    use scratchy_target_metal_inferences::llama::Region;
    use scratchy_target_metal_kernels::{AppleGpu, Key, Step};

    type C = Llama3_2_1b;
    type Weave = scratchy_target_metal_inferences::chat::Woven<C, Step<1, 1, 1, 128, 2048, 0, 0>>;
    type At = Rows<1, 17>;
    /// The forward's region at a step of `ROWS` rows of one sequence, on a chip of `GEN`.
    type Rows<const ROWS: u64, const GEN: u32> = Region<
        C,
        MlxAffineB4G64,
        scratchy_target_metal_inferences::chat::Woven<C, Step<ROWS, ROWS, 1, 128, 2048, 0, 0>>,
        AppleGpu<GEN, false>,
    >;

    fn launched() -> Vec<Key> {
        rows::<1, 17>()
    }

    /// The launches that run at a step of `ROWS` rows, in the forward's order.
    fn rows<const ROWS: u64, const GEN: u32>() -> Vec<Key> {
        (Rows::<ROWS, GEN>::LAUNCHES.iter())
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

    /// Eight launches a layer, as main's: the first layer's attention before the loop, the
    /// first iteration and each later one a layer's ends and the next one's attention, then
    /// the last layer's ends and the head.
    #[test]
    fn one_token_launches_mains_kernels() {
        let all: Vec<&str> = launched().iter().map(|key| key.symbol).collect();
        let step = [
            &["affine_embed_bf16_s_f16_gs_64_b_4"][..],
            &ATTENTION,
            &ENDS,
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
        assert_eq!(key.bools[0].0, "AFFINE_CODES_OFFSET8");
        (key.ints, key.floats, &key.bools[1..])
    }

    /// Whether every kernel of a step that decodes codes in registers reads them signed, as a
    /// chip with the matrix unit holds 4-bit codes and main's tape for it sets: a step's
    /// kernels agree.
    fn signed(all: &[Key]) -> bool {
        let reads: Vec<bool> = (all.iter())
            .filter(|key| key.library == "quantized_qmv" || key.library == "quantized_dequantize")
            .map(|key| key.bools[0])
            .map(|(name, signed)| {
                assert_eq!(name, "AFFINE_CODES_OFFSET8");
                signed
            })
            .collect();
        assert!(reads.iter().all(|signed| *signed == reads[0]));
        reads[0]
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
        // The first layer's projections, then an iteration, the first and a later one: a
        // layer's ends and the next layer's projections.
        assert_eq!([1, 2, 3].map(|at| ends(&all[at])), [q, k, k]);
        for iteration in [6, 14] {
            let at = |of: usize| ends(&all[iteration + of]);
            assert_eq!([0, 1, 2].map(at), [o, gated, down]);
            assert_eq!([3, 4, 5].map(at), [q, k, k]);
        }
        assert_eq!([22, 23, 24].map(|at| ends(&all[at])), [o, gated, down]);
        assert_eq!(ends(&all[25]), head);
        assert!(signed(&all));
    }

    /// A projection of a few rows, as the wide kernel is built for it: its symbol's rows a
    /// threadgroup, its dimensions and rows, and whether it adds into what it writes.
    fn wide(key: &Key, vectors: u32) -> (i64, i64, i64, bool) {
        assert_eq!(
            key.symbol,
            format!("affine_qmv_wide_bf16_s_f16_gs_64_b_4_nv_{vectors}_kl_8_batch_0")
        );
        let (ints, floats, bools) = ends(key);
        assert_eq!(
            [ints[0].0, ints[1].0, ints[2].0],
            ["IN_VEC_SIZE", "OUT_VEC_SIZE", "QMV_WIDE_M"]
        );
        assert!(floats.is_empty());
        assert!(bools.is_empty() || bools == ADDED);
        (ints[0].1, ints[1].1, ints[2].1, bools == ADDED)
    }

    const NORM: &str = "rmsnorm_bf16_s_f16_specialized";
    const ADD_NORM: &str = "fused_add_rmsnorm_bf16_s_f16_specialized";
    const ROWS_ATTENTION: [&str; 3] = [
        "rope_append_bf16_specialized",
        "attention_decode_gqa_int8_bf16_specialized",
        "attention_via_cache_v2_combine_bf16_specialized",
    ];

    /// Two rows and four: main's commands. A projection is the wide kernel, which decodes the
    /// weight once for the step's rows; the two that end a half add into the residual stream,
    /// so each norm is a launch of its own; and the MLP's two projections are followed by
    /// their product. Thirteen launches a layer, an iteration a layer (the first, a later one
    /// and the last), with the final norm and the head after the last.
    #[test]
    fn a_few_rows_launch_mains_kernels() {
        fn check<const ROWS: u64>(vectors: u32) {
            let all = rows::<ROWS, 17>();
            assert_eq!(all.len(), 1 + 3 * 13 + 2, "{ROWS} rows");
            assert_eq!(all[0].symbol, "affine_embed_bf16_s_f16_gs_64_b_4");
            let m = ROWS as i64;
            for layer in [&all[1..14], &all[14..27], &all[27..40]] {
                assert_eq!(layer[0].symbol, NORM);
                assert_eq!(
                    [1, 2, 3].map(|at| wide(&layer[at], vectors)),
                    [
                        (2048, 2048, m, false),
                        (2048, 512, m, false),
                        (2048, 512, m, false)
                    ]
                );
                assert_eq!([4, 5, 6].map(|at| layer[at].symbol), ROWS_ATTENTION);
                assert_eq!(wide(&layer[7], vectors), (2048, 2048, m, true));
                assert_eq!(layer[8].symbol, NORM);
                assert_eq!(
                    [9, 10].map(|at| wide(&layer[at], vectors)),
                    [(2048, 8192, m, false); 2]
                );
                assert_eq!(layer[11].symbol, "silu_mul_bf16");
                assert_eq!(wide(&layer[12], vectors), (8192, 2048, m, true));
            }
            assert_eq!(all[40].symbol, NORM);
            assert_eq!(wide(&all[41], vectors), (2048, 128_256, m, false));
            assert!(signed(&all));
            assert_eq!(Rows::<ROWS, 17>::CUT, 0);
        }
        check::<2>(2);
        check::<4>(4);
    }

    /// Eight rows on a chip without the matrix unit: main's commands for it. The wide kernel
    /// takes the rows four a threadgroup, and past the rows a step's row-wise ops run in
    /// registers no projection adds: each add runs with the norm after it, as one kernel, and
    /// the loop is cut after its first norm.
    #[test]
    fn eight_rows_launch_mains_kernels_for_a_chip_without_the_matrix_unit() {
        let all = rows::<8, 16>();
        assert_eq!(all.len(), 2 + 3 * 13 + 1);
        assert_eq!(all[0].symbol, "affine_embed_bf16_s_f16_gs_64_b_4");
        assert_eq!(all[1].symbol, NORM);
        for layer in [&all[2..15], &all[15..28], &all[28..41]] {
            assert_eq!(
                [0, 1, 2].map(|at| wide(&layer[at], 4)),
                [
                    (2048, 2048, 8, false),
                    (2048, 512, 8, false),
                    (2048, 512, 8, false)
                ]
            );
            assert_eq!([3, 4, 5].map(|at| layer[at].symbol), ROWS_ATTENTION);
            assert_eq!(wide(&layer[6], 4), (2048, 2048, 8, false));
            assert_eq!(layer[7].symbol, ADD_NORM);
            assert_eq!(
                [8, 9].map(|at| wide(&layer[at], 4)),
                [(2048, 8192, 8, false); 2]
            );
            assert_eq!(layer[10].symbol, "silu_mul_bf16");
            assert_eq!(wide(&layer[11], 4), (8192, 2048, 8, false));
            assert_eq!(layer[12].symbol, ADD_NORM);
        }
        assert_eq!(wide(&all[41], 4), (2048, 128_256, 8, false));
        // It holds the codes as their checkpoint stores them, and its kernels read them so.
        assert!(!signed(&all));
        assert_eq!(Rows::<8, 16>::CUT, 1);
        // Generation 14 runs the same step: main bakes one tape for generations 14 to 16.
        assert_eq!(rows::<8, 14>(), all);
    }

    /// A projection of several rows, as the matrix unit's small tile is built for it: its
    /// tile's rows, then its inputs, outputs and rows. It reads the codes from device memory,
    /// signed, so it is built with nothing that says how they are held.
    fn small(key: &Key, tile: u32) -> (i64, i64, i64) {
        assert_eq!(
            (key.library, key.symbol),
            (
                "quantized_qmm_nax",
                format!("affine_qmm_small_m_bf16_s_f16_gs_64_b_4_tm_{tile}_tn_16_nsg_4").as_str()
            )
        );
        assert_eq!(
            [key.ints[0].0, key.ints[1].0, key.ints[2].0],
            ["QMM_K", "QMM_N", "QMM_M"]
        );
        assert_eq!(key.ints.len() + key.bools.len() + key.floats.len(), 3);
        (key.ints[0].1, key.ints[1].1, key.ints[2].1)
    }

    /// Eight rows on a chip with the matrix unit: main's commands for a step of them. Every
    /// projection is the unit's small tile, where the wide kernel would read the weight twice;
    /// the head too. The rest of the step is the chip without the unit's.
    #[test]
    fn eight_rows_launch_the_matrix_units_small_tile() {
        let all = rows::<8, 17>();
        assert_eq!(all.len(), 2 + 3 * 13 + 1);
        assert_eq!(all[0].symbol, "affine_embed_bf16_s_f16_gs_64_b_4");
        assert!(signed(&all));
        assert_eq!(all[1].symbol, NORM);
        for layer in [&all[2..15], &all[15..28], &all[28..41]] {
            assert_eq!(
                [0, 1, 2].map(|at| small(&layer[at], 8)),
                [(2048, 2048, 8), (2048, 512, 8), (2048, 512, 8)]
            );
            assert_eq!([3, 4, 5].map(|at| layer[at].symbol), ROWS_ATTENTION);
            assert_eq!(small(&layer[6], 8), (2048, 2048, 8));
            assert_eq!(layer[7].symbol, ADD_NORM);
            assert_eq!([8, 9].map(|at| small(&layer[at], 8)), [(2048, 8192, 8); 2]);
            assert_eq!(layer[10].symbol, "silu_mul_bf16");
            assert_eq!(small(&layer[11], 8), (8192, 2048, 8));
            assert_eq!(layer[12].symbol, ADD_NORM);
        }
        assert_eq!(small(&all[41], 8), (2048, 128_256, 8));
        assert_eq!(Rows::<8, 17>::CUT, 1);
        // Ten rows and sixteen are a tile of sixteen, the rest of the step the same; five are
        // one threadgroup of the wide kernel, which reads the weight once for them.
        let symbols = |all: Vec<Key>| all.iter().map(|key| key.symbol).collect::<Vec<_>>();
        let ten = rows::<10, 17>();
        assert_eq!(small(&ten[2], 16), (2048, 2048, 10));
        assert_eq!(
            symbols(ten)
                .iter()
                .map(|symbol| symbol.replace("tm_16", "tm_8"))
                .collect::<Vec<_>>(),
            symbols(all)
        );
        assert_eq!(
            symbols(rows::<16, 17>())[2],
            "affine_qmm_small_m_bf16_s_f16_gs_64_b_4_tm_16_tn_16_nsg_4"
        );
        assert_eq!(
            symbols(rows::<5, 17>())[2],
            "affine_qmv_wide_bf16_s_f16_gs_64_b_4_nv_5_kl_8_batch_0"
        );
    }

    /// A step of 24 rows, past the rows a matvec takes and short of the matrix unit's: main's
    /// simdgroup matmul, a tile of 32 rows by 32 outputs a threadgroup. A projection of few
    /// tiles is split along its inputs to fill the chip and its stretches summed after, the
    /// MLP's two wide projections in two; the head has tiles enough for one launch.
    #[test]
    fn rows_past_a_matvecs_launch_the_simdgroup_matmul() {
        const MATMUL: &str = "affine_qmm_t_bf16_s_f16_gs_64_b_4_alN_true_batch_0";
        const SPLIT: &str = "affine_qmm_t_splitk_bf16_s_f16_gs_64_b_4_alN_true";
        const SUM: &str = "splitk_reduce_sum_bf16";
        let all = rows::<24, 16>();
        let symbols: Vec<&str> = all.iter().map(|key| key.symbol).collect();
        let layer = [
            &[SPLIT, SUM, SPLIT, SUM, SPLIT, SUM][..],
            &ROWS_ATTENTION,
            &[SPLIT, SUM, ADD_NORM],
            &[SPLIT, SUM, SPLIT, SUM, "silu_mul_bf16"],
            &[SPLIT, SUM, ADD_NORM],
        ]
        .concat();
        let step = [
            &["affine_embed_bf16_s_f16_gs_64_b_4", NORM][..],
            &layer,
            &layer,
            &layer,
            &[MATMUL],
        ]
        .concat();
        assert_eq!(symbols, step);
        // A split matmul is built for the stretch of inputs a threadgroup sums, and its sum
        // for the stretches: 512 threadgroups over the projection's tiles.
        let ints = |key: &Key| key.ints.to_vec();
        let split = |inputs, outputs, stretch| {
            vec![
                ("QMM_K", inputs),
                ("QMM_N", outputs),
                ("QMM_M", 24),
                ("QMM_K_PARTITION_SIZE", stretch),
            ]
        };
        assert_eq!(
            [2, 4, 6].map(|at| ints(&all[at])),
            [
                split(2048, 2048, 256),
                split(2048, 512, 64),
                split(2048, 512, 64)
            ]
        );
        assert_eq!(
            [3, 5, 7].map(|at| all[at].uints.to_vec()),
            [(2048, 8), (512, 32), (512, 32)].map(|(outputs, stretches)| vec![
                ("REDUCE_M", 24),
                ("REDUCE_N", outputs),
                ("REDUCE_SPLIT_K", stretches)
            ])
        );
        let mlp = &all[2 + layer.len() - 8..][..7];
        assert_eq!(
            [0, 2, 5].map(|at| ints(&mlp[at])),
            [
                split(2048, 8192, 1024),
                split(2048, 8192, 1024),
                split(8192, 2048, 1024)
            ]
        );
        assert_eq!(
            [1, 3, 6].map(|at| mlp[at].uints[2]),
            [2, 2, 8].map(|stretches| ("REDUCE_SPLIT_K", stretches))
        );
        assert_eq!(
            ints(&all[all.len() - 1]),
            [("QMM_K", 2048), ("QMM_N", 128_256), ("QMM_M", 24)]
        );
        assert!(!signed(&all));
        assert_eq!(Rows::<24, 16>::CUT, 1);
        // A chip with the matrix unit runs the same kernels at these rows, reading the codes
        // it holds signed.
        let unit = rows::<24, 17>();
        assert_eq!(
            unit.iter().map(|key| key.symbol).collect::<Vec<_>>(),
            symbols
        );
        assert!(signed(&unit));
    }

    /// A step of 40 rows on a chip with the matrix unit: a tile of the unit's and more, short of
    /// whole tiles of the int8 matmul's 32, so each projection is the unit's matmul over the
    /// codes, the activations as they are, and each norm the plain one. Past two tiles of rows
    /// a fifth simdgroup decodes ahead.
    #[test]
    fn rows_short_of_whole_int8_tiles_launch_the_matrix_units_matmul_over_codes() {
        const MATMUL: &str = "affine_qmm_t_nax_bf16_s_f16_gs_64_b_4_alN_true_batch_0";
        const AHEAD: &str = "affine_qmm_t_nax_producer_bf16_s_f16_gs_64_b_4_alN_true_batch_0";
        const PREFILL: [&str; 5] = [
            "rope_append_bf16_specialized",
            "kv_stage_bf16",
            "kv_stage_bf16",
            "rope_once_nax_bf16",
            "attention_nax_paged_bf16",
        ];
        let step = |matmul: &'static str| {
            let layer = [
                &[matmul, matmul, matmul][..],
                &PREFILL,
                &[matmul, ADD_NORM],
                &[matmul, matmul, "silu_mul_bf16"],
                &[matmul, ADD_NORM],
            ]
            .concat();
            [
                &["affine_embed_bf16_s_f16_gs_64_b_4", NORM][..],
                &layer,
                &layer,
                &layer,
                &[matmul],
            ]
            .concat()
        };
        let all = rows::<40, 17>();
        assert_eq!(
            all.iter().map(|key| key.symbol).collect::<Vec<_>>(),
            step(MATMUL)
        );
        assert_eq!(
            (all[2].library, all[2].ints, all[2].bools),
            (
                "quantized_qmm_nax",
                &[("QMM_K", 2048), ("QMM_N", 2048), ("QMM_M", 40)][..],
                &[("AFFINE_CODES_OFFSET8", true)][..]
            )
        );
        assert_eq!(Rows::<40, 17>::CUT, 1);
        let ahead = rows::<136, 17>();
        assert_eq!(
            ahead.iter().map(|key| key.symbol).collect::<Vec<_>>(),
            step(AHEAD)
        );
    }

    /// A step of 64 rows on a chip with the matrix unit: main's commands for a step of whole
    /// tiles. An activation is quantized to int8 once, a chunk of 64 inputs at its own scale,
    /// and each projection of it is the unit's int8 matmul over the weight's signed codes. A
    /// norm whose rows only projections read writes those int8 rows itself (three projections
    /// after the first norm and the one across the loop, two after the add within a layer,
    /// the head after the last); the attention's output and the MLP's product are quantized by
    /// the pre-pass.
    #[test]
    fn whole_tiles_of_rows_launch_the_matrix_units_int8_matmul() {
        const QUANT: &str = "affine_w4a8_quant_bf16";
        const MATMUL: &str = "affine_qmm_w4a8_bf16_s_f16_gs_64_tn_128_nsg_4";
        const NORM_QUANT: &str = "rmsnorm_w4a8q_bf16_s_f16_specialized";
        const ADD_NORM_QUANT: &str = "fused_add_rmsnorm_w4a8q_bf16_s_f16_specialized";
        const PREFILL: [&str; 5] = [
            "rope_append_bf16_specialized",
            "kv_stage_bf16",
            "kv_stage_bf16",
            "rope_once_nax_bf16",
            "attention_nax_paged_bf16",
        ];
        let all = rows::<64, 17>();
        let symbols: Vec<&str> = all.iter().map(|key| key.symbol).collect();
        // A layer from its projections of the norm before it to the add and norm after it.
        let layer = [
            &[MATMUL, MATMUL, MATMUL][..],
            &PREFILL,
            &[QUANT, MATMUL, ADD_NORM_QUANT],
            &[MATMUL, MATMUL, "silu_mul_bf16"],
            &[QUANT, MATMUL, ADD_NORM_QUANT],
        ]
        .concat();
        let step = [
            &["affine_embed_bf16_s_f16_gs_64_b_4", NORM_QUANT][..],
            &layer,
            &layer,
            &layer,
            &[MATMUL],
        ]
        .concat();
        assert_eq!(symbols, step);
        // A quantizing norm is built as its plain one, and for the step's rows.
        let ints = |key: &Key| key.ints.to_vec();
        assert_eq!(
            all[1].uints,
            [
                ("RMSNORM_M", 64),
                ("RMSNORM_HIDDEN_SIZE", 2048),
                ("RMSNORM_THREADS", 1024),
                ("RMSNORM_W4A8_ROWS", 64)
            ]
        );
        assert_eq!(
            all[2 + layer.len() - 1].uints,
            [
                ("FUSED_ARN_M", 64),
                ("FUSED_ARN_HIDDEN_SIZE", 2048),
                ("FUSED_ARN_THREADS", 1024),
                ("FUSED_ARN_W4A8_ROWS", 64)
            ]
        );
        // A matmul is built for its weight's shape and the step's rows; the pre-pass for the
        // activation's width.
        assert_eq!(
            [2, 3, 4].map(|at| ints(&all[at])),
            [2048, 512, 512].map(|n| vec![("QMM_K", 2048), ("QMM_N", n), ("QMM_M", 64)])
        );
        let down = &all[2 + layer.len() - 3..][..2];
        assert_eq!(ints(&down[0]), [("QMM_K", 8192), ("QMM_M", 64)]);
        assert_eq!(
            ints(&down[1]),
            [("QMM_K", 8192), ("QMM_N", 2048), ("QMM_M", 64)]
        );
        assert_eq!(
            ints(&all[all.len() - 1]),
            [("QMM_K", 2048), ("QMM_N", 128_256), ("QMM_M", 64)]
        );
        // The loop is cut after the attention: the norm that ends a layer writes the int8 rows
        // the next layer's three projections read, and the appended keys and the attention
        // read two of those projections rotated.
        assert_eq!(Rows::<64, 17>::CUT, 2);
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
        assert_eq!(dense.len(), 33);
        let count = |of: &str| dense.iter().filter(|symbol| **symbol == of).count();
        // The first layer's first add reads the embedded row, and is the fused kernel's.
        assert_eq!(
            (
                count("fused_add_rmsnorm_bf16_s_f16_specialized"),
                count("row_program_bf16_s_f16")
            ),
            (1, 5)
        );
        assert!(dense.iter().all(|symbol| !symbol.starts_with("affine_")));
        // The loop is cut after its first norm where a kernel adds and norms at once, and not
        // cut where the norm is computed by the kernels that read it.
        assert_eq!((Dense::CUT, At::CUT), (1, 0));
    }
}
