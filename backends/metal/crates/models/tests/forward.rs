// SPDX-License-Identifier: Apache-2.0
//! `forward!` over `llama.py` at smollm2-135m: the kernels the generated forward launches, in
//! order, against the tapes main bakes for the same steps (main at `10100a03ac`, an M5).
//!
//! Where a launch differs from main's command, the test says so where it expects it:
//! - a norm's gain is read as the checkpoint stores it (`_s_bf16`), where main converts each
//!   gain to `f16` when it loads it (`_s_f16`);
//! - on a step of up to five rows, layer 0's first add and norm run as a row program like the
//!   other 59, where main's fold leaves that one pair to the fused kernel; and the last
//!   program stores its sum, which main's leaves out;
//! - a prefill's staging and roping launches cover the pages of the workload's point, where
//!   main rewrites those grids each step from the pages in use.

use scratchy_inference::kernel::{Kernel, Launch};
use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_quantizations::Dense;
use scratchy_target_metal_kernels::state::{
    BlocksFacts, KvFacts, PositionsFacts, SlotsFacts, TokensFacts,
};
use scratchy_target_metal_kernels::{AppleGpu, Step, Workload};
use scratchy_target_metal_models::llama::{Logits, llama};

type C = Smollm2_135m;

/// What the forward's kinds are woven with at smollm2-135m and a point of the workload: each
/// fact is the checkpoint's or the point's.
struct Weave<W>(std::marker::PhantomData<W>);
impl<W: Workload> TokensFacts for Weave<W> {
    const TOKENS: u64 = W::TOKENS;
}
impl<W: Workload> PositionsFacts for Weave<W> {
    const TOKENS: u64 = W::TOKENS;
}
impl<W: Workload> SlotsFacts for Weave<W> {
    const TOKENS: u64 = W::TOKENS;
}
impl<W: Workload> BlocksFacts for Weave<W> {
    const SEQUENCES: u64 = W::SEQUENCES;
    const SEQUENCE_PAGES: u64 = W::SEQUENCE_PAGES;
    const PAGE_ROWS: u64 = W::PAGE_ROWS;
}
impl<W: Workload> KvFacts for Weave<W> {
    const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
    const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
    const HEAD_DIM: u64 = C::HEAD_DIM;
    type Act = <C as Checkpoint>::Elem;
    const PAGE_ROWS: u64 = W::PAGE_ROWS;
    const SEQUENCE_PAGES: u64 = W::SEQUENCE_PAGES;
}

/// One launch: its symbol and the instances it runs.
type Launched = (&'static str, [u64; 3]);

struct Record(Vec<Launched>);
impl Launch for Record {
    fn launch<K: Kernel>(&mut self) {
        self.0.push((K::KEY.symbol, K::GRID.instances));
    }
}

/// The forward's launches at a step of `TOKENS` rows of one sequence of 128 pages, on a chip
/// of generation `GEN`.
fn launched<const TOKENS: u64, const GEN: u32>() -> Vec<Launched> {
    let mut record = Record(Vec::new());
    llama::<C, Dense, Weave<Step<TOKENS, 1, 128>>, AppleGpu<GEN, false>, _>(&mut record);
    record.0
}

/// The embedding and layer 0's norm, then `layer` thirty times, then the head.
fn expect(all: &[Launched], rows: u64, layer: &[Launched], head: Launched) {
    assert_eq!(all.len(), 2 + 30 * layer.len() + 1);
    assert_eq!(all[0], ("embed_bf16_specialized", [rows.div_ceil(256), 1, 1]));
    assert_eq!(all[1], ("rmsnorm_bf16_s_bf16_specialized", [rows, 1, 1]));
    for (at, launches) in all[2..all.len() - 1].chunks(layer.len()).enumerate() {
        assert_eq!(launches, layer, "layer {at}");
    }
    assert_eq!(all[all.len() - 1], head);
}

/// One token: main's 303 decode commands. A layer is ten: three projections, the attention
/// over the coded cache and its combine, the output projection, the add and norm as a row
/// program, the gated MLP as one kernel, its output projection, and the add with the next
/// layer's norm (the last layer's with the final norm).
#[test]
fn one_token_launches_mains_decode_tape() {
    let layer = [
        ("gemv_bf16_specialized", [144, 1, 1]),
        ("gemv_bf16_specialized", [48, 1, 1]),
        ("gemv_bf16_specialized", [48, 1, 1]),
        ("attention_decode_gqa_int8_bf16_specialized", [1, 3, 9]),
        ("attention_via_cache_v2_combine_bf16_specialized", [1, 9, 1]),
        ("gemv_bf16_specialized", [144, 1, 1]),
        ("row_program_bf16_s_bf16", [1, 1, 1]),
        ("fused_gate_up_silu_mul_decode_bf16_specialized", [384, 1, 1]),
        ("gemv_bf16_specialized", [144, 1, 1]),
        ("row_program_bf16_s_bf16", [1, 1, 1]),
    ];
    expect(
        &launched::<1, 17>(),
        1,
        &layer,
        ("gemv_bf16_specialized", [12288, 1, 1]),
    );
}

/// Eight rows: main's 333 commands. The rows are roped and appended by a launch of their own
/// and the adds and norms are the fused kernel.
#[test]
fn eight_rows_launch_mains_tape() {
    let layer = [
        ("gemv_bf16_specialized", [144, 1, 1]),
        ("gemv_bf16_specialized", [48, 1, 1]),
        ("gemv_bf16_specialized", [48, 1, 1]),
        ("rope_append_bf16_specialized", [8, 9, 1]),
        ("attention_decode_gqa_int8_bf16_specialized", [8, 3, 8]),
        ("attention_via_cache_v2_combine_bf16_specialized", [8, 9, 1]),
        ("gemv_bf16_specialized", [144, 1, 1]),
        ("fused_add_rmsnorm_bf16_s_bf16_specialized", [8, 1, 1]),
        ("fused_gate_up_silu_mul_gemm_steel_bf16_specialized", [48, 1, 1]),
        ("gemv_bf16_specialized", [144, 1, 1]),
        ("fused_add_rmsnorm_bf16_s_bf16_specialized", [8, 1, 1]),
    ];
    expect(
        &launched::<8, 17>(),
        8,
        &layer,
        ("gemv_bf16_specialized", [12288, 1, 1]),
    );
}

/// A chunk of 512 rows of one sequence on a chip with the matrix unit: main's 393 commands
/// that run on such a step. The keys and values are staged, the keys roped once, and the
/// attention runs on the matrix unit.
#[test]
fn a_chunk_launches_mains_prefill_tape() {
    let layer = [
        ("gemm_nax_bf16_dense", [9, 8, 1]),
        ("gemm_bf16_blocked", [6, 16, 1]),
        ("gemm_bf16_blocked", [6, 16, 1]),
        ("rope_append_bf16_specialized", [512, 9, 1]),
        ("kv_stage_bf16", [128, 3, 1]),
        ("kv_stage_bf16", [128, 3, 1]),
        ("rope_once_nax_bf16", [24, 128, 1]),
        ("attention_nax_paged_bf16", [8, 9, 1]),
        ("gemm_nax_bf16_dense", [9, 8, 1]),
        ("fused_add_rmsnorm_bf16_s_bf16_specialized", [512, 1, 1]),
        ("fused_gate_up_silu_mul_gemm_steel_bf16_specialized", [48, 16, 1]),
        ("gemm_nax_bf16_dense", [9, 8, 1]),
        ("fused_add_rmsnorm_bf16_s_bf16_specialized", [512, 1, 1]),
    ];
    expect(
        &launched::<512, 17>(),
        512,
        &layer,
        ("gemm_nax_bf16_dense", [768, 8, 1]),
    );
}

/// What the forward returns is a row of the vocabulary a token, of the checkpoint's element.
#[test]
fn the_logits_are_a_row_of_the_vocabulary_a_token() {
    use scratchy_inference::Extent;
    use scratchy_inference::kernel::Value;
    type Out = Logits<C, Dense, Weave<Step<8, 1, 128>>>;
    assert_eq!(
        (<Out as Value>::ROWS, <Out as Value>::COLS),
        (Extent::new(8), Extent::new(49152))
    );
}
