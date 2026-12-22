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
//!
//! And where the forward's values lie: each instantiation's one region, its offsets and its
//! size, consts the forward's coloring computes. Each launch binds its buffers there, in the
//! weights' buffer at its layer's tensors, and to its layer's buffers of the state.

use scratchy_inference::Layer;
use scratchy_inference::kernel::{Bind, Binding, Index, Kernel, Launch, Role};
use scratchy_inference::state::{At, Bytes, Stored};
use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_quantizations::Dense;
use scratchy_target_metal_kernels::state::{
    BlocksFacts, KvFacts, PositionsFacts, SlotsFacts, TokensFacts,
};
use scratchy_target_metal_kernels::{AppleGpu, Step, Workload};
use scratchy_target_metal_models::llama::{
    InputLayernorm, Logits, MlpGateProj, Norm, Region, SelfAttnQProj, Weights, llama,
};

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

/// Where a launch binds a buffer: in the region, in the weights, or a layer's buffer of a state.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Bound {
    Value(u64),
    Weight(u64),
    Store(At, u64),
}

/// A launch as the forward made it: its kernel's symbol, instances and declared buffers, and
/// each buffer it bound, by its place in the kernel's signature.
struct Made {
    symbol: &'static str,
    instances: [u64; 3],
    declared: &'static [Binding],
    bound: Vec<(u32, Bound)>,
    ran: bool,
}

#[derive(Default)]
struct Record(Vec<Made>);

impl Launch for Record {
    type Bind<'l> = &'l mut Made;

    fn launch<K: Kernel>(&mut self) -> &mut Made {
        self.0.push(Made {
            symbol: K::KEY.symbol,
            instances: K::GRID.instances,
            declared: K::BINDINGS,
            bound: Vec::new(),
            ran: false,
        });
        self.0.last_mut().expect("the launch just begun")
    }
}

impl Bind for &mut Made {
    fn value(&mut self, index: Index, at: Bytes) {
        self.bound.push((index.get(), Bound::Value(at.get())));
    }

    fn weight(&mut self, index: Index, at: Bytes) {
        self.bound.push((index.get(), Bound::Weight(at.get())));
    }

    fn store<S: Stored>(&mut self, index: Index, layer: Layer) {
        self.bound
            .push((index.get(), Bound::Store(S::AT, layer.get())));
    }

    fn run(self) {
        self.ran = true;
    }
}

/// Everything the forward launches at a step of `TOKENS` rows of one sequence of 128 pages, on
/// a chip of generation `GEN`.
fn made<const TOKENS: u64, const GEN: u32>() -> Vec<Made> {
    let mut record = Record::default();
    llama::<C, Dense, Weave<Step<TOKENS, 1, 128>>, AppleGpu<GEN, false>, _>(&mut record);
    record.0
}

/// The forward's launches at that step: each one's symbol and instances.
fn launched<const TOKENS: u64, const GEN: u32>() -> Vec<Launched> {
    let made = made::<TOKENS, GEN>();
    made.iter()
        .map(|made| (made.symbol, made.instances))
        .collect()
}

/// The embedding and layer 0's norm, then `layer` thirty times, then the head.
fn expect(all: &[Launched], rows: u64, layer: &[Launched], head: Launched) {
    assert_eq!(all.len(), 2 + 30 * layer.len() + 1);
    assert_eq!(
        all[0],
        ("embed_bf16_specialized", [rows.div_ceil(256), 1, 1])
    );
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
        (
            "fused_gate_up_silu_mul_decode_bf16_specialized",
            [384, 1, 1],
        ),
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
        (
            "fused_gate_up_silu_mul_gemm_steel_bf16_specialized",
            [48, 1, 1],
        ),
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
        (
            "fused_gate_up_silu_mul_gemm_steel_bf16_specialized",
            [48, 16, 1],
        ),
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
    type Out = Logits<C, Dense, Weave<Step<8, 1, 128>>, AppleGpu<17, false>>;
    assert_eq!(
        (<Out as Value>::ROWS, <Out as Value>::COLS),
        (Extent::new(8), Extent::new(49152))
    );
}

/// Where the forward's values lie at a step of `TOKENS` rows of one sequence of 128 pages.
type Placed<const TOKENS: u64> = Region<C, Dense, Weave<Step<TOKENS, 1, 128>>, AppleGpu<17, false>>;

/// The places a step's values lie at, each with its size, from the region's start.
fn places<const TOKENS: u64>() -> Vec<(u64, u64)> {
    let placed = Placed::<TOKENS>::PLACED;
    let mut places: Vec<(u64, u64)> = (Placed::<TOKENS>::BUFFERS.iter())
        .zip(placed.offsets)
        .filter(|(value, _)| value.held)
        .map(|(value, offset)| (offset.get(), value.bytes.get()))
        .collect();
    places.sort();
    places.dedup();
    places
}

/// Each value lies wholly inside the region, and two that are live over one launch lie apart
/// unless a kernel writes one in the other's place.
#[test]
fn a_steps_values_lie_apart_in_one_region() {
    fn check<const TOKENS: u64>() {
        let (values, shared) = (Placed::<TOKENS>::BUFFERS, Placed::<TOKENS>::SHARED);
        let placed = Placed::<TOKENS>::PLACED;
        let lies = |at: usize| {
            let from = placed.offsets[at].get();
            from..from + values[at].bytes.get()
        };
        let together = |a: usize, b: usize| {
            (values[a].live.iter())
                .any(|a| (values[b].live.iter()).any(|b| a.from <= b.until && b.from <= a.until))
        };
        for a in (0..values.len()).filter(|a| values[*a].held) {
            assert!(
                lies(a).end <= placed.region.get(),
                "value {a} at {TOKENS} rows"
            );
            assert_eq!(lies(a).start % 16, 0, "value {a} at {TOKENS} rows");
            for b in (0..a).filter(|b| values[*b].held && together(a, *b)) {
                let apart = lies(a).end <= lies(b).start || lies(b).end <= lies(a).start;
                let in_place = shared.iter().any(|share| {
                    share.holds && share.in_place && (share.value, share.with) == (a, b)
                });
                assert!(
                    apart || (in_place && lies(a) == lies(b)),
                    "values {b} and {a} at {TOKENS} rows"
                );
            }
        }
    }
    check::<1>();
    check::<8>();
    check::<512>();
}

/// A step of a few rows takes the six buffers main's tape binds (three of the hidden size, the
/// keys', the values' and the MLP's), the attention's partials and the logits. Main's arena
/// colors three more of the MLP's size, for values its fused kernel never writes.
#[test]
fn a_step_takes_the_buffers_mains_tape_binds() {
    fn expect<const TOKENS: u64>() {
        // A row of each, in bytes of the checkpoint's element.
        let hidden = C::HIDDEN_SIZE * 2;
        let keys = C::NUM_KEY_VALUE_HEADS * C::HEAD_DIM * 2;
        let mlp = C::INTERMEDIATE_SIZE * 2;
        let logits = C::VOCAB_SIZE * 2;
        // A row's partials: eight splits a head of the maximum, the sum and the output, `f32`.
        let partials = C::NUM_ATTENTION_HEADS * 8 * (C::HEAD_DIM + 2) * 4;
        let rows = [hidden, hidden, hidden, keys, keys, partials, mlp, logits];
        let mut at = 0;
        let expected: Vec<(u64, u64)> = (rows.iter())
            .map(|row| {
                let place = (at, row * TOKENS);
                at += row * TOKENS;
                place
            })
            .collect();
        assert_eq!(places::<TOKENS>(), expected);
        assert_eq!(Placed::<TOKENS>::PLACED.region.get(), at);
    }
    expect::<1>();
    expect::<8>();
}

/// A chunk's attention ropes the sequence's keys into a buffer of its pages in place of the
/// partials; the region is otherwise a few rows'.
#[test]
fn a_chunk_takes_the_roped_keys_in_place_of_the_partials() {
    let roped = 128 * C::NUM_KEY_VALUE_HEADS * 16 * C::HEAD_DIM * 2;
    let sizes: Vec<u64> = places::<512>().iter().map(|(_, bytes)| *bytes).collect();
    let (hidden, keys) = (
        512 * C::HIDDEN_SIZE * 2,
        512 * C::NUM_KEY_VALUE_HEADS * C::HEAD_DIM * 2,
    );
    let (mlp, logits) = (512 * C::INTERMEDIATE_SIZE * 2, 512 * C::VOCAB_SIZE * 2);
    assert_eq!(
        sizes,
        [hidden, hidden, hidden, keys, keys, roped, mlp, logits]
    );
}

/// Every launch runs, and reads from the region only what a launch before it wrote there.
#[test]
fn a_launch_reads_what_an_earlier_launch_wrote() {
    fn check<const TOKENS: u64>() {
        let mut written = std::collections::HashSet::new();
        let made = made::<TOKENS, 17>();
        // The last launch writes the logits where the region has them.
        type Out<const TOKENS: u64> =
            Logits<C, Dense, Weave<Step<TOKENS, 1, 128>>, AppleGpu<17, false>>;
        let logits = Placed::<TOKENS>::PLACED.offsets[Out::<TOKENS>::BUFFER];
        let head = made.last().expect("the forward launches");
        assert!(head.bound.contains(&(0, Bound::Value(logits.get()))));
        for (at, made) in made.iter().enumerate() {
            assert!(made.ran, "launch {at}");
            for (index, bound) in &made.bound {
                let Bound::Value(offset) = bound else {
                    continue;
                };
                let declared = made.declared.iter().find(|buffer| buffer.index == *index);
                let role = declared.expect("the kernel declares the buffer").role;
                match role {
                    Role::Write => {
                        written.insert(*offset);
                    }
                    Role::Read | Role::ReadAfter { .. } | Role::WriteInPlace { .. } => assert!(
                        written.contains(offset),
                        "launch {at}, `{}` at {TOKENS} rows, reads {offset} unwritten",
                        made.symbol
                    ),
                }
            }
        }
    }
    check::<1>();
    check::<8>();
    check::<512>();
}

/// A layer's launches read that layer's weights and its buffers of the state; the add that
/// closes it reads the next layer's gain with it, and the last layer's the final norm's.
#[test]
fn a_layers_launches_read_that_layers_weights_and_state() {
    let made = made::<1, 17>();
    let laid = Weights::<C, Dense, ()>::LAID;
    let weight = |made: &Made| {
        let weights = made.bound.iter().filter_map(|(_, bound)| match bound {
            Bound::Weight(at) => Some(*at),
            _ => None,
        });
        weights.collect::<Vec<u64>>()
    };
    for layer in [0, 1, 17, 29] {
        // The layer's ten launches, after the embedding and layer 0's norm.
        let launches = &made[2 + 10 * layer as usize..][..10];
        let of = Layer::new(layer);
        let q = laid.weights[SelfAttnQProj::<C, Dense>::WEIGHT].at(of);
        assert_eq!(weight(&launches[0]), [q.get()], "layer {layer}");
        let gate = laid.weights[MlpGateProj::<C, Dense>::WEIGHT].at(of);
        assert_eq!(weight(&launches[7]), [gate.get()], "layer {layer}");
        let gain = match layer {
            29 => laid.weights[Norm::<C, Dense>::WEIGHT].offset,
            _ => laid.weights[InputLayernorm::<C, Dense>::WEIGHT].at(Layer::new(layer + 1)),
        };
        assert_eq!(weight(&launches[9]), [gain.get()], "layer {layer}");
        // The attention binds the step's own buffers and the layer's of the cache.
        let stores = launches[3]
            .bound
            .iter()
            .filter_map(|(_, bound)| match bound {
                Bound::Store(_, layer) => Some(*layer),
                _ => None,
            });
        let layers: std::collections::BTreeSet<u64> = stores.collect();
        assert_eq!(layers, [0, layer].into_iter().collect(), "layer {layer}");
    }
}
