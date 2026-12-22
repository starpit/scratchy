// SPDX-License-Identifier: Apache-2.0
//! `output!` over `Generate` at smollm2-135m, composed with `llama`'s logits: the kernels the
//! generated output launches after the forward, against what main runs there (main at
//! `10100a03ac`, an M5), and where its values lie in the forward's region.
//!
//! Main ends a tape of more than one row with `gather_sampled_rows`, which it runs or skips
//! each step by the live count of sampled rows, and encodes `argmax` after the tape. Here
//! which of the two the step needs is a const of its point: a row a sequence samples every
//! row.

use scratchy_inference::Layer;
use scratchy_inference::kernel::{Bind, Index, Kernel, Launch, Placed};
use scratchy_inference::state::{At, Bytes, Stored};
use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_quantizations::Dense;
use scratchy_target_metal_kernels::state::{
    BlocksFacts, KvFacts, PositionsFacts, SamplingCount, SamplingFacts, SamplingRows, SlotsFacts,
    TokensFacts,
};
use scratchy_target_metal_kernels::{AppleGpu, Step, Workload};
use scratchy_target_metal_models::generate::{Tokens, generate};
use scratchy_target_metal_models::{generate, llama};

type C = Smollm2_135m;
type D = AppleGpu<17, false>;

/// What the kinds are woven with at smollm2-135m and a point of the workload.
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
impl<W: Workload> SamplingFacts for Weave<W> {
    const SEQUENCES: u64 = W::SEQUENCES;
}

/// A step of `TOKENS` rows of `SEQUENCES` sequences, each of 128 pages.
type Woven<const TOKENS: u64, const SEQUENCES: u64> = Weave<Step<TOKENS, SEQUENCES, 128>>;
/// The forward's logits at that step, and the output's values over them.
type Logits<const TOKENS: u64, const SEQUENCES: u64> =
    llama::Logits<C, Dense, Woven<TOKENS, SEQUENCES>, D>;
type Sampled<const TOKENS: u64, const SEQUENCES: u64> =
    Tokens<Logits<TOKENS, SEQUENCES>, Woven<TOKENS, SEQUENCES>, D>;
type Region<const TOKENS: u64, const SEQUENCES: u64> =
    generate::Region<Logits<TOKENS, SEQUENCES>, Woven<TOKENS, SEQUENCES>, D>;

/// Where a launch binds a buffer: in the region, or a buffer of a step's value.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Bound {
    Value(u64),
    Store(At),
}

/// A launch as the output made it: its kernel's symbol and instances, and each buffer it
/// bound, by its place in the kernel's signature.
type Made = (&'static str, [u64; 3], Vec<(u32, Bound)>);

#[derive(Default)]
struct Record {
    made: Vec<Made>,
    ran: usize,
}

impl Launch for Record {
    type Bind<'l> = &'l mut Record;

    fn launch<K: Kernel>(&mut self) -> &mut Record {
        self.made
            .push((K::KEY.symbol, K::GRID.instances, Vec::new()));
        self
    }
}

impl Bind for &mut Record {
    fn value(&mut self, index: Index, at: Bytes) {
        let (_, _, bound) = self.made.last_mut().expect("a launch is begun");
        bound.push((index.get(), Bound::Value(at.get())));
    }

    fn weight(&mut self, _: Index, _: Bytes) {
        unreachable!("an output reads no weight");
    }

    fn store<S: Stored>(&mut self, index: Index, _: Layer) {
        let (_, _, bound) = self.made.last_mut().expect("a launch is begun");
        bound.push((index.get(), Bound::Store(S::AT)));
    }

    fn run(self) {
        self.ran += 1;
    }
}

/// What the output launches after the forward at a step.
fn made<const TOKENS: u64, const SEQUENCES: u64>() -> Vec<Made> {
    let mut record = Record::default();
    generate::<Logits<TOKENS, SEQUENCES>, Woven<TOKENS, SEQUENCES>, D, _>(&mut record);
    assert_eq!(record.ran, record.made.len());
    record.made
}

/// The buffers of the step's sampled rows and of their count.
fn sampling<const TOKENS: u64, const SEQUENCES: u64>() -> (Bound, Bound) {
    (
        Bound::Store(<SamplingRows<Woven<TOKENS, SEQUENCES>> as Stored>::AT),
        Bound::Store(<SamplingCount<Woven<TOKENS, SEQUENCES>> as Stored>::AT),
    )
}

/// One token: the forward's 303 launches are main's whole decode tape, and the output is the
/// one `argmax` main encodes after it, a group of threads over the row's 49,152 logits. It
/// reads the logits where the forward wrote them and writes the token at the region's start,
/// over values of the forward that are dead: the inference's region is the forward's.
#[test]
fn a_decode_step_samples_with_one_argmax() {
    const LOGITS: u64 = <Logits<1, 1> as Placed>::AT.get();
    const TOKENS: u64 = <Sampled<1, 1> as Placed>::AT.get();
    let (_, count) = sampling::<1, 1>();
    assert_eq!(
        made::<1, 1>(),
        [(
            "argmax_bf16",
            [1, 1, 1],
            vec![
                (0, Bound::Value(LOGITS)),
                (1, Bound::Value(TOKENS)),
                (2, count)
            ]
        )]
    );
    assert_eq!((LOGITS, TOKENS), (26_304, 0));
    const FORWARD: u64 = llama::Region::<C, Dense, Woven<1, 1>, D>::PLACED
        .region
        .get();
    assert_eq!(Region::<1, 1>::PLACED.region.get(), FORWARD);
    assert_eq!(FORWARD, 124_608);
}

/// Four sequences of a row each sample every row: `argmax` alone, a group a row.
#[test]
fn a_step_of_a_row_a_sequence_samples_every_row() {
    let (_, count) = sampling::<4, 4>();
    let made = made::<4, 4>();
    assert_eq!(made.len(), 1);
    assert_eq!((made[0].0, made[0].1), ("argmax_bf16", [4, 1, 1]));
    assert_eq!(made[0].2[2], (2, count));
    // A token a sequence.
    assert_eq!(
        scratchy_inference::kernel::bytes::<Sampled<4, 4>>(),
        Bytes::new(16)
    );
}

/// A step of one sequence's rows samples its last: the sampled row's logits are swapped to
/// the front where the forward wrote them, main's last command of its eight-row and its
/// 512-row tapes, and `argmax` reads them there.
#[test]
fn a_prefill_step_gathers_its_sampled_row_first() {
    fn check<const TOKENS: u64>(logits: u64, tokens: u64) {
        let (rows, count) = sampling::<TOKENS, 1>();
        assert_eq!(
            made::<TOKENS, 1>(),
            [
                (
                    "gather_sampled_rows_bf16_specialized",
                    [192, 1, 1],
                    vec![(0, Bound::Value(logits)), (1, rows), (2, count)]
                ),
                (
                    "argmax_bf16",
                    [1, 1, 1],
                    vec![
                        (0, Bound::Value(logits)),
                        (1, Bound::Value(tokens)),
                        (2, count)
                    ]
                )
            ]
        );
    }
    check::<8>(
        <Logits<8, 1> as Placed>::AT.get(),
        <Sampled<8, 1> as Placed>::AT.get(),
    );
    check::<512>(
        <Logits<512, 1> as Placed>::AT.get(),
        <Sampled<512, 1> as Placed>::AT.get(),
    );
    // The output adds nothing to the forward's region at either step.
    const EIGHT: u64 = llama::Region::<C, Dense, Woven<8, 1>, D>::PLACED
        .region
        .get();
    assert_eq!(Region::<8, 1>::PLACED.region.get(), EIGHT);
    const PROMPT: u64 = llama::Region::<C, Dense, Woven<512, 1>, D>::PLACED
        .region
        .get();
    assert_eq!(Region::<512, 1>::PLACED.region.get(), PROMPT);
}

/// The values the output takes and writes: the logits it reads, the sampled rows' logits
/// written over them where the gather runs, and the tokens, live to its end.
#[test]
fn the_outputs_values_lie_in_the_forwards_region() {
    // One token: the gather does not run, so its value lies nowhere.
    let decode = Region::<1, 1>::PLACED;
    assert_eq!(
        Region::<1, 1>::BUFFERS.map(|buffer| buffer.held),
        [true, true, false]
    );
    assert_eq!(decode.offsets.map(Bytes::get), [26_304, 0, 124_608]);
    // Eight rows: the gathered logits lie where the forward's do.
    let prefill = Region::<8, 1>::PLACED;
    assert_eq!(
        Region::<8, 1>::BUFFERS.map(|buffer| buffer.held),
        [true, true, true]
    );
    assert_eq!(prefill.offsets[0], prefill.offsets[2]);
    assert_eq!(prefill.offsets[1], Bytes::new(0));
}
