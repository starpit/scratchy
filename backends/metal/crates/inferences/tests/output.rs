// SPDX-License-Identifier: Apache-2.0
//! `output!` over `Generate(logits) -> Tokens { tokens = sample(logits, params) }` at
//! smollm2-135m: the kernels the generated output launches after the forward, and where its
//! values lie in the forward's region. Against main at `10100a03ac` on an M5: the `argmax` it
//! encodes after a step's tape, the gather that is the last command of a prefill tape, and the
//! six stages of its sampler after them where a row is drawn.

use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_quantizations::Dense;
use scratchy_target_metal_inferences::{generate, llama};
use scratchy_target_metal_kernels::{AppleGpu, Step};

type C = Smollm2_135m;
type D = AppleGpu<17, false>;
type Woven<const TOKENS: u64, const SEQUENCES: u64, const DRAWN: u64> =
    scratchy_target_metal_inferences::chat::Woven<
        C,
        Step<TOKENS, TOKENS, SEQUENCES, 128, 2048, DRAWN, 0>,
    >;
type Forward<const TOKENS: u64, const SEQUENCES: u64, const DRAWN: u64> =
    llama::Region<C, Dense, Woven<TOKENS, SEQUENCES, DRAWN>, D>;
type Logits<const TOKENS: u64, const SEQUENCES: u64, const DRAWN: u64> =
    llama::Logits<C, Dense, Woven<TOKENS, SEQUENCES, DRAWN>, D>;
type Region<const TOKENS: u64, const SEQUENCES: u64, const DRAWN: u64> =
    generate::Region<Logits<TOKENS, SEQUENCES, DRAWN>, Woven<TOKENS, SEQUENCES, DRAWN>, D>;
type Answer<const TOKENS: u64, const SEQUENCES: u64, const DRAWN: u64> =
    generate::Answer<Logits<TOKENS, SEQUENCES, DRAWN>, Woven<TOKENS, SEQUENCES, DRAWN>, D>;

/// The symbols of the output's launches that run at a step.
fn launched<const TOKENS: u64, const SEQUENCES: u64, const DRAWN: u64>() -> Vec<&'static str> {
    (Region::<TOKENS, SEQUENCES, DRAWN>::LAUNCHES.iter())
        .filter(|(runs, _)| *runs)
        .map(|(_, key)| key.symbol)
        .collect()
}

/// The six stages of main's sampler, in the order it encodes them.
const STAGES: [&str; 6] = [
    "sample_softmax_reduce_bf16",
    "sample_softmax_materialize",
    "sample_descent_round_1",
    "sample_descent_round_2",
    "sample_count_compact",
    "sample_finalize",
];

/// One token: the output is the one `argmax` main encodes after its decode tape. It reads the
/// logits where the forward wrote them and writes the token in the buffer of what the step
/// returns: the inference's region is the forward's.
#[test]
fn a_decode_step_samples_with_one_argmax() {
    assert_eq!(launched::<1, 1, 0>(), ["argmax_bf16"]);
    let placed = Region::<1, 1, 0>::PLACED;
    assert_eq!(placed.1, Forward::<1, 1, 0>::PLACED.1);
    assert_eq!(placed.1, 124_608);
}

/// Four sequences of a row each sample every row: `argmax` alone.
#[test]
fn a_step_of_a_row_a_sequence_samples_every_row() {
    assert_eq!(launched::<4, 4, 0>(), ["argmax_bf16"]);
}

/// A step of one sequence's rows samples its last: the sampled row's logits are swapped to
/// the front where the forward wrote them, main's last command of its eight-row tape, and
/// `argmax` reads them there. The output adds nothing to the forward's region.
#[test]
fn a_prefill_step_gathers_its_sampled_row_first() {
    assert_eq!(
        launched::<8, 1, 0>(),
        ["gather_sampled_rows_bf16_specialized", "argmax_bf16"]
    );
    assert_eq!(Region::<8, 1, 0>::PLACED.1, Forward::<8, 1, 0>::PLACED.1);
}

/// A row drawn from its distribution: the step's argmax first, as main encodes it, then the
/// six stages of its sampler, which write the drawn token over the row's argmax. A step with
/// rows it does not sample gathers the sampled ones first, and a step that draws none runs
/// no stage.
#[test]
fn a_drawn_row_is_the_argmax_then_the_samplers_stages() {
    let mut decode = vec!["argmax_bf16"];
    decode.extend(STAGES);
    assert_eq!(launched::<1, 1, 1>(), decode);
    let mut prefill = vec!["gather_sampled_rows_bf16_specialized", "argmax_bf16"];
    prefill.extend(STAGES);
    assert_eq!(launched::<8, 1, 1>(), prefill);
    assert!(
        !launched::<8, 1, 0>()
            .iter()
            .any(|symbol| STAGES.contains(symbol))
    );
}

/// The values the output takes and writes: the logits it reads and the sampled rows' logits,
/// written over the forward's where the gather runs, lie in the forward's region. The tokens,
/// live to its end, lie in the buffer of what the step returns, alone there: four bytes. A
/// step that draws no row holds none of the sampler's own values.
#[test]
fn the_outputs_values_lie_in_the_forwards_region() {
    // One token: the gather does not run, so its value lies nowhere.
    let held = |buffers: [(u64, [u64; 1], bool); 14]| buffers.map(|(_, _, held)| held);
    let greedy = held(Region::<1, 1, 0>::BUFFERS);
    assert_eq!(greedy[..3], [true, true, false]);
    assert!(greedy[3..].iter().all(|held| !held));
    // Of the two that are held, the region holds the logits alone.
    assert_eq!(held(Region::<1, 1, 0>::LAIN)[..3], [true, false, false]);
    assert_eq!(Region::<1, 1, 0>::PLACED.0[0], 26_304);
    assert_eq!(Answer::<1, 1, 0>::PLACED, ([0], 4));
    // Eight rows: the gathered logits lie where the forward's do.
    let prefill = Region::<8, 1, 0>::PLACED.0;
    let greedy = held(Region::<8, 1, 0>::BUFFERS);
    assert_eq!(greedy[..3], [true, true, true]);
    assert!(greedy[3..].iter().all(|held| !held));
    assert_eq!(held(Region::<8, 1, 0>::LAIN)[..3], [true, false, true]);
    assert_eq!(prefill[0], prefill[2]);
    assert_eq!(Answer::<8, 1, 0>::PLACED, ([0], 4));
}

/// A drawn row's values of the sampler's own: its probabilities, each slice's partials, the
/// histograms, the slices' counts and their staged candidates, each live from the launch
/// that writes it to the last that reads it, none over the logits. The tokens lie in the
/// buffer of what the step returns.
#[test]
fn a_drawn_rows_values_are_the_samplers_own() {
    let held = Region::<1, 1, 1>::BUFFERS.map(|(_, _, held)| held);
    // The logits, the tokens, and the five of the sampler that reads the logits in place.
    assert_eq!(held[..3], [true, true, false]);
    assert_eq!(held[3..8], [true; 5]);
    assert_eq!(held[8..], [false; 6]);
    // The region holds each of them but the tokens.
    let lain = Region::<1, 1, 1>::LAIN.map(|(_, _, held)| held);
    assert_eq!(lain[..3], [true, false, false]);
    assert_eq!(lain[3..], held[3..]);
    assert_eq!(Answer::<1, 1, 1>::PLACED, ([0], 4));
    let (placed, end) = Region::<1, 1, 1>::PLACED;
    // What each takes of the region.
    let bytes = [
        C::VOCAB_SIZE * 2,
        0,
        0,
        C::VOCAB_SIZE * 4,
        32 * 3 * 4,
        3 * 2048 * 4,
        32 * 4 * 4,
        32 * 4 * 1024 * 4,
    ];
    for (one, at) in placed[..8].iter().enumerate() {
        for (other, other_at) in placed[..8].iter().enumerate() {
            let apart = at + bytes[one] <= *other_at || other_at + bytes[other] <= *at;
            assert!(one == other || bytes[one] == 0 || bytes[other] == 0 || apart);
        }
    }
    // The region is the larger of the two: the sampler's values end past the forward's.
    assert!(end > Forward::<1, 1, 1>::PLACED.1);
}
