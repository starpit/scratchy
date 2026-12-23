// SPDX-License-Identifier: Apache-2.0
//! `output!` over `Generate(logits) -> Tokens { tokens = sample(logits, params) }` at
//! smollm2-135m: the kernels the generated output launches after the forward, and where its
//! values lie in the forward's region. Against main at `10100a03ac` on an M5: the `argmax` it
//! encodes after a step's tape, and the gather that is the last command of a prefill tape.

use scratchy_models::llama::Smollm2_135m;
use scratchy_quantizations::Dense;
use scratchy_target_metal_inferences::{generate, llama};
use scratchy_target_metal_kernels::{AppleGpu, Step};

type C = Smollm2_135m;
type D = AppleGpu<17, false>;
type Woven<const TOKENS: u64, const SEQUENCES: u64> =
    scratchy_target_metal_inferences::chat::Woven<C, Step<TOKENS, SEQUENCES, 128>>;
type Forward<const TOKENS: u64, const SEQUENCES: u64> =
    llama::Region<C, Dense, Woven<TOKENS, SEQUENCES>, D>;
type Logits<const TOKENS: u64, const SEQUENCES: u64> =
    llama::Logits<C, Dense, Woven<TOKENS, SEQUENCES>, D>;
type Region<const TOKENS: u64, const SEQUENCES: u64> =
    generate::Region<Logits<TOKENS, SEQUENCES>, Woven<TOKENS, SEQUENCES>, D>;

/// The symbols of the output's launches that run at a step.
fn launched<const TOKENS: u64, const SEQUENCES: u64>() -> Vec<&'static str> {
    (Region::<TOKENS, SEQUENCES>::LAUNCHES.iter())
        .filter(|(runs, _)| *runs)
        .map(|(_, key)| key.symbol)
        .collect()
}

/// One token: the output is the one `argmax` main encodes after its decode tape. It reads the
/// logits where the forward wrote them and writes the token at the region's start, over values
/// of the forward that are dead: the inference's region is the forward's.
#[test]
fn a_decode_step_samples_with_one_argmax() {
    assert_eq!(launched::<1, 1>(), ["argmax_bf16"]);
    let placed = Region::<1, 1>::PLACED;
    assert_eq!(placed.1, Forward::<1, 1>::PLACED.1);
    assert_eq!(placed.1, 124_608);
}

/// Four sequences of a row each sample every row: `argmax` alone.
#[test]
fn a_step_of_a_row_a_sequence_samples_every_row() {
    assert_eq!(launched::<4, 4>(), ["argmax_bf16"]);
}

/// A step of one sequence's rows samples its last: the sampled row's logits are swapped to
/// the front where the forward wrote them, main's last command of its eight-row tape, and
/// `argmax` reads them there. The output adds nothing to the forward's region.
#[test]
fn a_prefill_step_gathers_its_sampled_row_first() {
    assert_eq!(
        launched::<8, 1>(),
        ["gather_sampled_rows_bf16_specialized", "argmax_bf16"]
    );
    assert_eq!(Region::<8, 1>::PLACED.1, Forward::<8, 1>::PLACED.1);
}

/// The values the output takes and writes: the logits it reads, the tokens, live to its end,
/// and the sampled rows' logits, written over the forward's where the gather runs.
#[test]
fn the_outputs_values_lie_in_the_forwards_region() {
    // One token: the gather does not run, so its value lies nowhere.
    let held = |buffers: [(u64, [u64; 1], bool); 3]| buffers.map(|(_, _, held)| held);
    assert_eq!(held(Region::<1, 1>::BUFFERS), [true, true, false]);
    assert_eq!(Region::<1, 1>::PLACED.0, [26_304, 0, 124_608]);
    // Eight rows: the gathered logits lie where the forward's do.
    let prefill = Region::<8, 1>::PLACED.0;
    assert_eq!(held(Region::<8, 1>::BUFFERS), [true, true, true]);
    assert_eq!(prefill[0], prefill[2]);
    assert_eq!(prefill[1], 0);
}
