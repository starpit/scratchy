// SPDX-License-Identifier: Apache-2.0
//! A step that draws its sampled row under penalties, at smollm2-135m on the device: the
//! sampler's first stage counts the tokens of the sequence's history, the prompt's and those
//! generated, and moves the logit of each token it counted before the row is drawn. Each
//! drawn token is checked against the distribution of the logits the step wrote, penalized on
//! the host as the kernel penalizes them.
//!
//! Needs a Metal 4 GPU and the checkpoint in the local Hub cache.

use scratchy_models::llama::Smollm2_135m;
use scratchy_quantizations::Dense;

#[macro_use]
mod device;
mod sampled;

use sampled::{Draw, FIRST, WHOLE, ask, largest, left, logits};

device!(Smollm2_135m, Dense, "HuggingFaceTB/SmolLM2-135M-Instruct", drawn: 1, penalized: 1);

/// What the kinds of a step are woven with at the point of `ROWS` rows.
type Woven<const ROWS: u64> = scratchy_target_metal_inferences::chat::Woven<C, W<ROWS>>;
/// The forward's logits at that point, which lie in the step's region.
type Logits<const ROWS: u64> =
    scratchy_target_metal_inferences::llama::Logits<C, Q, Woven<ROWS>, D>;

/// A row cut to its one likeliest token: what it draws is the largest logit its penalties
/// leave.
const TOP: Draw = Draw { top_k: 1, ..WHOLE };

/// The step's two largest logits, by token: the first is what its argmax writes. They differ,
/// so a penalty on the first can put the second above it.
fn two_largest(logits: &[f64]) -> (usize, usize) {
    let first = largest(logits);
    let second = (0..logits.len())
        .filter(|token| *token != first)
        .max_by(|a, b| logits[*a].total_cmp(&logits[*b]))
        .expect("a vocabulary of two tokens");
    assert!(logits[first] > logits[second], "the two largest logits tie");
    (first, second)
}

/// A history under penalties that move nothing leaves the row as a step without one draws
/// it: the largest logit where the row is cut to one token, and where its uniform falls in
/// the whole distribution otherwise.
#[test]
fn a_history_under_no_penalty_leaves_the_draw() {
    let file = checkpoint();
    let mut device = Device::<1>::new(&file);
    ask(&mut device, TOP, &[], &[]);
    let first = device.launch(&[FIRST], 0);
    assert_eq!(first as usize, largest(&logits(&device)));
    ask(&mut device, TOP, &[FIRST, first], &[first, first]);
    assert_eq!(device.launch(&[FIRST], 0), first);
    for uniform in [0.05, 0.5, 0.95] {
        let draw = Draw {
            temperature: 1.5,
            uniform,
            ..WHOLE
        };
        ask(&mut device, draw, &[FIRST, first], &[first, first]);
        let token = device.launch(&[FIRST], 0) as usize;
        let of = left(&logits(&device), draw, &[]);
        assert!(of.falls_on(token, draw), "uniform {uniform}: {token}");
    }
}

/// A repetition penalty scales the logit of each token of the history toward zero, the
/// prompt's tokens and the generated ones alike: the row's likeliest token, once in either,
/// is no longer what a row cut to one token draws, and a row drawn from the whole
/// distribution falls where its uniform does among the penalized logits.
#[test]
fn a_repetition_penalty_scales_the_logits_of_the_history() {
    let file = checkpoint();
    let mut device = Device::<1>::new(&file);
    ask(&mut device, TOP, &[], &[]);
    device.launch(&[FIRST], 0);
    let (first, second) = two_largest(&logits(&device));
    let harsh = Draw {
        repetition: 100.0,
        ..TOP
    };
    for (prompt, generated) in [
        (&[first as u32][..], &[][..]),
        (&[][..], &[first as u32][..]),
    ] {
        ask(&mut device, harsh, prompt, generated);
        let token = device.launch(&[FIRST], 0) as usize;
        let of = left(&logits(&device), harsh, &[first as u32]);
        assert!(of.falls_on(token, harsh), "{token}");
        assert_eq!(of.probs[token], of.probs[second], "{token}");
        assert_ne!(token, first);
    }
    let history = [first as u32, second as u32, second as u32];
    for uniform in [0.05, 0.5, 0.95] {
        let draw = Draw {
            temperature: 1.5,
            repetition: 1.3,
            uniform,
            ..WHOLE
        };
        ask(&mut device, draw, &history[..1], &history[1..]);
        let token = device.launch(&[FIRST], 0) as usize;
        let of = left(&logits(&device), draw, &history);
        assert!(
            of.falls_on(token, draw),
            "uniform {uniform}: {token} of {}",
            of.among()
        );
    }
}

/// A frequency penalty lowers a token's logit once for each time the history holds it, and a
/// presence penalty once for holding it at all. With half the gap between the two largest
/// logits as the frequency penalty, the largest stays the row's token where the history holds
/// it once and is not where it holds it four times; the same as a presence penalty leaves it
/// however often it occurs, and three halves of the gap does not. What a step counted is
/// gone by the next: the history of one occurrence is asked again after that of four, and
/// draws as it did.
#[test]
fn frequency_counts_each_occurrence_and_presence_one() {
    let file = checkpoint();
    let mut device = Device::<1>::new(&file);
    ask(&mut device, TOP, &[], &[]);
    device.launch(&[FIRST], 0);
    let row = logits(&device);
    let (first, _) = two_largest(&row);
    let gap = {
        let (first, second) = two_largest(&row);
        (row[first] - row[second]) as f32
    };
    let once = [first as u32];
    let four = [first as u32; 4];
    let frequency = Draw {
        frequency: gap / 2.0,
        ..TOP
    };
    let presence = Draw {
        presence: gap / 2.0,
        ..TOP
    };
    let heavy = Draw {
        presence: gap * 1.5,
        ..TOP
    };
    let asked: [(Draw, &[u32], &[u32], bool); 7] = [
        (frequency, &once, &[], true),
        (frequency, &four[..1], &four[1..], false),
        (frequency, &[], &once, true),
        (presence, &four[..2], &four[2..], true),
        (heavy, &once, &[], false),
        (heavy, &[], &four, false),
        (presence, &[], &once, true),
    ];
    for (draw, prompt, generated, stays) in asked {
        ask(&mut device, draw, prompt, generated);
        let token = device.launch(&[FIRST], 0) as usize;
        let history = [prompt, generated].concat();
        let of = left(&logits(&device), draw, &history);
        assert!(
            of.falls_on(token, draw),
            "frequency {} presence {} over {} occurrences: {token}",
            draw.frequency,
            draw.presence,
            history.len()
        );
        assert_eq!(
            token == first,
            stays,
            "frequency {} presence {} over {} occurrences: {token}",
            draw.frequency,
            draw.presence,
            history.len()
        );
    }
}
