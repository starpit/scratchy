// SPDX-License-Identifier: Apache-2.0
//! A step that scores what it samples, `ChatScored = llama o Scored`, at smollm2-135m on the
//! device: `shaders/logprobs.metal` after the step's sample, as main encodes it. Each score is
//! checked against the logits the step wrote: their log-softmax, done here in double
//! precision, at the sampled token and at the row's most likely tokens, and each one's rank.
//!
//! Needs a Metal 4 GPU and the checkpoint in the local Hub cache.

use scratchy_models::llama::Smollm2_135m;
use scratchy_quantizations::Dense;
use scratchy_target_metal_kernels::Inference;
use scratchy_target_metal_kernels::logprobs::{SLOTS, TOP};

#[macro_use]
mod device;
mod sampled;

use sampled::{Draw, FIRST, WHOLE, ask, largest, left, logits};

device!(
    Smollm2_135m,
    Dense,
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    drawn: 1,
    penalized: 0,
    of: chat_scored::ChatScored
);

/// What the kinds of a step are woven with at the point of `ROWS` rows.
type Woven<const ROWS: u64> = scratchy_target_metal_inferences::chat_scored::Woven<C, W<ROWS>>;
/// The forward's logits at that point, which lie in the step's region.
type Logits<const ROWS: u64> =
    scratchy_target_metal_inferences::llama::Logits<C, Q, Woven<ROWS>, D>;
/// A slot of a row's scores: a token, its log-probability and its rank.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Slot {
    token: u32,
    logprob: f64,
    rank: u32,
}

/// The row's scores as the step wrote them, read as the inference returns them: the sampled
/// token's slot, then the top ones.
fn scores(device: &Device<1>) -> Vec<Slot> {
    let returned = At::<1>::returned(&device.answer);
    (0..SLOTS as usize)
        .map(|slot| Slot {
            token: returned.top_tokens[slot],
            logprob: f64::from(returned.top_logprobs[slot]),
            rank: returned.top_ranks[slot],
        })
        .collect()
}

/// What the scores of `logits` are at the sampled `token`: its slot, then the `TOP` most
/// likely tokens, the likeliest first and the smaller id first among equals, each at its
/// place in that order. The sampled token's rank is one more than the logits above its own.
fn expected(logits: &[f64], token: usize) -> Vec<Slot> {
    let most = logits.iter().copied().fold(f64::MIN, f64::max);
    let log_sum = most + (logits.iter().map(|x| (x - most).exp()).sum::<f64>()).ln();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b)));
    let above = logits.iter().filter(|x| **x > logits[token]).count();
    let sampled = Slot {
        token: token as u32,
        logprob: logits[token] - log_sum,
        rank: above as u32 + 1,
    };
    let top = (order.iter().take(TOP as usize).enumerate()).map(|(place, id)| Slot {
        token: *id as u32,
        logprob: logits[*id] - log_sum,
        rank: place as u32 + 1,
    });
    std::iter::once(sampled).chain(top).collect()
}

/// The scores the step wrote are those of the logits it wrote, at the token it sampled.
fn check(device: &Device<1>, why: &str) -> Slot {
    let token = At::<1>::returned(&device.answer).tokens[0];
    let (wrote, of) = (scores(device), expected(&logits(device), token as usize));
    assert_eq!(wrote.len(), of.len());
    for (slot, (wrote, of)) in wrote.iter().zip(&of).enumerate() {
        assert_eq!(
            (wrote.token, wrote.rank),
            (of.token, of.rank),
            "{why}: slot {slot}"
        );
        assert!(
            (wrote.logprob - of.logprob).abs() < 1e-4,
            "{why}: slot {slot}: {} for {}",
            wrote.logprob,
            of.logprob
        );
    }
    wrote[0]
}

/// A step that takes its row's largest logit scores it first of its row, and as the first of
/// the row's most likely tokens.
#[test]
fn a_step_scores_the_largest_logit_it_takes() {
    let file = checkpoint();
    let mut device = Device::<1>::new(&file);
    ask(&mut device, Draw { top_k: 1, ..WHOLE }, &[], &[]);
    let mut token = FIRST;
    for position in 0..4 {
        let returned = device.launch(&[token], position);
        let sampled = check(&device, "largest");
        assert_eq!(sampled.token, returned);
        assert_eq!(sampled.token as usize, largest(&logits(&device)));
        assert_eq!(sampled.rank, 1);
        assert_eq!(sampled, scores(&device)[1]);
        token = sampled.token;
    }
}

/// A step that draws its token scores the token it drew, at its rank in the row: uniforms
/// from the likeliest tokens to the tail, which do not all draw the row's largest logit.
#[test]
fn a_step_scores_the_token_it_draws() {
    let file = checkpoint();
    let mut device = Device::<1>::new(&file);
    let mut ranks = Vec::new();
    for uniform in [0.01, 0.5, 0.95, 0.999] {
        let draw = Draw {
            temperature: 1.5,
            uniform,
            ..WHOLE
        };
        ask(&mut device, draw, &[], &[]);
        let returned = device.launch(&[FIRST], 0);
        let sampled = check(&device, "drawn");
        assert_eq!(sampled.token, returned);
        let of = left(&logits(&device), draw, &[]);
        assert!(
            of.falls_on(sampled.token as usize, draw),
            "uniform {uniform}: {} of {}",
            sampled.token,
            of.among()
        );
        ranks.push(sampled.rank);
    }
    assert!(
        ranks.iter().any(|rank| *rank > 1),
        "every uniform drew the largest"
    );
}
