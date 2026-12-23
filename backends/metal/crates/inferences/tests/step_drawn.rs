// SPDX-License-Identifier: Apache-2.0
//! A step that draws its sampled row from the row's distribution, at smollm2-135m on the
//! device: the stages of `shaders/sampling.metal` after the step's argmax, as main encodes
//! them. Each drawn token is checked against the distribution of the logits the step wrote:
//! the softmax at the row's temperature, cut as the request cuts it, and the token the row's
//! uniform falls on among what is left, largest first.
//!
//! Needs a Metal 4 GPU and the checkpoint in the local Hub cache.

use scratchy_models::llama::Smollm2_135m;
use scratchy_quantizations::Dense;

#[macro_use]
mod device;
mod sampled;

use sampled::{Draw, FIRST, WHOLE, ask, largest, left, logits};

device!(Smollm2_135m, Dense, "HuggingFaceTB/SmolLM2-135M-Instruct", drawn: 1);

/// What the kinds of a step are woven with at the point of `ROWS` rows.
type Woven<const ROWS: u64> = scratchy_target_metal_inferences::chat::Woven<C, W<ROWS>>;
/// The forward's logits at that point, which lie in the step's region.
type Logits<const ROWS: u64> =
    scratchy_target_metal_inferences::llama::Logits<C, Q, Woven<ROWS>, D>;

/// A decode step draws its token where the row's uniform falls in the distribution of the
/// logits it wrote: a uniform a step, from the likeliest tokens to the tail. The same uniform
/// falls there again, on that token or one as likely, and the uniforms do not all draw one.
#[test]
fn a_decode_step_draws_where_its_uniform_falls() {
    let file = checkpoint();
    let mut device = Device::<1>::new(&file);
    let mut drawn = Vec::new();
    for uniform in [0.01, 0.25, 0.5, 0.75, 0.95, 0.999] {
        let draw = Draw {
            temperature: 1.5,
            uniform,
            ..WHOLE
        };
        ask(&mut device, draw, &[], &[]);
        let token = device.launch(&[FIRST], 0) as usize;
        let of = left(&logits(&device), draw, &[]);
        assert!(of.falls_on(token, draw), "uniform {uniform}: {token}");
        let again = device.launch(&[FIRST], 0) as usize;
        assert!(of.falls_on(again, draw), "uniform {uniform}: {again}");
        assert_eq!(of.probs[again], of.probs[token], "uniform {uniform}");
        drawn.push(token);
    }
    drawn.dedup();
    assert!(drawn.len() > 1, "every uniform drew {}", drawn[0]);
}

/// A distribution cut to its one likeliest token, by top-k or by a temperature that leaves
/// the rest nothing, draws the token the step's argmax writes, whatever its uniform.
#[test]
fn a_row_cut_to_one_token_draws_its_largest_logit() {
    let file = checkpoint();
    let mut device = Device::<1>::new(&file);
    for uniform in [0.0, 0.5, 0.999] {
        for cut in [
            Draw { top_k: 1, ..WHOLE },
            Draw {
                temperature: 1e-7,
                ..WHOLE
            },
        ] {
            ask(&mut device, Draw { uniform, ..cut }, &[], &[]);
            let token = device.launch(&[FIRST], 0) as usize;
            assert_eq!(token, largest(&logits(&device)), "uniform {uniform}");
        }
    }
}

/// Each cut of the request leaves what the sampler draws among: the top-k tokens, those the
/// min-p floor keeps, and the nucleus of top-p, alone and together.
#[test]
fn a_drawn_row_is_cut_as_its_request_cuts_it() {
    let file = checkpoint();
    let mut device = Device::<1>::new(&file);
    let hot = Draw {
        temperature: 2.0,
        ..WHOLE
    };
    let cuts = [
        Draw { top_k: 8, ..hot },
        Draw { top_p: 0.3, ..hot },
        Draw { min_p: 0.2, ..hot },
        Draw {
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            ..hot
        },
    ];
    for cut in cuts {
        for uniform in [0.05, 0.6, 0.999] {
            let draw = Draw { uniform, ..cut };
            ask(&mut device, draw, &[], &[]);
            let token = device.launch(&[FIRST], 0) as usize;
            let of = left(&logits(&device), draw, &[]);
            assert!(
                of.falls_on(token, draw),
                "top-k {} top-p {} min-p {} uniform {uniform}: {token} of {}",
                cut.top_k,
                cut.top_p,
                cut.min_p,
                of.among()
            );
        }
    }
}

/// A step of several rows draws its last: the sampled row's logits are gathered first, and
/// the token is drawn from them.
#[test]
fn a_step_of_several_rows_draws_its_last() {
    let file = checkpoint();
    let mut device = Device::<8>::new(&file);
    let tokens = [FIRST, 28, 284, 339, 5248, 8916, 288, 963];
    for uniform in [0.05, 0.5, 0.95] {
        let draw = Draw {
            temperature: 1.5,
            uniform,
            ..WHOLE
        };
        ask(&mut device, draw, &[], &[]);
        let token = device.launch(&tokens, 0) as usize;
        let of = left(&logits(&device), draw, &[]);
        assert!(of.falls_on(token, draw), "uniform {uniform}: {token}");
    }
}
