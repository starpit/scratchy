// SPDX-License-Identifier: Apache-2.0
//! What the tests of a step that draws its sampled row share: what a test asks of the row,
//! written where the sampler's kernels read it, and the distribution the row's token is
//! checked against, worked on the host from the logits the step wrote.

use super::{C, Device, Logits, Woven};
use scratchy_models::llama::Checkpoint;
use scratchy_target_metal_kernels::sampling::{
    RECORD_KEPT, RECORD_MIN_P, RECORD_TEMPERATURE, RECORD_TOP_K, RECORD_TOP_P, RECORD_UNIFORM,
};
use scratchy_target_metal_kernels::state::{Sampling, SamplingHeld};

/// What a test asks of a row drawn from its distribution: its temperature, the cuts of the
/// distribution (the most tokens kept, none where zero; the mass kept; the least a kept token
/// has of the largest's), the penalties on the tokens of its history (what a logit is scaled
/// toward zero by, and what it falls by for each time its token occurs and for occurring at
/// all), and its uniform.
#[derive(Clone, Copy)]
pub struct Draw {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition: f32,
    pub frequency: f32,
    pub presence: f32,
    pub uniform: f32,
}

/// Ask `draw` of the one row the device's next steps draw, the first of their sampled rows,
/// over a history of `prompt` and `generated`: each value where the sampler's kernels read
/// it, as main's host writes it. A history ends in ids one past the vocabulary's last, which
/// count for no token; a point that reads none holds none, and nothing of one is written.
pub fn ask<const ROWS: u64>(
    device: &mut Device<ROWS>,
    draw: Draw,
    prompt: &[u32],
    generated: &[u32],
) {
    let sampling: &mut SamplingHeld<Woven<ROWS>> = device.held.as_mut();
    let vocabulary = <Sampling<Woven<ROWS>>>::VOCABULARY;
    sampling.write_which_indices()[0] = 0;
    let row = sampling.write_row_state();
    row[RECORD_TEMPERATURE] = draw.temperature.to_bits();
    row[RECORD_TOP_K] = draw.top_k;
    row[RECORD_TOP_P] = draw.top_p.to_bits();
    row[RECORD_MIN_P] = draw.min_p.to_bits();
    row[RECORD_UNIFORM] = draw.uniform.to_bits();
    let most = match draw.top_k {
        0 => CANDIDATES,
        top_k => top_k as usize,
    };
    row[RECORD_KEPT] = most.min(vocabulary as usize) as u32;
    sampling.write_repetition_rows()[0] = draw.repetition;
    sampling.write_frequency_rows()[0] = draw.frequency;
    sampling.write_presence_rows()[0] = draw.presence;
    let pad = std::iter::repeat(vocabulary as i32);
    let ids = prompt.iter().map(|id| *id as i32).chain(pad.clone());
    for (held, id) in sampling.write_prompt_ids().iter_mut().zip(ids) {
        *held = id;
    }
    let ids = generated.iter().map(|id| *id as i32).chain(pad);
    for (held, id) in sampling.write_generated_ids().iter_mut().zip(ids) {
        *held = id;
    }
}

/// The first token of a sequence: "Hi", as main's oracle tokenizes it.
pub const FIRST: u32 = 26843;

/// A request that cuts nothing and penalizes nothing.
pub const WHOLE: Draw = Draw {
    temperature: 1.0,
    top_k: 0,
    top_p: 1.0,
    min_p: 0.0,
    repetition: 1.0,
    frequency: 0.0,
    presence: 0.0,
    uniform: 0.5,
};

/// The candidates a row is drawn among at most: the sampler's own bound.
const CANDIDATES: usize = scratchy_target_metal_kernels::sampling::CANDIDATES as usize;

/// What `draw` leaves of the distribution of `logits`: each token's probability, and those the
/// row is drawn among, largest first. The penalties on the tokens of `history`, in the
/// kernel's own `f32` arithmetic: a logit scaled toward zero by `repetition`, then less
/// `frequency` for each time its token occurs and `presence` once. The softmax at the
/// temperature; the top-k cut, where the request states one, and the min-p floor; the
/// sampler's own bound on what it draws among; and the nucleus, the smallest head of them
/// whose mass is past `top_p` of what the cuts keep, which is the whole row's where the
/// request cuts nothing.
pub struct Left {
    pub probs: Vec<f64>,
    among: Vec<f64>,
}

pub fn left(logits: &[f64], draw: Draw, history: &[u32]) -> Left {
    let mut counts = vec![0u32; logits.len()];
    for id in history {
        counts[*id as usize] += 1;
    }
    let scaled: Vec<f64> = (logits.iter().zip(&counts))
        .map(|(logit, count)| {
            let mut logit = *logit as f32;
            if *count > 0 {
                logit = match logit > 0.0 {
                    true => logit / draw.repetition,
                    false => logit * draw.repetition,
                };
                logit -= draw.frequency * *count as f32 + draw.presence;
            }
            f64::from(logit) / f64::from(draw.temperature)
        })
        .collect();
    let most = scaled.iter().copied().fold(f64::MIN, f64::max);
    let sum: f64 = scaled.iter().map(|v| (v - most).exp()).sum();
    let probs: Vec<f64> = scaled.iter().map(|v| (v - most).exp() / sum).collect();
    let mut among = probs.clone();
    among.sort_by(|a, b| b.total_cmp(a));
    if draw.top_k > 0 {
        among.truncate(draw.top_k as usize);
    }
    let floor = f64::from(draw.min_p) * among[0];
    among.retain(|p| *p >= floor);
    let mass: f64 = among.iter().sum();
    among.truncate(CANDIDATES);
    if draw.top_p < 1.0 {
        let nucleus = f64::from(draw.top_p) * mass;
        let mut running = 0.0;
        let head = (among.iter())
            .position(|p| {
                running += p;
                running > nucleus
            })
            .map_or(among.len(), |last| last + 1);
        among.truncate(head);
    }
    Left { probs, among }
}

impl Left {
    /// How many tokens the row is drawn among.
    pub fn among(&self) -> usize {
        self.among.len()
    }

    /// Whether `token` is where `draw`'s uniform falls: it is as likely as one the row is
    /// drawn among, and the uniform, scaled by their mass, lies between the mass of those
    /// likelier than it and that of those at least as likely, to within what an `f32` sum of
    /// them keeps. Tokens equally likely are in no order, there and at the edge of a cut.
    pub fn falls_on(&self, token: usize, draw: Draw) -> bool {
        let own = self.probs[token];
        let least = self.among.iter().copied().fold(f64::MAX, f64::min);
        let total: f64 = self.among.iter().sum();
        let above: f64 = self.among.iter().filter(|p| **p > own).sum();
        let through: f64 = self.among.iter().filter(|p| **p >= own).sum();
        let target = f64::from(draw.uniform) * total;
        let slack = 1e-4 * total;
        own >= least && above - slack <= target && target <= through + slack
    }
}

/// The sampled row's logits as the step left them: the first of the region's, where the
/// forward wrote a lone row's and where the output's gather swaps the sampled row's to.
pub fn logits<const ROWS: u64>(device: &Device<ROWS>) -> Vec<f64> {
    (device.region.read::<Logits<ROWS>>()[..C::VOCAB_SIZE as usize].iter())
        .map(|logit| logit.to_f64())
        .collect()
}

/// The smallest index of the largest logit: what the step's argmax writes.
pub fn largest(logits: &[f64]) -> usize {
    let most = logits.iter().copied().fold(f64::MIN, f64::max);
    (logits.iter().position(|logit| *logit == most)).expect("a row has a largest logit")
}
