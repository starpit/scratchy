// SPDX-License-Identifier: Apache-2.0
//! One step of `Chat = llama o Generate` on the device, at smollm2-135m's own checkpoint: the
//! generated loader places the weights, the host writes the step's values through the held
//! kinds, the generated inference launches its kernels, and the token and the logits are read
//! where they lie. Against the forward's own math, done here in double precision from the same
//! checkpoint.
//!
//! It needs a Metal 4 GPU and the checkpoint in the local Hub cache (`scr model pull`).

use std::path::Path;

use safetensors::tensor::SafeTensors;
use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_quantizations::Dense;
use scratchy_target_metal_kernels::bake::bake;
use scratchy_target_metal_kernels::launch::{Buffer, Gpu, Pipeline};
use scratchy_target_metal_kernels::{AppleGpu, Key, Step};
use scratchy_target_metal_models::chat::{Chat, Held, Woven, chat};
use scratchy_target_metal_models::{generate, llama};

type C = Smollm2_135m;
type D = AppleGpu<17, false>;
/// A step of one row of one sequence of 128 pages.
type W = Step<1, 1, 128>;
type At = Chat<C, Dense, W, D>;
type Weave = Woven<C, W>;
type Region = llama::Region<C, Dense, Weave, D>;
type Weights = llama::Weights<C, Dense, D>;
type Logits = llama::Logits<C, Dense, Weave, D>;
type Tokens = generate::Tokens<Logits, Weave, D>;

const REPO: &str = "HuggingFaceTB/SmolLM2-135M-Instruct";

/// The checkpoint's one file, from the local Hub cache.
fn checkpoint() -> Vec<u8> {
    let root = hf_hub_downloader::cache::default_root();
    let path = hf_hub_downloader::cache::cached_path(&root, REPO, "main", "model.safetensors")
        .unwrap_or_else(|| panic!("{REPO}: not in the local Hub cache (`scr model pull {REPO}`)"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The pipeline of each launch of the step that runs, in order: each distinct kernel is baked
/// and built once, and its launches share it.
fn pipelines(gpu: &Gpu) -> Vec<Pipeline> {
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let mut built: Vec<(Key, Pipeline)> = Vec::new();
    let running = (At::LAUNCHES.iter())
        .flat_map(|body| body.iter())
        .filter(|(runs, _)| *runs);
    running
        .map(
            |(_, key)| match built.iter().find(|(seen, _)| seen == key) {
                Some((_, pipeline)) => pipeline.clone(),
                None => {
                    let metallib = bake(key, scratch).expect("the kernel's metallib");
                    let pipeline = gpu.pipeline(&metallib, key).expect("its pipeline");
                    built.push((*key, pipeline.clone()));
                    pipeline
                }
            },
        )
        .collect()
}

/// A tensor of the checkpoint, widened.
fn tensor(tensors: &SafeTensors, name: &str) -> Vec<f64> {
    let tensor = tensors.tensor(name).expect("the checkpoint has the tensor");
    let (entries, _) = tensor.data().as_chunks::<2>();
    (entries.iter())
        .map(|bits| half::bf16::from_bits(u16::from_ne_bytes(*bits)).to_f64())
        .collect()
}

/// What a bf16 value keeps of `x`: a kernel's output is stored as one.
fn kept(x: f64) -> f64 {
    half::bf16::from_f64(x).to_f64()
}

/// `w · x`, a row of `w` an output, before it is stored.
fn products(w: &[f64], x: &[f64]) -> Vec<f64> {
    w.chunks_exact(x.len())
        .map(|row| row.iter().zip(x).map(|(w, x)| w * x).sum())
        .collect()
}

/// `w · x` as a kernel of its own leaves it.
fn gemm(w: &[f64], x: &[f64]) -> Vec<f64> {
    products(w, x).into_iter().map(kept).collect()
}

fn rmsnorm(x: &[f64], gain: &[f64]) -> Vec<f64> {
    let mean = x.iter().map(|x| x * x).sum::<f64>() / x.len() as f64;
    let scale = 1.0 / (mean + C::RMS_NORM_EPS).sqrt();
    x.iter()
        .zip(gain)
        .map(|(x, gain)| kept(x * scale * gain))
        .collect()
}

/// `llama.py` for one token at position zero of an empty sequence: the rope turns nothing, and
/// the row attends its own key alone, so each query head takes its value head's values. Each
/// kernel's output is kept as the device stores it, in bf16.
fn logits_of(tensors: &SafeTensors, token: u32) -> Vec<f64> {
    let hidden = C::HIDDEN_SIZE as usize;
    let head = C::HEAD_DIM as usize;
    let group = (C::NUM_ATTENTION_HEADS / C::NUM_KEY_VALUE_HEADS) as usize;
    let embed = tensor(tensors, "model.embed_tokens.weight");
    let mut stream = embed[token as usize * hidden..][..hidden].to_vec();
    for layer in 0..C::NUM_HIDDEN_LAYERS {
        let of = |name: &str| tensor(tensors, &format!("model.layers.{layer}.{name}.weight"));
        let normed = rmsnorm(&stream, &of("input_layernorm"));
        let values = gemm(&of("self_attn.v_proj"), &normed);
        let attended: Vec<f64> = (0..C::NUM_ATTENTION_HEADS as usize)
            .flat_map(|query| values[query / group * head..][..head].to_vec())
            .collect();
        let projected = gemm(&of("self_attn.o_proj"), &attended);
        (stream.iter_mut().zip(projected)).for_each(|(x, y)| *x = kept(*x + y));
        let normed = rmsnorm(&stream, &of("post_attention_layernorm"));
        // One kernel gates and multiplies: the two products are not stored between.
        let gate = products(&of("mlp.gate_proj"), &normed);
        let up = products(&of("mlp.up_proj"), &normed);
        let gated: Vec<f64> = (gate.iter().zip(up))
            .map(|(gate, up)| kept(gate / (1.0 + (-gate).exp()) * up))
            .collect();
        let down = gemm(&of("mlp.down_proj"), &gated);
        (stream.iter_mut().zip(down)).for_each(|(x, y)| *x = kept(*x + y));
    }
    // The head is the embedding table: the checkpoint ties them.
    gemm(
        &embed,
        &rmsnorm(&stream, &tensor(tensors, "model.norm.weight")),
    )
}

/// The first token of a sequence, one decode step, for each of several tokens: the device's
/// logits are the forward's math to within what a bf16 stream keeps, and where that math's
/// largest logit leads by more than the device is off, the device samples it.
#[test]
fn a_step_samples_the_token_the_forwards_math_does() {
    let file = checkpoint();
    let tensors = SafeTensors::deserialize(&file).expect("a safetensors file");
    let mut gpu = Gpu::system().expect("a Metal 4 GPU");
    let mut weights = Buffer::<Weights>::hold::<At>(&gpu).expect("the weights' buffer");
    assert_eq!(Weights::load(&[&file], &mut weights), Ok(()));
    let mut region = Buffer::<Region>::hold::<At>(&gpu).expect("the region");
    let mut held = Held::<C, W>::hold(&gpu).expect("the kinds' buffers");
    let pipelines = pipelines(&gpu);
    gpu.wire(&region);

    // `<|im_start|>`, which opens every chat, and tokens across the vocabulary.
    let mut decided = 0;
    for token in [1, 28, 198, 504, 2683, 9531, 20001, 49151] {
        // The step: the token at position zero, kept at the first row of the sequence's first
        // page, which is the pool's first; the sequence then holds that one row, and it is
        // sampled.
        held.tokens.write_ids_ids()[0] = token;
        held.positions.write_at_rows()[0] = 0;
        held.slots.write_rows_mapping()[0] = 0;
        held.blocks.write_pages_table()[0] = 0;
        held.blocks.write_used_rows()[0] = 1;
        held.sampling.write_rows_indices()[0] = 0;
        held.sampling.write_count_rows()[0] = 1;
        gpu.step(|on| chat::<C, Dense, W, D>(on, &pipelines, &mut region, &weights, &held))
            .expect("a step");

        let exact = logits_of(&tensors, token);
        let mut ranked: Vec<usize> = (0..exact.len()).collect();
        ranked.sort_by(|a, b| exact[*b].total_cmp(&exact[*a]));
        let lead = exact[ranked[0]] - exact[ranked[1]];
        let logits = region.read::<Logits>();
        let sampled = region.read::<Tokens>()[0] as usize;
        let apart = |of: &dyn Fn(f64, f64) -> f64| -> f64 {
            (logits.iter().zip(&exact))
                .map(|(logit, exact)| of(logit.to_f64(), *exact))
                .sum()
        };
        let relative = (apart(&|a, b| (a - b) * (a - b)) / apart(&|_, b| b * b)).sqrt();
        let off = (logits.iter().zip(&exact))
            .map(|(logit, exact)| (logit.to_f64() - exact).abs())
            .fold(0.0, f64::max);
        println!(
            "token {token}: sampled {sampled}, the math's {} then {} (lead {lead:.3}); the \
             device's logits are off by {off:.3} at most, {:.2}% of the math's in all",
            ranked[0],
            ranked[1],
            100.0 * relative
        );
        // The device's own largest is what it sampled, the smallest index among equals.
        let largest = logits
            .iter()
            .map(|logit| logit.to_f64())
            .fold(f64::MIN, f64::max);
        let first = logits.iter().position(|logit| logit.to_f64() == largest);
        assert_eq!(Some(sampled), first, "token {token}");
        // A kernel that read another weight, row or layer leaves logits unlike the math's.
        assert!(relative < 0.05, "token {token}: {relative}");
        if lead > 2.0 * off {
            assert_eq!(sampled, ranked[0], "token {token}");
            decided += 1;
        }
    }
    assert!(
        decided > 0,
        "no token's largest logit leads by more than the device is off"
    );
}
