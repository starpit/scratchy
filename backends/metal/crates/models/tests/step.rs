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
/// A step of `ROWS` rows of one sequence of 128 pages.
type W<const ROWS: u64> = Step<ROWS, 1, 128>;
type At<const ROWS: u64> = Chat<C, Dense, W<ROWS>, D>;
type Weave<const ROWS: u64> = Woven<C, W<ROWS>>;
type Region<const ROWS: u64> = llama::Region<C, Dense, Weave<ROWS>, D>;
type Weights = llama::Weights<C, Dense, D>;
type Logits<const ROWS: u64> = llama::Logits<C, Dense, Weave<ROWS>, D>;
type Tokens<const ROWS: u64> = generate::Tokens<Logits<ROWS>, Weave<ROWS>, D>;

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
fn pipelines<const ROWS: u64>(gpu: &Gpu) -> Vec<Pipeline> {
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let mut built: Vec<(Key, Pipeline)> = Vec::new();
    let running = (At::<ROWS>::LAUNCHES.iter())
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

/// A head's lanes turned by its position's angles: lane `i` pairs with lane `i + half`, and
/// the table the kernels read holds each cos and sin in bf16.
fn rope(heads: &[f64], position: usize) -> Vec<f64> {
    let head = C::HEAD_DIM as usize;
    let half = head / 2;
    let mut roped = heads.to_vec();
    for lanes in roped.chunks_exact_mut(head) {
        for pair in 0..half {
            let turn = 1.0 / C::ROPE_THETA.powf(2.0 * pair as f64 / head as f64);
            let (sin, cos) = (position as f64 * turn).sin_cos();
            let (sin, cos) = (kept(sin), kept(cos));
            let (x, y) = (lanes[pair], lanes[pair + half]);
            // The kernel leaves a roped lane rounded to the stream's element.
            (lanes[pair], lanes[pair + half]) = (kept(x * cos - y * sin), kept(y * cos + x * sin));
        }
    }
    roped
}

/// A row's heads as the coded store gives them back: each head coded against its one scale
/// (`scratchy_layers::kv_int8`, the codec's host reference) and decoded.
fn coded(heads: &[f64]) -> Vec<f64> {
    use scratchy_layers::kv_int8::{decode_row, encode_row};
    let (heads, _) = heads.as_chunks::<{ C::HEAD_DIM as usize }>();
    (heads.iter())
        .flat_map(|head| {
            let head: Vec<f32> = head.iter().map(|x| *x as f32).collect();
            let (codes, scale) = encode_row(&head);
            decode_row(&codes, scale)
        })
        .map(f64::from)
        .collect()
}

/// `llama.py` for one sequence, a token a step, as its math: every kernel's output is kept as
/// the device stores it, in bf16, and a row's keys and values are read back from the coded
/// store by every later step.
struct Math<'t> {
    tensors: &'t SafeTensors<'t>,
    /// Each layer's rows so far: a row's keys, then its values, as the store decodes them.
    rows: Vec<Vec<(Vec<f64>, Vec<f64>)>>,
}

impl<'t> Math<'t> {
    fn new(tensors: &'t SafeTensors<'t>) -> Self {
        let rows = vec![Vec::new(); C::NUM_HIDDEN_LAYERS as usize];
        Self { tensors, rows }
    }

    /// The logits of the sequence's next step, which takes `token`.
    fn step(&mut self, token: u32) -> Vec<f64> {
        let tensors = self.tensors;
        let hidden = C::HIDDEN_SIZE as usize;
        let head = C::HEAD_DIM as usize;
        let group = (C::NUM_ATTENTION_HEADS / C::NUM_KEY_VALUE_HEADS) as usize;
        let position = self.rows[0].len();
        let embed = tensor(tensors, "model.embed_tokens.weight");
        let mut stream = embed[token as usize * hidden..][..hidden].to_vec();
        for (layer, rows) in self.rows.iter_mut().enumerate() {
            let of = |name: &str| tensor(tensors, &format!("model.layers.{layer}.{name}.weight"));
            let normed = rmsnorm(&stream, &of("input_layernorm"));
            let queries = rope(&gemm(&of("self_attn.q_proj"), &normed), position);
            let keys = rope(&gemm(&of("self_attn.k_proj"), &normed), position);
            let values = gemm(&of("self_attn.v_proj"), &normed);
            // A query head attends its value head's rows: the ones kept, coded, and its own.
            let mut attended = Vec::with_capacity(hidden);
            for (query, lanes) in queries.chunks_exact(head).enumerate() {
                let of_head = |heads: &[f64]| heads[query / group * head..][..head].to_vec();
                let own = (of_head(&keys), of_head(&values));
                let kept_rows = rows
                    .iter()
                    .map(|(keys, values)| (of_head(keys), of_head(values)));
                let attends: Vec<(Vec<f64>, Vec<f64>)> = kept_rows.chain([own]).collect();
                let scores: Vec<f64> = (attends.iter())
                    .map(|(key, _)| {
                        let dot: f64 = lanes.iter().zip(key).map(|(q, k)| q * k).sum();
                        dot / (head as f64).sqrt()
                    })
                    .collect();
                let most = scores.iter().copied().fold(f64::MIN, f64::max);
                let weights: Vec<f64> = scores.iter().map(|score| (score - most).exp()).collect();
                let total: f64 = weights.iter().sum();
                for lane in 0..head {
                    let mixed: f64 = (weights.iter().zip(&attends))
                        .map(|(weight, (_, value))| weight * value[lane])
                        .sum();
                    attended.push(kept(mixed / total));
                }
            }
            rows.push((coded(&keys), coded(&values)));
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
}

/// The device, holding one sequence at the point of `ROWS` rows a step: its weights, its
/// region, its kinds and the pipelines of a step.
struct Device<const ROWS: u64> {
    gpu: Gpu,
    weights: Buffer<Weights>,
    region: Buffer<Region<ROWS>>,
    held: Held<C, W<ROWS>>,
    pipelines: Vec<Pipeline>,
}

/// How the device's logits stand to the math's: the token it sampled, the math's largest and
/// its lead over the next, the most one logit is off, and all of them against the math's.
struct Stands {
    sampled: usize,
    largest: usize,
    lead: f64,
    off: f64,
    relative: f64,
}

impl<const ROWS: u64> Device<ROWS> {
    fn new(file: &[u8]) -> Self {
        let gpu = Gpu::system().expect("a Metal 4 GPU");
        let mut weights = Buffer::<Weights>::hold::<At<ROWS>>(&gpu).expect("the weights' buffer");
        assert_eq!(Weights::load(&[file], &mut weights), Ok(()));
        let region = Buffer::<Region<ROWS>>::hold::<At<ROWS>>(&gpu).expect("the region");
        let held = Held::<C, W<ROWS>>::hold(&gpu).expect("the kinds' buffers");
        let pipelines = pipelines::<ROWS>(&gpu);
        gpu.wire(&region);
        Self {
            gpu,
            weights,
            region,
            held,
            pipelines,
        }
    }

    /// One step, exactly its point: `tokens`, a row each, from `position` of the sequence,
    /// which holds the rows before them and keeps row `r` at its place of page
    /// `r / PAGE_ROWS`, the pool's page of that number; the last row is sampled. `exact` is
    /// the math's logits at that row.
    fn step(&mut self, tokens: &[u32], position: u32, exact: &[f64]) -> Stands {
        let page_rows = <W<ROWS> as scratchy_target_metal_kernels::Workload>::PAGE_ROWS as u32;
        let rows = ROWS as u32;
        let held = &mut self.held;
        held.tokens.write_ids_ids().copy_from_slice(tokens);
        for row in 0..rows {
            let at = position + row;
            held.positions.write_at_rows()[row as usize] = at;
            held.slots.write_rows_mapping()[row as usize] = at;
            held.blocks.write_pages_table()[(at / page_rows) as usize] = at / page_rows;
        }
        held.blocks.write_used_rows()[0] = position + rows;
        held.sampling.write_rows_indices()[0] = rows - 1;
        held.sampling.write_count_rows()[0] = 1;
        let (pipelines, region, weights, held) =
            (&self.pipelines, &mut self.region, &self.weights, &self.held);
        (self.gpu)
            .step(|on| chat::<C, Dense, W<ROWS>, D>(on, pipelines, region, weights, held))
            .expect("a step");

        // The sampled row's logits are the first: where the forward wrote a lone row's, and
        // where the output's gather swaps the sampled row's to.
        let logits = &self.region.read::<Logits<ROWS>>()[..exact.len()];
        let sampled = self.region.read::<Tokens<ROWS>>()[0] as usize;
        // The device's own largest is what it sampled, the smallest index among equals.
        let most = (logits.iter())
            .map(|logit| logit.to_f64())
            .fold(f64::MIN, f64::max);
        let first = logits.iter().position(|logit| logit.to_f64() == most);
        assert_eq!(Some(sampled), first, "position {position}");

        let mut ranked: Vec<usize> = (0..exact.len()).collect();
        ranked.sort_by(|a, b| exact[*b].total_cmp(&exact[*a]));
        let apart = |of: &dyn Fn(f64, f64) -> f64| -> f64 {
            (logits.iter().zip(exact))
                .map(|(logit, exact)| of(logit.to_f64(), *exact))
                .sum()
        };
        Stands {
            sampled,
            largest: ranked[0],
            lead: exact[ranked[0]] - exact[ranked[1]],
            off: (logits.iter().zip(exact))
                .map(|(logit, exact)| (logit.to_f64() - exact).abs())
                .fold(0.0, f64::max),
            relative: (apart(&|a, b| (a - b) * (a - b)) / apart(&|_, b| b * b)).sqrt(),
        }
    }
}

/// The first token of a sequence, one decode step, for each of several tokens: the device's
/// logits are the forward's math to within what a bf16 stream keeps, and where that math's
/// largest logit leads by more than the device is off, the device samples it.
#[test]
fn a_step_samples_the_token_the_forwards_math_does() {
    let file = checkpoint();
    let tensors = SafeTensors::deserialize(&file).expect("a safetensors file");
    let mut device = Device::<1>::new(&file);
    // `<|im_start|>`, which opens every chat, and tokens across the vocabulary. Each is the
    // first row of the sequence: the step overwrites the one before it.
    let mut decided = 0;
    for token in [1, 28, 198, 504, 2683, 9531, 20001, 49151] {
        let exact = Math::new(&tensors).step(token);
        let stands = device.step(&[token], 0, &exact);
        println!(
            "token {token}: sampled {}, the math's {} (lead {:.3}); the device's logits are off \
             by {:.3} at most, {:.2}% of the math's in all",
            stands.sampled,
            stands.largest,
            stands.lead,
            stands.off,
            100.0 * stands.relative
        );
        // A kernel that read another weight, row or layer leaves logits unlike the math's.
        assert!(stands.relative < 0.05, "token {token}: {}", stands.relative);
        if stands.lead > 2.0 * stands.off {
            assert_eq!(stands.sampled, stands.largest, "token {token}");
            decided += 1;
        }
    }
    assert!(
        decided > 0,
        "no token's largest logit leads by more than the device is off"
    );
}

/// A sequence decoded greedily, a token a step, past its first page: each step ropes its row
/// at its position, keeps it coded, and attends every row before it from the coded store.
///
/// Past the first row the math is no tight reference. A bf16 stream and an int8 store round in
/// steps, so a last-bit difference in a sum moves a rounding: this math's own logits move by
/// 0.9% when its sums are single precision, where the first row's move by 0.004%. The device
/// stands 0.6% to 5.2% from it over the seventeen rows past the first, measured, and samples
/// the math's token at every one. What the bound here still tells apart, each measured the
/// same way at the second row: a kept row the device does not read (56%), one read as zeros
/// (72%), and a rope turned the other way (94%).
#[test]
fn a_sequence_decodes_a_step_a_token_over_its_coded_rows() {
    let file = checkpoint();
    let tensors = SafeTensors::deserialize(&file).expect("a safetensors file");
    let mut device = Device::<1>::new(&file);
    let mut math = Math::new(&tensors);
    // `<|im_start|>`, then each step's own sample: eighteen rows, two past the first page.
    let (mut token, mut decided) = (1, 0);
    let mut sampled = Vec::new();
    for position in 0..18 {
        let exact = math.step(token);
        let stands = device.step(&[token], position, &exact);
        println!(
            "position {position}, token {token}: sampled {}, the math's {} (lead {:.3}); off by \
             {:.3} at most, {:.2}% in all",
            stands.sampled,
            stands.largest,
            stands.lead,
            stands.off,
            100.0 * stands.relative
        );
        assert!(
            stands.relative < 0.2,
            "position {position}: {}",
            stands.relative
        );
        if stands.lead > 2.0 * stands.off {
            assert_eq!(stands.sampled, stands.largest, "position {position}");
            decided += 1;
        }
        token = stands.sampled as u32;
        sampled.push(token);
    }
    // The tokens of ", a local artist who has been working with the same medium for years.
    // She's been": what main at `10100a03ac` writes, greedy, for the prompt `<|im_start|>`
    // alone (`--chat-template "{{ messages[0]['content'] }}"`), on an M5.
    assert_eq!(
        sampled,
        [
            28, 253, 1679, 6949, 617, 553, 719, 1891, 351, 260, 1142, 5641, 327, 929, 30, 2306,
            506, 719
        ]
    );
    assert!(
        decided > 0,
        "no step's largest logit leads by more than the device is off"
    );
}

/// The first rows of a passage as the checkpoint's own tokenizer reads it.
fn passage(rows: usize) -> Vec<u32> {
    const TEXT: &str = "The history of France begins with the Gauls, a Celtic people whom Rome \
                        conquered in the first century before our era. After the fall of the \
                        empire the Franks made a kingdom there, and from it grew the medieval \
                        realm of the Capetian kings, who slowly gathered the great fiefs under \
                        the crown.";
    let root = hf_hub_downloader::cache::default_root();
    let path = hf_hub_downloader::cache::cached_path(&root, REPO, "main", "tokenizer.json")
        .unwrap_or_else(|| panic!("{REPO}: not in the local Hub cache (`scr model pull {REPO}`)"));
    let tokenizer = tokenizers::Tokenizer::from_file(&path).expect("the checkpoint's tokenizer");
    let ids = tokenizer.encode(TEXT, false).expect("the passage's tokens");
    assert!(ids.get_ids().len() >= rows, "the passage is {rows} rows");
    ids.get_ids()[..rows].to_vec()
}

/// Steps of several rows, each exactly its point: eight rows of an empty sequence and the
/// eight after them (the rows attention, over the rows of its own step and the coded ones
/// before), and sixty-four rows of an empty sequence (the matrix unit's prefill attention).
/// Each samples its last row. As for a sequence a token a step, the math is a loose reference
/// here: the device's sampled row stands to it as a decode step's does.
#[test]
fn a_step_of_several_rows_samples_its_last() {
    let file = checkpoint();
    let tensors = SafeTensors::deserialize(&file).expect("a safetensors file");
    let tokens = passage(64);
    // The math's logits at each row of the passage.
    let mut math = Math::new(&tensors);
    let exact: Vec<Vec<f64>> = tokens.iter().map(|token| math.step(*token)).collect();

    let mut decided = 0;
    let mut check = |what: &str, stands: Stands| -> usize {
        println!(
            "{what}: sampled {}, the math's {} (lead {:.3}); off by {:.3} at most, {:.2}% in all",
            stands.sampled,
            stands.largest,
            stands.lead,
            stands.off,
            100.0 * stands.relative
        );
        assert!(stands.relative < 0.2, "{what}: {}", stands.relative);
        if stands.lead > 2.0 * stands.off {
            assert_eq!(stands.sampled, stands.largest, "{what}");
            decided += 1;
        }
        stands.sampled
    };
    // Main at `10100a03ac`, greedy, on an M5, handed the passage's first eight tokens as its
    // whole prompt writes "s", token 99, and handed all sixty-four a line break, token 198:
    // each one step of exactly those rows there too.
    let mut eight = Device::<8>::new(&file);
    assert_eq!(
        check("rows 0 to 7", eight.step(&tokens[..8], 0, &exact[7])),
        99
    );
    check("rows 8 to 15", eight.step(&tokens[8..16], 8, &exact[15]));
    drop(eight);
    let mut prefill = Device::<64>::new(&file);
    assert_eq!(
        check("rows 0 to 63", prefill.step(&tokens, 0, &exact[63])),
        198
    );
    assert!(
        decided > 0,
        "no step's largest logit leads by more than the device is off"
    );
}
