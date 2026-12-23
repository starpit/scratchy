// SPDX-License-Identifier: Apache-2.0
//! One step of `Chat = llama o Generate` on the device, at smollm2-135m's own checkpoint: the
//! generated loader places the weights, the host writes the step's values through the held
//! kinds, the generated inference launches its kernels, and the token and the logits are read
//! where they lie. Against the forward's own math, done here in double precision from the same
//! checkpoint.
//!
//! It needs a Metal 4 GPU and the checkpoint in the local Hub cache (`scr model pull`).

use safetensors::tensor::SafeTensors;
use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use sha2::{Digest, Sha256};

#[macro_use]
mod device;

device!(
    Smollm2_135m,
    scratchy_quantizations::Dense,
    "HuggingFaceTB/SmolLM2-135M-Instruct"
);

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

/// How the device's logits stand to the math's: the token it sampled, the math's largest and
/// its lead over the next, the most one logit is off, and all of them against the math's.
struct Stands {
    sampled: usize,
    largest: usize,
    lead: f64,
    off: f64,
    relative: f64,
}

/// The forward's logits at the point of `ROWS` rows a step, which lie in the step's region.
type Logits<const ROWS: u64> = scratchy_target_metal_inferences::llama::Logits<
    C,
    Q,
    scratchy_target_metal_inferences::chat::Woven<C, W<ROWS>>,
    D,
>;

impl<const ROWS: u64> Device<ROWS> {
    /// One step of `tokens` from `position` of the sequence ([`Device::launch`]), and how the
    /// sampled row's logits stand to `exact`, the math's at that row.
    fn step(&mut self, tokens: &[u32], position: u32, exact: &[f64]) -> Stands {
        let sampled = self.launch(tokens, position) as usize;
        // The sampled row's logits are the first: where the forward wrote a lone row's, and
        // where the output's gather swaps the sampled row's to.
        let logits = &self.region.read::<Logits<ROWS>>()[..exact.len()];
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
    let tokenizer = tokenizers::Tokenizer::from_file(cached("tokenizer.json"))
        .expect("the checkpoint's tokenizer");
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

/// The sha256 of the sampled row's logits, as the device holds them.
fn hashed<const ROWS: u64>(device: &Device<ROWS>) -> String {
    let logits = &device.region.read::<Logits<ROWS>>()[..C::VOCAB_SIZE as usize];
    let bytes: Vec<u8> = (logits.iter())
        .flat_map(|logit| logit.to_bits().to_le_bytes())
        .collect();
    (Sha256::digest(&bytes).iter())
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Main at `10100a03ac` on an M5, greedy from "Hi" (token 26843) as a whole prompt, a row a
/// step: the token each of seventeen steps samples and the sha256 of its logits row, as main's
/// oracle prints them (`metal_o2_logits`, `o2_smollm2_135m`, its first prompt).
const MAINS_ROWS: [(u32, &str); 17] = [
    (
        28,
        "e8bdceb9f84b8924fa8c95e5b34f1f3c5f9355d519d9bbc60228f81c81fee472",
    ),
    (
        284,
        "235e897d8da8abbadc3e198a5ee6af3e0d03c9294f4e2ffc8e9bf6fadd8d7a0f",
    ),
    (
        339,
        "a2d986441688a1446dfc25b659fd33b80f571c39bef37cc1c081a0ef19e25c21",
    ),
    (
        5248,
        "095e48041cf06ae54b881b82ca8bd3936d63907199aeca05ec5f5d86c31d41e0",
    ),
    (
        8916,
        "474fac58d49546c29d43f7295ff5534968e6ab25674724354d86d0e95547d181",
    ),
    (
        288,
        "9099782fdf1281d40ae3793e13d1c69800d49ee0d34ccdf18987c739d6ef6378",
    ),
    (
        963,
        "7a7e84ff3459c112156a01fe4bc729f5429e5e5240ff4a875cea240b0a81c05d",
    ),
    (
        732,
        "856a167bce986df325196dac8e9f8efeb0ddcdad1a3cf9ce3b3a927eec5bc111",
    ),
    (
        346,
        "4461f76ff4254bf0f256fe40be05d50cce33d8de8ce01e3923ca556a6b56431b",
    ),
    (
        3543,
        "8f6737c5dcfab81ac8c2510bb8b494a7824f191d469b0814f1460ca321aa8744",
    ),
    (
        3363,
        "57d982c1e43d2b5cacc84b083bd19b8d315cf9634f002d42824faf6786af7ba3",
    ),
    (
        30,
        "e63a605648f0c66c4dabd0c88d098da8d28edc6898a2832ff5388fb270c58421",
    ),
    (
        198,
        "644eb4980cef9bab8c2646f0bc73fbab7c6bcf6bc7b8004d20e5ee14007d9544",
    ),
    (
        198,
        "5587a31c5fa77c685e07f6ec364df30e43fafcf72dda969e33aab496cae485a4",
    ),
    (
        57,
        "28d66343fbcf182dde6dd0fafcd25afa4fe2e76a41b5032d74a67c099cf3a140",
    ),
    (
        3060,
        "8baf21015ee1f49906a57aa5d2ea3b695725c8573a42ce77325bfbb0b204bdfc",
    ),
    (
        325,
        "5e75cbdc64d7ed15c6df7ed97f14776e12675dc3eb3be8a182bb7e5d84138f5b",
    ),
];

/// The tokens of main's oracle's third prompt.
const MAINS_PROMPT: [u32; 28] = [
    36971, 281, 1296, 1890, 8545, 1701, 260, 6376, 5117, 4461, 981, 260, 1194, 564, 2382, 418,
    21822, 28, 284, 732, 1791, 13739, 43464, 24484, 4566, 281, 1062, 30,
];

/// A step's logits are main's, bit for bit. A row a step, main's forward runs layer 0's add of
/// the embedded row and its norm as one kernel and every later add and norm as a row program,
/// which round apart: seventeen steps of a sequence. And a whole rung of rows is one step
/// there as here: the first eight tokens of a prompt, and sixty-four (the prompt, over again).
/// A prompt of fewer rows than a rung is one step of that rung there too: twenty-eight.
#[test]
fn a_step_writes_the_logits_main_does() {
    let file = checkpoint();
    let mut device = Device::<1>::new(&file);
    let mut token = 26843;
    for (position, (sampled, logits)) in MAINS_ROWS.iter().enumerate() {
        let next = device.launch(&[token], position as u32);
        assert_eq!(
            (next, hashed(&device).as_str()),
            (*sampled, *logits),
            "step {position}"
        );
        token = next;
    }
    drop(device);

    let tokens: Vec<u32> = MAINS_PROMPT.iter().copied().cycle().take(64).collect();
    let mut eight = Device::<8>::new(&file);
    assert_eq!(eight.launch(&tokens[..8], 0), 314);
    assert_eq!(
        hashed(&eight),
        "62900e5b345e8bec903d3a2f716a7444fcf7449cb9d38f5b6de9852316a831e9"
    );
    drop(eight);
    let mut prefill = Device::<64>::new(&file);
    assert_eq!(prefill.launch(&tokens, 0), 5117);
    assert_eq!(
        hashed(&prefill),
        "1af63d37c9faa7d375437b88eb85a883af4d8b70766a0f814c2de828fc83ca53"
    );
    drop(prefill);

    // The prompt's own twenty-eight rows, as a whole prompt, main runs on its rung of 64
    // too, on that rung's kernels, the rows past them left as they lie: here they are no
    // sequence's, written nowhere, on a page the sequence does not hold (the pool's last).
    let mut short = Device::<64>::new(&file);
    let mut rows = MAINS_PROMPT.to_vec();
    rows.resize(64, MAINS_PROMPT[27]);
    short.run_beside(&rows, 0, 0..28, 127, 27);
    let sampled = <At<64> as scratchy_target_metal_kernels::Inference>::returned(&short.answer);
    assert_eq!(sampled.tokens[0], 2);
    assert_eq!(
        hashed(&short),
        "0945899ee1112d3619c4db47dc8cd4293bab80978b56f25ac3898b53eac5eded"
    );
}
