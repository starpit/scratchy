// SPDX-License-Identifier: Apache-2.0
//! A step run over rows its sequence already holds, on the device at smollm2-135m's own
//! checkpoint. A step is exactly its point; where a request has fewer rows left than a rung,
//! the rung's step runs the rows before them too, each written nowhere (its slot is the
//! kernels' write-skip: the row's key is the one the sequence holds). The row it samples is
//! then, bit for bit, the row an exact step samples.
//!
//! It needs a Metal 4 GPU and the checkpoint in the local Hub cache (`scr model pull`).

use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use sha2::{Digest, Sha256};

#[macro_use]
mod device;

device!(
    Smollm2_135m,
    scratchy_quantizations::Dense,
    "HuggingFaceTB/SmolLM2-135M-Instruct"
);

/// The logits of the rows a step of `ROWS` rows samples.
type Logits<const ROWS: u64> = scratchy_target_metal_inferences::llama::Logits<
    C,
    Q,
    scratchy_target_metal_inferences::chat::Woven<C, W<ROWS>>,
    D,
>;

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

/// The token a step sampled, as the inference returns it.
fn sampled<const ROWS: u64>(device: &Device<ROWS>) -> u32 {
    <At<ROWS> as scratchy_target_metal_kernels::Inference>::returned(&device.region).tokens[0]
}

/// `rows` tokens: a passage as the checkpoint's own tokenizer reads it, again and again.
fn passage(rows: usize) -> Vec<u32> {
    const TEXT: &str = "The history of France begins with the Gauls, a Celtic people whom Rome \
                        conquered in the first century before our era. After the fall of the \
                        empire the Franks made a kingdom there, and from it grew the medieval \
                        realm of the Capetian kings, who slowly gathered the great fiefs under \
                        the crown.";
    let tokenizer = tokenizers::Tokenizer::from_file(cached("tokenizer.json"))
        .expect("the checkpoint's tokenizer");
    let ids = tokenizer.encode(TEXT, false).expect("the passage's tokens");
    ids.get_ids().iter().cycle().take(rows).copied().collect()
}

/// At the rung of `ROWS` rows, a sequence that holds `ROWS` rows runs `new` more. Once as a
/// step over the `ROWS - new` rows before them, which samples its last row; once as the first
/// rows of an exact step, which samples that same row of the sequence. The token and the
/// logits of the two are the same bits.
fn over_as_exact<const ROWS: u64>(file: &[u8], new: u32)
where
    Device<ROWS>: Launch,
{
    let rows = ROWS as u32;
    let tokens = passage(2 * ROWS as usize);
    let (held, after) = tokens.split_at(ROWS as usize);

    let mut over = Device::<ROWS>::new(file);
    let first = over.launch(held, 0);
    over.run_over(
        &tokens[new as usize..][..ROWS as usize],
        new,
        rows - new,
        rows - 1,
    );
    let (over_token, over_logits) = (sampled(&over), hashed(&over));
    drop(over);

    let mut exact = Device::<ROWS>::new(file);
    assert_eq!(exact.launch(held, 0), first, "{ROWS} rows held");
    exact.run_over(after, rows, 0, new - 1);
    let (exact_token, exact_logits) = (sampled(&exact), hashed(&exact));

    println!("{ROWS} rows, {new} new: token {over_token}, logits {over_logits}");
    assert_eq!(over_token, exact_token, "{ROWS} rows, {new} new");
    assert_eq!(over_logits, exact_logits, "{ROWS} rows, {new} new");
}

/// At each kind of step: the rows attention of a few rows, the matrix unit's prefill
/// attention at one tile of rows and at several.
#[test]
fn a_step_over_rows_its_sequence_holds_samples_what_an_exact_one_does() {
    let file = checkpoint();
    over_as_exact::<2>(&file, 1);
    over_as_exact::<4>(&file, 3);
    over_as_exact::<8>(&file, 5);
    over_as_exact::<64>(&file, 13);
    over_as_exact::<64>(&file, 63);
    over_as_exact::<512>(&file, 400);
}
