// SPDX-License-Identifier: Apache-2.0
//! A step run over rows beside a request's own, on the device at smollm2-135m's own
//! checkpoint. A step is exactly its point; where a request has fewer rows left than a rung,
//! the rung's step runs rows beside them too, each written nowhere (its slot is the kernels'
//! write-skip): the rows the sequence holds before them, whose keys are the stored ones, and
//! past them rows that are no sequence's, on a page the sequence does not hold. The row it
//! samples is then, bit for bit, the row an exact step samples.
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

/// A page of the pool no sequence here holds: its last.
const APART: u32 = 127;

/// At the rung of `ROWS` rows, a sequence that holds `ROWS` rows runs `own` more, the step's
/// rows from `before` rows before them. Once with the rows past them no sequence's, each the
/// last one's token; once as the first rows of an exact step, which samples that same row of
/// the sequence. The token and the logits of the two are the same bits. With no row before
/// them and none held, the sequence's first rows: and then a whole step after them samples
/// the same on both, so what the short step kept of its own rows is what the exact one kept.
fn beside_as_exact<const ROWS: u64>(file: &[u8], held: u32, before: u32, own: u32)
where
    Device<ROWS>: Launch,
{
    assert!(before <= held && [0, ROWS as u32].contains(&held));
    let tokens = passage(3 * ROWS as usize);
    let (first, new) = ((held - before) as usize, held as usize);
    let mut step = tokens[first..][..ROWS as usize].to_vec();
    step[(before + own) as usize..].fill(tokens[new + own as usize - 1]);

    let mut short = Device::<ROWS>::new(file);
    let mut exact = Device::<ROWS>::new(file);
    if held > 0 {
        let sampled = short.launch(&tokens[..new], 0);
        assert_eq!(exact.launch(&tokens[..new], 0), sampled, "{ROWS} rows held");
    }
    short.run_beside(
        &step,
        first as u32,
        before..before + own,
        APART,
        before + own - 1,
    );
    exact.run_over(&tokens[new..][..ROWS as usize], held, 0, own - 1);
    let (token, logits) = (sampled(&short), hashed(&short));
    println!("{ROWS} rows, {before} before {own}: token {token}, logits {logits}");
    assert_eq!(token, sampled(&exact), "{ROWS} rows, {before} before {own}");
    assert_eq!(logits, hashed(&exact), "{ROWS} rows, {before} before {own}");

    let after = &tokens[new + own as usize..][..ROWS as usize];
    let then = short.launch(after, held + own);
    assert_eq!(exact.launch(after, held + own), then, "the step after");
    assert_eq!(hashed(&short), hashed(&exact), "the step after");
}

/// At each kind of step, at a sequence's start and after rows it holds.
#[test]
fn a_step_of_rows_past_its_sequences_last_samples_what_an_exact_one_does() {
    let file = checkpoint();
    beside_as_exact::<2>(&file, 0, 0, 1);
    beside_as_exact::<8>(&file, 0, 0, 5);
    beside_as_exact::<8>(&file, 8, 2, 3);
    beside_as_exact::<64>(&file, 0, 0, 28);
    beside_as_exact::<64>(&file, 0, 0, 37);
    beside_as_exact::<64>(&file, 64, 24, 17);
    beside_as_exact::<512>(&file, 0, 0, 100);
}
