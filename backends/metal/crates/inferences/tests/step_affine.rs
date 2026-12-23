// SPDX-License-Identifier: Apache-2.0
//! Steps of `Chat = llama o Generate` on the device at llama-3.2-1b stored as MLX-affine
//! codes, 4 bits in groups of 64: every weight is read from the checkpoint's own codes, scales
//! and offsets, which the generated loader places as the file holds them.
//!
//! It needs a Metal 4 GPU and the checkpoint in the local Hub cache (`scr model pull`).

use scratchy_models::llama::Llama3_2_1b;
use scratchy_quantizations::MlxAffineB4G64;

#[macro_use]
mod device;

device!(
    Llama3_2_1b,
    MlxAffineB4G64,
    "mlx-community/Llama-3.2-1B-Instruct-4bit"
);

const PROMPT: &str = "The history of France begins with the Gauls,";

/// The clause's ten tokens, as the checkpoint's own tokenizer reads it.
fn prompt() -> Vec<u32> {
    let tokenizer = tokenizers::Tokenizer::from_file(cached("tokenizer.json"))
        .expect("the checkpoint's tokenizer");
    let prompt = tokenizer
        .encode(PROMPT, false)
        .expect("the prompt's tokens");
    assert_eq!(prompt.get_ids().len(), 10);
    prompt.get_ids().to_vec()
}

/// The token sampled at the last of `tokens`, taken `ROWS` rows a step from an empty sequence.
fn taken<const ROWS: u64>(file: &[u8], tokens: &[u32]) -> u32 {
    let mut device = Device::<ROWS>::new(file);
    let mut sampled = 0;
    for (step, rows) in tokens.chunks_exact(ROWS as usize).enumerate() {
        sampled = device.launch(rows, (step * ROWS as usize) as u32);
    }
    sampled
}

/// The clause taken a few rows a step: each step's projections are the wide kernel, which
/// decodes the weight once for the step's rows. Two rows a step and five add into the
/// residual stream where they write it, and after the clause's ten tokens each samples the
/// first token main writes, " who". Its first eight tokens taken four rows a step sample what
/// they do taken a token a step, by the one-row kernels.
#[test]
fn a_few_rows_a_step_sample_what_a_token_a_step_does() {
    let file = checkpoint();
    let prompt = prompt();
    assert_eq!(taken::<2>(&file, &prompt), 889);
    assert_eq!(taken::<5>(&file, &prompt), 889);
    assert_eq!(
        taken::<4>(&file, &prompt[..8]),
        taken::<1>(&file, &prompt[..8])
    );
}

/// Steps of six to sixteen rows on a chip with the matrix unit: each projection is the unit's
/// small tile, which reads the signed codes from device memory, and each add runs with the
/// norm after it. The clause's first eight tokens in one step, a whole tile of eight, sample
/// what they do taken a token a step; and the clause in one step of its ten rows, as main
/// takes it, part of a tile of sixteen, samples the first token main writes.
#[test]
fn several_rows_a_step_sample_what_a_token_a_step_does() {
    let file = checkpoint();
    let prompt = prompt();
    assert_eq!(
        taken::<8>(&file, &prompt[..8]),
        taken::<1>(&file, &prompt[..8])
    );
    assert_eq!(taken::<10>(&file, &prompt), 889);
}

const PASSAGE: &str = "The history of France begins with the Gauls, a Celtic people who \
    settled the land between the Rhine, the Alps and the Pyrenees. Julius Caesar led the Roman \
    legions against them, and after the siege of Alesia the whole of Gaul became a province of \
    Rome, which ruled it for the next five";

/// The passage's 64 tokens, as the checkpoint's own tokenizer reads it.
fn passage(tokenizer: &tokenizers::Tokenizer) -> Vec<u32> {
    let passage = tokenizer
        .encode(PASSAGE, false)
        .expect("the passage's tokens");
    assert_eq!(passage.get_ids().len(), 64);
    passage.get_ids().to_vec()
}

/// The passage's first 24 tokens in one step: past the rows a matvec takes and short of a tile
/// of the matrix unit's, so each projection is the simdgroup matmul, most of them split along
/// their inputs and summed. The step samples what the tokens do taken a token a step, by the
/// one-row kernels.
#[test]
fn rows_past_a_matvecs_sample_what_a_token_a_step_does() {
    let tokenizer = tokenizers::Tokenizer::from_file(cached("tokenizer.json"))
        .expect("the checkpoint's tokenizer");
    let (file, passage) = (checkpoint(), passage(&tokenizer));
    assert_eq!(
        taken::<24>(&file, &passage[..24]),
        taken::<1>(&file, &passage[..24])
    );
}

/// Steps of a tile of the matrix unit's rows and more that are not whole tiles of the int8
/// matmul's: each projection is the unit's matmul over the signed codes, the activations as
/// they are. The passage's first 40 tokens in one step, and 136 tokens in one (the passage
/// twice and its first eight tokens again), where a fifth simdgroup decodes ahead, each
/// sample what the tokens do taken a token a step.
#[test]
fn rows_short_of_whole_int8_tiles_sample_what_a_token_a_step_does() {
    let tokenizer = tokenizers::Tokenizer::from_file(cached("tokenizer.json"))
        .expect("the checkpoint's tokenizer");
    let (file, passage) = (checkpoint(), passage(&tokenizer));
    assert_eq!(
        taken::<40>(&file, &passage[..40]),
        taken::<1>(&file, &passage[..40])
    );
    let long = [&passage[..], &passage[..], &passage[..8]].concat();
    assert_eq!(taken::<136>(&file, &long), taken::<1>(&file, &long));
}

/// A passage of 64 tokens taken in one step, as main takes it: whole tiles of 32 rows on a
/// chip with the matrix unit, so each activation is quantized to int8 once and its
/// projections, and the head, are the unit's int8 matmul over the signed codes. The step
/// samples the first token main at `10100a03ac` writes after the passage, greedy, on an M5
/// (" centuries", the passage handed to it as its whole prompt).
#[test]
fn whole_tiles_of_rows_sample_what_main_writes() {
    let tokenizer = tokenizers::Tokenizer::from_file(cached("tokenizer.json"))
        .expect("the checkpoint's tokenizer");
    let sampled = taken::<64>(&checkpoint(), &passage(&tokenizer));
    assert_eq!(
        tokenizer.decode(&[sampled], false).expect("its text"),
        " centuries"
    );
}

/// A clause as the prompt, a token a step, then each step's own sample, 24 tokens: the text
/// main at `10100a03ac` writes after it, greedy, on an M5, built with
/// `quant/mlx-affine-b4-g64` and handed the clause as its whole prompt
/// (`--chat-template "{{ messages[0]['content'] }}"`, which states no start token). Each
/// step here launches what main's one-row step launches (`tests/forward.rs` pins them): a
/// matvec computes the norm of what it reads and adds into the residual stream it writes.
/// Main takes the clause in one step of ten rows, by its many-row kernels, where this takes
/// it a token a step.
#[test]
fn a_sequence_decodes_what_main_writes() {
    let tokenizer = tokenizers::Tokenizer::from_file(cached("tokenizer.json"))
        .expect("the checkpoint's tokenizer");
    let prompt = prompt();

    let mut device = Device::<1>::new(&checkpoint());
    let (mut token, mut position) = (0, 0);
    for id in prompt {
        token = device.launch(&[id], position);
        position += 1;
    }
    let mut sampled = vec![token];
    while sampled.len() < 24 {
        token = device.launch(&[token], position);
        position += 1;
        sampled.push(token);
    }
    assert_eq!(
        sampled,
        [
            889, 12439, 304, 1148, 374, 1457, 9822, 505, 220, 4728, 18531, 311, 220, 1135, 18531,
            13, 578, 95626, 82, 1051, 264, 1912, 315, 1274
        ]
    );
    assert_eq!(
        tokenizer.decode(&sampled, false).expect("its text"),
        " who lived in what is now France from 800 BC to 50 BC. The Gauls were a group of people"
    );
}
