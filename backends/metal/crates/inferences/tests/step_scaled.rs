// SPDX-License-Identifier: Apache-2.0
//! Steps of `Chat = llama o Generate` on the device at llama-3.2-1b's own checkpoint, whose
//! config scales its rope: the table its positions turn by is the one the kernel that claims
//! it fills. Against what main writes for the same rows.
//!
//! It needs a Metal 4 GPU and the checkpoint in the local Hub cache (`scr model pull`).

use scratchy_models::llama::Llama3_2_1b;
use scratchy_quantizations::Dense;

#[macro_use]
mod device;

device!(Llama3_2_1b, Dense, "meta-llama/Llama-3.2-1B-Instruct");

/// A clause as the prompt, a token a step, then each step's own sample: the 24 tokens main
/// at `10100a03ac` writes after it, greedy, on an M5, handed the clause as its whole prompt
/// (`--chat-template "{{ messages[0]['content'] }}"`, which states no start token): " who
/// inhabited the region from the 5th century BC to the 1st century BC. The Romans conquered
/// the region". The rows turn by the table that stretches the long waves, past the first page.
#[test]
fn a_sequence_decodes_what_main_writes() {
    const PROMPT: &str = "The history of France begins with the Gauls,";
    let tokenizer = tokenizers::Tokenizer::from_file(cached("tokenizer.json"))
        .expect("the checkpoint's tokenizer");
    let prompt = tokenizer
        .encode(PROMPT, false)
        .expect("the prompt's tokens");
    let prompt = prompt.get_ids();
    assert_eq!(prompt.len(), 10);

    let mut device = Device::<1>::new(&checkpoint());
    let (mut token, mut position) = (0, 0);
    for id in prompt {
        token = device.launch(&[*id], position);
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
            889, 70598, 279, 5654, 505, 279, 220, 20, 339, 9478, 18531, 311, 279, 220, 16, 267,
            9478, 18531, 13, 578, 49817, 69912, 279, 5654
        ]
    );
    assert_eq!(
        tokenizer.decode(&sampled, false).expect("its text"),
        " who inhabited the region from the 5th century BC to the 1st century BC. The Romans \
         conquered the region"
    );
}
