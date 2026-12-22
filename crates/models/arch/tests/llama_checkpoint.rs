// SPDX-License-Identifier: Apache-2.0
//! `checkpoint!` over llama's real configs.
#![cfg(feature = "smollm2-135m")]

use scratchy_models::llama::{Checkpoint, Smollm2_135m};

/// What `configs/llama/smollm2-135m.json` states.
#[test]
fn smollm2_135m_states_its_config() {
    assert_eq!(Smollm2_135m::HIDDEN_SIZE, 576);
    assert_eq!(Smollm2_135m::NUM_ATTENTION_HEADS, 9);
    assert_eq!(Smollm2_135m::NUM_KEY_VALUE_HEADS, 3);
    assert_eq!(Smollm2_135m::NUM_HIDDEN_LAYERS, 30);
    assert_eq!(Smollm2_135m::VOCAB_SIZE, 49152);
    assert_eq!(Smollm2_135m::RMS_NORM_EPS, 1e-5);
    // Its JSON states the integer 100000; the field is a float across the arch.
    assert_eq!(Smollm2_135m::ROPE_THETA, 100000.0);
}

/// Its JSON states no `head_dim`: the arch derives it, 576 / 9.
#[test]
fn smollm2_135m_derives_its_head_dim() {
    assert_eq!(Smollm2_135m::HEAD_DIM, 64);
}

/// `torch_dtype` is `bfloat16`.
#[test]
fn smollm2_135m_stores_bf16() {
    fn elem<C: Checkpoint<Elem = half::bf16>>() {}
    elem::<Smollm2_135m>();
}
