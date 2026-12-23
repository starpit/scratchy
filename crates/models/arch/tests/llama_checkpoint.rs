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

/// Its JSON states `rope_scaling: null`: no frequency is scaled, a factor of 1. A config that
/// states a `llama3` scaling has its `factor`.
#[test]
fn rope_scaling_is_its_factor() {
    assert_eq!(Smollm2_135m::ROPE_SCALING, 1.0);
    #[cfg(feature = "llama-3.2-1b")]
    assert_eq!(scratchy_models::llama::Llama3_2_1b::ROPE_SCALING, 32.0);
}

/// `torch_dtype` is `bfloat16`.
#[test]
fn smollm2_135m_stores_bf16() {
    fn elem<C: Checkpoint<Elem = half::bf16>>() {}
    elem::<Smollm2_135m>();
}

/// A config read at run time states a field as the checkpoint's own does, field by field:
/// its own config states every field alike, and one that restates a field states that one
/// otherwise and no other.
#[test]
fn a_config_read_at_run_time_states_a_field_as_the_checkpoints_own_does() {
    let own: serde_json::Value =
        serde_json::from_str(include_str!("../configs/llama/smollm2-135m.json")).expect("JSON");
    assert!(Smollm2_135m::is_hidden_size(&own));
    assert!(Smollm2_135m::is_bos_token_id(&own));
    assert!(Smollm2_135m::is_rope_scaling(&own));
    assert!(Smollm2_135m::is_head_dim(&own));

    let mut instruct = own.clone();
    instruct["bos_token_id"] = serde_json::json!(1);
    assert!(!Smollm2_135m::is_bos_token_id(&instruct));
    assert!(Smollm2_135m::is_hidden_size(&instruct));

    // A field the config leaves to the arch is this checkpoint's where the fields the arch
    // derives it from are, or where the config states the value the arch derives.
    let mut heads = own.clone();
    heads["num_attention_heads"] = serde_json::json!(18);
    assert!(!Smollm2_135m::is_head_dim(&heads));
    heads["head_dim"] = serde_json::json!(64);
    assert!(Smollm2_135m::is_head_dim(&heads));

    // A nested `text_config` states a field its top level does not.
    let mut nested = own.clone();
    let hidden = nested
        .as_object_mut()
        .and_then(|top| top.remove("hidden_size"));
    nested["text_config"] = serde_json::json!({ "hidden_size": hidden });
    assert!(Smollm2_135m::is_hidden_size(&nested));
}

#[test]
fn the_build_selects_each_config_under_its_feature() {
    // The hidden size of each checkpoint the build selects.
    let mut hidden: Vec<u64> = Vec::new();
    macro_rules! selected {
        ($checkpoint:ty) => {
            hidden.push(<$checkpoint as Checkpoint>::HIDDEN_SIZE);
        };
    }
    scratchy_models::llama::checkpoints! { selected! {} }
    assert_eq!(hidden, [Smollm2_135m::HIDDEN_SIZE]);
}
