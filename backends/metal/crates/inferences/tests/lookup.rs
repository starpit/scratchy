// SPDX-License-Identifier: Apache-2.0
//! The config lookup: `Inference::is` says whether a `config.json` read at run time is an
//! instantiation's, which is what loading a checkpoint matches over the build's instantiations
//! by. It compares the fields the inference reads of a checkpoint, and the quant the config
//! states, with what the checkpoint's own config and the preset state.
//!
//! Each config here is a checked-in checkpoint's own (`configs/llama/`), or that with one
//! field restated.

use scratchy_models::llama::{Llama3_2_1b, Smollm2_135m};
use scratchy_quantizations::{Dense, MlxAffineB4G64};
use scratchy_target_metal_inferences::chat::Chat;
use scratchy_target_metal_kernels::{AppleGpu, Inference, Step};
use serde_json::{Value, json};

type At<C, Q> = Chat<C, Q, Step<1, 1, 1, 128, 2048, 0, 0>, AppleGpu<17, false>>;

const SMOLLM2_135M: &str =
    include_str!("../../../../../crates/models/arch/configs/llama/smollm2-135m.json");
const LLAMA_3_2_1B: &str =
    include_str!("../../../../../crates/models/arch/configs/llama/llama-3.2-1b.json");

fn config(text: &str) -> Value {
    serde_json::from_str(text).expect("a checked-in config is JSON")
}

/// A config with one field restated.
fn restating(text: &str, field: &str, stated: Value) -> Value {
    let mut config = config(text);
    config[field] = stated;
    config
}

/// A checkpoint's own config is its instantiation's, and no other checkpoint's.
#[test]
fn a_checkpoints_own_config_is_its_instantiations() {
    assert!(At::<Smollm2_135m, Dense>::is(&config(SMOLLM2_135M)));
    assert!(At::<Llama3_2_1b, Dense>::is(&config(LLAMA_3_2_1B)));
    assert!(!At::<Smollm2_135m, Dense>::is(&config(LLAMA_3_2_1B)));
    assert!(!At::<Llama3_2_1b, Dense>::is(&config(SMOLLM2_135M)));
}

/// A field the inference does not read may be stated otherwise, or beside the checkpoint's
/// own: SmolLM2-135M-Instruct states its own token ids, a `pad_token_id` and an `mlp_bias`,
/// and is the forward SmolLM2-135M is.
#[test]
fn a_field_the_inference_does_not_read_does_not_tell_checkpoints_apart() {
    for (field, stated) in [
        ("bos_token_id", json!(1)),
        ("eos_token_id", json!(2)),
        ("pad_token_id", json!(2)),
        ("mlp_bias", json!(false)),
    ] {
        let config = restating(SMOLLM2_135M, field, stated);
        assert!(At::<Smollm2_135m, Dense>::is(&config), "{field}");
    }
}

/// A field the inference reads tells checkpoints apart: a shape, a number its kernels are
/// built with, the positions its rope table has, a fact a weight is tied under, and a field
/// another is derived from.
#[test]
fn a_field_the_inference_reads_tells_checkpoints_apart() {
    for (field, stated) in [
        ("hidden_size", json!(1152)),
        ("num_hidden_layers", json!(29)),
        ("intermediate_size", json!(1537)),
        ("vocab_size", json!(49153)),
        ("num_key_value_heads", json!(9)),
        ("num_attention_heads", json!(18)),
        ("rms_norm_eps", json!(1e-6)),
        ("rope_theta", json!(10000.0)),
        ("max_position_embeddings", json!(2048)),
        ("rope_scaling", json!({ "factor": 32.0 })),
        ("tie_word_embeddings", json!(false)),
        ("head_dim", json!(32)),
    ] {
        let config = restating(SMOLLM2_135M, field, stated);
        assert!(!At::<Smollm2_135m, Dense>::is(&config), "{field}");
    }
}

/// A field the checkpoint's own config leaves to the arch may be stated, as the arch's
/// value: a head's lanes are the hidden size over the heads.
#[test]
fn a_derived_field_may_be_stated_as_the_arch_derives_it() {
    let config = restating(SMOLLM2_135M, "head_dim", json!(64));
    assert!(At::<Smollm2_135m, Dense>::is(&config));
}

/// A config states its quant, which is the preset's whose block states the same: a dense
/// checkpoint states none.
#[test]
fn a_config_states_its_quant() {
    let block = json!({ "bits": 4, "group_size": 64 });
    for stating in ["quantization", "quantization_config"] {
        let config = restating(LLAMA_3_2_1B, stating, block.clone());
        assert!(At::<Llama3_2_1b, MlxAffineB4G64>::is(&config), "{stating}");
        assert!(!At::<Llama3_2_1b, Dense>::is(&config), "{stating}");
    }
    assert!(!At::<Llama3_2_1b, MlxAffineB4G64>::is(&config(
        LLAMA_3_2_1B
    )));
    let other = restating(
        LLAMA_3_2_1B,
        "quantization",
        json!({ "bits": 4, "group_size": 32 }),
    );
    assert!(!At::<Llama3_2_1b, MlxAffineB4G64>::is(&other));
}
