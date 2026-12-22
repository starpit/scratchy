// SPDX-License-Identifier: Apache-2.0
//! `checkpoint!`'s implicit values, over the real configs of the arches that need each rule.
//! These arches are not rebuilt yet: the macro is invoked here, for their configs alone.
#![cfg(all(
    feature = "nemotron-3-nano-30b-a3b",
    feature = "qwen3.5-35b-a3b",
    feature = "glm-4.7-flash"
))]

mod nemotron_h {
    scratchy_inference_macros::checkpoint!("nemotron-h");
}
mod qwen3_5_moe {
    scratchy_inference_macros::checkpoint!("qwen3-5-moe");
}
mod glm4_moe_lite {
    scratchy_inference_macros::checkpoint!("glm4-moe-lite");
}
mod qwen3_5_mtp {
    scratchy_inference_macros::checkpoint!("qwen3-5-mtp");
}

/// `arch.json`'s `params` expressions, each over the ones above it, and its `config_aliases`:
/// 64 heads of 64, 8 groups, a state of 128; `rms_norm_eps` is the config's
/// `layer_norm_epsilon`.
#[test]
fn nemotron_h_evaluates_its_params() {
    use nemotron_h::{Checkpoint, Nemotron3Nano30bA3b as C};
    assert_eq!(C::MAMBA_D_INNER, 64 * 64);
    assert_eq!(C::MAMBA_CONV_DIM, 4096 + 2 * 8 * 128);
    assert_eq!(C::MAMBA_IN_PROJ_DIM, 4096 + 6144 + 64);
    assert_eq!(C::RMS_NORM_EPS, 1e-5);
}

/// An all-MoE decoder states no `intermediate_size`: it is its shared expert's, 512. The dims
/// its weight shapes name: 32 value heads of 128, 16 key heads of 128, 2 KV heads of 256, and
/// 16 heads of 256 doubled by the output gate.
#[test]
fn qwen3_5_moe_derives_its_dims() {
    use qwen3_5_moe::{Checkpoint, Qwen3_5_35bA3b as C};
    assert_eq!(C::INTERMEDIATE_SIZE, 512);
    assert_eq!(C::GDN_VALUE_DIM, 32 * 128);
    assert_eq!(C::GDN_CONV_DIM, 2 * 16 * 128 + 4096);
    assert_eq!(C::KV_DIM, 2 * 256);
    assert_eq!(C::Q_GATE_DIM, 2 * 16 * 256);
}

/// A latent-attention head is its no-rope and rope parts, 192 + 64, not `hidden / heads`; the
/// dims its weight shapes name follow from 20 heads, a value head of 256 and a rank of 512.
#[test]
fn glm4_moe_lite_derives_its_head() {
    use glm4_moe_lite::{Checkpoint, Glm4_7Flash as C};
    assert_eq!(C::HEAD_DIM, 192 + 64);
    assert_eq!(C::Q_PROJ_OUT, 20 * (192 + 64));
    assert_eq!(C::ATTN_OUT, 20 * 256);
    assert_eq!(C::KV_A_PROJ_OUT, 512 + 64);
}

/// A head that ships inside its target's checkpoint has no config of its own: it reads the
/// target's, as a head. qwen3.5-35b-a3b carries one MTP layer over a backbone of 40; the head
/// drafts over the first 65536 tokens of a vocabulary of 248320, two drafts a step within
/// eight verify rows.
#[test]
fn a_head_reads_its_targets_config() {
    use qwen3_5_mtp::{Checkpoint, Qwen3_5_35bA3b as C};
    assert_eq!(C::NUM_HIDDEN_LAYERS, 1);
    assert_eq!(C::TARGET_NUM_HIDDEN_LAYERS, 40);
    assert_eq!(C::VOCAB_SIZE, 65536);
    assert_eq!(C::EMBED_VOCAB_SIZE, 248320);
    assert_eq!(C::TARGET_VOCAB_SIZE, 248320);
    assert_eq!(C::SPEC_DRAFTS, 2);
    assert_eq!(C::SPEC_VERIFY_ROWS, 8);
}
