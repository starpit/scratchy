// SPDX-License-Identifier: Apache-2.0
//! `state!`: each kind of state, woven with the real configs of an arch that takes one. These
//! arches are not rebuilt yet: `checkpoint!` is invoked here for their configs alone, and each
//! `At` is what `infer!` will emit to weave the kind in.
#![cfg(all(
    feature = "gemma-3-1b-it",
    feature = "glm-4.7-flash",
    feature = "qwen3.5-35b-a3b"
))]

use scratchy_inference::state::{
    All, Checkpoints, Count, Fixed, Last, Narrowest, Part, Rows, State, Truncate, Whole, Window,
};
use scratchy_inference::{Extent, Layers};
use scratchy_models::state::{
    KvWindow, KvWindowFacts, KvWindowWindow, Latent, LatentFacts, Recurrent, RecurrentCheckpoints,
    RecurrentFacts,
};

mod gemma3 {
    scratchy_inference_macros::checkpoint!("gemma3");
}
mod glm4_moe_lite {
    scratchy_inference_macros::checkpoint!("glm4-moe-lite");
}
mod qwen3_5_moe {
    scratchy_inference_macros::checkpoint!("qwen3-5-moe");
}

/// `A` and `B` are one type.
fn same<A: Is<B>, B>() {}
trait Is<T> {}
impl<T> Is<T> for T {}

struct At<C>(std::marker::PhantomData<C>);

impl<C: gemma3::Checkpoint> KvWindowFacts for At<C> {
    const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
    const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
    const HEAD_DIM: u64 = C::HEAD_DIM;
    const SLIDING_WINDOW: u64 = C::SLIDING_WINDOW;
}

/// gemma-3-1b-it: 26 layers, 1 KV head of 256, a window of 512 rows.
#[test]
fn a_windowed_kv_keeps_its_last_rows() {
    type S = KvWindow<At<gemma3::Gemma3_1bIt>>;
    assert_eq!(<S as State>::LAYERS, Layers::new(26));
    assert_eq!(S::KEYS, [Extent::new(1), Extent::new(256)]);
    same::<<S as State>::Kind, Rows>();
    same::<<S as State>::Retention, Last<KvWindowWindow<At<gemma3::Gemma3_1bIt>>>>();
    same::<<S as State>::Rollback, Truncate>();
    assert_eq!(
        <KvWindowWindow<At<gemma3::Gemma3_1bIt>> as Window>::ROWS,
        Extent::new(512)
    );
}

impl<C: glm4_moe_lite::Checkpoint> LatentFacts for At<C> {
    const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
    const KV_LORA_RANK: u64 = C::KV_LORA_RANK;
    const QK_ROPE_HEAD_DIM: u64 = C::QK_ROPE_HEAD_DIM;
}

/// glm-4.7-flash: 47 layers, a row of 512 latent lanes beside a 64-lane rope key.
#[test]
fn a_latent_cache_is_one_row_of_two_parts() {
    type S = Latent<At<glm4_moe_lite::Glm4_7Flash>>;
    assert_eq!(<S as State>::LAYERS, Layers::new(47));
    const LATENT: [Extent; 1] = [Extent::new(512)];
    const ROPE: [Extent; 1] = [Extent::new(64)];
    assert_eq!(
        <S as State>::PARTS,
        [Part { shape: &LATENT }, Part { shape: &ROPE }]
    );
    same::<<S as State>::Retention, All>();
    same::<<S as State>::Storage, Narrowest>();
}

impl<C: qwen3_5_moe::Checkpoint> RecurrentFacts for At<C> {
    // Every `full_attention_interval`-th layer attends; the rest are linear.
    const LINEAR_LAYERS: u64 =
        C::NUM_HIDDEN_LAYERS - C::NUM_HIDDEN_LAYERS / C::FULL_ATTENTION_INTERVAL;
    const GDN_CONV_DIM: u64 = C::GDN_CONV_DIM;
    const LINEAR_CONV_KERNEL_DIM: u64 = C::LINEAR_CONV_KERNEL_DIM;
    const LINEAR_NUM_VALUE_HEADS: u64 = C::LINEAR_NUM_VALUE_HEADS;
    const LINEAR_VALUE_HEAD_DIM: u64 = C::LINEAR_VALUE_HEAD_DIM;
    const LINEAR_KEY_HEAD_DIM: u64 = C::LINEAR_KEY_HEAD_DIM;
    // A target with no drafter beside it keeps no checkpoint.
    const SPEC_DRAFTS: u64 = 0;
}

/// qwen3.5-35b-a3b: 30 of its 40 layers are linear; a conv ring of 8192 channels by 3 past
/// tokens, and 32 value heads of a 128 by 128 matrix. It is one fixed value a sequence, gone
/// back to by checkpoint.
#[test]
fn a_recurrent_state_is_fixed_and_checkpointed() {
    type F = At<qwen3_5_moe::Qwen3_5_35bA3b>;
    type S = Recurrent<F>;
    assert_eq!(<S as State>::LAYERS, Layers::new(30));
    assert_eq!(S::CONV, [Extent::new(8192), Extent::new(3)]);
    assert_eq!(
        S::SSM,
        [Extent::new(32), Extent::new(128), Extent::new(128)]
    );
    same::<<S as State>::Kind, Fixed>();
    same::<<S as State>::Retention, Whole>();
    same::<<S as State>::Rollback, Checkpoints<RecurrentCheckpoints<F>>>();
    assert_eq!(<RecurrentCheckpoints<F> as Count>::COUNT, 0);
}
