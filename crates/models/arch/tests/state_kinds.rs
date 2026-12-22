// SPDX-License-Identifier: Apache-2.0
//! `state!`: each kind of state, woven with the real configs of an arch that takes one. These
//! arches are not rebuilt yet: `checkpoint!` is invoked here for their configs alone, and each
//! `At` is what `infer!` will emit to weave the kind in.
#![cfg(all(
    feature = "gemma-3-1b-it",
    feature = "glm-4.7-flash",
    feature = "qwen3.5-35b-a3b",
    feature = "qwen3.6-35b-a3b-dflash2"
))]

use scratchy_inference::state::{
    All, Checkpoints, Count, Fixed, Last, Narrowest, Parts, Rows, Slot, State, Truncate, Whole,
    Window,
};
use scratchy_inference::{Extent, Layers};
use scratchy_models::state::{
    Context, ContextFacts, ContextWindow, Kv, KvFacts, KvRing, KvRingFacts, KvRingWindow, KvWindow,
    KvWindowFacts, KvWindowWindow, Latent, LatentFacts, Recurrent, RecurrentCheckpoints,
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
mod qwen3_5_mtp {
    scratchy_inference_macros::checkpoint!("qwen3-5-mtp");
}
mod dflash2 {
    scratchy_inference_macros::checkpoint!("dflash2");
}

/// `A` and `B` are one type.
fn same<A: Is<B>, B>() {}
trait Is<T> {}
impl<T> Is<T> for T {}

struct At<C>(std::marker::PhantomData<C>);

impl<C: gemma3::Checkpoint> KvWindowFacts for At<C> {
    const HELD: Slot = Slot::FIRST;
    type Act = C::Elem;
    const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
    const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
    const HEAD_DIM: u64 = C::HEAD_DIM;
    const SLIDING_WINDOW: u64 = C::SLIDING_WINDOW;
    // The paging main runs it at: pages of 16 rows, 128 pages a sequence.
    const PAGE_ROWS: u64 = 16;
    const SEQUENCE_PAGES: u64 = 128;
    const SEQUENCES: u64 = 1;
}

/// gemma-3-1b-it: 26 layers, 1 KV head of 256, a window of 512 rows.
#[test]
fn a_windowed_kv_keeps_its_last_rows() {
    type S = KvWindow<At<gemma3::Gemma3_1bIt>>;
    assert_eq!(<S as Parts>::LAYERS, Layers::new(26));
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
    const HELD: Slot = Slot::FIRST;
    type Act = C::Elem;
    const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
    const KV_LORA_RANK: u64 = C::KV_LORA_RANK;
    const QK_ROPE_HEAD_DIM: u64 = C::QK_ROPE_HEAD_DIM;
    const PAGE_ROWS: u64 = 16;
    const SEQUENCE_PAGES: u64 = 128;
    const SEQUENCES: u64 = 1;
}

/// glm-4.7-flash: 47 layers, a row of 512 latent lanes beside a 64-lane rope key.
#[test]
fn a_latent_cache_is_one_row_of_two_parts() {
    type S = Latent<At<glm4_moe_lite::Glm4_7Flash>>;
    assert_eq!(<S as Parts>::LAYERS, Layers::new(47));
    const LATENT: [Extent; 1] = [Extent::new(512)];
    const ROPE: [Extent; 1] = [Extent::new(64)];
    assert_eq!(<S as Parts>::PARTS, [&LATENT[..], &ROPE[..]]);
    same::<<S as State>::Retention, All>();
    same::<<S as State>::Storage, Narrowest>();
}

impl<C: qwen3_5_moe::Checkpoint> RecurrentFacts for At<C> {
    const HELD: Slot = Slot::FIRST;
    type Act = C::Elem;
    // Every `full_attention_interval`-th layer attends; the rest are linear.
    const LINEAR_LAYERS: u64 =
        C::NUM_HIDDEN_LAYERS - C::NUM_HIDDEN_LAYERS / C::FULL_ATTENTION_INTERVAL;
    const GDN_CONV_DIM: u64 = C::GDN_CONV_DIM;
    const LINEAR_CONV_KERNEL_DIM: u64 = C::LINEAR_CONV_KERNEL_DIM;
    const LINEAR_NUM_VALUE_HEADS: u64 = C::LINEAR_NUM_VALUE_HEADS;
    const LINEAR_VALUE_HEAD_DIM: u64 = C::LINEAR_VALUE_HEAD_DIM;
    const LINEAR_KEY_HEAD_DIM: u64 = C::LINEAR_KEY_HEAD_DIM;
    // The drafts of the head it runs beside: one checkpoint each.
    const SPEC_DRAFTS: u64 = <qwen3_5_mtp::Qwen3_5_35bA3b as qwen3_5_mtp::Checkpoint>::SPEC_DRAFTS;
    const SEQUENCES: u64 = 1;
}

/// qwen3.5-35b-a3b: 30 of its 40 layers are linear; a conv ring of 8192 channels by 3 past
/// tokens, and 32 value heads of a 128 by 128 matrix. It is one fixed value a sequence, gone
/// back to by checkpoint: one for each of its MTP head's two drafts.
#[test]
fn a_recurrent_state_is_fixed_and_checkpointed() {
    type F = At<qwen3_5_moe::Qwen3_5_35bA3b>;
    type S = Recurrent<F>;
    assert_eq!(<S as Parts>::LAYERS, Layers::new(30));
    assert_eq!(S::CONV, [Extent::new(8192), Extent::new(3)]);
    assert_eq!(
        S::SSM,
        [Extent::new(32), Extent::new(128), Extent::new(128)]
    );
    same::<<S as State>::Kind, Fixed>();
    same::<<S as State>::Retention, Whole>();
    same::<<S as State>::Rollback, Checkpoints<RecurrentCheckpoints<F>>>();
    assert_eq!(<RecurrentCheckpoints<F> as Count>::COUNT, 2);
}

/// What a drafter's inference weaves its states with: its own checkpoint, as a head reads it.
struct Drafter<C>(std::marker::PhantomData<C>);

impl<C: qwen3_5_mtp::Checkpoint> KvFacts for Drafter<C> {
    const HELD: Slot = Slot::FIRST;
    const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
    const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
    const HEAD_DIM: u64 = C::HEAD_DIM;
    type Act = C::Elem;
    // The paging main runs it at: pages of 16 rows, 128 pages a sequence.
    const PAGE_ROWS: u64 = 16;
    const SEQUENCE_PAGES: u64 = 128;
    const SEQUENCES: u64 = 1;
}

/// An MTP head's KV cache is the one `Kv` kind, at the head's own facts: qwen3.5-35b-a3b's head
/// is one layer of 2 KV heads of 256.
#[test]
fn an_mtp_heads_kv_is_the_kv_kind() {
    type S = Kv<Drafter<qwen3_5_mtp::Qwen3_5_35bA3b>>;
    assert_eq!(<S as Parts>::LAYERS, Layers::new(1));
    assert_eq!(S::KEYS, [Extent::new(2), Extent::new(256)]);
    same::<<S as State>::Rollback, Truncate>();
}

struct Dflash<C>(std::marker::PhantomData<C>);

impl<C: dflash2::Checkpoint> KvRingFacts for Dflash<C> {
    const HELD: Slot = Slot::FIRST;
    type Act = C::Elem;
    const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
    const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
    const HEAD_DIM: u64 = C::HEAD_DIM;
    const SLIDING_WINDOW: u64 = C::SLIDING_WINDOW;
    const SEQUENCES: u64 = 1;
}

impl<C: dflash2::Checkpoint> ContextFacts for Dflash<C> {
    const HELD: Slot = Slot::FIRST;
    type Act = C::Elem;
    const HIDDEN_SIZE: u64 = C::HIDDEN_SIZE;
    const SLIDING_WINDOW: u64 = C::SLIDING_WINDOW;
    const SEQUENCES: u64 = 1;
}

/// A DFlash2 drafter keeps a ring of keys and values a layer, and one context window a
/// sequence. qwen3.6-35b-a3b's: 6 layers of 8 KV heads of 128, and context rows of 2048, each a
/// window of 2048 positions.
#[test]
fn a_dflash2_drafter_keeps_rings_and_a_context_window() {
    type F = Dflash<dflash2::Qwen3_6_35bA3bDflash2>;
    assert_eq!(<KvRing<F> as Parts>::LAYERS, Layers::new(6));
    assert_eq!(KvRing::<F>::KEYS, [Extent::new(8), Extent::new(128)]);
    assert_eq!(<KvRingWindow<F> as Window>::ROWS, Extent::new(2048));

    assert_eq!(<Context<F> as Parts>::LAYERS, Layers::new(1));
    assert_eq!(Context::<F>::ROWS, [Extent::new(2048)]);
    same::<<Context<F> as State>::Retention, Last<ContextWindow<F>>>();
    assert_eq!(<ContextWindow<F> as Window>::ROWS, Extent::new(2048));
}
