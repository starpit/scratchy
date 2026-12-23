// SPDX-License-Identifier: Apache-2.0
//! `state!`: the `Kv` kind of state, woven with llama's real configs.
#![cfg(feature = "smollm2-135m")]

use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_models::state::{
    Blocks, BlocksFacts, Kv, KvFacts, Positions, PositionsFacts, Slots, SlotsFacts, Tokens,
    TokensFacts,
};

/// What `infer!` will emit to weave `Kv` into a llama inference: the facts it reads, from the
/// checkpoint.
struct At<C>(std::marker::PhantomData<C>);
impl<C: Checkpoint> KvFacts for At<C> {
    const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
    const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
    const HEAD_DIM: u64 = C::HEAD_DIM;
    type Act = C::Elem;
    // The paging main runs it at: pages of 16 rows, 128 pages a sequence.
    const PAGE_ROWS: u64 = 16;
    const SEQUENCE_PAGES: u64 = 128;
    const SEQUENCES: u64 = 1;
}

/// A step of 8 rows over 2 sequences.
impl<C> TokensFacts for At<C> {
    const TOKENS: u64 = 8;
}
impl<C> PositionsFacts for At<C> {
    const TOKENS: u64 = 8;
}
impl<C> SlotsFacts for At<C> {
    const TOKENS: u64 = 8;
}
impl<C> BlocksFacts for At<C> {
    const TOKENS: u64 = 8;
    const SEQUENCES: u64 = 2;
    const SEQUENCE_PAGES: u64 = 128;
    const PAGE_ROWS: u64 = 16;
}

type Woven = Kv<At<Smollm2_135m>>;

/// One row of a part at smollm2-135m: 3 KV heads of 64.
const ROW: [u64; 2] = [3, 64];

/// smollm2-135m has 30 layers, 3 KV heads and a head of 64.
#[test]
fn kv_takes_its_extents_from_what_it_is_woven_with() {
    assert_eq!(Woven::LAYERS, 30);
    assert_eq!(Woven::KEYS, ROW);
    assert_eq!(Woven::VALUES, ROW);
    assert_eq!(Woven::PARTS, 2);
}

/// What the host writes each step takes its shapes the same way: a row a token, and for each
/// sequence its pages, its rows used and its bounds.
#[test]
fn a_steps_values_are_shaped_by_the_step() {
    type Step = At<Smollm2_135m>;
    assert_eq!(Tokens::<Step>::IDS, [8]);
    assert_eq!(Positions::<Step>::AT, [8]);
    assert_eq!(Slots::<Step>::ROWS, [8]);
    assert_eq!(Blocks::<Step>::PAGES, [2, 128]);
    assert_eq!(Blocks::<Step>::USED, [2]);
    assert_eq!(Blocks::<Step>::BOUNDS, [3]);
    // Each is held once, whole.
    assert_eq!((Tokens::<Step>::LAYERS, Tokens::<Step>::HELD), (1, 1));
}

/// Its paging is what it is woven with, and it holds every page of every sequence.
#[test]
fn kv_is_paged_as_it_is_woven() {
    assert_eq!(Woven::PAGE, 16);
    assert_eq!(Woven::SEQUENCE, 128);
    assert_eq!(Woven::HELD, 16 * 128);
}
