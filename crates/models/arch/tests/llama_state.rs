// SPDX-License-Identifier: Apache-2.0
//! `state!`: the `Kv` kind of state, woven with llama's real configs.
#![cfg(feature = "smollm2-135m")]

use scratchy_inference::state::{All, Narrowest, Parts, Rows, Slot, State, Truncate};
use scratchy_inference::{Extent, Layers};
use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_models::state::{
    Blocks, BlocksFacts, Kv, KvFacts, Positions, PositionsFacts, Slots, SlotsFacts, Tokens,
    TokensFacts,
};

/// What `infer!` will emit to weave `Kv` into a llama inference: the facts it reads, from the
/// checkpoint.
struct At<C>(std::marker::PhantomData<C>);
impl<C: Checkpoint> KvFacts for At<C> {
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

/// A step of 8 rows over 2 sequences.
impl<C> TokensFacts for At<C> {
    const HELD: Slot = Slot::FIRST;
    const TOKENS: u64 = 8;
}
impl<C> PositionsFacts for At<C> {
    const HELD: Slot = Slot::FIRST;
    const TOKENS: u64 = 8;
}
impl<C> SlotsFacts for At<C> {
    const HELD: Slot = Slot::FIRST;
    const TOKENS: u64 = 8;
}
impl<C> BlocksFacts for At<C> {
    const HELD: Slot = Slot::FIRST;
    const SEQUENCES: u64 = 2;
    const SEQUENCE_PAGES: u64 = 128;
    const PAGE_ROWS: u64 = 16;
}

type Woven = Kv<At<Smollm2_135m>>;

/// One row of a part at smollm2-135m: 3 KV heads of 64.
const ROW: [Extent; 2] = [Extent::new(3), Extent::new(64)];

/// smollm2-135m has 30 layers, 3 KV heads and a head of 64.
#[test]
fn kv_takes_its_extents_from_what_it_is_woven_with() {
    assert_eq!(<Woven as Parts>::LAYERS, Layers::new(30));
    assert_eq!(Woven::KEYS, ROW);
    assert_eq!(Woven::VALUES, ROW);
    // Its two parts, in order.
    assert_eq!(<Woven as Parts>::PARTS, [&ROW[..], &ROW[..]]);
}

/// What the host writes each step takes its shapes the same way: a row a token, and for each
/// sequence its pages, its rows used and its bounds.
#[test]
fn a_steps_values_are_shaped_by_the_step() {
    type Step = At<Smollm2_135m>;
    let rows: &[Extent] = &[Extent::new(8)];
    assert_eq!(<Tokens<Step> as Parts>::PARTS, [rows]);
    assert_eq!(<Positions<Step> as Parts>::PARTS, [rows]);
    assert_eq!(<Slots<Step> as Parts>::PARTS, [rows]);
    assert_eq!(Blocks::<Step>::PAGES, [Extent::new(2), Extent::new(128)]);
    assert_eq!(Blocks::<Step>::USED, [Extent::new(2)]);
    assert_eq!(Blocks::<Step>::BOUNDS, [Extent::new(3)]);
}

/// Its paging is what it is woven with.
#[test]
fn kv_is_paged_as_it_is_woven() {
    assert_eq!(Woven::PAGE, Extent::new(16));
    assert_eq!(Woven::SEQUENCE, Extent::new(128));
}

/// `Rows`, stored `Narrowest`, every row kept, rolled back by truncation.
#[test]
fn kv_is_the_kind_it_declares() {
    fn declared<S>()
    where
        S: State<Kind = Rows, Storage = Narrowest, Retention = All, Rollback = Truncate>,
    {
    }
    declared::<Woven>();
}
