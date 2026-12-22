// SPDX-License-Identifier: Apache-2.0
//! `state!`: the `Kv` kind of state, woven with llama's real configs.
#![cfg(feature = "smollm2-135m")]

use scratchy_inference::state::{All, Narrowest, Part, Rows, State, Truncate};
use scratchy_inference::{Extent, Layers};
use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_models::state::{Kv, KvFacts};

/// What `infer!` will emit to weave `Kv` into a llama inference: the facts it reads, from the
/// checkpoint.
struct At<C>(std::marker::PhantomData<C>);
impl<C: Checkpoint> KvFacts for At<C> {
    const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
    const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
    const HEAD_DIM: u64 = C::HEAD_DIM;
}

type Woven = Kv<At<Smollm2_135m>>;

/// One row of a part at smollm2-135m: 3 KV heads of 64.
const ROW: [Extent; 2] = [Extent::new(3), Extent::new(64)];

/// smollm2-135m has 30 layers, 3 KV heads and a head of 64.
#[test]
fn kv_takes_its_extents_from_what_it_is_woven_with() {
    assert_eq!(<Woven as State>::LAYERS, Layers::new(30));
    assert_eq!(Woven::KEYS, ROW);
    assert_eq!(Woven::VALUES, ROW);
    // The table the pool is sized from: its two parts, in order.
    assert_eq!(
        <Woven as State>::PARTS,
        [Part { shape: &ROW }, Part { shape: &ROW }]
    );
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
