// SPDX-License-Identifier: Apache-2.0
//! `state!` over llama's real configs.
#![cfg(feature = "smollm2-135m")]

use scratchy_inference::state::{All, Narrowest, Rows, State, Truncate};
use scratchy_inference::{Extent, Layers};
use scratchy_models::llama::{Kv, Smollm2_135m};

/// smollm2-135m has 30 layers, 3 KV heads and a head of 64.
#[test]
fn kv_takes_its_extents_from_the_checkpoint() {
    assert_eq!(<Kv<Smollm2_135m> as State>::LAYERS, Layers::new(30));
    let row = [Extent::new(3), Extent::new(64)];
    assert_eq!(Kv::<Smollm2_135m>::KEYS, row);
    assert_eq!(Kv::<Smollm2_135m>::VALUES, row);
}

/// `Rows`, stored `Narrowest`, every row kept, rolled back by truncation.
#[test]
fn kv_is_the_type_it_declares() {
    fn declared<S>()
    where
        S: State<Kind = Rows, Storage = Narrowest, Retention = All, Rollback = Truncate>,
    {
    }
    declared::<Kv<Smollm2_135m>>();
}
