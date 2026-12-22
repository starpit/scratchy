// SPDX-License-Identifier: Apache-2.0
//! `state!`: the `Kv` kind of state, woven with llama's real configs.
#![cfg(feature = "smollm2-135m")]

use scratchy_inference::state::{
    All, Bytes, Narrowest, Part, Rows, State, Store, Stored, Truncate,
};
use scratchy_inference::{Extent, Layers};
use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_models::state::{Kv, KvFacts, KvKeysCodes, KvKeysScales, KvKeysStaged};

/// What `infer!` will emit to weave `Kv` into a llama inference: the facts it reads, from the
/// checkpoint.
struct At<C>(std::marker::PhantomData<C>);
impl<C: Checkpoint> KvFacts for At<C> {
    const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
    const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
    const HEAD_DIM: u64 = C::HEAD_DIM;
    type Act = C::Elem;
    // The paging main runs it at: pages of 16 rows, chunks of 128 pages, 128 pages a sequence.
    const PAGE_ROWS: u64 = 16;
    const CHUNK_PAGES: u64 = 128;
    const SEQUENCE_PAGES: u64 = 128;
}

type Woven = Kv<At<Smollm2_135m>>;

/// One row of a part at smollm2-135m: 3 KV heads of 64.
const ROW: [Extent; 2] = [Extent::new(3), Extent::new(64)];

/// What a part is held in at smollm2-135m: a row's 3 x 64 codes of a byte and its 3 scales are
/// kept, and its 3 x 64 bf16 are held within a layer.
const KEPT: [Store; 2] = [
    Store {
        shape: &ROW,
        elem: Bytes::of::<i8>(),
    },
    Store {
        shape: &[Extent::new(3)],
        elem: Bytes::of::<f32>(),
    },
];
const SCRATCH: [Store; 1] = [Store {
    shape: &ROW,
    elem: Bytes::of::<half::bf16>(),
}];

/// smollm2-135m has 30 layers, 3 KV heads and a head of 64.
#[test]
fn kv_takes_its_extents_from_what_it_is_woven_with() {
    assert_eq!(<Woven as State>::LAYERS, Layers::new(30));
    assert_eq!(Woven::KEYS, ROW);
    assert_eq!(Woven::VALUES, ROW);
    // The table the pool is sized from: its two parts, in order.
    let part = Part {
        shape: &ROW,
        kept: &KEPT,
        scratch: &SCRATCH,
    };
    assert_eq!(<Woven as State>::PARTS, [part, part]);
}

/// Each buffer is a type a kernel names, with its element: the codes a byte, the scales `f32`,
/// the staged rows the checkpoint's own bf16.
#[test]
fn each_buffer_is_a_type_with_its_element() {
    fn elem<S: Stored<Elem = E>, E>() -> Store {
        S::STORE
    }
    type At135m = At<Smollm2_135m>;
    assert_eq!(elem::<KvKeysCodes<At135m>, i8>(), KEPT[0]);
    assert_eq!(elem::<KvKeysScales<At135m>, f32>(), KEPT[1]);
    assert_eq!(elem::<KvKeysStaged<At135m>, half::bf16>(), SCRATCH[0]);
    assert_eq!(KEPT[0].elem.get(), 1);
    assert_eq!(SCRATCH[0].elem.get(), 2);
}

/// Its paging is what it is woven with.
#[test]
fn kv_is_paged_as_it_is_woven() {
    assert_eq!(Woven::PAGE, Extent::new(16));
    assert_eq!(Woven::CHUNK, Extent::new(128));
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
