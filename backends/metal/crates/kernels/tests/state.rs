// SPDX-License-Identifier: Apache-2.0
//! The buffers Metal holds each kind in, as `state! { stores of … }` emits them: each table
//! evaluated at a weave, so every kind's parts are held and every shape is the shaders'.

use scratchy_inference::state::{Bytes, Held, Hold, Part, Parts, Slot, Step, Store, Stored};
use scratchy_inference::{Extent, Layers};
use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_target_metal_kernels::state::{
    Blocks, BlocksFacts, BlocksPages, BlocksStores, ContextFacts, ContextStores, Kv, KvFacts,
    KvKeysCodes, KvKeysScales, KvKeysStaged, KvRingFacts, KvRingStores, KvStores, KvValuesCodes,
    KvWindowFacts, KvWindowStores, LatentFacts, LatentRowLow, LatentStores, PositionsAt,
    PositionsFacts, RecurrentFacts, RecurrentStores, SeatsFacts, SeatsStores, SlotsFacts,
    SlotsStores, TokensFacts, TokensStores,
};

type C = Smollm2_135m;

/// A buffer as its extents and its element's bytes.
type Buffer = (Vec<u64>, u64);

fn store<E>(shape: &[u64]) -> Buffer {
    (shape.to_vec(), Bytes::of::<E>().get())
}

fn buffer(store: &Store) -> Buffer {
    (
        store.shape.iter().map(|extent| extent.get()).collect(),
        store.elem.get(),
    )
}

/// A table of parts as each part's kept buffers, then its scratch ones.
fn held(parts: &[Part]) -> Vec<(Vec<Buffer>, Vec<Buffer>)> {
    let buffers = |stores: &[Store]| stores.iter().map(buffer).collect();
    (parts.iter())
        .map(|part| (buffers(part.kept), buffers(part.scratch)))
        .collect()
}

/// smollm2-135m in a step of 8 rows over 2 sequences, paged as main runs it.
struct Llama;
impl KvFacts for Llama {
    const HELD: Slot = Slot::FIRST;
    const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
    const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
    const HEAD_DIM: u64 = C::HEAD_DIM;
    type Act = <C as Checkpoint>::Elem;
    const PAGE_ROWS: u64 = 16;
    const SEQUENCE_PAGES: u64 = 128;
    const SEQUENCES: u64 = 1;
}
impl TokensFacts for Llama {
    const HELD: Slot = Slot::FIRST;
    const TOKENS: u64 = 8;
}
impl PositionsFacts for Llama {
    const HELD: Slot = Slot::FIRST;
    const TOKENS: u64 = 8;
}
impl SlotsFacts for Llama {
    const HELD: Slot = Slot::FIRST;
    const TOKENS: u64 = 8;
}
impl BlocksFacts for Llama {
    const HELD: Slot = Slot::FIRST;
    const SEQUENCES: u64 = 2;
    const SEQUENCE_PAGES: u64 = 128;
    const PAGE_ROWS: u64 = 16;
}
impl SeatsFacts for Llama {
    const HELD: Slot = Slot::FIRST;
    const SEQUENCES: u64 = 2;
}

/// A KV row of smollm2-135m is kept as 3 heads of 64 codes and 3 scales, and staged within a
/// layer as 3 heads of 64 bf16.
#[test]
fn kv_is_kept_coded_and_staged_within_a_layer() {
    let part = (
        vec![store::<i8>(&[3, 64]), store::<f32>(&[3])],
        vec![store::<half::bf16>(&[3, 64])],
    );
    assert_eq!(held(<KvStores<Llama> as Held>::PARTS), [part.clone(), part]);
    fn elem<S: Stored<Elem = E>, E>() {}
    elem::<KvKeysCodes<Llama>, i8>();
    elem::<KvKeysScales<Llama>, f32>();
    elem::<KvKeysStaged<Llama>, half::bf16>();
}

/// What the host writes a step: a `u32` a row for the tokens, the positions and the slots; a
/// sequence's 128 pages, its rows used, and the step's three bounds.
#[test]
fn a_steps_values_are_u32_rows() {
    let rows = (vec![store::<u32>(&[8])], vec![]);
    assert_eq!(
        held(<TokensStores<Llama> as Held>::PARTS),
        std::slice::from_ref(&rows)
    );
    assert_eq!(held(<SlotsStores<Llama> as Held>::PARTS), [rows]);
    // A part held in one buffer is that buffer by its own name.
    assert_eq!(
        buffer(&<PositionsAt<Llama> as Stored>::STORE),
        store::<u32>(&[8])
    );
    assert_eq!(
        buffer(&<BlocksPages<Llama> as Stored>::STORE),
        store::<u32>(&[2, 128])
    );
    assert_eq!(
        held(<BlocksStores<Llama> as Held>::PARTS),
        [
            (vec![store::<u32>(&[2, 128])], vec![]),
            (vec![store::<u32>(&[2])], vec![]),
            (vec![store::<u32>(&[3])], vec![]),
            (vec![store::<u32>(&[128, 16])], vec![]),
        ]
    );
    // A sequence's seat, start and saves are one record of six beside its step code.
    assert_eq!(
        held(<SeatsStores<Llama> as Held>::PARTS),
        [(vec![store::<i32>(&[2, 6]), store::<u32>(&[2])], vec![])]
    );
}

/// gemma-3-1b-it's windowed layers: one KV head of 256, held as `Kv` is.
struct Gemma;
impl KvWindowFacts for Gemma {
    const HELD: Slot = Slot::FIRST;
    const NUM_HIDDEN_LAYERS: u64 = 26;
    const NUM_KEY_VALUE_HEADS: u64 = 1;
    const HEAD_DIM: u64 = 256;
    const SLIDING_WINDOW: u64 = 512;
    type Act = half::bf16;
    const PAGE_ROWS: u64 = 16;
    const SEQUENCE_PAGES: u64 = 128;
    const SEQUENCES: u64 = 1;
}

#[test]
fn a_windowed_kv_is_held_as_kv_is() {
    let part = (
        vec![store::<i8>(&[1, 256]), store::<f32>(&[1])],
        vec![store::<half::bf16>(&[1, 256])],
    );
    assert_eq!(
        held(<KvWindowStores<Gemma> as Held>::PARTS),
        [part.clone(), part]
    );
}

/// glm-4.7-flash: a row of 512 latent lanes and a 64-lane rope key.
struct Glm;
impl LatentFacts for Glm {
    const HELD: Slot = Slot::FIRST;
    const NUM_HIDDEN_LAYERS: u64 = 47;
    const KV_LORA_RANK: u64 = 512;
    const QK_ROPE_HEAD_DIM: u64 = 64;
    type Act = half::bf16;
    const PAGE_ROWS: u64 = 16;
    const SEQUENCE_PAGES: u64 = 128;
    const SEQUENCES: u64 = 1;
}

/// The two parts of a latent row are held together, as the row's two halves of 288.
#[test]
fn a_latent_row_is_held_as_its_halves() {
    let half = store::<half::bf16>(&[288]);
    assert_eq!(
        held(<LatentStores<Glm> as Held>::PARTS),
        [(vec![half.clone(), half.clone()], vec![])]
    );
    assert_eq!(buffer(&<LatentRowLow<Glm> as Stored>::STORE), half);
}

/// qwen3.5-35b-a3b's linear layers, beside a head of two drafts.
struct Qwen;
impl RecurrentFacts for Qwen {
    const HELD: Slot = Slot::FIRST;
    const LINEAR_LAYERS: u64 = 30;
    const GDN_CONV_DIM: u64 = 8192;
    const LINEAR_CONV_KERNEL_DIM: u64 = 4;
    const LINEAR_NUM_VALUE_HEADS: u64 = 32;
    const LINEAR_VALUE_HEAD_DIM: u64 = 128;
    const LINEAR_KEY_HEAD_DIM: u64 = 128;
    const SPEC_DRAFTS: u64 = 2;
    type Act = half::bf16;
    const SEQUENCES: u64 = 1;
}

/// A recurrent state is `f32`: the conv ring and the matrix, and for a draft lane three rings
/// and two areas of three records, each a conv output and two gates a value head.
#[test]
fn a_recurrent_state_is_f32_with_its_lanes() {
    assert_eq!(
        held(<RecurrentStores<Qwen> as Held>::PARTS),
        [
            (
                vec![store::<f32>(&[8192, 3]), store::<f32>(&[3, 8192, 3])],
                vec![]
            ),
            (
                vec![store::<f32>(&[32, 128, 128]), store::<f32>(&[6, 8256])],
                vec![]
            ),
        ]
    );
}

/// A DFlash2 drafter: 8 KV heads of 128 over rows of 2048 hidden values.
struct Drafter;
impl KvRingFacts for Drafter {
    const HELD: Slot = Slot::FIRST;
    const NUM_HIDDEN_LAYERS: u64 = 6;
    const NUM_KEY_VALUE_HEADS: u64 = 8;
    const HEAD_DIM: u64 = 128;
    const SLIDING_WINDOW: u64 = 2048;
    type Act = half::bf16;
    const SEQUENCES: u64 = 1;
}
impl ContextFacts for Drafter {
    const HELD: Slot = Slot::FIRST;
    const HIDDEN_SIZE: u64 = 2048;
    const SLIDING_WINDOW: u64 = 2048;
    type Act = half::bf16;
    const SEQUENCES: u64 = 1;
}

/// Its rings are at the activations' element; a context row is 1024 bytes of four-bit codes and
/// 32 groups' scale and minimum.
#[test]
fn a_drafters_rings_and_context() {
    let ring = (vec![store::<half::bf16>(&[8, 128])], vec![]);
    assert_eq!(
        held(<KvRingStores<Drafter> as Held>::PARTS),
        [ring.clone(), ring]
    );
    assert_eq!(
        held(<ContextStores<Drafter> as Held>::PARTS),
        [(
            vec![store::<u8>(&[1024]), store::<half::f16>(&[32, 2])],
            vec![]
        )]
    );
}

/// Two kinds woven as an inference weaves them: `Kv`'s buffers, then `Blocks`'s after them.
struct Two;
impl KvFacts for Two {
    const HELD: Slot = Slot::FIRST;
    const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
    const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
    const HEAD_DIM: u64 = C::HEAD_DIM;
    type Act = <C as Checkpoint>::Elem;
    const PAGE_ROWS: u64 = 16;
    const SEQUENCE_PAGES: u64 = 128;
    const SEQUENCES: u64 = 2;
}
impl BlocksFacts for Two {
    const HELD: Slot = Slot::FIRST.past(<KvStores<Two> as Held>::PARTS);
    const SEQUENCES: u64 = 2;
    const SEQUENCE_PAGES: u64 = 128;
    const PAGE_ROWS: u64 = 16;
}

/// The slot of each buffer a pool is told of, in the order it is told, with the rows it holds
/// and the rows of a chunk where it is bound by its chunks.
struct Told(Vec<(u8, u64, u64)>, Vec<u8>);
impl Hold for Told {
    fn whole<S: Stored>(&mut self, rows: Extent) {
        self.0.push((*S::SLOT.of(&EACH), rows.get(), 0));
    }

    fn written<S: Stored>(&mut self, rows: Extent)
    where
        S::Of: Step,
    {
        self.0.push((*S::SLOT.of(&EACH), rows.get(), 0));
        self.1.push(*S::SLOT.of(&EACH));
    }

    fn chunks<S: Stored>(&mut self, rows: Extent, chunk: Extent) {
        self.0.push((*S::SLOT.of(&EACH), rows.get(), chunk.get()));
    }
}

const EACH: [u8; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];

/// A buffer's slot is its place among the inference's: a kind's follow the kinds woven before
/// it, part by part, a part's kept buffers before its scratch one. A pool is told of them in
/// that order.
#[test]
fn a_buffer_has_one_slot_among_its_inferences() {
    assert_eq!(*<KvKeysCodes<Two> as Stored>::SLOT.of(&EACH), 0);
    assert_eq!(*<KvKeysStaged<Two> as Stored>::SLOT.of(&EACH), 2);
    assert_eq!(*<KvValuesCodes<Two> as Stored>::SLOT.of(&EACH), 3);
    assert_eq!(*<BlocksPages<Two> as Stored>::SLOT.of(&EACH), 6);
    let mut told = Told(Vec::new(), Vec::new());
    <KvStores<Two> as Held>::each(&mut told);
    <BlocksStores<Two> as Held>::each(&mut told);
    assert_eq!(
        told.0.iter().map(|(slot, ..)| *slot).collect::<Vec<_>>(),
        EACH
    );
}

/// A step's value is the host's to write before each step, and a pool is told so: every
/// buffer of `Blocks`, and none of `Kv`'s.
#[test]
fn a_steps_value_is_the_hosts_to_write() {
    let mut told = Told(Vec::new(), Vec::new());
    <KvStores<Two> as Held>::each(&mut told);
    <BlocksStores<Two> as Held>::each(&mut told);
    assert_eq!(told.1, [6, 7, 8, 9]);
}

/// A state is held for every sequence of a step: a paged one's pages' rows for each, each
/// layer its own. A step's value is held once, whole.
#[test]
fn a_kind_says_how_much_of_it_is_held() {
    assert_eq!(<Kv<Two> as Parts>::ROWS, Extent::new(2 * 128 * 16));
    assert_eq!(<Kv<Two> as Parts>::LAYERS, Layers::new(30));
    assert_eq!(<Blocks<Two> as Parts>::ROWS, Extent::new(1));
    assert_eq!(<Blocks<Two> as Parts>::LAYERS, Layers::new(1));
}

/// A pool is told the rows each buffer holds, and that a kernel binds the staged rows as the
/// table of their chunks, 128 pages to each; the layers share the one staged buffer, and each
/// keeps its own coded one.
#[test]
fn the_staged_rows_are_bound_by_their_chunks() {
    let mut told = Told(Vec::new(), Vec::new());
    <KvStores<Two> as Held>::each(&mut told);
    let rows = 2 * 128 * 16;
    assert_eq!(told.0[0], (0, rows, 0));
    assert_eq!(told.0[2], (2, rows, 128 * 16));
    assert_eq!(<KvKeysCodes<Two> as Stored>::LAYERS, Layers::new(30));
    assert_eq!(<KvKeysStaged<Two> as Stored>::LAYERS, Layers::new(1));
}
