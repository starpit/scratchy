// SPDX-License-Identifier: Apache-2.0
//! The buffers Metal holds each kind in, as `state! { stores of … }` emits them: each table
//! evaluated at a weave, so every kind's parts are held and every shape is the shaders'.

use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_target_metal_kernels::state::{
    Blocks, BlocksBounds, BlocksFacts, BlocksPages, BlocksSpans, BlocksStores, BlocksUsed,
    ContextFacts, ContextRowsCodes, ContextRowsGroups, ContextStores, Kv, KvFacts, KvKeysCodes,
    KvKeysScales, KvKeysStaged, KvRingFacts, KvRingKeys, KvRingStores, KvRingValues, KvStores,
    KvValuesCodes, KvValuesScales, KvValuesStaged, KvWindowFacts, KvWindowKeysCodes,
    KvWindowKeysScales, KvWindowKeysStaged, KvWindowStores, KvWindowValuesCodes,
    KvWindowValuesScales, KvWindowValuesStaged, LatentFacts, LatentRowHigh, LatentRowLow,
    LatentStores, PositionsAt, PositionsFacts, RecurrentConvCheckpoints, RecurrentConvRing,
    RecurrentFacts, RecurrentSsmMatrix, RecurrentSsmRecords, RecurrentStores, SeatsFacts,
    SeatsRecordIndices, SeatsRecordStep, SeatsStores, SlotsFacts, SlotsRows, SlotsStores, Tokens,
    TokensFacts, TokensIds, TokensStores,
};

type C = Smollm2_135m;

/// A buffer as its extents and the bytes of what it holds of one row, at its element.
type Buffer = (Vec<u64>, u64);

fn store<E>(shape: &[u64]) -> Buffer {
    let row = shape.iter().product::<u64>() * size_of::<E>() as u64;
    (shape.to_vec(), row)
}

/// A buffer `state!` emits, by its type.
macro_rules! buffer {
    ($store:ty) => {
        (<$store>::SHAPE.to_vec(), <$store>::ROW_BYTES)
    };
}

/// A part as its kept buffers, then its scratch ones.
fn part(kept: &[Buffer], scratch: &[Buffer]) -> (Vec<Buffer>, Vec<Buffer>) {
    (kept.to_vec(), scratch.to_vec())
}

/// What is kept from step to step of the buffers named: every layer's of each.
macro_rules! kept {
    ($($store:ty),+ $(,)?) => {
        [$(<$store>::LAYERS * <$store>::BYTES),+].iter().sum::<u64>()
    };
}

/// smollm2-135m in a step of 8 rows over 2 sequences, paged as main runs it.
struct Llama;
impl KvFacts for Llama {
    const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
    const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
    const HEAD_DIM: u64 = C::HEAD_DIM;
    type Act = <C as Checkpoint>::Elem;
    const PAGE_ROWS: u64 = 16;
    const SEQUENCE_PAGES: u64 = 128;
    const SEQUENCES: u64 = 1;
}
impl TokensFacts for Llama {
    const TOKENS: u64 = 8;
    const LIVE: u64 = 8;
}
impl PositionsFacts for Llama {
    const TOKENS: u64 = 8;
}
impl SlotsFacts for Llama {
    const TOKENS: u64 = 8;
}
impl BlocksFacts for Llama {
    const LIVE: u64 = 8;
    const SEQUENCES: u64 = 2;
    const SEQUENCE_PAGES: u64 = 128;
    const REACHED: u64 = 128 * 16;
    const PAGE_ROWS: u64 = 16;
}
impl SeatsFacts for Llama {
    const SEQUENCES: u64 = 2;
}

/// A KV row of smollm2-135m is kept as 3 heads of 64 codes and 3 scales, and staged within a
/// layer as 3 heads of 64 bf16.
#[test]
fn kv_is_kept_coded_and_staged_within_a_layer() {
    let held = (
        vec![store::<i8>(&[3, 64]), store::<f32>(&[3])],
        vec![store::<half::bf16>(&[3, 64])],
    );
    assert_eq!(
        [
            part(
                &[buffer!(KvKeysCodes<Llama>), buffer!(KvKeysScales<Llama>)],
                &[buffer!(KvKeysStaged<Llama>)]
            ),
            part(
                &[
                    buffer!(KvValuesCodes<Llama>),
                    buffer!(KvValuesScales<Llama>)
                ],
                &[buffer!(KvValuesStaged<Llama>)]
            ),
        ],
        [held.clone(), held]
    );
    assert_eq!(
        <KvStores<Llama>>::KEPT,
        kept!(
            KvKeysCodes<Llama>,
            KvKeysScales<Llama>,
            KvValuesCodes<Llama>,
            KvValuesScales<Llama>
        )
    );
}

/// What the host writes a step: a `u32` a row for the tokens, the positions and the slots; a
/// sequence's 128 pages, its rows used, and the step's three bounds.
#[test]
fn a_steps_values_are_u32_rows() {
    let rows = (vec![store::<u32>(&[8])], vec![]);
    assert_eq!(
        [part(&[buffer!(TokensIds<Llama>)], &[])],
        std::slice::from_ref(&rows)
    );
    assert_eq!(<TokensStores<Llama>>::KEPT, kept!(TokensIds<Llama>));
    assert_eq!([part(&[buffer!(SlotsRows<Llama>)], &[])], [rows]);
    assert_eq!(<SlotsStores<Llama>>::KEPT, kept!(SlotsRows<Llama>));
    // A part held in one buffer is that buffer by its own name.
    assert_eq!(buffer!(PositionsAt<Llama>), store::<u32>(&[8]));
    assert_eq!(buffer!(BlocksPages<Llama>), store::<u32>(&[2, 128]));
    assert_eq!(
        [
            part(&[buffer!(BlocksPages<Llama>)], &[]),
            part(&[buffer!(BlocksUsed<Llama>)], &[]),
            part(&[buffer!(BlocksBounds<Llama>)], &[]),
            part(&[buffer!(BlocksSpans<Llama>)], &[]),
        ],
        [
            (vec![store::<u32>(&[2, 128])], vec![]),
            (vec![store::<u32>(&[2])], vec![]),
            (vec![store::<u32>(&[3])], vec![]),
            (vec![store::<u32>(&[128, 16])], vec![]),
        ]
    );
    assert_eq!(
        <BlocksStores<Llama>>::KEPT,
        kept!(
            BlocksPages<Llama>,
            BlocksUsed<Llama>,
            BlocksBounds<Llama>,
            BlocksSpans<Llama>
        )
    );
    // A sequence's seat, start and saves are one record of six beside its step code.
    assert_eq!(
        [part(
            &[
                buffer!(SeatsRecordIndices<Llama>),
                buffer!(SeatsRecordStep<Llama>)
            ],
            &[]
        )],
        [(vec![store::<i32>(&[2, 6]), store::<u32>(&[2])], vec![])]
    );
    assert_eq!(
        <SeatsStores<Llama>>::KEPT,
        kept!(SeatsRecordIndices<Llama>, SeatsRecordStep<Llama>)
    );
}

/// gemma-3-1b-it's windowed layers: one KV head of 256, held as `Kv` is.
struct Gemma;
impl KvWindowFacts for Gemma {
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
    let held = (
        vec![store::<i8>(&[1, 256]), store::<f32>(&[1])],
        vec![store::<half::bf16>(&[1, 256])],
    );
    assert_eq!(
        [
            part(
                &[
                    buffer!(KvWindowKeysCodes<Gemma>),
                    buffer!(KvWindowKeysScales<Gemma>)
                ],
                &[buffer!(KvWindowKeysStaged<Gemma>)]
            ),
            part(
                &[
                    buffer!(KvWindowValuesCodes<Gemma>),
                    buffer!(KvWindowValuesScales<Gemma>)
                ],
                &[buffer!(KvWindowValuesStaged<Gemma>)]
            ),
        ],
        [held.clone(), held]
    );
    assert_eq!(
        <KvWindowStores<Gemma>>::KEPT,
        kept!(
            KvWindowKeysCodes<Gemma>,
            KvWindowKeysScales<Gemma>,
            KvWindowValuesCodes<Gemma>,
            KvWindowValuesScales<Gemma>
        )
    );
}

/// glm-4.7-flash: a row of 512 latent lanes and a 64-lane rope key.
struct Glm;
impl LatentFacts for Glm {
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
        [part(
            &[buffer!(LatentRowLow<Glm>), buffer!(LatentRowHigh<Glm>)],
            &[]
        )],
        [(vec![half.clone(), half.clone()], vec![])]
    );
    assert_eq!(
        <LatentStores<Glm>>::KEPT,
        kept!(LatentRowLow<Glm>, LatentRowHigh<Glm>)
    );
    assert_eq!(buffer!(LatentRowLow<Glm>), half);
}

/// qwen3.5-35b-a3b's linear layers, beside a head of two drafts.
struct Qwen;
impl RecurrentFacts for Qwen {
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
        [
            part(
                &[
                    buffer!(RecurrentConvRing<Qwen>),
                    buffer!(RecurrentConvCheckpoints<Qwen>)
                ],
                &[]
            ),
            part(
                &[
                    buffer!(RecurrentSsmMatrix<Qwen>),
                    buffer!(RecurrentSsmRecords<Qwen>)
                ],
                &[]
            ),
        ],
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
    assert_eq!(
        <RecurrentStores<Qwen>>::KEPT,
        kept!(
            RecurrentConvRing<Qwen>,
            RecurrentConvCheckpoints<Qwen>,
            RecurrentSsmMatrix<Qwen>,
            RecurrentSsmRecords<Qwen>
        )
    );
}

/// A DFlash2 drafter: 8 KV heads of 128 over rows of 2048 hidden values.
struct Drafter;
impl KvRingFacts for Drafter {
    const NUM_HIDDEN_LAYERS: u64 = 6;
    const NUM_KEY_VALUE_HEADS: u64 = 8;
    const HEAD_DIM: u64 = 128;
    const SLIDING_WINDOW: u64 = 2048;
    type Act = half::bf16;
    const SEQUENCES: u64 = 1;
}
impl ContextFacts for Drafter {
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
        [
            part(&[buffer!(KvRingKeys<Drafter>)], &[]),
            part(&[buffer!(KvRingValues<Drafter>)], &[]),
        ],
        [ring.clone(), ring]
    );
    assert_eq!(
        <KvRingStores<Drafter>>::KEPT,
        kept!(KvRingKeys<Drafter>, KvRingValues<Drafter>)
    );
    assert_eq!(
        [part(
            &[
                buffer!(ContextRowsCodes<Drafter>),
                buffer!(ContextRowsGroups<Drafter>)
            ],
            &[]
        )],
        [(
            vec![store::<u8>(&[1024]), store::<half::f16>(&[32, 2])],
            vec![]
        )]
    );
    assert_eq!(
        <ContextStores<Drafter>>::KEPT,
        kept!(ContextRowsCodes<Drafter>, ContextRowsGroups<Drafter>)
    );
}

/// Two kinds woven as an inference weaves them: `Kv`'s buffers, then `Blocks`'s after them.
struct Two;
impl KvFacts for Two {
    const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
    const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
    const HEAD_DIM: u64 = C::HEAD_DIM;
    type Act = <C as Checkpoint>::Elem;
    const PAGE_ROWS: u64 = 16;
    const SEQUENCE_PAGES: u64 = 128;
    const SEQUENCES: u64 = 2;
}
impl BlocksFacts for Two {
    const LIVE: u64 = 2;
    const SEQUENCES: u64 = 2;
    const SEQUENCE_PAGES: u64 = 128;
    const REACHED: u64 = 128 * 16;
    const PAGE_ROWS: u64 = 16;
}

/// A state is held for every sequence of a step: a paged one's pages' rows for each, each
/// layer its own. A step's value is held once, whole.
/// A step is exactly its point, so the point fixes which rows are each sequence's: equal
/// shares that end at the step's last row. `Blocks` has that one fixed part, and the others
/// have none.
#[test]
fn a_steps_bounds_are_its_points() {
    const {
        assert!(Blocks::<Llama>::FIXED == 1);
        assert!(Blocks::<Llama>::bounds(0) == 0);
        assert!(Blocks::<Llama>::bounds(1) == 4);
        assert!(Blocks::<Llama>::bounds(2) == 8);
        assert!(Blocks::<Two>::bounds(Blocks::<Two>::BOUNDS[0] - 1) == 2);
        assert!(Tokens::<Llama>::FIXED == 0);
        assert!(Kv::<Llama>::FIXED == 0);
    };
}

#[test]
fn a_kind_says_how_much_of_it_is_held() {
    assert_eq!(<Kv<Two>>::HELD, 2 * 128 * 16);
    assert_eq!(<Kv<Two>>::LAYERS, 30);
    assert_eq!(<Blocks<Two>>::HELD, 1);
    assert_eq!(<Blocks<Two>>::LAYERS, 1);
}

/// A pool is told the rows each buffer holds, and that a kernel binds the staged rows as the
/// table of their chunks, 128 pages to each; the layers share the one staged buffer, and each
/// keeps its own coded one.
#[test]
fn the_staged_rows_are_bound_by_their_chunks() {
    let rows = 2 * 128 * 16;
    // The coded rows are bound as their buffer: they state no chunk.
    assert_eq!(<KvKeysCodes<Two>>::ROWS, rows);
    assert_eq!(
        (<KvKeysStaged<Two>>::ROWS, <KvKeysStaged<Two>>::CHUNK),
        (rows, 128 * 16)
    );
    assert_eq!(<KvKeysCodes<Two>>::LAYERS, 30);
    assert_eq!(<KvKeysStaged<Two>>::LAYERS, 1);
}
