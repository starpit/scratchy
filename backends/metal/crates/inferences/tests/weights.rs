// SPDX-License-Identifier: Apache-2.0
//! The weights `forward!` lays for `llama.py` at smollm2-135m: where each tensor of each lies in
//! the one buffer, consts of the instantiation the generated loader places a checkpoint's
//! tensors by. Stored dense, a weight is the one tensor, its codes.

use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_quantizations::Dense;
use scratchy_target_metal_inferences::llama::{
    EmbedTokensCodes, LmHeadCodes, MlpGateProjCodes, MlpUpProjCodes, Rotary, SelfAttnQProjCodes,
    Weights,
};
use scratchy_target_metal_kernels::AppleGpu;

type C = Smollm2_135m;
type Held = Weights<C, Dense, AppleGpu<17, false>>;

/// Every tensor with bytes of its own lies apart from the others, at the device's alignment,
/// and the buffer is the checkpoint's tensors and the rotary table the loader fills.
#[test]
fn every_weight_lies_apart_and_the_buffer_is_their_bytes() {
    let (laid, size) = Held::LAID;
    let mut own: Vec<(u64, u64)> = Vec::new();
    let mut stored = 0;
    for (at, (bytes, layers, _, same)) in Held::TENSORS.iter().enumerate() {
        if *same != at {
            continue;
        }
        let (offset, stride) = laid[at];
        assert_eq!(offset % 16, 0, "tensor {at}");
        for layer in 0..*layers {
            own.push((offset + layer * stride, *bytes));
        }
        stored += bytes * layers;
    }
    own.sort();
    let mut end = 0;
    for (at, bytes) in &own {
        assert!(*at >= end, "a tensor at {at} lies over the one before it");
        end = at + bytes;
    }
    assert!(end <= size);
    // The checkpoint's tensors, and the table: 8192 rows of 64 two-byte lanes.
    assert_eq!(stored, 269_030_016 + 8192 * 64 * 2);
    assert_eq!(size, stored);
}

/// A layer of a weight lies a stride after the layer before it.
#[test]
fn a_weights_layers_lie_a_stride_apart() {
    let q = SelfAttnQProjCodes::<C, Dense>::TENSOR;
    let (bytes, layers, _, _) = Held::TENSORS[q];
    assert_eq!(layers, C::NUM_HIDDEN_LAYERS);
    assert_eq!(bytes, C::HIDDEN_SIZE * C::HIDDEN_SIZE * 2);
    assert!(Held::LAID.0[q].1 >= bytes);
    assert_eq!(Held::TENSORS[EmbedTokensCodes::<C, Dense>::TENSOR].1, 1);
    assert_eq!(Held::TENSORS[Rotary::<C, Dense>::TENSOR].1, 1);
}

/// The fused MLP kernel reads a layer's gate and up projections as one buffer: the up
/// projection lies directly after the gate, in every layer.
#[test]
fn a_layers_up_projection_follows_its_gate() {
    let laid = Held::LAID.0;
    let (gate, up) = (
        MlpGateProjCodes::<C, Dense>::TENSOR,
        MlpUpProjCodes::<C, Dense>::TENSOR,
    );
    let projection = C::HIDDEN_SIZE * C::INTERMEDIATE_SIZE * 2;
    assert_eq!(laid[up].1, laid[gate].1);
    assert_eq!(laid[up].0, laid[gate].0 + projection);
}

/// smollm2-135m ties its head to its embedding table: the checkpoint stores no `lm_head`, and
/// the head is the table's bytes.
#[test]
fn a_tied_head_is_the_embedding_tables_bytes() {
    const { assert!(C::TIE_WORD_EMBEDDINGS) };
    let (head, table) = (
        LmHeadCodes::<C, Dense>::TENSOR,
        EmbedTokensCodes::<C, Dense>::TENSOR,
    );
    assert_eq!(Held::TENSORS[head].3, table);
    assert_eq!(Held::LAID.0[head], Held::LAID.0[table]);
}

/// llama-3.2-1b under MLX affine at 4 bits in groups of 64, the storage
/// `mlx-community/Llama-3.2-1B-Instruct-4bit` has: the extents, elements and bytes below are
/// its `model.safetensors` header's.
mod affine {
    use scratchy_models::llama::{Checkpoint, Llama3_2_1b};
    use scratchy_quantizations::MlxAffineB4G64;
    use scratchy_target_metal_inferences::llama::{
        EmbedTokensCodes, EmbedTokensOffset, EmbedTokensScale, InputLayernorm, LmHeadCodes,
        LmHeadOffset, LmHeadScale, MlpDownProjCodes, MlpDownProjScale, MlpGateProjCodes,
        MlpUpProjCodes, Norm, SelfAttnKProjCodes, SelfAttnKProjScale, SelfAttnQProjCodes,
        SelfAttnQProjOffset, SelfAttnQProjScale, Weights,
    };
    use scratchy_target_metal_kernels::{AppleGpu, Elem, Value};

    type C = Llama3_2_1b;
    type Q = MlxAffineB4G64;
    type Held = Weights<C, Q, AppleGpu<17, false>>;

    /// A tensor's rows, its columns and its element.
    fn stored<V: Value>() -> (u64, u64, u64) {
        (V::ROWS.get(), V::COLS.get(), <V::Elem as Elem>::IS)
    }

    /// A weight is three tensors, an output a row: its codes, eight to a u32 word, and a scale
    /// and an offset a group of 64 inputs, at the element the checkpoint states its scales in.
    #[test]
    fn a_weight_is_its_codes_its_scales_and_its_offsets() {
        let (word, scale) = (<u32 as Elem>::IS, <half::f16 as Elem>::IS);
        assert_eq!(stored::<SelfAttnQProjCodes<C, Q>>(), (2048, 256, word));
        assert_eq!(stored::<SelfAttnQProjScale<C, Q>>(), (2048, 32, scale));
        assert_eq!(stored::<SelfAttnQProjOffset<C, Q>>(), (2048, 32, scale));
        assert_eq!(stored::<SelfAttnKProjCodes<C, Q>>(), (512, 256, word));
        assert_eq!(stored::<SelfAttnKProjScale<C, Q>>(), (512, 32, scale));
        assert_eq!(stored::<MlpGateProjCodes<C, Q>>(), (8192, 256, word));
        assert_eq!(stored::<MlpDownProjCodes<C, Q>>(), (2048, 1024, word));
        assert_eq!(stored::<MlpDownProjScale<C, Q>>(), (2048, 128, scale));
        // The scheme quantizes its tables, and the table is stored as stated, a token a row.
        assert_eq!(stored::<EmbedTokensCodes<C, Q>>(), (128_256, 256, word));
        assert_eq!(stored::<EmbedTokensScale<C, Q>>(), (128_256, 32, scale));
        // A norm's gain has no quantized form: one row, at the scales' element.
        assert_eq!(stored::<InputLayernorm<C, Q>>(), (1, 2048, scale));
        assert_eq!(stored::<Norm<C, Q>>(), (1, 2048, scale));
    }

    /// A chip with the matrix unit holds a weight's 4-bit codes signed, each less eight, as
    /// the unit's int8 by int4 product reads them: the loader flips the top bit of each code
    /// of a word as it places it. A chip without holds them as the checkpoint stores them,
    /// and scales, offsets and a norm's gain are held as stored on both.
    #[test]
    fn a_chip_with_the_matrix_unit_holds_the_codes_signed() {
        use scratchy_target_metal_kernels::Held as HeldIn;
        type Stored = Weights<C, Q, AppleGpu<16, false>>;
        fn flips<V: HeldIn<Held> + HeldIn<Stored>>() -> (u32, u32) {
            (
                <V as HeldIn<Held>>::FLIP.get(),
                <V as HeldIn<Stored>>::FLIP.get(),
            )
        }
        assert_eq!(flips::<SelfAttnQProjCodes<C, Q>>(), (0x8888_8888, 0));
        assert_eq!(flips::<MlpDownProjCodes<C, Q>>(), (0x8888_8888, 0));
        assert_eq!(flips::<EmbedTokensCodes<C, Q>>(), (0x8888_8888, 0));
        assert_eq!(flips::<LmHeadCodes<C, Q>>(), (0x8888_8888, 0));
        assert_eq!(flips::<SelfAttnQProjScale<C, Q>>(), (0, 0));
        assert_eq!(flips::<SelfAttnQProjOffset<C, Q>>(), (0, 0));
        assert_eq!(flips::<InputLayernorm<C, Q>>(), (0, 0));
        // Stored dense, a weight's one tensor is its values: none is flipped.
        type Dense = scratchy_quantizations::Dense;
        assert_eq!(
            <SelfAttnQProjCodes<C, Dense> as HeldIn<Weights<C, Dense, AppleGpu<17, false>>>>::FLIP
                .get(),
            0
        );
    }

    /// The buffer is the checkpoint's 372 tensors, and the rotary table the loader fills: a row
    /// a position of 131072, 64 two-byte lanes.
    #[test]
    fn the_buffer_is_the_checkpoints_bytes_and_the_table() {
        let mut own = 0;
        let mut tensors = 0;
        for (at, (bytes, layers, _, same)) in Held::TENSORS.iter().enumerate() {
            if *same == at {
                own += bytes * layers;
                tensors += layers;
            }
        }
        let table = C::MAX_POSITION_EMBEDDINGS * C::HEAD_DIM * 2;
        assert_eq!(table, 131_072 * 64 * 2);
        assert_eq!(own, 695_242_752 + table);
        assert_eq!(tensors, 372 + 1);
        assert_eq!(Held::LAID.1, own);
    }

    /// The fused MLP kernel's one buffer: a layer's up projection's codes directly after its
    /// gate's.
    #[test]
    fn a_layers_up_codes_follow_its_gates() {
        let laid = Held::LAID.0;
        let (gate, up) = (
            MlpGateProjCodes::<C, Q>::TENSOR,
            MlpUpProjCodes::<C, Q>::TENSOR,
        );
        assert_eq!(laid[up].1, laid[gate].1);
        assert_eq!(laid[up].0, laid[gate].0 + 8192 * 256 * 4);
    }

    /// The checkpoint ties its head to its table, so the head is stored as the table is and
    /// each of its tensors is the table's bytes.
    #[test]
    fn a_tied_head_is_each_of_the_tables_tensors() {
        const { assert!(C::TIE_WORD_EMBEDDINGS) };
        for (head, table) in [
            (
                LmHeadCodes::<C, Q>::TENSOR,
                EmbedTokensCodes::<C, Q>::TENSOR,
            ),
            (
                LmHeadScale::<C, Q>::TENSOR,
                EmbedTokensScale::<C, Q>::TENSOR,
            ),
            (
                LmHeadOffset::<C, Q>::TENSOR,
                EmbedTokensOffset::<C, Q>::TENSOR,
            ),
        ] {
            assert_eq!(Held::TENSORS[head].3, table);
            assert_eq!(Held::LAID.0[head], Held::LAID.0[table]);
        }
    }
}
