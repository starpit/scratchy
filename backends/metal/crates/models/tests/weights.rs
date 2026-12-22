// SPDX-License-Identifier: Apache-2.0
//! The weights `forward!` lays for `llama.py` at smollm2-135m: where each lies in the one
//! buffer, consts of the instantiation the generated loader places a checkpoint's tensors by.

use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_quantizations::Dense;
use scratchy_target_metal_kernels::AppleGpu;
use scratchy_target_metal_models::llama::{
    EmbedTokens, LmHead, MlpGateProj, MlpUpProj, Rotary, SelfAttnQProj, Weights,
};

type C = Smollm2_135m;
type Held = Weights<C, Dense, AppleGpu<17, false>>;

/// Every weight with bytes of its own lies apart from the others, at the device's alignment,
/// and the buffer is the checkpoint's tensors and the rotary table the loader fills.
#[test]
fn every_weight_lies_apart_and_the_buffer_is_their_bytes() {
    let (laid, size) = Held::LAID;
    let mut own: Vec<(u64, u64)> = Vec::new();
    let mut stored = 0;
    for (at, (bytes, layers, _, same)) in Held::WEIGHTS.iter().enumerate() {
        if *same != at {
            continue;
        }
        let (offset, stride) = laid[at];
        assert_eq!(offset % 16, 0, "weight {at}");
        for layer in 0..*layers {
            own.push((offset + layer * stride, *bytes));
        }
        stored += bytes * layers;
    }
    own.sort();
    let mut end = 0;
    for (at, bytes) in &own {
        assert!(*at >= end, "a weight at {at} lies over the one before it");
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
    let q = SelfAttnQProj::<C, Dense>::WEIGHT;
    let (bytes, layers, _, _) = Held::WEIGHTS[q];
    assert_eq!(layers, C::NUM_HIDDEN_LAYERS);
    assert_eq!(bytes, C::HIDDEN_SIZE * C::HIDDEN_SIZE * 2);
    assert!(Held::LAID.0[q].1 >= bytes);
    assert_eq!(Held::WEIGHTS[EmbedTokens::<C, Dense>::WEIGHT].1, 1);
    assert_eq!(Held::WEIGHTS[Rotary::<C, Dense>::WEIGHT].1, 1);
}

/// The fused MLP kernel reads a layer's gate and up projections as one buffer: the up
/// projection lies directly after the gate, in every layer.
#[test]
fn a_layers_up_projection_follows_its_gate() {
    let laid = Held::LAID.0;
    let (gate, up) = (
        MlpGateProj::<C, Dense>::WEIGHT,
        MlpUpProj::<C, Dense>::WEIGHT,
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
    let (head, table) = (LmHead::<C, Dense>::WEIGHT, EmbedTokens::<C, Dense>::WEIGHT);
    assert_eq!(Held::WEIGHTS[head].3, table);
    assert_eq!(Held::LAID.0[head], Held::LAID.0[table]);
}
