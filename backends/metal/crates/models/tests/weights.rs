// SPDX-License-Identifier: Apache-2.0
//! `forward!`'s weights of `llama.py` at smollm2-135m: where each lies in the one buffer, and
//! the generated loader over the checkpoint's own header (its tensors' names and shapes, as
//! `HuggingFaceTB/SmolLM2-135M-Instruct` states them).
//!
//! The buffer is the checkpoint's bytes and no more: 269,030,016. Main holds those, a second
//! copy of every layer's gate and up projections as the one tensor its fused kernel reads, and
//! every norm's gain again at `f16`.

use scratchy_inference::Layer;
use scratchy_inference::kernel::Format;
use scratchy_inference::state::Bytes;
use scratchy_inference::weights::{Loaded as _, Place, Refused, Source, Tensor};
use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_quantizations::Dense;
use scratchy_target_metal_models::llama::{
    EmbedTokens, LmHead, MlpGateProj, MlpUpProj, SelfAttnQProj, Weights,
};

type C = Smollm2_135m;
type Loaded<B> = Weights<C, Dense, B>;

/// A checkpoint's header: each tensor's name, element and extents.
struct Header(Vec<(String, Format, Vec<u64>)>);

/// Where a header's tensor is: which of its tensors it is.
struct Listed(usize);

impl Source for Header {
    type From = Listed;

    fn tensors<E>(
        &self,
        mut each: impl FnMut(&Tensor<'_>, &Listed) -> Result<(), E>,
    ) -> Result<(), E> {
        for (at, (name, format, shape)) in self.0.iter().enumerate() {
            let bytes = Bytes::new(shape.iter().product::<u64>() * format.bytes());
            let tensor = Tensor {
                name,
                format: *format,
                shape,
                bytes,
            };
            each(&tensor, &Listed(at))?;
        }
        Ok(())
    }
}

/// smollm2-135m's header: the tensors of layer 0 as the checkpoint states them, and the same
/// of every other layer.
fn smollm2() -> Header {
    let text = include_str!(
        "../../../../../crates/compiler/frontend/tests/weight_headers/smollm2-135m.json"
    );
    let header: serde_json::Value = serde_json::from_str(text).expect("the header is JSON");
    let mut tensors = Vec::new();
    for (name, shape) in header["tensors"].as_object().expect("its tensors") {
        let shape: Vec<u64> = (shape.as_array().expect("a shape").iter())
            .map(|extent| extent.as_u64().expect("an extent"))
            .collect();
        match name.strip_prefix("model.layers.0.") {
            Some(tail) => {
                for layer in 0..C::NUM_HIDDEN_LAYERS {
                    let name = format!("model.layers.{layer}.{tail}");
                    tensors.push((name, Format::Bf16, shape.clone()));
                }
            }
            None => tensors.push((name.clone(), Format::Bf16, shape)),
        }
    }
    Header(tensors)
}

/// Where the loader copied each tensor: which of the header's it is, its place and its bytes.
struct Copies(Vec<(usize, u64, u64)>);

impl Place<Listed> for Copies {
    type Buffer = Vec<(usize, u64, u64)>;
    type Failed = std::convert::Infallible;

    fn place(&mut self, tensor: &Tensor<'_>, from: &Listed, at: Bytes) -> Result<(), Self::Failed> {
        self.0.push((from.0, at.get(), tensor.bytes.get()));
        Ok(())
    }

    fn filled(self) -> Self::Buffer {
        self.0
    }
}

fn load(header: &Header) -> Result<Vec<(usize, u64, u64)>, Refused<std::convert::Infallible>> {
    Loaded::load(header, Copies(Vec::new())).map(|loaded| loaded.buffer().clone())
}

/// Every tensor of the checkpoint is copied once, each apart from the others, and the buffer
/// is exactly their bytes.
#[test]
fn every_tensor_is_placed_once_and_the_buffer_is_their_bytes() {
    let header = smollm2();
    let mut copies = load(&header).expect("smollm2-135m is a llama checkpoint");
    let mut listed: Vec<usize> = copies.iter().map(|(listed, _, _)| *listed).collect();
    listed.sort();
    assert_eq!(listed, (0..header.0.len()).collect::<Vec<_>>());
    copies.sort_by_key(|(_, at, _)| *at);
    let mut end = 0;
    for (listed, at, bytes) in &copies {
        let name = &header.0[*listed].0;
        assert!(*at >= end, "{name} lies over the tensor before it");
        assert_eq!(at % 16, 0, "{name}");
        end = at + bytes;
    }
    let stored: u64 = copies.iter().map(|(_, _, bytes)| bytes).sum();
    assert_eq!(stored, 269_030_016);
    assert_eq!(Loaded::<()>::LAID.bytes.get(), stored);
}

/// A layer of a weight is copied to the place the forward's kernels read it at.
#[test]
fn a_layer_of_a_weight_is_copied_where_it_is_read() {
    let header = smollm2();
    let copies = load(&header).expect("smollm2-135m is a llama checkpoint");
    let at = |name: &str| {
        let found = (copies.iter()).find(|(listed, _, _)| header.0[*listed].0 == name);
        found.expect("the tensor is copied").1
    };
    let laid = Loaded::<()>::LAID;
    let q = SelfAttnQProj::<C, Dense>::WEIGHT;
    for layer in [0, 7, 29] {
        assert_eq!(
            at(&format!("model.layers.{layer}.self_attn.q_proj.weight")),
            laid.weights[q].at(Layer::new(layer)).get()
        );
    }
    assert_eq!(
        at("model.embed_tokens.weight"),
        laid.weights[EmbedTokens::<C, Dense>::WEIGHT].offset.get()
    );
}

/// The fused MLP kernel reads a layer's gate and up projections as one buffer: the up
/// projection lies directly after the gate, in every layer.
#[test]
fn a_layers_up_projection_follows_its_gate() {
    let laid = Loaded::<()>::LAID;
    let (gate, up) = (
        MlpGateProj::<C, Dense>::WEIGHT,
        MlpUpProj::<C, Dense>::WEIGHT,
    );
    let projection = C::HIDDEN_SIZE * C::INTERMEDIATE_SIZE * 2;
    for layer in 0..C::NUM_HIDDEN_LAYERS {
        let layer = Layer::new(layer);
        assert_eq!(
            laid.weights[up].at(layer).get(),
            laid.weights[gate].at(layer).get() + projection
        );
    }
}

/// smollm2-135m ties its head to its embedding table: the checkpoint stores no `lm_head`, and
/// the head is the table's bytes.
#[test]
fn a_tied_head_is_the_embedding_tables_bytes() {
    let laid = Loaded::<()>::LAID;
    assert_eq!(
        laid.weights[LmHead::<C, Dense>::WEIGHT],
        laid.weights[EmbedTokens::<C, Dense>::WEIGHT]
    );
    assert!(
        smollm2()
            .0
            .iter()
            .all(|(name, _, _)| name != "lm_head.weight")
    );
}

/// The loader is the door: a checkpoint that lacks a layer of a weight, or holds one of
/// another element or other extents, is refused there.
#[test]
fn a_checkpoint_that_is_not_the_forwards_weights_is_refused() {
    /// A tensor of a header, to state it otherwise.
    fn tensor<'h>(header: &'h mut Header, name: &str) -> &'h mut (String, Format, Vec<u64>) {
        let found = header.0.iter_mut().find(|tensor| tensor.0 == name);
        found.expect("the checkpoint has the tensor")
    }

    let mut lacking = smollm2();
    lacking
        .0
        .retain(|tensor| tensor.0 != "model.layers.7.mlp.up_proj.weight");
    assert_eq!(
        load(&lacking),
        Err(Refused::Missing {
            weight: "mlp.up_proj",
            found: 29,
            layers: scratchy_inference::Layers::new(30),
        })
    );

    let mut widened = smollm2();
    tensor(&mut widened, "model.norm.weight").1 = Format::F32;
    assert_eq!(
        load(&widened),
        Err(Refused::Format {
            weight: "norm",
            stored: Format::F32,
            expected: Format::Bf16,
        })
    );

    let mut reshaped = smollm2();
    tensor(&mut reshaped, "model.layers.3.self_attn.k_proj.weight").2 = vec![576, 576];
    assert_eq!(
        load(&reshaped),
        Err(Refused::Shape {
            weight: "self_attn.k_proj",
            rows: scratchy_inference::Extent::new(576),
            cols: scratchy_inference::Extent::new(192),
        })
    );

    let mut deeper = smollm2();
    deeper.0.push((
        "model.layers.30.input_layernorm.weight".to_string(),
        Format::Bf16,
        vec![576],
    ));
    assert_eq!(
        load(&deeper),
        Err(Refused::Layer {
            weight: "input_layernorm",
            layer: Layer::new(30),
        })
    );
}
