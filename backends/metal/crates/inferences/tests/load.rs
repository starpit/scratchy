// SPDX-License-Identifier: Apache-2.0
//! The loader `forward!` generates for `llama.py`, on smollm2-135m's own checkpoint: each
//! tensor's bytes lie where the forward's kernels read them, the rotary table is filled, and a
//! checkpoint that is not the forward's weights is refused at the door.
//!
//! It needs a Metal 4 GPU, for the buffer the weights are held in, and the checkpoint in the
//! local Hub cache (`scr model pull`): without either it fails. Nothing is launched.

use objc2_metal::MTLBuffer;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use scratchy_models::llama::Smollm2_135m;
use scratchy_quantizations::Dense;
use scratchy_target_metal_inferences::chat::Chat;
use scratchy_target_metal_inferences::llama::{
    EmbedTokensCodes, MlpUpProjCodes, Norm, Refused, Rotary, SelfAttnQProjCodes, Weights,
};
use scratchy_target_metal_kernels::launch::{Buffer, Gpu};
use scratchy_target_metal_kernels::{AppleGpu, Layered, Step};

type C = Smollm2_135m;
type D = AppleGpu<17, false>;
type Held = Weights<C, Dense, D>;
type At = Chat<C, Dense, Step<1, 1, 1, 128, 2048, 0, 0>, D>;

const REPO: &str = "HuggingFaceTB/SmolLM2-135M-Instruct";

/// The checkpoint's one file, from the local Hub cache.
fn checkpoint() -> Vec<u8> {
    let root = hf_hub_downloader::cache::default_root();
    let path = hf_hub_downloader::cache::cached_path(&root, REPO, "main", "model.safetensors")
        .unwrap_or_else(|| panic!("{REPO}: not in the local Hub cache (`scr model pull {REPO}`)"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The weights' buffer on this machine's GPU, at the size the inference holds it at.
fn held() -> Buffer<Held> {
    let gpu = Gpu::system().expect("a Metal 4 GPU");
    Buffer::<Held>::stored::<At>(&gpu).expect("the weights' buffer")
}

/// What lies in the buffer.
fn bytes(buffer: &Buffer<Held>) -> &[u8] {
    let shared = buffer.shared();
    // SAFETY: a shared buffer's contents are `length` bytes the host reads, live while
    // `buffer` is.
    unsafe { std::slice::from_raw_parts(shared.contents().as_ptr().cast::<u8>(), shared.length()) }
}

/// Where layer `layer` of the weight `T` lies in the buffer.
fn at<T: Layered<Held>>(layer: u64) -> usize {
    (T::AT.get() + layer * T::STRIDE.get()) as usize
}

/// Each tensor is placed once, where its layer of its weight lies: a projection's as the
/// checkpoint stores it, a norm's gain cast to the element its kernels read. The rotary table
/// is each position's cos then sin at the checkpoint's base, in bf16.
#[test]
fn the_checkpoints_tensors_lie_where_the_kernels_read_them() {
    let file = checkpoint();
    let mut buffer = held();
    assert_eq!(Held::load(&[&file], &mut buffer), Ok(()));
    let held = bytes(&buffer);
    let tensors = SafeTensors::deserialize(&file).expect("a safetensors file");
    let lies = |name: &str, at: usize| {
        let tensor = tensors.tensor(name).expect("the checkpoint has the tensor");
        assert!(
            held[at..at + tensor.data().len()] == *tensor.data(),
            "{name}"
        );
    };
    lies(
        "model.embed_tokens.weight",
        at::<EmbedTokensCodes<C, Dense>>(0),
    );
    // A norm's gain is held at the element its kernels read it at, the checkpoint's scale
    // element: each of the checkpoint's floats, cast.
    let gain = tensors
        .tensor("model.norm.weight")
        .expect("the norm's gain");
    let (stored, _) = gain.data().as_chunks::<2>();
    let cast: Vec<u8> = (stored.iter())
        .flat_map(|stored| {
            let stored = half::bf16::from_le_bytes(*stored);
            half::f16::from_f32(stored.to_f32()).to_le_bytes()
        })
        .collect();
    let norm = at::<Norm<C, Dense>>(0);
    assert!(
        held[norm..norm + cast.len()] == cast[..],
        "model.norm.weight"
    );
    for layer in [0, 7, 29] {
        lies(
            &format!("model.layers.{layer}.self_attn.q_proj.weight"),
            at::<SelfAttnQProjCodes<C, Dense>>(layer),
        );
        lies(
            &format!("model.layers.{layer}.mlp.up_proj.weight"),
            at::<MlpUpProjCodes<C, Dense>>(layer),
        );
    }
    let table = at::<Rotary<C, Dense>>(0);
    let bf16 = |x: f64| half::bf16::from_f32(x as f32).to_bits().to_ne_bytes();
    for pos in [0usize, 1, 100, 8191] {
        for i in 0..32 {
            let angle = pos as f64 / 100000.0_f64.powf(2.0 * i as f64 / 64.0);
            let entry = |col: usize| {
                let at = table + (pos * 64 + col) * 2;
                [held[at], held[at + 1]]
            };
            assert_eq!(entry(i), bf16(angle.cos()), "cos at {pos}, {i}");
            assert_eq!(entry(32 + i), bf16(angle.sin()), "sin at {pos}, {i}");
        }
    }
}

/// The loader is the door: a checkpoint that lacks a weight, or holds one at another element,
/// of other extents, or of a layer the forward does not have, is refused there.
#[test]
fn a_checkpoint_that_is_not_the_forwards_weights_is_refused() {
    let mut buffer = held();
    let one = |name: &str, dtype: Dtype, shape: Vec<usize>| {
        let bytes = vec![0u8; shape.iter().product::<usize>() * dtype.bitsize() / 8];
        let view = TensorView::new(dtype, shape, &bytes).expect("a tensor");
        safetensors::serialize([(name, view)], None).expect("a safetensors file")
    };
    let refused = |file: Vec<u8>, buffer: &mut Buffer<Held>| Held::load(&[&file], buffer);

    // A float of another width is cast as it is placed; what is no float is refused.
    let counted = one("model.norm.weight", Dtype::I32, vec![576]);
    assert_eq!(
        refused(counted, &mut buffer),
        Err(Refused::Elem { weight: "norm" })
    );
    // A refusal names the tensor: a projection's own, of the tensors its storage states.
    let reshaped = one(
        "model.layers.3.self_attn.k_proj.weight",
        Dtype::BF16,
        vec![576, 576],
    );
    assert_eq!(
        refused(reshaped, &mut buffer),
        Err(Refused::Shape {
            weight: "self_attn.k_proj.codes"
        })
    );
    let deeper = one(
        "model.layers.30.input_layernorm.weight",
        Dtype::BF16,
        vec![576],
    );
    assert_eq!(
        refused(deeper, &mut buffer),
        Err(Refused::Layer {
            weight: "input_layernorm"
        })
    );
    // One tensor of the forward's, alone: every other weight is missing.
    let alone = one("model.norm.weight", Dtype::BF16, vec![576]);
    assert!(matches!(
        refused(alone, &mut buffer),
        Err(Refused::Missing { .. })
    ));
}
