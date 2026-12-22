// SPDX-License-Identifier: Apache-2.0
//! `quant!` over the real presets and schemes.
#![cfg(all(feature = "mlx-affine-b4-g64", feature = "fp8-dynamic-per-tensor"))]

use scratchy_quantizations::{Fp8DynamicPerTensor, MlxAffineB4G64, Quant, scheme_experts, storage};

/// The preset `Q` stores a weight no override names as `S`, its experts as `E`.
fn stores<Q: Quant<SchemeDefault = S, SchemeExperts = E>, S, E>() {}

/// `presets/mlx-affine-b4-g64.json`: MLX affine at 4 bits in groups of 64, experts stacked.
#[test]
fn mlx_affine_b4_g64_is_its_json() {
    stores::<MlxAffineB4G64, storage::MlxAffine<4, 64>, scheme_experts::Stacked>();
    assert_eq!(MlxAffineB4G64::QUANTIZATION_CONFIG_BITS, 4);
    assert_eq!(MlxAffineB4G64::QUANTIZATION_CONFIG_GROUP_SIZE, 64);
}

/// `presets/fp8-dynamic-per-tensor.json`: FP8 with one dynamic scale a tensor; its storage takes
/// no parameter.
#[test]
fn fp8_dynamic_per_tensor_is_its_json() {
    stores::<Fp8DynamicPerTensor, storage::Fp8PerTensorDynamic, scheme_experts::PerExpert>();
}
