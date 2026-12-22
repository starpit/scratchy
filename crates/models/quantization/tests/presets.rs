// SPDX-License-Identifier: Apache-2.0
//! `quant!` over the real presets and schemes.
#![cfg(all(
    feature = "mlx-affine-b4-g64",
    feature = "mlx-affine-b4-g64-mlp8-router8",
    feature = "mlx-affine-b2-g64-attn4-router8-qembed",
    feature = "fp8-dynamic-per-tensor"
))]

use scratchy_quantizations::storage::{Fp8PerTensorDynamic, MlxAffine, Or, Unstated};
use scratchy_quantizations::{
    Dense, Fp8DynamicPerTensor, MlxAffineB2G64Attn4Router8Qembed, MlxAffineB4G64,
    MlxAffineB4G64Mlp8Router8, Quant, scheme_embedding, scheme_experts, scheme_norm_gain,
    scheme_tables, storage,
};

/// `A` and `B` are one type.
fn same<A: Is<B>, B>() {}
trait Is<T> {}
impl<T> Is<T> for T {}

/// `presets/mlx-affine-b4-g64.json`: MLX affine at 4 bits in groups of 64, experts stacked,
/// tables quantized, gains stored whole. It states no `embedding`, no override and no `ignore`.
#[test]
fn mlx_affine_b4_g64_is_its_json() {
    type Q = MlxAffineB4G64;
    same::<<Q as Quant>::SchemeDefault, MlxAffine<4, 64>>();
    same::<<Q as Quant>::SchemeExperts, scheme_experts::Stacked>();
    same::<<Q as Quant>::SchemeTables, scheme_tables::Quantized>();
    same::<<Q as Quant>::SchemeNormGain, scheme_norm_gain::Full>();
    same::<<Q as Quant>::SchemeOverridesMlpGateProj, Unstated>();
    same::<<Q as Quant>::SchemeEmbedding, scheme_embedding::Dense>();
    same::<<Q as Quant>::SchemeIgnoreLmHead, Unstated>();
    assert_eq!(Q::QUANTIZATION_CONFIG_BITS, 4);
    assert_eq!(Q::QUANTIZATION_CONFIG_GROUP_SIZE, 64);
}

/// `presets/mlx-affine-b4-g64-mlp8-router8.json`: `{"bits": 8}` over a default of 4 bits in
/// groups of 64 is 8 bits in the default's groups of 64.
#[test]
fn an_override_takes_what_it_omits_from_the_default() {
    type Q = MlxAffineB4G64Mlp8Router8;
    same::<<Q as Quant>::SchemeDefault, MlxAffine<4, 64>>();
    same::<<Q as Quant>::SchemeOverridesMlpGateProj, MlxAffine<8, 64>>();
    same::<<Q as Quant>::SchemeOverridesMlpUpProj, MlxAffine<8, 64>>();
    same::<<Q as Quant>::SchemeOverridesMlpDownProj, MlxAffine<8, 64>>();
    same::<<Q as Quant>::SchemeOverridesRouterProj, MlxAffine<8, 64>>();
    // A key another preset states, which this one does not.
    same::<<Q as Quant>::SchemeOverridesSelfAttnQProj, Unstated>();
}

/// The first storage stated: the override where the preset states one, else the default.
#[test]
fn an_unstated_override_falls_to_the_default() {
    type Held<Q, Key> = <Key as Or<<Q as Quant>::SchemeDefault>>::Out;
    type Mlp8 = MlxAffineB4G64Mlp8Router8;
    same::<Held<Mlp8, <Mlp8 as Quant>::SchemeOverridesMlpGateProj>, MlxAffine<8, 64>>();
    same::<Held<Mlp8, <Mlp8 as Quant>::SchemeOverridesSelfAttnQProj>, MlxAffine<4, 64>>();
}

/// `presets/mlx-affine-b2-g64-attn4-router8-qembed.json`: overrides above a 2-bit default, and
/// the embedding quantized too.
#[test]
fn overrides_sit_above_a_low_default() {
    type Q = MlxAffineB2G64Attn4Router8Qembed;
    same::<<Q as Quant>::SchemeDefault, MlxAffine<2, 64>>();
    same::<<Q as Quant>::SchemeOverridesSelfAttnQProj, MlxAffine<4, 64>>();
    same::<<Q as Quant>::SchemeOverridesEmbedTokens, MlxAffine<4, 64>>();
    same::<<Q as Quant>::SchemeOverridesLmHead, MlxAffine<4, 64>>();
    same::<<Q as Quant>::SchemeOverridesMlpRouter, MlxAffine<8, 64>>();
    same::<<Q as Quant>::SchemeEmbedding, scheme_embedding::Quantized>();
}

/// `presets/fp8-dynamic-per-tensor.json`: its storage takes no parameter. It states no `tables`
/// and no `norm_gain`, so tables are dense and a gain is its offset; it keeps `lm_head` dense.
#[test]
fn fp8_dynamic_per_tensor_has_the_implicit_values() {
    type Q = Fp8DynamicPerTensor;
    same::<<Q as Quant>::SchemeDefault, Fp8PerTensorDynamic>();
    same::<<Q as Quant>::SchemeExperts, scheme_experts::PerExpert>();
    same::<<Q as Quant>::SchemeTables, scheme_tables::Dense>();
    same::<<Q as Quant>::SchemeNormGain, scheme_norm_gain::Offset>();
    same::<<Q as Quant>::SchemeEmbedding, scheme_embedding::Dense>();
    same::<<Q as Quant>::SchemeIgnoreLmHead, storage::Dense>();
    // An ignore is read before the default: `lm_head` is held dense.
    type Held = <<Q as Quant>::SchemeIgnoreLmHead as Or<<Q as Quant>::SchemeDefault>>::Out;
    same::<Held, storage::Dense>();
}

/// A checkpoint no preset applies to: no scheme, so every weight is dense and nothing is
/// overridden or ignored.
#[test]
fn dense_states_no_scheme() {
    same::<<Dense as Quant>::SchemeDefault, storage::Dense>();
    same::<<Dense as Quant>::SchemeTables, scheme_tables::Dense>();
    same::<<Dense as Quant>::SchemeNormGain, scheme_norm_gain::Offset>();
    same::<<Dense as Quant>::SchemeExperts, scheme_experts::Unstated>();
    same::<<Dense as Quant>::SchemeOverridesMlpGateProj, Unstated>();
    same::<<Dense as Quant>::SchemeEmbedding, scheme_embedding::Dense>();
    same::<<Dense as Quant>::SchemeIgnoreLmHead, Unstated>();
}

/// `schemes.json`'s `mlx-affine`: codes of `bits`-bit integers packed into u32 words at
/// `weight`, and a scale and an offset at the checkpoint's dtype, one a group of `group_size`
/// inputs, at `scales` and `biases`. It quantizes no activation.
#[test]
fn mlx_affine_stores_codes_a_scale_and_an_offset() {
    use storage::{Blocked, Named, Packed, Stored, Tensor, elem, side};
    type S = MlxAffine<4, 64>;
    same::<<<S as Stored>::Codes as Tensor>::Elem, elem::U<4>>();
    same::<<<S as Stored>::Codes as Packed>::Word, elem::U<32>>();
    same::<<<S as Stored>::Scale as Tensor>::Elem, elem::Checkpoint>();
    same::<<<S as Stored>::Scale as Blocked>::Rows, side::Count<1>>();
    same::<<<S as Stored>::Scale as Blocked>::Cols, side::Count<64>>();
    same::<<S as Stored>::Act, Unstated>();
    assert_eq!(
        [
            <<S as Stored>::Codes as Named>::SUFFIX,
            <<S as Stored>::Scale as Named>::SUFFIX,
            <<S as Stored>::Offset as Named>::SUFFIX,
        ],
        ["weight", "scales", "biases"]
    );
}

/// `fp8-per-tensor-static`: E4M3 codes, one scale a tensor, and the activation quantized to
/// E4M3 with a stored scale. `dense`: the activation's element, and nothing else.
#[test]
fn fp8_and_dense_store_what_their_schemes_state() {
    use storage::{Blocked, Named, Stored, Tensor, elem, side};
    type Fp8 = storage::Fp8PerTensorStatic;
    same::<<<Fp8 as Stored>::Codes as Tensor>::Elem, elem::E<4, 3>>();
    same::<<<Fp8 as Stored>::Scale as Blocked>::Rows, side::N>();
    same::<<<Fp8 as Stored>::Scale as Blocked>::Cols, side::K>();
    same::<<<Fp8 as Stored>::Act as Tensor>::Elem, elem::E<4, 3>>();
    same::<<<Fp8 as Stored>::Act as Blocked>::Rows, side::M>();
    assert_eq!(<<Fp8 as Stored>::Act as Named>::SUFFIX, "input_scale");

    same::<<<storage::Dense as Stored>::Codes as Tensor>::Elem, elem::Act>();
    same::<<storage::Dense as Stored>::Scale, Unstated>();
}
