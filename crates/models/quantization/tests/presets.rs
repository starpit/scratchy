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
    type Held<Q, Key> = <Key as Or>::Out<<Q as Quant>::SchemeDefault>;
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
    type Held = <<Q as Quant>::SchemeIgnoreLmHead as Or>::Out<<Q as Quant>::SchemeDefault>;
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

/// `fp8-per-tensor-static` quantizes the activation to E4M3, one scale a row of the multiply,
/// with a stored scale. MLX affine and `dense` quantize no activation.
#[test]
fn a_storage_states_what_it_quantizes_the_activation_to() {
    use storage::{Blocked, Named, Stored, Tensor, elem, side};
    type Fp8 = storage::Fp8PerTensorStatic;
    same::<<<Fp8 as Stored>::Act as Tensor>::Elem, elem::E<4, 3>>();
    same::<<<Fp8 as Stored>::Act as Blocked>::Rows, side::M>();
    same::<<<Fp8 as Stored>::Act as Blocked>::Cols, side::K>();
    assert_eq!(<<Fp8 as Stored>::Act as Named>::SUFFIX, "input_scale");
    same::<<MlxAffine<4, 64> as Stored>::Act, Unstated>();
    same::<<storage::Dense as Stored>::Act, Unstated>();
}

/// What a weight's own tensors are stored as, whole. MLX affine at 4 bits in groups of 64, of a
/// weight of 2048 outputs and 8192 inputs: its codes are eight to a u32 word, cast from nothing;
/// its scale and its offset are the checkpoint's element, one a row of a group. A dense weight
/// is the activation's element, which the checkpoint's floats are cast to, and has no scale.
#[test]
fn a_weights_tensors_answer_every_fact() {
    use storage::{Role, Stored};
    type S = MlxAffine<4, 64>;
    type Codes = <S as Stored>::Codes;
    type Scale = <S as Stored>::Scale;
    struct No;
    same::<<Codes as Role>::Held<half::f16, half::bf16, No>, u32>();
    same::<<Scale as Role>::Held<half::f16, half::bf16, No>, half::f16>();
    same::<<<S as Stored>::Offset as Role>::Held<half::f16, half::bf16, No>, half::f16>();
    assert_eq!(
        [Codes::SUFFIX, Scale::SUFFIX, <S as Stored>::Offset::SUFFIX],
        ["weight", "scales", "biases"]
    );
    assert_eq!(
        (
            Codes::ROWS.along(2048),
            Codes::PACKS.words(Codes::COLS.along(8192))
        ),
        (2048, 1024)
    );
    assert_eq!(
        (
            Scale::ROWS.along(2048),
            Scale::PACKS.words(Scale::COLS.along(8192))
        ),
        (2048, 128)
    );
    const { assert!(Codes::STATED && Scale::STATED && !Codes::CAST && !Scale::CAST) };

    type Dense = <storage::Dense as Stored>::Codes;
    same::<<Dense as Role>::Held<half::f16, half::bf16, No>, half::bf16>();
    assert_eq!(
        (
            Dense::ROWS.along(2048),
            Dense::PACKS.words(Dense::COLS.along(8192))
        ),
        (2048, 8192)
    );
    const { assert!(Dense::CAST) };
    type Unscaled = <storage::Dense as Stored>::Scale;
    same::<<Unscaled as Role>::Held<half::f16, half::bf16, No>, No>();
    const { assert!(!Unscaled::STATED) };

    // One scale a tensor covers the weight whole; a format Rust has no number of is its own.
    type Fp8 = storage::Fp8PerTensorDynamic;
    type Fp8Scale = <Fp8 as Stored>::Scale;
    assert_eq!(
        (Fp8Scale::ROWS.along(2048), Fp8Scale::COLS.along(8192)),
        (1, 1)
    );
    same::<<<Fp8 as Stored>::Codes as Role>::Held<half::f16, half::bf16, No>, storage::elem::E<4, 3>>(
    );
}

/// The pickers a weight's storage is resolved with: tables are the scheme's storages only where
/// it quantizes them, an untied embedding only where it says so, and a module map, where a
/// preset states one, holds what it does not list dense.
#[test]
fn a_tables_storage_follows_the_scheme() {
    use scratchy_quantizations::scheme_embedding::Embedding;
    use scratchy_quantizations::scheme_modules::{self, Map};
    use scratchy_quantizations::scheme_tables::Tables;
    type Mlx = MlxAffineB4G64;
    type Fp8 = Fp8DynamicPerTensor;
    same::<<<Mlx as Quant>::SchemeTables as Tables>::Of<MlxAffine<4, 64>>, MlxAffine<4, 64>>();
    same::<<<Fp8 as Quant>::SchemeTables as Tables>::Of<Fp8PerTensorDynamic>, storage::Dense>();
    same::<<<Mlx as Quant>::SchemeEmbedding as Embedding>::Of<MlxAffine<4, 64>>, storage::Dense>();
    type Qembed = MlxAffineB2G64Attn4Router8Qembed;
    same::<<<Qembed as Quant>::SchemeEmbedding as Embedding>::Of<MlxAffine<2, 64>>, MlxAffine<2, 64>>(
    );
    same::<
        <<Mlx as Quant>::SchemeModulesMap as Map>::Of<Unstated, MlxAffine<4, 64>>,
        MlxAffine<4, 64>,
    >();
    same::<<scheme_modules::Authoritative as Map>::Of<Unstated, MlxAffine<4, 64>>, storage::Dense>(
    );
    same::<
        <scheme_modules::Authoritative as Map>::Of<MlxAffine<8, 64>, MlxAffine<4, 64>>,
        MlxAffine<8, 64>,
    >();
}
