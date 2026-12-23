// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/embed.metal`.
//!
//! The gather claims a step's `Tokens`: where it lies, its ids are that kind's held buffers.
//!
//! ```no_run
//! use scratchy_target_metal_kernels::embed::EmbedLies;
//! use scratchy_target_metal_kernels::launch::{Address, Layer};
//! use scratchy_target_metal_kernels::state::{TokensFacts, TokensHeld};
//! fn lies<S: TokensFacts>(y: Address, codes: Address, ids: &TokensHeld<S>) -> EmbedLies<'_, S> {
//!     EmbedLies { y, table_codes: codes, ids, ids_layer: Layer::new(0) }
//! }
//! ```
//!
//! A state of another kind is not passed where it claims that one: a step's positions are
//! not its tokens.
//!
//! ```compile_fail,E0308
//! use scratchy_target_metal_kernels::embed::EmbedLies;
//! use scratchy_target_metal_kernels::launch::{Address, Layer};
//! use scratchy_target_metal_kernels::state::{PositionsFacts, PositionsHeld, TokensFacts};
//! fn lies<S: TokensFacts + PositionsFacts>(
//!     y: Address,
//!     codes: Address,
//!     ids: &PositionsHeld<S>,
//! ) -> EmbedLies<'_, S> {
//!     EmbedLies { y, table_codes: codes, ids, ids_layer: Layer::new(0) }
//! }
//! ```

// A gather: each token's row of the table.
scratchy_inference_macros::kernel! {
    embed in "embed",
    symbols: {
        (elem(table.codes), elem(table.scale)) = (f16, none) => embed_f16_specialized,
        (elem(table.codes), elem(table.scale)) = (bf16, none) => embed_bf16_specialized,
    },
    state: { ids: crate::state::Tokens },
    stored: { table: table },
    claims: { y = embed(ids, table) },
    gathers: y,
    shape: { y = [ids.ids[0], cols(table)] of elem(table) live ids },
    const: {
        EMBED_M = ids.ids[0],
        EMBED_HIDDEN_SIZE = cols(table),
    },
    bind: { out = write y, table = read table.codes, indices = read ids.ids },
    grid: [div_ceil(ids.ids[0], 256), 1, 1] of [256, 1, 1],
    live: [y],
}
