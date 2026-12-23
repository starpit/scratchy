// SPDX-License-Identifier: Apache-2.0
//! The buffers Metal's kernels hold each kind of state in, and each value the host writes a
//! step: one `state!` per kind, which also names the kind here. The layouts are the shaders'
//! own, so they are stated beside the kernels that read them.
//!
//! The host writes a step's values in place, through the held kind:
//!
//! ```no_run
//! use scratchy_target_metal_kernels::state::{BlocksFacts, BlocksHeld};
//! struct At;
//! impl BlocksFacts for At {
//!     const LIVE: u64 = 8;
//!     const SEQUENCES: u64 = 1;
//!     const SEQUENCE_PAGES: u64 = 128;
//!     const REACHED: u64 = 128 * 16;
//!     const PAGE_ROWS: u64 = 16;
//! }
//! fn step(blocks: &mut BlocksHeld<At>) {
//!     blocks.write_used_rows()[0] = 8;
//! }
//! ```
//!
//! A step's bounds are its point's, so they have no such door: a step whose bounds end before
//! its rows, which the rows attention would walk past forever, cannot be written.
//!
//! ```compile_fail,E0599
//! use scratchy_target_metal_kernels::state::{BlocksFacts, BlocksHeld};
//! struct At;
//! impl BlocksFacts for At {
//!     const LIVE: u64 = 8;
//!     const SEQUENCES: u64 = 1;
//!     const SEQUENCE_PAGES: u64 = 128;
//!     const REACHED: u64 = 128 * 16;
//!     const PAGE_ROWS: u64 = 16;
//! }
//! fn step(blocks: &mut BlocksHeld<At>) {
//!     blocks.write_bounds_rows()[1] = 1;
//! }
//! ```
//!
//! What is kept from step to step is one state at every point that steps it: a held kind is
//! the same buffers under another weave that holds each of them alike.
//!
//! ```no_run
//! use scratchy_models::llama::{Checkpoint, Smollm2_135m as C};
//! use scratchy_target_metal_kernels::state::{KvFacts, KvHeld};
//! struct At<const TOKENS: u64, const SEQUENCE_PAGES: u64>;
//! impl<const TOKENS: u64, const SEQUENCE_PAGES: u64> KvFacts for At<TOKENS, SEQUENCE_PAGES> {
//!     const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
//!     const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
//!     const HEAD_DIM: u64 = C::HEAD_DIM;
//!     type Act = <C as Checkpoint>::Elem;
//!     const PAGE_ROWS: u64 = 16;
//!     const SEQUENCE_PAGES: u64 = SEQUENCE_PAGES;
//!     const SEQUENCES: u64 = 1;
//! }
//! fn step(kv: &KvHeld<At<1, 128>>) -> &KvHeld<At<64, 128>> {
//!     kv.woven()
//! }
//! let _ = step as fn(_) -> _;
//! ```
//!
//! Under a weave that holds one otherwise, here a sequence of fewer pages, it does not build:
//!
//! ```compile_fail,E0080
//! use scratchy_models::llama::{Checkpoint, Smollm2_135m as C};
//! use scratchy_target_metal_kernels::state::{KvFacts, KvHeld};
//! struct At<const TOKENS: u64, const SEQUENCE_PAGES: u64>;
//! impl<const TOKENS: u64, const SEQUENCE_PAGES: u64> KvFacts for At<TOKENS, SEQUENCE_PAGES> {
//!     const NUM_HIDDEN_LAYERS: u64 = C::NUM_HIDDEN_LAYERS;
//!     const NUM_KEY_VALUE_HEADS: u64 = C::NUM_KEY_VALUE_HEADS;
//!     const HEAD_DIM: u64 = C::HEAD_DIM;
//!     type Act = <C as Checkpoint>::Elem;
//!     const PAGE_ROWS: u64 = 16;
//!     const SEQUENCE_PAGES: u64 = SEQUENCE_PAGES;
//!     const SEQUENCES: u64 = 1;
//! }
//! fn step(kv: &KvHeld<At<1, 128>>) -> &KvHeld<At<64, 64>> {
//!     kv.woven()
//! }
//! let _ = step as fn(_) -> _;
//! ```
//!
//! What one inference returns is what the next takes, read where the kernels wrote it: a
//! step's tokens are held at the place of a value of their element and their size, in the
//! region of the inference that returns it.
//!
//! ```no_run
//! use scratchy_target_metal_kernels::launch::{Buffer, Bytes};
//! use scratchy_target_metal_kernels::state::{TokensFacts, TokensHeld};
//! use scratchy_target_metal_kernels::{Cols, Placed, Rows, Value};
//! struct At;
//! impl TokensFacts for At {
//!     const TOKENS: u64 = 1;
//!     const LIVE: u64 = 1;
//! }
//! struct Region;
//! struct Sampled;
//! impl Value for Sampled {
//!     type Elem = u32;
//!     const ROWS: Rows = Rows::new(1);
//!     const COLS: Cols = Cols::new(1);
//! }
//! impl Placed for Sampled {
//!     type In = Region;
//!     const AT: Bytes = Bytes::new(64);
//! }
//! fn next(from: &Buffer<Region>) -> TokensHeld<At> {
//!     TokensHeld::fed::<Sampled>(from)
//! }
//! let _ = next as fn(_) -> _;
//! ```
//!
//! A value of another size is not the next one's tokens: a step of two rows is not fed the
//! one token a step returns.
//!
//! ```compile_fail,E0080
//! use scratchy_target_metal_kernels::launch::{Buffer, Bytes};
//! use scratchy_target_metal_kernels::state::{TokensFacts, TokensHeld};
//! use scratchy_target_metal_kernels::{Cols, Placed, Rows, Value};
//! struct At;
//! impl TokensFacts for At {
//!     const TOKENS: u64 = 2;
//!     const LIVE: u64 = 2;
//! }
//! struct Region;
//! struct Sampled;
//! impl Value for Sampled {
//!     type Elem = u32;
//!     const ROWS: Rows = Rows::new(1);
//!     const COLS: Cols = Cols::new(1);
//! }
//! impl Placed for Sampled {
//!     type In = Region;
//!     const AT: Bytes = Bytes::new(64);
//! }
//! fn next(from: &Buffer<Region>) -> TokensHeld<At> {
//!     TokensHeld::fed::<Sampled>(from)
//! }
//! let _ = next as fn(_) -> _;
//! ```
//!
//! Nor is a value of another element: a row of logits is no step's tokens.
//!
//! ```compile_fail,E0271
//! use scratchy_target_metal_kernels::launch::{Buffer, Bytes};
//! use scratchy_target_metal_kernels::state::{TokensFacts, TokensHeld};
//! use scratchy_target_metal_kernels::{Cols, Placed, Rows, Value};
//! struct At;
//! impl TokensFacts for At {
//!     const TOKENS: u64 = 1;
//!     const LIVE: u64 = 1;
//! }
//! struct Region;
//! struct Logits;
//! impl Value for Logits {
//!     type Elem = f32;
//!     const ROWS: Rows = Rows::new(1);
//!     const COLS: Cols = Cols::new(1);
//! }
//! impl Placed for Logits {
//!     type In = Region;
//!     const AT: Bytes = Bytes::new(64);
//! }
//! fn next(from: &Buffer<Region>) -> TokensHeld<At> {
//!     TokensHeld::fed::<Logits>(from)
//! }
//! let _ = next as fn(_) -> _;
//! ```

/// The int8 KV codec's numbers (`scratchy_layers::kv_int8`, every target's), as the kernels of
/// `shaders/kv_int8.h` read them: the sign hash's seed, its two rounds' shift and multiplier and
/// its last shift, and the largest positive code and the most negative one.
pub const CODEC_SIGN_SEED: u64 = scratchy_layers::kv_int8::SIGN_SEED;
pub const CODEC_SIGN_SHIFT_1: u64 = scratchy_layers::kv_int8::SIGN_ROUNDS[0].0 as u64;
pub const CODEC_SIGN_MUL_1: u64 = scratchy_layers::kv_int8::SIGN_ROUNDS[0].1;
pub const CODEC_SIGN_SHIFT_2: u64 = scratchy_layers::kv_int8::SIGN_ROUNDS[1].0 as u64;
pub const CODEC_SIGN_MUL_2: u64 = scratchy_layers::kv_int8::SIGN_ROUNDS[1].1;
pub const CODEC_SIGN_LAST_SHIFT: u64 = scratchy_layers::kv_int8::SIGN_LAST_SHIFT as u64;
pub const CODEC_MAX_CODE: f64 = scratchy_layers::kv_int8::MAX_CODE as f64;
pub const CODEC_MIN_CODE: f64 = scratchy_layers::kv_int8::MIN_CODE as f64;

/// The pages of one chunk of a paged store: a paged buffer is bound as the table of its chunks.
pub const CHUNK_PAGES: u64 = 128;

// A KV row is kept coded (`shaders/kv_int8.h`): a head's `head_dim` codes and the one scale
// they share. A layer's kernels also hold the rows a step reads at the activations' element,
// which the next layer overwrites; they bind those as the table of their chunks
// (`shaders/rope.metal`'s `kv_cache_k`, a `uint64_t` a chunk).
//
// A scale reads zero until its row is written: decode reads every key of the pages a step
// names, and one no kernel wrote yet decodes to zero. So do the staged rows, which attention
// stages just past the rows a sequence holds. A code is read times its scale, so the codes
// are `raw`: whatever lay there times zero is zero.
scratchy_inference_macros::state! {
    stores of scratchy_models::state::Kv {
        keys: {
            raw codes: [num_key_value_heads, head_dim] of i8,
            scales: [num_key_value_heads] of f32,
            scratch staged: [num_key_value_heads, head_dim] of act by chunks of crate::state::CHUNK_PAGES * page_rows,
        },
        values: {
            raw codes: [num_key_value_heads, head_dim] of i8,
            scales: [num_key_value_heads] of f32,
            scratch staged: [num_key_value_heads, head_dim] of act by chunks of crate::state::CHUNK_PAGES * page_rows,
        },
    }
}

// A windowed KV cache is held as `Kv` is: the same pages of the same coded rows.
scratchy_inference_macros::state! {
    stores of scratchy_models::state::KvWindow {
        keys: {
            raw codes: [num_key_value_heads, head_dim] of i8,
            scales: [num_key_value_heads] of f32,
            scratch staged: [num_key_value_heads, head_dim] of act by chunks of crate::state::CHUNK_PAGES * page_rows,
        },
        values: {
            raw codes: [num_key_value_heads, head_dim] of i8,
            scales: [num_key_value_heads] of f32,
            scratch staged: [num_key_value_heads, head_dim] of act by chunks of crate::state::CHUNK_PAGES * page_rows,
        },
    }
}

// A latent row is the latent then the rope key, never coded, held as its two halves
// (`shaders/mla.metal`: lane `e` of a row is in the low half when `e < HALF`).
scratchy_inference_macros::state! {
    stores of scratchy_models::state::Latent {
        row = latent + rope: {
            low: [(kv_lora_rank + qk_rope_head_dim) / 2] of act,
            high: [(kv_lora_rank + qk_rope_head_dim) / 2] of act,
        },
    }
}

// A recurrent state is `f32` (`shaders/gdn_state.h`): a sequence's conv ring and its matrix,
// each at its seat. A draft lane keeps a conv ring for each of a step's drafts and the one
// before them, and the two areas of records a later step replays the matrix from, one record a
// row: its conv output and each value head's two gates.
scratchy_inference_macros::state! {
    stores of scratchy_models::state::Recurrent {
        conv: {
            ring: [gdn_conv_dim, linear_conv_kernel_dim - 1] of f32,
            checkpoints: [spec_drafts + 1, gdn_conv_dim, linear_conv_kernel_dim - 1] of f32,
        },
        ssm: {
            matrix: [linear_num_value_heads, linear_value_head_dim, linear_key_head_dim] of f32,
            records: [2 * (spec_drafts + 1), gdn_conv_dim + 2 * linear_num_value_heads] of f32,
        },
    }
}

// A drafter's rings (`shaders/dflash2.metal`), at the activations' element: a sequence's
// `sliding_window` rows of each, the keys head by head and the values a head's lanes by row.
scratchy_inference_macros::state! {
    stores of scratchy_models::state::KvRing {
        keys: { ring: [num_key_value_heads, head_dim] of act },
        values: { ring: [num_key_value_heads, head_dim] of act },
    }
}

// A drafter's context rows, coded: a row's values at four bits each, and a scale and a minimum
// for every 64 of them.
scratchy_inference_macros::state! {
    stores of scratchy_models::state::Context {
        rows: {
            codes: [hidden_size / 2] of u8,
            groups: [hidden_size / 64, 2] of f16,
        },
    }
}

// What the host writes each step.

scratchy_inference_macros::state! {
    stores of scratchy_models::state::Tokens {
        ids: { host ids: [tokens] of u32 },
    }
}

scratchy_inference_macros::state! {
    stores of scratchy_models::state::Positions {
        at: { host rows: [tokens] of u32 },
    }
}

// A row's slot is its page times the page's rows, plus its place in the page.
scratchy_inference_macros::state! {
    stores of scratchy_models::state::Slots {
        rows: { host mapping: [tokens] of u32 },
    }
}

// A sequence's pages, `sequence_pages` to each; its rows used; and the step's bounds, which
// the point fixes: no step writes them.
scratchy_inference_macros::state! {
    stores of scratchy_models::state::Blocks {
        pages: { host table: [sequences, sequence_pages] of u32 },
        used: { host rows: [sequences] of u32 },
        bounds: { fixed rows: [sequences + 1] of u32 },
        spans: { host ids: [sequence_pages, page_rows] of u32 },
    }
}

// The sampled rows, each as its row of the step, and their count. Then the drawn ones as
// `shaders/sampling.metal` reads them: which sampled row each is; a record of
// `sampling::RECORD` words a row, which the host writes its temperature, its cuts and its draw
// in and the kernels the rest; each penalty; and each history, a row of ids. What the
// sampler reads of the point, its `consts`, is the point's: no step writes it. How often a
// penalized row's history holds each token is the kernels' own to count, in `seen`: the
// thread that reads a count clears it, so it is zero from step to step, as Metal makes it.
scratchy_inference_macros::state! {
    stores of scratchy_models::state::Sampling {
        rows: { host indices: [sequences] of u32 },
        count: { host rows: [1] of u32 },
        which: { host indices: [drawn] of u32 },
        row = temperature + top_k + top_p + min_p + draw: {
            host state: [drawn, crate::sampling::RECORD] of u32,
        },
        repetition: { host rows: [drawn] of f32 },
        frequency: { host rows: [drawn] of f32 },
        presence: { host rows: [drawn] of f32 },
        prompt: { host ids: [drawn, history] of i32 },
        generated: { host ids: [drawn, history] of i32 },
        fixed consts: [4] of u32 = crate::sampling::consts(at, drawn, history),
        own seen: [crate::sampling::penalized(drawn, history), vocab_size] of u32,
    }
}

// A sequence's seat, what it starts from and what it saves are one record of six
// (`shaders/gdn_state.h`'s `GdnSeqSlots`), beside the step's code for it.
scratchy_inference_macros::state! {
    stores of scratchy_models::state::Seats {
        record = seat + from + saves: {
            host indices: [sequences, 6] of i32,
            host step: [sequences] of u32,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Step, Workload};

    /// The blocks of a step at a point of the workload.
    struct At<W>(core::marker::PhantomData<W>);
    impl<W: Workload> BlocksFacts for At<W> {
        const LIVE: u64 = W::LIVE;
        const SEQUENCES: u64 = W::SEQUENCES;
        const SEQUENCE_PAGES: u64 = W::SEQUENCE_PAGES;
        const REACHED: u64 = W::REACHED;
        const PAGE_ROWS: u64 = W::PAGE_ROWS;
    }

    /// What `held` holds of its bounds, as the kernels read them.
    fn bounds<W: Workload>(held: &mut BlocksHeld<At<W>>) -> Vec<u32> {
        let entries = <BlocksBoundsRows<At<W>>>::BYTES as usize / size_of::<u32>();
        let (placed, _) = held.bounds_rows.bytes().as_chunks::<{ size_of::<u32>() }>();
        (placed.iter().take(entries))
            .map(|entry| u32::from_ne_bytes(*entry))
            .collect()
    }

    /// The host writes a step's own values in place, each buffer at its declared extent.
    #[test]
    fn the_host_writes_a_steps_values_where_they_are_held() {
        let gpu = crate::launch::Gpu::system().expect("a Metal 4 GPU");
        let mut blocks =
            BlocksHeld::<At<Step<8, 8, 2, 128, 2048, 0, 0>>>::hold(&gpu).expect("the blocks");
        assert_eq!(blocks.write_used_rows().len(), 2);
        assert_eq!(blocks.write_pages_table().len(), 2 * 128);
        assert_eq!(blocks.write_spans_ids().len(), 128 * 16);
        blocks.write_used_rows().copy_from_slice(&[5, 9]);
        assert_eq!(blocks.write_used_rows(), [5, 9]);
        // Writing them leaves the bounds the point's.
        assert_eq!(bounds(&mut blocks), [0, 4, 8]);
    }

    /// Held, a step's bounds are already its point's: each sequence's equal share of the
    /// step's rows, ending at the step's last. Needs a Metal 4 GPU, for the buffers; nothing is
    /// launched.
    #[test]
    fn a_steps_bounds_are_placed_when_its_blocks_are_held() {
        let gpu = crate::launch::Gpu::system().expect("a Metal 4 GPU");
        let mut one =
            BlocksHeld::<At<Step<8, 8, 1, 128, 2048, 0, 0>>>::hold(&gpu).expect("the blocks");
        assert_eq!(bounds(&mut one), [0, 8]);
        let mut each =
            BlocksHeld::<At<Step<8, 8, 8, 128, 2048, 0, 0>>>::hold(&gpu).expect("the blocks");
        assert_eq!(bounds(&mut each), [0, 1, 2, 3, 4, 5, 6, 7, 8]);
        let mut lanes =
            BlocksHeld::<At<Step<8, 8, 2, 128, 2048, 0, 0>>>::hold(&gpu).expect("the blocks");
        assert_eq!(bounds(&mut lanes), [0, 4, 8]);
    }
}
