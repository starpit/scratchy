// SPDX-License-Identifier: Apache-2.0
//! The models: every arch's DSL carrier (`dsl/<arch>.py`) and configs (`configs/<arch>/`), and
//! the model scope — which models, heads and quant presets a build compiles — as this crate's
//! features. Each arch's configs are Rust types here (`checkpoint!`), one per config, under its
//! feature.

/// The kinds of state a forward takes and returns, one `state!` each. A kind is no arch's: the
/// inference that takes one weaves it in with its checkpoint, quant and workload.
pub mod state {
    scratchy_inference_macros::state! {
        Kv: Rows {
            layers: num_hidden_layers,
            // A row is kept coded: a head's `head_dim` codes and the one scale they share. A
            // layer's kernels also hold the rows a step reads at the activations' element,
            // which the next layer overwrites.
            parts: {
                keys: [num_key_value_heads, head_dim] {
                    codes: [num_key_value_heads, head_dim] of i8,
                    scales: [num_key_value_heads] of f32,
                    scratch staged: [num_key_value_heads, head_dim] of act,
                },
                values: [num_key_value_heads, head_dim] {
                    codes: [num_key_value_heads, head_dim] of i8,
                    scales: [num_key_value_heads] of f32,
                    scratch staged: [num_key_value_heads, head_dim] of act,
                },
            },
            paging: { page: page_rows, chunk: chunk_pages, sequence: sequence_pages },
            storage: Narrowest,
            retention: All,
            rollback: Truncate,
        }
    }

    // A sliding-window KV cache: `Kv`'s rows, of which a layer attends to the last
    // `sliding_window`.
    scratchy_inference_macros::state! {
        KvWindow: Rows {
            layers: num_hidden_layers,
            parts: {
                keys: [num_key_value_heads, head_dim],
                values: [num_key_value_heads, head_dim],
            },
            storage: Narrowest,
            retention: Last(sliding_window),
            rollback: Truncate,
        }
    }

    // Multi-head latent attention's cache: one row a token, the compressed KV beside the one
    // shared rope key (`shaders/mla.h`: `MLA_ROW = MLA_LATENT + MLA_ROPE`).
    scratchy_inference_macros::state! {
        Latent: Rows {
            layers: num_hidden_layers,
            parts: {
                latent: [kv_lora_rank],
                rope: [qk_rope_head_dim],
            },
            storage: Narrowest,
            retention: All,
            rollback: Truncate,
        }
    }

    // A drafter's context window: the rows it made of its target's hidden states, one a
    // position, of which it keeps the last `sliding_window`. One per sequence, not one a layer.
    // A prefix-cache hit rebuilds the drafter's rings from it.
    scratchy_inference_macros::state! {
        Context: Rows {
            layers: 1,
            parts: {
                rows: [hidden_size],
            },
            storage: Narrowest,
            retention: Last(sliding_window),
            rollback: Truncate,
        }
    }

    // A recurrent mixer's state, Gated-DeltaNet's and Mamba-2's: a causal-conv ring of the last
    // `kernel - 1` tokens a channel, and the recurrent matrix of each value head
    // (`crates/state/decoder/gdn/src/layout.rs`). It cannot be truncated: a sequence keeps one
    // checkpoint a draft to go back by.
    scratchy_inference_macros::state! {
        Recurrent: Fixed {
            layers: linear_layers,
            parts: {
                conv: [gdn_conv_dim, linear_conv_kernel_dim - 1],
                ssm: [linear_num_value_heads, linear_value_head_dim, linear_key_head_dim],
            },
            storage: Narrowest,
            rollback: Checkpoints(spec_drafts),
        }
    }
}

/// The llama arch.
pub mod llama {
    scratchy_inference_macros::checkpoint!("llama");
}
