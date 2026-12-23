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
            elem: act,
            parts: {
                keys: [num_key_value_heads, head_dim],
                values: [num_key_value_heads, head_dim],
            },
            paging: { page: page_rows, sequence: sequence_pages },
            storage: Narrowest,
            retention: All,
            rollback: Truncate,
        }
    }

    // What the host writes each step. A kind states its parts' shapes; the buffers a target's
    // kernels read them in are that target's.

    // The step's token ids, one a row: what a text forward takes, and what sampling returns.
    // A step runs the first `live` of its rows: a step of fewer rows than its point holds.
    scratchy_inference_macros::state! {
        Tokens: Step { live: live, parts: { ids: [tokens] } }
    }

    // Each row's position in its sequence.
    scratchy_inference_macros::state! {
        Positions: Step { parts: { at: [tokens] } }
    }

    // Where a `Rows` state takes each row of the step: its row among the state's own.
    scratchy_inference_macros::state! {
        Slots: Step { parts: { rows: [tokens] } }
    }

    // Which rows of the step are sampled, one a sequence and in order, and how many: each
    // sequence's last row. A sampled row takes its largest logit, but for `drawn` of them, which
    // are drawn from their distributions. Of each of those:
    // - `which` sampled row it is;
    // - its `temperature`;
    // - the cuts of its distribution: the most tokens kept (`top_k`, none where zero), the
    //   mass kept (`top_p`), and the least a kept token has of the largest's (`min_p`);
    // - its `draw`, a uniform in [0, 1);
    // - its penalties, the `repetition`, the `frequency` and the `presence`, and the `history`
    //   tokens of its sequence they read: the `prompt`'s and those `generated`, each row of
    //   ids ending in ids one past the vocabulary's last.
    scratchy_inference_macros::state! {
        Sampling: Step {
            vocabulary: vocab_size,
            parts: {
                rows: [sequences],
                count: [1],
                which: [drawn],
                temperature: [drawn],
                top_k: [drawn],
                top_p: [drawn],
                min_p: [drawn],
                draw: [drawn],
                repetition: [drawn],
                frequency: [drawn],
                presence: [drawn],
                prompt: [drawn, history],
                generated: [drawn, history],
            },
        }
    }

    // Where each sequence of the step keeps what is its own and unpaged, a `Fixed` state or a
    // ring: its seat, what it starts the step from (its seat as it stands, nothing, or one of
    // its checkpoints), and the two checkpoints the step saves.
    scratchy_inference_macros::state! {
        Seats: Step {
            parts: {
                seat: [sequences],
                from: [sequences],
                saves: [sequences, 2],
            },
        }
    }

    // What each sequence of the step holds of a `Rows` state: its pages in order, how many rows
    // of them it has written, and which rows of the step are its own (sequence `s` has the
    // rows from `bounds[s]` to `bounds[s + 1]`). A step is exactly its point, so the rows it
    // runs are its sequences' in equal shares and the point fixes `bounds`: they end at the
    // last row the step runs, at every step. `spans` marks, a row of a lone sequence, the span it attends
    // within: its first row and one, or zero where it attends every row. Of the pages a
    // sequence may hold, a step reaches the first so many: those of the rows it reaches.
    scratchy_inference_macros::state! {
        Blocks: Step {
            live: (reached + page_rows - 1) / page_rows of sequence_pages,
            parts: {
                pages: [sequences, sequence_pages],
                used: [sequences],
                bounds: [sequences + 1] = at * live / sequences,
                spans: [sequence_pages, page_rows],
            },
        }
    }

    // A sliding-window KV cache: `Kv`'s rows and pages, of which a layer attends to the last
    // `sliding_window`. A page wholly behind the window is given back and its place in the
    // sequence's pages left empty.
    scratchy_inference_macros::state! {
        KvWindow: Rows {
            layers: num_hidden_layers,
            elem: act,
            parts: {
                keys: [num_key_value_heads, head_dim],
                values: [num_key_value_heads, head_dim],
            },
            paging: { page: page_rows, sequence: sequence_pages },
            storage: Narrowest,
            retention: Last(sliding_window),
            rollback: Truncate,
        }
    }

    // A ring of the last `sliding_window` rows, a sequence's own and unpaged: the row of position
    // `p` lies at `p % sliding_window`. A DFlash2 drafter's keys and values.
    scratchy_inference_macros::state! {
        KvRing: Rows {
            layers: num_hidden_layers,
            elem: act,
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
            elem: act,
            parts: {
                latent: [kv_lora_rank],
                rope: [qk_rope_head_dim],
            },
            paging: { page: page_rows, sequence: sequence_pages },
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
            elem: act,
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
            elem: act,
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
