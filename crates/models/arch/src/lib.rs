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
            parts: {
                keys: [num_key_value_heads, head_dim],
                values: [num_key_value_heads, head_dim],
            },
            storage: Narrowest,
            retention: All,
            rollback: Truncate,
        }
    }
}

/// The llama arch.
pub mod llama {
    scratchy_inference_macros::checkpoint!("llama");
}
