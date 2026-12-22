// SPDX-License-Identifier: Apache-2.0
//! The models: every arch's DSL carrier (`dsl/<arch>.py`) and configs (`configs/<arch>/`), and
//! the model scope — which models, heads and quant presets a build compiles — as this crate's
//! features. Each arch's configs are Rust types here (`checkpoint!`), one per config, under its
//! feature.

/// The llama arch.
pub mod llama {
    scratchy_inference_macros::checkpoint!("llama");
}
