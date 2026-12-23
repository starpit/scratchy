// SPDX-License-Identifier: Apache-2.0
//! The models a build selects, compiled for Metal: the build's instantiations of the
//! inferences ([`instances!`]), and what the Metal compiler built for each kernel they launch
//! ([`Kernels`]), which the crate's build script bakes from the keys rustc evaluated. An
//! instantiation reads its kernels there in a const, so one the build does not name does not
//! build.

mod instances;

pub use scratchy_target_metal_inferences::{chat, chat_scored, generate, llama, scored};

/// What [`instances!`] names the build's scope and Metal's points through, for a crate that
/// reads the instantiations.
#[doc(hidden)]
pub use {scratchy_models, scratchy_quantizations, scratchy_target_metal_kernels};

include!(concat!(env!("OUT_DIR"), "/built.rs"));

// The tokenizers of the models this binary compiles, baked by the build script from the
// Hub-cache checkpoints of those models (`scratchy_core_model::baked_tokenizer`).
include!(concat!(env!("OUT_DIR"), "/baked_tokenizers.rs"));

#[cfg(test)]
mod baked_tokenizer_tables {
    use scratchy_core_model::baked_tokenizer::BakedTokenizer;

    /// Checkpoints whose `tokenizer.json`s bake the same tables (fine-tunes of one base) share
    /// one embedded copy of them: two baked tokenizers with equal tables point at the same
    /// bytes.
    #[test]
    fn equal_tables_are_embedded_once() {
        let baked: Vec<_> = inventory::iter::<BakedTokenizer>().collect();
        for (i, a) in baked.iter().enumerate() {
            for b in &baked[i + 1..] {
                assert!(
                    a.tables.0 != b.tables.0 || std::ptr::eq(a.tables, b.tables),
                    "{} and {} embed the same {}-byte tables twice",
                    a.digest,
                    b.digest,
                    a.tables.0.len(),
                );
            }
        }
    }
}
