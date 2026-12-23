// SPDX-License-Identifier: Apache-2.0
//! The bake hand-off. The inferences are compiled for the host as this script's dependency;
//! it lists the kernels every instantiation the build names launches, each key as rustc
//! evaluated it, bakes exactly those, and writes the build's table for the crate to include.
//! It bakes the tokenizers of the checkpoints those instantiations are, too.

use std::path::PathBuf;

use scratchy_target_metal_inferences::chat::Chat;
use scratchy_target_metal_inferences::chat_scored::ChatScored;
use scratchy_target_metal_kernels::{Inference, Key, bake};

// `instances!` names the build's scope and Metal's points through its crate's root: here, as
// the library does.
extern crate scratchy_models;
extern crate scratchy_quantizations;
extern crate scratchy_target_metal_kernels;

#[path = "src/instances.rs"]
mod instances;

fn main() {
    for read in ["build.rs", "src/instances.rs", "../kernels/shaders"] {
        println!("cargo::rerun-if-changed={read}");
    }
    let mut launched: Vec<Key> = Vec::new();
    macro_rules! launches {
        ($inference:ident, $checkpoint:ty, $quant:ty, $point:ty, $chip:ty) => {
            for body in $inference::<$checkpoint, $quant, $point, $chip>::LAUNCHES {
                launched.extend(body.iter().filter(|(runs, _)| *runs).map(|(_, key)| *key));
            }
        };
    }
    instances!(launches);
    assert!(
        !launched.is_empty(),
        "the build selects no model: name one (`--features scratchy-models/<stem>`)"
    );
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("a build script's OUT_DIR"));
    let refused = bake::write(&launched, &out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    assert!(
        refused.is_empty(),
        "the Metal compiler built no kernel from these keys: {refused:#?}"
    );
    // The tokenizer of each checkpoint in the Hub cache that an instantiation is: the match
    // the load makes of a `config.json`, made here of every one the cache holds.
    let serves = |config: &serde_json::Value| {
        let mut serves = false;
        macro_rules! is {
            ($inference:ident, $checkpoint:ty, $quant:ty, $point:ty, $chip:ty) => {
                serves |= <$inference<$checkpoint, $quant, $point, $chip> as Inference>::is(config);
            };
        }
        instances!(is);
        serves
    };
    let cache = hf_hub_downloader::cache::default_root();
    scratchy_models_build::bake_tokenizers(&cache, &out, serves);
}
