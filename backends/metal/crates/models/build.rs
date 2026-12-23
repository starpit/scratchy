// SPDX-License-Identifier: Apache-2.0
//! The bake hand-off. The inferences are compiled for the host as this script's dependency;
//! it lists the kernels every instantiation the build names launches, each key as rustc
//! evaluated it, bakes exactly those, and writes the build's table for the crate to include.

use std::path::PathBuf;

use scratchy_target_metal_inferences::chat::Chat;
use scratchy_target_metal_kernels::{Key, bake};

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
        ($checkpoint:ty, $quant:ty, $point:ty, $chip:ty) => {
            for body in Chat::<$checkpoint, $quant, $point, $chip>::LAUNCHES {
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
}
