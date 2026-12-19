// SPDX-License-Identifier: Apache-2.0
//! `scr`'s build: every kernel its models' forwards on Metal launch, baked. Each selected model's
//! forward ([`METAL_FORWARDS`]) runs here, on the host, at every bucket, KV cap rung and step its
//! runs present, on a device with the NAX matrix unit and one without, each launch keyed and what
//! it needs of each scratch buffer recorded — then every baked library's keys compiled
//! ([`bake_items`]), as `$OUT_DIR/bake.rs`'s statics and its `KERNELS` table, beside each model's
//! scratch (`SCRATCH`), which `main.rs` submits ([`ForwardBake`]).
//!
//! [`ForwardBake`]: scratchy_target_metal::run::ForwardBake

// THE MODEL SCOPE, on the host: the build-dependency aliases `--features model/…`, `quant/…`,
// `spec/…` select through, so the forwards this script runs are the scope the binary's are.
// They carry no code the script calls.
extern crate model as _;
extern crate quant as _;
extern crate spec as _;

use scratchy_target_metal::aot::baked_library;
use scratchy_target_metal::run::Keys;
use scratchy_target_metal_compiler::static_tape::{bake_items, kernel_name};
use scratchy_target_metal_models::METAL_FORWARDS;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    let mut keys = Vec::new();
    let mut scratch = String::new();
    for (model, bake) in METAL_FORWARDS {
        let [plain, nax] = [false, true].map(|nax| {
            let k = Keys::new(nax);
            bake(&k);
            k
        });
        plain.merge_scratch(&nax);
        let steps: Vec<String> = plain.scratch().iter().map(|s| s.rust()).collect();
        scratch.push_str(&format!(
            "::scratchy_target_metal::run::ModelScratch {{ model: {model:?}, steps: &[{}] }},\n",
            steps.join(",\n")
        ));
        keys.extend(plain.into_keys());
        keys.extend(nax.into_keys());
    }
    keys.retain(|k| baked_library(k.library_name).is_some());
    let mut seen = std::collections::HashSet::new();
    keys.retain(|k| seen.insert(k.clone()));
    let named: Vec<(String, _)> = keys.into_iter().map(|k| (kernel_name(&k), k)).collect();
    let ids = named.iter().map(|(n, _)| quote::format_ident!("{n}"));
    let table = quote::quote! {
        /// Every kernel the forwards launch, baked.
        pub static KERNELS: &[::scratchy_target_metal::tape::lowered::BakedKernel] = &[#(#ids),*];
    };
    let items = bake_items(named);
    let mut rendered = String::with_capacity(1 << 20);
    scratchy_forward_compiler_macro::render_tokens(quote::quote! { #items #table }, &mut rendered);
    rendered.push_str(&format!(
        "\n/// Each model's forward's scratch at each bucket and KV cap rung, as its bake recorded it.\n\
         pub static SCRATCH: &[::scratchy_target_metal::run::ModelScratch] = &[\n{scratch}];\n"
    ));
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    std::fs::write(out.join("bake.rs"), rendered).expect("write bake.rs");
}
