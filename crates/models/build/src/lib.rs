// SPDX-License-Identifier: Apache-2.0
//! What a target's models crate bakes at build time beside its kernels: the tokenizers of the
//! checkpoints the build serves (`$OUT_DIR/baked_tokenizers.rs`). A build-dependency of that
//! crate: its build script calls [`bake_tokenizers`], and its library includes the file.

use std::collections::BTreeMap;
use std::path::Path;

use scratchy_core_model::baked_tokenizer::{bake, cached_digest};

/// Write `bytes` to `out` only when they changed, so a build script that runs again with the
/// same output does not have rustc compile the crate again.
fn write_if_changed(out: &Path, bytes: &[u8]) {
    if std::fs::read(out).ok().as_deref() != Some(bytes) {
        std::fs::write(out, bytes).unwrap_or_else(|e| panic!("write {}: {e}", out.display()));
    }
}

/// Write `$OUT_DIR/baked_tokenizers.rs`: a `BakedTokenizer` for the tokenizer of every
/// checkpoint in the Hub cache at `cache` that the build serves, baked from its
/// `tokenizer.json` (`scratchy_core_model::baked_tokenizer`) and registered. `serves` says of
/// a checkpoint's `config.json` whether the build serves it. The script runs again when the
/// cache changes: a model pulled after a build bakes on the next. A tokenizer `bake` refuses
/// is reported and loads from `tokenizer.json` at run time, as does any checkpoint the cache
/// does not hold.
pub fn bake_tokenizers(cache: &Path, out_dir: &Path, serves: impl Fn(&serde_json::Value) -> bool) {
    println!("cargo:rerun-if-env-changed=HF_HUB_CACHE");
    println!("cargo:rerun-if-env-changed=HF_HOME");
    if cache.is_dir() {
        println!("cargo:rerun-if-changed={}", cache.display());
    }
    let snapshots = std::fs::read_dir(cache)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|repo| std::fs::read_dir(repo.path().join("snapshots")).ok())
        .flatten()
        .flatten()
        .map(|snapshot| snapshot.path());
    let mut bakes = BTreeMap::new();
    for snapshot in snapshots {
        let config = std::fs::read(snapshot.join("config.json")).ok();
        let config = config.and_then(|text| serde_json::from_slice(&text).ok());
        if !config.is_some_and(|config| serves(&config)) {
            continue;
        }
        let tokenizer = snapshot.join("tokenizer.json");
        let Some(digest) = cached_digest(&tokenizer) else {
            continue;
        };
        if bakes.contains_key(&digest) {
            continue;
        }
        let json = std::fs::read_to_string(&tokenizer).expect("read a cached tokenizer.json");
        match bake(&json, &digest) {
            Ok(bake) => {
                bakes.insert(digest, bake);
            }
            Err(why) => println!("cargo:warning={} is not baked: {why}", tokenizer.display()),
        }
    }
    // Checkpoints whose `tokenizer.json`s differ only outside the BPE model (fine-tunes of one
    // base) bake the same tables: they share one copy, named by the first digest baking it.
    let mut tables: BTreeMap<&[u8], String> = BTreeMap::new();
    let mut code = String::new();
    for (digest, bake) in &bakes {
        let owner = tables.entry(bake.tables.as_slice()).or_insert_with(|| {
            let owner = format!("TOKENIZER_TABLES_{}", digest.to_uppercase());
            write_if_changed(&out_dir.join(format!("tokenizer-{digest}.bin")), &bake.tables);
            code += &format!(
                "static {owner}: ::scratchy_core_model::baked_tokenizer::Aligned<[u8; {len}]> = \
                 ::scratchy_core_model::baked_tokenizer::Aligned(*include_bytes!(concat!(env!(\"OUT_DIR\"), \"/tokenizer-{digest}.bin\")));\n",
                len = bake.tables.len(),
            );
            owner
        });
        write_if_changed(
            &out_dir.join(format!("tokenizer-{digest}.json")),
            bake.pipeline.as_bytes(),
        );
        let pieces = match &bake.pieces {
            Some(pieces) => {
                write_if_changed(&out_dir.join(format!("tokenizer-{digest}.pieces")), pieces);
                format!(
                    "Some(include_bytes!(concat!(env!(\"OUT_DIR\"), \"/tokenizer-{digest}.pieces\")))"
                )
            }
            None => "None".to_string(),
        };
        code += &format!(
            "::inventory::submit! {{\n    \
             ::scratchy_core_model::baked_tokenizer::BakedTokenizer {{\n        \
             digest: \"{digest}\",\n        \
             tables: &{owner},\n        \
             pipeline: include_str!(concat!(env!(\"OUT_DIR\"), \"/tokenizer-{digest}.json\")),\n        \
             pieces: {pieces},\n    \
             }}\n}}\n"
        );
    }
    write_if_changed(&out_dir.join("baked_tokenizers.rs"), code.as_bytes());
}
