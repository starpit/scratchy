// SPDX-License-Identifier: Apache-2.0
//! The load: the factory matches a checkpoint's `config.json` and the chip against the build's
//! instantiations, once, and makes the worker of the one they are.
//!
//! It runs at the scope the build names (`--features scratchy-models/smollm2-135m`), and needs
//! a Metal 4 GPU and the checkpoint in the local Hub cache (`scr model pull`). No step runs.

use scratchy_core_common::KvBlockTokens;
use scratchy_serving_worker::error::ExecutorError;
use scratchy_serving_worker::worker::SequenceState;
use scratchy_serving_worker::worker_factory::{Hub, VerifySeqs, WorkerCreateConfig, WorkerFactory};
use scratchy_target_metal_kernels::{Step, Workload};
use scratchy_target_metal_worker::MetalWorkerFactory;

const REPO: &str = "HuggingFaceTB/SmolLM2-135M-Instruct";

/// What the engine asks the factory for a model at `path` with, nothing else asked.
fn asked(path: &std::path::Path) -> WorkerCreateConfig {
    let block = MetalWorkerFactory.required_block_size();
    WorkerCreateConfig {
        model_path: path.display().to_string(),
        dtype: "auto".to_string(),
        hub: Hub::default(),
        block_size: block.expect("Metal states its block"),
        max_num_batched_tokens: 1024,
        max_num_seqs: None,
        enable_prefix_caching: true,
        gpu_memory_utilization: 0.9,
        pooling_strategy: "auto".to_string(),
        is_pooling: false,
        tp_rank: 0,
        tp_world_size: 1,
        pp_rank: 0,
        pp_size: 1,
        lora_adapter: None,
        kv_cache_dtype: "auto".to_string(),
        calculate_kv_scales: false,
        eos_token_ids: Vec::new(),
        max_model_len: None,
        draft: None,
        verify_seqs: VerifySeqs::Off,
        draft_model_dtype: None,
    }
}

/// The checkpoint's directory in the local Hub cache.
fn cached() -> std::path::PathBuf {
    let root = hf_hub_downloader::cache::default_root();
    let config = hf_hub_downloader::cache::cached_path(&root, REPO, "main", "config.json")
        .unwrap_or_else(|| panic!("{REPO}: not in the local Hub cache (`scr model pull {REPO}`)"));
    config.parent().expect("a file's directory").to_path_buf()
}

/// A block is a page of Metal's pool.
#[test]
fn the_engines_block_is_the_pools_page() {
    let page = <Step<1, 1, 1, 1, 1, 0, 0> as Workload>::PAGE_ROWS as usize;
    assert_eq!(
        MetalWorkerFactory.required_block_size(),
        KvBlockTokens::new(page)
    );
}

/// The checkpoint the build names is served: its worker holds a pool of the point's pages, a
/// sequence of as many rows as its pages hold, and nothing beside its KV.
#[test]
fn a_checkpoint_the_build_names_is_served() {
    let dir = cached();
    let (mut worker, stated, served, _) = (MetalWorkerFactory.create(asked(&dir)))
        .expect("the build names the checkpoint on this chip");
    assert_eq!(served.as_deref(), Some(dir.as_path()));
    assert_eq!(stated.hidden_size(), Some(576));
    let block = asked(&dir).block_size;
    let pages = worker.kv_cache_num_blocks_override().expect("a held pool");
    let pool = worker
        .determine_available_memory()
        .expect("the pool's size");
    assert_eq!(worker.kv_block_bytes(block), Some(pool / pages));
    assert_eq!(
        worker.kv_max_addressable_tokens(),
        Some(pages * block.get())
    );
    assert_eq!(worker.sequence_state(), SequenceState::Kv);
}

/// A config that states another width is no instantiation of the build: the load says so, and
/// holds nothing.
#[test]
fn a_config_the_build_does_not_name_is_no_variant() {
    let dir = cached();
    let text = std::fs::read_to_string(dir.join("config.json")).expect("the config");
    let mut config: serde_json::Value = serde_json::from_str(&text).expect("JSON");
    config["hidden_size"] = serde_json::json!(577);
    let other = tempfile::tempdir().expect("a directory");
    std::fs::write(other.path().join("config.json"), config.to_string()).expect("written");
    let refused = (MetalWorkerFactory.create(asked(other.path())))
        .err()
        .expect("no instantiation is at that width");
    assert!(matches!(
        refused.downcast_ref::<ExecutorError>(),
        Some(ExecutorError::NoVariantMatched(_))
    ));
}
