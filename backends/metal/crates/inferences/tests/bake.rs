// SPDX-License-Identifier: Apache-2.0
//! The kernels a step of `Chat` at smollm2-135m launches, each compiled from its shader by the
//! kernels crate's bake with the constants rustc evaluated for the instantiation: the Metal
//! compiler checks every one.

use scratchy_models::llama::Smollm2_135m;
use scratchy_quantizations::Dense;
use scratchy_target_metal_inferences::chat::Chat;
use scratchy_target_metal_kernels::bake::bake;
use scratchy_target_metal_kernels::{AppleGpu, Key, Step};

type At<const TOKENS: u64> =
    Chat<Smollm2_135m, Dense, Step<TOKENS, TOKENS, 1, 128, 2048, 0, 0>, AppleGpu<17, false>>;

/// The distinct kernels of the launches that run at a step.
fn compiled<const TOKENS: u64>() -> Vec<Key> {
    let mut compiled: Vec<Key> = Vec::new();
    let running = (At::<TOKENS>::LAUNCHES.iter())
        .flat_map(|body| body.iter())
        .filter(|(runs, _)| *runs);
    for (_, key) in running {
        if !compiled.contains(key) {
            compiled.push(*key);
        }
    }
    compiled
}

/// Every kernel of a decode step, of eight rows and of a 512-row chunk compiles.
#[test]
fn every_kernel_of_a_step_compiles_from_its_shader() {
    let scratch = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let mut refused = Vec::new();
    for keys in [compiled::<1>(), compiled::<8>(), compiled::<512>()] {
        for key in keys {
            if let Err(failure) = bake(&key, scratch) {
                refused.push((key.library, key.symbol, failure));
            }
        }
    }
    assert!(refused.is_empty(), "{refused:#?}");
}
