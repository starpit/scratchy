// SPDX-License-Identifier: Apache-2.0
//! The build's table: every kernel an instantiation the build names launches is in it, read in
//! a const, and the device builds its pipeline from what the table holds.
//!
//! It runs at the scope the build names (`--features scratchy-models/<stem>`), and needs a
//! Metal 4 GPU, which compiles the pipelines. Nothing is launched.

use scratchy_target_metal_kernels::Key;
use scratchy_target_metal_kernels::launch::{Gpu, Library};
use scratchy_target_metal_models::Kernels;
use scratchy_target_metal_models::chat::Chat;
use scratchy_target_metal_models::chat_scored::ChatScored;

/// Every launch that runs of every instantiation has what the Metal compiler built for its
/// key, and each distinct kernel's pipeline builds from it.
#[test]
fn every_instantiation_builds_its_pipelines_from_the_builds_table() {
    let gpu = Gpu::system().expect("a Metal 4 GPU");
    let (mut instantiations, mut launches) = (0, 0);
    let mut built: Vec<(Key, Library)> = Vec::new();
    macro_rules! pipelines {
        ($inference:ident, $checkpoint:ty, $quant:ty, $point:ty, $chip:ty) => {{
            type At = $inference<$checkpoint, $quant, $point, $chip>;
            let held = At::built::<Kernels>();
            for (body, held) in At::LAUNCHES.iter().zip(held) {
                assert_eq!(body.len(), held.len());
                for ((runs, key), library) in body.iter().zip(held) {
                    assert_eq!(*runs, library.built(), "{key:?}");
                    if !*runs {
                        continue;
                    }
                    launches += 1;
                    match built.iter().find(|(seen, _)| seen == key) {
                        Some((_, seen)) => assert_eq!(seen, library, "{key:?}"),
                        None => {
                            gpu.built(*library, key).expect("the kernel's pipeline");
                            built.push((*key, *library));
                        }
                    }
                }
            }
            instantiations += 1;
        }};
    }
    scratchy_target_metal_models::instances!(pipelines);
    assert!(instantiations > 0 && launches > 0);
    assert_eq!(
        built.len(),
        <Kernels as scratchy_target_metal_kernels::Built>::KERNELS.len()
    );
}
