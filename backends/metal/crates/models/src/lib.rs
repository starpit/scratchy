// SPDX-License-Identifier: Apache-2.0
//! The models a build selects, compiled for Metal: the build's instantiations of the
//! inferences ([`instances!`]), and what the Metal compiler built for each kernel they launch
//! ([`Kernels`]), which the crate's build script bakes from the keys rustc evaluated. An
//! instantiation reads its kernels there in a const, so one the build does not name does not
//! build.

mod instances;

pub use scratchy_target_metal_inferences::{chat, generate, llama};

/// What [`instances!`] names the build's scope and Metal's points through, for a crate that
/// reads the instantiations.
#[doc(hidden)]
pub use {scratchy_models, scratchy_quantizations, scratchy_target_metal_kernels};

include!(concat!(env!("OUT_DIR"), "/built.rs"));
