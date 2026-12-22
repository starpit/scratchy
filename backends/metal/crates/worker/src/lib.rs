// SPDX-License-Identifier: Apache-2.0
//! The metal worker: a build's kernels and the buffers of its inferences on the GPU, and a
//! step launched there.
//!
//! - [`gpu`]: the device, its queue, and the one argument table every launch rebinds.
//! - [`pipelines`]: a pipeline per kernel of the build's table ([`table::Table`]).
//! - [`pool`]: the buffers of the build's inferences, each found by its type's slot.
//! - [`weights`]: an inference's weights, placed once by its generated loader.
//! - [`launch`]: an inference's step, encoded launch by launch as it is generated.
//!
//! [`table::Table`]: scratchy_target_metal_kernels::table::Table

pub mod gpu;
pub mod launch;
pub mod pipelines;
pub mod pool;
pub mod weights;
