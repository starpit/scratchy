// SPDX-License-Identifier: Apache-2.0
//! `scr`'s build script exists to name the model and quant scope as build dependencies.
//!
//! The models crate's build script lists the kernels of the build's instantiations from the
//! host's build of them, and Cargo carries `--features model/<stem>` to a build dependency
//! only from a package that names it as one. Naming them here is what uses them.

extern crate model as _;
extern crate quant as _;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
}
