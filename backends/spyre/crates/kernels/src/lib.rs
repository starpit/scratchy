// SPDX-License-Identifier: Apache-2.0
//! Spyre's kernels: the chip they run on, and each Triton kernel of `../../kernels/` as a
//! `kernel!` declaration, one module per source file. A kernel's library is its `.py`, its
//! symbol the `@triton.jit` entry, its constants the entry's `tl.constexpr`s and its buffers the
//! entry's tensor parameters, in the entry's order. Each is one program: its grid states no
//! lanes.

pub mod elementwise;
pub mod rmsnorm;
pub mod silumul;

// Generation 1 (`snt1p0`): the facts `ktir_core::ddl_binds::Gen1` states of it.
scratchy_inference_macros::device! {
    Gen1 {
        // The cores a program is split over.
        CORES: u64 = 32,
        // One flit, in bytes: a stick of any format.
        FLIT_BYTES: u64 = 128,
        // The elements of fp16 a stick holds.
        FP16_STICK: u64 = 128 * 8 / 16,
        // What a core's LX holds, in bytes, and in elements of fp16.
        LX_BYTES: u64 = 2 * 1024 * 1024,
        LX_FP16: u64 = 2 * 1024 * 1024 / 2,
    }
}
