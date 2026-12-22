// SPDX-License-Identifier: Apache-2.0
//! `device!`: the Metal device's facts.

use scratchy_target_metal_kernels::{AppleGpu, Device};

/// A simdgroup is 32 lanes and a threadgroup at most 1024 threads, on every chip.
#[test]
fn every_chip_has_the_same_simd_and_thread_limit() {
    assert_eq!(<AppleGpu<17, false> as Device>::SIMD, 32);
    assert_eq!(<AppleGpu<17, false> as Device>::MAX_THREADS, 1024);
    assert_eq!(<AppleGpu<16, true> as Device>::SIMD, 32);
    assert_eq!(<AppleGpu<16, true> as Device>::MAX_THREADS, 1024);
}

/// `NAX = GEN >= 17`, checked where it is evaluated: at compile time.
const _: () = {
    assert!(<AppleGpu<17, false> as Device>::NAX);
    assert!(<AppleGpu<18, true> as Device>::NAX);
    assert!(!<AppleGpu<16, true> as Device>::NAX);
};
