// SPDX-License-Identifier: Apache-2.0
//! `device!` and `workload!`: the Metal device's facts, and its workload's.

use scratchy_target_metal_kernels::{
    AppleGpu, Device, LIVE_COVER, LIVE_RUNGS, Step, TOKENS_RUNGS, Workload,
};

/// A simdgroup is 32 lanes and a threadgroup at most 1024 threads, on every chip.
#[test]
fn every_chip_has_the_same_simd_and_thread_limit() {
    assert_eq!(<AppleGpu<17, false> as Device>::SIMD, 32);
    assert_eq!(<AppleGpu<17, false> as Device>::MAX_THREADS, 1024);
    assert_eq!(<AppleGpu<16, true> as Device>::SIMD, 32);
    assert_eq!(<AppleGpu<16, true> as Device>::MAX_THREADS, 1024);
}

/// A chip met at run time is a device type's where each fact the type is of is the chip's:
/// its generation and whether it is an Ultra.
#[test]
fn a_chip_is_the_device_type_of_its_generation_and_class() {
    assert!(<AppleGpu<17, false> as Device>::is(17, false));
    assert!(!<AppleGpu<17, false> as Device>::is(17, true));
    assert!(!<AppleGpu<17, false> as Device>::is(16, false));
    assert!(<AppleGpu<14, true> as Device>::is(14, true));
}

/// `NAX = GEN >= 17`, checked where it is evaluated: at compile time.
const _: () = {
    assert!(<AppleGpu<17, false> as Device>::NAX);
    assert!(<AppleGpu<18, true> as Device>::NAX);
    assert!(!<AppleGpu<16, true> as Device>::NAX);
};

/// The wide matvec is a chip's from generation 14, as main's one tape for generations 14 to 16
/// has it; generation 13 has its own tape, without it.
const _: () = {
    assert!(<AppleGpu<14, false> as Device>::WIDE_MATVEC);
    assert!(<AppleGpu<17, false> as Device>::WIDE_MATVEC);
    assert!(!<AppleGpu<13, false> as Device>::WIDE_MATVEC);
};

/// A point is a type at one value of each axis; its pages are 16 rows at every point. A
/// step's kernels are those of its rung of rows, one of the nine main bakes a tape at; the
/// rows it runs of them double, from one row to the widest rung, so each lies in a rung.
const _: () = {
    assert!(<Step<64, 16, 1, 128, 0, 0> as Workload>::TOKENS == 64);
    assert!(<Step<64, 16, 1, 128, 0, 0> as Workload>::LIVE == 16);
    assert!(<Step<64, 64, 1, 128, 0, 0> as Workload>::SEQUENCES == 1);
    assert!(<Step<64, 64, 1, 128, 0, 0> as Workload>::SEQUENCE_PAGES == 128);
    assert!(<Step<64, 64, 1, 128, 0, 0> as Workload>::PAGE_ROWS == 16);
    let main = [1, 2, 4, 8, 64, 512, 1024, 2048, 4096];
    assert!(TOKENS_RUNGS.len() == main.len());
    let mut rung = 0;
    while rung < main.len() {
        assert!(TOKENS_RUNGS[rung] == main[rung]);
        rung += 1;
    }
    assert!(LIVE_RUNGS.len() == 13 && LIVE_RUNGS[0] == 1 && LIVE_RUNGS[12] == 4096);
    let mut rung = 1;
    while rung < LIVE_RUNGS.len() {
        assert!(LIVE_RUNGS[rung] == 2 * LIVE_RUNGS[rung - 1]);
        rung += 1;
    }
    // A count of rows is one step, of the narrowest rung of rows run that holds it.
    assert!(LIVE_COVER[11] == 16 && LIVE_COVER[16] == 16 && LIVE_COVER[17] == 32);
};
