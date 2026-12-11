// SPDX-License-Identifier: Apache-2.0
//! ⭐ A KERNEL BLOCK IS WHOLE AT ITS FORMAT'S GRAIN — [`GrainBlock::new`], the one mint of the
//! block a bank's rows are allocated as: a 16-bit block stick-blocked on `n` at any `k`, a float8
//! block its `k` in whole 128-code sticks too. gemma-4-26b's expert blocks are the rows: its down
//! block `[704, 2816]` is a 16-bit block and no float8 one, where the intermediate is bound at 768.

use ktir_superdsc::placement::GrainBlock;
use ktir_superdsc::superdsc_opspec::{Fp8, Fp16, Fp32};
use std::num::NonZeroU32;

fn nz(n: u32) -> NonZeroU32 {
    NonZeroU32::new(n).expect("nonzero")
}

#[test]
fn a_kernel_block_off_its_formats_grain_has_no_value() {
    // 16-bit: any `k`, `n` whole sticks.
    let down = GrainBlock::<Fp16>::new(nz(704), nz(2816)).expect("a 16-bit down block");
    assert_eq!(down.elems(), 704 * 2816);
    let err = GrainBlock::<Fp16>::new(nz(704), nz(720)).expect_err("720 is not whole sticks");
    assert!(err.0.contains("its n = 720"), "{}", err.0);

    // float8: `k` whole 128-code sticks.
    let err = GrainBlock::<Fp8>::new(nz(704), nz(2816)).expect_err("704 codes are 5.5 sticks");
    assert!(
        err.0.contains("its k = 704") && err.0.contains("128"),
        "{}",
        err.0
    );
    GrainBlock::<Fp8>::new(nz(768), nz(2816)).expect("the down block at the bound intermediate");
    GrainBlock::<Fp8>::new(nz(2816), nz(768)).expect("the gate block at the bound intermediate");
    let err = GrainBlock::<Fp8>::new(nz(2816), nz(720)).expect_err("720 is not whole slots");
    assert!(err.0.contains("its n = 720"), "{}", err.0);

    // A format no kernel block is staged in.
    let err = GrainBlock::<Fp32>::new(nz(64), nz(64)).expect_err("no fp32 kernel block");
    assert!(err.0.contains("no kernel block is staged"), "{}", err.0);
}
