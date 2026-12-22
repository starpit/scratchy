// SPDX-License-Identifier: Apache-2.0
//! `kernel!` over Triton kernels: each declaration instantiated at a use, and its entry,
//! constexprs, parameters and grid as the kernel's own source states them.

use scratchy_inference::Extent;
use scratchy_inference::kernel::{Binding, Compiled, Constant, Grid, Kernel, Role, Scalar, Value};
use scratchy_target_spyre_kernels::Gen1;
use scratchy_target_spyre_kernels::elementwise::Add;
use scratchy_target_spyre_kernels::rmsnorm::Rmsnorm;
use scratchy_target_spyre_kernels::silumul::SiluMul;

/// `[ROWS, COLS]` of fp16.
struct Rows<const ROWS: u64, const COLS: u64>;
impl<const ROWS: u64, const COLS: u64> Value for Rows<ROWS, COLS> {
    type Elem = half::f16;
    const ROWS: Extent = Extent::new(ROWS);
    const COLS: Extent = Extent::new(COLS);
}

struct Eps;
impl Scalar for Eps {
    const VALUE: f64 = 1e-5;
}

const ONE_PROGRAM: Grid = Grid {
    instances: [1, 1, 1],
    lanes: [1, 1, 1],
};

fn named(name: &'static str, value: u64) -> Constant {
    Constant {
        name,
        value: Compiled::Uint(value),
    }
}

fn bound(name: &'static str, index: u32, operand: usize, role: Role) -> Binding {
    Binding {
        name,
        index,
        operand,
        role,
    }
}

/// One row of 2048: `rmsnorm.py`'s `rmsnorm_fwd(desc_x, desc_w, desc_o, M, D_MODEL, BLOCK_M, EPS,
/// INV_D)`, one block of the region's rows, the mean's reciprocal folded.
#[test]
fn rmsnorm_is_its_entry_and_constexprs() {
    type Use = Rmsnorm<Rows<1, 2048>, Rows<1, 2048>, Eps, Rows<1, 2048>, Gen1>;
    let key = <Use as Kernel>::KEY;
    assert_eq!((key.library, key.symbol), ("rmsnorm", "rmsnorm_fwd"));
    assert_eq!(
        key.constants,
        [
            named("M", 1),
            named("D_MODEL", 2048),
            named("BLOCK_M", 1),
            Constant {
                name: "EPS",
                value: Compiled::Float(1e-5)
            },
            Constant {
                name: "INV_D",
                value: Compiled::Float(1.0 / 2048.0)
            },
        ]
    );
    assert!(key.unset.is_empty());
    assert_eq!(
        <Use as Kernel>::BINDINGS,
        [
            bound("desc_x", 0, 0, Role::Read),
            bound("desc_w", 1, 1, Role::Read),
            bound("desc_o", 2, 3, Role::Write),
        ]
    );
    assert_eq!(<Use as Kernel>::GRID, ONE_PROGRAM);
}

/// 64 rows of 8192: eight live tiles of a block fit a core's LX at 16 rows, so four blocks and
/// no tail. One row is one block.
#[test]
fn silumul_blocks_its_rows_by_the_lx() {
    type Prefill = SiluMul<Rows<64, 8192>, Rows<64, 8192>, Rows<64, 8192>, Gen1>;
    let key = <Prefill as Kernel>::KEY;
    assert_eq!((key.library, key.symbol), ("silumul", "silumul_fwd"));
    assert_eq!(
        key.constants,
        [
            named("M", 64),
            named("N", 8192),
            named("BLOCK_M", 16),
            named("BLOCK_N", 8192),
            named("N_TOTAL", 8192),
            named("C_START", 0),
            named("N_BLOCKS", 4),
            named("TAIL_H", 0),
        ]
    );
    assert_eq!(<Prefill as Kernel>::GRID, ONE_PROGRAM);

    type Decode = SiluMul<Rows<1, 8192>, Rows<1, 8192>, Rows<1, 8192>, Gen1>;
    let constants = <Decode as Kernel>::KEY.constants;
    assert_eq!(constants[2], named("BLOCK_M", 1));
    assert_eq!(constants[6], named("N_BLOCKS", 1));
    assert_eq!(constants[7], named("TAIL_H", 0));
}

/// 200 rows of 2048: three live tiles fit at 170 rows, so one block and a tail of 30.
#[test]
fn add_leaves_a_tail() {
    type Use = Add<Rows<200, 2048>, Rows<200, 2048>, Rows<200, 2048>, Gen1>;
    let key = <Use as Kernel>::KEY;
    assert_eq!((key.library, key.symbol), ("elementwise", "add_fwd"));
    assert_eq!(key.constants[2], named("BLOCK_M", 170));
    assert_eq!(key.constants[6], named("N_BLOCKS", 1));
    assert_eq!(key.constants[7], named("TAIL_H", 30));
    assert_eq!(
        <Use as Kernel>::BINDINGS,
        [
            bound("desc_a", 0, 0, Role::Read),
            bound("desc_b", 1, 1, Role::Read),
            bound("desc_o", 2, 2, Role::Write),
        ]
    );
}

/// The workload's points: a batch of up to 32 sequences, a chunk of up to 512 rows, blocks of
/// 128 rows.
const _: () = {
    use scratchy_target_spyre_kernels::{SEQUENCES_RUNGS, Step, TOKENS_RUNGS, Workload};
    assert!(<Step<32, 32, 64> as Workload>::PAGE_ROWS == 128);
    assert!(<Step<512, 1, 64> as Workload>::TOKENS == 512);
    assert!(SEQUENCES_RUNGS[5] == 32);
    assert!(TOKENS_RUNGS.len() == 33 && TOKENS_RUNGS[32] == 512);
};
