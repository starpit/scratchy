// SPDX-License-Identifier: Apache-2.0
//! `kernel!`: each kernel instantiated at smollm2-135m, as its forward uses it.

use scratchy_inference::Extent;
use scratchy_inference::kernel::{
    Binding, Compiled, Constant, Grid, Kernel, Launch, Role, Scalar, Value,
};
use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_target_metal::AppleGpu;
use scratchy_target_metal::kernels::fused_add_rmsnorm::{AddRmsnorm, add_rmsnorm};
use scratchy_target_metal::kernels::rmsnorm::{Rmsnorm, rmsnorm};

type C = Smollm2_135m;

/// The residual stream at one token a step: `[1, hidden_size]` of the checkpoint's element.
struct Hidden;
impl Value for Hidden {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: Extent = Extent::new(1);
    const COLS: Extent = Extent::new(C::HIDDEN_SIZE);
}

/// A norm's gain: `[hidden_size]`, stored as the checkpoint's element.
struct Gain;
impl Value for Gain {
    type Elem = <C as Checkpoint>::Elem;
    const ROWS: Extent = Extent::new(1);
    const COLS: Extent = Extent::new(C::HIDDEN_SIZE);
}

/// `eps=rms_norm_eps`, as `llama.py` writes it at each `rmsnorm`.
struct Eps;
impl Scalar for Eps {
    const VALUE: f64 = C::RMS_NORM_EPS;
}

type Norm = Rmsnorm<Hidden, Gain, Eps, Hidden, AppleGpu<17, false>>;

/// smollm2-135m is bf16 with bf16 gains, 576 wide, eps 1e-5: the bf16/bf16 kernel, its five
/// constants at slots 0 to 4, and one threadgroup of 576 threads a row.
#[test]
fn rmsnorm_at_smollm2_135m() {
    let key = <Norm as Kernel>::KEY;
    assert_eq!(key.library, "rmsnorm");
    assert_eq!(key.symbol, "rmsnorm_bf16_s_bf16_specialized");
    let slot = |slot, value| Constant { slot, value };
    assert_eq!(
        key.constants,
        [
            slot(0, Compiled::Uint(1)),
            slot(1, Compiled::Uint(576)),
            slot(2, Compiled::Float(1e-5)),
            slot(3, Compiled::Float(0.0)),
            slot(4, Compiled::Uint(576)),
        ]
    );
    assert_eq!(
        <Norm as Kernel>::GRID,
        Grid {
            groups: [1, 1, 1],
            threads: [576, 1, 1]
        }
    );
    // In binding order: `output` writes `y` (the fourth type parameter), `input` reads `x`,
    // `weight` reads `w`.
    let bound = |operand, role| Binding { operand, role };
    assert_eq!(
        <Norm as Kernel>::BINDINGS,
        [
            bound(3, Role::Write),
            bound(0, Role::Read),
            bound(1, Role::Read)
        ]
    );
    // It states no `requires`: every use meets it.
    const { assert!(<Norm as Kernel>::REQUIRES) };
}

/// What a launcher is handed: each use's key, in launch order.
struct Launched(Vec<&'static str>);
impl Launch for Launched {
    fn launch<K: Kernel>(&mut self) {
        self.0.push(K::KEY.symbol);
    }
}

type D = AppleGpu<17, false>;
type AddNorm = AddRmsnorm<Hidden, Hidden, Gain, Eps, Hidden, Hidden, D>;

/// `fused_add_rmsnorm` claims an add and the norm of its sum. It writes both in place: the sum
/// in the residual's buffer, the norm in the delta's.
#[test]
fn add_rmsnorm_claims_a_subtree_and_writes_in_place() {
    let key = <AddNorm as Kernel>::KEY;
    assert_eq!(key.library, "fused_add_rmsnorm");
    assert_eq!(key.symbol, "fused_add_rmsnorm_bf16_s_bf16_specialized");
    assert_eq!(key.constants[1].value, Compiled::Uint(576));
    // Type parameters: a, b, w, eps, then r and y. `residual` holds `r` in `a`'s buffer, `delta`
    // holds `y` in `b`'s, `weight` reads `w`.
    let bound = |operand, role| Binding { operand, role };
    assert_eq!(
        <AddNorm as Kernel>::BINDINGS,
        [
            bound(4, Role::WriteInPlace { of: 0 }),
            bound(5, Role::WriteInPlace { of: 1 }),
            bound(2, Role::Read),
        ]
    );
}

/// Each kernel's function launches its use: the launcher is handed a type whose facts are consts.
#[test]
fn a_kernels_function_launches_its_use() {
    let mut launched = Launched(Vec::new());
    add_rmsnorm::<Hidden, Hidden, Gain, Eps, Hidden, Hidden, D, _>(&mut launched);
    rmsnorm::<Hidden, Gain, Eps, Hidden, D, _>(&mut launched);
    assert_eq!(
        launched.0,
        [
            "fused_add_rmsnorm_bf16_s_bf16_specialized",
            "rmsnorm_bf16_s_bf16_specialized"
        ]
    );
}
