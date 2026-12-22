// SPDX-License-Identifier: Apache-2.0
//! `kernel!`: each kernel instantiated at smollm2-135m, as its forward uses it.

use scratchy_inference::Extent;
use scratchy_inference::kernel::{Compiled, Constant, Grid, Kernel, Role, Scalar, Value};
use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_target_metal::AppleGpu;
use scratchy_target_metal::kernels::rmsnorm::Rmsnorm;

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
    assert_eq!(
        <Norm as Kernel>::ROLES,
        [Role::Write, Role::Read, Role::Read]
    );
}
