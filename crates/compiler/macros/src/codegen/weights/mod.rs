// SPDX-License-Identifier: Apache-2.0
// ── Weights struct + loader emission ─────────────────────────────

use super::*;

mod accessors;
mod dims;
mod field_load;
mod fingerprint;
mod prefix;
mod weights_struct;

pub use self::accessors::*;
pub use self::dims::*;
pub(in crate::codegen) use self::field_load::*;
pub(in crate::codegen) use self::fingerprint::*;
pub use self::prefix::*;
pub(crate) use self::weights_struct::*;
