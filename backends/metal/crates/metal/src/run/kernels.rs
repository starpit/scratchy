// SPDX-License-Identifier: Apache-2.0
//! The kernels the shaders declare (`SCRATCHY_DECLARE`, `build/declare.rs`): for each pattern of
//! ops they claim, a generated function that picks its kernel by the candidates' declared
//! conditions and priority, and launches it — its constants and buffers bound from the op's
//! facts, its grid the declaration's. An op hands it its inputs and facts; nothing here or in the
//! ops names a kernel.

use super::{Dispatch, Run, ScratchNeed, Sink, Span};
use crate::specialized_pipeline_cache::ConstantValue as C;
use crate::tape::ids::BucketM;
use crate::tape::lowered::{MScaleAxis, MScaling, MetalDtype, ScratchKind};
use crate::tape::quantized::ScaleDtype;

/// An element a kernel's symbol names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    F16,
    Bf16,
}

impl From<MetalDtype> for Elem {
    fn from(d: MetalDtype) -> Self {
        match d {
            MetalDtype::F16 => Self::F16,
            MetalDtype::Bf16 => Self::Bf16,
        }
    }
}

impl From<ScaleDtype> for Elem {
    fn from(d: ScaleDtype) -> Self {
        match d {
            ScaleDtype::F16 => Self::F16,
            ScaleDtype::Bf16 => Self::Bf16,
        }
    }
}

/// Where a claimed op's value landed: over input `i` (its span), or in a fresh value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Out {
    Over(usize),
    Fresh(Span),
}

include!(concat!(env!("OUT_DIR"), "/kernels_generated.rs"));
