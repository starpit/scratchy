// SPDX-License-Identifier: Apache-2.0
//! An inference's weights on the GPU: one buffer, each tensor of a mapped checkpoint copied
//! once to the place the generated loader gives it.

use objc2_metal::MTLBuffer;
use scratchy_inference::Inference;
use scratchy_inference::state::Bytes;
use scratchy_inference::weights::{Mapped, Place, Refused, Tensor};

use crate::gpu::{Buffer, Failure, Gpu};

/// Load `I`'s weights from `source`: its generated loader, placing into one buffer of the
/// size it states.
pub fn load<I: Inference, S: Mapped>(
    gpu: &Gpu,
    source: &S,
) -> Result<I::Weights<Buffer>, Refused<Failure>> {
    let buffer = gpu.buffer(I::WEIGHTS).map_err(Refused::Failed)?;
    I::load(source, Filling { source, buffer })
}

/// The buffer being filled.
struct Filling<'s, S> {
    source: &'s S,
    buffer: Buffer,
}

impl<S: Mapped> Place<S::From> for Filling<'_, S> {
    type Buffer = Buffer;
    type Failed = Failure;

    fn place(&mut self, _tensor: &Tensor<'_>, from: &S::From, at: Bytes) -> Result<(), Failure> {
        let bytes = self.source.bytes(from);
        // SAFETY: the buffer is `length` bytes of shared memory that nothing else reads or
        // writes until it is filled, and `&mut self` is the one borrow of it.
        let into = unsafe {
            std::slice::from_raw_parts_mut(
                self.buffer.contents().as_ptr().cast::<u8>(),
                self.buffer.length(),
            )
        };
        let at = at.get() as usize;
        into[at..at + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn filled(self) -> Buffer {
        self.buffer
    }
}
