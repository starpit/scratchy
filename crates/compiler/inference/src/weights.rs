// SPDX-License-Identifier: Apache-2.0
//! Weights: where each weight of a forward lies in the one buffer its loader fills, and the
//! door a checkpoint's tensors come through.
//!
//! The layout is fixed where the forward is expanded, from the weights it reads and the
//! buffers its kernels bind them in:
//! - a weight a layer is that many tensors of one size, a stride apart;
//! - a weight a kernel reads directly after another, as one buffer, lies there layer by layer;
//! - a weight a checkpoint ties to another is the other's bytes.
//!
//! The sizes are consts of the checkpoint and the quant, so the offsets are computed here, in a
//! const fn: each tensor's place is a const, and the loader copies it there once.

use crate::kernel::Format;
use crate::state::Bytes;

/// One weight of a forward: a tensor a layer, each of `bytes`, and where it lies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Weight {
    pub bytes: Bytes,
    pub layers: crate::Layers,
    pub lies: Lies,
}

/// Where a weight lies among the forward's others, each named by its place in their list.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lies {
    /// In bytes of its own.
    Apart,
    /// Directly after another, layer by layer: a kernel reads the two as one buffer.
    After(usize),
    /// In another's bytes: the checkpoint ties the two and stores one.
    As(usize),
}

/// Where a weight lies in the buffer: its first layer's offset, and the bytes from one layer's
/// to the next's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Laid {
    pub offset: Bytes,
    pub stride: Bytes,
}

impl Laid {
    /// Where a layer of it lies.
    pub const fn at(&self, layer: crate::Layer) -> Bytes {
        Bytes::new(self.offset.get() + layer.get() * self.stride.get())
    }
}

/// Where each weight lies, and the buffer's size.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Layout<const N: usize> {
    pub weights: [Laid; N],
    pub bytes: Bytes,
}

/// Lay every weight, in the order given. A weight read after another follows it with nothing
/// between, and the run of them is laid as one, each layer at a multiple of `align`.
pub const fn lay<const N: usize>(weights: &[Weight; N], align: Bytes) -> Layout<N> {
    // The weight each lies directly after, and the one whose bytes it is: itself where none.
    let (mut before, mut same) = ([0usize; N], [0usize; N]);
    let mut at = 0;
    while at < N {
        (before[at], same[at]) = (at, at);
        match weights[at].lies {
            Lies::Apart => {}
            Lies::After(of) => {
                assert!(
                    weights[at].layers.get() == weights[of].layers.get(),
                    "weights read as one buffer have as many layers"
                );
                before[at] = of;
            }
            Lies::As(other) => {
                assert!(
                    weights[at].bytes.get() == weights[other].bytes.get()
                        && weights[at].layers.get() == weights[other].layers.get(),
                    "tied weights are one size"
                );
                assert!(
                    matches!(weights[other].lies, Lies::Apart | Lies::After(_)),
                    "a weight is tied to one that has bytes of its own"
                );
                same[at] = other;
            }
        }
        at += 1;
    }

    let (mut offsets, mut strides) = ([0u64; N], [0u64; N]);
    let mut bytes = 0u64;
    // A run starts at a weight that follows none and has bytes of its own.
    let mut first = 0;
    while first < N {
        if before[first] == first && same[first] == first {
            // The run's bytes a layer: the weights that follow one another from here.
            let mut run = weights[first].bytes.get();
            let mut last = first;
            let mut next = 0;
            while next < N {
                if next != last && before[next] == last {
                    offsets[next] = run;
                    run += weights[next].bytes.get();
                    last = next;
                    next = 0;
                } else {
                    next += 1;
                }
            }
            let stride = run.div_ceil(align.get()) * align.get();
            let base = bytes.div_ceil(align.get()) * align.get();
            // Every weight of the run, from the run's start.
            let mut member = 0;
            while member < N {
                let mut head = member;
                while before[head] != head {
                    head = before[head];
                }
                if head == first && same[member] == member {
                    offsets[member] += base;
                    strides[member] = stride;
                }
                member += 1;
            }
            bytes = base + stride * weights[first].layers.get();
        }
        first += 1;
    }

    let mut laid = [Laid {
        offset: Bytes::new(0),
        stride: Bytes::new(0),
    }; N];
    let mut at = 0;
    while at < N {
        laid[at] = Laid {
            offset: Bytes::new(offsets[same[at]]),
            stride: Bytes::new(strides[same[at]]),
        };
        at += 1;
    }
    Layout {
        weights: laid,
        bytes: Bytes::new(bytes),
    }
}

/// One tensor of a checkpoint, as its file's header states it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Tensor<'a> {
    pub name: &'a str,
    pub format: Format,
    pub shape: &'a [u64],
    pub bytes: Bytes,
}

/// A checkpoint's tensors: its files' headers.
pub trait Source {
    /// Where a tensor's bytes are: which file, and where in it.
    type From;

    /// Hand `each` every tensor and where its bytes are, stopping at the first it refuses.
    fn tensors<E>(
        &self,
        each: impl FnMut(&Tensor<'_>, &Self::From) -> Result<(), E>,
    ) -> Result<(), E>;
}

/// A source whose files are mapped: a tensor's bytes are memory, read where they are copied.
pub trait Mapped: Source {
    /// A tensor's bytes, in the file that stores them.
    fn bytes(&self, from: &Self::From) -> &[u8];
}

/// Where a target holds a forward's weights: one buffer, filled once from where a source's
/// tensors are.
pub trait Place<From> {
    /// The buffer, once filled.
    type Buffer;
    /// What stops a copy: the file's or the device's own failure.
    type Failed;

    /// Copy a tensor's bytes from where they are to `at` of the buffer.
    fn place(&mut self, tensor: &Tensor<'_>, from: &From, at: Bytes) -> Result<(), Self::Failed>;

    /// The buffer, every tensor in its place.
    fn filled(self) -> Self::Buffer;
}

/// A forward's weights, loaded: the one buffer they lie in. Only a loader makes one.
pub trait Loaded {
    /// The buffer a target holds them in.
    type Buffer;

    /// The buffer, every tensor in its place.
    fn buffer(&self) -> &Self::Buffer;
}

/// Why a checkpoint is not the weights of a forward. The loader is the one door: what comes
/// through it is the forward's weights, and nothing checks them again.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Refused<F> {
    /// A tensor's element is not the one the weight is stored at.
    Format {
        weight: &'static str,
        stored: Format,
        expected: Format,
    },
    /// A tensor's extents are not the weight's.
    Shape {
        weight: &'static str,
        rows: crate::Extent,
        cols: crate::Extent,
    },
    /// A tensor is of a layer the forward does not have.
    Layer {
        weight: &'static str,
        layer: crate::Layer,
    },
    /// The checkpoint holds `found` of a weight's `layers` tensors.
    Missing {
        weight: &'static str,
        found: u64,
        layers: crate::Layers,
    },
    /// A copy failed.
    Failed(F),
}

/// The layer a tensor's name states, where it is `prefix`, a layer, `stem`, then the `suffix`
/// its storage gives the tensor.
pub fn layer_of(name: &str, prefix: &str, stem: &str, suffix: &str) -> Option<crate::Layer> {
    let digits = (name.strip_prefix(prefix)?)
        .strip_suffix(suffix)?
        .strip_suffix(stem)?;
    let canonical = digits == "0" || !digits.starts_with('0');
    match canonical && digits.bytes().all(|digit| digit.is_ascii_digit()) {
        true => digits.parse().ok().map(crate::Layer::new),
        false => None,
    }
}

/// Whether a tensor's name is `stem`, then the `suffix` its storage gives the tensor.
pub fn named(name: &str, stem: &str, suffix: &str) -> bool {
    name.strip_suffix(suffix) == Some(stem)
}

/// Admit a tensor as a layer of the weight `V`: its element is the weight's, its extents are
/// the weight's rows and columns in either order (a projection is stored outputs first) or
/// its columns alone where it is one row, and the forward has the layer.
pub fn admit<V: crate::kernel::Value, F>(
    weight: &'static str,
    tensor: &Tensor<'_>,
    layer: crate::Layer,
    layers: crate::Layers,
) -> Result<(), Refused<F>> {
    let expected = <V::Elem as crate::kernel::Element>::FORMAT;
    if tensor.format != expected {
        return Err(Refused::Format {
            weight,
            stored: tensor.format,
            expected,
        });
    }
    let (rows, cols) = (V::ROWS.get(), V::COLS.get());
    let shaped = match tensor.shape {
        [only] => rows == 1 && *only == cols,
        [first, second] => (*first, *second) == (rows, cols) || (*first, *second) == (cols, rows),
        _ => false,
    };
    if !shaped {
        return Err(Refused::Shape {
            weight,
            rows: V::ROWS,
            cols: V::COLS,
        });
    }
    match layer.get() < layers.get() {
        true => Ok(()),
        false => Err(Refused::Layer { weight, layer }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Layer, Layers};

    const fn weight(bytes: u64, layers: u64, lies: Lies) -> Weight {
        Weight {
            bytes: Bytes::new(bytes),
            layers: Layers::new(layers),
            lies,
        }
    }

    /// A table, a gain a layer, two projections a layer read as one buffer, and a head that is
    /// the table's bytes or its own.
    const fn laid(head: Lies) -> Layout<5> {
        let weights = [
            weight(4096, 1, Lies::Apart),
            weight(24, 3, Lies::Apart),
            weight(100, 3, Lies::Apart),
            weight(100, 3, Lies::After(2)),
            weight(4096, 1, head),
        ];
        lay(&weights, Bytes::new(16))
    }

    #[test]
    fn a_layer_of_a_weight_is_a_stride_on() {
        const LAID: Layout<5> = laid(Lies::Apart);
        let offsets = LAID.weights.map(|weight| weight.offset.get());
        let strides = LAID.weights.map(|weight| weight.stride.get());
        assert_eq!(offsets, [0, 4096, 4192, 4292, 4816]);
        assert_eq!(strides, [4096, 32, 208, 208, 4096]);
        assert_eq!(LAID.bytes.get(), 4816 + 4096);
        assert_eq!(LAID.weights[1].at(Layer::new(2)).get(), 4096 + 64);
    }

    #[test]
    fn a_weight_read_after_another_follows_it_in_every_layer() {
        const LAID: Layout<5> = laid(Lies::Apart);
        for layer in 0..3 {
            let layer = Layer::new(layer);
            assert_eq!(
                LAID.weights[3].at(layer).get(),
                LAID.weights[2].at(layer).get() + 100
            );
        }
    }

    #[test]
    fn a_tied_weight_is_the_others_bytes() {
        const LAID: Layout<5> = laid(Lies::As(0));
        assert_eq!(LAID.weights[4], LAID.weights[0]);
        assert_eq!(LAID.bytes.get(), 4816);
    }

    #[test]
    fn a_layer_is_stated_in_plain_digits() {
        let layer = |name| layer_of(name, "model.layers.", ".mlp.up_proj.", "weight");
        assert_eq!(
            layer("model.layers.12.mlp.up_proj.weight"),
            Some(Layer::new(12))
        );
        assert_eq!(
            layer("model.layers.0.mlp.up_proj.weight"),
            Some(Layer::new(0))
        );
        assert_eq!(layer("model.layers.012.mlp.up_proj.weight"), None);
        assert_eq!(layer("model.layers..mlp.up_proj.weight"), None);
        assert_eq!(layer("model.layers.1.mlp.gate_proj.weight"), None);
    }
}
