// SPDX-License-Identifier: Apache-2.0
//! Coloring: where each value of an inference lies in its one region.
//!
//! The lifetimes are fixed where the forward is expanded, from its ops and the roles of the
//! buffers its kernels bind:
//! - a value written in place keeps the buffer of the value it overwrites;
//! - a written value is live from its write to its last read;
//! - a read takes nothing new.
//!
//! The sizes are consts of the checkpoint, the quant and the workload, so the offsets are
//! computed here, in a const fn: each instantiation's offsets and its region's size are consts.
//! There is no arena, and nothing runs at run time.

use crate::state::Bytes;

/// A stretch of launches a buffer is live over: its first and its last.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Span {
    pub from: u32,
    pub until: u32,
}

/// The values that lie in one buffer: one written in place over another, or one name carried
/// around a loop. A state's buffer that holds its part within one layer is one too.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Class {
    pub bytes: Bytes,
    /// Every stretch it is live over.
    pub live: &'static [Span],
}

/// Where each class lies in the region, and the region's size.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Colored<const N: usize> {
    pub offsets: [Bytes; N],
    pub region: Bytes,
}

/// Whether two buffers are live over a launch in common.
const fn meet(a: &[Span], b: &[Span]) -> bool {
    let mut i = 0;
    while i < a.len() {
        let mut j = 0;
        while j < b.len() {
            if a[i].from <= b[j].until && b[j].from <= a[i].until {
                return true;
            }
            j += 1;
        }
        i += 1;
    }
    false
}

/// Place `classes`, taken in the order given, the order their first values are written. Each
/// takes the lowest place a class of its own size has that is free over every stretch it is
/// live, else a new one at the region's end, at a multiple of `align`.
pub const fn color<const N: usize>(classes: &[Class; N], align: Bytes) -> Colored<N> {
    let mut offsets = [0u64; N];
    let mut region = 0u64;
    let mut at = 0;
    while at < N {
        let class = &classes[at];
        // The lowest place of its size that nothing live beside it holds.
        let mut taken: u64 = u64::MAX;
        let mut held = 0;
        while held < at {
            let place = offsets[held];
            if classes[held].bytes.get() == class.bytes.get() && place < taken {
                let mut free = true;
                let mut other = 0;
                while other < at {
                    if offsets[other] == place && meet(classes[other].live, class.live) {
                        free = false;
                    }
                    other += 1;
                }
                if free {
                    taken = place;
                }
            }
            held += 1;
        }
        if taken == u64::MAX {
            taken = region.div_ceil(align.get()) * align.get();
            region = taken + class.bytes.get();
        }
        offsets[at] = taken;
        at += 1;
    }
    let mut placed = [Bytes::new(0); N];
    let mut at = 0;
    while at < N {
        placed[at] = Bytes::new(offsets[at]);
        at += 1;
    }
    Colored {
        offsets: placed,
        region: Bytes::new(region),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn span(from: u32, until: u32) -> Span {
        Span { from, until }
    }

    /// One token through a llama layer as `llama.py` is covered: the embedding at launch 1, the
    /// first norm at 2, then a layer's twelve kernels from 3 (q and its rope, k and its rope, v,
    /// the append, the attention, o, the add and norm, the gated product, down, the add and the
    /// next layer's norm). Sizes are smollm2-135m's at one row of bf16: 576 wide is 1152 bytes,
    /// a key or value row of 3 heads of 64 is 384, the gated product of 1536 is 3072.
    const LAYER: [Class; 8] = [
        // The residual stream, written in place by every add.
        Class {
            bytes: Bytes::new(1152),
            live: &[span(1, 14)],
        },
        // The normed rows: the first norm's, then the down projection's output, over which
        // the next layer's norm is written. Read by the three projections of the next layer.
        Class {
            bytes: Bytes::new(1152),
            live: &[span(2, 7), span(13, 14)],
        },
        // The queries, roped in place.
        Class {
            bytes: Bytes::new(1152),
            live: &[span(3, 9)],
        },
        // The keys, roped in place, and the values.
        Class {
            bytes: Bytes::new(384),
            live: &[span(5, 8)],
        },
        Class {
            bytes: Bytes::new(384),
            live: &[span(7, 8)],
        },
        // The attention's output.
        Class {
            bytes: Bytes::new(1152),
            live: &[span(9, 10)],
        },
        // The output projection's, over which the post-attention norm is written.
        Class {
            bytes: Bytes::new(1152),
            live: &[span(10, 12)],
        },
        // The gated product.
        Class {
            bytes: Bytes::new(3072),
            live: &[span(12, 13)],
        },
    ];

    /// The layer lies in three 576-wide buffers, two of a key row and one of the gated product:
    /// 7296 bytes, where main's arena has those six slots at the same sizes (and three more of
    /// 3072 that none of its commands binds). The attention's output takes the normed rows'
    /// buffer between their uses, and the output projection's takes the queries'.
    #[test]
    fn a_llama_layer_lies_in_six_buffers() {
        const PLACED: Colored<8> = color(&LAYER, Bytes::new(16));
        let offsets = PLACED.offsets.map(Bytes::get);
        assert_eq!(offsets, [0, 1152, 2304, 3456, 3840, 1152, 2304, 4224]);
        assert_eq!(PLACED.region.get(), 3 * 1152 + 2 * 384 + 3072);
    }

    /// A buffer written by the launch that reads another does not take its place: the two are
    /// live over that launch.
    #[test]
    fn a_launch_does_not_write_over_what_it_reads() {
        const PAIR: [Class; 2] = [
            Class {
                bytes: Bytes::new(1152),
                live: &[span(0, 1)],
            },
            Class {
                bytes: Bytes::new(1152),
                live: &[span(1, 2)],
            },
        ];
        const PLACED: Colored<2> = color(&PAIR, Bytes::new(16));
        assert_eq!(PLACED.offsets.map(Bytes::get), [0, 1152]);
    }
}
