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

/// A value that may lie in a buffer of its own.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Buffer {
    pub bytes: Bytes,
    /// Every stretch it is live over.
    pub live: &'static [Span],
    /// Whether the instantiation has it: a value of a kernel that does not run there has no
    /// buffer.
    pub held: bool,
}

/// Two values that lie in one buffer where `holds`: one written in place over the other by the
/// kernel that runs, or one name carried around a loop.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Shared {
    pub value: usize,
    pub with: usize,
    pub holds: bool,
    /// Whether a kernel writes `value` over `with`: the two are then live together at that
    /// one launch, the kernel's. Two values that share a buffer any other way never are.
    pub in_place: bool,
}

/// The multiple every buffer lies at: one of every element's size and of a vector register's.
pub const ALIGN: Bytes = Bytes::new(16);

/// The launches a buffer is live over, a bit a launch.
const fn over(live: &[Span]) -> u128 {
    let mut mask = 0u128;
    let mut at = 0;
    while at < live.len() {
        assert!(
            live[at].from <= live[at].until && live[at].until < 128,
            "a forward of at most 128 uses is colored"
        );
        let mut launch = live[at].from;
        while launch <= live[at].until {
            mask |= 1 << launch;
            launch += 1;
        }
        at += 1;
    }
    mask
}

/// Each value's class, the first listed of the values it lies in one buffer with, and the
/// launches each class is live over, by its first value.
const fn classes<const N: usize>(
    buffers: &[Buffer; N],
    shared: &[Shared],
) -> ([usize; N], [u128; N]) {
    let mut class = [0usize; N];
    let mut at = 0;
    while at < N {
        class[at] = at;
        at += 1;
    }
    let mut at = 0;
    while at < shared.len() {
        let Shared {
            value, with, holds, ..
        } = shared[at];
        if holds && buffers[value].held && buffers[with].held {
            let (mut a, mut b) = (value, with);
            while class[a] != a {
                a = class[a];
            }
            while class[b] != b {
                b = class[b];
            }
            if a < b {
                class[b] = a;
            } else {
                class[a] = b;
            }
        }
        at += 1;
    }
    let (mut own, mut live) = ([0u128; N], [0u128; N]);
    let mut at = 0;
    while at < N {
        let mut first = at;
        while class[first] != first {
            first = class[first];
        }
        class[at] = first;
        if buffers[at].held {
            assert!(
                buffers[at].bytes.get() == buffers[first].bytes.get(),
                "the values of one buffer have one size"
            );
            own[at] = over(buffers[at].live);
            live[first] |= own[at];
        }
        at += 1;
    }
    // Two values of one buffer are live together only at the launch that writes one over the
    // other.
    let mut a = 0;
    while a < N {
        let mut b = a + 1;
        while b < N {
            let mut together = own[a] & own[b];
            if class[a] == class[b] && together != 0 {
                let mut at = 0;
                while at < shared.len() {
                    let Shared {
                        value,
                        with,
                        holds,
                        in_place,
                    } = shared[at];
                    if holds && in_place && ((value == a && with == b) || (value == b && with == a))
                    {
                        // The launch that writes it: the first it is live at.
                        together &= !(own[value] & own[value].wrapping_neg());
                    }
                    at += 1;
                }
                assert!(
                    together == 0,
                    "two values of one buffer are live together only where a kernel writes one \
                     over the other"
                );
            }
            b += 1;
        }
        a += 1;
    }
    (class, live)
}

/// Place every value of an instantiation. The values that share a buffer are one class, live
/// wherever any of them is; the classes are then placed as [`color`] places them, in the order
/// their first values are listed. A value the instantiation does not have lies nowhere: its
/// offset is the region's size.
pub const fn place<const N: usize>(
    buffers: &[Buffer; N],
    shared: &[Shared],
    align: Bytes,
) -> Colored<N> {
    let (class, live) = classes(buffers, shared);

    let mut offsets = [0u64; N];
    let mut region = 0u64;
    let mut at = 0;
    while at < N {
        if class[at] == at && buffers[at].held {
            // The lowest place of its size that nothing live beside it holds.
            let mut taken = u64::MAX;
            let mut held = 0;
            while held < at {
                let candidate = class[held] == held
                    && buffers[held].held
                    && buffers[held].bytes.get() == buffers[at].bytes.get()
                    && offsets[held] < taken;
                if candidate {
                    let place = offsets[held];
                    let mut free = true;
                    let mut other = 0;
                    while other < at {
                        if class[other] == other
                            && buffers[other].held
                            && offsets[other] == place
                            && live[other] & live[at] != 0
                        {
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
                region = taken + buffers[at].bytes.get();
            }
            offsets[at] = taken;
        }
        at += 1;
    }
    let mut placed = [Bytes::new(region); N];
    let mut at = 0;
    while at < N {
        if buffers[at].held {
            placed[at] = Bytes::new(offsets[class[at]]);
        }
        at += 1;
    }
    Colored {
        offsets: placed,
        region: Bytes::new(region),
    }
}

/// Place the values of what runs after a forward, in the forward's region. The first
/// `given.len()` of `buffers` are the forward's values it reads, each where `given` says it
/// lies and live for as long as it is read. Every other value of the forward is dead by then,
/// so each of the rest takes the lowest multiple of `align` at which no value live beside it
/// lies, from the region's start. `region` is where the last of them ends: the inference's
/// region is the larger of it and the forward's.
pub const fn place_among<const N: usize>(
    given: &[Bytes],
    buffers: &[Buffer; N],
    shared: &[Shared],
    align: Bytes,
) -> Colored<N> {
    assert!(given.len() <= N, "a value given is one of the buffers");
    let (class, live) = classes(buffers, shared);
    let mut offsets = [0u64; N];
    let mut at = 0;
    while at < N {
        if at < given.len() {
            assert!(
                buffers[at].held && class[at] == at,
                "each value given lies in a buffer of its own"
            );
            offsets[at] = given[at].get();
        } else if class[at] == at && buffers[at].held {
            // The lowest place that meets nothing live beside it: the region's start, or
            // where a value placed before it ends.
            let bytes = buffers[at].bytes.get();
            let mut taken = u64::MAX;
            let mut after = 0;
            while after <= at {
                let candidate = match after {
                    0 => 0,
                    _ if class[after - 1] == after - 1 && buffers[after - 1].held => {
                        let end = offsets[after - 1] + buffers[after - 1].bytes.get();
                        end.div_ceil(align.get()) * align.get()
                    }
                    _ => u64::MAX,
                };
                if candidate < taken {
                    let mut free = true;
                    let mut other = 0;
                    while other < at {
                        if class[other] == other
                            && buffers[other].held
                            && live[other] & live[at] != 0
                            && candidate < offsets[other] + buffers[other].bytes.get()
                            && offsets[other] < candidate + bytes
                        {
                            free = false;
                        }
                        other += 1;
                    }
                    if free {
                        taken = candidate;
                    }
                }
                after += 1;
            }
            offsets[at] = taken;
        }
        at += 1;
    }
    let mut region = 0u64;
    let mut at = 0;
    while at < N {
        if buffers[at].held {
            let end = offsets[class[at]] + buffers[at].bytes.get();
            if end > region {
                region = end;
            }
        }
        at += 1;
    }
    let mut placed = [Bytes::new(region); N];
    let mut at = 0;
    while at < N {
        if buffers[at].held {
            placed[at] = Bytes::new(offsets[class[at]]);
        }
        at += 1;
    }
    Colored {
        offsets: placed,
        region: Bytes::new(region),
    }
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

    /// Placed as values with nothing shared, the layer lies as its classes do.
    #[test]
    fn values_with_nothing_shared_are_their_own_classes() {
        const VALUES: [Buffer; 8] = {
            let mut values = [Buffer {
                bytes: Bytes::new(0),
                live: &[],
                held: true,
            }; 8];
            let mut at = 0;
            while at < 8 {
                values[at].bytes = LAYER[at].bytes;
                values[at].live = LAYER[at].live;
                at += 1;
            }
            values
        };
        const PLACED: Colored<8> = place(&VALUES, &[], Bytes::new(16));
        const COLORED: Colored<8> = color(&LAYER, Bytes::new(16));
        assert_eq!(PLACED, COLORED);
    }

    /// A value written in place lies where the one it overwrites does, where the kernel that
    /// writes it so runs; where another kernel runs it has a buffer of its own, and a value
    /// only the first kernel has lies nowhere.
    #[test]
    fn a_value_written_in_place_lies_where_its_kernel_says() {
        const fn values(fused: bool) -> [Buffer; 4] {
            let row = Bytes::new(1152);
            [
                // The delta, and the sum over the residual.
                Buffer {
                    bytes: row,
                    live: &[Span { from: 0, until: 1 }],
                    held: true,
                },
                Buffer {
                    bytes: row,
                    live: &[Span { from: 0, until: 3 }],
                    held: true,
                },
                // The norm of the sum: in the delta's buffer where the fused kernel runs.
                Buffer {
                    bytes: row,
                    live: &[Span { from: 1, until: 2 }],
                    held: true,
                },
                // A value of the fused kernel's own.
                Buffer {
                    bytes: Bytes::new(64),
                    live: &[Span { from: 1, until: 1 }],
                    held: fused,
                },
            ]
        }
        const fn shared(fused: bool) -> [Shared; 1] {
            [Shared {
                value: 2,
                with: 0,
                holds: fused,
                in_place: true,
            }]
        }
        const FUSED: Colored<4> = place(&values(true), &shared(true), Bytes::new(16));
        const APART: Colored<4> = place(&values(false), &shared(false), Bytes::new(16));
        assert_eq!(FUSED.offsets.map(Bytes::get), [0, 1152, 0, 2304]);
        assert_eq!(FUSED.region.get(), 2304 + 64);
        assert_eq!(APART.offsets.map(Bytes::get), [0, 1152, 2304, 3456]);
        assert_eq!(APART.region.get(), 3456);
    }

    /// A name carried around a loop is one buffer, so the value an iteration hands on is not
    /// written while the one it was handed is still read, unless a kernel writes it over that
    /// one.
    #[test]
    #[should_panic(expected = "live together only where a kernel writes one over the other")]
    fn a_value_handed_on_is_not_written_while_the_one_handed_is_read() {
        let row = Bytes::new(1152);
        let values = [
            Buffer {
                bytes: row,
                live: &[Span { from: 0, until: 0 }, Span { from: 1, until: 3 }],
                held: true,
            },
            Buffer {
                bytes: row,
                live: &[Span { from: 2, until: 4 }],
                held: true,
            },
        ];
        let carried = [Shared {
            value: 1,
            with: 0,
            holds: true,
            in_place: false,
        }];
        place(&values, &carried, ALIGN);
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

    /// What runs after a forward lies among the forward's dead values: a value written over
    /// one the forward handed it lies there, and its own values lie from the region's start,
    /// clear of what it still reads.
    #[test]
    fn what_follows_a_forward_lies_among_its_dead_values() {
        const fn values(at: Bytes) -> Colored<4> {
            let logits = Bytes::new(98_304);
            let buffers = [
                // The forward's logits, read by the first launch.
                Buffer {
                    bytes: logits,
                    live: &[Span { from: 0, until: 0 }],
                    held: true,
                },
                // The sampled rows' logits, written over them and read by the second.
                Buffer {
                    bytes: logits,
                    live: &[Span { from: 0, until: 1 }],
                    held: true,
                },
                // The tokens, live to the end.
                Buffer {
                    bytes: Bytes::new(4),
                    live: &[Span { from: 1, until: 1 }],
                    held: true,
                },
                // A value of a kernel that does not run here.
                Buffer {
                    bytes: Bytes::new(64),
                    live: &[Span { from: 1, until: 1 }],
                    held: false,
                },
            ];
            let shared = [Shared {
                value: 1,
                with: 0,
                holds: true,
                in_place: true,
            }];
            place_among(&[at], &buffers, &shared, ALIGN)
        }
        // The logits at the region's start: the tokens lie directly after them.
        const AFTER: Colored<4> = values(Bytes::new(0));
        assert_eq!(AFTER.offsets.map(Bytes::get), [0, 0, 98_304, 98_304 + 4]);
        assert_eq!(AFTER.region.get(), 98_304 + 4);
        // The logits further in: the tokens lie at the start, over values that are dead.
        const BEFORE: Colored<4> = values(Bytes::new(26_304));
        assert_eq!(
            BEFORE.offsets.map(Bytes::get),
            [26_304, 26_304, 0, 26_304 + 98_304]
        );
        assert_eq!(BEFORE.region.get(), 26_304 + 98_304);
    }
}
