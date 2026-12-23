// SPDX-License-Identifier: Apache-2.0
//! Coloring, as the const fns a body emits beside its region: where each of its values lies,
//! and which of its uses wait for what was launched before them.
//!
//! The lifetimes are fixed where the body is expanded, from its ops and the roles of the
//! buffers its kernels bind:
//! - a value written in place keeps the buffer of the value it overwrites;
//! - a written value is live from its write to its last read;
//! - a read takes nothing new.
//!
//! The sizes are consts of the checkpoint, the quant and the workload, and which kernel runs at
//! a use is a const of them too. So the offsets, and the waits that follow from them, are
//! computed by rustc at each instantiation: there is no arena, and nothing runs at run time.
//!
//! A value is `(bytes, live, held)`: its size, the uses it is live over (a bit a use, 64 a
//! word, of as many words as hold the body's uses), and whether the instantiation has it. Two values that lie in one buffer are
//! `(value, with, holds, in_place)`.

use proc_macro2::TokenStream;
use quote::quote;

/// Whose region a body's values lie in.
pub(crate) enum Region {
    /// Its own: its values are the region's.
    Own,
    /// That of the body whose values it takes: its own lie among those.
    Taken,
}

/// The const fns of a region.
pub(crate) fn functions(region: Region) -> TokenStream {
    let classes = quote! {
        /// The buffer each value lies in, as the first value of it, and the uses each buffer
        /// is live over. Two values lie in one where a kernel that runs writes one over the
        /// other, or where they are one name around a loop.
        const fn classes<const N: usize, const U: usize>(
            buffers: &[(u64, [u64; U], bool); N],
            shared: &[(usize, usize, bool, bool)],
        ) -> ([usize; N], [[u64; U]; N]) {
            let mut class = [0usize; N];
            let mut at = 0;
            while at < N {
                class[at] = at;
                at += 1;
            }
            let mut at = 0;
            while at < shared.len() {
                let (value, with, holds, _) = shared[at];
                if holds && buffers[value].2 && buffers[with].2 {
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
            let (mut own, mut live) = ([[0u64; U]; N], [[0u64; U]; N]);
            let mut at = 0;
            while at < N {
                let mut first = at;
                while class[first] != first {
                    first = class[first];
                }
                class[at] = first;
                if buffers[at].2 {
                    assert!(
                        buffers[at].0 == buffers[first].0,
                        "the values of one buffer have one size"
                    );
                    own[at] = buffers[at].1;
                    live[first] = Self::either(live[first], own[at]);
                }
                at += 1;
            }
            // Two values of one buffer are live together only at the launch that writes one
            // over the other.
            let mut a = 0;
            while a < N {
                let mut b = a + 1;
                while b < N {
                    if class[a] == class[b] && Self::any_of(&own[a], &own[b]) {
                        let mut together = [0u64; U];
                        let mut word = 0;
                        while word < U {
                            together[word] = own[a][word] & own[b][word];
                            word += 1;
                        }
                        let mut at = 0;
                        while at < shared.len() {
                            let (value, with, holds, in_place) = shared[at];
                            if holds
                                && in_place
                                && ((value == a && with == b) || (value == b && with == a))
                            {
                                // The launch that writes it: the first it is live at.
                                let mut word = 0;
                                while word < U {
                                    let first = own[value][word] & own[value][word].wrapping_neg();
                                    if first != 0 {
                                        together[word] &= !first;
                                        break;
                                    }
                                    word += 1;
                                }
                            }
                            at += 1;
                        }
                        assert!(
                            !Self::any_of(&together, &together),
                            "two values of one buffer are live together only where a kernel \
                             writes one over the other"
                        );
                    }
                    b += 1;
                }
                a += 1;
            }
            (class, live)
        }
    };
    let place = match region {
        Region::Own => quote! {
            /// Each value's offset and the region's size: a buffer takes the lowest place of
            /// its size that nothing live beside it holds, else the region's end.
            const fn place<const N: usize, const U: usize>(
                buffers: &[(u64, [u64; U], bool); N],
                shared: &[(usize, usize, bool, bool)],
                align: u64,
            ) -> ([u64; N], u64) {
                let (class, live) = Self::classes(buffers, shared);
                let mut offsets = [0u64; N];
                let mut region = 0u64;
                let mut at = 0;
                while at < N {
                    if class[at] == at && buffers[at].2 {
                        let mut taken = u64::MAX;
                        let mut held = 0;
                        while held < at {
                            let candidate = class[held] == held
                                && buffers[held].2
                                && buffers[held].0 == buffers[at].0
                                && offsets[held] < taken;
                            if candidate {
                                let place = offsets[held];
                                let mut free = true;
                                let mut other = 0;
                                while other < at {
                                    if class[other] == other
                                        && buffers[other].2
                                        && offsets[other] == place
                                        && Self::any_of(&live[other], &live[at])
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
                            taken = region.div_ceil(align) * align;
                            region = taken + buffers[at].0;
                        }
                        offsets[at] = taken;
                    }
                    at += 1;
                }
                // A value the instantiation does not have lies at the region's end.
                let mut placed = [region; N];
                let mut at = 0;
                while at < N {
                    if buffers[at].2 {
                        placed[at] = offsets[class[at]];
                    }
                    at += 1;
                }
                (placed, region)
            }
        },
        Region::Taken => quote! {
            /// Each value's offset, and where the last of them ends. The first values are
            /// `given` where another body placed them; each other buffer takes the lowest
            /// place that meets nothing live beside it: the region's start, or where a value
            /// placed before it ends.
            const fn place_among<const N: usize, const U: usize>(
                given: &[u64],
                buffers: &[(u64, [u64; U], bool); N],
                shared: &[(usize, usize, bool, bool)],
                align: u64,
            ) -> ([u64; N], u64) {
                assert!(given.len() <= N, "a value given is one of the buffers");
                let (class, live) = Self::classes(buffers, shared);
                let mut offsets = [0u64; N];
                let mut at = 0;
                while at < N {
                    if at < given.len() {
                        assert!(
                            buffers[at].2 && class[at] == at,
                            "each value given lies in a buffer of its own"
                        );
                        offsets[at] = given[at];
                    } else if class[at] == at && buffers[at].2 {
                        let bytes = buffers[at].0;
                        let mut taken = u64::MAX;
                        let mut after = 0;
                        while after <= at {
                            let candidate = match after {
                                0 => 0,
                                _ if class[after - 1] == after - 1 && buffers[after - 1].2 => {
                                    let end = offsets[after - 1] + buffers[after - 1].0;
                                    end.div_ceil(align) * align
                                }
                                _ => u64::MAX,
                            };
                            if candidate < taken {
                                let mut free = true;
                                let mut other = 0;
                                while other < at {
                                    if class[other] == other
                                        && buffers[other].2
                                        && Self::any_of(&live[other], &live[at])
                                        && candidate < offsets[other] + buffers[other].0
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
                    if buffers[at].2 {
                        let end = offsets[class[at]] + buffers[at].0;
                        if end > region {
                            region = end;
                        }
                    }
                    at += 1;
                }
                let mut placed = [region; N];
                let mut at = 0;
                while at < N {
                    if buffers[at].2 {
                        placed[at] = offsets[class[at]];
                    }
                    at += 1;
                }
                (placed, region)
            }
        },
    };
    quote! {
        /// Whether a use is one of both sets: a set of uses is a bit a use, 64 a word.
        const fn any_of<const U: usize>(a: &[u64; U], b: &[u64; U]) -> bool {
            let mut word = 0;
            while word < U {
                if a[word] & b[word] != 0 {
                    return true;
                }
                word += 1;
            }
            false
        }

        /// The uses each value is live over: each stretch `(value, needs, from, until)` of it
        /// whose uses `needs` the instantiation all runs.
        const fn lives<const N: usize, const U: usize>(
            stretches: &[(usize, [u64; U], u32, u32)],
            selected: &[u64; U],
        ) -> [[u64; U]; N] {
            let mut live = [[0u64; U]; N];
            let mut at = 0;
            while at < stretches.len() {
                let (value, needs, from, until) = stretches[at];
                let (mut runs, mut word) = (true, 0);
                while word < U {
                    runs = runs && needs[word] & !selected[word] == 0;
                    word += 1;
                }
                if runs {
                    let mut used = from;
                    while used <= until {
                        live[value][used as usize / 64] |= 1 << (used % 64);
                        used += 1;
                    }
                }
                at += 1;
            }
            live
        }

        #classes

        #place

        /// The values of `a` and those of `b`: a set of values is a bit a value, 64 a word.
        const fn either<const W: usize>(a: [u64; W], b: [u64; W]) -> [u64; W] {
            let mut both = a;
            let mut word = 0;
            while word < W {
                both[word] |= b[word];
                word += 1;
            }
            both
        }

        /// Whether a value of `a` and a value of `b` share a byte of the region, among the
        /// values the instantiation has.
        const fn meets<const N: usize, const W: usize, const U: usize>(
            placed: &[u64; N],
            buffers: &[(u64, [u64; U], bool); N],
            a: &[u64; W],
            b: &[u64; W],
        ) -> bool {
            let mut i = 0;
            while i < N {
                if a[i / 64] >> (i % 64) & 1 == 1 && buffers[i].2 {
                    let mut j = 0;
                    while j < N {
                        if b[j / 64] >> (j % 64) & 1 == 1
                            && buffers[j].2
                            && placed[i] < placed[j] + buffers[j].0
                            && placed[j] < placed[i] + buffers[i].0
                        {
                            return true;
                        }
                        j += 1;
                    }
                }
                i += 1;
            }
            false
        }

        /// The uses that wait, a bit a use. What is launched without a wait between may run
        /// together, so a use waits where it reads or writes bytes a launch since the last
        /// wait wrote, or writes bytes one read; the same for a kind one of them steps. The
        /// first use that runs of each block in `firsts` waits for the block before it.
        const fn barriers<const N: usize, const W: usize, const U: usize>(
            placed: &[u64; N],
            buffers: &[(u64, [u64; U], bool); N],
            accesses: &[(u32, bool, [u64; W], [u64; W], u128, u128)],
            firsts: &[u32],
        ) -> [u64; U] {
            let mut waits = [0u64; U];
            // What has been read and written since the last wait: values, and kinds.
            let (mut read, mut wrote) = ([0u64; W], [0u64; W]);
            let (mut kinds, mut stepped) = (0u128, 0u128);
            // Whether a block has begun since the last use that ran, and the use before.
            let (mut first, mut before) = (false, 0u32);
            let mut at = 0;
            while at < accesses.len() {
                let used = accesses[at].0;
                let mut block = 0;
                while block < firsts.len() {
                    first = first
                        || (firsts[block] <= used && (at == 0 || firsts[block] > before));
                    block += 1;
                }
                before = used;
                // The use's kernels follow one another: what the ones that run read and write.
                let (mut reads, mut writes) = ([0u64; W], [0u64; W]);
                let (mut of, mut steps) = (0u128, 0u128);
                let mut runs = false;
                while at < accesses.len() && accesses[at].0 == used {
                    if accesses[at].1 {
                        runs = true;
                        reads = Self::either(reads, accesses[at].2);
                        writes = Self::either(writes, accesses[at].3);
                        of |= accesses[at].4;
                        steps |= accesses[at].5;
                    }
                    at += 1;
                }
                if !runs {
                    continue;
                }
                let waited = first
                    || Self::meets(placed, buffers, &Self::either(reads, writes), &wrote)
                    || Self::meets(placed, buffers, &writes, &read)
                    || (of | steps) & stepped != 0
                    || steps & kinds != 0;
                if waited {
                    waits[used as usize / 64] |= 1 << (used % 64);
                    (read, wrote, kinds, stepped) = ([0; W], [0; W], 0, 0);
                }
                first = false;
                read = Self::either(read, reads);
                wrote = Self::either(wrote, writes);
                kinds |= of;
                stepped |= steps;
            }
            waits
        }
    }
}
