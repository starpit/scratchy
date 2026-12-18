// SPDX-License-Identifier: Apache-2.0
//! The ops a carrier's body calls, on Metal: each the shape law the shape check states
//! (`typed_shapes::ops`), its body the kernels it encodes. A value an op defers (a GEMM, a
//! residual sum) is encoded by the op that reads it — fused, where the reader's kernel takes it.

use std::rc::Rc;

use super::{
    Act, BlockTable, Dim, KvLayer, LazyGemm, Model, Place, Rotary, Run, Span, Tokens, W1, W2,
};
use crate::kv_int8::Int8DecodeShape;
use crate::specialized_pipeline_cache::ConstantValue as C;
use crate::tape::ids::LayerId;
use crate::tape::lowered::{GemmDims, MetalDtype, RuntimeBindingKind as Rt};

/// A norm's threads: the row's width to the next power of two, 32 to 1024.
const fn norm_threads(width: u32) -> u32 {
    let p = width.next_power_of_two();
    if p < 32 {
        32
    } else if p > 1024 {
        1024
    } else {
        p
    }
}

impl<M> Run<'_, M> {
    /// `p`'s value, written: its deferred GEMM encoded, if it waits on one. Its span.
    fn need(&self, p: &Rc<Place>) -> Span {
        if let Some(g) = self.take_lazy(p) {
            self.encode_gemm(g);
        }
        p.span()
    }

    /// `p`'s span, placed: what the op writing it binds.
    fn write(&self, p: &Place) -> Span {
        self.place(p);
        p.span()
    }

    pub(super) fn encode_gemm(&self, g: LazyGemm) {
        assert!(
            !g.silu,
            "a GEMM read through `silu` is a gated MLP's, fused by its product"
        );
        let x = self.need(&g.x);
        let out = self.write(&g.out);
        let body = crate::interpreter::metal::pipelines::gemm_body(
            g.dims.m,
            g.dims.n,
            g.dims.k,
            self.has_nax(),
        );
        let (key, shape) =
            crate::interpreter::metal::pipelines::gemm_pipeline(MetalDtype::Bf16, g.dims, body)
                .unwrap_or_else(|e| panic!("gemm pipeline: {e}"));
        self.launch(super::Launch {
            library: key.library_name,
            function: key.kernel_name,
            constants: &key.constants,
            threadgroups: shape.threadgroups,
            threads: shape.threads_per_threadgroup,
            binds: &[(0, out.start), (1, x.start), (2, g.w)],
            reads: &[x],
            writes: &[out],
        });
    }
}

/// `table[ids]`: each row's embedding.
pub fn embed<M, T: Dim, V: Dim, D: Dim>(
    tr: &Run<'_, M>,
    ids: Tokens<T>,
    table: W2<V, D>,
) -> Act<T, D> {
    let out = tr.act::<T, D>();
    let o = tr.write(&out.place);
    tr.launch(super::Launch {
        library: "embed",
        function: "embed_bf16_specialized",
        constants: &[C::uint(0, T::N), C::uint(1, D::N)],
        threadgroups: (T::N.div_ceil(256), 1, 1),
        threads: (256, 1, 1),
        binds: &[(0, o.start), (1, table.addr), (2, ids.addr)],
        reads: &[Span::new(ids.addr, T::N as u64 * 4)],
        writes: &[o],
    });
    tr.embedded.set(o.start);
    out
}

/// RMS-normalize each row of `x` by gain `w` — and, when `x` is a residual sum not yet taken,
/// take it in the same pass: the sum stored in place, the normed row beside it. A sum onto the
/// embedded rows runs as its own fused add-norm, the normed row over the addend: a row program
/// never reads them (main's fold: `tape_folding`'s `row_programs`).
pub fn rmsnorm<M: Model, T: Dim, D: Dim>(tr: &Run<'_, M>, x: Act<T, D>, w: W1<D>) -> Act<T, D> {
    let pending = tr.take_pending(&x);
    let x = tr.need(&x.place);
    match pending {
        None => {
            let out = tr.act::<T, D>();
            let o = tr.write(&out.place);
            tr.launch(super::Launch {
                library: "rmsnorm",
                function: "rmsnorm_bf16_s_f16_specialized",
                constants: &[
                    C::uint(0, T::N),
                    C::uint(1, D::N),
                    C::float(2, M::EPS),
                    C::float(3, 0.0),
                    C::uint(4, norm_threads(D::N)),
                ],
                threadgroups: (T::N, 1, 1),
                threads: (norm_threads(D::N), 1, 1),
                binds: &[(0, o.start), (1, x.start), (2, w.addr)],
                reads: &[x],
                writes: &[o],
            });
            out
        }
        Some(delta) if x.start == tr.embedded.get() => {
            let d = tr.need(&delta.place);
            tr.launch(super::Launch {
                library: "fused_add_rmsnorm",
                function: "fused_add_rmsnorm_bf16_s_f16_specialized",
                constants: &[
                    C::uint(0, T::N),
                    C::uint(1, D::N),
                    C::float(2, M::EPS),
                    C::float(3, 0.0),
                    C::uint(4, norm_threads(D::N)),
                ],
                threadgroups: (T::N, 1, 1),
                threads: (norm_threads(D::N), 1, 1),
                binds: &[(0, x.start), (1, d.start), (2, w.addr)],
                reads: &[x, d],
                writes: &[x, d],
            });
            delta
        }
        Some(delta) => {
            let d = tr.need(&delta.place);
            let out = tr.act::<T, D>();
            let o = tr.write(&out.place);
            // The row program: r2 = in0 + in1, r3 = norm(r2) · gain 0; the sum to out0, the
            // normed row to out1.
            const LOAD_0: u32 = 0;
            const LOAD_1: u32 = 0x110;
            const ADD: u32 = 0x1021;
            const NORM: u32 = 0x232;
            const STORE_SUM: u32 = 0x205;
            const STORE_NORMED: u32 = 0x315;
            tr.launch(super::Launch {
                library: "row_program",
                function: "row_program_bf16_s_f16",
                constants: &[
                    C::uint(0, D::N),
                    C::uint(1, norm_threads(D::N)),
                    C::uint(2, 6),
                    C::uint(3, LOAD_0),
                    C::float(4, 0.0),
                    C::float(5, 0.0),
                    C::uint(6, LOAD_1),
                    C::float(7, 0.0),
                    C::float(8, 0.0),
                    C::uint(9, ADD),
                    C::float(10, 0.0),
                    C::float(11, 0.0),
                    C::uint(12, NORM),
                    C::float(13, M::EPS),
                    C::float(14, 0.0),
                    C::uint(15, STORE_SUM),
                    C::float(16, 0.0),
                    C::float(17, 0.0),
                    C::uint(18, STORE_NORMED),
                    C::float(19, 0.0),
                    C::float(20, 0.0),
                ],
                threadgroups: (T::N, 1, 1),
                threads: (norm_threads(D::N), 1, 1),
                binds: &[
                    (0, d.start),
                    (1, x.start),
                    (4, x.start),
                    (5, o.start),
                    (7, w.addr),
                ],
                reads: &[d, x],
                writes: &[x, o],
            });
            out
        }
    }
}

/// `x · w`: deferred, so its reader may fuse it.
pub fn gemm<M, T: Dim, K: Dim, N: Dim>(tr: &Run<'_, M>, x: Act<T, K>, w: W2<K, N>) -> Act<T, N> {
    let out = tr.act::<T, N>();
    tr.defer_gemm(LazyGemm {
        x: x.place,
        w: w.addr,
        out: out.place.clone(),
        dims: GemmDims {
            m: T::N,
            n: N::N,
            k: K::N,
        },
        silu: false,
    });
    out
}

/// `silu(x)`: a GEMM's, taken by the product its gated MLP forms.
pub fn silu<M, T: Dim, D: Dim>(tr: &Run<'_, M>, x: Act<T, D>) -> Act<T, D> {
    assert!(
        tr.silu_lazy(&x.place),
        "silu reads a gate projection, fused into its gated MLP's product"
    );
    x
}

/// `a · b`: a gated MLP's `silu(x · gate) · (x · up)`, one kernel over the packed `[gate; up]`
/// rows.
pub fn mul<M, T: Dim, D: Dim>(tr: &Run<'_, M>, a: Act<T, D>, b: Act<T, D>) -> Act<T, D> {
    let gate = tr
        .take_lazy(&a.place)
        .expect("the product of a gated MLP reads its gate GEMM");
    let up = tr
        .take_lazy(&b.place)
        .expect("the product of a gated MLP reads its up GEMM");
    let packed = gate.w + gate.dims.n as u64 * gate.dims.k as u64 * 2;
    assert!(
        gate.silu && !up.silu && Rc::ptr_eq(&gate.x, &up.x) && up.w == packed,
        "a gated MLP's gate and up read one row through `[gate; up]` packed weights"
    );
    let x = tr.need(&gate.x);
    let out = tr.act::<T, D>();
    let o = tr.write(&out.place);
    tr.launch(super::Launch {
        library: "fused_gate_up_silu_mul",
        function: "fused_gate_up_silu_mul_decode_bf16_specialized",
        constants: &[
            C::uint(3, T::N),
            C::uint(4, D::N),
            C::uint(5, gate.dims.k),
            C::boolean(9, false),
        ],
        threadgroups: (D::N.div_ceil(4), 1, 1),
        threads: (256, 1, 1),
        binds: &[(0, o.start), (1, x.start), (2, gate.w)],
        reads: &[x],
        writes: &[o],
    });
    out
}

/// `a + b`: deferred into `b`, the residual, for the norm that reads the sum.
pub fn add<M, T: Dim, D: Dim>(tr: &Run<'_, M>, a: Act<T, D>, b: Act<T, D>) -> Act<T, D> {
    tr.defer_add(&b, a);
    b
}

/// The rotary positions and KV cache an attention appends `k` and `v` to, its query rotated
/// with them — on a decode step, one kernel with the attention ([`attention`]).
pub struct Folded<T, D> {
    act: Act<T, D>,
    positions: Tokens<T>,
}
impl<T, D> super::Share for Folded<T, D> {
    fn share(&self) -> Self {
        Self {
            act: self.act.clone(),
            positions: self.positions,
        }
    }
}

/// `rope(q), rope(k), v`, appended to layer `kv`'s cache: folded into the attention reading them.
pub fn rope_append<M, T: Dim, Q: Dim, K: Dim, V: Dim>(
    _tr: &Run<'_, M>,
    q: Act<T, Q>,
    k: Act<T, K>,
    v: Act<T, V>,
    positions: Tokens<T>,
    _rotary: Rotary,
    _kv: KvLayer,
) -> (Folded<T, Q>, Folded<T, K>, Folded<T, V>) {
    (
        Folded { act: q, positions },
        Folded { act: k, positions },
        Folded { act: v, positions },
    )
}

/// Causal attention of `q` over layer `kv`'s cache with `k`, `v` appended: the int8 store's split
/// decode (its writer threadgroup rotating and appending the step's key and value), then the
/// combine of its splits.
pub fn attention<M: Model, T: Dim, Hd: Dim, Vd: Dim, H: Dim, Kv: Dim>(
    tr: &Run<'_, M>,
    q: Folded<T, super::Mul<Hd, H>>,
    k: Folded<T, super::Mul<Hd, Kv>>,
    v: Folded<T, super::Mul<Vd, Kv>>,
    kv: KvLayer,
    _block_table: BlockTable,
) -> Act<T, super::Mul<Vd, H>> {
    let (qs, ks, vs) = (
        tr.need(&q.act.place),
        tr.need(&k.act.place),
        tr.need(&v.act.place),
    );
    let layer = LayerId(kv.0);
    let rt = |kind| tr.runtime(kind);
    let (hd, nq, nkv) = (Hd::N, H::N, Kv::N);
    let cap = tr.step.kv_cap;
    let shape = Int8DecodeShape::of(hd, nq / nkv, cap * M::PAGE);
    let base = [
        C::uint(0, hd),
        C::uint(1, nq),
        C::uint(2, nkv),
        C::float(3, M::SCALE),
        C::uint(4, M::PAGE),
        C::uint(5, cap),
        C::uint(6, 0),
        C::int(7, 0),
        C::uint(8, hd),
        C::uint(9, hd / 2),
        C::uint(10, 1),
        C::uint(12, 1),
        C::uint(13, 1),
        C::uint(18, shape.splits()),
        C::uint(25, shape.combine_groups()),
    ];
    let mut decode = base.to_vec();
    decode.extend([
        C::uint(16, shape.heads()),
        C::uint(24, shape.key_group()),
        C::uint(19, hd),
        C::uint(20, hd / 2),
    ]);
    let (seq_used, table, cache_k, cache_v) = (
        rt(Rt::SeqUsedK),
        rt(Rt::BlockTable { layer }),
        rt(Rt::KvCacheK { layer }),
        rt(Rt::KvCacheV { layer }),
    );
    let (codes_k, codes_v, scales_k, scales_v, slots, positions) = (
        rt(Rt::KvCodesK { layer }),
        rt(Rt::KvCodesV { layer }),
        rt(Rt::KvScalesK { layer }),
        rt(Rt::KvScalesV { layer }),
        rt(Rt::SlotMapping { layer }),
        Span::new(q.positions.addr, T::N as u64 * 4),
    );
    let partials = tr.partials();
    let rope = tr.rope();
    tr.launch(super::Launch {
        library: "attention",
        function: "attention_decode_gqa_int8_bf16_specialized",
        constants: &decode,
        threadgroups: (T::N, nq / shape.heads(), shape.splits() + 1),
        threads: (hd, 1, 1),
        binds: &[
            (1, qs.start),
            (2, seq_used.start),
            (3, table.start),
            (4, cache_k.start),
            (5, cache_v.start),
            (6, rope),
            (7, codes_k.start),
            (8, codes_v.start),
            (9, scales_k.start),
            (10, scales_v.start),
            (13, slots.start),
            (16, partials.start),
            (17, ks.start),
            (18, vs.start),
            (19, positions.start),
            (21, rope),
        ],
        reads: &[
            qs, ks, vs, seq_used, table, slots, positions, codes_k, codes_v, scales_k, scales_v,
        ],
        writes: &[
            partials, cache_k, cache_v, codes_k, codes_v, scales_k, scales_v,
        ],
    });
    let out = tr.act::<T, super::Mul<Vd, H>>();
    let o = tr.write(&out.place);
    tr.launch(super::Launch {
        library: "attention",
        function: "attention_via_cache_v2_combine_bf16_specialized",
        constants: &base,
        threadgroups: (T::N, nq, 1),
        threads: (32 * shape.combine_groups(), 1, 1),
        binds: &[(0, o.start), (16, partials.start)],
        reads: &[partials],
        writes: &[o],
    });
    out
}

/// Capture `x` for a drafter: a model with no drafter captures no layer.
pub fn capture_hidden<M, T: Dim, D: Dim>(_tr: &Run<'_, M>, x: Act<T, D>) -> Act<T, D> {
    x
}
