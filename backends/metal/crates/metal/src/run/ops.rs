// SPDX-License-Identifier: Apache-2.0
//! The ops a carrier's body calls, on Metal: each the shape law the shape check states
//! (`typed_shapes::ops`), its body the kernels it encodes. A value an op defers (a GEMM, a
//! residual sum) is encoded by the op that reads it — fused, where the reader's kernel takes it.

use super::{Act, BlockTable, Dim, KvLayer, LazyGemm, Model, Rotary, Run, Span, Tokens, W1, W2};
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
    /// Encode what `addr`'s value waits on: its deferred GEMM, or its deferred residual sum.
    fn need(&self, addr: u64) {
        if let Some(g) = self.take_lazy(addr) {
            self.encode_gemm(g);
        }
    }

    pub(super) fn encode_gemm(&self, g: LazyGemm) {
        assert!(
            !g.silu,
            "a GEMM read through `silu` is a gated MLP's, fused by its product"
        );
        self.need(g.x.start);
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
            binds: &[(0, g.out.start), (1, g.x.start), (2, g.w)],
            reads: &[g.x],
            writes: &[g.out],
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
    tr.launch(super::Launch {
        library: "embed",
        function: "embed_bf16_specialized",
        constants: &[C::uint(0, T::N), C::uint(1, D::N)],
        threadgroups: (T::N.div_ceil(256), 1, 1),
        threads: (256, 1, 1),
        binds: &[(0, out.addr), (1, table.addr), (2, ids.addr)],
        reads: &[Span::new(ids.addr, T::N as u64 * 4)],
        writes: &[out.span()],
    });
    tr.embedded.set(out.addr);
    out
}

/// RMS-normalize each row of `x` by gain `w` — and, when `x` is a residual sum not yet taken,
/// take it in the same pass: the sum stored in place, the normed row beside it. A sum onto the
/// embedded rows runs as its own fused add-norm, the normed row over the addend: a row program
/// never reads them (main's fold: `tape_folding`'s `row_programs`).
pub fn rmsnorm<M: Model, T: Dim, D: Dim>(tr: &Run<'_, M>, x: Act<T, D>, w: W1<D>) -> Act<T, D> {
    match tr.take_pending(x.addr) {
        None => {
            let out = tr.act::<T, D>();
            tr.need(x.addr);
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
                binds: &[(0, out.addr), (1, x.addr), (2, w.addr)],
                reads: &[x.span()],
                writes: &[out.span()],
            });
            out
        }
        Some(delta) if x.addr == tr.embedded.get() => {
            tr.need(delta);
            tr.need(x.addr);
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
                binds: &[(0, x.addr), (1, delta), (2, w.addr)],
                reads: &[x.span(), Act::<T, D>::at(delta).span()],
                writes: &[x.span(), Act::<T, D>::at(delta).span()],
            });
            Act::at(delta)
        }
        Some(delta) => {
            let out = tr.act::<T, D>();
            tr.need(delta);
            tr.need(x.addr);
            // The row program: r2 = in0 + in1, r3 = norm(r2) · gain 0; the sum to out0, the
            // normed row to out1.
            const LOAD_0: u32 = 0;
            const LOAD_1: u32 = 0x110;
            const ADD: u32 = 0x1021;
            const NORM: u32 = 0x232;
            const STORE_SUM: u32 = 0x205;
            const STORE_NORMED: u32 = 0x315;
            let delta = Act::<T, D>::at(delta);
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
                    (0, delta.addr),
                    (1, x.addr),
                    (4, x.addr),
                    (5, out.addr),
                    (7, w.addr),
                ],
                reads: &[delta.span(), x.span()],
                writes: &[x.span(), out.span()],
            });
            out
        }
    }
}

/// `x · w`: deferred, so its reader may fuse it.
pub fn gemm<M, T: Dim, K: Dim, N: Dim>(tr: &Run<'_, M>, x: Act<T, K>, w: W2<K, N>) -> Act<T, N> {
    let out = tr.act::<T, N>();
    tr.defer_gemm(LazyGemm {
        x: x.span(),
        w: w.addr,
        out: out.span(),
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
        tr.silu_lazy(x.addr),
        "silu reads a gate projection, fused into its gated MLP's product"
    );
    x
}

/// `a · b`: a gated MLP's `silu(x · gate) · (x · up)`, one kernel over the packed `[gate; up]`
/// rows.
pub fn mul<M, T: Dim, D: Dim>(tr: &Run<'_, M>, a: Act<T, D>, b: Act<T, D>) -> Act<T, D> {
    let gate = tr
        .take_lazy(a.addr)
        .expect("the product of a gated MLP reads its gate GEMM");
    let up = tr
        .take_lazy(b.addr)
        .expect("the product of a gated MLP reads its up GEMM");
    let packed = gate.w + gate.dims.n as u64 * gate.dims.k as u64 * 2;
    assert!(
        gate.silu && !up.silu && gate.x == up.x && up.w == packed,
        "a gated MLP's gate and up read one row through `[gate; up]` packed weights"
    );
    tr.need(gate.x.start);
    let out = tr.act::<T, D>();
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
        binds: &[(0, out.addr), (1, gate.x.start), (2, gate.w)],
        reads: &[gate.x],
        writes: &[out.span()],
    });
    out
}

/// `a + b`: deferred into `b`, the residual, for the norm that reads the sum.
pub fn add<M, T: Dim, D: Dim>(tr: &Run<'_, M>, a: Act<T, D>, b: Act<T, D>) -> Act<T, D> {
    tr.defer_add(b.addr, a.addr);
    b
}

/// The rotary positions and KV cache an attention appends `k` and `v` to, its query rotated
/// with them — on a decode step, one kernel with the attention ([`attention`]).
pub struct Folded<T, D> {
    act: Act<T, D>,
    positions: Tokens<T>,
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
    for a in [q.act.addr, k.act.addr, v.act.addr] {
        tr.need(a);
    }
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
            (1, q.act.addr),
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
            (17, k.act.addr),
            (18, v.act.addr),
            (19, positions.start),
            (21, rope),
        ],
        reads: &[
            q.act.span(),
            k.act.span(),
            v.act.span(),
            seq_used,
            table,
            slots,
            positions,
            codes_k,
            codes_v,
            scales_k,
            scales_v,
        ],
        writes: &[
            partials, cache_k, cache_v, codes_k, codes_v, scales_k, scales_v,
        ],
    });
    let out = tr.act::<T, super::Mul<Vd, H>>();
    tr.launch(super::Launch {
        library: "attention",
        function: "attention_via_cache_v2_combine_bf16_specialized",
        constants: &base,
        threadgroups: (T::N, nq, 1),
        threads: (32 * shape.combine_groups(), 1, 1),
        binds: &[(0, out.addr), (16, partials.start)],
        reads: &[partials],
        writes: &[out.span()],
    });
    out
}

/// Capture `x` for a drafter: a model with no drafter captures no layer.
pub fn capture_hidden<M, T: Dim, D: Dim>(_tr: &Run<'_, M>, x: Act<T, D>) -> Act<T, D> {
    x
}
