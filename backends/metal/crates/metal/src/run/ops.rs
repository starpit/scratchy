// SPDX-License-Identifier: Apache-2.0
//! The ops a carrier's body calls, on Metal: each the shape law the shape check states
//! (`typed_shapes::ops`), its body the kernels it encodes. A value an op defers (a GEMM, a norm, a
//! residual sum) is encoded when a reader needs it — fused, where the reader's kernel takes it;
//! what a reader needs together is encoded in waves, each every kernel whose input is written.

use std::rc::Rc;

use super::{
    Act, BlockTable, Dim, KvLayer, Lazy, LazyKind, Model, Place, Rotary, Run, Span, Tokens, W1, W2,
};
use crate::interpreter::metal::pipelines::{gemm_body, gemm_pipeline};
use crate::interpreter::metal::worker::{gate_matches, pipeline_is_gemv};
use crate::kv_int8::Int8DecodeShape;
use crate::op_abi::METAL_VERIFY_ROWS;
use crate::specialized_pipeline_cache::ConstantValue as C;
use crate::steel_paged::NaxTile;
use crate::tape::continuation_witness::{KvAxis, KvGeometry};
use crate::tape::ids::{self, BucketM, LayerId};
use crate::tape::kernel_constants::{
    AttentionPrefillPagedConstants, FusedGateUpSiluMulPrefillConstants, KvInt8Constants,
    KvStageConstants, RopeAppendConstants, SampleRowsConstants,
};
use crate::tape::lowered::{
    GemmDims, MScaleAxis, MScaling, RuntimeBindingKind as Rt, RuntimeGate, SetAxis,
};
use crate::tape::lowering::{
    MLP_DECODE_BLOCK_M, MLP_STEEL_THREADS, MLP_STEEL_TILE, fused_add_rmsnorm_kernel_static_name,
    kv_stage_threads_per_threadgroup, rmsnorm_kernel_static_name, rope_lanes, rope_on_read_params,
    row_program_kernel_static_name,
};
use crate::tape::quantized::QMV_MATVEC_BAND_ROWS;
use scratchy_ir::model_facts::AttnClass;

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

/// A norm's constants: rows, width, epsilon, gain offset, threads.
fn norm_constants(rows: u32, width: u32, eps: f32, offset: f32) -> [C; 5] {
    [
        C::uint(0, rows),
        C::uint(1, width),
        C::float(2, eps),
        C::float(3, offset),
        C::uint(4, norm_threads(width)),
    ]
}

impl<M> Run<'_, M> {
    /// A grid's `axis` scaled to the step's live rows, of its bucket's.
    fn live(&self, axis: MScaleAxis) -> Option<MScaling> {
        Some(MScaling {
            axis,
            bucket_m: BucketM(self.step.rows),
            set_axis: None,
        })
    }

    /// `p`'s value, written: what it waits on encoded. Its span.
    fn need(&self, p: &Rc<Place>) -> Span {
        self.need_all(&[p]);
        p.span()
    }

    /// Every value of `ps` written: the deferred kernels they wait on, through one another, encoded
    /// in waves — each wave every such kernel whose input no deferred kernel writes, in the order
    /// they were deferred.
    fn need_all(&self, ps: &[&Rc<Place>]) {
        loop {
            let wave = {
                let mut lazy = self.lazy.borrow_mut();
                let mut wanted = vec![false; lazy.len()];
                let mut stack: Vec<Rc<Place>> = ps.iter().map(|&p| p.clone()).collect();
                while let Some(p) = stack.pop() {
                    if let Some(i) = lazy.iter().position(|k| Rc::ptr_eq(&k.out, &p))
                        && !wanted[i]
                    {
                        wanted[i] = true;
                        stack.push(lazy[i].x.clone());
                    }
                }
                let ready: Vec<bool> = (0..lazy.len())
                    .map(|i| wanted[i] && !lazy.iter().any(|k| Rc::ptr_eq(&k.out, &lazy[i].x)))
                    .collect();
                if !ready.contains(&true) {
                    return;
                }
                let (wave, rest): (Vec<_>, Vec<_>) = (std::mem::take(&mut *lazy).into_iter())
                    .zip(ready)
                    .partition(|(_, r)| *r);
                *lazy = rest.into_iter().map(|(k, _)| k).collect();
                wave
            };
            for (k, _) in wave {
                self.encode(k);
            }
        }
    }

    /// Before `p` is written over: every deferred kernel reading it encoded.
    fn flush_readers(&self, p: &Rc<Place>) {
        let readers: Vec<Rc<Place>> = (self.lazy.borrow().iter())
            .filter(|k| Rc::ptr_eq(&k.x, p))
            .map(|k| k.out.clone())
            .collect();
        self.need_all(&readers.iter().collect::<Vec<_>>());
    }

    /// `p`'s span, placed: what the op writing it binds.
    fn write(&self, p: &Place) -> Span {
        self.place(p);
        p.span()
    }

    /// Encode deferred kernel `k`, its input written.
    pub(super) fn encode(&self, k: Lazy) {
        let x = self.need(&k.x);
        let out = self.write(&k.out);
        match k.kind {
            LazyKind::Gemm {
                w,
                dims,
                dtype,
                silu,
            } => {
                assert!(
                    !silu,
                    "a GEMM read through `silu` is a gated MLP's, fused by its product"
                );
                let body = gemm_body(dims.m, dims.n, dims.k, self.has_nax());
                let (key, shape) = gemm_pipeline(dtype, dims, body)
                    .unwrap_or_else(|e| panic!("gemm pipeline: {e}"));
                // A GEMV's chunks of rows are its grid's height: scaled to the step's live rows.
                let gemv = shape.threadgroups.1 > 1 && pipeline_is_gemv(&shape, dims);
                self.launch(super::Launch {
                    library: key.library_name,
                    function: key.kernel_name,
                    constants: &key.constants,
                    threadgroups: shape.threadgroups,
                    threads: shape.threads_per_threadgroup,
                    binds: &[(0, out.start), (1, x.start), (2, w)],
                    reads: &[x],
                    writes: &[out],
                    scaling: self.live(MScaleAxis::Y).filter(|_| gemv),
                });
            }
            LazyKind::Norm {
                w,
                rows,
                width,
                function,
                eps,
                offset,
            } => self.launch(super::Launch {
                library: "rmsnorm",
                function,
                constants: &norm_constants(rows, width, eps, offset),
                threadgroups: (rows, 1, 1),
                threads: (norm_threads(width), 1, 1),
                binds: &[(0, out.start), (1, x.start), (2, w)],
                reads: &[x],
                writes: &[out],
                scaling: self.live(MScaleAxis::X),
            }),
        }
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
        scaling: tr.live(MScaleAxis::X),
    });
    tr.embedded.set(o.start);
    out
}

/// RMS-normalize each row of `x` by gain `w`: deferred, so a reader needing it with others encodes
/// it in their wave — and, when `x` is a residual sum not yet taken, the sum taken in the same
/// pass: stored in place, the normed row beside it. A sum onto the embedded rows, or of a bucket
/// past the matvec band's rows, runs as its own fused add-norm, the normed row over the addend: a
/// row program never reads the embedded rows (main's fold: `tape_folding`'s `row_programs`), and
/// ends only a matvec band's rows (`canonical`'s `matvec_ends`).
pub fn rmsnorm<M: Model, T: Dim, D: Dim>(tr: &Run<'_, M>, x: Act<T, D>, w: W1<D>) -> Act<T, D> {
    let f = M::FACTS;
    let (eps, offset) = (f.eps().get(), f.norm_offset().get());
    let Some(delta) = tr.take_pending(&x) else {
        let out = tr.act::<T, D>();
        tr.defer(Lazy {
            x: x.place,
            out: out.place.clone(),
            kind: LazyKind::Norm {
                w: w.addr,
                rows: T::N,
                width: D::N,
                function: rmsnorm_kernel_static_name(&f, f.scale_dtype()),
                eps,
                offset,
            },
        });
        return out;
    };
    tr.need_all(&[&delta.place, &x.place]);
    tr.flush_readers(&x.place);
    let (d, xs) = (delta.place.span(), x.place.span());
    if T::N > QMV_MATVEC_BAND_ROWS || xs.start == tr.embedded.get() {
        tr.flush_readers(&delta.place);
        tr.launch(super::Launch {
            library: "fused_add_rmsnorm",
            function: fused_add_rmsnorm_kernel_static_name(&f, f.scale_dtype()),
            constants: &norm_constants(T::N, D::N, eps, offset),
            threadgroups: (T::N, 1, 1),
            threads: (norm_threads(D::N), 1, 1),
            binds: &[(0, xs.start), (1, d.start), (2, w.addr)],
            reads: &[xs, d],
            writes: &[xs, d],
            scaling: tr.live(MScaleAxis::X),
        });
        return delta;
    }
    let out = tr.act::<T, D>();
    let o = tr.write(&out.place);
    // The row program: r2 = in0 + in1, r3 = norm(r2) · (gain 0 + offset); the sum to out0, the
    // normed row to out1.
    const LOAD_0: u32 = 0;
    const LOAD_1: u32 = 0x110;
    const ADD: u32 = 0x1021;
    const NORM: u32 = 0x232;
    const STORE_SUM: u32 = 0x205;
    const STORE_NORMED: u32 = 0x315;
    tr.launch(super::Launch {
        library: "row_program",
        function: row_program_kernel_static_name(&f, f.scale_dtype()),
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
            C::float(13, eps),
            C::float(14, offset),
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
            (1, xs.start),
            (4, xs.start),
            (5, o.start),
            (7, w.addr),
        ],
        reads: &[d, xs],
        writes: &[xs, o],
        scaling: tr.live(MScaleAxis::X),
    });
    out
}

/// `x · w`: deferred, so its reader may fuse it.
pub fn gemm<M: Model, T: Dim, K: Dim, N: Dim>(
    tr: &Run<'_, M>,
    x: Act<T, K>,
    w: W2<K, N>,
) -> Act<T, N> {
    let out = tr.act::<T, N>();
    tr.defer(Lazy {
        x: x.place,
        out: out.place.clone(),
        kind: LazyKind::Gemm {
            w: w.addr,
            dims: GemmDims {
                m: T::N,
                n: N::N,
                k: K::N,
            },
            dtype: M::FACTS.act_dtype(),
            silu: false,
        },
    });
    out
}

/// `[T, Hd · H]` as `[H · T, Hd]`: each head a row of its own, the same bytes.
pub fn split_heads<M, T: Dim, Hd: Dim, H: Dim>(
    _tr: &Run<'_, M>,
    x: Act<T, super::Mul<Hd, H>>,
) -> Act<super::Mul<H, T>, Hd> {
    Act::of(x.place)
}

/// `[H · T, Hd]` as `[T, Hd · H]`: [`split_heads`]' inverse.
pub fn merge_heads<M, T: Dim, Hd: Dim, H: Dim>(
    _tr: &Run<'_, M>,
    x: Act<super::Mul<H, T>, Hd>,
) -> Act<T, super::Mul<Hd, H>> {
    Act::of(x.place)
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
/// rows — a GEMV at one row, a 32×32-tiled GEMM at more.
pub fn mul<M, T: Dim, D: Dim>(tr: &Run<'_, M>, a: Act<T, D>, b: Act<T, D>) -> Act<T, D> {
    let (gate, up) = (tr.take_lazy(&a.place), tr.take_lazy(&b.place));
    let (
        Some(Lazy {
            x,
            kind:
                LazyKind::Gemm {
                    w: gate_w,
                    dims,
                    silu: true,
                    ..
                },
            ..
        }),
        Some(Lazy {
            x: up_x,
            kind:
                LazyKind::Gemm {
                    w: up_w,
                    silu: false,
                    ..
                },
            ..
        }),
    ) = (gate, up)
    else {
        panic!("a gated MLP's product reads its gate GEMM through `silu` and its up GEMM");
    };
    let packed = gate_w + dims.n as u64 * dims.k as u64 * 2;
    assert!(
        Rc::ptr_eq(&x, &up_x) && up_w == packed,
        "a gated MLP's gate and up read one row through `[gate; up]` packed weights"
    );
    let x = tr.need(&x);
    let out = tr.act::<T, D>();
    let o = tr.write(&out.place);
    let binds = [(0, o.start), (1, x.start), (2, gate_w)];
    if T::N == 1 {
        tr.launch(super::Launch {
            library: "fused_gate_up_silu_mul",
            function: "fused_gate_up_silu_mul_decode_bf16_specialized",
            constants: &[
                C::uint(3, T::N),
                C::uint(4, D::N),
                C::uint(5, dims.k),
                C::boolean(9, false),
            ],
            threadgroups: (D::N.div_ceil(MLP_DECODE_BLOCK_M), 1, 1),
            threads: (256, 1, 1),
            binds: &binds,
            reads: &[x],
            writes: &[o],
            scaling: None,
        });
        return out;
    }
    let constants: Vec<C> = FusedGateUpSiluMulPrefillConstants {
        bucket_m: BucketM(T::N),
        intermediate_size: ids::IntermediateSize(D::N),
        q_size: ids::QSize(dims.k),
        is_gelu: false,
    }
    .into();
    tr.launch(super::Launch {
        library: "fused_gate_up_silu_mul",
        function: "fused_gate_up_silu_mul_gemm_steel_bf16_specialized",
        constants: &constants,
        threadgroups: (
            D::N.div_ceil(MLP_STEEL_TILE),
            T::N.div_ceil(MLP_STEEL_TILE),
            1,
        ),
        threads: (MLP_STEEL_THREADS, 1, 1),
        binds: &binds,
        reads: &[x],
        writes: &[o],
        scaling: tr.live(MScaleAxis::Y),
    });
    out
}

/// `a + b`: deferred into `b`, the residual, for the norm that reads the sum.
pub fn add<M, T: Dim, D: Dim>(tr: &Run<'_, M>, a: Act<T, D>, b: Act<T, D>) -> Act<T, D> {
    tr.defer_add(&b, a);
    b
}

/// The rotary positions and KV cache an attention appends `k` and `v` to, its query rotated
/// with them: encoded by the attention reading them ([`attention`]) — on a one-row step, in the
/// attention's own kernel.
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

/// What every attention kernel of a layer binds of the step: its runtime buffers.
struct LayerBufs {
    seq_used: Span,
    cu_seqlens: Span,
    table: Span,
    cache_k: Span,
    cache_v: Span,
    codes_k: Span,
    codes_v: Span,
    scales_k: Span,
    scales_v: Span,
    slots: Span,
}
impl LayerBufs {
    fn of<M>(tr: &Run<'_, M>, layer: LayerId) -> Self {
        let rt = |kind| tr.runtime(kind);
        Self {
            seq_used: rt(Rt::SeqUsedK),
            cu_seqlens: rt(Rt::CuSeqlensQ),
            table: rt(Rt::BlockTable { layer }),
            cache_k: rt(Rt::KvCacheK { layer }),
            cache_v: rt(Rt::KvCacheV { layer }),
            codes_k: rt(Rt::KvCodesK { layer }),
            codes_v: rt(Rt::KvCodesV { layer }),
            scales_k: rt(Rt::KvScalesK { layer }),
            scales_v: rt(Rt::KvScalesV { layer }),
            slots: rt(Rt::SlotMapping { layer }),
        }
    }
}

/// `v`, each `KvCap` constant the step's tape variant's rung.
fn resolved<M>(tr: &Run<'_, M>, v: Vec<C>) -> Vec<C> {
    v.into_iter().map(|c| c.resolve(tr.step.variant)).collect()
}

/// Causal attention of `q` over layer `kv`'s cache with `k`, `v` appended. On a step of decode
/// rows — one row, a verify-sized bucket's, or a decode step's — the int8 store's split decode,
/// then the combine of its splits: at one row its writer threadgroup rotates and appends the
/// step's key and value; at more, the writer runs first. Off them, the layer's cached keys and
/// values are staged into the dense cache and the NAX paged attention reads them: one sequence's
/// keys roped once into the scratch, or several sequences' each through its own block-table row
/// (re-roping their unrotated blocks in the sdpa kernel, when any has some).
pub fn attention<M: Model, T: Dim, Hd: Dim, Vd: Dim, H: Dim, Kv: Dim>(
    tr: &Run<'_, M>,
    q: Folded<T, super::Mul<Hd, H>>,
    k: Folded<T, super::Mul<Hd, Kv>>,
    v: Folded<T, super::Mul<Vd, Kv>>,
    kv: KvLayer,
    _block_table: BlockTable,
) -> Act<T, super::Mul<Vd, H>> {
    tr.need_all(&[&q.act.place, &k.act.place, &v.act.place]);
    let (qs, ks, vs) = (q.act.place.span(), k.act.place.span(), v.act.place.span());
    let layer = LayerId(kv.0);
    let b = LayerBufs::of(tr, layer);
    let (hd, nq, nkv) = (Hd::N, H::N, Kv::N);
    let positions = Span::new(q.positions.addr, T::N as u64 * 4);
    let rope = tr.rope();
    let out = tr.act::<T, super::Mul<Vd, H>>();
    let f = M::FACTS;
    let class = (f.attention().expect("an attention model's")).class(AttnClass::Full);
    if T::N > 1 {
        let constants = resolved(
            tr,
            RopeAppendConstants {
                head_dim: ids::HeadDim(hd),
                num_q_heads: ids::NumQHeads(nq),
                num_kv_heads: ids::NumKvHeads(nkv),
                rot: class.rot(),
                block_size: ids::BlockSize(M::PAGE),
                blocks_per_chunk: ids::BlocksPerChunk(crate::BLOCKS_PER_CHUNK),
                pairing: rope_lanes(&f, &class, true).expect("the full class's rope lanes"),
                rope_on_read: matches!(crate::tape::facts::rope_on_read(&f), Ok(true)).then_some(1),
                int8: Some(KvInt8Constants),
                query_only: false,
            }
            .into(),
        );
        tr.launch(super::Launch {
            library: "rope",
            function: "rope_append_bf16_specialized",
            constants: &constants,
            threadgroups: (T::N, nq, 1),
            threads: (hd, 1, 1),
            binds: &[
                (0, qs.start),
                (1, ks.start),
                (2, vs.start),
                (3, rope),
                (4, positions.start),
                (5, b.slots.start),
                (6, b.cache_k.start),
                (7, b.cache_v.start),
                (16, b.codes_k.start),
                (17, b.scales_k.start),
                (18, b.codes_v.start),
                (19, b.scales_v.start),
            ],
            reads: &[qs, ks, vs, positions, b.slots],
            writes: &[
                qs, ks, b.cache_k, b.cache_v, b.codes_k, b.scales_k, b.codes_v, b.scales_v,
            ],
            scaling: tr.live(MScaleAxis::X),
        });
    }
    let s = tr.step.facts;
    if T::N <= METAL_VERIFY_ROWS || s.num_tokens == s.num_seqs {
        decode::<M, T, Hd, H, Kv>(tr, (qs, ks, vs), &b, positions, &out);
        return out;
    }
    prefill::<M, T, Hd, H, Kv>(tr, qs, &b, &out);
    out
}

/// The int8 store's split decode of query `qs` into `out`, then the combine of its splits; at one
/// row, its writer threadgroup rotating `ks` and appending it and `vs` at `positions`.
fn decode<M: Model, T: Dim, Hd: Dim, H: Dim, Kv: Dim>(
    tr: &Run<'_, M>,
    (qs, ks, vs): (Span, Span, Span),
    b: &LayerBufs,
    positions: Span,
    out: &Act<T, impl Dim>,
) {
    let (hd, nq, nkv) = (Hd::N, H::N, Kv::N);
    let cap = tr.step.variant.cap.get();
    let shape = Int8DecodeShape::of(hd, nq / nkv, cap * M::PAGE);
    let mut base = vec![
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
    // Past one row, each row its own query under its sequence's keys up to its own.
    if T::N > 1 {
        base.push(C::uint(22, 1));
    }
    let mut constants = base.clone();
    constants.extend([C::uint(16, shape.heads()), C::uint(24, shape.key_group())]);
    let partials = tr.partials();
    let rope = tr.rope();
    let mut binds = vec![
        (1, qs.start),
        (2, b.seq_used.start),
        (3, b.table.start),
        (4, b.cache_k.start),
        (5, b.cache_v.start),
        (6, rope),
        (7, b.codes_k.start),
        (8, b.codes_v.start),
        (9, b.scales_k.start),
        (10, b.scales_v.start),
        (13, b.slots.start),
        (16, partials.start),
    ];
    let mut reads = vec![
        qs, b.seq_used, b.table, b.slots, b.codes_k, b.codes_v, b.scales_k, b.scales_v,
    ];
    let mut writes = vec![partials];
    // One row: its writer folded in, a threadgroup past the splits.
    let writer = u32::from(T::N == 1);
    if T::N == 1 {
        constants.extend([C::uint(19, hd), C::uint(20, hd / 2)]);
        binds.extend([(17, ks.start), (18, vs.start), (19, positions.start), (21, rope)]);
        reads.extend([ks, vs, positions]);
        writes.extend([
            b.cache_k, b.cache_v, b.codes_k, b.codes_v, b.scales_k, b.scales_v,
        ]);
    } else {
        binds.push((23, b.cu_seqlens.start));
        reads.extend([b.cu_seqlens, b.cache_k, b.cache_v]);
    }
    tr.launch(super::Launch {
        library: "attention",
        function: "attention_decode_gqa_int8_bf16_specialized",
        constants: &constants,
        threadgroups: (T::N, nq / shape.heads(), shape.splits() + writer),
        threads: (hd, 1, 1),
        binds: &binds,
        reads: &reads,
        writes: &writes,
        scaling: tr.live(MScaleAxis::X),
    });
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
        scaling: tr.live(MScaleAxis::X),
    });
}

/// The NAX paged prefill attention of query `qs` into `out` over the layer's cache, its int8 keys
/// and values staged first into the dense cache.
fn prefill<M: Model, T: Dim, Hd: Dim, H: Dim, Kv: Dim>(
    tr: &Run<'_, M>,
    qs: Span,
    b: &LayerBufs,
    out: &Act<T, impl Dim>,
) {
    let (hd, nq, nkv, page) = (Hd::N, H::N, Kv::N, M::PAGE);
    let s = tr.step;
    let blocks = match s.live_blocks {
        0 => None,
        n => Some(n),
    };
    let stage = resolved(
        tr,
        KvStageConstants {
            head_dim: ids::HeadDim(hd),
            num_kv_heads: ids::NumKvHeads(nkv),
            block_size: ids::BlockSize(page),
            blocks_per_chunk: ids::BlocksPerChunk(crate::BLOCKS_PER_CHUNK),
            window: ids::AttnWindow(0),
        }
        .into(),
    );
    for (cache, codes, scales) in [
        (b.cache_k, b.codes_k, b.scales_k),
        (b.cache_v, b.codes_v, b.scales_v),
    ] {
        tr.launch(super::Launch {
            library: "attention",
            function: "kv_stage_bf16",
            constants: &stage,
            threadgroups: (blocks.unwrap_or(s.max_blocks), nkv, s.facts.num_seqs.max(1)),
            threads: (kv_stage_threads_per_threadgroup(page), 1, 1),
            binds: &[
                (0, cache.start),
                (1, b.table.start),
                (2, b.seq_used.start),
                (3, b.cu_seqlens.start),
                (4, b.slots.start),
                (5, codes.start),
                (6, scales.start),
            ],
            reads: &[b.table, b.seq_used, b.cu_seqlens, b.slots, codes, scales],
            writes: &[cache],
            scaling: None,
        });
    }
    let f = M::FACTS;
    let read = rope_on_read_params(&f, true).expect("the full class's rope on read");
    let constants = AttentionPrefillPagedConstants {
        geom: KvGeometry::resolve(KvAxis::FullSeqUsed),
        head_dim: ids::HeadDim(hd),
        num_q_heads: ids::NumQHeads(nq),
        num_kv_heads: ids::NumKvHeads(nkv),
        attn_scale: ids::AttnScale(M::SCALE),
        block_size: ids::BlockSize(page),
        blocks_per_chunk: ids::BlocksPerChunk(crate::BLOCKS_PER_CHUNK),
        window: ids::AttnWindow(0),
        debug_mode: Some(ids::AttnDebugMode(0)),
        rot: read.map(|(rot, _)| rot),
        pairing: read.map(|(_, pairing)| pairing),
        rope_on_read: read.map(|_| 1),
        k_scratch: None,
        self_only: None,
        sinks: None,
        dense: None,
    };
    let nax = NaxTile::of(hd, page).expect("a NAX paged attention tile for the class");
    let with_tile = |c: AttentionPrefillPagedConstants| {
        let mut v: Vec<C> = c.into();
        v.extend(nax.constants());
        resolved(tr, v)
    };
    let span_ids = tr.runtime(Rt::SpanIds);
    let rope = tr.rope();
    let o = tr.write(&out.place);
    let mut binds = vec![
        (0, o.start),
        (1, qs.start),
        (2, b.cu_seqlens.start),
        (3, b.seq_used.start),
        (4, b.table.start),
        (5, b.cache_k.start),
        (6, b.cache_v.start),
    ];
    let mut reads = vec![qs, b.cu_seqlens, b.seq_used, b.table, b.cache_k, b.cache_v];
    let nax_grid = (T::N.div_ceil(nax.bq()), nq, 1);
    let nax_scaling = Some(MScaling {
        axis: MScaleAxis::X,
        bucket_m: BucketM(tr.step.rows),
        set_axis: Some(SetAxis::Seqs(MScaleAxis::Z)),
    });
    if s.facts.num_seqs == 1 {
        // One sequence: its keys roped once into the scratch, which the attention reads.
        let roped = tr.roped_k();
        let rot_half = read.map_or(0, |(rot, _)| rot.width().get() / 2).max(1);
        tr.launch(super::Launch {
            library: "attention_steel_nax_paged",
            function: NaxTile::rope_once_symbol("bf16"),
            constants: &resolved(tr, constants.into()),
            threadgroups: (
                (nkv * page * rot_half).div_ceil(64),
                blocks.unwrap_or(T::N.div_ceil(page)),
                1,
            ),
            threads: (64, 1, 1),
            binds: &[
                (0, roped.start),
                (1, b.table.start),
                (2, b.cache_k.start),
                (3, b.seq_used.start),
                (4, rope),
            ],
            reads: &[b.table, b.cache_k, b.seq_used],
            writes: &[roped],
            scaling: None,
        });
        binds.extend([(7, roped.start), (8, span_ids.start)]);
        reads.extend([roped, span_ids]);
        tr.launch(super::Launch {
            library: "attention_steel_nax_paged",
            function: nax.symbol("bf16"),
            constants: &with_tile(constants),
            threadgroups: nax_grid,
            threads: (nax.threads(), 1, 1),
            binds: &binds,
            reads: &reads,
            writes: &[o],
            scaling: nax_scaling,
        });
    } else if !s.facts.unrotated_blocks {
        // Several sequences, every key rotated as written: each through its own block-table row.
        let plain = AttentionPrefillPagedConstants {
            rope_on_read: None,
            ..constants
        };
        tr.launch(super::Launch {
            library: "attention_steel_nax_paged",
            function: nax.symbol("bf16"),
            constants: &with_tile(plain),
            threadgroups: nax_grid,
            threads: (nax.threads(), 1, 1),
            binds: &binds,
            reads: &reads,
            writes: &[o],
            scaling: nax_scaling,
        });
    } else {
        // Several sequences, some with unrotated (span) blocks: re-roped as the kernel reads them.
        use crate::tape::kernel_identity::{AttentionSdpaPagedBf16 as Sdpa, MetalKernel as _};
        let reroping = AttentionPrefillPagedConstants {
            debug_mode: None,
            ..constants
        };
        binds.extend([(7, rope), (8, span_ids.start)]);
        reads.push(span_ids);
        tr.launch(super::Launch {
            library: Sdpa::LIBRARY,
            function: Sdpa::FUNCTION,
            constants: &resolved(tr, reroping.into()),
            threadgroups: (nq, T::N, 1),
            threads: (1024, 1, 1),
            binds: &binds,
            reads: &reads,
            writes: &[o],
            scaling: tr.live(MScaleAxis::Y),
        });
    }
}

/// The step's sampled rows of the logits at `at` gathered to their front, in place — unless it
/// samples every row.
pub(super) fn gather_sampled_rows<M, T: Dim, D: Dim>(tr: &Run<'_, M>, at: u64) {
    if !gate_matches(Some(RuntimeGate::UnlessEveryRowSampled), tr.step.facts) {
        return;
    }
    let constants: Vec<C> = SampleRowsConstants {
        row_stride: ids::RowStride(D::N),
    }
    .into();
    let logits = Span::new(at, Act::<T, D>::BYTES);
    let (rows, count) = (
        tr.runtime(Rt::SampleIndices),
        tr.runtime(Rt::NumSampleRowsU32),
    );
    tr.launch(super::Launch {
        library: "sample_rows",
        function: "gather_sampled_rows_bf16_specialized",
        constants: &constants,
        threadgroups: (D::N.div_ceil(256), 1, 1),
        threads: (256, 1, 1),
        binds: &[(0, at), (1, rows.start), (2, count.start)],
        reads: &[logits, rows, count],
        writes: &[logits],
        scaling: None,
    });
}

/// Capture `x` for a drafter: a model with no drafter captures no layer.
pub fn capture_hidden<M, T: Dim, D: Dim>(_tr: &Run<'_, M>, x: Act<T, D>) -> Act<T, D> {
    x
}
