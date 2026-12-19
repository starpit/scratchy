// SPDX-License-Identifier: Apache-2.0
//! The ops a carrier's body calls, on Metal: each the shape law the shape check states
//! (`typed_shapes::ops`), its body the kernels it encodes. A value an op defers (a GEMM, a norm, a
//! residual sum) is encoded when a reader needs it — fused, where the reader's kernel takes it;
//! what a reader needs together is encoded in waves, each every kernel whose input is written.

use std::rc::Rc;

use super::kernels::{self, Out};
use super::{
    Act, BlockTable, Dim, KvLayer, Lazy, LazyKind, Model, Place, Rotary, Run, Span, Tokens, W1, W2,
};
use crate::interpreter::metal::worker::gate_matches;
use crate::kv_int8::Int8DecodeShape;
use crate::op_abi::METAL_VERIFY_ROWS;
use crate::steel_paged::NaxTile;
use crate::tape::facts;
use crate::tape::ids::LayerId;
use crate::tape::kernel_constants::RopeLanes;
use crate::tape::lowered::{RuntimeBindingKind as Rt, RuntimeGate};
use crate::tape::lowering::rope_lanes;
use scratchy_ir::model_facts::AttnClass;

impl<M> Run<'_, M> {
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

    /// Whether `p` holds the step's embedded rows: placed over them, nothing written there since.
    fn is_embedded(&self, p: &Place) -> bool {
        let addr = p.addr.get();
        addr != 0 && addr == self.embedded.get()
    }

    /// `p`'s span, placed: what the op writing it binds.
    fn write(&self, p: &Place) -> Span {
        self.place(p);
        p.span()
    }

    /// Encode deferred kernel `k`, its input written.
    pub(super) fn encode(&self, k: Lazy) {
        let x = self.need(&k.x);
        let mut fresh = || self.write(&k.out);
        match k.kind {
            LazyKind::Gemm { w, facts, silu } => {
                assert!(
                    !silu,
                    "a GEMM read through `silu` is a gated MLP's, fused by its product"
                );
                kernels::gemm(self, &facts, [x, Span::at(w)], &mut fresh);
            }
            LazyKind::Norm { w, facts } => {
                kernels::rmsnorm(self, &facts, [x, Span::at(w)], &mut fresh);
            }
        }
    }
}

/// `table[ids]`: each row's embedding.
pub fn embed<M: Model, T: Dim, V: Dim, D: Dim>(
    tr: &Run<'_, M>,
    ids: Tokens<T>,
    table: W2<V, D>,
) -> Act<T, D> {
    let out = tr.act::<T, D>();
    let facts = kernels::EmbedFacts {
        act: M::FACTS.act_dtype().into(),
        rows: T::N,
        width: D::N,
    };
    let ids = Span::new(ids.addr, T::N as u64 * 4);
    let [o] = kernels::embed(tr, &facts, [ids, Span::at(table.addr)], &mut || tr.write(&out.place));
    let Out::Fresh(o) = o else {
        unreachable!("an embedding lands in a fresh value")
    };
    tr.embedded.set(o.start);
    out
}

/// RMS-normalize each row of `x` by gain `w`: deferred, so a reader needing it with others encodes
/// it in their wave — and, when `x` is a residual sum not yet taken, the sum taken in the same
/// pass (`rmsnorm(add(_, _), _)`): stored over `x`, the normed row wherever its kernel lands it.
pub fn rmsnorm<M: Model, T: Dim, D: Dim>(tr: &Run<'_, M>, x: Act<T, D>, w: W1<D>) -> Act<T, D> {
    let f = M::FACTS;
    let (act, gain) = (f.act_dtype().into(), f.scale_dtype().into());
    let (eps, offset) = (f.eps().get(), f.norm_offset().get());
    let (rows, width) = (T::N, D::N);
    let Some(delta) = tr.take_pending(&x) else {
        let embedded = tr.is_embedded(&x.place);
        let out = tr.act::<T, D>();
        tr.defer(Lazy {
            x: x.place,
            out: out.place.clone(),
            kind: LazyKind::Norm {
                w: w.addr,
                facts: kernels::RmsnormFacts {
                    act,
                    gain,
                    eps,
                    offset,
                    rows,
                    width,
                    embedded,
                },
            },
        });
        return out;
    };
    tr.need_all(&[&delta.place, &x.place]);
    tr.flush_readers(&x.place);
    tr.flush_readers(&delta.place);
    let (d, xs) = (delta.place.span(), x.place.span());
    let facts = kernels::RmsnormFacts {
        act,
        gain,
        eps,
        offset,
        rows,
        width,
        embedded: tr.is_embedded(&x.place),
    };
    let mut fresh = None;
    let [sum, normed] = kernels::rmsnorm_add(tr, &facts, [xs, d, Span::at(w.addr)], &mut || {
        let out = tr.act::<T, D>();
        let o = tr.write(&out.place);
        fresh = Some(out);
        o
    });
    assert_eq!(sum, Out::Over(0), "the sum lands over the residual it adds into");
    match normed {
        Out::Over(1) => delta,
        Out::Fresh(_) => fresh.expect("a fresh value placed"),
        o => panic!("a normed row landing at {o:?}"),
    }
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
            facts: kernels::GemmFacts {
                act: M::FACTS.act_dtype().into(),
                rows: T::N,
                n: N::N,
                k: K::N,
                nax: tr.has_nax(),
            },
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
pub fn mul<M: Model, T: Dim, D: Dim>(tr: &Run<'_, M>, a: Act<T, D>, b: Act<T, D>) -> Act<T, D> {
    let (gate, up) = (tr.take_lazy(&a.place), tr.take_lazy(&b.place));
    let (
        Some(Lazy {
            x,
            kind:
                LazyKind::Gemm {
                    w: gate_w,
                    facts: dims,
                    silu: true,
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
    assert!(
        Rc::ptr_eq(&x, &up_x),
        "a gated MLP's gate and up read one row"
    );
    let x = tr.need(&x);
    let out = tr.act::<T, D>();
    let facts = kernels::MulFacts {
        act: M::FACTS.act_dtype().into(),
        rows: T::N,
        n: D::N,
        k: dims.k,
        packed: up_w == gate_w + dims.n as u64 * dims.k as u64 * 2,
    };
    let ins = [x, Span::at(gate_w), Span::at(up_w)];
    kernels::mul_silu_gemm_gemm(tr, &facts, ins, &mut || tr.write(&out.place))
        .expect("a gated MLP's kernels read its `[gate; up]` packed weights");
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

/// Causal attention of `q` over layer `kv`'s cache with `k`, `v` appended — the rope and the
/// append fused into the attention's kernels where one claims them, else run first.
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
    let positions = Span::new(q.positions.addr, T::N as u64 * 4);
    let layer = LayerId(kv.0);
    let rt = |kind| tr.runtime(kind);
    let f = M::FACTS;
    let class = (f.attention().expect("an attention model's")).class(AttnClass::Full);
    let (rot, rope_on_read) = (class.rot(), matches!(facts::rope_on_read(&f), Ok(true)));
    let (pair_off, pair_step) = match rope_lanes(&f, &class, true).expect("the full class's rope lanes") {
        RopeLanes::Halves(off) => (off.get(), 1),
        RopeLanes::Adjacent => (1, 2),
    };
    let (hd, nq, nkv, page) = (Hd::N, H::N, Kv::N, M::PAGE);
    let s = tr.step;
    let cap = s.variant.cap.get();
    let shape = Int8DecodeShape::of(hd, nq / nkv, cap * page);
    let tile = NaxTile::of(hd, page);
    let live = |or: u32| match s.live_blocks {
        0 => or,
        n => n,
    };
    let rope = kernels::RopeAppendFacts {
        act: f.act_dtype().into(),
        rows: T::N,
        head_dim: hd,
        nq,
        nkv,
        page,
        blocks_per_chunk: crate::BLOCKS_PER_CHUNK,
        rot: rot.width().get(),
        rot_at: rot.start().get(),
        pair_off,
        pair_step,
        rope_on_read,
        rope: Span::at(tr.rope()),
        slots: rt(Rt::SlotMapping { layer }),
        cache_k: rt(Rt::KvCacheK { layer }),
        cache_v: rt(Rt::KvCacheV { layer }),
        codes_k: rt(Rt::KvCodesK { layer }),
        codes_v: rt(Rt::KvCodesV { layer }),
        scales_k: rt(Rt::KvScalesK { layer }),
        scales_v: rt(Rt::KvScalesV { layer }),
    };
    let facts = kernels::AttentionFacts {
        act: rope.act,
        rows: rope.rows,
        head_dim: hd,
        nq,
        nkv,
        scale: M::SCALE,
        page,
        cap,
        blocks_per_chunk: rope.blocks_per_chunk,
        rot: rope.rot,
        rot_at: rope.rot_at,
        pair_off,
        pair_step,
        rope_on_read,
        splits: shape.splits(),
        decode_heads: shape.heads(),
        key_group: shape.key_group(),
        combine_groups: shape.combine_groups(),
        verify_rows: METAL_VERIFY_ROWS,
        decode_step: s.facts.num_tokens == s.facts.num_seqs,
        seqs: s.facts.num_seqs,
        unrotated: s.facts.unrotated_blocks,
        nax: tr.has_nax() && tile.is_some(),
        nax_bq: tile.map_or(0, NaxTile::bq),
        nax_bk: tile.map_or(0, NaxTile::bk),
        nax_wm: tile.map_or(0, NaxTile::wm),
        nax_wn: tile.map_or(0, NaxTile::wn),
        stage_blocks: live(s.max_blocks),
        rope_blocks: live(T::N.div_ceil(page)),
        rope: rope.rope,
        seq_used: rt(Rt::SeqUsedK),
        cu_seqlens: rt(Rt::CuSeqlensQ),
        table: rt(Rt::BlockTable { layer }),
        slots: rope.slots,
        cache_k: rope.cache_k,
        cache_v: rope.cache_v,
        codes_k: rope.codes_k,
        codes_v: rope.codes_v,
        scales_k: rope.scales_k,
        scales_v: rope.scales_v,
        partials: tr.partials(),
        roped: tr.roped_k(),
        span_ids: rt(Rt::SpanIds),
    };
    let out = tr.act::<T, super::Mul<Vd, H>>();
    let mut fresh = || tr.write(&out.place);
    let ins = [qs, ks, vs, positions];
    if kernels::attention_rope_append(tr, &facts, ins, &mut fresh).is_none() {
        kernels::rope_append(tr, &rope, ins, &mut || unreachable!("the rope lands over the query"));
        kernels::attention(tr, &facts, [qs], &mut fresh);
    }
    out
}

/// The step's sampled rows of the logits at `at` gathered to their front, in place — unless it
/// samples every row.
pub(super) fn gather_sampled_rows<M: Model, T: Dim, D: Dim>(tr: &Run<'_, M>, at: u64) {
    if !gate_matches(Some(RuntimeGate::UnlessEveryRowSampled), tr.step.facts) {
        return;
    }
    let facts = kernels::GatherSampledRowsFacts {
        act: M::FACTS.act_dtype().into(),
        width: D::N,
    };
    let logits = Span::new(at, Act::<T, D>::BYTES);
    let (rows, count) = (
        tr.runtime(Rt::SampleIndices),
        tr.runtime(Rt::NumSampleRowsU32),
    );
    kernels::gather_sampled_rows(tr, &facts, [logits, rows, count], &mut || {
        unreachable!("the gather lands over the logits")
    });
}

/// Capture `x` for a drafter: a model with no drafter captures no layer.
pub fn capture_hidden<M, T: Dim, D: Dim>(_tr: &Run<'_, M>, x: Act<T, D>) -> Act<T, D> {
    x
}
