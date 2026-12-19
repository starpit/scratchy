//! The ops a carrier's body calls, on Metal: each the shape law the shape check states
//! (`typed_shapes::ops`), its body the kernels it encodes. Which kernels is chosen by its
//! operands' forms ([`super::Act`]): a GEMM or norm not yet run waits for its reader, which fuses
//! it where its kernel takes it (a gated MLP's product) and else encodes what it waits on in
//! waves ([`Form`]); a residual sum waits for the norm that reads it.

use std::cell::Cell;
use std::rc::Rc;

use super::kernels::{self, Out};
use super::{
    Act, At, BlockTable, Dim, Form, Gemm, KvLayer, Level, Model, Norm, Rotary, Run, Silu, Sink,
    Span, Stored, Sum, SumNode, Tokens, W1, W2,
};
use crate::kv_int8::Int8DecodeShape;
use crate::op_abi::METAL_VERIFY_ROWS;
use crate::steel_paged::{NaxTile, SteelTile};
use crate::tape::facts;
use crate::tape::ids::LayerId;
use crate::tape::kernel_constants::RopeLanes;
use crate::tape::lowered::RuntimeBindingKind as Rt;
use crate::tape::lowering::rope_lanes;
use scratchy_ir::model_facts::AttnClass;

/// `table[ids]`: each row's embedding — the residual stream's first value, a sum with nothing
/// yet to add.
pub fn embed<M: Model, T: Dim, V: Dim, D: Dim, S: Sink, R: Dim, const C: u32>(
    tr: At<'_, '_, M, S, R, C>,
    ids: Tokens<T>,
    table: W2<V, D>,
) -> Act<T, D, Sum> {
    let out = tr.fresh::<T, D>();
    let facts = kernels::EmbedFacts {
        act: M::FACTS.act_dtype().into(),
        rows: T::N,
        width: D::N,
    };
    let ids = Span::new(ids.addr, T::N as u64 * 4);
    let [o] = kernels::embed(&tr, &facts, [ids, Span::at(table.addr)], &mut || out);
    let Out::Fresh(o) = o else {
        unreachable!("an embedding lands in a fresh value")
    };
    tr.embedded.set(o.start);
    Act::of(Sum(Rc::new(SumNode {
        x: out,
        delta: Cell::new(None),
    })))
}

/// The facts of an RMS norm of `T × D` rows on model `M`, of rows other than the embedded ones.
fn norm_facts<M: Model, T: Dim, D: Dim>() -> kernels::RmsnormFacts {
    let f = M::FACTS;
    kernels::RmsnormFacts {
        act: f.act_dtype().into(),
        gain: f.scale_dtype().into(),
        eps: f.eps().get(),
        offset: f.norm_offset().get(),
        rows: T::N,
        width: D::N,
        embedded: false,
        apart: false,
    }
}

/// What an RMS norm of a value in this form is.
pub trait NormOf: Sized {
    type Out;
    fn rmsnorm<M: Model, T: Dim, D: Dim, S: Sink, R: Dim, const C: u32>(
        self,
        tr: At<'_, '_, M, S, R, C>,
        w: W1<D>,
    ) -> Self::Out;
}

/// A stored value's norm, run now.
impl NormOf for Stored {
    type Out = Stored;
    fn rmsnorm<M: Model, T: Dim, D: Dim, S: Sink, R: Dim, const C: u32>(
        self,
        tr: At<'_, '_, M, S, R, C>,
        w: W1<D>,
    ) -> Stored {
        let out = tr.fresh::<T, D>();
        let facts = kernels::RmsnormFacts {
            embedded: tr.is_embedded(self.0),
            ..norm_facts::<M, T, D>()
        };
        kernels::rmsnorm(&tr, &facts, [self.0, Span::at(w.addr)], &mut || out);
        Stored(out)
    }
}

/// A pending value's norm waits with it ([`Norm`]).
impl<X: Form> NormOf for Gemm<X> {
    type Out = Norm<Gemm<X>>;
    fn rmsnorm<M: Model, T: Dim, D: Dim, S: Sink, R: Dim, const C: u32>(
        self,
        tr: At<'_, '_, M, S, R, C>,
        w: W1<D>,
    ) -> Self::Out {
        Norm {
            x: self,
            w: w.addr,
            facts: norm_facts::<M, T, D>(),
            out: tr.fresh::<T, D>(),
        }
    }
}

/// A residual sum's norm takes its addend: the sum written over the residual and the normed row
/// in one kernel (`rmsnorm(add(_, _), _)`) — or, with nothing to add, the residual's plain norm.
impl NormOf for Sum {
    type Out = Stored;
    fn rmsnorm<M: Model, T: Dim, D: Dim, S: Sink, R: Dim, const C: u32>(
        self,
        tr: At<'_, '_, M, S, R, C>,
        w: W1<D>,
    ) -> Stored {
        let node = self.0;
        let Some(delta) = node.delta.take() else {
            return Stored(node.x).rmsnorm::<M, T, D, S, R, C>(tr, w);
        };
        let facts = kernels::RmsnormFacts {
            embedded: tr.is_embedded(node.x),
            apart: tr.is_hidden(),
            ..norm_facts::<M, T, D>()
        };
        let out = tr.fresh::<T, D>();
        let ins = [node.x, delta, Span::at(w.addr)];
        let [sum, normed] = kernels::rmsnorm_add(&tr, &facts, ins, &mut || out);
        assert_eq!(sum, Out::Over(0), "the sum lands over the residual it adds into");
        match normed {
            Out::Over(1) => Stored(delta),
            Out::Fresh(_) => Stored(out),
            o => panic!("a normed row landing at {o:?}"),
        }
    }
}

/// RMS-normalize each row of `x` by gain `w` ([`NormOf`]).
pub fn rmsnorm<M: Model, T: Dim, D: Dim, S: Sink, F: NormOf, R: Dim, const C: u32>(
    tr: At<'_, '_, M, S, R, C>,
    x: Act<T, D, F>,
    w: W1<D>,
) -> Act<T, D, F::Out> {
    Act::of(x.form.rmsnorm::<M, T, D, S, R, C>(tr, w))
}

/// `x · w`: not yet run, so its reader may fuse it.
pub fn gemm<M: Model, T: Dim, K: Dim, N: Dim, S: Sink, F: Form, R: Dim, const C: u32>(
    tr: At<'_, '_, M, S, R, C>,
    x: Act<T, K, F>,
    w: W2<K, N>,
) -> Act<T, N, Gemm<F>> {
    Act::of(Gemm {
        x: x.form,
        w: w.addr,
        facts: kernels::GemmFacts {
            act: M::FACTS.act_dtype().into(),
            rows: T::N,
            n: N::N,
            k: K::N,
            nax: tr.has_nax(),
        },
        out: tr.slot::<T, N>(),
    })
}

/// `[T, Hd · H]` as `[H · T, Hd]`: each head a row of its own, the same bytes.
pub fn split_heads<M, T: Dim, Hd: Dim, H: Dim, S: Sink, F, R: Dim, const C: u32>(
    _tr: At<'_, '_, M, S, R, C>,
    x: Act<T, super::Mul<Hd, H>, F>,
) -> Act<super::Mul<H, T>, Hd, F> {
    x.regroup()
}

/// `[H · T, Hd]` as `[T, Hd · H]`: [`split_heads`]' inverse.
pub fn merge_heads<M, T: Dim, Hd: Dim, H: Dim, S: Sink, F, R: Dim, const C: u32>(
    _tr: At<'_, '_, M, S, R, C>,
    x: Act<super::Mul<H, T>, Hd, F>,
) -> Act<T, super::Mul<Hd, H>, F> {
    x.regroup()
}

/// `silu(x)` of a GEMM: read by the product its gated MLP forms.
pub fn silu<M, T: Dim, D: Dim, S: Sink, X: Form, R: Dim, const C: u32>(
    _tr: At<'_, '_, M, S, R, C>,
    x: Act<T, D, Gemm<X>>,
) -> Act<T, D, Silu<X>> {
    Act::of(Silu(x.form))
}

/// `silu(x · gate) · (x · up)`: a gated MLP, one kernel over the packed `[gate; up]` rows — a GEMV
/// at one row, a 32×32-tiled GEMM at more.
pub fn mul<M: Model, T: Dim, D: Dim, S: Sink, X: Form, Y: Form, R: Dim, const C: u32>(
    tr: At<'_, '_, M, S, R, C>,
    a: Act<T, D, Silu<X>>,
    b: Act<T, D, Gemm<Y>>,
) -> Act<T, D> {
    let (Silu(mut gate), mut up) = (a.form, b.form);
    let x = tr.ready(&mut gate.x);
    assert_eq!(x, tr.ready(&mut up.x), "a gated MLP's gate and up read one row");
    let out = tr.fresh::<T, D>();
    let facts = kernels::MulFacts {
        act: M::FACTS.act_dtype().into(),
        rows: T::N,
        n: D::N,
        k: gate.facts.k,
        packed: up.w == gate.w + gate.facts.n as u64 * gate.facts.k as u64 * 2,
    };
    let ins = [x, Span::at(gate.w), Span::at(up.w)];
    kernels::mul_silu_gemm_gemm(&tr, &facts, ins, &mut || out)
        .expect("a gated MLP's kernels read its `[gate; up]` packed weights");
    Act::of(Stored(out))
}

/// `a + b` onto residual sum `b`: `a` kept apart, for the norm reading the sum to add.
pub fn add<M, T: Dim, D: Dim, S: Sink, F: Form, R: Dim, const C: u32>(
    tr: At<'_, '_, M, S, R, C>,
    a: Act<T, D, F>,
    b: Act<T, D, Sum>,
) -> Act<T, D, Sum> {
    let mut a = a.form;
    tr.ready(&mut a);
    let node = b.form.0;
    let pending = node.delta.take();
    assert!(pending.is_none(), "a residual sum is added to once a norm has taken its addend");
    Act::of(Sum(Rc::new(SumNode {
        x: node.x,
        delta: Cell::new(Some(a.span())),
    })))
}

/// The rotary positions and KV cache an attention appends `k` and `v` to, its query rotated
/// with them: encoded by the attention reading them ([`attention`]) — on a one-row step, in the
/// attention's own kernel.
pub struct Folded<T, D, F> {
    act: Act<T, D, F>,
    positions: Tokens<T>,
}

/// `rope(q), rope(k), v`, appended to layer `kv`'s cache: folded into the attention reading them.
pub fn rope_append<M, T: Dim, Q: Dim, K: Dim, V: Dim, S: Sink, Fq, Fk, Fv, R: Dim, const C: u32>(
    _tr: At<'_, '_, M, S, R, C>,
    q: Act<T, Q, Fq>,
    k: Act<T, K, Fk>,
    v: Act<T, V, Fv>,
    positions: Tokens<T>,
    _rotary: Rotary,
    _kv: KvLayer,
) -> (Folded<T, Q, Fq>, Folded<T, K, Fk>, Folded<T, V, Fv>) {
    (
        Folded { act: q, positions },
        Folded { act: k, positions },
        Folded { act: v, positions },
    )
}

/// Causal attention of `q` over layer `kv`'s cache with `k`, `v` appended — the rope and the
/// append fused into the attention's kernels where one claims them, else run first.
pub fn attention<M: Model, T: Dim, Hd: Dim, Vd: Dim, H: Dim, Kv: Dim, S: Sink, Fq: Form, Fk: Form, Fv: Form, R: Dim, const C: u32>(
    tr: At<'_, '_, M, S, R, C>,
    q: Folded<T, super::Mul<Hd, H>, Fq>,
    k: Folded<T, super::Mul<Hd, Kv>, Fk>,
    v: Folded<T, super::Mul<Vd, Kv>, Fv>,
    kv: KvLayer,
    _block_table: BlockTable,
) -> Act<T, super::Mul<Vd, H>> {
    let positions = q.positions;
    let (mut q, mut k, mut v) = (q.act.form, k.act.form, v.act.form);
    // What they wait on, a level of all three at a time: their GEMMs, then their norms.
    for level in Level::up_to(Fq::DEPTH.max(Fk::DEPTH).max(Fv::DEPTH)) {
        if level.0 <= Fq::DEPTH {
            q.wave(&tr, level);
        }
        if level.0 <= Fk::DEPTH {
            k.wave(&tr, level);
        }
        if level.0 <= Fv::DEPTH {
            v.wave(&tr, level);
        }
    }
    let (qs, ks, vs) = (q.span(), k.span(), v.span());
    let positions = Span::new(positions.addr, T::N as u64 * 4);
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
    let steel = SteelTile::of(hd);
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
        nax: tr.has_nax() && tile.is_some(),
        nax_bq: tile.map_or(0, NaxTile::bq),
        nax_bk: tile.map_or(0, NaxTile::bk),
        nax_wm: tile.map_or(0, NaxTile::wm),
        nax_wn: tile.map_or(0, NaxTile::wn),
        steel_bq: steel.map_or(0, SteelTile::bq),
        steel_bk: steel.map_or(0, SteelTile::bk),
        steel_wm: steel.map_or(0, SteelTile::wm),
        steel_wn: steel.map_or(0, SteelTile::wn),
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
    let out = tr.fresh::<T, super::Mul<Vd, H>>();
    let mut fresh = || out;
    let ins = [qs, ks, vs, positions];
    if kernels::attention_rope_append(&tr, &facts, ins, &mut fresh).is_none() {
        kernels::rope_append(&tr, &rope, ins, &mut || unreachable!("the rope lands over the query"));
        kernels::attention(&tr, &facts, [qs], &mut fresh);
    }
    Act::of(Stored(out))
}

/// The step's sampled rows of the logits at `at` gathered to their front, in place — unless it
/// samples every row.
pub(super) fn gather_sampled_rows<M: Model, T: Dim, D: Dim, S: Sink>(tr: &Run<'_, M, S>, at: u64) {
    if !tr.steps().any(|s| s.gathers) {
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
pub fn capture_hidden<M, T: Dim, D: Dim, S: Sink, F, R: Dim, const C: u32>(_tr: At<'_, '_, M, S, R, C>, x: Act<T, D, F>) -> Act<T, D, F> {
    x
}
