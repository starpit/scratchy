// SPDX-License-Identifier: Apache-2.0
//! A model's forward, run on Metal: the carrier's own program (the macro splices its typed body,
//! [`scratchy_forward_compiler_macro::forward_parts`], into each model's module), its ops this
//! module's, each launching the kernels it runs onto its [`Sink`] — straight onto the step's MTL4
//! compute encoder ([`Encode`]), or, at build time, into the keys the bake compiles ([`Keys`]):
//! the same forward, run by the build, names every kernel a step launches.
//!
//! Every shape is a constant of the model ([`Dim`]): a kernel's constants, its grid and the bytes
//! each value takes are known at the call. What the run holds is what a step binds: its sink, the
//! model's weight addresses, its arena and the step.

pub mod kernels;
pub mod ops;

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashSet};
use std::marker::PhantomData;
use std::rc::Rc;

use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTL4ArgumentTable, MTL4CommandEncoder as _, MTL4ComputeCommandEncoder, MTL4VisibilityOptions,
    MTLComputePipelineState, MTLSize, MTLStages,
};

use objc2_metal::MTLBuffer as _;

use crate::interpreter::metal::runtime::RuntimeBindings;
pub use crate::interpreter::metal::worker::StepFacts;
use crate::specialized_pipeline_cache::{ConstantValue, PipelineKey, SpecializedPipelineCache};
use crate::tape::ids::{BucketM, DecodeRows, MaxBlocksPerSeq};
use crate::tape::lowered::{DecodePartials, Fence, MScaling, PerScratch, ScratchKind, SplitSteps};
use crate::tape::lowered::RuntimeBindingKind;
pub use kernels::StepView;
pub use scratchy_ir::model_facts::ModelFacts;

/// A dim's value: a constant of the model it is a dim of.
pub trait Dim {
    const N: u32;
}

/// `A · B`.
pub struct Mul<A, B>(PhantomData<(A, B)>);
impl<A: Dim, B: Dim> Dim for Mul<A, B> {
    const N: u32 = A::N * B::N;
}
/// `A / B`, exact.
pub struct Div<A, B>(PhantomData<(A, B)>);
impl<A: Dim, B: Dim> Dim for Div<A, B> {
    const N: u32 = {
        assert!(A::N.is_multiple_of(B::N), "an exact division of dims");
        A::N / B::N
    };
}
/// `⌊A / B⌋`.
pub struct FloorDiv<A, B>(PhantomData<(A, B)>);
impl<A: Dim, B: Dim> Dim for FloorDiv<A, B> {
    const N: u32 = A::N / B::N;
}
/// `⌈A / B⌉`.
pub struct CeilDiv<A, B>(PhantomData<(A, B)>);
impl<A: Dim, B: Dim> Dim for CeilDiv<A, B> {
    const N: u32 = A::N.div_ceil(B::N);
}
/// `A + B`.
pub struct Add<A, B>(PhantomData<(A, B)>);
impl<A: Dim, B: Dim> Dim for Add<A, B> {
    const N: u32 = A::N + B::N;
}
/// A literal dim.
pub enum Lit<const N: u64> {}
impl<const V: u64> Dim for Lit<V> {
    const N: u32 = V as u32;
}
/// A step's rows: its bucket's.
pub enum Rows<const M: u32> {}
impl<const M: u32> Dim for Rows<M> {
    const N: u32 = M;
}

/// A config's layer set (`draft_capture_layers`), a constant of its model.
pub trait LayerSet {
    const LAYERS: &'static [u32];
}

/// A model's config scalar, a constant of the model.
pub trait ConfigScalar {
    const VALUE: f32;
}

/// The bytes of a bf16 activation's element.
const ACT_BYTES: u64 = 2;

/// An activation: `T` rows of `D` bf16 features, in form `F`: stored ([`Stored`]), a kernel not
/// yet run ([`Gemm`], [`Norm`]) whose reader may fuse it ([`Silu`]), or a residual sum ([`Sum`]).
/// Which kernel an op runs is chosen by its operands' forms, at monomorphization.
pub struct Act<T, D, F = Stored> {
    form: F,
    _shape: PhantomData<fn() -> (T, D)>,
}
impl<T, D, F> Act<T, D, F> {
    fn of(form: F) -> Self {
        Self {
            form,
            _shape: PhantomData,
        }
    }
    /// The same value at another shape of the same bytes.
    fn regroup<T2, D2>(self) -> Act<T2, D2, F> {
        Act::of(self.form)
    }
}
impl<T: Dim, D: Dim> Act<T, D> {
    /// Its bytes.
    pub const BYTES: u64 = T::N as u64 * D::N as u64 * ACT_BYTES;
}

/// A value stored at its span.
pub struct Stored(Span);

/// What a value is when stored: the kernels it waits on encoded in waves, each its own level of
/// the chain (1, the first to run, reads only stored values), so a reader of several values
/// encodes each level of all of them before the next.
pub trait Form {
    /// The kernels it waits on, one per level: 0 for a stored value.
    const DEPTH: u32;
    /// Encode its kernel at `level` of its chain, every level below encoded.
    fn wave<M, S: Sink>(&mut self, tr: &Run<'_, M, S>, level: Level);
    /// Where its value lies.
    fn span(&self) -> Span;
}
/// A level of a value's chain: 1, its first kernel, reads only stored values.
#[derive(Clone, Copy)]
pub struct Level(u32);
impl Level {
    /// Each level up to `depth`, the first first.
    fn up_to(depth: u32) -> impl Iterator<Item = Self> {
        (1..=depth).map(Self)
    }
}

impl Form for Stored {
    const DEPTH: u32 = 0;
    fn wave<M, S: Sink>(&mut self, _tr: &Run<'_, M, S>, _level: Level) {}
    fn span(&self) -> Span {
        self.0
    }
}

/// `x · w`, not yet run: its reader may fuse it ([`Silu`]). It lands in its slot, or — the
/// forward's result, which has none — where the forward lands it ([`Run::land`]).
pub struct Gemm<X> {
    x: X,
    w: u64,
    facts: kernels::GemmFacts,
    out: Option<Span>,
}
impl<X: Form> Gemm<X> {
    fn out(&self) -> Span {
        self.out.expect("a GEMM's value lands in its slot or where the forward lands it")
    }
}
impl<X: Form> Form for Gemm<X> {
    const DEPTH: u32 = X::DEPTH + 1;
    fn wave<M, S: Sink>(&mut self, tr: &Run<'_, M, S>, level: Level) {
        if level.0 < Self::DEPTH {
            return self.x.wave(tr, level);
        }
        let (ins, out) = ([self.x.span(), Span::at(self.w)], self.out());
        kernels::gemm(tr, &self.facts, ins, &mut || out);
    }
    fn span(&self) -> Span {
        self.out()
    }
}

/// Each row of `x` RMS-normalized by gain `w`, not yet run: it waits with its input's kernel, so
/// a reader of several such values encodes their norms together.
pub struct Norm<X> {
    x: X,
    w: u64,
    facts: kernels::RmsnormFacts,
    out: Span,
}
impl<X: Form> Form for Norm<X> {
    const DEPTH: u32 = X::DEPTH + 1;
    fn wave<M, S: Sink>(&mut self, tr: &Run<'_, M, S>, level: Level) {
        if level.0 < Self::DEPTH {
            return self.x.wave(tr, level);
        }
        let x = self.x.span();
        let facts = kernels::RmsnormFacts {
            embedded: tr.is_embedded(x),
            ..self.facts
        };
        let out = self.out;
        kernels::rmsnorm(tr, &facts, [x, Span::at(self.w)], &mut || out);
    }
    fn span(&self) -> Span {
        self.out
    }
}

/// `silu` of GEMM `g`: only the product of a gated MLP reads it, as its fused kernel.
pub struct Silu<X>(Gemm<X>);

/// A residual sum `x + delta`, the addend still apart until a norm reading the sum takes it (its
/// fused add-norm writes the sum over `x`). Every read of the value shares one node.
pub struct Sum(Rc<SumNode>);
struct SumNode {
    x: Span,
    delta: Cell<Option<Span>>,
}

/// A use of a value the body reads again: the value itself, held once more.
pub trait Share {
    fn share(&self) -> Self;
}
impl<X: Copy> Share for X {
    fn share(&self) -> Self {
        *self
    }
}
impl<T, D> Share for Act<T, D> {
    fn share(&self) -> Self {
        Act::of(Stored(self.form.0))
    }
}
impl<T, D> Share for Act<T, D, Sum> {
    fn share(&self) -> Self {
        Act::of(Sum(self.form.0.clone()))
    }
}

/// The offset of slot `slot` of `slots` (each its widest value's elements per row) at `rows`
/// rows: the bytes of every slot below it, each 256-aligned.
const fn below(slots: &[u64], slot: usize, rows: u32) -> u64 {
    let (mut i, mut at) = (0, 0);
    while i < slot {
        at += (rows as u64 * slots[i] * ACT_BYTES).next_multiple_of(256);
        i += 1;
    }
    at
}

/// Model `M`'s arena at a step of `R` rows: its bytes, every slot's.
pub struct Arena<M, R>(PhantomData<(M, R)>);
impl<M: Model, R: Dim> Bytes for Arena<M, R> {
    const BYTES: u64 = below(M::SLOTS, M::SLOTS.len(), R::N);
}

/// A run as a step of `R` rows: a forward's body runs on it, and hands each op the value it
/// computes ([`At`]).
pub struct OnRows<'r, 'a, M, S, R> {
    run: &'r Run<'a, M, S>,
    _rows: PhantomData<R>,
}
impl<'a, M, S, R> std::ops::Deref for OnRows<'_, 'a, M, S, R> {
    type Target = Run<'a, M, S>;
    fn deref(&self) -> &Self::Target {
        self.run
    }
}
impl<'r, 'a, M, S, R: Dim> OnRows<'r, 'a, M, S, R> {
    /// The final hidden states the step holds ([`RunParts::hidden`]): the head's input.
    pub fn hidden<D: Dim>(&self) -> Act<R, D> {
        Act::of(Stored(Span::new(self.run.hidden.start, Act::<R, D>::BYTES)))
    }

    /// The run an op computing the body's value `V` runs on ([`At`]).
    pub fn at<const V: u32>(&self) -> At<'r, 'a, M, S, R, V> {
        At {
            run: self.run,
            _rows: PhantomData,
        }
    }
}

/// The run an op computing the body's value `V` (its call's number) of a step of `R` rows runs
/// on, which knows where that value lies: its slot's offset in the arena, a constant of `R`.
pub struct At<'r, 'a, M, S, R, const V: u32> {
    run: &'r Run<'a, M, S>,
    _rows: PhantomData<R>,
}
impl<'a, M, S, R, const V: u32> std::ops::Deref for At<'_, 'a, M, S, R, V> {
    type Target = Run<'a, M, S>;
    fn deref(&self) -> &Self::Target {
        self.run
    }
}
impl<M: Model, S: Sink, R: Dim, const V: u32> At<'_, '_, M, S, R, V> {
    /// Value `V` as `T × D`, in its slot, where it has one (the forward's result has none) — the
    /// final hidden states where the step holds them: a build error where it outgrows the slot.
    fn slot<T: Dim, D: Dim>(&self) -> Option<Span> {
        if self.is_hidden() {
            return Some(Span::new(self.run.hidden.start, Act::<T, D>::BYTES));
        }
        let at = const {
            match M::CALLS[V as usize] {
                Some(slot) => {
                    let width = M::SLOTS[slot as usize] * R::N as u64 * ACT_BYTES;
                    assert!(Act::<T, D>::BYTES <= width, "a value outgrows its slot");
                    Some(below(M::SLOTS, slot as usize, R::N))
                }
                None => None,
            }
        };
        at.map(|at| Span::new(self.run.arena.start + at, Act::<T, D>::BYTES))
    }

    /// Whether value `V` is the forward's final hidden states ([`Model::HIDDEN`]).
    const fn is_hidden(&self) -> bool {
        matches!(M::HIDDEN, Some((call, _)) if call == V)
    }

    /// Value `V` as `T × D`, in its slot — a build error where it has none.
    fn fresh<T: Dim, D: Dim>(&self) -> Span {
        const {
            let hidden = matches!(M::HIDDEN, Some((call, _)) if call == V);
            assert!(M::CALLS[V as usize].is_some() || hidden, "the value an op computes has a slot");
        };
        self.slot::<T, D>().expect("a value with a slot")
    }
}

/// One index per row, `[T]` u32s (token ids, positions), at `addr`.
pub struct Tokens<T> {
    addr: u64,
    _shape: PhantomData<T>,
}
/// A rank-1 weight `[D]` at `addr`.
pub struct W1<D> {
    addr: u64,
    _shape: PhantomData<D>,
}
/// A rank-2 weight `[K, N]` at `addr`.
pub struct W2<K, N> {
    addr: u64,
    _shape: PhantomData<(K, N)>,
}

macro_rules! copy {
    ($($t:ident<$($p:ident),*>),* $(,)?) => {$(
        impl<$($p),*> Clone for $t<$($p),*> {
            fn clone(&self) -> Self {
                *self
            }
        }
        impl<$($p),*> Copy for $t<$($p),*> {}
        impl<$($p),*> $t<$($p),*> {
            /// The value at `addr`.
            pub fn at(addr: u64) -> Self {
                Self { addr, _shape: PhantomData }
            }
            /// Its address.
            pub fn addr(self) -> u64 {
                self.addr
            }
        }
    )*};
}
copy!(Tokens<T>, W1<D>, W2<K, N>);

/// A weight's bytes, as its type states them.
pub trait Bytes {
    const BYTES: u64;
}
impl<D: Dim> Bytes for W1<D> {
    const BYTES: u64 = D::N as u64 * ACT_BYTES;
}
impl<K: Dim, N: Dim> Bytes for W2<K, N> {
    const BYTES: u64 = K::N as u64 * N::N as u64 * ACT_BYTES;
}

/// A loaded tensor's device address.
pub fn tensor_addr(t: crate::GpuTensor<crate::MetalHome>) -> u64 {
    let (buffer, offset) = t.home().binding();
    buffer.gpuAddress() + offset
}

/// A model weight as its `Weights` declares it: its first slot in the model's address table, every
/// layer's after it.
pub struct Decl<W> {
    slot: u32,
    _w: PhantomData<W>,
}
impl<W> Clone for Decl<W> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<W> Copy for Decl<W> {}
impl<W> Decl<W> {
    /// The weight whose layer 0 is slot `slot`.
    pub const fn slot(slot: u32) -> Self {
        Self {
            slot,
            _w: PhantomData,
        }
    }
}

/// A weight a [`Decl`] resolves to.
pub trait FromAddr {
    fn from_addr(addr: u64) -> Self;
}
impl<D> FromAddr for W1<D> {
    fn from_addr(addr: u64) -> Self {
        Self::at(addr)
    }
}
impl<K, N> FromAddr for W2<K, N> {
    fn from_addr(addr: u64) -> Self {
        Self::at(addr)
    }
}

/// A scalar operand.
#[derive(Clone, Copy)]
pub struct Scalar(pub f32);

/// The opaque inputs: each a handle on the step's runtime buffers ([`StepBuffers`]).
#[derive(Clone, Copy)]
pub struct Rotary;
/// The KV cache, every layer's.
#[derive(Clone, Copy)]
pub struct KvCache;
/// One layer's KV cache: `kv_cache[layer]`.
#[derive(Clone, Copy)]
pub struct KvLayer(pub u32);
#[derive(Clone, Copy)]
pub struct BlockTable;

/// A run's inputs at `T` rows, each the field its DSL name names.
pub struct Inputs<T> {
    pub input_ids: Tokens<T>,
    pub positions: Tokens<T>,
    pub rotary: Rotary,
    pub kv_cache: KvCache,
    pub block_table: BlockTable,
}

/// A byte span of device memory a dispatch reads or writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    start: u64,
    end: u64,
}
impl Span {
    pub fn new(addr: u64, bytes: u64) -> Self {
        Self {
            start: addr,
            end: addr + bytes,
        }
    }
    /// A buffer at `addr` no dispatch writes (a weight, a table): bound, never a hazard.
    pub fn at(addr: u64) -> Self {
        Self::new(addr, 0)
    }
    fn overlaps(self, o: Span) -> bool {
        self.start < o.end && o.start < self.end
    }
}

/// What the dispatches since the last fence read and wrote: the fence a next dispatch needs is
/// its reads' overlap with their writes (RAW: coherent) or its writes' with either (WAR/WAW:
/// ordered).
#[derive(Default)]
struct Hazards {
    read: Vec<Span>,
    written: Vec<Span>,
}
impl Hazards {
    fn fence(&mut self, reads: &[Span], writes: &[Span]) -> Fence {
        let hit = |set: &[Span], s: &[Span]| s.iter().any(|a| set.iter().any(|b| a.overlaps(*b)));
        let fence = if hit(&self.written, reads) {
            Fence::Coherent
        } else if hit(&self.written, writes) || hit(&self.read, writes) {
            Fence::Ordered
        } else {
            Fence::None
        };
        if fence != Fence::None {
            self.read.clear();
            self.written.clear();
        }
        self.read.extend_from_slice(reads);
        self.written.extend_from_slice(writes);
        fence
    }
}

/// What the step is: what its runtime gates ask of it (its live rows, sequences, sampled rows),
/// the tape variant the pool picked (its KV cap rung, `KvCap`: the most KV blocks a sequence
/// holds), and the blocks its longest sequence holds (`kv_stage_max_blocks`; 0 until the pool sets
/// it, when a staging pass covers the model's bound, `max_blocks`).
#[derive(Clone, Copy)]
pub struct Step {
    /// The bucket's rows: every grid scaled to the step's live rows is baked at them.
    pub rows: u32,
    pub facts: StepFacts,
    pub variant: crate::tape::constants::TapeVariant,
    pub live_blocks: u32,
    pub max_blocks: u32,
}

impl Step {
    /// A bake's step of a bucket of `rows` rows at KV cap rung `cap`: its rows each a sequence's
    /// one, sampled — its view the bake's to vary ([`Sink::steps`]).
    pub fn baking(rows: u32, cap: u32) -> Self {
        Self {
            rows,
            facts: StepFacts {
                num_tokens: rows,
                num_seqs: rows,
                sampled_rows: crate::tape::ids::SampledRowCount(rows),
                unrotated_blocks: false,
                gdn_plain: true,
                gdn_plain_rows: false,
                draft_cycle: false,
                lane_rows: false,
            },
            variant: crate::tape::constants::TapeVariant {
                cap: crate::tape::ids::MaxBlocksPerSeq(cap),
            },
            live_blocks: 0,
            max_blocks: cap,
        }
    }

    /// What it is, as the kernels' declarations read it.
    pub fn view(&self) -> StepView {
        let f = self.facts;
        StepView {
            decode: f.num_tokens == f.num_seqs,
            one_seq: f.num_seqs == 1,
            unrotated: f.unrotated_blocks,
            gathers: f.sampled_rows.get() < f.num_tokens,
            seqs: f.num_seqs,
        }
    }
}

/// What a model's ops read of it: constants of the model.
pub trait Model {
    /// Its facts: its dtypes, its norms' epsilon and gain offset.
    const FACTS: ModelFacts;
    /// The attention's softmax scale.
    const SCALE: f32;
    /// A KV page's tokens.
    const PAGE: u32;
    /// Each arena slot's elements per row: the widest value it holds.
    const SLOTS: &'static [u64];
    /// Each call of its body's slot, where the value it computes takes bytes of its own.
    const CALLS: &'static [Option<u32>];
    /// Its final hidden states, the head's input — the call computing them, and their elements
    /// per row: they land where the step holds them ([`RunParts::hidden`]), in no slot.
    const HIDDEN: Option<(u32, u64)>;
}

/// Model `M`'s final hidden states at a step of `R` rows: their bytes.
pub struct HiddenRows<M, R>(PhantomData<(M, R)>);
impl<M: Model, R: Dim> Bytes for HiddenRows<M, R> {
    const BYTES: u64 = match M::HIDDEN {
        Some((_, width)) => R::N as u64 * width * ACT_BYTES,
        None => 0,
    };
}

/// A declared kernel's launch (`kernels`): its buffers each bound at its index, read, and
/// written where the kernel writes it.
pub struct Dispatch<'k> {
    pub library: &'static str,
    pub function: &'static str,
    pub constants: &'k [ConstantValue],
    pub threadgroups: (u32, u32, u32),
    pub threads: (u32, u32, u32),
    pub buffers: &'k [(u8, Span, bool)],
    pub scaling: Option<MScaling>,
}

/// Where a run's launches go: a step's encoder ([`Encode`]), or a bake's keys ([`Keys`]).
pub trait Sink {
    /// Launch `d`, `fence` before it, at `step`.
    fn launch(&self, d: &Dispatch<'_>, fence: Fence, step: &Step);
    /// The runtime buffer `kind`.
    fn runtime(&self, kind: RuntimeBindingKind) -> Span;
    /// Whether the device has the NAX matrix unit: the body its dense GEMMs run.
    fn nax(&self) -> bool;
    /// The steps a kernel is chosen for: on a step's encoder, `view`, its own; on a bake, each one
    /// a key is baked for.
    fn steps(&self, view: StepView) -> impl Iterator<Item = StepView>;
    /// What a launch at `step`, chosen for `view`, needs of a scratch buffer, as its kernel
    /// declares it: a bake records it; a step's encoder binds the buffer its bake sized.
    fn scratch(&self, need: ScratchNeed, step: &Step, view: StepView);
}

/// What a launch needs of a scratch buffer, as its kernel's declaration states it: its bytes
/// (`scratch(Kind = bytes)`), or its bytes for each row its step brings (`scratch_rows`).
#[derive(Clone, Copy, Debug)]
pub enum ScratchNeed {
    Total(ScratchKind, u32),
    Rows(ScratchKind, u32),
}

/// What a forward's launches at one bucket and KV cap rung need of a scratch buffer: the most
/// any needs in all, and the most for each row a step brings, on the steps those launch on
/// ([`DecodePartials`]: a launch at a step other than a decode one sizes it for every row).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScratchUse {
    total: u32,
    rows: DecodePartials,
}

impl ScratchUse {
    /// As a bake recorded it (`scr`'s build renders it, [`StepScratch::rust`]).
    pub const fn baked(total: u32, rows: DecodePartials) -> Self {
        Self { total, rows }
    }

    /// Its bytes at a bucket of `bucket_m` rows whose decode steps bring at most `decode_rows`
    /// (`None`: every row).
    pub fn bytes(self, bucket_m: u32, decode_rows: Option<DecodeRows>) -> u64 {
        u64::from(self.total.max(self.rows.bytes(bucket_m, decode_rows)))
    }

    fn with(self, need: ScratchNeed, view: StepView) -> Self {
        match need {
            ScratchNeed::Total(_, bytes) => Self {
                total: self.total.max(bytes),
                ..self
            },
            ScratchNeed::Rows(_, row_bytes) => Self {
                rows: self.rows.max(DecodePartials {
                    row_bytes,
                    steps: match view.decode {
                        true => SplitSteps::Decode,
                        false => SplitSteps::Every,
                    },
                }),
                ..self
            },
        }
    }
}

/// What a forward's launches at a bucket of `rows` rows and KV cap rung `cap` need of each
/// scratch buffer, as its bake recorded it ([`Keys::scratch`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepScratch {
    rows: BucketM,
    cap: MaxBlocksPerSeq,
    needs: PerScratch<ScratchUse>,
}

impl StepScratch {
    /// As a bake recorded it.
    pub const fn baked(rows: BucketM, cap: MaxBlocksPerSeq, needs: PerScratch<ScratchUse>) -> Self {
        Self { rows, cap, needs }
    }

    /// It, as the Rust that builds it: what `scr`'s build writes of its bake.
    pub fn rust(&self) -> String {
        let need = |u: &ScratchUse| {
            format!(
                "::scratchy_target_metal::run::ScratchUse::baked({}, \
                 ::scratchy_target_metal::tape::lowered::DecodePartials {{ row_bytes: {}, \
                 steps: ::scratchy_target_metal::tape::lowered::SplitSteps::{:?} }})",
                u.total, u.rows.row_bytes, u.rows.steps
            )
        };
        let needs: Vec<String> = self.needs.iter().map(|(_, u)| need(u)).collect();
        format!(
            "::scratchy_target_metal::run::StepScratch::baked(\
             ::scratchy_target_metal::tape::ids::BucketM({}), \
             ::scratchy_target_metal::tape::ids::MaxBlocksPerSeq({}), \
             ::scratchy_target_metal::tape::lowered::PerScratch::of([{}]))",
            self.rows.0,
            self.cap.get(),
            needs.join(", ")
        )
    }

    /// Whether it is a bucket of `rows` rows at KV cap rung `cap`.
    pub(crate) fn at(&self, rows: u32, cap: MaxBlocksPerSeq) -> bool {
        self.rows.0 == rows && self.cap == cap
    }

    /// Each scratch buffer's bytes, at most `decode_rows` rows a decode step brings (`None`:
    /// every row).
    pub(crate) fn bytes(&self, decode_rows: Option<DecodeRows>) -> PerScratch<u64> {
        self.needs.map(|u| u.bytes(self.rows.0, decode_rows))
    }
}

/// A model's forward's scratch at each bucket and KV cap rung, its bake's ([`StepScratch`]): the
/// model's by its forward's name ([`ForwardRungs::model`]).
pub struct ModelScratch {
    pub model: &'static str,
    pub steps: &'static [StepScratch],
}

/// A step's MTL4 compute encoder, the argument table it rewrites per dispatch (MTL4 snapshots a
/// table's addresses at each dispatch), the pipelines and the step's runtime buffers.
pub struct Encode<'a> {
    enc: &'a ProtocolObject<dyn MTL4ComputeCommandEncoder>,
    table: &'a ProtocolObject<dyn MTL4ArgumentTable>,
    cache: &'a SpecializedPipelineCache,
    rt: &'a RuntimeBindings,
    nax: bool,
}

impl Sink for Encode<'_> {
    fn launch(&self, d: &Dispatch<'_>, fence: Fence, step: &Step) {
        if fence != Fence::None {
            let visibility = match fence {
                Fence::Coherent => MTL4VisibilityOptions::Device,
                _ => MTL4VisibilityOptions::None,
            };
            self.enc
                .barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                    MTLStages::Dispatch,
                    MTLStages::Dispatch,
                    visibility,
                );
        }
        let key = PipelineKey::new(d.library, d.function, d.constants.to_vec());
        let pipeline = (self.cache.get_or_build(&key))
            .unwrap_or_else(|e| panic!("{}::{}: {e}", d.library, d.function));
        let (tpt, cap) = (
            d.threads.0 * d.threads.1 * d.threads.2,
            pipeline.maxTotalThreadsPerThreadgroup(),
        );
        assert!(
            tpt as usize <= cap,
            "{}: {tpt} threads per threadgroup past its pipeline's {cap}",
            d.function
        );
        self.enc.setComputePipelineState(&pipeline);
        for &(index, span, _) in d.buffers {
            // SAFETY: `span` is a resident buffer's device address the step binds.
            unsafe { self.table.setAddress_atIndex(span.start, index as usize) };
        }
        let size = |(w, h, d): (u32, u32, u32)| MTLSize {
            width: w as usize,
            height: h as usize,
            depth: d as usize,
        };
        let grid = crate::interpreter::metal::worker::scale_tg_for_num_tokens(
            size(d.threadgroups),
            d.scaling,
            step.facts,
        );
        self.enc
            .dispatchThreadgroups_threadsPerThreadgroup(grid, size(d.threads));
    }

    fn runtime(&self, kind: RuntimeBindingKind) -> Span {
        let b = self.rt.buffer_for(kind);
        Span::new(b.gpuAddress(), b.length() as u64)
    }

    fn nax(&self) -> bool {
        self.nax
    }

    fn steps(&self, view: StepView) -> impl Iterator<Item = StepView> {
        std::iter::once(view)
    }

    fn scratch(&self, _: ScratchNeed, _: &Step, _: StepView) {}
}

/// A bake's keys: every pipeline the forwards it runs launch, each once, in the order first
/// launched — on a device with the NAX matrix unit or without — and what they need of each scratch
/// buffer at each bucket and KV cap rung.
pub struct Keys {
    keys: RefCell<(HashSet<PipelineKey>, Vec<PipelineKey>)>,
    scratch: RefCell<BTreeMap<(u32, u32), PerScratch<ScratchUse>>>,
    nax: bool,
}

impl Keys {
    /// No keys yet, for a device with the NAX matrix unit or without.
    pub fn new(nax: bool) -> Self {
        Self {
            keys: RefCell::default(),
            scratch: RefCell::default(),
            nax,
        }
    }

    /// The keys, in the order first launched.
    pub fn into_keys(self) -> Vec<PipelineKey> {
        self.keys.into_inner().1
    }

    /// What the launches needed of each scratch buffer at each bucket and KV cap rung, by bucket
    /// and rung.
    pub fn scratch(&self) -> Vec<StepScratch> {
        let at = |(&(rows, cap), &needs): (&(u32, u32), &PerScratch<ScratchUse>)| StepScratch {
            rows: BucketM(rows),
            cap: MaxBlocksPerSeq(cap),
            needs,
        };
        self.scratch.borrow().iter().map(at).collect()
    }

    /// `self`'s and `other`'s needs together: each the larger.
    pub fn merge_scratch(&self, other: &Keys) {
        let mut mine = self.scratch.borrow_mut();
        for (&at, theirs) in other.scratch.borrow().iter() {
            let need = mine.entry(at).or_default();
            *need = PerScratch::from_fn(|kind| ScratchUse {
                total: need[kind].total.max(theirs[kind].total),
                rows: need[kind].rows.max(theirs[kind].rows),
            });
        }
    }

    /// Where a bake lays tensor `t`'s layer `l`: apart from every other, so a weight packed with
    /// another lies after it as it does when loaded.
    pub fn weight(t: u32, l: u32) -> u64 {
        (u64::from(t) + 1) << 48 | u64::from(l) << 36
    }

    /// Where a bake lands the logits.
    pub const LOGITS: u64 = 1 << 41;

    /// Where a bake holds the final hidden states.
    pub const HIDDEN: u64 = 1 << 42;
}

/// A model's bake: every pipeline its forward launches, keyed in the [`Keys`] given.
pub type Bake = fn(&Keys);

/// What a binary's build bakes of the forwards it runs (`scr`'s build script runs each selected
/// model's [`Bake`]): every kernel they launch, compiled, which every pool of a model with a
/// forward on Metal registers; and each model's scratch, which its pool sizes its workers' by.
/// Submitted once, by the binary.
pub struct ForwardBake {
    pub kernels: &'static [crate::tape::lowered::BakedKernel],
    pub scratch: &'static [ModelScratch],
}
inventory::collect!(ForwardBake);

/// The model's forward's scratch, as the binary's bake recorded it ([`ForwardBake`]): `None` in a
/// binary whose build baked no forward named `model`.
pub fn baked_scratch(model: &str) -> Option<&'static [StepScratch]> {
    let mut models = inventory::iter::<ForwardBake>.into_iter().flat_map(|b| b.scratch.iter());
    models.find(|m| m.model == model).map(|m| m.steps)
}

/// Where a bake's run lays what it binds — nothing runs there, every value apart: the arena (its
/// base, and its bytes), and every runtime buffer and scratch.
const BAKE_ARENA: u64 = 1 << 40;
const BAKE_RUNTIME: u64 = 1 << 39;

impl Sink for &Keys {
    fn launch(&self, d: &Dispatch<'_>, _: Fence, _: &Step) {
        let key = PipelineKey::new(d.library, d.function, d.constants.to_vec());
        let (seen, keys) = &mut *self.keys.borrow_mut();
        if seen.insert(key.clone()) {
            keys.push(key);
        }
    }

    fn runtime(&self, _: RuntimeBindingKind) -> Span {
        Span::new(BAKE_RUNTIME, 1)
    }

    fn nax(&self) -> bool {
        self.nax
    }

    fn steps(&self, view: StepView) -> impl Iterator<Item = StepView> {
        view.every()
    }

    fn scratch(&self, need: ScratchNeed, step: &Step, view: StepView) {
        let kind = match need {
            ScratchNeed::Total(kind, _) | ScratchNeed::Rows(kind, _) => kind,
        };
        let mut scratch = self.scratch.borrow_mut();
        let at = scratch.entry((step.rows, step.variant.cap.get())).or_default();
        let needs = *at;
        *at = PerScratch::from_fn(|k| match k == kind {
            true => needs[k].with(need, view),
            false => needs[k],
        });
    }
}

/// What a run is made of: the step's encoder and argument table, the pipelines, the model's weight
/// addresses and rotary tables, the step and its buffers, and the arena (its address and bytes).
pub struct RunParts<'a> {
    pub enc: &'a ProtocolObject<dyn MTL4ComputeCommandEncoder>,
    pub table: &'a ProtocolObject<dyn MTL4ArgumentTable>,
    pub cache: &'a SpecializedPipelineCache,
    pub weights: &'a [u64],
    pub rope: u64,
    pub step: Step,
    pub rt: &'a RuntimeBindings,
    /// The split attention's partials scratch: its address and bytes.
    pub partials: (u64, u64),
    /// The rope-once pre-roped K scratch: its address and bytes.
    pub roped_k: (u64, u64),
    /// The arena: its address and bytes. Each value lies at its slot's offset in it.
    pub arena: (u64, u64),
    /// Where the step holds its final hidden states: the forward writes them, its head reads them.
    pub hidden: Span,
}

/// A forward's run of model `M`: what its ops encode, onto `S`.
pub struct Run<'a, M, S = Encode<'a>> {
    /// Where the embedded rows lie, until a write lands over them.
    pub(super) embedded: Cell<u64>,
    sink: S,
    weights: &'a [u64],
    rope: u64,
    pub step: Step,
    partials: Span,
    roped_k: Span,
    arena: Span,
    hidden: Span,
    hazards: RefCell<Hazards>,
    dispatches: Cell<u32>,
    fences: Cell<u32>,
    _model: PhantomData<fn() -> M>,
}

impl<'a, M> Run<'a, M> {
    /// A run of `p`.
    pub fn new(p: RunParts<'a>) -> Self {
        let RunParts {
            enc,
            table,
            cache,
            weights,
            rope,
            step,
            rt,
            partials,
            roped_k,
            arena,
            hidden,
        } = p;
        enc.setArgumentTable(Some(table));
        let nax = crate::device::known_profile(cache.device())
            .is_some_and(|p| crate::targets::is_nax_capable(p.generation));
        let sink = Encode {
            enc,
            table,
            cache,
            rt,
            nax,
        };
        Self::of(sink, weights, rope, step, (partials, roped_k), arena, hidden)
    }
}

impl<'a, M> Run<'a, M, &'a Keys> {
    /// A bake's run of a step `step` of the model whose weights lie at `weights`: what it launches
    /// keyed in `keys`.
    pub fn baking(keys: &'a Keys, weights: &'a [u64], step: Step) -> Self {
        let scratch = (BAKE_RUNTIME, 1);
        Self::of(keys, weights, BAKE_RUNTIME, step, (scratch, scratch), (BAKE_ARENA, 1), Span::new(Keys::HIDDEN, 1))
    }
}

impl<'a, M, S: Sink> Run<'a, M, S> {
    fn of(
        sink: S,
        weights: &'a [u64],
        rope: u64,
        step: Step,
        (partials, roped_k): ((u64, u64), (u64, u64)),
        arena: (u64, u64),
        hidden: Span,
    ) -> Self {
        Self {
            sink,
            weights,
            rope,
            step,
            partials: Span::new(partials.0, partials.1),
            roped_k: Span::new(roped_k.0, roped_k.1),
            arena: Span::new(arena.0, arena.1),
            hidden,
            hazards: RefCell::default(),
            dispatches: Cell::new(0),
            fences: Cell::new(0),
            embedded: Cell::new(0),
            _model: PhantomData,
        }
    }

    /// Whether the device has the NAX matrix unit: the body its dense GEMMs run.
    pub fn has_nax(&self) -> bool {
        self.sink.nax()
    }

    /// The runtime buffer `kind`'s address and bytes.
    pub fn runtime(&self, kind: RuntimeBindingKind) -> Span {
        self.sink.runtime(kind)
    }

    /// The step, as the kernels' declarations read it.
    pub fn view(&self) -> StepView {
        self.step.view()
    }

    /// The steps a kernel is chosen for ([`Sink::steps`]).
    pub fn steps(&self) -> impl Iterator<Item = StepView> {
        self.sink.steps(self.view())
    }

    /// What a launch chosen for `view` needs of a scratch buffer ([`Sink::scratch`]).
    pub fn scratch(&self, need: ScratchNeed, view: StepView) {
        self.sink.scratch(need, &self.step, view);
    }

    /// The split attention's partials.
    pub fn partials(&self) -> Span {
        self.partials
    }

    /// The rope-once pre-roped K.
    pub fn roped_k(&self) -> Span {
        self.roped_k
    }

    /// The rotary tables' address.
    pub fn rope(&self) -> u64 {
        self.rope
    }

    /// The dispatches and fences encoded.
    pub fn counts(&self) -> (u32, u32) {
        (self.dispatches.get(), self.fences.get())
    }

    /// The run as a step of `R` rows: what a forward's body runs on ([`OnRows`]).
    pub fn rows<R>(&self) -> OnRows<'_, 'a, M, S, R> {
        OnRows {
            run: self,
            _rows: PhantomData,
        }
    }

    /// Value `f` stored: every level of its chain encoded. Its span.
    fn ready<F: Form>(&self, f: &mut F) -> Span {
        for level in Level::up_to(F::DEPTH) {
            f.wave(self, level);
        }
        f.span()
    }

    /// Whether `p` holds the step's embedded rows: nothing written there since.
    fn is_embedded(&self, p: Span) -> bool {
        p.start == self.embedded.get()
    }

    /// Launch declared kernel `d`: its fence, then it.
    pub fn dispatch(&self, d: Dispatch<'_>) {
        let reads: Vec<Span> = d.buffers.iter().map(|b| b.1).collect();
        let writes: Vec<Span> = (d.buffers.iter()).filter(|b| b.2).map(|b| b.1).collect();
        let fence = self.hazards.borrow_mut().fence(&reads, &writes);
        if fence != Fence::None {
            self.fences.set(self.fences.get() + 1);
        }
        self.sink.launch(&d, fence, &self.step);
        self.dispatches.set(self.dispatches.get() + 1);
        // A write over the embedded rows leaves them there no longer.
        let embedded = Span::new(self.embedded.get(), 1);
        if writes.iter().any(|w| w.overlaps(embedded)) {
            self.embedded.set(0);
        }
    }

    // ── What the emitted body calls on its run. ──

    /// Pass a local's value on.
    pub fn bind<A>(&self, _id: u32, value: A) -> A {
        value
    }

    /// Pass a tuple on.
    pub fn bind_tuple<const N: usize, A>(&self, _ids: [u32; N], value: A) -> A {
        value
    }

    /// Pass a nested value on.
    pub fn nested<A>(&self, _target: u32, _n: u32, value: A) -> A {
        value
    }

    /// Weight `decl` at `layer`.
    pub fn weight<W: FromAddr>(&self, _id: u32, layer: Option<u32>, decl: Decl<W>) -> W {
        W::from_addr(self.weights[(decl.slot + layer.unwrap_or(0)) as usize])
    }

    /// Layer `layer`'s KV cache.
    pub fn indexed(&self, _of: KvCache, layer: u32) -> KvLayer {
        KvLayer(layer)
    }

    /// The loop from `start` to `End`.
    pub fn range<End: Dim>(&self, start: u32) -> std::ops::Range<u32> {
        start..End::N
    }

    /// `layer % D == R` (`!=` when `!eq`).
    pub fn modulo<D: Dim, R: Dim>(&self, layer: u32, eq: bool) -> bool {
        (layer % D::N == R::N) == eq
    }

    /// `layer < B`.
    pub fn less<B: Dim>(&self, layer: u32) -> bool {
        layer < B::N
    }

    /// Whether `layer` is one of `set`.
    pub fn in_lits(&self, set: &[u32], layer: u32) -> bool {
        set.contains(&layer)
    }

    /// Whether `layer` is in the model's layer set `S`.
    pub fn in_set<L: LayerSet>(&self, layer: u32) -> bool {
        L::LAYERS.contains(&layer)
    }

    /// An `if`: the arm `cond` takes.
    pub fn branch<R>(
        &self,
        cond: bool,
        then_arm: impl FnOnce() -> R,
        else_arm: impl FnOnce() -> R,
    ) -> R {
        if cond { then_arm() } else { else_arm() }
    }
}

/// Encode one step of a bucket's rows: the forward over `RunParts`, its logits landed at the
/// address given; its dispatches and fences.
pub type StepFn = fn(RunParts<'_>, u64) -> (u32, u32);

/// What a bucket's step plays: the whole forward, or its head over final hidden states the caller
/// hands in ([`RunParts::hidden`]) — a prompt's rows, scored for `prompt_logprobs`.
#[derive(Clone, Copy)]
pub struct Plays {
    pub step: StepFn,
    pub head: StepFn,
}

impl Plays {
    /// What a forward asked for `reads` plays: the whole forward for its outputs, and for its
    /// cache writes or its result alone, both of which it writes (a tape prunes its play to what
    /// is read, a forward does not); its head for the logits of hidden rows it is handed; nothing
    /// for a drafter's rings rebuilt, which a forward holds none of.
    pub fn of(self, reads: crate::interpreter::metal::ForwardReads) -> Option<StepFn> {
        use crate::interpreter::metal::ForwardReads as R;
        match reads {
            R::Outputs | R::CacheWrites | R::Result => Some(self.step),
            R::LmHead => Some(self.head),
            R::Rebuild => None,
        }
    }
}

/// A bucket's forward: its rows, its plays, and what a worker holds for it — the bytes of the
/// arena its values are placed in ([`Arena`]) and of its hidden rows ([`Model::HIDDEN`]).
#[derive(Clone, Copy)]
pub struct StepRow {
    pub(crate) rows: u32,
    pub(crate) plays: Plays,
    pub(crate) arena: u64,
    pub(crate) hidden: u64,
}

impl StepRow {
    /// Model `M`'s step at `R` rows, `plays` its.
    pub const fn of<M: Model, R: Dim>(plays: Plays) -> Self {
        Self {
            rows: R::N,
            plays,
            arena: <Arena<M, R> as Bytes>::BYTES,
            hidden: <HiddenRows<M, R> as Bytes>::BYTES,
        }
    }
}

/// A model's forward on Metal, bound at load: its tensors' addresses and its rotary tables'.
pub struct Binds {
    pub addrs: Vec<u64>,
    pub rope: u64,
}

/// What a pool reads of a model's forward on Metal: its name (what its bake is registered by,
/// [`baked_scratch`]), its step at each bucket's rows, the KV cap rungs a step runs at, and the
/// weight bytes a step reads.
#[derive(Clone, Copy)]
pub struct ForwardRungs {
    pub model: &'static str,
    pub steps: &'static [StepRow],
    pub caps: &'static [MaxBlocksPerSeq],
    pub weights: crate::tape::step::WeightBytes,
}

/// A model whose forward Metal runs: implemented by every model's emission, its
/// [`Forward::RUNGS`] and [`Forward::binds`] `Some` where its carrier's ops are all [`ops`]'.
pub trait Forward: crate::interpreter::metal::BindSources {
    /// Its forward's rungs.
    const RUNGS: Option<ForwardRungs> = None;

    /// The forward's binds, its rotary tables `rope`'s.
    fn binds(&self, rope: &Self::RopeTables) -> Option<Binds> {
        let _ = rope;
        None
    }
}

impl<M: Model, S: Sink> Run<'_, M, S> {
    /// The step's inputs at `T` rows.
    pub fn inputs<T>(&self) -> Inputs<T> {
        Inputs {
            input_ids: Tokens::at(self.runtime(RuntimeBindingKind::InputIds).start),
            positions: Tokens::at(self.runtime(RuntimeBindingKind::Positions).start),
            rotary: Rotary,
            kv_cache: KvCache,
            block_table: BlockTable,
        }
    }

    /// Land the forward's result `out`, its lm_head GEMM, at `at`: the GEMM writes there, the
    /// step's sampled rows then gathered to the front.
    pub fn land<T: Dim, D: Dim, X: Form>(&self, out: Act<T, D, Gemm<X>>, at: u64) {
        let mut g = out.form;
        g.out = Some(Span::new(at, Act::<T, D>::BYTES));
        self.ready(&mut g);
        ops::gather_sampled_rows::<M, T, D, S>(self, at);
    }
}
