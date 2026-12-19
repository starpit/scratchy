// SPDX-License-Identifier: Apache-2.0
//! A model's forward, run on Metal: the carrier's own program (the macro splices its typed body,
//! [`scratchy_forward_compiler_macro::forward_parts`], into each model's module), its ops this
//! module's, each encoding the kernels it runs straight onto the step's MTL4 compute encoder.
//!
//! Every shape is a constant of the model ([`Dim`]): a kernel's constants, its grid and the bytes
//! each value takes are known at the call. What the run holds is what a step binds: the encoder,
//! one argument table it rewrites per dispatch (MTL4 snapshots a table's addresses at each
//! dispatch), the model's weight addresses, its arena and the step's runtime buffers.

pub mod kernels;
pub mod ops;

use std::cell::{Cell, RefCell};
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
use crate::tape::lowered::{Fence, MScaling};
use crate::tape::lowered::RuntimeBindingKind;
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

/// An activation: `T` rows of `D` bf16 features, in its [`Place`].
pub struct Act<T, D> {
    place: Rc<Place>,
    _shape: PhantomData<(T, D)>,
}
impl<T, D> Clone for Act<T, D> {
    fn clone(&self) -> Self {
        Self::of(self.place.clone())
    }
}
impl<T, D> Act<T, D> {
    fn of(place: Rc<Place>) -> Self {
        Self {
            place,
            _shape: PhantomData,
        }
    }
}
impl<T: Dim, D: Dim> Act<T, D> {
    /// Its bytes.
    pub const BYTES: u64 = T::N as u64 * D::N as u64 * ACT_BYTES;
    /// The value at `addr`, held elsewhere.
    pub fn at(addr: u64) -> Self {
        Self::of(Rc::new(Place {
            addr: Cell::new(addr),
            bytes: Self::BYTES,
            arena: None,
        }))
    }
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
        self.clone()
    }
}

/// Where a value lies: fixed (a buffer the run does not own), or the arena's — taken when the
/// value is first written, given back when its last holder drops it.
pub struct Place {
    addr: Cell<u64>,
    bytes: u64,
    arena: Option<Rc<RefCell<Arena>>>,
}
impl Place {
    /// Its bytes, as a span the hazards read: placed.
    fn span(&self) -> Span {
        let addr = self.addr.get();
        assert!(addr != 0, "a value is placed by the op writing it");
        Span::new(addr, self.bytes)
    }
}
impl Drop for Place {
    fn drop(&mut self) {
        if let Some(arena) = &self.arena
            && self.addr.get() != 0
        {
            arena.borrow_mut().give(self.addr.get(), self.bytes);
        }
    }
}

/// The arena's free bytes, first fit: each free range `[start, end)` of offsets, in order.
pub struct Arena {
    base: u64,
    free: Vec<(u64, u64)>,
    peak: u64,
}
impl Arena {
    fn new(base: u64, bytes: u64) -> Self {
        Self {
            base,
            free: vec![(0, bytes)],
            peak: 0,
        }
    }
    /// `bytes`, 256-aligned: the lowest free range they fit.
    fn take(&mut self, bytes: u64) -> u64 {
        let i = (self.free.iter())
            .position(|&(s, e)| e - s >= bytes)
            .expect("the arena holds the forward's live values");
        let (s, e) = self.free[i];
        match e - s == bytes {
            true => _ = self.free.remove(i),
            false => self.free[i].0 = s + bytes,
        }
        self.peak = self.peak.max(s + bytes);
        self.base + s
    }
    /// `bytes` at `at` free again, merged with the ranges they meet.
    fn give(&mut self, at: u64, bytes: u64) {
        let (s, e) = (at - self.base, at - self.base + bytes);
        let i = self.free.partition_point(|&(fs, _)| fs < s);
        self.free.insert(i, (s, e));
        if i + 1 < self.free.len() && self.free[i + 1].0 == e {
            self.free[i].1 = self.free.remove(i + 1).1;
        }
        if i > 0 && self.free[i - 1].1 == s {
            self.free[i - 1].1 = self.free.remove(i).1;
        }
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

/// What a model's ops read of it: constants of the model.
pub trait Model {
    /// Its facts: its dtypes, its norms' epsilon and gain offset.
    const FACTS: ModelFacts;
    /// The attention's softmax scale.
    const SCALE: f32;
    /// A KV page's tokens.
    const PAGE: u32;
}

/// One dispatch: its pipeline, grid, bindings (`(index, address)`), and what it reads and writes.
pub struct Launch<'k> {
    pub library: &'static str,
    pub function: &'static str,
    pub constants: &'k [ConstantValue],
    pub threadgroups: (u32, u32, u32),
    pub threads: (u32, u32, u32),
    pub binds: &'k [(u8, u64)],
    pub reads: &'k [Span],
    pub writes: &'k [Span],
    /// The grid's axis scaled to the step's live rows (and the one set to its sequences), as the
    /// tape's command scales it.
    pub scaling: Option<MScaling>,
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
    pub arena: (u64, u64),
}

/// A forward's run of model `M`: what its ops encode onto.
pub struct Run<'a, M> {
    /// Where the embedded rows lie, until a write lands over them.
    pub(super) embedded: Cell<u64>,
    enc: &'a ProtocolObject<dyn MTL4ComputeCommandEncoder>,
    table: &'a ProtocolObject<dyn MTL4ArgumentTable>,
    cache: &'a SpecializedPipelineCache,
    weights: &'a [u64],
    rope: u64,
    pub step: Step,
    rt: &'a RuntimeBindings,
    partials: Span,
    roped_k: Span,
    arena: Rc<RefCell<Arena>>,
    hazards: RefCell<Hazards>,
    /// Each value a pending sum lands in, and the value it adds there: `add` defers to the norm
    /// that reads it (its fused add-norm writes the sum in place).
    pending: RefCell<Vec<(Rc<Place>, Rc<Place>)>>,
    /// The kernels not yet encoded, in the order they were deferred: each encoded when a reader
    /// needs its value — or fused, by the reader that can (a gated MLP's product).
    lazy: RefCell<Vec<Lazy>>,
    dispatches: Cell<u32>,
    fences: Cell<u32>,
    has_nax: bool,
    _model: PhantomData<fn() -> M>,
}

/// A kernel not yet encoded: the value it reads, the value it writes (placed when it is), and
/// what it is.
pub struct Lazy {
    x: Rc<Place>,
    out: Rc<Place>,
    kind: LazyKind,
}
/// What a deferred kernel is, its model's facts already read.
enum LazyKind {
    /// `x · w`.
    Gemm {
        w: u64,
        facts: kernels::GemmFacts,
        /// Whether its reader takes `silu` of it.
        silu: bool,
    },
    /// Each row of `x` RMS-normalized by gain `w`.
    Norm { w: u64, facts: kernels::RmsnormFacts },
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
        } = p;
        enc.setArgumentTable(Some(table));
        Self {
            enc,
            table,
            cache,
            weights,
            rope,
            step,
            rt,
            partials: Span::new(partials.0, partials.1),
            roped_k: Span::new(roped_k.0, roped_k.1),
            arena: Rc::new(RefCell::new(Arena::new(arena.0, arena.1))),
            hazards: RefCell::default(),
            pending: RefCell::default(),
            lazy: RefCell::default(),
            dispatches: Cell::new(0),
            fences: Cell::new(0),
            embedded: Cell::new(0),
            has_nax: crate::device::known_profile(cache.device())
                .is_some_and(|p| crate::targets::is_nax_capable(p.generation)),
            _model: PhantomData,
        }
    }

    /// Whether the device has the NAX matrix unit: the body its dense GEMMs run.
    pub fn has_nax(&self) -> bool {
        self.has_nax
    }

    /// The runtime buffer `kind`'s address and bytes.
    pub fn runtime(&self, kind: RuntimeBindingKind) -> Span {
        let b = self.rt.buffer_for(kind);
        Span::new(b.gpuAddress(), b.length() as u64)
    }

    /// The split attention's partials.
    pub fn partials(&self) -> Span {
        self.partials
    }

    /// The rope-once pre-roped K.
    pub fn roped_k(&self) -> Span {
        self.roped_k
    }

    /// Defer a kernel.
    fn defer(&self, k: Lazy) {
        self.lazy.borrow_mut().push(k);
    }

    /// The deferred kernel writing `out`, taken.
    fn take_lazy(&self, out: &Rc<Place>) -> Option<Lazy> {
        let mut l = self.lazy.borrow_mut();
        let i = l.iter().position(|k| Rc::ptr_eq(&k.out, out))?;
        Some(l.remove(i))
    }

    /// Mark the deferred GEMM writing `out` as read through `silu`; whether one was.
    fn silu_lazy(&self, out: &Rc<Place>) -> bool {
        let mut l = self.lazy.borrow_mut();
        let gemm = l.iter_mut().find(|k| Rc::ptr_eq(&k.out, out));
        match gemm.map(|k| &mut k.kind) {
            Some(LazyKind::Gemm { silu, .. }) if !*silu => {
                *silu = true;
                true
            }
            _ => false,
        }
    }

    /// The rotary tables' address.
    pub fn rope(&self) -> u64 {
        self.rope
    }

    /// The dispatches and fences encoded, and the arena's peak bytes.
    pub fn counts(&self) -> (u32, u32, u64) {
        let peak = self.arena.borrow().peak;
        (self.dispatches.get(), self.fences.get(), peak)
    }

    /// A fresh activation, placed in the arena by the op that writes it.
    pub fn act<T: Dim, D: Dim>(&self) -> Act<T, D> {
        Act::of(Rc::new(Place {
            addr: Cell::new(0),
            bytes: Act::<T, D>::BYTES.next_multiple_of(256),
            arena: Some(self.arena.clone()),
        }))
    }

    /// `p`'s address, placing it if it is not yet: what the op writing it binds.
    fn place(&self, p: &Place) -> u64 {
        if p.addr.get() == 0 {
            p.addr.set(self.arena.borrow_mut().take(p.bytes));
        }
        p.addr.get()
    }

    /// Encode declared kernel launch `d`.
    pub fn dispatch(&self, d: Dispatch<'_>) {
        let binds: Vec<(u8, u64)> = d.buffers.iter().map(|&(i, s, _)| (i, s.start)).collect();
        let reads: Vec<Span> = d.buffers.iter().map(|b| b.1).collect();
        let writes: Vec<Span> = (d.buffers.iter()).filter(|b| b.2).map(|b| b.1).collect();
        self.launch(Launch {
            library: d.library,
            function: d.function,
            constants: d.constants,
            threadgroups: d.threadgroups,
            threads: d.threads,
            binds: &binds,
            reads: &reads,
            writes: &writes,
            scaling: d.scaling,
        });
    }

    /// Encode `l`: its fence, its pipeline, its bindings, its dispatch.
    pub fn launch(&self, l: Launch<'_>) {
        let fence = self.hazards.borrow_mut().fence(l.reads, l.writes);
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
            self.fences.set(self.fences.get() + 1);
        }
        let key = PipelineKey::new(l.library, l.function, l.constants.to_vec());
        let pipeline = (self.cache.get_or_build(&key))
            .unwrap_or_else(|e| panic!("{}::{}: {e}", l.library, l.function));
        let (tpt, cap) = (
            l.threads.0 * l.threads.1 * l.threads.2,
            pipeline.maxTotalThreadsPerThreadgroup(),
        );
        assert!(
            tpt as usize <= cap,
            "{}: {tpt} threads per threadgroup past its pipeline's {cap}",
            l.function
        );
        self.enc.setComputePipelineState(&pipeline);
        for &(index, addr) in l.binds {
            // SAFETY: `addr` is a resident buffer's device address the step binds.
            unsafe { self.table.setAddress_atIndex(addr, index as usize) };
        }
        let size = |(w, h, d): (u32, u32, u32)| MTLSize {
            width: w as usize,
            height: h as usize,
            depth: d as usize,
        };
        let grid = crate::interpreter::metal::worker::scale_tg_for_num_tokens(
            size(l.threadgroups),
            l.scaling,
            self.step.facts,
        );
        self.enc
            .dispatchThreadgroups_threadsPerThreadgroup(grid, size(l.threads));
        self.dispatches.set(self.dispatches.get() + 1);
        // A write over the embedded rows leaves them there no longer.
        let embedded = Span::new(self.embedded.get(), 1);
        if l.writes.iter().any(|w| w.overlaps(embedded)) {
            self.embedded.set(0);
        }
    }

    /// The pending addend of the sum landing in `x`, taken.
    fn take_pending<T, D>(&self, x: &Act<T, D>) -> Option<Act<T, D>> {
        let mut p = self.pending.borrow_mut();
        let i = p.iter().position(|(at, _)| Rc::ptr_eq(at, &x.place))?;
        Some(Act::of(p.swap_remove(i).1))
    }

    /// `addend` is to be added to `x`, by whichever op reads it first.
    fn defer_add<T, D>(&self, x: &Act<T, D>, addend: Act<T, D>) {
        self.pending
            .borrow_mut()
            .push((x.place.clone(), addend.place));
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
    pub fn in_set<S: LayerSet>(&self, layer: u32) -> bool {
        S::LAYERS.contains(&layer)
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
/// address given; its dispatches, fences and arena peak.
pub type StepFn = fn(RunParts<'_>, u64) -> (u32, u32, u64);

/// A model's forward on Metal, bound at load: its tensors' addresses, its rotary tables', and its
/// step at each bucket's rows.
pub struct Binds {
    pub addrs: Vec<u64>,
    pub rope: u64,
    /// Each bucket's rows and its step.
    pub steps: &'static [(u32, StepFn)],
}

impl Binds {
    /// The step of a bucket of `rows` rows, on a device whose GPU has the NAX matrix unit when
    /// `nax`: past a verify-sized bucket, the prefill attention is NAX's.
    pub fn step(&self, rows: u32, nax: bool) -> Option<StepFn> {
        let prefill = rows > crate::op_abi::METAL_VERIFY_ROWS;
        (self.steps.iter())
            .find(|(m, _)| *m == rows)
            .filter(|_| nax || !prefill)
            .map(|(_, f)| *f)
    }
}

/// A model whose forward Metal runs: implemented by every model's emission, its
/// [`Forward::binds`] `Some` where its carrier's ops are all [`ops`]'.
pub trait Forward: crate::interpreter::metal::BindSources {
    /// The forward's binds, its rotary tables `rope`'s.
    fn binds(&self, rope: &Self::RopeTables) -> Option<Binds> {
        let _ = rope;
        None
    }
}

impl<M: Model> Run<'_, M> {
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

    /// Land the forward's result `out` at `at`: its deferred GEMM writes there, the step's
    /// sampled rows then gathered to the front.
    pub fn land<T: Dim, D: Dim>(&self, out: Act<T, D>, at: u64) {
        let mut k = (self.take_lazy(&out.place))
            .expect("a forward's result is its lm_head GEMM, not yet encoded");
        k.out = Act::<T, D>::at(at).place;
        self.encode(k);
        ops::gather_sampled_rows::<M, T, D>(self, at);
    }
}
