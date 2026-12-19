// SPDX-License-Identifier: Apache-2.0
//! SHAPES AS RUST TYPES: the op signatures as generic Rust functions, and every carrier the
//! typed-Rust emit pass (`typed_emit.rs`, run by the build script) turned into a Rust function over them.
//!
//! A dim is a type: a config bound is a marker named for it (`HeadDim` for `head_dim`), a product
//! is [`Mul`] in the one canonical order [`canonical_mul`] writes. An activation is [`Act<T, D>`]:
//! `T` rows (the token axis) of `D` features. A weight is [`W1`]/[`W2`] at the shape its arch's
//! `weights.json` declares. So `gemm(x: Act<T, K>, w: W2<K, N>) -> Act<T, N>` is the law
//! `x`'s last dim equals `w`'s first, and rustc checks it where a carrier calls it: a shape error
//! in a carrier is a type error at the generated line, which names the carrier's file and line.
//!
//! A weight bundle the DSL passes whole to one op (a MoE's experts, a recurrent mixer's weights)
//! is its roles, each a [`W1`]/[`W2`]/[`W3`] at its shape `bundles::derive` derives, passed to its
//! kind's constructor ([`ops::routed_experts`], [`ops::mamba2_mixer`], …): the constructor's
//! signature relates the roles to each other, and the op's to its activations.
//!
//! The emitted functions also RUN: [`Trace`] records the shape each binding's, weight's and nested
//! value's type states. That record ([`traced`]) is the carrier's shapes, symbolic in its config's
//! bounds, and every later pass reads it: rustc's type checker is the one shape checker.

use std::collections::HashMap;
use std::marker::PhantomData;

use crate::classified::{LocalId, WeightId};
use crate::dim::{Dim, canonical_add, canonical_mul};

/// A dim as a type: the symbolic [`Dim`] it stands for.
pub trait DimType {
    /// The dim.
    fn dim() -> Dim;
}

/// A config bound as a type: the bound's name.
pub trait Bound {
    /// The config's name for it.
    const NAME: &'static str;
}

/// The marker types of config bounds, each `Name => "config_name"`.
macro_rules! bounds {
    ($($marker:ident => $name:literal),* $(,)?) => {$(
        #[doc = concat!("The `", $name, "` config bound, as a type.")]
        pub enum $marker {}
        impl Bound for $marker {
            const NAME: &'static str = $name;
        }
        impl DimType for $marker {
            fn dim() -> Dim {
                Dim::Bound(<Self as Bound>::NAME.to_string())
            }
        }
    )*};
}

/// The product `A · B`. Products are written in [`canonical_mul`]'s order, so equal products are
/// equal types.
pub struct Mul<A, B>(PhantomData<(A, B)>);

impl<A: DimType, B: DimType> DimType for Mul<A, B> {
    fn dim() -> Dim {
        canonical_mul(vec![A::dim(), B::dim()])
    }
}

/// The quotient `A / B` (a vision merge's rows: the patches over the merge factor).
pub struct Div<A, B>(PhantomData<(A, B)>);

impl<A: DimType, B: DimType> DimType for Div<A, B> {
    fn dim() -> Dim {
        Dim::Div(Box::new(A::dim()), Box::new(B::dim()))
    }
}

/// The floor quotient `A // B`: a remainder dropped (an arch.json `//`).
pub struct FloorDiv<A, B>(PhantomData<(A, B)>);

impl<A: DimType, B: DimType> DimType for FloorDiv<A, B> {
    fn dim() -> Dim {
        Dim::FloorDiv(Box::new(A::dim()), Box::new(B::dim()))
    }
}

/// The sum `A + B`: a packed projection's width, its parts side by side. Sums are written in
/// [`canonical_add`]'s order, so equal sums are equal types.
pub struct Add<A, B>(PhantomData<(A, B)>);

impl<A: DimType, B: DimType> DimType for Add<A, B> {
    fn dim() -> Dim {
        canonical_add(vec![A::dim(), B::dim()])
    }
}

/// A sum written in its parts' order (`Add<A, B>`), as [`canonical_add`] orders `A` before `B`.
pub enum InOrder {}

/// A sum written in its parts' reverse order (`Add<B, A>`), as [`canonical_add`] orders `B`
/// before `A`.
pub enum Reversed {}

/// `Self` is the sum of exactly `A` and `B`, its parts in `Order` ([`InOrder`] or [`Reversed`]):
/// the law a split's source states. A sum is written in [`canonical_add`]'s order, which need not
/// be the split's, so the order is a parameter of the law rather than a second sum type.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not the sum of `{A}` and `{B}`",
    label = "a split's source is exactly its two parts side by side"
)]
pub trait SumOf<A, B, Order> {}

impl<A, B> SumOf<A, B, InOrder> for Add<A, B> {}

impl<A, B> SumOf<A, B, Reversed> for Add<B, A> {}

/// A literal dim, `N`.
pub enum Lit<const N: u64> {}

impl<const N: u64> DimType for Lit<N> {
    fn dim() -> Dim {
        Dim::Lit(N)
    }
}

/// A read of a local the body reads again (`l.share()`): a shape is the value itself.
pub trait Share {
    fn share(&self) -> Self;
}
impl<X: Copy> Share for X {
    fn share(&self) -> Self {
        *self
    }
}

/// What an op returns: a value of its type, which is all the shape check needs of it.
pub trait Fresh: Sized {
    /// A value of the type.
    fn fresh() -> Self;
}

impl<A: Fresh, B: Fresh> Fresh for (A, B) {
    fn fresh() -> Self {
        (A::fresh(), B::fresh())
    }
}

impl<A: Fresh, B: Fresh, C: Fresh> Fresh for (A, B, C) {
    fn fresh() -> Self {
        (A::fresh(), B::fresh(), C::fresh())
    }
}

/// The opaque values: no shape.
macro_rules! opaque {
    ($($(#[$m:meta])* $t:ident),* $(,)?) => {$(
        $(#[$m])*
        #[derive(Clone, Copy)]
        pub struct $t;
        impl Fresh for $t {
            fn fresh() -> Self {
                Self
            }
        }
    )*};
}

opaque! {
    /// A scalar operand (a literal, `sqrt(<bound>)`, a config scalar): no shape.
    Scalar,
    /// The rotary tables: opaque to shapes.
    Rotary,
    /// One layer's KV cache: opaque to shapes.
    KvCache,
    /// The paged block table: opaque to shapes.
    BlockTable,
    /// A vision forward's per-image sequence boundaries: opaque to shapes.
    CuSeqlens,
    /// A vision forward's longest image sequence: opaque to shapes.
    MaxSeqlen,
    /// A row permutation (a windowed vision tower's window order, or its inverse): opaque to
    /// shapes, as its gather keeps the rows' shape.
    RowIndex,
}

/// Phantom values are copies whatever their parameters: a shape handle holds no data.
macro_rules! phantom_copy {
    ($($t:ident<$($p:ident),*>),* $(,)?) => {$(
        impl<$($p),*> Clone for $t<$($p),*> {
            fn clone(&self) -> Self {
                *self
            }
        }
        impl<$($p),*> Copy for $t<$($p),*> {}
        impl<$($p),*> Fresh for $t<$($p),*> {
            fn fresh() -> Self {
                Self(PhantomData)
            }
        }
    )*};
}

/// An activation: `T` rows of `D` features each. `F` is the form a target's value takes (the
/// body annotates a regrouping's shape alone, `Act<_, _, _>`); a shape's is `()`.
pub struct Act<T, D, F = ()>(PhantomData<(T, D, F)>);
/// One index per row: `[T]` (token ids, positions).
pub struct Tokens<T>(PhantomData<T>);
/// A rank-1 weight `[D]`.
pub struct W1<D>(PhantomData<D>);
/// A rank-2 weight `[K, N]`.
pub struct W2<K, N>(PhantomData<(K, N)>);
/// An expert bank `[E, K, N]`: `E` experts' `[K, N]` weights.
pub struct W3<E, K, N>(PhantomData<(E, K, N)>);

phantom_copy!(Act<T, D>, Tokens<T>, W1<D>, W2<K, N>, W3<E, K, N>);

/// A weight bundle, typed by its roles (derived: `bundles::derive`): routed experts over the
/// residual width `D` (the input their router reads and their weighted sum's width).
pub struct Experts<D>(PhantomData<D>);
/// Routed experts whose router reads width `H` and whose banks run at width `L` (a latent MoE's
/// latent; `L = H` for one that runs on its input).
pub struct LatentExperts<H, L>(PhantomData<(H, L)>);
/// A router of its own over `E` experts, reading width `D`.
pub struct ScaledRouter<D, E>(PhantomData<(D, E)>);
/// `E` unrouted expert banks over width `D`.
pub struct ExpertBank<D, E>(PhantomData<(D, E)>);
/// A SwiGLU MLP over width `D` (a shared expert).
pub struct Swiglu<D>(PhantomData<D>);
/// `E` experts' biases over inner width `I` and output width `D`.
pub struct ExpertBiases<E, I, D>(PhantomData<(E, I, D)>);
/// A Gated-DeltaNet mixer's weights: a conv over `C` channels, `Hv` value heads of width `Vd`.
pub struct GdnMixer<C, Hv, Vd>(PhantomData<(C, Hv, Vd)>);
/// A Mamba-2 mixer's weights: a conv over `C` channels, `Nh` heads, inner width `Di`.
pub struct MambaMixer<C, Di, Nh>(PhantomData<(C, Di, Nh)>);

phantom_copy!(
    Experts<D>,
    LatentExperts<H, L>,
    ScaledRouter<D, E>,
    ExpertBank<D, E>,
    Swiglu<D>,
    ExpertBiases<E, I, D>,
    GdnMixer<C, Hv, Vd>,
    MambaMixer<C, Di, Nh>,
);

/// Routed experts a block of width `D` runs on its input: SwiGLU experts at `D`, or un-gated ones
/// whose banks run at the router's width.
pub trait RoutedAt<D> {}
impl<D> RoutedAt<D> for Experts<D> {}
impl<D> RoutedAt<D> for LatentExperts<D, D> {}



/// A value whose type states a shape.
pub trait Traced {
    /// The shape its type states.
    fn shape() -> Vec<Dim>;
}

impl<T: DimType, D: DimType> Traced for Act<T, D> {
    fn shape() -> Vec<Dim> {
        vec![T::dim(), D::dim()]
    }
}

impl<T: DimType> Traced for Tokens<T> {
    fn shape() -> Vec<Dim> {
        vec![T::dim()]
    }
}

impl<D: DimType> Traced for W1<D> {
    fn shape() -> Vec<Dim> {
        vec![D::dim()]
    }
}

impl<K: DimType, N: DimType> Traced for W2<K, N> {
    fn shape() -> Vec<Dim> {
        vec![K::dim(), N::dim()]
    }
}

impl<E: DimType, K: DimType, N: DimType> Traced for W3<E, K, N> {
    fn shape() -> Vec<Dim> {
        vec![E::dim(), K::dim(), N::dim()]
    }
}

/// A tuple of traced values, bound to as many locals.
pub trait TracedTuple<const N: usize> {
    /// Each element's shape, in order.
    fn shapes() -> [Vec<Dim>; N];
}

impl<A: Traced, B: Traced> TracedTuple<2> for (A, B) {
    fn shapes() -> [Vec<Dim>; 2] {
        [A::shape(), B::shape()]
    }
}

impl<A: Traced, B: Traced, C: Traced> TracedTuple<3> for (A, B, C) {
    fn shapes() -> [Vec<Dim>; 3] {
        [A::shape(), B::shape(), C::shape()]
    }
}

/// A scalar operand, as its carrier states it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScalarArg {
    /// A literal.
    Lit(f64),
    /// `sqrt(<bound>)`, bf16-rounded when `bf16`.
    SqrtBound { name: &'static str, bf16: bool },
    /// A config scalar, or its reciprocal.
    Config { name: &'static str, recip: bool },
}

/// A run of an emitted carrier: the shapes it states (every local it binds, every weight it reads,
/// and every value an expression computes inside a statement — a nested call, an elementwise
/// product).
#[derive(Default)]
pub struct Trace {
    shapes: std::cell::RefCell<Shapes>,
}

/// [`Trace`]'s record.
#[derive(Debug, Default, Clone)]
pub struct Shapes {
    /// Each local's shape.
    pub locals: HashMap<LocalId, Vec<Dim>>,
    /// Each weight's, as its type declares it.
    pub weights: HashMap<WeightId, Vec<Dim>>,
    /// Each nested value's: keyed by the statement's (first) target and the value's place among the
    /// statement's nested values, in the order they are computed (an operand before its user).
    pub nested: HashMap<(LocalId, u32), Vec<Dim>>,
    /// The program it was emitted from: each of its locals' names, by `LocalId`. The trace is keyed
    /// by those ids, so a reader holds the same program ([`Self::locals_of`]).
    pub program: Vec<String>,
}

impl Shapes {
    /// Whether `names` (each local's name, by `LocalId`) are the program the trace was emitted
    /// from: its ids mean the same locals.
    pub fn locals_of<S: AsRef<str>>(&self, names: &[S]) -> bool {
        self.program.len() == names.len()
            && (self.program.iter())
                .zip(names)
                .all(|(a, b)| a == b.as_ref())
    }
}

/// The shape check's answer to an `if`'s predicate: both arms run, as the layer each takes
/// changes no shape.
#[derive(Clone, Copy)]
pub struct BothArms;

impl Trace {
    /// Layer `layer`'s part of input `of` (`kv_cache[layer]`): its shape, the input's.
    pub fn indexed<A>(&self, of: A, _layer: u32) -> A {
        of
    }

    /// The scalar `s`: no shape.
    pub fn scalar(&self, _s: ScalarArg) -> Scalar {
        Scalar
    }

    /// The run an op computing value `V` runs on: the trace, which places no value.
    pub fn at<const V: u32>(&self) -> &Self {
        self
    }

    /// Record `value`'s shape as local `id`'s, and pass it on.
    pub fn bind<A: Traced>(&self, id: u32, value: A) -> A {
        self.shapes
            .borrow_mut()
            .locals
            .insert(LocalId(id), A::shape());
        value
    }

    /// [`Self::bind`], for a tuple bound to the locals `ids`.
    pub fn bind_tuple<const N: usize, A: TracedTuple<N>>(&self, ids: [u32; N], value: A) -> A {
        let mut shapes = self.shapes.borrow_mut();
        for (id, shape) in ids.into_iter().zip(A::shapes()) {
            shapes.locals.insert(LocalId(id), shape);
        }
        value
    }

    /// Weight `id` (of a layer, when the carrier indexes it by one): its declared shape recorded.
    pub fn weight<A: Traced>(&self, id: u32, _layer: Option<u32>, decl: A) -> A {
        self.shapes
            .borrow_mut()
            .weights
            .insert(WeightId(id), A::shape());
        decl
    }

    /// Record `value`'s shape as the `n`th nested value of the statement binding local `target`.
    pub fn nested<A: Traced>(&self, target: u32, n: u32, value: A) -> A {
        (self.shapes.borrow_mut().nested).insert((LocalId(target), n), A::shape());
        value
    }

    /// Record the program the trace is of: each of its locals' names, by `LocalId`.
    pub fn program(&self, locals: &[&str]) {
        self.shapes.borrow_mut().program = locals.iter().map(|l| l.to_string()).collect();
    }

    /// A loop from `start` to the bound `End`: its first iteration alone, as its locals' shapes are
    /// their types', the same every iteration.
    pub fn range<End: DimType>(&self, start: u32) -> std::ops::Range<u32> {
        start..start + 1
    }

    /// `layer % D == R` (`!=` when `!eq`).
    pub fn modulo<D: DimType, R: DimType>(&self, _layer: u32, _eq: bool) -> BothArms {
        BothArms
    }

    /// `layer < B`.
    pub fn less<B: DimType>(&self, _layer: u32) -> BothArms {
        BothArms
    }

    /// Whether `layer` is one of `set`.
    pub fn in_lits(&self, _set: &[u32], _layer: u32) -> BothArms {
        BothArms
    }

    /// Whether `layer` is in the config's layer set `S` (`draft_capture_layers`).
    pub fn in_set<S: LayerSet>(&self, _layer: u32) -> BothArms {
        BothArms
    }

    /// An `if`: both arms run, each arm's locals recorded, and the `then` arm's results are the
    /// merge's — both arms produce one type, which is the law that their bindings agree.
    pub fn branch<R>(
        &self,
        _cond: BothArms,
        then_arm: impl FnOnce() -> R,
        else_arm: impl FnOnce() -> R,
    ) -> R {
        let merged = then_arm();
        let _ = else_arm();
        merged
    }

    /// The shapes recorded.
    pub fn into_shapes(self) -> Shapes {
        self.shapes.into_inner()
    }
}

/// A config's named layer set (`draft_capture_layers`), as a carrier's predicate names it.
pub trait LayerSet {}

/// Each named layer set's marker (`draft_capture_layers` → `DraftCaptureLayers`).
macro_rules! layer_sets {
    ($($t:ident),* $(,)?) => {$(
        pub enum $t {}
        impl LayerSet for $t {}
    )*};
}

/// A program's inputs at `T` rows, each the field its DSL name names (`ExternKind::name`). A
/// vision forward's patch width `Px` and rotary half width `Rh` are its carrier's own (an arch.json
/// may derive them), so each carrier names them in its own scope.
pub struct Inputs<T, Px, Rh, Bh, Ve> {
    pub input_ids: Tokens<T>,
    pub positions: Tokens<T>,
    pub rotary: Rotary,
    /// The sliding class's rotary tables.
    pub rotary_local: Rotary,
    /// `kv_cache[layer]`: every layer's is opaque alike.
    pub kv_cache: KvCache,
    pub block_table: BlockTable,
    /// A head's or drafter's target's final hidden rows, at the target's residual width.
    pub target_hidden: Act<T, Bh>,
    /// A vision forward's patch rows.
    pub pixels: Act<T, Px>,
    /// A vision forward's rotary cos / sin rows.
    pub cos: Act<T, Rh>,
    pub sin: Act<T, Rh>,
    pub cu_seqlens: CuSeqlens,
    pub max_seqlen: MaxSeqlen,
    /// A windowed vision tower's (Qwen2.5-VL) full-attention and window-attention varlen tables.
    pub cu_seqlens_full: CuSeqlens,
    pub cu_seqlens_window: CuSeqlens,
    pub max_seqlen_full: MaxSeqlen,
    pub max_seqlen_window: MaxSeqlen,
    /// Its window permutation and that permutation's inverse, one index per grouped row.
    pub window_index: RowIndex,
    pub reverse_indices: RowIndex,
    /// A host-interpolated positional embedding (Qwen3.5-VL), one row per patch at the residual
    /// width.
    pub pos_embeds: Act<T, Ve>,
}

impl<T, Px, Rh, Bh, Ve> Inputs<T, Px, Rh, Bh, Ve> {
    /// The inputs, at their shapes.
    pub fn declared() -> Self {
        Self {
            input_ids: Fresh::fresh(),
            positions: Fresh::fresh(),
            rotary: Fresh::fresh(),
            rotary_local: Fresh::fresh(),
            kv_cache: Fresh::fresh(),
            block_table: Fresh::fresh(),
            target_hidden: Fresh::fresh(),
            pixels: Fresh::fresh(),
            cos: Fresh::fresh(),
            sin: Fresh::fresh(),
            cu_seqlens: Fresh::fresh(),
            max_seqlen: Fresh::fresh(),
            cu_seqlens_full: Fresh::fresh(),
            cu_seqlens_window: Fresh::fresh(),
            max_seqlen_full: Fresh::fresh(),
            max_seqlen_window: Fresh::fresh(),
            window_index: Fresh::fresh(),
            reverse_indices: Fresh::fresh(),
            pos_embeds: Fresh::fresh(),
        }
    }
}

/// The op signatures, each named as its `OpKind` is in a carrier. Every op is one row: its
/// signature is the shape law rustc checks.
macro_rules! ops {
    ($($(#[$m:meta])* fn $name:ident <$($g:ident),*> ($($a:ident : $t:ty),* $(,)?) -> $out:ty
        $([$($b:tt)*])?;)*) => {$(
        $(#[$m])*
        pub fn $name<$($g),*>(_: &Trace, $(_: $t),*) -> $out $(where $($b)*)? {
            Fresh::fresh()
        }
    )*};
}

pub mod ops {
    use super::HiddenSize;
    use super::{Act, Add, BlockTable, CuSeqlens, Div, KvCache, Lit, MaxSeqlen, Mul};
    use super::{ExpertBank, ExpertBiases, Experts, GdnMixer, LatentExperts, MambaMixer};
    use super::{KvLoraRank, NumAttentionHeads, QkNopeHeadDim, QkRopeHeadDim};
    use super::{Fresh, Rotary, RowIndex, Scalar, SumOf, Tokens, Trace, W1, W2, W3};
    use super::{RoutedAt, ScaledRouter, Swiglu};
    // ── Weight bundles: each kind's constructor over its roles (derived by `bundles::derive`,
    // `BundleKind::args`), whose signature is the law between them. ──
    /// A Gated-DeltaNet layer's packed `in_proj_qkv` row, the kernel's split: q and k at key width
    /// (`2 · Kd · Hk`), then v at value width (`Hv · Vd`), in [`canonical_add`]'s order (the value
    /// width first).
    pub type GdnQkv<Kd, Hk, Hv, Vd> = Add<Mul<Hv, Vd>, Mul<Kd, Mul<Hk, Lit<2>>>>;
    /// The drafter's dynamic-convolution base kernel: two stages of `K` taps over `D` channels.
    pub type DraftConvBase<K, D> = Mul<K, Mul<D, Lit<2>>>;
    /// The drafter's dynamic weights: one per `G` channels of the base kernel.
    pub type DraftConvDynamic<K, D, G> = Div<DraftConvBase<K, D>, G>;
    /// A drafter context row's keys then values: `2 · Kv · Hd`.
    pub type DraftKv<Hd, Kv> = Mul<Hd, Mul<Kv, Lit<2>>>;
    /// Splash's packed drafter q|k|v row: `H` query heads, then [`DraftKv`].
    pub type DraftQkv<Hd, H, Kv> = Add<Mul<Hd, H>, DraftKv<Hd, Kv>>;
    /// A multi-head latent attention's query row: `H` heads of a no-rope then a rope part.
    pub type MlaQuery = Mul<NumAttentionHeads, Add<QkNopeHeadDim, QkRopeHeadDim>>;
    ops! {
        /// Routed SwiGLU experts: `router: [D, E]`, `gate`, `up: [E, D, I]`, `down: [E, I, D]`.
        fn routed_experts<D, E, I>(router: W2<D, E>, gate: W3<E, D, I>, up: W3<E, D, I>, down: W3<E, I, D>) -> Experts<D>;
        /// [`routed_experts`] with a per-expert score correction `[E]`.
        fn corrected_experts<D, E, I>(router: W2<D, E>, correction: W1<E>, gate: W3<E, D, I>, up: W3<E, D, I>, down: W3<E, I, D>) -> Experts<D>;
        /// [`routed_experts`] and a shared SwiGLU expert at `D` ([`swiglu`]) scaled by a sigmoid gate
        /// `[D, 1]`.
        fn gated_shared_experts<D, E, I>(router: W2<D, E>, gate: W3<E, D, I>, up: W3<E, D, I>, down: W3<E, I, D>, shared: Swiglu<D>, shared_scale: W2<D, Lit<1>>) -> Experts<D>;
        /// A SwiGLU MLP over width `D` of inner width `S`: `gate`, `up: [D, S]`, `down: [S, D]`.
        fn swiglu<D, S>(gate: W2<D, S>, up: W2<D, S>, down: W2<S, D>) -> Swiglu<D>;
        /// Un-gated experts: a router `[H, E]` and its correction `[E]`, banks `up: [E, L, I]`,
        /// `down: [E, I, L]` at width `L`.
        fn ungated_experts<H, L, E, I>(router: W2<H, E>, correction: W1<E>, up: W3<E, L, I>, down: W3<E, I, L>) -> LatentExperts<H, L>;
        /// Routed SwiGLU experts with a router bias `[E]` and per-expert biases ([`expert_biases`]).
        fn biased_experts<D, E, I>(router: W2<D, E>, router_bias: W1<E>, gate: W3<E, D, I>, up: W3<E, D, I>, down: W3<E, I, D>, biases: ExpertBiases<E, I, D>) -> Experts<D>;
        /// `E` experts' biases: `[E, I]` on gate and up, `[E, D]` on down.
        fn expert_biases<E, I, D>(gate_bias: W2<E, I>, up_bias: W2<E, I>, down_bias: W2<E, D>) -> ExpertBiases<E, I, D>;
        /// A router of its own: `proj: [D, E]`, the input's scale `[D]`, a per-expert scale `[E]`.
        fn scaled_router<D, E>(proj: W2<D, E>, scale: W1<D>, per_expert_scale: W1<E>) -> ScaledRouter<D, E>;
        /// Unrouted SwiGLU banks: `gate`, `up: [E, D, I]`, `down: [E, I, D]`.
        fn expert_bank<D, E, I>(gate: W3<E, D, I>, up: W3<E, D, I>, down: W3<E, I, D>) -> ExpertBank<D, E>;
        /// A Gated-DeltaNet mixer: its conv `[C, K]` (K taps), `A_log` and `dt_bias` per value head
        /// `[Hv]`, and the gated norm over one value head `[Vd]`.
        fn gated_delta_net_mixer<C, K, Hv, Vd>(conv: W2<C, K>, a_log: W1<Hv>, dt_bias: W1<Hv>, norm: W1<Vd>) -> GdnMixer<C, Hv, Vd>;
        /// A Mamba-2 mixer: its conv `[C, K]` and its bias `[C]`, `A_log`, `D` and `dt_bias` per head
        /// `[Nh]`, and the gated norm over the inner width `[Di]`.
        fn mamba2_mixer<C, K, Nh, Di>(conv: W2<C, K>, conv_bias: W1<C>, a_log: W1<Nh>, d: W1<Nh>, dt_bias: W1<Nh>, norm: W1<Di>) -> MambaMixer<C, Di, Nh>;
        /// `embed(ids: [T], table: [V, D]) -> [T, D]`.
        fn embed<T, V, D>(ids: Tokens<T>, table: W2<V, D>) -> Act<T, D>;
        /// `rmsnorm(x: [T, D], w: [D]) -> [T, D]`.
        fn rmsnorm<T, D>(x: Act<T, D>, w: W1<D>) -> Act<T, D>;
        /// `gemm(x: [T, K], w: [K, N]) -> [T, N]`.
        fn gemm<T, K, N>(x: Act<T, K>, w: W2<K, N>) -> Act<T, N>;
        /// `rope_append(q, k, v, positions, rotary, kv_cache)`: q, k and v, each its own shape.
        fn rope_append<T, Q, K, V>(q: Act<T, Q>, k: Act<T, K>, v: Act<T, V>, positions: Tokens<T>, rotary: Rotary, kv_cache: KvCache) -> (Act<T, Q>, Act<T, K>, Act<T, V>);
        /// `attention(q: [T, Hd · H], k: [T, Hd · Kv], v: [T, Vd · Kv], kv_cache, block_table) ->
        /// [T, Vd · H]`: one attention class, whichever its dims: q and k share its key width `Hd`, v
        /// is its value width `Vd`, q is `H` heads and k and v `Kv`, and each query head reads out its
        /// value's width. rustc infers each class's from its projections (a uniform model's `HeadDim`
        /// for both widths, Gemma 4's global class's `GlobalHeadDim`). A product puts the head width
        /// first: [`canonical_mul`]'s order, which the tests pin for every head-width and head-count
        /// bound.
        fn attention<T, Hd, Vd, H, Kv>(q: Act<T, Mul<Hd, H>>, k: Act<T, Mul<Hd, Kv>>, v: Act<T, Mul<Vd, Kv>>, kv_cache: KvCache, block_table: BlockTable) -> Act<T, Mul<Vd, H>>;
        /// `attention(q, k, v)`: an encoder's (bidirectional, no KV cache or block table), with
        /// [`attention`]'s q/k/v law.
        fn encoder_attention<T, Hd, Vd, H, Kv>(q: Act<T, Mul<Hd, H>>, k: Act<T, Mul<Hd, Kv>>, v: Act<T, Mul<Vd, Kv>>) -> Act<T, Mul<Vd, H>>;
        /// `sliding_attention(..)`: [`attention`]'s signature, for the sliding class.
        fn sliding_attention<T, Hd, Vd, H, Kv>(q: Act<T, Mul<Hd, H>>, k: Act<T, Mul<Hd, Kv>>, v: Act<T, Mul<Vd, Kv>>, kv_cache: KvCache, block_table: BlockTable) -> Act<T, Mul<Vd, H>>;
        /// `rmsnorm_unit(x: [T, D]) -> [T, D]`: an RMS norm with no gain.
        fn rmsnorm_unit<T, D>(x: Act<T, D>) -> Act<T, D>;
        /// `gelu(x: [T, D]) -> [T, D]`.
        fn gelu<T, D>(x: Act<T, D>) -> Act<T, D>;
        /// `tanh_softcap(x: [T, D]) -> [T, D]`.
        fn tanh_softcap<T, D>(x: Act<T, D>) -> Act<T, D>;
        /// `scalar_weight_mul(x: [T, D], w: [1]) -> [T, D]`: `x` times a one-element weight.
        fn scalar_weight_mul<T, D>(x: Act<T, D>, w: W1<Lit<1>>) -> Act<T, D>;
        /// `[T, Hd · H] -> [H · T, Hd]`: a product axis's `H` factor moved into the rows, the per-head
        /// view a per-head norm reads. Only factors move, so the element count is the source's by
        /// construction.
        fn split_heads<T, Hd, H>(x: Act<T, Mul<Hd, H>>) -> Act<Mul<H, T>, Hd>;
        /// `[H · T, Hd] -> [T, Hd · H]`: [`split_heads`]'s inverse.
        fn merge_heads<T, Hd, H>(x: Act<Mul<H, T>, Hd>) -> Act<T, Mul<Hd, H>>;
        /// `gemma_moe(router_in: [T, D], expert_in: [T, D], router, experts) -> [T, D]`: the sparse
        /// block routes off one row set and runs the experts on the other, both the residual width;
        /// its router routes over its banks' `E` experts.
        fn gemma_moe<T, D, E>(router_in: Act<T, D>, expert_in: Act<T, D>, router: ScaledRouter<D, E>, experts: ExpertBank<D, E>) -> Act<T, D>;
        /// `concat(a: [T, A], b: [T, B]) -> [T, A + B]`: two row sets side by side, `a`'s columns then
        /// `b`'s.
        fn concat<T, A, B>(a: Act<T, A>, b: Act<T, B>) -> Act<T, Add<A, B>>;
        /// `rope_query(q, positions, rotary) -> q`: rope on the query alone.
        fn rope_query<T, Q>(q: Act<T, Q>, positions: Tokens<T>, rotary: Rotary) -> Act<T, Q>;
        /// `shared_attention(q: [T, Hd · H], kv_cache, block_table) -> [T, Hd · H]`: [`attention`]'s
        /// query law, over another model's cache (no k or v of its own).
        fn shared_attention<T, Hd, H>(q: Act<T, Mul<Hd, H>>, kv_cache: KvCache, block_table: BlockTable) -> Act<T, Mul<Hd, H>>;
        /// `shared_sliding_attention(..)`: [`shared_attention`]'s signature, for the sliding class.
        fn shared_sliding_attention<T, Hd, H>(q: Act<T, Mul<Hd, H>>, kv_cache: KvCache, block_table: BlockTable) -> Act<T, Mul<Hd, H>>;
        /// `export_hidden(x) -> x`: rows a caller reads back.
        fn export_hidden<T, D>(x: Act<T, D>) -> Act<T, D>;
        /// `gate_split(qg: [T, Q · 2]) -> ([T, Q], [T, Q])`: a gated q projection, query then gate.
        fn gate_split<T, Q>(qg: Act<T, Mul<Q, Lit<2>>>) -> (Act<T, Q>, Act<T, Q>);
        /// `gate_apply(attn: [T, D], gate: [T, D]) -> [T, D]`: the attention output, gated.
        fn gate_apply<T, D>(attn: Act<T, D>, gate: Act<T, D>) -> Act<T, D>;
        /// `gate_scale(routed: [T, D], shared: [T, D], gate: [T, 1]) -> [T, D]`: the routed experts'
        /// rows plus the shared expert's, scaled by its one-column gate.
        fn gate_scale<T, D>(routed: Act<T, D>, shared: Act<T, D>, gate: Act<T, Lit<1>>) -> Act<T, D>;
        /// `moe_block(x: [T, D], experts) -> [T, D]`: the routed experts over the residual width, their
        /// bundle declared at it.
        fn moe_block<T, D, B>(x: Act<T, D>, experts: B) -> Act<T, D> [B: RoutedAt<D>];
        /// `moe_block(router_in: [T, H], expert_in: [T, L], moe) -> [T, L]`: a latent MoE (Nemotron-3
        /// Super). The router reads the block input, at the bundle's declared width; the experts read
        /// their latent projection, and their weighted sum stays latent.
        fn latent_moe_block<T, H, L>(router_in: Act<T, H>, expert_in: Act<T, L>, experts: LatentExperts<H, L>) -> Act<T, L>;
        /// `[T, E] -> [T / M, E · M]`: each `M` consecutive rows become one row (a vision merge). Only
        /// factors move, so the element count is the source's by construction. Its one law beside the
        /// types: `M` divides the row count, a property of the INPUT rows (vision preprocessing builds
        /// whole merge groups), which the types do not check.
        fn group_rows<T, M, E>(x: Act<T, E>) -> Act<Div<T, M>, Mul<E, M>>;
        /// `[T / M, E · M] -> [T, E]`: [`group_rows`]' inverse, each grouped row back to its `M` rows
        /// (a vision window permute's return). Only factors move, so the element count is the
        /// source's by construction.
        fn ungroup_rows<T, M, E>(x: Act<Div<T, M>, Mul<E, M>>) -> Act<T, E>;
        /// `embedding_gather(x: [R, D], index) -> [R, D]`: `x`'s rows, permuted.
        fn embedding_gather<R, D>(x: Act<R, D>, index: RowIndex) -> Act<R, D>;
        /// `rope_append_interleaved(..)`: [`rope_append`]'s signature, for interleaved rotary pairs.
        fn rope_append_interleaved<T, Q, K, V>(q: Act<T, Q>, k: Act<T, K>, v: Act<T, V>, positions: Tokens<T>, rotary: Rotary, kv_cache: KvCache) -> (Act<T, Q>, Act<T, K>, Act<T, V>);
        /// `kv_append(k, v, kv_cache) -> (k, v)`: an un-roped layer's step written to its cache.
        fn kv_append<T, K, V>(k: Act<T, K>, v: Act<T, V>, kv_cache: KvCache) -> (Act<T, K>, Act<T, V>);
        /// `relu2(x) -> x`: squared ReLU.
        fn relu2<T, D>(x: Act<T, D>) -> Act<T, D>;
        /// `sink_attention(q, k, v, sinks: [H], kv_cache, block_table)`: [`attention`]'s law, with one
        /// learned sink logit per query head.
        fn sink_attention<T, Hd, Vd, H, Kv>(q: Act<T, Mul<Hd, H>>, k: Act<T, Mul<Hd, Kv>>, v: Act<T, Mul<Vd, Kv>>, sinks: W1<H>, kv_cache: KvCache, block_table: BlockTable) -> Act<T, Mul<Vd, H>>;
        /// `sink_sliding_attention(..)`: [`sink_attention`]'s signature, for the sliding class.
        fn sink_sliding_attention<T, Hd, Vd, H, Kv>(q: Act<T, Mul<Hd, H>>, k: Act<T, Mul<Hd, Kv>>, v: Act<T, Mul<Vd, Kv>>, sinks: W1<H>, kv_cache: KvCache, block_table: BlockTable) -> Act<T, Mul<Vd, H>>;
        /// `gptoss_moe(x: [T, D], mlp) -> [T, D]`: a fused routed MoE with per-expert biases, its bundle at the
        /// router's width.
        fn gptoss_moe<T, D>(x: Act<T, D>, mlp: Experts<D>) -> Act<T, D>;
        /// `gated_delta_net(qkv, z, a, b, linear_attn) -> [T, Hv · Vd]`: a Gated-DeltaNet layer. `qkv`
        /// is `in_proj_qkv`'s packed row, the kernel's split: q and k at key width (`2 · Kd · Hk`),
        /// then v at value width (`Hv · Vd`); `z` is one value row, `a` and `b` one scalar per value
        /// head. A sum is written in [`canonical_add`]'s order (the value width first).
        fn gated_delta_net<T, Kd, Hk, Hv, Vd>(qkv: Act<T, GdnQkv<Kd, Hk, Hv, Vd>>, z: Act<T, Mul<Hv, Vd>>, a: Act<T, Hv>, b: Act<T, Hv>, linear_attn: GdnMixer<GdnQkv<Kd, Hk, Hv, Vd>, Hv, Vd>) -> Act<T, Mul<Hv, Vd>>;
        /// `mamba2(zxbcdt, mamba) -> [T, Di]`: a Mamba-2 mixer. `zxbcdt` is `in_proj`'s packed row,
        /// the kernel's split: the conv channels `C` (`xBC`), the gate `z` at `Di` (`mamba_d_inner`)
        /// and one `dt` per head (`Nh`), in [`canonical_add`]'s order.
        fn mamba2<T, C, Di, Nh>(zxbcdt: Act<T, Add<C, Add<Di, Nh>>>, mamba: MambaMixer<C, Di, Nh>) -> Act<T, Di>;
        /// `split(x: [T, A + B], [A, B]) -> ([T, A], [T, B])`: `x`'s first `A` columns, then its next
        /// `B`. `x` is exactly `A + B` wide (`S: SumOf<A, B, O>`), written in [`canonical_add`]'s
        /// order `O`, which the typed emit states.
        fn split<T, A, B, S, O>(x: Act<T, S>) -> (Act<T, A>, Act<T, B>) [S: SumOf<A, B, O>];
        /// `mla_append(q, kv_latent, k_pe, positions, rotary, kv_cache) -> (q, kv_latent, k_pe)`:
        /// multi-head latent attention's cache write. Each head of `q` is a no-rope part (`Nd`) then a
        /// rope part (`Rd`), which it rotates; the shared rope key is rotated and the token's latent
        /// row (`kv_latent`, then the rotated key) is written to the layer's cache.
        fn mla_append<T>(q: Act<T, MlaQuery>, kv_latent: Act<T, KvLoraRank>, k_pe: Act<T, QkRopeHeadDim>, positions: Tokens<T>, rotary: Rotary, kv_cache: KvCache) -> (Act<T, MlaQuery>, Act<T, KvLoraRank>, Act<T, QkRopeHeadDim>);
        /// `mla_attention(q_latent, q, k_pe, kv_cache, block_table) -> [T, H · Lr]`: absorbed
        /// multi-head latent attention over the cache [`mla_append`] wrote. `q_latent` is each head's
        /// latent query (a [`head_matmul`] through `embed_q`), `q` the rotated query its rope parts
        /// are read from, `k_pe` the cache writer's output; out, each head's attended latent.
        fn mla_attention<T>(q_latent: Act<T, Mul<NumAttentionHeads, KvLoraRank>>, q: Act<T, MlaQuery>, k_pe: Act<T, QkRopeHeadDim>, kv_cache: KvCache, block_table: BlockTable) -> Act<T, Mul<NumAttentionHeads, KvLoraRank>>;
        /// `head_matmul(x: [T, H · S], w: [H, K, N]) -> [T, H · N]`: a matmul per head, each of the
        /// weight's `H` blocks times the first `K` of its head's `S` lanes of `x`.
        fn head_matmul<T, H, S, K, N>(x: Act<T, Mul<H, S>>, w: W3<H, K, N>) -> Act<T, Mul<H, N>>;
        /// `draft_window_store` / `draft_window_load(context: [T, hidden_size], positions) ->
        /// context`: the drafter's context window.
        fn draft_window_store<T>(context: Act<T, HiddenSize>, positions: Tokens<T>) -> Act<T, HiddenSize>;
        /// See [`draft_window_store`].
        fn draft_window_load<T>(context: Act<T, HiddenSize>, positions: Tokens<T>) -> Act<T, HiddenSize>;
        /// `draft_context_kv(kv: [T, 2 · Kv · Hd], k_norm: [Hd], positions, rotary) -> kv`: a context
        /// row's keys then values.
        fn draft_context_kv<T, Hd, Kv>(kv: Act<T, DraftKv<Hd, Kv>>, k_norm: W1<Hd>, positions: Tokens<T>, rotary: Rotary) -> Act<T, DraftKv<Hd, Kv>>;
        /// `draft_conv(x: [T, D], dynamic: [T, 2 · K · D / G], base: [2 · K · D]) -> [T, D]`: the
        /// drafter's dynamic convolution, `K` taps (`conv_kernel_size`), one dynamic weight per `G`
        /// channels (`conv_group_size`), two stages.
        fn draft_conv<T, D, K, G>(x: Act<T, D>, dynamic: Act<T, DraftConvDynamic<K, D, G>>, base: W1<DraftConvBase<K, D>>) -> Act<T, D>;
        /// `draft_conv(x, dynamic, base, residual: [T, D])`: [`draft_conv`]'s finishing stage, onto
        /// a residual like `x`.
        fn draft_conv_residual<T, D, K, G>(x: Act<T, D>, dynamic: Act<T, DraftConvDynamic<K, D, G>>, base: W1<DraftConvBase<K, D>>, residual: Act<T, D>) -> Act<T, D>;
        /// `draft_attention(qkv: [T, Hd · H + 2 · Hd · Kv], q_norm, k_norm: [Hd], positions, rotary)
        /// -> [T, Hd · H]`: Splash's packed q|k|v row in, an attention row out.
        fn draft_attention<T, Hd, H, Kv>(qkv: Act<T, DraftQkv<Hd, H, Kv>>, q_norm: W1<Hd>, k_norm: W1<Hd>, positions: Tokens<T>, rotary: Rotary) -> Act<T, Mul<Hd, H>>;
        /// `draft_select(logits: [T, V], selector: [T, R], predecessor, successor: [R · V]) ->
        /// logits`: the drafter's candidate selector, its codebooks one row of `V` per rank.
        fn draft_select<T, V, R>(logits: Act<T, V>, selector: Act<T, R>, predecessor: W1<Mul<R, V>>, successor: W1<Mul<R, V>>) -> Act<T, V>;
        /// `mean(x: [T, D]) -> [T, D]`: each row's mean, broadcast over it.
        fn mean<T, D>(x: Act<T, D>) -> Act<T, D>;
        /// `sub(a: [T, D], b: [T, D]) -> [T, D]`.
        fn sub<T, D>(a: Act<T, D>, b: Act<T, D>) -> Act<T, D>;
        /// `bias_add(x: [T, D], b: [D]) -> [T, D]`.
        fn bias_add<T, D>(x: Act<T, D>, b: W1<D>) -> Act<T, D>;
        /// `gelu_erf(x: [T, D]) -> [T, D]`.
        fn gelu_erf<T, D>(x: Act<T, D>) -> Act<T, D>;
        /// `quick_gelu(x: [T, D]) -> [T, D]`.
        fn quick_gelu<T, D>(x: Act<T, D>) -> Act<T, D>;
        /// `vision_rope(q, k, cos, sin) -> (q, k)`: the 2-D rope, each its own shape.
        fn vision_rope<T, Q, K, C>(q: Act<T, Q>, k: Act<T, K>, cos: Act<T, C>, sin: Act<T, C>) -> (Act<T, Q>, Act<T, K>);
        /// `varlen_attention(q, k, v: [T, D], cu_seqlens, max_seqlen) -> [T, D]`: a vision tower's
        /// per-image attention, q, k and v at one width.
        fn varlen_attention<T, D>(q: Act<T, D>, k: Act<T, D>, v: Act<T, D>, cu_seqlens: CuSeqlens, max_seqlen: MaxSeqlen) -> Act<T, D>;
        /// `as_dim(x: [T, From]) -> [T, To]`: `x`'s width stated as another bound. A model compiles
        /// through it only where the two are equal: the cast (`Program::dim_casts`) makes the model's
        /// facts a lent target (`Target::lent`), whose law `ModelFacts::new` holds when its `FACTS`
        /// const evaluates. Here it is the type the program reads the rows at.
        fn as_dim<T, From, To>(x: Act<T, From>) -> Act<T, To>;
        /// `x * s` for a scalar `s`: `x`'s shape.
        fn scale<T, D>(x: Act<T, D>, s: Scalar) -> Act<T, D>;
        /// `x + s` for a scalar `s` (Gemma's `(1 + w)` norm weight): `x`'s shape, an activation's or
        /// a weight's.
        fn offset<X>(x: X, s: Scalar) -> X [X: Fresh];
        /// `add(a: [T, D], b: [T, D]) -> [T, D]`.
        fn add<T, D>(a: Act<T, D>, b: Act<T, D>) -> Act<T, D>;
        /// `a * b`, elementwise: `[T, D] · [T, D] -> [T, D]`.
        fn mul<T, D>(a: Act<T, D>, b: Act<T, D>) -> Act<T, D>;
        /// `silu(x: [T, D]) -> [T, D]`.
        fn silu<T, D>(x: Act<T, D>) -> Act<T, D>;
        /// `capture_hidden(x: [T, D]) -> [T, D]`: the rows a drafter reads.
        fn capture_hidden<T, D>(x: Act<T, D>) -> Act<T, D>;
    }
}

// The emit pass's output: the marker of every bound the signatures above and the carriers' weights
// name (`typed_emit::SIGNATURE_BOUNDS` and each `weights.json`), one module per carrier, and
// `typed_program`, which names each carrier's traced function by its arch.
include!(concat!(env!("OUT_DIR"), "/typed_carriers.rs"));

/// The shapes of the carrier whose arch is `arch`: its typed program, run. `None` when the emit
/// pass typed no carrier of that arch.
pub fn traced(arch: &str) -> Option<Shapes> {
    let forward = typed_program(arch)?;
    let trace = Trace::default();
    forward(&trace);
    Some(trace.into_shapes())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The generic attention signature matches `Mul<Hd, H>`: a product of a head width and a
    /// head count written in [`canonical_mul`]'s order puts the head width first. Pinned for every
    /// head-width and head-count bound the signatures name, so a `weights.json` product of them is
    /// the type the signature expects.
    #[test]
    fn a_head_width_comes_first_in_its_products() {
        for (width, count) in [
            (HeadDim::dim(), NumAttentionHeads::dim()),
            (HeadDim::dim(), NumKeyValueHeads::dim()),
            (GlobalHeadDim::dim(), NumAttentionHeads::dim()),
            (GlobalHeadDim::dim(), NumGlobalKeyValueHeads::dim()),
        ] {
            assert_eq!(
                canonical_mul(vec![count.clone(), width.clone()]),
                Dim::Mul(vec![width, count])
            );
        }
    }
}
