// SPDX-License-Identifier: Apache-2.0
//! `infer!` over `Chat = llama o Generate` at smollm2-135m: the forward and then the output as
//! one step, what their kinds are woven with, the region the two lie in, and the kernels a
//! build compiles for an instantiation. Against main at `10100a03ac` on an M5: its baked tape
//! for the step, and the `argmax` it encodes after it.

use scratchy_inference::Inference;
use scratchy_inference::kernel::{Kernel, Key, Keys, Launch, Unbound};
use scratchy_inference::state::Bytes;
use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_quantizations::Dense;
use scratchy_target_metal_kernels::state::{BlocksFacts, KvFacts, SamplingFacts, TokensFacts};
use scratchy_target_metal_kernels::{AppleGpu, Step};
use scratchy_target_metal_models::chat::{Chat, Woven, chat};
use scratchy_target_metal_models::{generate, llama};

type C = Smollm2_135m;
type D = AppleGpu<17, false>;
/// A step of `TOKENS` rows of one sequence of 128 pages.
type Point<const TOKENS: u64> = Step<TOKENS, 1, 128>;
type At<const TOKENS: u64> = Chat<C, Dense, Point<TOKENS>, D>;

/// The symbols a step launches, in order, and the fences among them: each as how many
/// launches it follows.
#[derive(Default)]
struct Symbols(Vec<&'static str>, Vec<usize>);

impl Launch for Symbols {
    type Bind<'l> = Unbound;

    fn launch<K: Kernel>(&mut self) -> Unbound {
        self.0.push(K::KEY.symbol);
        Unbound
    }

    fn fence(&mut self) {
        self.1.push(self.0.len());
    }
}

fn launched<const TOKENS: u64>() -> Symbols {
    let mut launched = Symbols::default();
    <At<TOKENS> as Inference>::step(&mut launched);
    launched
}

fn symbols<const TOKENS: u64>() -> Vec<&'static str> {
    launched::<TOKENS>().0
}

/// A launch is behind a fence where it reads what a launch since the last one wrote: a decode
/// step's 304 launches are behind 244 fences, main's 243 barriers and the one before its
/// `argmax`. A layer's three projections of one norm run together, behind one fence.
#[test]
fn a_launch_is_fenced_from_what_it_reads() {
    let Symbols(symbols, fences) = launched::<1>();
    assert_eq!((symbols.len(), fences.len()), (304, 244));
    // The embedding, the first norm, then the layer's q, k and v projections together.
    assert_eq!(fences[..4], [0, 1, 2, 5]);
    assert_eq!(symbols[2..5], ["gemv_bf16_specialized"; 3]);
    // The output's kernel is behind a fence of its own.
    assert_eq!(fences[243], 303);
}

/// A step is the forward's launches and then the output's: main's 303 decode commands and its
/// `argmax`; at eight rows main's 334, of which the last is the gather, and its `argmax`.
#[test]
fn a_step_is_the_forward_then_the_output() {
    let decode = symbols::<1>();
    assert_eq!(decode.len(), 303 + 1);
    assert_eq!(
        decode[..2],
        ["embed_bf16_specialized", "rmsnorm_bf16_s_bf16_specialized"]
    );
    assert_eq!(decode[303], "argmax_bf16");

    let rows = symbols::<8>();
    assert_eq!(rows.len(), 334 + 1);
    assert_eq!(
        rows[333..],
        ["gather_sampled_rows_bf16_specialized", "argmax_bf16"]
    );

    // The function the type's step is.
    let mut launched = Symbols::default();
    chat::<C, Dense, Point<8>, D, _>(&mut launched);
    assert_eq!(launched.0, rows);
}

/// Each fact a kind reads is the point's where the workload states it, else the checkpoint's.
#[test]
fn the_kinds_are_woven_with_the_checkpoint_and_the_point() {
    type W = Woven<C, Step<8, 2, 128>>;
    const {
        assert!(<W as TokensFacts>::TOKENS == 8);
        assert!(<W as BlocksFacts>::SEQUENCES == 2);
        assert!(<W as BlocksFacts>::SEQUENCE_PAGES == 128);
        assert!(<W as BlocksFacts>::PAGE_ROWS == 16);
        assert!(<W as SamplingFacts>::SEQUENCES == 2);
        assert!(<W as KvFacts>::NUM_HIDDEN_LAYERS == C::NUM_HIDDEN_LAYERS);
        assert!(<W as KvFacts>::NUM_KEY_VALUE_HEADS == 3);
        assert!(<W as KvFacts>::HEAD_DIM == 64);
        assert!(<W as KvFacts>::PAGE_ROWS == 16);
    };
    // The kinds' element is the checkpoint's.
    fn same<A, B: ?Sized>()
    where
        A: Is<B>,
    {
    }
    trait Is<B: ?Sized> {}
    impl<A> Is<A> for A {}
    same::<<W as KvFacts>::Act, <C as Checkpoint>::Elem>();
}

/// The inference's region is the larger of the forward's and the output's among it: the
/// output's token lies over dead values, so at every step it is the forward's.
#[test]
fn the_region_is_the_forwards_and_the_outputs_among_it() {
    const DECODE: Bytes = <At<1> as Inference>::REGION;
    assert_eq!(DECODE.get(), 124_608);
    type Weave<const TOKENS: u64> = Woven<C, Point<TOKENS>>;
    const FORWARD: Bytes = llama::Region::<C, Dense, Weave<512>, D>::PLACED.region;
    type Logits = llama::Logits<C, Dense, Weave<512>, D>;
    const OUTPUT: Bytes = generate::Region::<Logits, Weave<512>, D>::PLACED.region;
    assert_eq!(<At<512> as Inference>::REGION, FORWARD);
    assert!(OUTPUT.get() <= FORWARD.get());
}

/// What a build compiles for an instantiation is the kernel of each launch of its step, read
/// from the step itself.
#[test]
fn an_instantiations_kernels_are_its_steps() {
    let mut keys: Vec<Key> = Vec::new();
    <At<1> as Inference>::keys(|key| keys.push(key));
    let launched: Vec<&str> = keys.iter().map(|key| key.symbol).collect();
    assert_eq!(launched, symbols::<1>());
    // Thirty layers launch the same kernels: a decode step compiles eleven. The four matmuls
    // differ in their extents: the queries' and the output projection's, the keys' and the
    // values', the MLP's down projection and the head.
    let mut compiled: Vec<Key> = Vec::new();
    for key in keys {
        if !compiled.contains(&key) {
            compiled.push(key);
        }
    }
    let compiled: Vec<(&str, &str)> = (compiled.iter())
        .map(|key| (key.library, key.symbol))
        .collect();
    assert_eq!(
        compiled,
        [
            ("embed", "embed_bf16_specialized"),
            ("rmsnorm", "rmsnorm_bf16_s_bf16_specialized"),
            ("gemm", "gemv_bf16_specialized"),
            ("gemm", "gemv_bf16_specialized"),
            ("attention", "attention_decode_gqa_int8_bf16_specialized"),
            (
                "attention",
                "attention_via_cache_v2_combine_bf16_specialized"
            ),
            ("row_program", "row_program_bf16_s_bf16"),
            (
                "fused_gate_up_silu_mul",
                "fused_gate_up_silu_mul_decode_bf16_specialized"
            ),
            ("gemm", "gemv_bf16_specialized"),
            ("gemm", "gemv_bf16_specialized"),
            ("argmax", "argmax_bf16"),
        ]
    );

    // `Keys` is the launcher that reads them.
    let mut count = 0;
    chat::<C, Dense, Point<1>, D, _>(&mut Keys::new(|_| count += 1));
    assert_eq!(count, 304);
}
