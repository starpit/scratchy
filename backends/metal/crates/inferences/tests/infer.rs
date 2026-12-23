// SPDX-License-Identifier: Apache-2.0
//! `infer!` over `Chat = llama o Generate` at smollm2-135m: the forward and then the output as
//! one step, what their kinds are woven with, the region the two lie in, and the kernels a
//! build compiles for an instantiation. Against main at `10100a03ac` on an M5: its baked tape
//! for the step, and the `argmax` it encodes after it.

use scratchy_models::llama::{Checkpoint, Smollm2_135m};
use scratchy_quantizations::Dense;
use scratchy_target_metal_inferences::chat::{Chat, Woven, chat};
use scratchy_target_metal_inferences::{generate, llama};
use scratchy_target_metal_kernels::launch::Buffer;
use scratchy_target_metal_kernels::state::{BlocksFacts, KvFacts, SamplingFacts, TokensFacts};
use scratchy_target_metal_kernels::{AppleGpu, Holds, Inference, Key, Step};

type C = Smollm2_135m;
type D = AppleGpu<17, false>;
/// A step of `TOKENS` rows of one sequence of 128 pages.
type Point<const TOKENS: u64> = Step<TOKENS, TOKENS, 1, 128, 2048, 0, 0>;
type At<const TOKENS: u64> = Chat<C, Dense, Point<TOKENS>, D>;
type Weave<const TOKENS: u64> = Woven<C, Point<TOKENS>>;

/// The kernels of the launches that run at a step, the forward's and then the output's.
fn keys<const TOKENS: u64>() -> Vec<Key> {
    (At::<TOKENS>::LAUNCHES.iter())
        .flat_map(|body| body.iter())
        .filter(|(runs, _)| *runs)
        .map(|(_, key)| *key)
        .collect()
}

fn symbols<const TOKENS: u64>() -> Vec<&'static str> {
    keys::<TOKENS>().iter().map(|key| key.symbol).collect()
}

/// A step is the forward's launches and then the output's: main's decode commands and its
/// `argmax`; at eight rows the gather of the sampled rows comes before it. The forward's
/// pipelines are the first of the step's.
#[test]
fn a_step_is_the_forward_then_the_output() {
    let decode = symbols::<1>();
    assert_eq!(decode.len(), At::<1>::FORWARD + 1);
    assert_eq!(
        decode[..2],
        ["embed_bf16_specialized", "rmsnorm_bf16_s_f16_specialized"]
    );
    assert_eq!(decode[At::<1>::FORWARD], "argmax_bf16");

    let rows = symbols::<8>();
    assert_eq!(
        rows[At::<8>::FORWARD..],
        ["gather_sampled_rows_bf16_specialized", "argmax_bf16"]
    );

    // The function the step is, at the instantiation.
    let step = chat::<C, Dense, Point<8>, D, Buffer<_>> as fn(_, _, _, _, _, _, _);
    std::hint::black_box(step);
}

/// What an inference keeps from step to step is one type at every rung of a step's tokens,
/// so the rungs of a build step one pool; a step's values are its point's own.
#[test]
fn every_rung_keeps_the_same_state() {
    fn one_pool<A: Inference, B: Inference<Kept = A::Kept, Weights = A::Weights>>() {}
    one_pool::<At<1>, At<8>>();
    one_pool::<At<1>, At<64>>();
    one_pool::<At<1>, At<4096>>();
    const {
        assert!(<At<1> as Inference>::KEPT.get() == <At<64> as Inference>::KEPT.get());
        assert!(<At<1> as Inference>::KEPT.get() > 0);
    }
}

/// Each fact a kind reads is the point's where the workload states it, else the checkpoint's.
#[test]
fn the_kinds_are_woven_with_the_checkpoint_and_the_point() {
    type W = Woven<C, Step<8, 8, 2, 128, 2048, 0, 0>>;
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
    type Forward<const TOKENS: u64> = llama::Region<C, Dense, Weave<TOKENS>, D>;
    type Logits<const TOKENS: u64> = llama::Logits<C, Dense, Weave<TOKENS>, D>;
    type Output<const TOKENS: u64> = generate::Region<Logits<TOKENS>, Weave<TOKENS>, D>;
    fn check<const TOKENS: u64>() {
        let held = <At<TOKENS> as Holds<Forward<TOKENS>>>::BYTES;
        let (forward, output) = (Forward::<TOKENS>::PLACED.1, Output::<TOKENS>::PLACED.1);
        assert_eq!(held.get(), forward, "{TOKENS}");
        assert!(output <= forward, "{TOKENS}");
    }
    check::<1>();
    check::<8>();
    println!("region at one token: {} bytes", Forward::<1>::PLACED.1);
}

/// What a build compiles for an instantiation is the kernel of each launch of its step that
/// runs. Thirty layers launch the same kernels: a decode step compiles twelve. The four
/// matmuls differ in their extents: the queries' and the output projection's, the keys' and
/// the values', the MLP's down projection and the head. The first layer's add of the embedded
/// row and its norm are the fused kernel, every later add and norm a row program.
#[test]
fn an_instantiations_kernels_are_its_steps() {
    let mut compiled: Vec<Key> = Vec::new();
    for key in keys::<1>() {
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
            ("rmsnorm", "rmsnorm_bf16_s_f16_specialized"),
            ("gemm", "gemv_bf16_specialized"),
            ("gemm", "gemv_bf16_specialized"),
            ("attention", "attention_decode_gqa_int8_bf16_specialized"),
            (
                "attention",
                "attention_via_cache_v2_combine_bf16_specialized"
            ),
            (
                "fused_add_rmsnorm",
                "fused_add_rmsnorm_bf16_s_f16_specialized"
            ),
            (
                "fused_gate_up_silu_mul",
                "fused_gate_up_silu_mul_decode_bf16_specialized"
            ),
            ("gemm", "gemv_bf16_specialized"),
            ("row_program", "row_program_bf16_s_f16"),
            ("gemm", "gemv_bf16_specialized"),
            ("argmax", "argmax_bf16"),
        ]
    );
}

/// What a step's kernels are and where its values lie is worked out at its point's `Whole`,
/// which runs every row of the step and reaches every row of its sequence. A point that runs
/// fewer rows and reaches fewer works out the same from its own weave: the cut of the loop,
/// every launch, the pipelines' places and the region. Nothing a kernel is picked or built
/// by reads either count.
#[test]
fn a_points_tables_are_those_of_its_whole() {
    use scratchy_target_metal_kernels::Workload;
    type Narrow = Step<64, 16, 1, 128, 64, 0, 0>;
    type Whole = <Narrow as Workload>::Whole;
    type Own = llama::Region<C, Dense, Woven<C, Narrow>, D>;
    type Shared = llama::Region<C, Dense, Woven<C, Whole>, D>;
    assert_eq!(
        (<Whole as Workload>::LIVE, <Whole as Workload>::REACHED),
        (64, 128 * 16)
    );
    assert_eq!(Own::CUT, Shared::CUT);
    assert_eq!(Own::LAUNCHES, Shared::LAUNCHES);
    assert_eq!(Own::PLACES, Shared::PLACES);
    assert_eq!(Own::PLACED, Shared::PLACED);
    // The inference at the narrow point reads them there.
    type Step16 = Chat<C, Dense, Narrow, D>;
    assert_eq!(Step16::LAUNCHES[0], &Shared::LAUNCHES[..]);
    assert_eq!(Step16::FORWARD, Shared::PLACES[0]);
    assert_eq!(
        <Step16 as Holds<llama::Region<C, Dense, Woven<C, Narrow>, D>>>::BYTES,
        <Chat<C, Dense, Whole, D> as Holds<llama::Region<C, Dense, Woven<C, Whole>, D>>>::BYTES
    );
}
