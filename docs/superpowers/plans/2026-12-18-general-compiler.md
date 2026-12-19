# Six DSLs; rustc is the compiler (#1768, re-plan)

Base: main at 798d647292.

## The idea

scratchy is a proc-macro compiler. A proc macro translates; it should not compile. Every input is a DSL, including the kernels. `#[forward]` translates each DSL into types and generated Rust, and **rustc is the general-purpose compiler underneath**: it does the constant folding, the per-rung monomorphization, inlining, shape type-checking, the kernel choice (trait selection and `const` branches) and the lifetime checks on every buffer.

The ~70k lines of shared-compiler + Metal-compiler code (10 IRs, tapes, folding, colouring, re-roll, `MetalStep`, `lower_one`, kernel constants, pickers) and Spyre's splice registry are a second compiler we wrote by hand inside the macro. They go.

The seed already exists:
- `crates/compiler/frontend/src/typed_emit.rs` emits each DSL forward as a Rust function over the op signatures in `crates/compiler/macros/src/typed_shapes.rs`, which have empty bodies (`rmsnorm` :567, `gemm` :572).
- rustc type-checks that function and `Trace` (:295) runs it once to record shapes.
- Then the custom pipeline compiles the model a second time.

In the new design, that generated function **is** the program, on every target.

## The six DSLs and what each one becomes

| DSL | Source today | Becomes |
|---|---|---|
| **Model** | `crates/models/arch/dsl/*.py` (1,665 lines, 32 arches) | `fn forward<O: Ops, …>(o, w: &Weights<O>, s: &mut State<O>, inputs…)`: the body `typed_emit` emits today. The layer loop is a real `for` over layers; its body is one arena scope. **Declared inputs:** a carrier `def` takes parameters (today it takes none, `parse_python.rs:630-633`, and its inputs are the token set, `typed_shapes.rs:378`), each annotated with its shape and element; dim values stay in the configs. **A carrier may call carriers:** the result is a generated function generic over `O: Ops` whose values stay in `O`'s device buffers between calls — that is `@pipeline`, on every backend. **Activations carry their element**, `Act<T, D, E = O::Elem>`: the target states its element once, a declared input may override it, and the hard-wired `ACT_DTYPE` (`codegen.rs:652`) goes. Composites live in a DSL `prelude.py` once the DSL has `def`. |
| **Checkpoint** | `configs/<arch>/<stem>.json` (dim values), `weights.json` (shapes in dims), `arch.json` (names, renames) | Dim marker types with const values per config (`HiddenSize::N = 576`), plus the generated `Weights` struct with typed fields and its load code (checkpoint name → field), each tensor cast from the mapped file into place, never staged. **A checkpoint may hold several models** (`model_index.json`: `text_encoder`, `transformer`, `vae`), one component per subfolder; a component's `Weights` going out of scope frees it. **Tables that are pure functions of config values** (a sigma schedule, rope angles, index tables) are DSL functions over those values, translated to `const` items rustc evaluates — never model-named Rust. |
| **Quant** | `crates/models/quantization/schemes.json` + `presets/*.json` | Each weight's storage type, e.g. `W2<K, N, MlxAffine<B4, G64>>`, `Dense<Bf16>`, `Fp8Block<…>`, with its load code (codes, scales, offsets by suffix and elem). A new preset is data. A new scheme is a new storage type and the kernels that declare it. |
| **Workload rungs** | `@forward(workloads=[…], sk_buckets=[…])`, Metal's KV cap ladder (`static_tape.rs:1372`), device classes (`:1322`), `tp/N` | Optional: a fixed-shape forward (a denoiser at one row count, no KV cache) has its sizes as types and is called directly. Otherwise, const type parameters `M`, `Sk`, `Cap`, `G`, and the tensor-parallel world `Tp` (`TpWorld<N>`, `crates/core/tp-world`). A weight's shard is part of its `Weights` field type, and the all-reduce is an op the forward calls, so `crates/compiler/subtile/src/tensor_parallel.rs` has no role. Each rung is one monomorphized instantiation, and per-rung choices are `const` branches rustc folds. A generated `static FORWARD_TABLE` maps `(m, sk, cap, codec)` to fn pointers. Load-time pruning drops rows. |
| **State** | `KvCachePool`, sliding groups in `ForwardCtx`, `GdnStatePool`, MLA `Values::KeyLeading`, the `kv_codec` pass + `kv_int8.rs`, `draft_ring` | Typed state: `PagedKv<KvHeads, HeadDim, Codec>`, `SlidingKv<Window, …>`, `GdnState<ConvDim, StateDim>`, `MlaLatent<KvLoraRank, RopeDim>`, `DraftRing<…>`, `ConvCache<Frames, H, W, C>` (a causal VAE's). A state's lifetime is part of its type: per sequence (pooled) or per request (created fresh, so a second clip never reads the first's frames). A generated `State` struct has one field per layer class. Ops take state by `&`/`&mut`, so the borrow checker enforces append-before-attend and the type picks the kernel. Pool sizing reads the state type's consts. `--kv-cache-dtype` selects a table row. |
| **Kernels** | `.metal` (`backends/metal/crates/metal/shaders`, 23.2k lines), Triton `backends/spyre/kernels/*.py` (11 files, behind 43k lines of front end and splice) | Each kernel declares itself in its own source (next section). The macro translates the declarations into typed Rust kernel items and generates each target's `impl Ops`: **the splice is the generated op body.** Kernel bodies stay; each kernel's parameter and constant names become the op's, and it gains its declaration. |

## Kernels are declared once, in their own source

Today both targets keep the kernel inventory twice: in the kernel source, and again by hand in Rust.
- **Spyre.** `rmsnorm.py` declares `rmsnorm_fwd(desc_x, desc_w, desc_o, M, D_MODEL, BLOCK_M, EPS, INV_D)`. The splice restates it three times: a registry row per kernel (`rmsnorm_row`, `matmul_row`, … in `triton/splice/src/lib.rs`, each with its own `include_str!`), `kernel_spec` (`:4589`, every parameter and constexpr as a string: `"desc_x"`, `ce("M", …)`, `ce("INV_D", 1/D)`), and the kernel's docstring, which states the contract in prose.
- **Metal.** `rmsnorm.metal` declares `SCRATCHY_CONSTANT(uint, RMSNORM_HIDDEN_SIZE, 1)` and its `[[buffer(n)]]`s. Rust restates them as `RmsNormConstants` and its slot list (`kernel_constants.rs`), `KernelId`, the symbol tables, a lowering arm whose bindings the shader's own comment says "must match `lower_one`", and the pickers.

In the new form **the kernel file is the only declaration, and the inventory is the kernel directory.** Nothing lists the kernels or restates their ABI. A kernel states, in its own language:

- **the op it implements**, a row of the `ops!` table, and what it requires of that op's types (weight storage, KV codec, gain form, rows, device class) when several kernels implement one op;
- **its parameters, named as the op's operands** (`x`, `w`, `out`), bound by name and never by position;
- **its constants, named as the op's dims and config scalars** (`T`, `D`, `rms_norm_eps`). Anything derived from them (`BLOCK_M`, `INV_D`, threads per row) is a constexpr computed in the kernel, never folded on the host;
- **its grid**, as arithmetic over the same names.

For rmsnorm, roughly:

```python
@scratchy.kernel(op="rmsnorm", gain="scale", grid=lambda T, D: (1,))
@triton.jit
def rmsnorm_fwd(x, w, out, T: tl.constexpr, D: tl.constexpr, rms_norm_eps: tl.constexpr):
    INV_D = 1.0 / D
```

On Metal this is built (branch `feat/generated-forward`): beside each instantiation, a `SCRATCHY_DECLARE` that `baked.h` compiles to nothing.

```metal
SCRATCHY_DECLARE(RowProgram,
    symbol(row_program_{act}_s_{gain}),
    claims(rmsnorm(add(in1, in0) -> out0 = in1, g0) -> out1),
    requires(rows <= 5, !embedded),
    priority(1),
    bind(RP_WIDTH = width, RP_THREADS = clamp(next_pow2(width), 32, 1024), RP_F_3 = eps, …),
    grid(rows, 1, 1), threads(RP_THREADS, 1, 1), scale(x))
```

- **`claims`** is the op pattern the kernel runs, over its own buffer names: `op(args) -> b` where the value lands (`= leaf`: in place), an inner op with no `->` one a fused kernel never stores. Every kernel claiming one pattern is a candidate for it.
- **Choosing among kernels is generated, never written.** Candidates of a pattern are ordered by `priority`; the first whose `requires` hold runs. A fused claim (A∘B) is its own pattern, tried before its parts: when none of its candidates hold, the op runs A, then B. Two candidates at one priority, or a one-op pattern whose last candidate has a condition (an op with no kernel), are build errors. Conditions on constants fold under monomorphization; step facts (rows live, sequences) stay branches.
- **`bind`** names each constant and each non-claimed buffer from the op's facts; `when(c, e)` binds an optional constant only where `c` holds. **`before(Step, …)` / `after(Step, …)`** compose launches (the int8 decode then its combine; the cache staged before the NAX attention), each step a declaration that claims nothing, `Step(a = b)` renaming its names.

What the translation generates from them (today a build script, `build/declare.rs`, that reads the shaders' preprocessed tokens; the same translator moves into the macro when the bake does):
- per claimed pattern, one function choosing among its candidates and launching the chosen one, and per outermost op one facts struct — the op's whole interface to its kernels;
- each candidate's launch: its symbol per element, its constants by name, its buffers by name (read, and written where its signature or `writes` says), its grid.

**Bake keys.** A baked library holds exactly the pipeline keys the tape names, so until the bake is built from the declarations, a declaration restates slots the tape's key carries that its kernel never reads (`tape(13 = 1, 99 = 0)` on the NAX attention). Those clauses go when the bake reads the declarations.

A call that no kernel accepts is a rustc error at the forward's generated line, through an unimplemented trait whose `on_unimplemented` names the op and its types. That is the totality Spyre's registry holds by E0004 today, without the registry.

Per target, only the **launch primitive** stays hand-written. Metal's compiles the specialized kernel (as `aot.rs` already does at build time, through `baked.h`) and encodes the dispatch. Spyre's runs Triton → TTIR → KTIR → SuperDSC into a bundle.

To prove, not assume:
- **Numerics of moving host folds into kernels.** Spyre's eps and `INV_D` are bit-pinned (the f16-image law in `kernel_spec`). The pinned bundle hashes (`bake_artifacts`) and Metal's tape hashes show whether in-kernel constexprs give the same bits.
- **The rename is every kernel.** 11 Spyre files and about 80 Metal ones change their parameter and constant names. They migrate one model at a time, llama's kernels on Metal first; until a kernel migrates, the old path keeps it.
- **Metal's tuned choices** (gemv / gemm / steel / nax, split-k) become the kernels' declared requirements, carried over unchanged.

## What gets deleted

All of the following has no role once rustc compiles the generated forward:

- the classified / `cfg` / `fuf` / `to_wavefront` chain;
- `SubtileIR` → `SubtileTape` → folding → colouring → re-roll;
- `MetalStep`, `steps_from_tape`, `lower_one`, `kernel_constants.rs`, the pickers, `KernelId`, the symbol tables, `quantized.rs` selection, `RuntimeGate`;
- Spyre's splice registry (`*_row`) and `kernel_spec`;
- `static_tape.rs`'s rung loop;
- the per-case `quote!` in `codegen.rs` / `lib.rs`;
- the hand JSON parsing of the checkpoint and quant DSLs.

What we write instead:
- the translator, one per DSL: model, checkpoint, quant, rungs, state, kernel declarations;
- the op signatures (`ops!`);
- per target, its launch primitive;
- the runtime pools (KV, recurrent state).

## Open problems (to be solved in code, not assumed)

1. **Compile-time arena offsets, by the body's moves.** **Activations are not `Copy`** (they are today, `typed_shapes.rs:149`): the translator emits a share for every use of a value but its last, and the value itself at its last, so rustc rejects any use after the move. The macro places every value by the same reads. As it emits the body, the emitter records its dataflow: one row per call, holding its op, the rows its operands read, where the trace keys its shape, and its call number (also when it computes) and last read. A loop's body is recorded once, a value it carries held over all of it. This list is the one IR the generated forward keeps beside the AST and the classified program; main's CFG (`cfg.rs`) and unrolled FUF (`fuf.rs`) are not used by it, and go with the tape once Spyre and tk-rs (`handoff.rs`) stop reading them. One shared pass (`place.rs`) colours the list. Its target input is a const table, an ABI fact per op: where its result lands — in bytes of its own, computed inside its reader's kernel (never stored), lazily (its operand read when it runs), possibly over an operand, as a view of an operand, or as a residual sum. The pass gives each stored value a slot, reused once every value in it is dead, and emits each slot's width per row and each call's slot as consts. An op's offset is an inline `const { … }` over its call number and the step's rows type, which stable Rust evaluates per monomorphization; a value that outgrows its slot, or has none, is a build error. Each rung's arena bytes are a const next to its step, which the pool reads in place of the tape colouring's largest bucket. This is the one form for both targets: SuperDSC holds HBM and LX addresses as literals, and Metal keeps compile-time offsets as today's tape does. Scoped bump arenas (each scope resetting at its end) were the first design; slot reuse over the recorded dataflow measured smaller than first-fit, so it replaced them. Gate: arena bytes no larger than main's colouring.
2. **Optimizations are not dropped.** Each of today's passes becomes something rustc does:
   - fusion: an op returns a lazy value, and the consuming op's trait impl selects (and splices) the fused kernel. The lazy value is a type, its form a parameter of `Act<T, D, F>` (a GEMM or norm not yet run, `silu` of a GEMM, a residual sum with its addend apart), so monomorphization picks the fused kernel; a reader of several values encodes each level of their chains together, the chain's depth a const of its form. The residual stream is a sum from the embed on, so its type is the loop's on every iteration: the embed's sum has nothing pending, and layer 0's norm is the plain one, main's kernel (no zero buffer, no peeled layer). The emitter moves a local at its last read in the scope that binds it, so a value read once may be a kernel its reader fuses (open problem 1's moves);
   - kernel choice per rung and device: `const` branches on the rung's parameters, from the kernels' declared requirements;
   - re-roll: the Rust `for` over layers;
   - fences and play-live: from each statement's reads and writes, which the macro reads off the DSL text;
   - the sampled-rows head: the head op's signature takes the sampled rows;
   - **an op torch names is a DSL op**, never a chain for a matcher to find: `layer_norm` (today `mean`/`sub`/`rmsnorm`/`bias_add` in the vision DSLs, fused by a matcher), the modulated norm. Each fold pattern becomes a named op, its callers rewritten in the PR that deletes the fold.
   Gate: the same dispatch count, no more fences, and no larger arena than main's — on **every** arch as it moves, so no model (vision, Wan) slows while the chat proofs stay green.
3. **Spyre is not a special case.** It is the same generated forward and the same `Ops` trait. `impl Ops for Spyre` is evaluated at build time (a build script running the compiled forward: dxp cannot run in rustc's const evaluation), and each op body emits its bundle directly: no graph recorder, no separate graph, no per-layer-class machinery beyond what the forward's types state.
   - **The device element is a target const.** Spyre computes in dl16, staged as fp16 images, with i32 index tables. `impl Ops for Spyre` states the element and index types once, as associated consts, read by the kernel bindings and by the load code that restages a bf16 checkpoint (`stage_weight.rs`).
   - **MoE is one op signature**, `moe(x, router_logits, …)`, with token count as a rung type. It is never a prelude composite, so nothing pattern-matches it back together (replaces the `RoutedBlock` fold, `routed_block.rs`).
4. **The ops a world model adds** (Wan2.1 T2V): `conv3d` (with its `ConvCache`), `gather_rows` (the row count changes), `row_mul`, `rotate(q, k, angles)`, relative-bias attention, and `encoder_attention` with K/V rows that are not Q's (cross-attention; today's signature ties them, `typed_shapes.rs:607-612`). Each is an `ops!` row plus each target's declared kernel.
5. **tk-rs** reads `macros/src/handoff.rs` and `GpuWeights`. It moves to an op library of its own.
6. **Sampling is the step's tail, not the forward.** Its passes run on the GPU after the forward, on its command buffer, one commit, as on main; their kernels are baked by a second path (`OffTape`, at macro expansion from model facts) beside the forward's (`scr`'s build script). Once the proof holds, the sampler's kernels declare themselves like the forward's, the step's tail launches them by those declarations, and the build script's run bakes them with the forward's; the `OffTape` keys and their bake go. Gate: the sampler's launches and its per-step cost unchanged.
7. **Performance parity.** Host-side encode cost per step versus today's tape player is measured, not assumed — on chat decode and on a short chain of small forwards (an interactive world model's many small steps a second).

## The proof

Branch `feat/generated-forward`. **First, and alone: a few text models on Metal, with their performance, purely as a proc-macro preprocessor** — the macro translates, rustc compiles, nothing else. Nothing past this section starts until it holds.

Every model's gate: tokens identical to main on the same UTC date (a short prompt and a long one crossing `Sk` rungs), the same dispatch count per bucket, no more fences, arena bytes no larger, TPOT and TTFT within noise.

1. **smollm2-135m, as main runs it by default: bf16 weights, int8 KV** (main's probe: `int8 KV: 30/30 layers coded`). The iteration model.
   - Declared kernels, the ones main runs for it: `embed`, `rmsnorm`, `fused_add_rmsnorm` / `row_program`, the dense gemms (`gemv`, `gemm`, `gemm_blocked`, `gemm_nax`), `fused_gate_up_silu_mul` (decode and steel), `rope_append`, `kv_stage`, `rope_once_nax`, `attention_prefill_sdpa_paged`, `attention_via_cache`, `attention_decode_int8` + combine, `gather_sampled_rows`.
   - Generated: dim types, `Weights`, `State { kv: PagedKv<3, 64, Int8> }`, the scopes, the rung table, `impl Ops for Metal`.
   - smollm2's `MetalWeights::forward` calls the generated forward.
2. **llama-3.2-1b**: the same arch at a size where TPOT and TTFT mean something.
3. **qwen3-0.6b**: a second arch (per-head q/k norms, bf16 gains), the same gates.

After the text proof holds, in order:
- the same models with a dense bf16 KV cache (`--kv-cache-dtype`) and under an MLX affine 4-bit preset — the codec and storage types select the kernels;
- **Spyre: granite-3.1-8b-instruct, fp8-dynamic-per-channel, tp/4**, its Triton kernels declared, built with `cargo card --features model/granite-3.1-8b-instruct,quant/fp8-dynamic-per-channel,tp/4` on a card host. Gate: the baked bundles byte-identical to the sha256 pins in `backends/spyre/crates/models/tests/bake_artifacts/`, then `spyre chat --temperature 0` tokens identical to main;
- a non-chat forward on Metal against PyTorch (`wan_step` or umT5), for the world-model requirements above.

**State (12-19): the proof branch is deleted; the proof starts over.** Its generated forward never saw the quant or the KV codec: the weight type carried no storage (`W2<K, N>`) and no op's facts named one, so a per-config gate chose between the generated forward and the tape (bf16 activations and int8 KV took the forward, every other config the tape) — two compilers selected by config, which this design deletes. The three dense models' tokens matched main's, but that proved dense bf16 with int8 KV alone. The restart generates the forward from the model, checkpoint, quant and workload from its first step: weights typed by their storage, the KV by its codec, kernels selected by both, and no config without a kernel compiles to a tape in its place. The proof steps below are rewritten to that before any code.
   1. **Every step is the forward's.** ~~The non-NAX prefill attention (`SdpaPaged`) serves every bucket~~ — main runs the simdgroup steel attention there, so the forward declares it: every bucket is served on a GPU with NAX or without, gated by the forward's key-sink launches at `nax = false` against main's non-NAX tape, command for command; the lm_head play is the forward's head half over the hidden rows it is handed. A pool holding a forward has no tape arm: which it holds is a type — that part lands with 3, where the tape's absence makes it one.
   2. **The tape's arena goes.** A model with a forward allocates its forward's arena and its logits (and, for the lm_head play, its hidden rows) alone. Sampling is unchanged: it stays on the GPU, encoded after the forward on its command buffer (grammar mask, argmax, the fused sampler's cast → penalties → draw, logprobs: `gpu_worker.rs:4331-4420`; DFlash2's verify draw: `gpu_worker.rs:5309`), from the off-tape kernels the model crate bakes from model facts alone (`metal_off_tape_tokens`, `compiler/src/model.rs:192`: logits width, dtype, page; no tape); they bind the logits through `FollowupOutputs.logits`, which now names the forward's logits buffer in place of the terminal slot. That buffer is host-visible, as the terminal slot is for a pool whose owner reads its logits (`TerminalReads::Host`). Gate: each worker's bytes fall by the tape's colouring (327 MB on llama-3.2-1b at 4096 rows); greedy tokens and `prompt_logprobs` identical to main; a seeded sampled request (temperature, top-k, top-p, a repetition penalty, logprobs) identical to main's.
   3. **No tape is emitted for a model with a forward.** The pool reads its rungs and buckets from the forward's consts. End-state test: an `scr` built for the three models compiles no tape row for them (`ClassedTape` rows in `OUT_DIR`: 0), with its build time and binary size against main's. After 3.2 a forward pool still reads five facts off its tapes (`pool.rs` `pick_rung`, `PickedRung::scratch_sizes`, `bucket_forward`, `bucket_for`; `worker.rs:910-958`; `gpu_worker.rs:1502`), measured over every rung of the three models: its KV cap rungs (each bucket's are the forward's `CAPS`), its scratch (roped K and the decode split's partials, a function of bucket and cap alone — the same under every device class and addressing; split-K none), its logits rows (every row: a dense head, main's `LogitsRows::Bucket`), `plays_result` (true) and its weight bytes. Two steps:
      1. **3.3a — The pool reads no tape for a model with a forward.** Its rungs carry the forward's caps (`MetalRungs::forward`), and the pool's choice of tapes or forward is a type (`PickedRung`: `Tapes` or `Forward`). The forward needs no device class or addressing to pick (one code path; it indexes the KV as the chunked rung does). Scratch is declared by the kernels that bind it, beside their bindings (`scratch(RopedK = …)` on the rope-once kernels, `scratch_rows(Moe = …)`, bytes per row a step brings, on the int8 decode split), and reported at each launch to the sink; the bake (`scr`'s build) records each bucket and cap's largest, and whether a step other than a decode launches it (main's `SplitSteps`), and registers it with the kernels; the pool sizes each worker's scratch from its model's. A restated rule would repeat the declarations' conditions and priorities, which decide which kernel binds it. The logits hold every row of a bucket, a const of its step. The weight bytes are the forward's: each weight a GEMM reads, once a layer (`Forward::WEIGHT_BYTES`; the frontend records the weights its GEMMs read). Gate: each worker's scratch equal to main's at every bucket and cap of the three models; chat tokens, `prompt_logprobs` and the seeded sampled request identical to main's; CI's metal tests.
      2. **3.3b — The model crate emits no tape for a model with a forward.** Its bucket rows are tapeless (no tapes, kernels, arena or slot table), and the metal lowering and the tape bake skip it. The tests that read smollm2's tapes read its forward: `tape_hashes` pins its bake's keys; `tape_moves` (the purity metric's copies leaf) counts its launches of the kernels whose declarations say they only move values (a declaration must say which it does, as `KernelId::work` must); `lm_head_play`'s claim (the head runs something, writes no KV) holds of the forward's head. Gate: the end-state test; the three models' tokens, `prompt_logprobs` and sampled request identical to main's; CI's metal tests; purity.

Nothing is deleted until the proof holds. After it does, each arch moves to the generated forward, and the old pipeline goes when its last caller does.
