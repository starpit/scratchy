# Six DSLs; rustc is the compiler (#1768, re-plan)

Base: main at 798d647292.

## The idea

scratchy is a proc-macro compiler. A proc macro translates; it should not compile. Every input is a DSL. `#[forward]` translates each DSL into types and generated Rust, and **rustc is the general-purpose compiler underneath**. rustc does the constant folding, the per-rung monomorphization, inlining, shape type-checking and ownership-based liveness.

The ~70k lines of shared-compiler + Metal-compiler code (10 IRs, tapes, folding, colouring, re-roll, `MetalStep`, `lower_one`, kernel constants, pickers) are a second compiler we wrote by hand inside the macro. It goes.

The seed already exists:
- `crates/compiler/frontend/src/typed_emit.rs` emits each DSL forward as a Rust function over the op signatures in `crates/compiler/macros/src/typed_shapes.rs`, which have empty bodies (`rmsnorm` :567, `gemm` :572).
- rustc type-checks that function and `Trace` (:295) runs it once to record shapes.
- Then the custom pipeline compiles the model a second time.

In the new design, that generated function **is** the program.

## The six DSLs and what each one becomes

| DSL | Source today | Becomes |
|---|---|---|
| **Model** | `crates/models/arch/dsl/*.py` (1,665 lines, 32 arches) | `fn forward<O: Ops, M, Sk, Cap, G>(o, w: &Weights<O>, s: &mut State<O>, i: Inputs<O, M>)`: the same body `typed_emit` emits today. The layer loop is a real `for`, run over layer classes. Composites live in a DSL `prelude.py` once the DSL has `def`. |
| **Checkpoint** | `configs/<arch>/<stem>.json` (dim values), `weights.json` (shapes in dims), `arch.json` (names, renames) | Dim marker types with const values per config (`HiddenSize::N = 576`), plus the generated `Weights` struct with typed fields and its load code (checkpoint name → field). |
| **Quant** | `crates/models/quantization/schemes.json` + `presets/*.json` | Each weight's storage type, e.g. `W2<K, N, MlxAffine<B4, G64>>`, `Dense<Bf16>`, `Fp8Block<…>`, with its load code (codes, scales, offsets by suffix and elem). A new preset is data; a new scheme with a new kernel is one `impl`. |
| **Workload rungs** | `@forward(workloads=[…], sk_buckets=[…])`, Metal's KV cap ladder (`static_tape.rs:1372`), device classes (`:1322`) | Const type parameters `M`, `Sk`, `Cap`, `G`, and the tensor-parallel world `Tp` (`TpWorld<N>`, `crates/core/tp-world`, selected by `tp/N`). A weight's shard is part of its `Weights` field type, and the all-reduce is an op the forward calls, so `crates/compiler/subtile/src/tensor_parallel.rs` has no role. Each rung is one monomorphized instantiation, and per-rung choices are `const` branches rustc folds. A generated `static FORWARD_TABLE` maps `(m, sk, cap, codec)` to fn pointers. Load-time pruning drops rows. |
| **State** | `KvCachePool`, sliding groups in `ForwardCtx`, `GdnStatePool`, MLA `Values::KeyLeading`, the `kv_codec` pass + `kv_int8.rs`, `draft_ring` | Typed state: `PagedKv<KvHeads, HeadDim, Codec>`, `SlidingKv<Window, …>`, `GdnState<ConvDim, StateDim>`, `MlaLatent<KvLoraRank, RopeDim>`, `DraftRing<…>`. A generated `State` struct has one field per layer class. Ops take state by `&`/`&mut`, so the borrow checker enforces append-before-attend and the type picks the kernel. Pool sizing reads the state type's consts. `--kv-cache-dtype` selects a table row. |
| **Kernels** | hand-written `.metal` (23.2k), Spyre Triton `backends/spyre/kernels/*.py` (behind 43k lines of front end and splice) | **The splice is the op body.** Each target's `impl Ops` is its whole per-target surface: one body per op signature, binding that op to its kernel, with the kernel's constants (Spyre's Triton `tl.constexpr`s, Metal's function constants) read off the op's storage, state, rung and tp types. The kernel's own parameter list is the DSL the macro translates into a typed Rust kernel item, so a body is a typed call rustc checks — not `kernel_spec`'s strings (`"desc_x"`, `ce("M", …)`, `triton/splice/src/lib.rs:4589`). A fused kernel is spliced by the body of the op impl that selects it. Kernel sources stay as they are first. |

## Kernels are declared once, in their own source

The inventory is each target's kernel directory (`backends/spyre/kernels/*.py`, `backends/metal/crates/metal/shaders/*.metal`); nothing lists the kernels or restates their ABI. A kernel states, in its own language:

- **the op it implements**, a row of the `ops!` table, and what it requires of that op's types (weight storage, KV codec, gain form, rows, device class) when several kernels implement one op;
- **its parameters, named as the op's operands** (`x`, `w`, `out`), bound by name and never by position;
- **its constants, named as the op's dims and config scalars** (`T`, `D`, `rms_norm_eps`). Anything derived from them (`BLOCK_M`, `INV_D`, threads per row) is computed in the kernel as a constexpr, never folded on the host;
- **its grid**, as arithmetic over the same names.

The macro translates each declaration into a typed Rust kernel item, and each op's `impl Ops` body (the splice) into a `const` choice among the kernels declared for that op. A call that no kernel accepts is a rustc error at the forward's generated line, through an unimplemented trait whose `on_unimplemented` names the op and its types. That is the totality Spyre's registry holds by E0004 today, without the registry.

Per target, only the launch primitive stays hand-written. Metal's compiles the specialized kernel (as `aot.rs` already does at build time, through `baked.h`) and encodes the dispatch. Spyre's runs Triton → TTIR → KTIR → SuperDSC into a bundle.

Deleted by this:
- **Spyre:** the registry rows (`rmsnorm_row` and the other `*_row` functions, `triton/splice/src/lib.rs`) and `kernel_spec` (`:4589`), which restates each kernel's parameters and constexprs as strings.
- **Metal:** `KernelId`, `kernel_constants.rs` (each kernel's `SCRATCHY_CONSTANT` slots restated as a struct), the symbol tables, the lowering arms (whose bindings "must match" the shader), and the pickers. Today's tuned choice thresholds become the kernels' declared requirements, carried over unchanged.

## What gets deleted

All of the following has no role once rustc compiles the generated forward:

- the classified / `cfg` / `fuf` / `to_wavefront` chain;
- `SubtileIR` → `SubtileTape` → folding → colouring → re-roll;
- `MetalStep`, `steps_from_tape`, `lower_one`, `kernel_constants.rs`, the pickers, `KernelId`, `quantized.rs` selection, `RuntimeGate`;
- `static_tape.rs`'s rung loop;
- the per-case `quote!` in `codegen.rs` / `lib.rs`;
- the hand JSON parsing of the checkpoint and quant DSLs.

What we write instead:
- the DSL → Rust translator;
- the op signatures;
- one op library per target;
- the runtime player and pools.

## Open problems (to be solved in code, not assumed)

1. **Compile-time arena offsets: scoped bump arenas** (Goose's memory model, done in Rust). The generated forward allocates every intermediate from a scope (a layer; within it, its halves), which bumps from its parent's base and resets when it ends. Every buffer borrows its scope (`Buf<'s, …>`), so a use after its scope is a borrow-check error. Every size is a const, so the macro emits each offset as a literal (stable Rust has no `generic_const_exprs`) and rustc checks the lifetimes. The forward's crate is `#![no_std]` without `alloc`. This is the one form for both targets: SuperDSC holds HBM and LX addresses as literals, and Metal keeps the compile-time offsets today's tape carries. Gate: arena bytes no larger than main's colouring.
2. **Optimizations are not dropped.** Each of today's passes becomes something rustc does:
   - fusion: an op returns a lazy value, and the consuming op's trait impl selects (and splices) the fused kernel;
   - kernel choice per rung and device: `const` branches on the rung's parameters;
   - re-roll: the Rust `for` over layers;
   - fences and play-live: from each statement's reads and writes, which the macro reads off the DSL text.
   Gate: the same dispatch count, no more fences, and no larger arena than main's.
3. **Spyre is not a special case.** It is the same generated forward and the same `Ops` trait. `impl Ops for Spyre` is evaluated at build time, and rustc produces its bundles as it produces every other compile-time constant: no graph recorder, no separate graph, no per-layer-class machinery beyond what the forward's types state.
   - **The device element is a target const.** Spyre computes in dl16, staged as fp16 images, with i32 index tables. `impl Ops for Spyre` states the element and index types once, as associated consts, read by the kernel bindings and by the load code that restages a bf16 checkpoint (`stage_weight.rs`).
   - **MoE is one op signature**, `moe(x, router_logits, …)`, with token count as a rung type. It is never a prelude composite, so nothing pattern-matches it back together (replaces the `RoutedBlock` fold, `routed_block.rs`).
4. **tk-rs** reads `macros/src/handoff.rs` and `GpuWeights`. It moves to an op library of its own.
5. **Performance parity.** Host-side encode cost per step versus today's tape player is measured, not assumed.

## The proof

Branch `feat/generated-forward`.

1. **smollm2-135m, dense bf16.**
   - Generated: dim types, `Weights`, `State { kv: PagedKv<3, 64, Bf16> }` and the rung table.
   - `impl Ops for Metal` covers embed, rmsnorm, gemm, rope_append, attention, add, silu·mul and lm_head. Each body uses today's kernel.
   - smollm2's `MetalWeights::forward` calls the generated forward.
   - Gate: `scr chat -m smollm2-135m --temperature 0` produces tokens identical to main on the same UTC date, on a short prompt and on a long one that crosses `Sk` rungs. Also measured: TPOT and TTFT against main.
2. **The same model under an MLX affine 4-bit preset.** The storage type selects the kernel. Gate: token parity with main.
3. **The same model with int8 KV.** The state codec type selects the kernel. Gate: token parity with main.

4. **Spyre: granite-3.1-8b-instruct, fp8-dynamic-per-channel, tp/4.** Build with `cargo card --features model/granite-3.1-8b-instruct,quant/fp8-dynamic-per-channel,tp/4` on a card host.
   - Gate: the baked bundles are byte-identical to the sha256 pins in `backends/spyre/crates/models/tests/bake_artifacts/` (granite 2b tp1 and 8b fp8 tp4).
   - Then `spyre chat --temperature 0` produces tokens identical to main.

Nothing is deleted until the proof holds. After it does, each arch moves to the generated forward, and the old pipeline goes when its last caller does.
