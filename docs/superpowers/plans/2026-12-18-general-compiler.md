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
| **Workload rungs** | `@forward(workloads=[…], sk_buckets=[…])`, Metal's KV cap ladder (`static_tape.rs:1372`), device classes (`:1322`) | Const type parameters `M`, `Sk`, `Cap`, `G`. Each rung is one monomorphized instantiation, and per-rung choices are `const` branches rustc folds. A generated `static FORWARD_TABLE` maps `(m, sk, cap, codec)` to fn pointers. Load-time pruning drops rows. |
| **State** | `KvCachePool`, sliding groups in `ForwardCtx`, `GdnStatePool`, MLA `Values::KeyLeading`, the `kv_codec` pass + `kv_int8.rs`, `draft_ring` | Typed state: `PagedKv<KvHeads, HeadDim, Codec>`, `SlidingKv<Window, …>`, `GdnState<ConvDim, StateDim>`, `MlaLatent<KvLoraRank, RopeDim>`, `DraftRing<…>`. A generated `State` struct has one field per layer class. Ops take state by `&`/`&mut`, so the borrow checker enforces append-before-attend and the type picks the kernel. Pool sizing reads the state type's consts. `--kv-cache-dtype` selects a table row. |
| **Kernels** | hand-written `.metal` (23.2k), Spyre Triton `kernels/*.py` (11, behind 43k lines of front end and splice) | Each target's op library (`impl Ops for Metal`) is the whole per-target surface: one body per op signature, specialized on storage, state and rung types. Kernel sources stay as they are first. Generating them from a kernel DSL comes after. |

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

1. **Compile-time arena offsets.** Ownership gives liveness. Keeping buffer offsets compile-time constants (the invariant) needs either const evaluation of the forward's allocation sequence or a build-time recording run. The proof uses a runtime free list and measures what it costs.
2. **Fusion.** rustc does not fuse GPU kernels. A fused kernel is an op the prelude calls explicitly.
3. **Spyre** compiles a per-layer graph with its device compiler. Its op library records a graph instead of dispatching, so its compiler's inputs stay constants.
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

Nothing is deleted until the proof holds. After it does, each arch moves to the generated forward, and the old pipeline goes when its last caller does.
