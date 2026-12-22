# Generated inference: the axes and how they compose

> Base `10100a03ac` (upstream/main). Nothing is built. The design is the orthogonal axes, one
> macro per axis, and how they compose. Each macro's grammar is written in the commit that builds
> it and audited there.

## The owner's words

- "at build.rs time, we scan the kernels (metal files for metal, or triton for spyre) to populate
  a) generic rust functions that invoke those kernels; b) a claim inventory". Owner, 12-21:
  "build.rs does not scan the fucking kernels". The `kernel!` declarations are the scan, and
  nothing parses a shader.
- "the forward math gets translated into the AST as we do now. however, the AST MUST preserve the
  genericity over Workload, Quant, Checkpoint."
- "the AST is claimed by the claim inventory, which maps every operation to a kernel shim"
- "the procmacro then generates a) rust functions that are generic in those ways and that will
  simply invoke the kernel shims; b) weight loaders that are also generic"
- "no CFG, no FUF, no wavefront, no subtile, no tape, no reroll"
- "kernels claim AST subtrees"; "THIS IS WHAT TEMPLATE EXPANSION IS FOR"; "the plan didn't say
  you rewrite kernels"
- "state of FUCKING EXPLICIT"; "GDN, MLA, SWA, KV, these are all mechanisms that cannot require
  hacking the compiler"; "no more mla versus swa versus gdn MADE UP BULLSHIT"
- "weight loading has to be 100% generated code"; "the tokenizer is a build time artifact"
- "every text py endfs with sample"
- "the "output" and the "forward" are orthogonal."
- "infer! = forward! o output!  where "o" is composition"
- "this means we need a pipeline! for vision and drafters and world"
- "ONCE WE HAVE THE DEGREES OF ORTHOGONALITY AND HOW THEY COMPOSE IT TRULY WILL BE SIMPLE"
- "coloring solves this"; "we shouldn't need an arena, this should all be statically knowable"
- Per-request features: "hyper-specialization and const generics and kernel templates"
- Slower than main: "we need to make sure that is not the case"
- "we aren't going to pull in main's debts"; "we can just ignore M1 for now"
- "why are you trying to coexist with the old cfg->fuf->tape bullshit?"
- "why would you not make int8 kv the default like it is now?"
- World models: "it is ok if the initial plan only needs minor tweaks or pure extensions"
- "we need strong type safety in all of this and to minimize bullshit strings and dynamicity. all
  of this, or most of it, can be copy- and alloc-free (i realize not entirety) and also fully
  procmacro expansion."
- "you captured that this replaces the FUF->tape path, right? it's ok to break the build while we
  shift over"
- Owner, 12-22: "the plan is probably misleading on quant!... quant! and checkpoint! purely turn
  the json files into rust types. then forward! turns the forward into a rust function that is
  generic over Checkpoint and Quant."

## The axes

| Axis | What it states | Where it is stated |
|---|---|---|
| Forward | the model's math, including its state as typed values it takes and returns | `crates/models/arch/dsl/<arch>.py` |
| Output | what an inference returns from a forward's values | `output!` |
| C | the checkpoint's numbers | `configs/<arch>/<stem>.json` |
| Q | how each weight is stored | the quant presets |
| W | the shapes an inference runs | the workloads |
| State | a state's type | `state!` |
| Kernels | what each kernel claims | `kernel!` over the target's shaders |
| Device | the chip | `device!` |

## The macros

| Macro | States | Reads | Emits |
|---|---|---|---|
| `device!` | one chip (Metal: `AppleGpu<GEN, ULTRA>`) and its facts | nothing | the device type |
| `kernel!` | one kernel: the subtree it claims, its constants as expressions of C, Q, W and the state types, and its buffers with each one's role (read, written, written in place) | its own declaration; nothing parses a shader | (a) the generic Rust function that invokes the kernel, (b) its claim-inventory entry, with the buffer roles coloring reads |
| `state!` | a state's type: rows or fixed, element, shape, retention, rollback, as expressions of C, Q, W | C, Q, W | the state type |
| `forward!` | the model's math, generic over C, Q, W and D, taking and returning its `state!` values | the `.py`, the `kernel!`s, the `state!`s | generic Rust code: the forward function calling the kernel shims, its weights struct and its loader |
| `output!` | what an inference returns: sampled tokens, logprobs, prompt logprobs, a pooled embedding, captured hidden states, image embeddings, frames | its declaration, the `kernel!`s | generic Rust code: the output function calling the kernel shims |
| `infer!` | `forward! ∘ output!` | one `forward!`, one `output!` | generic Rust code: one function calling the forward, then the output |
| `pipeline!` | `infer!`s connected output to input; a stage may repeat a count set by W | `infer!`s | the composed functions |

## How they compose

1. `infer! = forward! ∘ output!`: exactly one forward and one output.
2. An `output!` composes with any `forward!` that produces the values it reads. One that doesn't
   is a build error.
3. Every text `infer!`'s output samples. Logprobs and prompt logprobs are values that output
   returns beside the tokens; an inference that returns none never computes them.
4. A `state!` appears only as a forward's input and output. The pool is sized from the state
   types, and the scheduler reads their retention and rollback.
5. The `kernel!`s claim the composed AST for the `device!`. An op no kernel claims is a build
   error.
6. Coloring places every value from the claimed kernels' buffer roles. A value written in place
   keeps its input's buffer. A written value takes a slot live from that write to its last read.
   A read takes nothing new. Every offset is static, fixed at expansion, and there is no arena.
7. `pipeline!` connects `infer!`s, one's output to another's input:
   - vision: the vision `infer!`'s image embeddings feed the text `infer!`;
   - drafters: the target `infer!`'s captured hidden states feed the drafter `infer!`, which
     repeats K times, and its tokens go back to the target `infer!` to verify;
   - world: text encoder, then the denoiser repeated once per denoise step, then the VAE.

Each macro reads only what its row lists. Nothing else crosses between them.

## Types, strings, dynamicity, copies, allocation, expansion

- **Composition is type-checked.** Each macro emits types, and composition is checked by the
  compiler:
  - an `output!` that reads a value its forward doesn't produce doesn't compile;
  - a `pipeline!` edge whose output type isn't the next stage's input type doesn't compile;
  - a `state!` passed to a kernel claiming another state type doesn't compile;
  - an inference whose request asks for a value its output doesn't return doesn't compile.
- **Every quantity is a type.** Extents, counts, slots and elements are newtypes or const
  generics, never a raw integer crossing an API.
- **No strings.** Kernels, states, outputs and stages are types, never names looked up at run
  time. A string appears only where an external API takes one, such as the Metal function name a
  pipeline is built from, and there it is a generated constant.
- **No dynamicity.** There are no trait objects, no enum selecting code at run time and no run-time
  shape checks. A per-request feature selects a compiled instance (const generics, template
  expansion); it never branches inside one.
- **Copy-free and allocation-free.** A step allocates nothing and copies nothing. The weight
  loader places bytes once, where the kernels read them. The exceptions are the ones that can't be
  avoided, such as a step's host inputs reaching the device. Each is named in the commit that
  introduces it, with its bytes.
- **Fully procmacro expansion.** Claims, instantiation, coloring, placement and the loader are all
  resolved at expansion. The generated code is straight-line shim calls with literal constants.
  Nothing is analyzed, looked up or decided at run time.

## What main's pieces become

- `dsl/*.py` → `forward!`s.
- The sampler, logprobs, pooling and draft capture → `output!`s. `draft_capture.rs` goes.
- Main's `.metal` shaders → `kernel!`s, with every shader unchanged.
- KV, windowed KV, MLA's latent rows, the recurrent states and the draft windows → `state!`s.
  The mechanism op kinds go.
- Vision models and drafter pairings → `pipeline!`s.
- Main's engine and scheduler stay. The scheduler reads the `state!` types in place of
  `swa_groups`. The Metal worker calls the generated function where the tape player was.
- Int8 KV stays the default.

## What goes

This replaces the FUF→tape path.

- CFG, FUF, wavefront, subtile, tape and reroll.

### The deletion commit

It removes whole crates, directories and files, about 94,900 lines, and drops them from the
workspace manifests. It edits no file's contents. What still references them (the worker's
`play`, the `#[forward]` entry in `macros/src/lib.rs`, Spyre's lowering from subtile) stays
broken until the step that replaces it.

| Path | Lines |
|---|---|
| `crates/compiler/subtile/` (whole crate) | 26,540 |
| `crates/compiler/macros/src/`: `cfg.rs`, `fuf.rs`, `to_wavefront.rs`, `tp_lowering.rs`, `rows_lowering.rs`, `handoff.rs`, `codegen.rs`, `target.rs`, `vision_glue.rs`, `weight_bindings.rs`, `weight_vocab.rs`, `workload.rs` | 15,081 |
| `crates/compiler/frontend/src/draft_capture.rs` | 165 |
| `backends/metal/crates/compiler/` (whole crate) | 10,200 |
| `backends/metal/crates/metal/src/tape/` | 27,231 |
| `backends/metal/crates/metal/src/interpreter/` | 13,811 |
| `backends/metal/crates/metal/src/`: `from_tape.rs`, `off_tape.rs`, `op_abi.rs`, `targets.rs`, `forward_ctx.rs`, `sparse_arena.rs` | 1,856 |

Manifests: the `crates/compiler/subtile` member and `scratchy-subtile` entry in the root
`Cargo.toml`, and the `crates/compiler` member and `scratchy-subtile` entry in
`backends/metal/Cargo.toml`.

### The second deletion commit

The rest of `crates/compiler/macros` goes too: the whole crate, its tests and its example. Its
`config.rs` and `quantization.rs` are built on FUF, subtile, `codegen` and `TargetEmitter`, and
every remaining module and test reads them. So it is the ladder's pipeline library, not something
the new compiler reads.
- Removed: `crates/compiler/macros/` and its `crates/compiler/macros` member in the root
  `Cargo.toml`.
- Moved, as data only: `crates/compiler/macros/tests/{weight_headers,bundle_headers}/` to
  `crates/compiler/frontend/tests/`. These are public checkpoints' header entries, and the
  generated loader's tests will read them.
- Edited: `crates/compiler/frontend/src/lib.rs` drops `pub mod draft_capture;`.

What stays is the front end: `parse_python`, `ast`, `classify`, `classified`, `hf_config`,
`weights_manifest`, `dim`, `bundles`, `carrier_facts` and `typed_emit`. The mechanism op kinds in
`classified.rs` go in the `state!` step.
- The mechanism op kinds, the per-layer attention class, `draft_capture.rs` and the scheduler's
  `swa_groups` branch.

## The gate

- Greedy text identical to main at `--temperature 0` on every model the build covers.
- Startup, TTFT and decode no slower than main, measured ABBA.
- Pools no larger than main's.
- No mechanism or model name in any macro, the compiler, the worker or the scheduler.
- `scratchy-purity` against upstream/main: no regressions.
- Compile-fail tests for each composition error listed under "Types".
- A step's allocation count is zero, by main's per-thread allocation counter.
- The generated code holds no `dyn`, no run-time string and no run-time shape check.

## Order

- Step 0 records main's baseline.
- The next commit deletes the ladder. No adapters and no coexistence.
- The build may be broken on the branch while it shifts over. Nothing is kept green by a stub, a
  shim to the old path or a disabled test.
- The branch rebuilds carrier by carrier, `llama.py` first, and merges only when the gate passes.

## Step 2: `llama.py` on smollm2-135m, generated

> My design, not the owner's words. Strike what is wrong.

Everything in step 2 is generated from C, Q, the forward and W. Nothing is written by hand per
model, per point or per instance.

### The generated code is generic Rust

- **`forward!` turns `llama.py` into generic Rust code:**
  - the forward itself, `fn llama<C: Checkpoint, Q: Quant, W: Workload, D: Device>(…)`, whose
    body is the `.py`'s math as calls of kernel shims;
  - its weights struct, in which each weight's storage is a type of `Q` and its shape is consts of
    `C`;
  - its weight loader, generic the same way.

  The forward takes its typed inputs and `state!` values and returns its outputs and next
  state.
- **`output!` turns its declaration into generic Rust code** the same way, for example
  `fn generate<…>(logits, …) -> Tokens`.
- **`infer!` composes the two**, `forward! ∘ output!`: a generic Rust function that calls the
  forward and then the output on the forward's values. That is all it does.
- **Every axis is a type, and the types are generated**, so the generated forwards and kernels
  can be instantiated with them:
  - **HF config → `Checkpoint`.** Each `config.json` in the build's scope (the `model/<stem>`
    features, as today) becomes a generated Rust type implementing `Checkpoint`, with each of
    its values as a const. The arch's defaults (`arch.json`) and derived facts (`head_dim` where
    the config omits it) are const expressions in that generated code, evaluated by rustc. The
    weight shapes in `weights.json` are const expressions over the same consts.
  - **Quant preset → `Quant`.** Each preset JSON in scope becomes a generated Rust type
    implementing `Quant`, carrying what its JSON states and nothing else. `quant!` knows no
    forward and no weight list: which storage a weight of the forward gets is resolved by
    `forward!`, whose function is generic over `Checkpoint` and `Quant`. Step 2 is dense bf16.
  - Each workload point of `W` is a type, carrying tokens per step and the rest.

  The JSON is read once, only to emit these types. Nothing reads a config at run time, and
  nothing reads it into a string-keyed map.
- **rustc evaluates everything.** Every extent, element and constant is a Rust const of `C`, `Q`,
  `W` and `D`.

### Template expansion is monomorphization

- **`kernel!` emits a shim generic over the claimed values' types.** Its constants are consts
  computed from those types by the declaration's expressions. Its symbol is a const picked by the
  element types, and its key (symbol and constants) is a const.
- **One instance per use.** Instantiating the forward at a concrete `C`, `Q`, `W` and `D`
  instantiates every shim it calls. That is the template expansion: one instance per use, with
  that use's shapes and storage.

### The `.py` becomes Rust, and rustc resolves it

- **No names are looked up, and nothing is matched as a string.** `forward!` emits the `.py` as
  Rust tokens.
  - Each call becomes a call of a Rust item.
  - Each parameter and local becomes a typed Rust value.
  - Each bare name that is not a parameter, local or weight becomes a const of the checkpoint,
    `C::NAME`.

  rustc resolves and type-checks every one. A config fact the checkpoint lacks is a rustc error
  at that checkpoint's type.
- **An op is the Rust item a call names**, and `kernel!` emits the items it claims. A call that
  no `kernel!` claims doesn't resolve, which is a build error from rustc.

### The cover is chosen at expansion, on stable Rust

- **Why the macro chooses (owner: no nightly).** Stable Rust has no specialization. So a fused
  kernel's claim, such as `rmsnorm(add(a, b), w)`, and a smaller one, `rmsnorm(x, w)`, can't
  both be impls for rustc to choose between.
- **How it chooses.** `forward!` (and `output!` for its own body) chooses the cover at
  expansion. It matches the AST against the `kernel!` patterns as Rust paths and token trees,
  covers every op exactly once, and takes the cover with the fewest kernels. A tie is a build
  error.
- **rustc checks the result.** The generated code calls the chosen kernels' shims, and rustc
  type-checks each call: element types, extents and state types. A wrong type, or an instance
  that doesn't exist, fails the build.
- **Conditions become consts.** Where a claim's `requires` depends on C, Q, W or D, the
  alternatives are emitted under a const condition, and rustc keeps exactly one per
  instantiation. If none holds, or two do, const evaluation fails.

### Coloring is a const fn

The lifetimes come from the AST and the claimed kernels' buffer roles, fixed at expansion:
- a value written in place keeps its input's buffer;
- a written value is live from its write to its last read;
- a read takes nothing new.

Sizes come from C, Q and W. `forward!` and `output!` each emit a const fn that colors their
values. `infer!`'s composition colors across both, so the forward's values that the output
doesn't read are dead before the output's are written. Each instantiation's offsets and region
size are consts. There is no arena and nothing runs at run time.

### The bake compiles exactly the monomorphized instances

- **The models crate names the build's instantiations.** Its build script compiles the same
  generated code for the host, as a build dependency. It calls that code's generated instance
  list (every shim's key, as rustc evaluated it) and runs main's bake on exactly those keys.
- **Shims read a const table.** The build script writes a const table from key to metallib, with
  one `include_bytes!` per instance. Each shim reads its metallib from that table in a const, so
  an instance without one fails const evaluation, which is a build error.
- **No key is written by hand**, and the Metal compiler checks every instance's constants.

### The declarations

- **`kernel!`** states one kernel's own facts: its shader library, its symbol per element type,
  the subtree it claims, its constants and grid as expressions of the claimed values and `D`, and
  each buffer's role. For example, from `rmsnorm.metal`:

  ```rust
  kernel! {
      rmsnorm in "rmsnorm",
      symbols: {
          (elem(x), elem(w)) = (f16, f16) => rmsnorm_f16_s_f16_specialized,
          (elem(x), elem(w)) = (bf16, f16) => rmsnorm_bf16_s_f16_specialized,
          (elem(x), elem(w)) = (bf16, bf16) => rmsnorm_bf16_s_bf16_specialized,
          (elem(x), elem(w)) = (f16, bf16) => rmsnorm_f16_s_bf16_specialized,
      },
      claims: { y = rmsnorm(x, w, eps = eps) },
      const: {
          RMSNORM_M = rows(x),
          RMSNORM_HIDDEN_SIZE = cols(x),
          RMSNORM_EPS = eps,
          RMSNORM_WEIGHT_OFFSET = 0.0,
          RMSNORM_THREADS = min(D::MAX_THREADS, round_up(cols(x), D::SIMD)),
      },
      bind: { output = write y, input = read x, weight = read w },
      grid: [rows(x), 1, 1] of [RMSNORM_THREADS, 1, 1],
  }
  ```

- **`device!`** declares `AppleGpu<const GEN: u32, const ULTRA: bool>` and its hardware facts as
  consts: `SIMD = 32`, `MAX_THREADS = 1024`, `NAX = GEN >= 17`. At load, `architecture.name` is
  matched once against the build's device types.
- **`state!`** declares `Kv` as `Rows` with `layers: num_hidden_layers` and parts `keys` and
  `values`, each `[num_key_value_heads, head_dim]`. Its storage is `Narrowest` (int8 for llama, as
  on main), with retention `All` and rollback `Truncate`.
- **`output!`** declares `Generate(logits) -> Tokens { tokens = sample(logits, params) }`.
- **`llama.py`** takes its inputs and state as typed parameters, writes `eps` at each `rmsnorm`,
  and returns its state. Its body below `import torch.nn.functional as F` becomes:

  ```python
  @forward
  def llama(input_ids: Tokens, positions: Positions, kv: Kv, slots: Slots, blocks: Blocks):
      rotary = rope_table(rope_theta, head_dim, rope_scaling)
      hidden_states = embed(input_ids, embed_tokens)
      for layer in range(num_hidden_layers):
          normed = rmsnorm(hidden_states, input_layernorm[layer], eps=rms_norm_eps)
          q = rope(gemm(normed, self_attn.q_proj[layer]), positions, rotary)
          k = rope(gemm(normed, self_attn.k_proj[layer]), positions, rotary)
          v = gemm(normed, self_attn.v_proj[layer])
          kv[layer] = append(kv[layer], k, v, slots)
          attn = attention(q, kv[layer], blocks)
          hidden_states = add(gemm(attn, self_attn.o_proj[layer]), hidden_states)
          normed2 = rmsnorm(hidden_states, post_attention_layernorm[layer], eps=rms_norm_eps)
          gate = silu(gemm(normed2, mlp.gate_proj[layer]))
          up = gemm(normed2, mlp.up_proj[layer])
          hidden_states = add(gemm(gate * up, mlp.down_proj[layer]), hidden_states)
      logits = gemm(rmsnorm(hidden_states, norm, eps=rms_norm_eps), lm_head)
      return logits, kv
  ```

### The worker

The worker keeps its engine-facing half. Its model-facing half becomes one generic call,
`GpuWorker<I: Inference>`. The config.json lookup at load is the one sanctioned lookup: one match
over the build's instantiations.

### Commits, in order

Each commit is small. metal-coder stages it, and I audit and commit it. Every test runs on
instances generated from a real checkpoint's config (smollm2-135m), never on values picked by
hand.

0. Manifests. Done in `df153a412f`.
0b. The third deletion, the rest of the old path. Whole crates, directories and files only:
    - `crates/compiler/src`, `crates/compiler/ir`, `crates/compiler/const-tokens` and
      `crates/models/build`, with their manifests and workspace members;
    - `backends/metal/crates/models/build.rs` and `backends/metal/crates/models/src/`;
    - `backends/metal/crates/metal/src/`, all of it;
    - from `crates/compiler/frontend/src/`, everything except `parse_python.rs`, `ast.rs` and
      `lib.rs`, which keeps only its `ast` and `parse_python` lines.

    Also gone with those crates, as found on this Mac's redo (2026-12-22): `crates/compiler/tests/`
    (the deleted crate's own two end-to-end tests) and the `scratchy-forward-compiler` and
    `scratchy-ir` workspace-dependency entries in the root and Metal manifests.

    Kept: the parser, the AST, `backends/metal/crates/metal/shaders/` and the metal crate's
    `build.rs`, which writes the headers the shaders include. `gpu_worker.rs`'s model half goes
    in commit 7, where the worker is rebuilt.
1. The parser and the AST, extended, never redone. A carrier written in today's forms parses
   exactly as now, and every existing parser test stays unchanged.
   - **Parameters.** `def NAME(p: T, …)` becomes `Ast.params: Vec<Param { name, ty }>`.
     - Every parameter is annotated with one identifier.
     - A carrier with parameters takes its inputs from them; a parameter shadows a prelude name.
     - A carrier with `()` is unchanged.
   - **Multiple returns.** `return a, b, …` becomes `Ast.returns: Vec<Ident>`. A single
     `return x` keeps today's rule.
   - **Indexed assignment.** `NAME[IDENT] = expr` becomes
     `Stmt::AssignIndex { target, index, value, line }`.
   - **The parser checks forms, never names.** Whether a returned name, an assignment target or
     an index resolves is rustc's check once `forward!` emits the AST as Rust. The parser
     doesn't repeat it.
   - **Keyword arguments.** `op(a, b, name=expr)` becomes `Expr::Call { op, args, kwargs }`.
     Keywords come after the positional arguments. They are admitted only in a carrier with
     parameters, so `x = g(a, k=1)` in a `()` carrier stays the parse error its existing test
     expects.
   - **The parser and the AST only.** There is no classified program and no classifier.
     `forward!` emits the AST as Rust. No `OpKind` exists or is looked up. The ops that exist are the items `kernel!` emits. A kernel constant the
     `.py` doesn't write comes from the claim's own pattern: `rmsnorm(x, w, eps=…)` is claimed
     with `RMSNORM_WEIGHT_OFFSET = 0`.
   - **`llama.py`** is edited to the form in "The declarations".
   - **Tests.** Every existing parser test passes unchanged. New tests parse the edited
     `llama.py`, covering its parameters, the `kv[layer]` assignment, the `eps` keywords
     and the two returns. Each new parse error (an unannotated parameter, a keyword before a
     positional) has its own test.
2. `checkpoint!` and `quant!` (owner: "hf_config -> Checkpoint", "quant preset -> Quant"),
   invoked once per arch in `crates/models/arch`. A forward is generic over a checkpoint and
   never reads one.
   - **`checkpoint!` emits the arch's `Checkpoint` trait**, with one associated const per numeric
     or boolean field that every one of the arch's configs states, plus each defaulted or derived
     field. A field only some configs state is not in the trait unless `arch.json` gives it a
     default. The configs are first hoisted (`text_config`,
     `rope_parameters`) and the arch's `arch.json` aliases applied. `torch_dtype` becomes the
     associated type `Elem` (bf16, f16 or f32).
   - **The implicit values are the trait's default consts**, as const expressions over its other
     consts, evaluated by rustc. They are the logic `checkpoint!` uses, and no checkpoint
     carries a hack:
     - the arch's `scalar_defaults` and `bound_defaults`;
     - `head_dim`: `qk_nope_head_dim + qk_rope_head_dim` for an arch whose configs have them,
       else `hidden_size / num_attention_heads`;
     - `num_key_value_heads`: `num_attention_heads`;
     - `sliding_window_global_remainder`: `sliding_window_pattern - 1`;
     - an all-MoE `intermediate_size` from its shared expert;
     - the derived dims `weights.json` names.

     There is no "absent means 0".
   - **One type per `configs/<arch>/<stem>.json`**, under `#[cfg(feature = "<stem>")]`,
     implementing the trait with the values its JSON states. A field with no default that the
     JSON omits is a rustc error at that impl.
   - **`null` and object values** such as `rope_scaling` are not generated here. Their form is
     decided when the op that reads them is claimed.
   - **`quant!` is its own commit, 2b.** Like `checkpoint!`, it purely turns JSON into Rust
     types (owner, 12-22): the `Quant` trait and one type per preset JSON in scope, each carrying
     what its JSON states. It does not name the forward's weights or assign them storage; that is
     `forward!`'s, generic over `Checkpoint` and `Quant`. Step 2 is dense, where each weight is
     stored as the checkpoint's `Elem`.
   - **Config files** are every `configs/<arch>/*.json` except `arch.json`, `weights.json` and
     `quantizations.json`. A type's name is its stem in UpperCamelCase (`Smollm2_135m` for
     `smollm2-135m`), and a const's name is its key in SCREAMING_SNAKE_CASE. Integers become
     `u64`, floats `f64` and booleans `bool`. The macro emits `include_bytes!` of every file it
     reads.
   - **Tests** are over the real configs: smollm2-135m's type has `HIDDEN_SIZE = 576` and
     `HEAD_DIM = 64` (from 576 / 9), and `ROPE_THETA = 100000.0` as its JSON states.
   - **Where.** Both macros live in the new proc-macro crate `crates/compiler/inference-macros`.
     `crates/models/arch/src/lib.rs` invokes them for llama in `pub mod llama`.
   - **What goes.** The `crates/models/arch` build script (`scratchy-forwards.rs` and
     `hf_registry_build.rs`) and its registry functions in `lib.rs` are old path: they published
     the scope to the deleted models build driver and used it for the HF name registry. They
     are deleted. The loss is the CLI's build-time HF name completion (`model/hf-completions`)
     until it is rebuilt.
3. `state!`.
4. `device!` and `kernel!`.
5. `forward!`: `llama.py` as generic Rust code. That is the forward function, its cover chosen
   from the `kernel!` patterns, with const alternatives and const coloring, plus its weights
   struct and loader.
6. `output!`: `Generate` as generic Rust code, the same way.
7. `infer!`: `forward! ∘ output!` as one generic Rust function, and the instance list.
8. The bake hand-off: the models crate's build script lists the instances through the host
   build, bakes them, and writes the const table.
9. The worker.
10. The gate against the step 0 baseline.

## Baseline (step 0, recorded 2026-12-21)

- Main at `10100a03ac`, `-p scratchy-target-metal-cli --features model/smollm2-135m`, built in
  `CARGO_TARGET_DIR=/Users/nickm/git/scratchy-target-main`. That binary is kept for the gate's
  ABBA runs.
- `scr chat -m HuggingFaceTB/SmolLM2-135M-Instruct -q "write about the history of france"
  --max-tokens 64 --temperature 0 --bench`, five runs, one after another.
- Greedy reply, identical in all five runs: sha256
  `3389e92fa99213fa7a2862f958f2b4e572f101668a6299733a8c2b97906098a4`.
- Medians of the five runs: startup 69.5 ms, TTFT 5.8 ms, ITL p50 1.05 ms, 928.3 tok/s.

### On this Mac (Apple M5, recorded 2026-12-22)

- Main at `10100a03ac`, the same build command, built in
  `CARGO_TARGET_DIR=/Volumes/Builds/cargo/mfs-main-baseline`. That binary is kept for the gate's
  ABBA runs here.
- The same `scr chat … --bench` command, one discarded first launch, then five runs one after
  another.
- Greedy reply, identical in all five runs and to the sha256 above (reply text, no trailing
  newline, log lines removed).
- Medians of the five runs: startup 53.8 ms, TTFT 5.4 ms, ITL p50 2.52 ms, 392.6 tok/s.

## Process

- metal-coder does the menial work: it types code and runs tests. Owner: "it can never make shit
  up. it is there just to type and run tests". Each task it gets names the plan lines it
  implements, and anything those lines don't say comes back to me as a question. It never asks
  the owner anything (owner: "IT NEVER ASKS ME QUESTIONS").
- A gap: metal-coder asks me and I re-audit. If the gap is real, this plan is updated and
  re-audited, and all code written before the gap was found is audited in light of it.
- I audit every commit for conformance to this plan. No monolithic commits.
- metal-coder edits and stages, and never commits. I audit the staged diff against the plan and
  commit it myself.
