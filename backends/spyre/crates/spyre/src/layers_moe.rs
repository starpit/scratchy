// SPDX-License-Identifier: Apache-2.0
// The MoE loader `*Ops` mirror the GPU target's multi-arg `load` signatures.
#![allow(clippy::too_many_arguments)]
//! Spyre (KTIR) MoE (Mixture of Experts) load surface.
//!
//! Spyre is a host fp16 backend with no MoE GEMM / topk kernels yet, so every
//! MoE *load* here is a clean runtime `bail!` — a bf16 (non-MoE) checkpoint
//! never reaches these methods, but the `#[forward]` macro's shared
//! `Weights::load` body names them by exact path for every model variant, so
//! they must compile with the GPU target's trait + method *signatures* verbatim.
//!
//! The MoE type *definitions* (bare field bags) + the pure `MoeRouting` borrow
//! bundle + `select_moe_block_m` live in the cfg-free `scratchy-layers` crate;
//! re-exported here via the glob below so `crate::__gpu::layers_moe::<T>` paths
//! resolve. The kernel-bound `load_*` runtime methods are per-type `*Ops`
//! extension traits, matching the GPU target's `layers_moe.rs`.
//!
//! Trait + method names/signatures are kept identical to the GPU peer
//! (the macro emits `crate::__gpu::layers_moe::<Type>::<method>(...)` by exact
//! path) — the only divergence is the body, which bails instead of allocating
//! and stacking expert weights.

pub use scratchy_layers::layers_moe::*;
use scratchy_tensors::bundle_roles::{BundleRole, ExpertNaming, PER_EXPERT_INFIX};

// ---------------------------------------------------------------------------
// FusedMoELayer (enum: Affine on a GPU — not built here)
// ---------------------------------------------------------------------------

pub trait FusedMoEOps {
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        top_k: usize,
        intermediate_size: usize,
        hidden_size: usize,
        stream: crate::LoadStream,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;

    fn load_affine(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        top_k: usize,
        intermediate_size: usize,
        hidden_size: usize,
        group_size: u32,
        bits: ExpertBits,
        gate_bits: u32,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;
}

impl FusedMoEOps for FusedMoELayer {
    /// Macro-emitted load entry for Dense BF16 MoE checkpoints (spyre).
    #[allow(clippy::too_many_arguments)]
    fn load(
        _gw: &mut crate::weights::GpuWeights,
        _prefix: &str,
        _num_experts: usize,
        _top_k: usize,
        _intermediate_size: usize,
        _hidden_size: usize,
        _stream: crate::LoadStream,
    ) -> anyhow::Result<Self> {
        anyhow::bail!("scratchy-target-spyre: FusedMoELayer load not yet implemented")
    }

    /// Macro-emitted load entry for MLX-affine int4 MoE checkpoints (spyre).
    #[allow(clippy::too_many_arguments)]
    fn load_affine(
        _gw: &mut crate::weights::GpuWeights,
        _prefix: &str,
        _num_experts: usize,
        _top_k: usize,
        _intermediate_size: usize,
        _hidden_size: usize,
        _group_size: u32,
        _bits: ExpertBits,
        _gate_bits: u32,
    ) -> anyhow::Result<Self> {
        anyhow::bail!("scratchy-target-spyre: FusedMoELayer affine load not yet implemented")
    }
}

// ---------------------------------------------------------------------------
// SharedFusedMoELayer (enum: Dense or Affine, per target)
// ---------------------------------------------------------------------------

pub trait SharedFusedMoEOps {
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        shared_expert_intermediate_size: usize,
        hidden_size: usize,
        stream: crate::LoadStream,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;

    /// [`Self::load`] for a float8 bank whose checkpoint holds one scale for each expert's whole
    /// projection, as its quantization config states.
    fn load_per_tensor(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        shared_expert_intermediate_size: usize,
        hidden_size: usize,
        stream: crate::LoadStream,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;

    fn load_affine(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        shared_expert_intermediate_size: usize,
        hidden_size: usize,
        group_size: u32,
        bits: ExpertBits,
        gate_bits: u32,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;
}

/// The router's projection and a corrected router's score correction, under the bundle's prefix:
/// the bundle table's leaves.
const ROUTER: &str = scratchy_tensors::bundle_roles::const_leaf(BundleRole::Router);
const CORRECTION: &str = scratchy_tensors::bundle_roles::const_leaf(BundleRole::Correction);

/// The leaf each expert's own copy of the projection `role` takes in an HF checkpoint
/// (`gate_proj`, `up_proj`, `down_proj`: [`ExpertNaming::Qwen`]'s), for a `const` item: a role
/// that is no projection fails the build there.
const fn expert_leaf(role: BundleRole) -> &'static str {
    match ExpertNaming::Qwen.per_expert(role) {
        Some(leaf) => leaf,
        None => panic!("no projection of an expert bank"),
    }
}
const GATE: &str = expert_leaf(BundleRole::Gate);
const UP: &str = expert_leaf(BundleRole::Up);
const DOWN: &str = expert_leaf(BundleRole::Down);

/// How a float8 bank's checkpoint holds each expert projection's `weight_scale` — the build's fact
/// (the loader the forward names, from the quantization config), never read off a scale's count.
#[derive(Clone, Copy)]
enum ScaleRows {
    /// `[out, 1]`: one scale for each channel.
    Channel,
    /// One scale for the expert's whole projection.
    Tensor,
}

impl ScaleRows {
    /// One projection's `weight_scale` as one scale a channel, `out` of them, in the checkpoint's
    /// own bytes: a channel's as they are, a tensor's one scale as every channel's. The header is
    /// held to the build's form here, where the checkpoint meets it.
    fn per_channel(
        self,
        name: &str,
        bytes: Vec<u8>,
        shape: &[usize],
        out: usize,
    ) -> anyhow::Result<Vec<u8>> {
        let scales = shape.iter().product::<usize>();
        match self {
            Self::Channel => {
                anyhow::ensure!(
                    scales == out,
                    "{name} is {shape:?}: the quantization config states one scale for each of \
                     its {out} channels"
                );
                Ok(bytes)
            }
            Self::Tensor => {
                anyhow::ensure!(
                    scales == 1,
                    "{name} is {shape:?}: the quantization config states one scale for the \
                     whole tensor"
                );
                Ok(bytes.repeat(out))
            }
        }
    }
}

/// ⭐ ONE PROJECTION OF EVERY EXPERT, STACKED EXPERT-MAJOR — each expert's own tensor
/// (`{experts_at}.{e}.{leaf}.weight`, `[out, in]`), in the order of the experts, as the
/// `[experts · out, in]` bank the forward's source states. The bank's format is the first
/// expert's, read off its header, and every other expert's is held to it: 16-bit weights as they
/// are, or e4m3 codes as they are (one byte each) with every channel's `weight_scale`.
fn stack_expert_bank(
    gw: &mut crate::weights::GpuWeights,
    experts_at: &str,
    leaf: &str,
    experts: usize,
    rows: ScaleRows,
) -> anyhow::Result<ExpertBankTensors> {
    use scratchy_tensors::DType;
    let first = format!("{experts_at}.0.{leaf}.weight");
    let (shape, dtype) = gw
        .tensor_info(&first)
        .map(|(s, d)| (s.to_vec(), d))
        .ok_or_else(|| anyhow::anyhow!("weight not found: {first}"))?;
    let [out, input] = shape[..] else {
        anyhow::bail!("{first} is {shape:?}: an expert's projection is a matrix");
    };
    let fp8 = dtype == DType::Fp8E4m3;
    anyhow::ensure!(
        fp8 || dtype.size_bytes() == 2,
        "{first} is {dtype:?}: an expert bank is 16-bit or e4m3"
    );
    let mut weights = Vec::with_capacity(experts * out * input * dtype.size_bytes());
    let mut scales: Option<(DType, Vec<u8>)> = None;
    for e in 0..experts {
        let name = format!("{experts_at}.{e}.{leaf}.weight");
        let (bytes, dt, sh) = gw.take_to_cpu_bytes(&name)?;
        anyhow::ensure!(
            dt == dtype && sh == shape,
            "{name} is {dt:?} {sh:?}, the bank's first expert {dtype:?} {shape:?}"
        );
        weights.extend_from_slice(&bytes);
        if fp8 {
            let name = format!("{name}_scale");
            let (bytes, dt, sh) = gw.take_to_cpu_bytes(&name)?;
            let (of, all) = scales.get_or_insert((dt, Vec::new()));
            anyhow::ensure!(
                *of == dt && dt.size_bytes() == 2,
                "{name} is {dt:?}: a bank's scales are one 16-bit format"
            );
            all.extend_from_slice(&rows.per_channel(&name, bytes, &sh, out)?);
        }
    }
    let weights = gw.alloc_packed_from_host(&weights, &[experts * out, input], dtype)?;
    Ok(match scales {
        Some((dt, scales)) => ExpertBankTensors::Fp8 {
            codes: weights,
            scales: gw.alloc_packed_from_host(&scales, &[experts * out, 1], dt)?,
        },
        None => ExpertBankTensors::Dense(weights),
    })
}

impl SharedFusedMoEOps for SharedFusedMoELayer {
    /// ⭐ A FUSED BUNDLE'S OWN TENSORS, ONE A LAUNCH SOURCE ([`PerTensorFusedMoELayer`]) — the HF
    /// layout, each expert's projections tensors of their own: the router's dense projection
    /// `{prefix}.gate.weight` as it is, a corrected router's `{prefix}.gate.e_score_correction_bias`
    /// where the checkpoint holds one, and each projection's bank stacked expert-major
    /// ([`stack_expert_bank`]) in the checkpoint's own format. The forward's typed field checks
    /// every role's extents against its own where this returns (`scratchy_tensors::typed::Wb`'s
    /// mint), so nothing here holds a shape to the config.
    #[allow(clippy::too_many_arguments)]
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        _top_k: usize,
        _moe_intermediate_size: usize,
        _shared_expert_intermediate_size: usize,
        _hidden_size: usize,
        _stream: crate::LoadStream,
    ) -> anyhow::Result<Self> {
        stored_bundle(gw, prefix, num_experts, ScaleRows::Channel)
    }

    /// [`Self::load`]'s bundle, its float8 banks' scales one for each expert's whole projection.
    fn load_per_tensor(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        _top_k: usize,
        _moe_intermediate_size: usize,
        _shared_expert_intermediate_size: usize,
        _hidden_size: usize,
        _stream: crate::LoadStream,
    ) -> anyhow::Result<Self> {
        stored_bundle(gw, prefix, num_experts, ScaleRows::Tensor)
    }

    /// Macro-emitted load entry for MLX-affine int4 Qwen-MoE checkpoints (spyre).
    #[allow(clippy::too_many_arguments)]
    fn load_affine(
        _gw: &mut crate::weights::GpuWeights,
        _prefix: &str,
        _num_experts: usize,
        _top_k: usize,
        _moe_intermediate_size: usize,
        _shared_expert_intermediate_size: usize,
        _hidden_size: usize,
        _group_size: u32,
        _bits: ExpertBits,
        _gate_bits: u32,
    ) -> anyhow::Result<Self> {
        anyhow::bail!("scratchy-target-spyre: SharedFusedMoELayer affine load not yet implemented")
    }
}

/// The bundle [`SharedFusedMoEOps::load`] and [`SharedFusedMoEOps::load_per_tensor`] read: the
/// router's projection, a corrected router's score correction where the checkpoint holds one, and
/// each projection's bank ([`stack_expert_bank`]), a float8 bank's scales as `rows` states them.
fn stored_bundle(
    gw: &mut crate::weights::GpuWeights,
    prefix: &str,
    num_experts: usize,
    rows: ScaleRows,
) -> anyhow::Result<SharedFusedMoELayer> {
    let router = gw.take_keep_dtype(&format!("{prefix}.{ROUTER}.weight"))?;
    let correction = format!("{prefix}.{CORRECTION}");
    let correction = match gw.contains(&correction) {
        true => Some(gw.take_keep_dtype(&correction)?),
        false => None,
    };
    let experts_at = format!("{prefix}.{PER_EXPERT_INFIX}");
    // An ungated bank's experts hold no gate.
    let gate = format!("{experts_at}.0.{GATE}.weight");
    let gate = match gw.contains(&gate) {
        true => Some(stack_expert_bank(gw, &experts_at, GATE, num_experts, rows)?),
        false => None,
    };
    Ok(SharedFusedMoELayer::PerTensor(Box::new(
        PerTensorFusedMoELayer {
            router,
            correction,
            gate,
            up: stack_expert_bank(gw, &experts_at, UP, num_experts, rows)?,
            down: stack_expert_bank(gw, &experts_at, DOWN, num_experts, rows)?,
            num_experts,
        },
    )))
}

// ---------------------------------------------------------------------------
// GemmaRouterLayer (Gemma-4 MoE router bundle)
// ---------------------------------------------------------------------------

pub trait Gemma4RouterOps {
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        hidden_size: usize,
        // `Some((group_size, bits))` when `router.proj` is MLX-affine;
        // `None` when the merged config leaves it dense — the fp8
        // checkpoints that skip the router, and verbatim bf16.
        affine: Option<(u32, u32)>,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;
}

impl Gemma4RouterOps for GemmaRouterLayer {
    /// Macro-emitted load entry for the Gemma-4 router bundle (spyre).
    ///
    /// Two on-disk layouts, picked by the layout the COMPILED VARIANT's
    /// config resolved for `router.proj` (through `affine_role_widths` on
    /// the accessor's `{prefix}.proj` role — the same resolution the
    /// fingerprint's affine bit map uses, so the two cannot disagree):
    ///
    /// * **dense bf16** (`None` — `RedHatAI gemma-4-26B-A4B-it-FP8-dynamic`:
    ///   the router is never quantized on this checkpoint, its own
    ///   `quantization_config.ignore` says so): `router.proj.weight` is a
    ///   DENSE BF16 `[E, hidden]` tensor plus `per_expert_scale` `[E]` and
    ///   `scale` (the RMSNorm gain) `[hidden]`, all BF16. Everything is taken
    ///   VERBATIM (`take_keep_dtype`) — the staging path narrows bf16→f16 and
    ///   the launch binds it like every other gemm weight.
    /// * **MLX-affine 8-bit** (`Some` — mlx-community 4bit): `router.proj` is
    ///   an affine `{weight, scales, biases}` triple, dequantized to dense
    ///   `[E, hidden]` via the shared `affine_dequant_b4_to_dtype` (the same
    ///   numerics the GPU target's `take_affine_dequant_b4` uses) and packed from
    ///   host.
    ///
    /// A checkpoint whose disk layout disagrees with the compiled variant
    /// refuses HERE, loudly: the dense branch's shape guard rejects an
    /// affine-packed `[E, hidden/div]` weight, and the affine branch's
    /// `.scales` take fails on a dense checkpoint. (The old runtime probe on
    /// `{prefix}.proj.weight` could not tell the two apart — the packed
    /// affine weight ships under the same name — so the layout now comes from
    /// the config, which the fingerprint already verified against the disk.)
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        hidden_size: usize,
        affine: Option<(u32, u32)>,
    ) -> anyhow::Result<Self> {
        let gate = match affine {
            // fp8 checkpoint: dense bf16 gate, kept verbatim (the staging
            // path narrows).
            None => {
                let gate = gw.take_keep_dtype(&format!("{prefix}.proj.weight"))?;
                gemma_router_gate_check(&gate, num_experts, hidden_size, "fp8")?;
                gate
            }
            // MLX-affine 8-bit: dequant {prefix}.proj to dense [E, hidden] bf16.
            Some((group_size, bits)) => {
                let (w_bytes, w_dt, _) = gw.take_to_cpu_bytes(&format!("{prefix}.proj.weight"))?;
                let (s_bytes, s_dt, _) = gw.take_to_cpu_bytes(&format!("{prefix}.proj.scales"))?;
                let (b_bytes, _, _) = gw.take_to_cpu_bytes(&format!("{prefix}.proj.biases"))?;
                anyhow::ensure!(
                    matches!(
                        w_dt,
                        scratchy_tensors::DType::U32 | scratchy_tensors::DType::U8
                    ),
                    "GemmaRouterLayer (spyre): {prefix}.proj.weight must be packed U32/U8, got {w_dt:?}"
                );
                anyhow::ensure!(
                    matches!(
                        s_dt,
                        scratchy_tensors::DType::F16 | scratchy_tensors::DType::BF16
                    ),
                    "GemmaRouterLayer (spyre): {prefix}.proj.scales must be F16/BF16, got {s_dt:?}"
                );
                let dense = scratchy_quantizations::affine::affine_dequant_b4_to_dtype(
                    &w_bytes,
                    &s_bytes,
                    &b_bytes,
                    num_experts,
                    hidden_size,
                    group_size,
                    bits,
                    s_dt,
                    scratchy_tensors::DType::BF16,
                )
                .map_err(|e| {
                    anyhow::anyhow!("GemmaRouterLayer (spyre): {prefix}.proj dequant failed: {e}")
                })?;
                gw.alloc_packed_from_host(
                    &dense,
                    &[num_experts, hidden_size],
                    scratchy_tensors::DType::BF16,
                )?
            }
        };
        let per_expert_scale = gw.take_keep_dtype(&format!("{prefix}.per_expert_scale"))?;
        let scale = gw.take_keep_dtype(&format!("{prefix}.scale"))?;
        Ok(GemmaRouterLayer {
            gate,
            per_expert_scale,
            scale,
            num_experts,
            hidden_size,
        })
    }
}

/// Shape guard for the router's dense-gate layout: `[E, hidden]` exactly, or
/// the manifest's staged extents disagree with the buffer and staging would
/// silently misindex. (The affine path derives its shape from the same
/// `(num_experts, hidden_size)` pair, so it cannot disagree.)
fn gemma_router_gate_check(
    gate: &scratchy_tensors::GpuTensor,
    num_experts: usize,
    hidden_size: usize,
    layout: &str,
) -> anyhow::Result<()> {
    let shape = gate.shape();
    anyhow::ensure!(
        shape == [num_experts as u32, hidden_size as u32],
        "GemmaRouterLayer (spyre, {layout}): router.proj is {shape:?}, expected \
         [{num_experts}, {hidden_size}] — the checkpoint and the config disagree"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// SwitchGluExpertsLayer (Gemma-4 fused routed experts)
// ---------------------------------------------------------------------------

pub trait SwitchGluExpertsOps {
    #[allow(clippy::too_many_arguments)]
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        hidden_size: usize,
        group_size: u32,
        bits: u32,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;
}

impl SwitchGluExpertsOps for SwitchGluExpertsLayer {
    /// Macro-emitted load entry for the Gemma-4 fused routed experts (spyre).
    ///
    /// fp8-dynamic-per-channel checkpoint (RedHatAI): PER-EXPERT files
    /// `{experts_base}.{e}.{gate,up,down}_proj.weight` F8_E4M3 `[out, in]` +
    /// `.weight_scale` BF16 `[out, 1]`, where `experts_base` is the prefix with
    /// `.switch_glu` stripped (the fp8 checkpoint has no switch_glu level —
    /// cuda's loader strips the same suffix for the HF layout). The per-expert
    /// files are STACKED at load into the expert-major `[E*out, in]` /
    /// `[E*out, 1]` buffers the BundleTensor sources declared: expert codes stay
    /// fp8-verbatim (1 byte; `matmulfp8` reads them 1-byte — the W8A8 win), and
    /// the per-channel scales stay bf16-verbatim. `biases` are unused on this
    /// path (fp8 per-channel has none) — one shared `[1]` placeholder, the same
    /// convention cuda's fused/marlin arms use for unused fields.
    ///
    /// The HF fused 16-bit checkpoint (`gate_up_proj` / `down_proj`, the bank
    /// `kernels/moe.py` reads) is split into the same expert-major banks, in
    /// its own 16-bit format. Any other layout (MLX-affine pre-stacked,
    /// compressed-tensors INT4) bails for now.
    #[allow(clippy::too_many_arguments)]
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        num_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        hidden_size: usize,
        group_size: u32,
        bits: u32,
    ) -> anyhow::Result<Self> {
        let experts_base = prefix.strip_suffix(".switch_glu").unwrap_or(prefix);
        // ⭐ THE HF FUSED 16-BIT BANK (google/gemma-4-26B-A4B-it): `{experts}.gate_up_proj`
        // `[E, 2·I, H]` (each expert's gate rows, then its up rows) and `{experts}.down_proj`
        // `[E, H, I]`. Split into the expert-major `[E·I, H]` gate and up banks and the `[E·H, I]`
        // down bank the BundleTensor sources declare, kept in the checkpoint's 16-bit format (the
        // staging narrows).
        //
        // ⭐ NO HOST COPY BUT THE SPLIT ITSELF. `down_proj` IS its bank byte for byte (`[E, H, I]`
        // row-major is `[E·H, I]`), so it is a reshape and an aliased take — the mapping's own
        // pages. The gate and up banks are each expert's halves of its `2·I` rows, so they are
        // written ONCE, straight from the fused tensor's aliased take into the allocator's own
        // buffers, one expert per task.
        let fused = format!("{experts_base}.gate_up_proj");
        if gw.contains(&fused) {
            use rayon::prelude::*;
            let (e, i, h) = (num_experts, moe_intermediate_size, hidden_size);
            let down = format!("{experts_base}.down_proj");
            let (dsh, ddt) = gw
                .tensor_info(&down)
                .map(|(s, d)| (s.to_vec(), d))
                .ok_or_else(|| anyhow::anyhow!("weight not found: {down}"))?;
            let (gsh, gdt) = gw
                .tensor_info(&fused)
                .map(|(s, d)| (s.to_vec(), d))
                .ok_or_else(|| anyhow::anyhow!("weight not found: {fused}"))?;
            anyhow::ensure!(
                gsh == [e, 2 * i, h] && dsh == [e, h, i] && gdt == ddt && gdt.size_bytes() == 2,
                "SwitchGluExpertsLayer (spyre): {experts_base}.gate_up_proj is {gdt:?} {gsh:?} \
                 and .down_proj {ddt:?} {dsh:?}, expected one 16-bit format at [{e}, {}, {h}] \
                 and [{e}, {h}, {i}]",
                2 * i
            );
            let (block, half) = (2 * i * h * 2, i * h * 2);
            let gate_up = gw.take_keep_dtype(&fused)?;
            // SAFETY: `gate_up` is the fused tensor's `e · block` bytes as the allocator holds
            // them (the mapping's own pages, or its copy of them), alive for the allocator's
            // lifetime; the two banks below are separate allocations.
            let gu = unsafe { std::slice::from_raw_parts(gate_up.raw_ptr(), e * block) };
            let mut bank = |at: usize| {
                gw.alloc_packed_with(&[e * i, h], gdt, |dst| {
                    dst.par_chunks_exact_mut(half)
                        .zip(gu.par_chunks_exact(block))
                        .for_each(|(d, x)| d.copy_from_slice(&x[at..at + half]));
                    Ok(())
                })
            };
            let (expert_gate_w, expert_up_w) = (bank(0)?, bank(half)?);
            gw.reshape_in_place(&down, &[e * h, i])?;
            let expert_down_w = gw.take_keep_dtype(&down)?;
            // A 16-bit bank has no scales or biases: one shared `[1]` placeholder for each unused
            // field, the fp8 arm's convention below (never bound: a dense bank's node reads its
            // weights alone).
            let placeholder =
                gw.alloc_packed_from_host(&[0u8, 0], &[1], scratchy_tensors::DType::BF16)?;
            return Ok(SwitchGluExpertsLayer {
                expert_gate_w,
                expert_gate_scales: placeholder,
                expert_gate_biases: placeholder,
                expert_up_w,
                expert_up_scales: placeholder,
                expert_up_biases: placeholder,
                expert_down_w,
                expert_down_scales: placeholder,
                expert_down_biases: placeholder,
                num_experts,
                top_k,
                moe_intermediate_size,
                hidden_size,
                group_size,
                bits,
                marlin_w1: None,
                marlin_w2: None,
                marlin_w1_scales: None,
                marlin_w2_scales: None,
                marlin_workspace: None,
                marlin_b_type_id: 0,
            });
        }
        let fp8 = format!("{experts_base}.0.gate_proj.weight");
        if !gw.contains(&fp8) {
            anyhow::bail!(
                "SwitchGluExpertsLayer (spyre): no per-expert fp8 tensors at \
                 `{experts_base}.{{e}}.{{gate,up,down}}_proj.weight` — this spyre loader \
                 covers the fp8-dynamic-per-channel checkpoint only (got group_size={group_size} \
                 bits={bits}); the MLX-affine / HF-fused / INT4 layouts are not ported"
            );
        }
        // Per-proj extents: gate/up are [moe_inter, hidden], down is
        // [hidden, moe_inter] — the on-disk [out, in] of every expert file.
        let mut stack = |proj: &str,
                         out: usize,
                         inp: usize|
         -> anyhow::Result<(
            scratchy_tensors::GpuTensor,
            scratchy_tensors::GpuTensor,
        )> {
            let per_w = out * inp;
            let mut w = Vec::with_capacity(num_experts * per_w);
            let mut s = Vec::with_capacity(num_experts * out * 2);
            for e in 0..num_experts {
                let (wb, wdt, wsh) =
                    gw.take_to_cpu_bytes(&format!("{experts_base}.{e}.{proj}.weight"))?;
                let (sb, sdt, ssh) =
                    gw.take_to_cpu_bytes(&format!("{experts_base}.{e}.{proj}.weight_scale"))?;
                anyhow::ensure!(
                    wdt == scratchy_tensors::DType::Fp8E4m3 && wsh == [out, inp],
                    "SwitchGluExpertsLayer (spyre): {experts_base}.{e}.{proj}.weight is \
                     {wdt:?} {wsh:?}, expected Fp8E4m3 [{out}, {inp}]"
                );
                anyhow::ensure!(
                    sdt == scratchy_tensors::DType::BF16 && ssh == [out, 1],
                    "SwitchGluExpertsLayer (spyre): {experts_base}.{e}.{proj}.weight_scale is \
                     {sdt:?} {ssh:?}, expected BF16 [{out}, 1] (per-channel dynamic)"
                );
                w.extend_from_slice(&wb);
                s.extend_from_slice(&sb);
            }
            let wt = gw.alloc_packed_from_host(
                &w,
                &[num_experts * out, inp],
                scratchy_tensors::DType::Fp8E4m3,
            )?;
            let st = gw.alloc_packed_from_host(
                &s,
                &[num_experts * out, 1],
                scratchy_tensors::DType::BF16,
            )?;
            Ok((wt, st))
        };
        let (expert_gate_w, expert_gate_scales) =
            stack("gate_proj", moe_intermediate_size, hidden_size)?;
        let (expert_up_w, expert_up_scales) = stack("up_proj", moe_intermediate_size, hidden_size)?;
        let (expert_down_w, expert_down_scales) =
            stack("down_proj", hidden_size, moe_intermediate_size)?;
        // fp8 per-channel has no biases: one shared [1] placeholder per the
        // cuda fused-arm convention (never read on this path).
        let placeholder =
            gw.alloc_packed_from_host(&[0u8, 0], &[1], scratchy_tensors::DType::BF16)?;
        Ok(SwitchGluExpertsLayer {
            expert_gate_w,
            expert_gate_scales,
            expert_gate_biases: placeholder,
            expert_up_w,
            expert_up_scales,
            expert_up_biases: placeholder,
            expert_down_w,
            expert_down_scales,
            expert_down_biases: placeholder,
            num_experts,
            top_k,
            moe_intermediate_size,
            hidden_size,
            group_size,
            bits,
            marlin_w1: None,
            marlin_w2: None,
            marlin_w1_scales: None,
            marlin_w2_scales: None,
            marlin_workspace: None,
            marlin_b_type_id: 0,
        })
    }
}

// ---------------------------------------------------------------------------
// DeepSeekV2MoELayer (BF16 routed + shared experts)
// ---------------------------------------------------------------------------

pub trait DeepSeekV2MoEOps {
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        n_routed_experts: usize,
        n_shared_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        hidden_size: usize,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        use_sigmoid: bool,
        n_expert_group: usize,
        topk_group: usize,
        stream: crate::LoadStream,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;
}

impl DeepSeekV2MoEOps for DeepSeekV2MoELayer {
    /// Macro-emitted load entry for DeepSeek-V2/V3-family BF16 MoE (spyre).
    #[allow(clippy::too_many_arguments)]
    fn load(
        _gw: &mut crate::weights::GpuWeights,
        _prefix: &str,
        _n_routed_experts: usize,
        _n_shared_experts: usize,
        _top_k: usize,
        _moe_intermediate_size: usize,
        _hidden_size: usize,
        _norm_topk_prob: bool,
        _routed_scaling_factor: f32,
        _use_sigmoid: bool,
        _n_expert_group: usize,
        _topk_group: usize,
        _stream: crate::LoadStream,
    ) -> anyhow::Result<Self> {
        anyhow::bail!("scratchy-target-spyre: DeepSeekV2MoELayer load not yet implemented")
    }
}

// ---------------------------------------------------------------------------
// DeepSeekV2Fp8BlockMoELayer (FP8 E4M3 block-quantized routed + shared)
// ---------------------------------------------------------------------------

pub trait DeepSeekV2Fp8BlockMoEOps {
    fn load(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        n_routed_experts: usize,
        n_shared_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        hidden_size: usize,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        use_sigmoid: bool,
        n_expert_group: usize,
        topk_group: usize,
        output_dtype: crate::dtype::DType,
        stream: crate::LoadStream,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;
}

impl DeepSeekV2Fp8BlockMoEOps for DeepSeekV2Fp8BlockMoELayer {
    /// Macro-emitted load entry for DeepSeek-V3/Kimi-K2 FP8-block MoE (spyre).
    #[allow(clippy::too_many_arguments)]
    fn load(
        _gw: &mut crate::weights::GpuWeights,
        _prefix: &str,
        _n_routed_experts: usize,
        _n_shared_experts: usize,
        _top_k: usize,
        _moe_intermediate_size: usize,
        _hidden_size: usize,
        _norm_topk_prob: bool,
        _routed_scaling_factor: f32,
        _use_sigmoid: bool,
        _n_expert_group: usize,
        _topk_group: usize,
        _output_dtype: crate::dtype::DType,
        _stream: crate::LoadStream,
    ) -> anyhow::Result<Self> {
        anyhow::bail!("scratchy-target-spyre: DeepSeekV2Fp8BlockMoELayer load not yet implemented")
    }
}

// ---------------------------------------------------------------------------
// DeepSeekV2GgmlMoELayer (GGUF/GGML-quantized routed + shared experts)
// ---------------------------------------------------------------------------

pub trait DeepSeekV2GgmlMoEOps {
    fn load_gguf(
        gw: &mut crate::weights::GpuWeights,
        prefix: &str,
        n_routed_experts: usize,
        n_shared_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        hidden_size: usize,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        use_sigmoid: bool,
        n_expert_group: usize,
        topk_group: usize,
        stream: crate::LoadStream,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;
}

impl DeepSeekV2GgmlMoEOps for DeepSeekV2GgmlMoELayer {
    /// Macro-emitted load entry for DeepSeek-family GGUF/GGML MoE (spyre).
    #[allow(clippy::too_many_arguments)]
    fn load_gguf(
        _gw: &mut crate::weights::GpuWeights,
        _prefix: &str,
        _n_routed_experts: usize,
        _n_shared_experts: usize,
        _top_k: usize,
        _moe_intermediate_size: usize,
        _hidden_size: usize,
        _norm_topk_prob: bool,
        _routed_scaling_factor: f32,
        _use_sigmoid: bool,
        _n_expert_group: usize,
        _topk_group: usize,
        _stream: crate::LoadStream,
    ) -> anyhow::Result<Self> {
        anyhow::bail!("scratchy-target-spyre: DeepSeekV2GgmlMoELayer load not yet implemented")
    }
}
