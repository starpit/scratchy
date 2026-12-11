// SPDX-License-Identifier: Apache-2.0
//! `kernels/moe.py`'s entry points as the splice binds them ([`routed_block_kernel`]), from
//! Triton source to SuperDSC through the whole-function door, their banks allocated as the bake
//! allocates them ([`allocate_routed_block_banks`]).

use scratchy_subtile::subtile_ir::GatedAct;
use scratchy_triton_splice::{
    ExpertBank, ExpertGroup, PickRenorm, Route, RoutedBlockGeometry, lower_routed_block_alone,
    routed_block_kernel,
};

type Op = ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>;

/// The emulator tests' small geometry, with whole-stick expert lanes, at `tokens` rows.
fn small(tokens: u32) -> RoutedBlockGeometry {
    RoutedBlockGeometry {
        tokens,
        hidden: 128,
        inter: 64,
        experts: 64,
        top_k: 8,
        route: Route::ScaledSoftmax { scale: 0.25 },
        act: GatedAct::Gelu,
        bank: ExpertBank::Fp16,
        group: ExpertGroup::ONE,
    }
}

/// gemma-4-26b-a4b's own (`configs/gemma4-moe/gemma-4-26b-a4b-it.json`: hidden 2816, moe
/// intermediate 704, 128 experts, top-8), at `tokens` rows.
fn gemma_4_26b(tokens: u32) -> RoutedBlockGeometry {
    RoutedBlockGeometry {
        tokens,
        hidden: 2816,
        inter: 704,
        experts: 128,
        top_k: 8,
        route: Route::ScaledSoftmax { scale: 0.25 },
        act: GatedAct::Gelu,
        bank: ExpertBank::Fp16,
        group: ExpertGroup::ONE,
    }
}

/// glm-4.7-flash's own (`configs/glm4-moe-lite/glm-4.7-flash.json`: hidden 2048, moe intermediate
/// 1536, 64 experts, top-4, the picks renormalised and scaled by 1.8, silu experts), at `tokens`
/// rows.
fn glm_4_7_flash(tokens: u32) -> RoutedBlockGeometry {
    RoutedBlockGeometry {
        tokens,
        hidden: 2048,
        inter: 1536,
        experts: 64,
        top_k: 4,
        route: Route::CorrectedSigmoid {
            renorm: PickRenorm::BySum,
            scale: Some(1.8),
        },
        act: GatedAct::Silu,
        bank: ExpertBank::Fp16,
        group: ExpertGroup::ONE,
    }
}

fn lowered(g: RoutedBlockGeometry) -> Result<Vec<Op>, String> {
    lower_routed_block_alone(g).map(|(ops, _)| ops)
}

/// A block lowered at one trip width, with what the picker weighs it by
/// ([`RoutedBlockGeometry::device_time`]'s own count, over the same lowering), the launches
/// that time's fixed term counts and the bytes its byte term counts.
struct Priced {
    ops: Vec<Op>,
    launches: u64,
    nanos: u64,
    hbm: HbmBytes,
}

/// The bytes a lowering moves outside the scratchpad, as [`ktir_superdsc::emit::device_time`]
/// counts them: by the kind of op that binds them, and by the buffer bound with the kinds of op
/// that write and read it there.
#[derive(Default)]
struct HbmBytes {
    by_op: std::collections::BTreeMap<String, u64>,
    by_buffer: std::collections::BTreeMap<String, BufferBytes>,
}

#[derive(Default)]
struct BufferBytes {
    bytes: u64,
    writers: std::collections::BTreeSet<String>,
    readers: std::collections::BTreeSet<String>,
}

impl HbmBytes {
    fn of(ops: &[Op], layout: &ktir_superdsc::placement::BundleLayout) -> HbmBytes {
        let mut hbm = HbmBytes::default();
        for o in ops {
            let kind = o
                .dsc()
                .dscs_
                .dsc()
                .computeOp_
                .first()
                .map_or_else(|| o.op_name.clone(), |c| c.opFuncName.to_string());
            let relaunches = u64::from(o.walk.map_or(1, |w| w.trips));
            for (ti, a) in o.arg_bindings.iter().enumerate() {
                if layout.lx_pin(&a.buffer).is_some() {
                    continue;
                }
                let bytes = a.footprint_bytes * o.footprint_passes(ti) * relaunches;
                *hbm.by_op.entry(kind.clone()).or_insert(0) += bytes;
                let b = hbm.by_buffer.entry(a.buffer.clone()).or_default();
                b.bytes += bytes;
                if a.is_input {
                    b.readers.insert(kind.clone());
                } else {
                    b.writers.insert(kind.clone());
                }
            }
        }
        hbm
    }

    fn total(&self) -> u64 {
        self.by_op.values().sum()
    }

    /// The `n` buffers that move the most bytes, largest first.
    fn largest(&self, n: usize) -> Vec<String> {
        let mut all: Vec<(&String, &BufferBytes)> = self.by_buffer.iter().collect();
        all.sort_by_key(|(_, b)| std::cmp::Reverse(b.bytes));
        all.into_iter()
            .take(n)
            .map(|(name, b)| {
                format!(
                    "{name} {} B written by {:?} read by {:?}",
                    b.bytes, b.writers, b.readers
                )
            })
            .collect()
    }
}

fn priced(g: RoutedBlockGeometry) -> Result<Priced, String> {
    let (ops, layout) = lower_routed_block_alone(g)?;
    let launches = ops
        .iter()
        .map(|o| u64::from(o.time) * u64::from(o.walk.map_or(1, |w| w.trips)))
        .sum();
    let time = ktir_superdsc::emit::device_time(&ops, &layout, &std::collections::BTreeSet::new());
    let hbm = HbmBytes::of(&ops, &layout);
    Ok(Priced {
        ops,
        launches,
        nanos: time.femtos() / 1_000_000,
        hbm,
    })
}

/// `g` lowered at every trip width its picker weighs (one expert a trip, then each group the
/// cores and the experts admit), each printed with its descriptors, launches, device time and
/// the bytes it moves outside the scratchpad.
fn priced_widths(
    g: RoutedBlockGeometry,
    what: &str,
) -> std::collections::BTreeMap<u32, Result<Priced, String>> {
    let cores = ktir_superdsc::device_gen::BUILD_CORES;
    std::iter::once(ExpertGroup::ONE)
        .chain((2..=cores).filter_map(|w| ExpertGroup::new(w, g.experts, cores)))
        .map(|group| {
            let at = priced(RoutedBlockGeometry { group, ..g });
            match &at {
                Ok(p) => {
                    eprintln!(
                        "{what}, {} experts a trip: {} descriptors, {} launches, {} ns {:?}",
                        group.get(),
                        histogram(&p.ops).values().sum::<usize>(),
                        p.launches,
                        p.nanos,
                        histogram(&p.ops)
                    );
                    eprintln!(
                        "{what}, {} experts a trip: {} HBM bytes {:?}",
                        group.get(),
                        p.hbm.total(),
                        p.hbm.by_op
                    );
                    for line in p.hbm.largest(14) {
                        eprintln!("{what}, {} experts a trip: HBM {line}", group.get());
                    }
                }
                Err(e) => eprintln!(
                    "{what}, {} experts a trip: does not lower: {e}",
                    group.get()
                ),
            }
            (group.get(), at)
        })
        .collect()
}

/// Each device op's descriptor count, the price's first term.
fn histogram(ops: &[Op]) -> std::collections::BTreeMap<String, usize> {
    let mut h = std::collections::BTreeMap::new();
    for o in ops {
        for c in o.dsc().dscs_.dsc().computeOp_.iter() {
            *h.entry(c.opFuncName.to_string()).or_insert(0) += 1;
        }
    }
    h
}

/// gemma-4-26b's expert group at each persistent row count its prefill rungs bake: of the groups
/// that divide the cores and the experts, the one whose whole block the device runs soonest, the
/// fewer trips on a tie ([`RoutedBlockGeometry::grouped`]). The picks below 512 rows win by under
/// 1.5% (16 over 8 at 64 rows, 8 over 16 at 128, 8 over 4 at 256), inside the device rates' own fit
/// error: this test moves with a firmer measurement of those rates, never the rates with it. At 512
/// rows four experts a trip hold every value of the trip on-chip once each result is written over
/// the operand it reads last ([`ktir_superdsc::placement::ResultPlacement`]), and win over two by 3%.
#[test]
fn gemma_4_26b_groups_its_experts_by_the_blocks_device_time() {
    for tokens in [256, 512] {
        priced_widths(
            gemma_4_26b(tokens),
            &format!("gemma-4-26b 16-bit, {tokens} rows"),
        );
    }
    let grouped: Vec<(u32, u32)> = [64, 128, 256, 512]
        .into_iter()
        .map(|tokens| {
            let g = gemma_4_26b(tokens)
                .grouped()
                .unwrap_or_else(|e| panic!("gemma-4-26b at {tokens} rows: {e}"));
            (tokens, g.group.get())
        })
        .collect();
    assert_eq!(
        grouped,
        [(64, 16), (128, 8), (256, 8), (512, 4)],
        "gemma-4-26b's (rows, experts a trip)"
    );
}

#[test]
fn the_gathered_entry_point_lowers_to_superdsc() {
    let ops = lowered(small(1)).unwrap_or_else(|e| panic!("moe_gathered: {e}"));
    let h = histogram(&ops);
    eprintln!("moe_gathered: {} descriptors {h:?}", ops.len());
    assert!(!ops.is_empty(), "moe_gathered emitted no ops");
}

#[test]
fn the_persistent_entry_point_lowers_to_superdsc() {
    // The persistent form runs past the gathered form's tokens (R:1155), at a whole stick of them:
    // its route is stored expert-major through a transpose, which the device states over whole
    // sticks of both extents.
    let ops = lowered(small(64)).unwrap_or_else(|e| panic!("moe_persistent: {e}"));
    assert!(!ops.is_empty(), "moe_persistent emitted no ops");
}

#[test]
fn the_gathered_entry_point_lowers_at_gemma_4_26b_geometry() {
    let ops = lowered(gemma_4_26b(1)).unwrap_or_else(|e| panic!("moe_gathered: {e}"));
    eprintln!(
        "moe_gathered at gemma-4-26b: {} descriptors {:?}",
        ops.len(),
        histogram(&ops)
    );
    assert!(!ops.is_empty());
}

/// ⭐ THE GATHERED FORM READS ITS EXPERTS WHERE THEY LIE — each token's gate, up and down are one
/// contraction each, its kernel read through the token's expert index, and no selected block is
/// copied out of its bank (a landing copy is an indirect `identity`).
#[test]
fn the_gathered_form_reads_its_experts_where_they_lie() {
    for tokens in [1usize, 2, 4, 8, 16] {
        let ops = lowered(gemma_4_26b(tokens as u32))
            .unwrap_or_else(|e| panic!("moe_gathered at {tokens} tokens: {e}"));
        let calls: Vec<(String, bool)> = ops
            .iter()
            .flat_map(|o| {
                o.dsc().dscs_.dsc().computeOp_.iter().map(|c| {
                    (
                        c.opFuncName.to_string(),
                        !c.indirectAccessIndexLabeledDs.is_empty(),
                    )
                })
            })
            .collect();
        let count = |func: &str, indirect: bool| {
            calls
                .iter()
                .filter(|(f, i)| f == func && *i == indirect)
                .count()
        };
        assert_eq!(
            (count("batchmatmul", true), count("batchmatmul", false)),
            (3 * tokens, 0),
            "{tokens} tokens: one gathered contraction a projection a token: {calls:?}"
        );
        assert_eq!(
            count("identity", true),
            0,
            "{tokens} tokens: a selected expert's block copied out of its bank: {calls:?}"
        );
        // Gate, up and down gather by the same experts at the same column blocks, so a token
        // states its index twice and no more: the experts themselves, and the widened rows all
        // three contractions read.
        assert_eq!(
            count("fp32toint32", false),
            2 * tokens,
            "{tokens} tokens: one widened index a token, read by all three contractions: {calls:?}"
        );
    }
}

/// ⭐ A TOKEN'S ROW IS SPRAYED IN MOVES THAT DO NOT GROW WITH ITS WIDTH. Past one token the row is
/// one row of the multi-row `x`, its sticks a row-block apart: it is copied out whole and sprayed
/// from the copy, never moved a stick at a time — so the copies of a batch are the same at any
/// hidden width the down blocks split alike (2816 and 1536 are 44 and 24 sticks, both read in 4
/// column blocks).
#[test]
fn a_tokens_spray_does_not_grow_with_the_hidden_width() {
    let copies = |hidden: u32| {
        let ops = lowered(RoutedBlockGeometry {
            hidden,
            ..gemma_4_26b(4)
        })
        .unwrap_or_else(|e| panic!("moe_gathered at hidden {hidden}: {e}"));
        ops.iter()
            .flat_map(|o| o.dsc().dscs_.dsc().computeOp_.iter())
            .filter(|c| {
                c.opFuncName.to_string() == "identity" && c.indirectAccessIndexLabeledDs.is_empty()
            })
            .count()
    };
    assert_eq!(
        copies(2816),
        copies(1536),
        "4 tokens' copies, at hidden 2816 and 1536"
    );
}

/// Each gathered contraction's `[entries, 1, n]` result, in program order.
fn contractions(g: RoutedBlockGeometry) -> Vec<Vec<i64>> {
    let node = routed_block_kernel(g)
        .and_then(|k| k.program())
        .unwrap_or_else(|e| panic!("routed block: {e}"));
    node.func
        .ops_deep()
        .into_iter()
        .filter(|o| o.op_type == ktir_core::opkind::OpKind::LinalgBatchMatmul)
        .filter_map(|o| o.result_type.and_then(|t| t.dims()).map(<[i64]>::to_vec))
        .collect()
}

/// ⭐ A GATHERED BLOCK IS READ IN THE COLUMN BLOCKS THE CORES HOLD — at gemma-4-26b the block binds
/// its intermediate at 768 (704 is 11 sticks, no division 8 entries leave room for; 768 is 12), so
/// one token's 8 gate and up blocks `[2816, 768]` are 32 `[2816, 192]` column blocks and its 8 down
/// blocks `[768, 2816]` (44 sticks) 32 `[768, 704]`. Both forms bind the same 768.
#[test]
fn a_gathered_down_block_is_read_in_column_blocks() {
    assert_eq!(
        contractions(gemma_4_26b(1)),
        [vec![32, 1, 192], vec![32, 1, 192], vec![32, 1, 704]]
    );
    for tokens in [1, 16, 17, 64] {
        assert_eq!(
            gemma_4_26b(tokens).bound_inter(),
            Ok(768),
            "{tokens} tokens"
        );
    }
}

/// An intermediate already in whole-stick column blocks binds as it is: the small geometry's 64
/// (one stick) and a 768.
#[test]
fn an_intermediate_the_cores_divide_binds_as_it_is() {
    assert_eq!(small(1).bound_inter(), Ok(64));
    let g = RoutedBlockGeometry {
        inter: 768,
        ..gemma_4_26b(1)
    };
    assert_eq!(g.bound_inter(), Ok(768));
    assert_eq!(
        contractions(g),
        [vec![32, 1, 192], vec![32, 1, 192], vec![32, 1, 704]]
    );
}

/// The near-miss: the widened index carries `E·s` rows through fp16, exact only up to 2^11, so
/// 1024 experts read in 4 column blocks (4096 rows) leave every contraction whole — and the block,
/// whose gate the bound width would read no differently, binds at its own 704.
#[test]
fn a_gathered_block_past_fp16_exact_rows_is_read_whole() {
    let g = RoutedBlockGeometry {
        experts: 1024,
        ..gemma_4_26b(1)
    };
    assert_eq!(g.bound_inter(), Ok(704));
    assert_eq!(
        contractions(g),
        [vec![8, 1, 704], vec![8, 1, 704], vec![8, 1, 2816]]
    );
}

/// Every decode batch and prompt chunk the bake's ladder asks for lowers in the form its token
/// count takes (`RoutedBlockGeometry`'s form by the expert bytes it moves): the gathered form one
/// token after another; the persistent form past it, its route transposed through the padded copy.
#[test]
fn every_batch_lowers_at_gemma_4_26b_geometry() {
    let failed: Vec<String> = [2, 4, 8, 16, 25, 32, 35, 64, 71, 80, 88, 96, 112, 128]
        .into_iter()
        .filter_map(|tokens| match lowered(gemma_4_26b(tokens)) {
            Ok(ops) if !ops.is_empty() => None,
            Ok(_) => Some(format!("{tokens} tokens: no ops")),
            Err(e) => Some(format!("{tokens} tokens: {e}")),
        })
        .collect();
    assert!(failed.is_empty(), "routed block:\n{}", failed.join("\n"));
}

#[test]
fn the_persistent_entry_point_lowers_at_gemma_4_26b_geometry() {
    let ops = lowered(gemma_4_26b(64)).unwrap_or_else(|e| panic!("moe_persistent: {e}"));
    eprintln!(
        "moe_persistent at gemma-4-26b: {} descriptors {:?}",
        ops.len(),
        histogram(&ops)
    );
    assert!(!ops.is_empty());
}

/// The corrected-sigmoid route's two entry points, at the small geometry: one token takes the
/// gathered form, a whole stick of them the persistent.
#[test]
fn the_corrected_sigmoid_entry_points_lower_to_superdsc() {
    for (tokens, entry) in [
        (1, "moe_gathered_corrected_sigmoid"),
        (64, "moe_persistent_corrected_sigmoid"),
    ] {
        let g = RoutedBlockGeometry {
            route: Route::CorrectedSigmoid {
                renorm: PickRenorm::BySum,
                scale: Some(1.8),
            },
            act: GatedAct::Silu,
            ..small(tokens)
        };
        let k = routed_block_kernel(g).unwrap_or_else(|e| panic!("{entry}: {e}"));
        assert_eq!(k.spec.kernel, entry, "{tokens} tokens");
        let ops = lowered(g).unwrap_or_else(|e| panic!("{entry}: {e}"));
        assert!(!ops.is_empty(), "{entry} emitted no ops");
    }
}

/// A corrected-sigmoid route that states neither `RouteRenorm` nor `RouteScale`, and one over gelu
/// experts, lower too: each is a constexpr of the same two entries.
#[test]
fn the_corrected_sigmoid_route_lowers_without_its_stated_steps() {
    for (renorm, scale, act) in [
        (PickRenorm::Unstated, None, GatedAct::Silu),
        (PickRenorm::BySum, None, GatedAct::Gelu),
    ] {
        for tokens in [1, 64] {
            let g = RoutedBlockGeometry {
                route: Route::CorrectedSigmoid { renorm, scale },
                act,
                ..small(tokens)
            };
            let ops = lowered(g).unwrap_or_else(|e| panic!("{g:?}: {e}"));
            assert!(!ops.is_empty(), "{g:?} emitted no ops");
        }
    }
}

/// A route and activation no entry of `kernels/moe.py` computes is refused by name, never bound
/// to another's entry: the scaled-softmax entries compute gelu experts alone, and none computes
/// gpt-oss's SwiGLU.
#[test]
fn a_route_no_entry_computes_is_refused() {
    for g in [
        RoutedBlockGeometry {
            act: GatedAct::Silu,
            ..small(1)
        },
        RoutedBlockGeometry {
            act: GatedAct::SwigluOai,
            ..glm_4_7_flash(1)
        },
    ] {
        let refusal = routed_block_kernel(g).err().unwrap_or_default();
        assert!(
            refusal.contains("has no entry computing"),
            "{g:?}: {refusal:?}"
        );
    }
}

/// Every decode batch and prompt chunk glm-4.7-flash's ladder asks for lowers in the form its
/// token count takes: the gathered form up to 16 tokens (4 picks each of 64 experts), the
/// persistent form past it.
#[test]
fn every_batch_lowers_at_glm_4_7_flash_geometry() {
    let failed: Vec<String> = [1, 2, 4, 8, 16, 17, 32, 64, 128, 256, 512]
        .into_iter()
        .filter_map(|tokens| {
            let g = match glm_4_7_flash(tokens).grouped() {
                Ok(g) => g,
                Err(e) => return Some(format!("{tokens} tokens: its group: {e}")),
            };
            match lowered(g) {
                Ok(ops) if !ops.is_empty() => None,
                Ok(_) => Some(format!("{tokens} tokens: no ops")),
                Err(e) => Some(format!("{tokens} tokens: {e}")),
            }
        })
        .collect();
    assert!(failed.is_empty(), "routed block:\n{}", failed.join("\n"));
}

/// A float8 block's small geometry: [`small`]'s at an intermediate the down bank's float8 blocks
/// are whole at (a float8 kernel block's `k` is whole 128-code sticks).
fn small_fp8(tokens: u32) -> RoutedBlockGeometry {
    RoutedBlockGeometry {
        inter: 128,
        bank: ExpertBank::Fp8,
        ..small(tokens)
    }
}

/// A float8 block binds its intermediate at whole float8 sticks, the `k` of its down blocks:
/// gemma-4-26b's 704 at 768 whether or not its gate splits there (1024 experts read it whole, where
/// the 16-bit block binds its own 704), glm-4.7-flash's 1536 as it is.
#[test]
fn a_float8_block_binds_its_intermediate_at_whole_float8_sticks() {
    let fp8 = |g: RoutedBlockGeometry| RoutedBlockGeometry {
        bank: ExpertBank::Fp8,
        ..g
    };
    assert_eq!(fp8(gemma_4_26b(1)).bound_inter(), Ok(768));
    let whole = RoutedBlockGeometry {
        experts: 1024,
        ..gemma_4_26b(1)
    };
    assert_eq!(fp8(whole).bound_inter(), Ok(768));
    assert_eq!(fp8(glm_4_7_flash(1)).bound_inter(), Ok(1536));
}

/// ⭐ A FLOAT8 BLOCK'S GATHERED FORM READS ITS EXPERTS' CODES WHERE THEY LIE — at the small
/// geometry, gemma-4-26b's and glm-4.7-flash's, either route: each token's gate, up and down are
/// one float8 contraction each (`…_fq_gmm`, its kernel read through the token's expert index),
/// and no 16-bit contraction reads a bank.
#[test]
fn a_float8_blocks_gathered_form_contracts_against_its_codes() {
    for (g, what) in [
        (small_fp8(1), "small"),
        (small_fp8(2), "small, two tokens"),
        (
            RoutedBlockGeometry {
                bank: ExpertBank::Fp8,
                ..gemma_4_26b(1)
            },
            "gemma-4-26b",
        ),
        (
            RoutedBlockGeometry {
                bank: ExpertBank::Fp8,
                ..glm_4_7_flash(1)
            },
            "glm-4.7-flash",
        ),
    ] {
        let k = routed_block_kernel(g).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(k.spec.kernel, "moe_gathered_fp8", "{what}");
        let ops = lowered(g).unwrap_or_else(|e| panic!("{what}: {e}"));
        let h = histogram(&ops);
        eprintln!(
            "moe_gathered_fp8 at {what}: {} descriptors {h:?}",
            ops.len()
        );
        let fp8 = ops
            .iter()
            .filter(|o| o.op_name.ends_with("_fq_gmm"))
            .count();
        assert_eq!(
            fp8,
            3 * g.tokens as usize,
            "{what}: one float8 contraction a projection a token: {h:?}"
        );
        assert_eq!(
            h.get("batchmatmul"),
            None,
            "{what}: a 16-bit contraction in a float8 block: {h:?}"
        );
    }
}

/// A float8 block's persistent form walks its experts one a trip: each trip's three contractions
/// are the dense float8 one (`_fq_mm`) against its expert's block of the bank, read where it lies,
/// and no 16-bit contraction reads a code.
#[test]
fn a_float8_blocks_persistent_form_contracts_one_expert_a_trip() {
    for (g, what) in [
        (small_fp8(64), "small"),
        (
            RoutedBlockGeometry {
                bank: ExpertBank::Fp8,
                ..gemma_4_26b(64)
            },
            "gemma-4-26b",
        ),
        (
            RoutedBlockGeometry {
                bank: ExpertBank::Fp8,
                ..glm_4_7_flash(64)
            },
            "glm-4.7-flash",
        ),
    ] {
        let k = routed_block_kernel(g).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(k.spec.kernel, "moe_persistent_fp8", "{what}");
        let ops = lowered(g).unwrap_or_else(|e| panic!("{what}: {e}"));
        let h = histogram(&ops);
        eprintln!(
            "moe_persistent_fp8 at {what}: {} descriptors {h:?}",
            ops.len()
        );
        let fp8 = ops.iter().filter(|o| o.op_name.ends_with("_fq_mm")).count();
        assert_eq!(
            fp8,
            3 * g.experts as usize,
            "{what}: one float8 contraction a projection an expert: {h:?}"
        );
        assert_eq!(
            h.get("batchmatmul"),
            None,
            "{what}: a 16-bit contraction in a float8 block: {h:?}"
        );
    }
}

/// ⭐ A FLOAT8 BLOCK TAKES THE WIDE TRIPS THE 16-BIT BLOCK TAKES — a trip of several experts
/// contracts against a run of its banks' float8 blocks, at the small geometry, gemma-4-26b's and
/// glm-4.7-flash's own, at a row count the cores divide (the plan divides the trip by its batches:
/// one contraction a projection) and at one they do not (a contraction a batch). At every width
/// the block lowers and every contraction of it is the float8 one; at the width the block picks
/// ([`RoutedBlockGeometry::grouped`], by device time) it costs no more descriptors than at one
/// expert a trip — the launch groups a bake counts.
#[test]
fn a_float8_block_walks_several_experts_a_trip() {
    let fp8 = |g: RoutedBlockGeometry| RoutedBlockGeometry {
        bank: ExpertBank::Fp8,
        ..g
    };
    let descriptors = |p: &Priced| histogram(&p.ops).values().sum::<usize>();
    let mut failed = Vec::new();
    for (g, what) in [
        (small_fp8(64), "small, 64 rows"),
        (small_fp8(17), "small, 17 rows"),
        (fp8(gemma_4_26b(64)), "gemma-4-26b, 64 rows"),
        (fp8(gemma_4_26b(17)), "gemma-4-26b, 17 rows"),
        (fp8(gemma_4_26b(256)), "gemma-4-26b, 256 rows"),
        (fp8(gemma_4_26b(512)), "gemma-4-26b, 512 rows"),
        (fp8(glm_4_7_flash(64)), "glm-4.7-flash, 64 rows"),
        (fp8(glm_4_7_flash(17)), "glm-4.7-flash, 17 rows"),
    ] {
        let at_width = priced_widths(g, what);
        let one = match &at_width[&1] {
            Ok(p) => descriptors(p),
            Err(e) => {
                failed.push(format!("{what}, one expert a trip: {e}"));
                continue;
            }
        };
        for (width, at) in &at_width {
            match at {
                Ok(p) if histogram(&p.ops).contains_key("batchmatmul") => failed.push(format!(
                    "{what}, {width} experts a trip: a 16-bit contraction in a float8 block: {:?}",
                    histogram(&p.ops)
                )),
                Ok(_) => {}
                Err(e) => failed.push(format!("{what}, {width} experts a trip: {e}")),
            }
        }
        match g.grouped() {
            Ok(picked) => {
                let width = picked.group.get();
                eprintln!("{what}: picks {width} experts a trip");
                match at_width.get(&width).and_then(|at| at.as_ref().ok()) {
                    Some(p) if descriptors(p) <= one => {}
                    Some(p) => failed.push(format!(
                        "{what}: picks {width} experts a trip at {} descriptors, {one} at one",
                        descriptors(p)
                    )),
                    None => failed.push(format!(
                        "{what}: picks {width} experts a trip, a width that did not lower"
                    )),
                }
            }
            Err(e) => failed.push(format!("{what}: no pick: {e}")),
        }
    }
    assert!(
        failed.is_empty(),
        "float8 routed block:\n{}",
        failed.join("\n")
    );
}
