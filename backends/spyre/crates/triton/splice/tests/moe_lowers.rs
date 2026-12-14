// SPDX-License-Identifier: Apache-2.0
//! `kernels/moe.py`'s entry points as the splice binds them ([`MoeProgram::kernel`]), from Triton
//! source to SuperDSC through the whole-function door, their banks allocated as the bake allocates
//! them ([`scratchy_triton_splice::allocate_moe_banks`]).

use scratchy_subtile::subtile_ir::GatedAct;
use scratchy_triton_splice::{
    ExpertGeometry, ExpertGroup, MoeProgram, PickNorm, Route, RouteGeometry, RoutedBanks,
    RouterRow, lower_moe_program_alone,
};

type Op = ktir_superdsc::emit::EmittedOp<ktir_superdsc::collective::TpWorld<1>>;

/// The emulator tests' small geometry, with whole-stick expert lanes, at `tokens` rows.
fn small(tokens: u32) -> ExpertGeometry {
    ExpertGeometry {
        tokens,
        hidden: 128,
        inter: 64,
        experts: 64,
        top_k: 8,
        act: GatedAct::Gelu,
        banks: RoutedBanks::DENSE,
    }
}

/// gemma-4-26b-a4b's own (`configs/gemma4-moe/gemma-4-26b-a4b-it.json`: hidden 2816, moe
/// intermediate 704, 128 experts, top-8, gelu experts), at `tokens` rows.
fn gemma_4_26b(tokens: u32) -> ExpertGeometry {
    ExpertGeometry {
        tokens,
        hidden: 2816,
        inter: 704,
        experts: 128,
        top_k: 8,
        act: GatedAct::Gelu,
        banks: RoutedBanks::DENSE,
    }
}

/// glm-4.7-flash's own (`configs/glm4-moe-lite/glm-4.7-flash.json`: hidden 2048, moe intermediate
/// 1536, 64 experts, top-4, silu experts), at `tokens` rows.
fn glm_4_7_flash(tokens: u32) -> ExpertGeometry {
    ExpertGeometry {
        tokens,
        hidden: 2048,
        inter: 1536,
        experts: 64,
        top_k: 4,
        act: GatedAct::Silu,
        banks: RoutedBanks::DENSE,
    }
}

/// gemma-4's route: the gathered logits scaled, a softmax over the picks, each pick scaled by its
/// expert's scale.
const GEMMA_ROUTE: Route = Route {
    row: RouterRow::ExpertScale,
    scale: Some(0.25),
    norm: PickNorm::Softmax,
    last_scale: None,
};

/// glm-4.7-flash's route: picks by the corrected sigmoid, their sigmoids renormalised by their sum
/// and scaled by 1.8.
const GLM_ROUTE: Route = Route {
    row: RouterRow::SigmoidBias,
    scale: None,
    norm: PickNorm::BySum,
    last_scale: Some(1.8),
};

fn route(tokens: u32, experts: u32, top_k: u32, route: Route) -> MoeProgram {
    MoeProgram::Route(RouteGeometry {
        tokens,
        experts,
        top_k,
        route,
    })
}

/// Both expert programs of `g`, at one expert a trip.
fn experts(g: ExpertGeometry) -> [MoeProgram; 2] {
    [
        MoeProgram::GateUp(g, ExpertGroup::ONE),
        MoeProgram::Down(g, ExpertGroup::ONE),
    ]
}

fn lowered(p: MoeProgram) -> Result<Vec<Op>, String> {
    lower_moe_program_alone(p).map(|(ops, _)| ops)
}

fn entry(p: MoeProgram) -> String {
    p.kernel()
        .map(|k| k.spec.kernel)
        .unwrap_or_else(|e| panic!("{p:?}: {e}"))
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

/// Every program of `programs` that fails to lower, or lowers to nothing, named.
fn unlowered(programs: impl IntoIterator<Item = MoeProgram>) -> Vec<String> {
    programs
        .into_iter()
        .filter_map(|p| match lowered(p) {
            Ok(ops) if !ops.is_empty() => None,
            Ok(_) => Some(format!("{p:?}: no ops")),
            Err(e) => Some(format!("{p:?}: {e}")),
        })
        .collect()
}

/// gemma-4-26b's expert group at each persistent row count its prefill rungs bake: of the groups
/// that divide the cores and the experts, the one whose gate·up and down together the device runs
/// soonest, the fewer trips on a tie ([`ExpertGeometry::walk`]) — one group, both programs'. Main's
/// one fused walk took 8 experts a trip at 128 rows, its win over 16 under 1.5%, inside the device
/// rates' own fit error; the two programs' walk takes 16 there. This test moves with a firmer
/// measurement of the device rates, never the rates with it.
#[test]
fn gemma_4_26b_groups_its_experts_by_each_programs_device_time() {
    let grouped: Vec<(u32, u32, u32)> = [64, 128, 256, 512]
        .into_iter()
        .map(|tokens| {
            let [gate_up, down] = experts(gemma_4_26b(tokens)).map(|p| {
                p.grouped()
                    .ok()
                    .and_then(MoeProgram::experts)
                    .map_or(0, |(_, group)| group.get())
            });
            (tokens, gate_up, down)
        })
        .collect();
    assert_eq!(
        grouped,
        [(64, 16, 16), (128, 16, 16), (256, 8, 8), (512, 4, 4)],
        "gemma-4-26b's (rows, gate·up experts a trip, down experts a trip)"
    );
}

/// Every entry of `kernels/moe.py` lowers at the small geometry, in the form its token count
/// takes: one token the gathered expert programs, a whole stick of them the persistent.
#[test]
fn every_entry_point_lowers_to_superdsc() {
    for (p, want) in [
        (route(1, 64, 8, GEMMA_ROUTE), "moe_route"),
        (route(1, 64, 8, GLM_ROUTE), "moe_route"),
        (route(64, 64, 8, GLM_ROUTE), "moe_route"),
        (experts(small(1))[0], "moe_gate_up_gathered"),
        (experts(small(1))[1], "moe_down_gathered"),
        (experts(small(64))[0], "moe_gate_up_persistent"),
        (experts(small(64))[1], "moe_down_persistent"),
    ] {
        assert_eq!(entry(p), want, "{p:?}");
        let ops = lowered(p).unwrap_or_else(|e| panic!("{want}: {e}"));
        eprintln!("{want}: {} ops {:?}", ops.len(), histogram(&ops));
        assert!(!ops.is_empty(), "{want} emitted no ops");
    }
}

/// Every bank fp8 (`ExpertWeight::Fp8Dynamic`).
fn fp8(g: ExpertGeometry) -> ExpertGeometry {
    use scratchy_subtile::lower::ExpertWeight::Fp8Dynamic;
    ExpertGeometry {
        banks: RoutedBanks {
            gate: Fp8Dynamic,
            up: Fp8Dynamic,
            down: Fp8Dynamic,
        },
        ..g
    }
}

/// An fp8 bank is taken as its codes with one scale per output channel, a run of its projection's
/// contraction width along the expert's row: `hidden` for the gate and up, the bound intermediate
/// for the down; an f16 operand as `*fp16`.
#[test]
fn an_fp8_bank_is_taken_as_codes_with_a_scale_per_output_channel() {
    use triton_frontend::codegen::ArgSpec;
    use triton_frontend::ttir::{FloatKind, GroupScaled};
    let g = fp8(small(1));
    let [gate_up, down] = experts(g).map(|p| p.kernel().unwrap_or_else(|e| panic!("{e}")));
    let scaled = |group: u32| {
        ArgSpec::Scaled(GroupScaled {
            codes: FloatKind::F8E4M3FN,
            value: FloatKind::F16,
            group: std::num::NonZeroU32::new(group).expect("a width is not zero"),
            activations: triton_frontend::ttir::Activations::DynamicPerRow,
        })
    };
    let f16 = ArgSpec::parse("*fp16").expect("a signature spelling");
    let bound = g.bound_inter().unwrap_or_else(|e| panic!("{e}"));
    for (k, p, want) in [
        (&gate_up, "gate", scaled(g.hidden)),
        (&gate_up, "up", scaled(g.hidden)),
        (&gate_up, "x", f16.clone()),
        (&down, "down", scaled(bound)),
        (&down, "act", f16),
    ] {
        assert_eq!(
            k.spec.signature.get(p),
            Some(&want),
            "{}'s `{p}`",
            k.spec.kernel
        );
    }
}

/// The experts of an fp8 block contract codes: every contraction is the device's fp8 batched
/// contraction, and no bank is widened.
fn contracts_codes(what: &str, ops: &[Op]) {
    let h = histogram(ops);
    assert!(
        h.contains_key("batchmatmulfp8")
            && !h.contains_key("batchmatmul")
            && !h.contains_key("fp8todl16"),
        "{what}: the experts contract e4m3 codes, unwidened: {h:?}"
    );
}

/// Every program of `programs` lowered, each contracting codes ([`contracts_codes`]); those that
/// fail to lower, or lower to nothing, named.
fn uncoded(programs: impl IntoIterator<Item = MoeProgram>) -> Vec<String> {
    programs
        .into_iter()
        .filter_map(|p| match lowered(p) {
            Ok(ops) if !ops.is_empty() => {
                contracts_codes(&format!("{p:?}"), &ops);
                None
            }
            Ok(_) => Some(format!("{p:?}: no ops")),
            Err(e) => Some(format!("{p:?}: {e}")),
        })
        .collect()
}

/// Both forms of both expert programs lower with fp8 banks, contracting codes.
#[test]
fn both_forms_lower_with_fp8_banks() {
    let failed = uncoded([1, 64].into_iter().flat_map(|t| experts(fp8(small(t)))));
    assert!(failed.is_empty(), "fp8 banks:\n{}", failed.join("\n"));
}

/// The persistent form with fp8 banks at gemma-4-26b's geometry, at every experts-a-trip the
/// reference's fit admits ([`ExpertGroup::new`]) — the groups the bake prices
/// ([`MoeProgram::grouped`]): a trip reads `GROUP` experts' codes and their scales as one window
/// of each bank.
#[test]
fn the_persistent_form_lowers_fp8_banks_at_every_group() {
    let g = fp8(gemma_4_26b(64));
    let cores = ktir_superdsc::device_gen::BUILD_CORES;
    let groups: Vec<ExpertGroup> = std::iter::once(ExpertGroup::ONE)
        .chain((2..=cores).filter_map(|w| ExpertGroup::new(w, g.experts, cores)))
        .collect();
    let failed = uncoded(
        groups
            .iter()
            .flat_map(|&group| [MoeProgram::GateUp(g, group), MoeProgram::Down(g, group)]),
    );
    assert!(failed.is_empty(), "fp8 experts:\n{}", failed.join("\n"));
}

/// ⭐ A BLOCK OF CODES GROUPS AT LEAST AS WIDE AS ITS bf16 TWIN, AND RUNS SOONER — at every
/// persistent row count gemma-4-26b's prefill rungs bake, the fp8 block's expert group is no
/// narrower than the bf16 block's, and its device time below it: its contractions move half the
/// expert bytes (so a wider group can pay), and its dequantization (a row's
/// scale and each expert's channel scales, the latter restaged stick-major once a trip) stays where
/// the scratchpad plan holds its trip. MEASURED before the restage: a per-expert channel-scale op
/// over row bands the plan cannot hold spilled each scaled projection to HBM, 1 GB a block at 512
/// rows, and the fp8 block took one expert a trip there — 3342 ops a block against 1202.
#[test]
fn an_fp8_block_groups_at_least_as_wide_as_its_bf16_twin_and_runs_sooner() {
    for tokens in [64u32, 128, 256, 512] {
        let bf16 = gemma_4_26b(tokens);
        let at = |g: ExpertGeometry| {
            let group = g
                .walk()
                .unwrap_or_else(|e| panic!("gemma-4-26b at {tokens} rows: {e}"));
            let [gate_up, down] =
                [MoeProgram::GateUp(g, group), MoeProgram::Down(g, group)].map(|p| {
                    p.device_time()
                        .unwrap_or_else(|e| panic!("gemma-4-26b at {tokens} rows: {p:?}: {e}"))
                });
            (group.get(), gate_up + down)
        };
        let ((wb, tb), (wf, tf)) = (at(bf16), at(fp8(bf16)));
        assert!(
            wf >= wb,
            "{tokens} rows: the fp8 block's {wf} experts a trip against its bf16 twin's {wb}"
        );
        assert!(
            tf < tb,
            "{tokens} rows: the fp8 block at {tf:?} against its bf16 twin at {tb:?}"
        );
    }
}

/// Both fp8 expert programs at gemma-4-26b's geometry at every row count a decode or a prefill
/// chunk bakes below the persistent form's: several tokens' rows, each quantized on its own.
#[test]
fn the_fp8_block_lowers_at_several_rows() {
    let failed = uncoded((2..=16).flat_map(|tokens| experts(fp8(gemma_4_26b(tokens)))));
    assert!(failed.is_empty(), "fp8 experts:\n{}", failed.join("\n"));
}

#[test]
fn the_gathered_form_lowers_at_gemma_4_26b_geometry() {
    for p in experts(gemma_4_26b(1)) {
        let ops = lowered(p).unwrap_or_else(|e| panic!("{p:?}: {e}"));
        eprintln!(
            "{} at gemma-4-26b: {} descriptors {:?}",
            entry(p),
            ops.len(),
            histogram(&ops)
        );
        assert!(!ops.is_empty());
    }
}

/// Each call of a program's lowering: its function and whether it reads through an index.
fn calls(p: MoeProgram) -> Vec<(String, bool)> {
    let ops = lowered(p).unwrap_or_else(|e| panic!("{p:?}: {e}"));
    ops.iter()
        .flat_map(|o| {
            o.dsc().dscs_.dsc().computeOp_.iter().map(|c| {
                (
                    c.opFuncName.to_string(),
                    !c.indirectAccessIndexLabeledDs.is_empty(),
                )
            })
        })
        .collect()
}

/// ⭐ THE GATHERED FORM READS ITS EXPERTS WHERE THEY LIE — each token's gate, up and down are one
/// contraction each, its kernel read through the token's expert index, and no selected block is
/// copied out of its bank (a landing copy is an indirect `identity`).
#[test]
fn the_gathered_form_reads_its_experts_where_they_lie() {
    for tokens in [1usize, 2, 4, 8, 16] {
        for (p, projections) in experts(gemma_4_26b(tokens as u32)).into_iter().zip([2, 1]) {
            let calls = calls(p);
            let count = |func: &str, indirect: bool| {
                calls
                    .iter()
                    .filter(|(f, i)| f == func && *i == indirect)
                    .count()
            };
            let name = entry(p);
            assert_eq!(
                (count("batchmatmul", true), count("batchmatmul", false)),
                (projections * tokens, 0),
                "{name}, {tokens} tokens: one gathered contraction a projection a token: {calls:?}"
            );
            assert_eq!(
                count("identity", true),
                0,
                "{name}, {tokens} tokens: a selected expert's block copied out of its bank: \
                 {calls:?}"
            );
        }
    }
}

/// ⭐ A TOKEN'S ROW IS SPRAYED IN MOVES THAT DO NOT GROW WITH ITS WIDTH. Past one token the row is
/// one row of the multi-row `x`, its sticks a row-block apart: it is copied out whole and sprayed
/// from the copy, never moved a stick at a time — so the gate·up program's copies of a batch are
/// the same at any hidden width.
#[test]
fn a_tokens_spray_does_not_grow_with_the_hidden_width() {
    let copies = |hidden: u32| {
        let [gate_up, _] = experts(ExpertGeometry {
            hidden,
            ..gemma_4_26b(4)
        });
        calls(gate_up)
            .iter()
            .filter(|(f, indirect)| f == "identity" && !indirect)
            .count()
    };
    assert_eq!(
        copies(2816),
        copies(1536),
        "4 tokens' copies, at hidden 2816 and 1536"
    );
}

/// Each gathered contraction's `[entries, 1, n]` result, in program order.
fn contractions(p: MoeProgram) -> Vec<Vec<i64>> {
    let node = p
        .kernel()
        .and_then(|k| k.program())
        .unwrap_or_else(|e| panic!("{p:?}: {e}"));
    node.func
        .ops_deep()
        .into_iter()
        .filter(|o| o.op_type == ktir_core::opkind::OpKind::LinalgBatchMatmul)
        .filter_map(|o| o.result_type.and_then(|t| t.dims()).map(<[i64]>::to_vec))
        .collect()
}

/// Both expert programs' gathered contractions, gate·up's then down's.
fn both_contractions(g: ExpertGeometry) -> [Vec<Vec<i64>>; 2] {
    experts(g).map(contractions)
}

/// ⭐ A GATHERED BLOCK IS READ IN THE COLUMN BLOCKS THE CORES HOLD — at gemma-4-26b the experts
/// bind their intermediate at 768 (704 is 11 sticks, no division 8 entries leave room for; 768 is
/// 12), so one token's 8 gate and up blocks `[2816, 768]` are 32 `[2816, 192]` column blocks and
/// its 8 down blocks `[768, 2816]` (44 sticks) 32 `[768, 704]`. Both forms bind the same 768.
#[test]
fn a_gathered_down_block_is_read_in_column_blocks() {
    assert_eq!(
        both_contractions(gemma_4_26b(1)),
        [
            vec![vec![32, 1, 192], vec![32, 1, 192]],
            vec![vec![32, 1, 704]]
        ]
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
    let g = ExpertGeometry {
        inter: 768,
        ..gemma_4_26b(1)
    };
    assert_eq!(g.bound_inter(), Ok(768));
    assert_eq!(
        both_contractions(g),
        [
            vec![vec![32, 1, 192], vec![32, 1, 192]],
            vec![vec![32, 1, 704]]
        ]
    );
}

/// The near-miss: the widened index carries `E·s` rows through fp16, exact only up to 2^11, so
/// 1024 experts read in 4 column blocks (4096 rows) leave every contraction whole — and the
/// experts, whose gate the bound width would read no differently, bind at their own 704.
#[test]
fn a_gathered_block_past_fp16_exact_rows_is_read_whole() {
    let g = ExpertGeometry {
        experts: 1024,
        ..gemma_4_26b(1)
    };
    assert_eq!(g.bound_inter(), Ok(704));
    assert_eq!(
        both_contractions(g),
        [
            vec![vec![8, 1, 704], vec![8, 1, 704]],
            vec![vec![8, 1, 2816]]
        ]
    );
}

/// Every decode batch and prompt chunk the bake's ladder asks for lowers in the form its token
/// count takes (by the expert bytes it moves, [`ExpertGeometry::gathered`]), each expert program
/// at the group it picks, and the route at every batch.
#[test]
fn every_batch_lowers_at_gemma_4_26b_geometry() {
    let mut failed = Vec::new();
    let mut programs = Vec::new();
    for tokens in [1, 2, 4, 8, 16, 25, 32, 35, 64, 71, 80, 88, 96, 112, 128] {
        programs.push(route(tokens, 128, 8, GEMMA_ROUTE));
        for p in experts(gemma_4_26b(tokens)) {
            match p.grouped() {
                Ok(p) => programs.push(p),
                Err(e) => failed.push(format!("{p:?}: its group: {e}")),
            }
        }
    }
    failed.extend(unlowered(programs));
    assert!(failed.is_empty(), "gemma-4-26b:\n{}", failed.join("\n"));
}

/// A route that states neither a normalization nor a scale, a softmax over sigmoid picks, and a
/// renorm over scaled logits lower too: each is a constexpr of the one entry.
#[test]
fn every_route_the_tape_states_lowers() {
    let mut routes = Vec::new();
    for row in [RouterRow::SigmoidBias, RouterRow::ExpertScale] {
        for norm in [PickNorm::Unstated, PickNorm::Softmax, PickNorm::BySum] {
            for (scale, last_scale) in [(None, None), (Some(0.25), Some(1.8))] {
                routes.push(Route {
                    row,
                    scale,
                    norm,
                    last_scale,
                });
            }
        }
    }
    let failed = unlowered(routes.into_iter().map(|r| route(1, 64, 8, r)));
    assert!(failed.is_empty(), "routes:\n{}", failed.join("\n"));
}

/// An activation no entry of `kernels/moe.py` computes is refused by name, never bound to another's
/// entry: none computes gpt-oss's SwiGLU.
#[test]
fn an_activation_no_entry_computes_is_refused() {
    for p in experts(ExpertGeometry {
        act: GatedAct::SwigluOai,
        ..glm_4_7_flash(1)
    }) {
        let refusal = p.kernel().err().unwrap_or_default();
        assert!(
            refusal.contains("has no entry computing"),
            "{p:?}: {refusal:?}"
        );
    }
}

/// Every decode batch and prompt chunk glm-4.7-flash's ladder asks for lowers in the form its
/// token count takes: the gathered expert programs up to 16 tokens (4 picks each of 64 experts),
/// the persistent past it, each at the group it picks; and its route at every batch.
#[test]
fn every_batch_lowers_at_glm_4_7_flash_geometry() {
    let mut failed = Vec::new();
    let mut programs = Vec::new();
    for tokens in [1, 2, 4, 8, 16, 17, 32, 64, 128, 256, 512] {
        programs.push(route(tokens, 64, 4, GLM_ROUTE));
        for p in experts(glm_4_7_flash(tokens)) {
            match p.grouped() {
                Ok(p) => programs.push(p),
                Err(e) => failed.push(format!("{p:?}: its group: {e}")),
            }
        }
    }
    failed.extend(unlowered(programs));
    assert!(failed.is_empty(), "glm-4.7-flash:\n{}", failed.join("\n"));
}

/// DIAGNOSTIC (not for merge): each model's expert group at every persistent prefill rung, as the
/// bake's walk picks it.
#[test]
fn diag_walk_at_every_prefill_rung() {
    const RUNGS: [u32; 27] = [
        7, 11, 15, 17, 19, 21, 23, 25, 27, 29, 31, 35, 39, 43, 47, 55, 63, 71, 80, 88, 96, 112,
        128, 192, 256, 384, 512,
    ];
    let models: [(&str, fn(u32) -> ExpertGeometry); 4] = [
        ("gemma-4-26b bf16", gemma_4_26b),
        ("gemma-4-26b fp8", |t| fp8(gemma_4_26b(t))),
        ("glm-4.7-flash bf16", glm_4_7_flash),
        ("glm-4.7-flash fp8", |t| fp8(glm_4_7_flash(t))),
    ];
    for (name, of) in models {
        let walks: Vec<String> = RUNGS
            .into_iter()
            .filter(|&t| !of(t).gathered())
            .map(|t| match of(t).walk() {
                Ok(g) => format!("{t}:{}", g.get()),
                Err(e) => format!("{t}:ERR({e})"),
            })
            .collect();
        eprintln!("DIAG walk {name}: {}", walks.join(" "));
    }
}
