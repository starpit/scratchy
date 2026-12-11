// SPDX-License-Identifier: Apache-2.0
//! ⭐ A LATENT ATTENTION'S ROTATION, AS SPYRE STAGES IT — the forward states the rotation as steps
//! that name no table: `SubOp::MlaRopeQ` reads the queries and `SubOp::MlaAppend` the latent and
//! the shared key, each rotating lanes `(2i, 2i + 1)` at its row's position. The device's
//! rotation (`kernels/mlarope.py`) reads three more tensors, which [`LatentRotary::mint`] inserts
//! into the graph as sources:
//!
//! * the cos and sin tables, `[rows, rope]` — row `r` its position's angles, each pair's at both
//!   of its lanes. The host fills them every step, as it fills every rope source
//!   ([`crate::wiring::Wiring::cos_srcs`] / [`crate::wiring::Wiring::sin_srcs`]);
//! * the pairing's signed lane permutation, `[rope, rope]`, staged once at load
//!   ([`crate::wiring::LoadConst::RotaryPartner`]).
//!
//! Every rotating step of a graph reads the one set: a row's position is the forward's, the same
//! at every layer and for the queries and the key alike.

use scratchy_subtile::extent::Extent;
use scratchy_subtile::subtile_ir::{
    RopeForm, SubOp, SubtileIR, TensorId, TensorShape, insert_sources,
};

use crate::wiring::{LoadConst, RotaryKind};

/// The table one rotating step reads: as tall as the plane it rotates, one rope part wide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatedTable {
    step: usize,
    op: &'static str,
    rows: Extent,
    rope: u32,
}

/// Two rotating steps of one graph whose tables differ: a graph's latent attentions read one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TablesDisagree {
    first: StatedTable,
    other: StatedTable,
}

impl std::fmt::Display for TablesDisagree {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { first, other } = self;
        write!(
            f,
            "step {} ({}) rotates {} lanes over {} row(s), step {} ({}) {} lanes over {}: a \
             graph's latent attentions read one table",
            other.step,
            other.op,
            other.rope,
            other.rows.len(),
            first.step,
            first.op,
            first.rope,
            first.rows.len()
        )
    }
}

/// The rotation's minted sources and the class they are tables of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatentRotary {
    kind: RotaryKind,
    cos: TensorId,
    sin: TensorId,
    partner: TensorId,
}

impl LatentRotary {
    /// The rotation of `ir`'s latent attentions at the model's rope base `theta`, its three
    /// tensors inserted as sources — `None` for a graph that rotates no latent attention. The
    /// tables are as tall as the planes the steps rotate and one rope part wide; steps that
    /// disagree on either are refused, naming both.
    pub fn mint<F: RopeForm>(
        ir: &mut SubtileIR<F>,
        theta: f32,
    ) -> Result<Option<Self>, TablesDisagree> {
        // Each rotating step's table: the queries' of `MlaRopeQ` (`[q]`), the shared key's of
        // `MlaAppend` (`[latent, k_pe]`).
        let mut stated: Option<StatedTable> = None;
        for (step, node) in ir.nodes.iter().enumerate() {
            let (mla, plane) = match &node.op {
                SubOp::MlaRopeQ { mla } => (mla, &node.inputs[0]),
                SubOp::MlaAppend { mla, .. } => (mla, &node.inputs[1]),
                _ => continue,
            };
            let table = StatedTable {
                step,
                op: node.op.name(),
                rows: ir.tensors[plane.tensor.index()].rows,
                rope: mla.rope().get(),
            };
            match stated {
                None => stated = Some(table),
                Some(first) if (first.rows, first.rope) == (table.rows, table.rope) => {}
                Some(first) => {
                    return Err(TablesDisagree {
                        first,
                        other: table,
                    });
                }
            }
        }
        let Some(StatedTable { rows, rope, .. }) = stated else {
            return Ok(None);
        };
        let table = TensorShape {
            rows,
            cols: Extent::lit(rope),
        };
        let tids = insert_sources(ir, [table, table, TensorShape::lit(rope, rope)]);
        Ok(Some(LatentRotary {
            // The steps' own pairing: adjacent lanes, over the rope part's width.
            kind: RotaryKind::Interleaved {
                head_dim: rope,
                theta_bits: theta.to_bits(),
            },
            cos: tids[0],
            sin: tids[1],
            partner: tids[2],
        }))
    }

    /// The class the tables are of.
    pub fn kind(&self) -> RotaryKind {
        self.kind
    }

    /// The cos table, `[rows, rope]`.
    pub fn cos(&self) -> TensorId {
        self.cos
    }

    /// The sin table, `[rows, rope]` — plain: the permutation carries the rotation's sign.
    pub fn sin(&self) -> TensorId {
        self.sin
    }

    /// The pairing's signed lane permutation, `[rope, rope]`.
    pub fn partner(&self) -> TensorId {
        self.partner
    }

    /// The permutation's load constant.
    pub fn partner_const(&self) -> (u32, LoadConst) {
        (
            self.partner.index() as u32,
            LoadConst::RotaryPartner { kind: self.kind },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scratchy_ir::model_facts as mf;
    use scratchy_subtile::extent::Dims;
    use scratchy_subtile::subtile_ir::{SubtileId, SubtileNode, TensorRegion};

    const THETA: f32 = 1e6;

    fn mla(rope: u32) -> mf::Mla {
        mf::Mla::new(
            mf::QueryHeads::new(2),
            mf::LatentRank::new(512),
            mf::HeadDim::new(192),
            mf::RotDim::new(rope),
            mf::HeadDim::new(256),
            mf::AttnScale::new(0.0625),
        )
        .expect("a latent attention")
    }

    /// One query plane a rotating step, each rotated into a plane of its own: `ropes[i]` is step
    /// `i`'s rope width. Sources first (the planes), then the outputs.
    fn graph(rows: u32, ropes: &[u32]) -> SubtileIR {
        let n = ropes.len();
        let plane = |rope: u32| TensorShape::lit(rows, 2 * (192 + rope));
        let tensors: Vec<TensorShape> =
            ropes.iter().chain(ropes).map(|&rope| plane(rope)).collect();
        let whole = |t: usize| TensorRegion {
            tensor: TensorId::from_index(t),
            region: tensors[t].whole(),
        };
        let nodes = ropes
            .iter()
            .enumerate()
            .map(|(i, &rope)| SubtileNode {
                id: SubtileId::from_index(i),
                op: SubOp::MlaRopeQ { mla: mla(rope) },
                inputs: vec![whole(i)],
                output: whole(n + i),
            })
            .collect();
        SubtileIR {
            dims: Dims::default(),
            num_sources: n as u32,
            nodes,
            result: TensorId::from_index(2 * n - 1),
            op_output: Vec::new(),
            tensors,
        }
    }

    #[test]
    fn a_graph_with_no_latent_attention_mints_nothing() {
        let mut ir: SubtileIR = SubtileIR {
            dims: Dims::default(),
            tensors: vec![TensorShape::lit(4, 512)],
            num_sources: 1,
            nodes: Vec::new(),
            result: TensorId::from_index(0),
            op_output: Vec::new(),
        };
        assert_eq!(LatentRotary::mint(&mut ir, THETA), Ok(None));
        assert_eq!((ir.num_sources, ir.tensors.len()), (1, 1));
    }

    /// The tables are as tall as the rotated plane and one rope part wide, the permutation is
    /// square over the rope part, all three are sources past the graph's own, and the class is
    /// the steps' adjacent pairing at the model's base.
    #[test]
    fn the_rotation_mints_two_tables_and_the_permutation() {
        let mut ir = graph(31, &[64, 64]);
        let rotary = LatentRotary::mint(&mut ir, THETA)
            .expect("the steps agree")
            .expect("the graph rotates");
        assert_eq!(ir.num_sources, 5);
        let ids = [rotary.cos(), rotary.sin(), rotary.partner()].map(|t| t.index());
        assert_eq!(ids, [2, 3, 4]);
        assert_eq!(ir.tensors[2], TensorShape::lit(31, 64));
        assert_eq!(ir.tensors[3], TensorShape::lit(31, 64));
        assert_eq!(ir.tensors[4], TensorShape::lit(64, 64));
        let kind = RotaryKind::Interleaved {
            head_dim: 64,
            theta_bits: THETA.to_bits(),
        };
        assert_eq!(rotary.kind(), kind);
        // The steps keep their planes and write past the minted sources.
        assert_eq!(ir.nodes[1].inputs[0].tensor.index(), 1);
        assert_eq!(ir.nodes[1].output.tensor.index(), 6);
        let mints = crate::graph_mints::GraphMints {
            latent_rotary: Some(rotary),
            ..Default::default()
        };
        assert_eq!(
            mints.load_consts().collect::<Vec<_>>(),
            vec![(4, LoadConst::RotaryPartner { kind })]
        );
    }

    #[test]
    fn steps_that_disagree_on_the_rope_width_are_refused_naming_both() {
        let mut ir = graph(4, &[64, 128]);
        let e = LatentRotary::mint(&mut ir, THETA)
            .expect_err("two rope widths")
            .to_string();
        assert!(e.contains("128 lanes") && e.contains("64 lanes"), "{e}");
        assert_eq!(ir.num_sources, 2, "a refused mint inserts nothing");
    }
}
