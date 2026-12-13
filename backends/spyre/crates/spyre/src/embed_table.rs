// SPDX-License-Identifier: Apache-2.0
//! ⭐ THE EMBEDDING TABLE OF A MODEL WHOSE DECODE HEAD IS A SECOND MATRIX.
//!
//! A decode step's input row is the embedding of the token the step before it drew, gathered on
//! the card by the chained head (`scratchy_subtile::subtile_ir::mint_embed_chain`). A model that
//! ties its word embeddings holds one matrix: its vocabulary projection's weight is the table, and
//! the projection's own matmul makes it a kernel weight of the graph. A model that does not holds
//! two, and no op of its forward reads the table. The shared bridge states it for a consumer that
//! gathers in the graph, as this target does (`EmbedGather::InGraph`): one source of the
//! projection's shape under `SourceBinding::EmbedTable`, which the tape carries as a fact
//! (`LoweredDecode::embed_table`) and [`EmbedTable::of`] reads.
//!
//! The chain's gather reads a kernel's layout, so the table is staged as the projection's weight
//! is — its checkpoint's `[vocab, hidden]` rows are the `[hidden, vocab]` kernel's disk order —
//! and each place that asks which sources are kernel weights takes this fact beside the matmuls'
//! operands ([`EmbedTable::kernel`], [`kernel_operands`]).

use scratchy_subtile::handoff::{EmbedState, EmbedTableSource, LoweredDecode};
use scratchy_subtile::lower::InputRef;
use scratchy_subtile::subtile_ir::{SubOp, TensorId};

/// ⭐ AN UNTIED MODEL'S EMBEDDING TABLE, A SOURCE OF ITS TAPE — the tape's own fact
/// ([`EmbedTableSource`]: its source index, which is the graph's tensor id, since a source keeps
/// its index through every lowering and every later source insert), with the `[hidden, vocab]`
/// the tape states it at. The chained head's gather, minted on the lowered graph, is its one
/// reader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbedTable {
    source: EmbedTableSource,
    hidden: u32,
    vocab: u32,
}

impl EmbedTable {
    /// ⭐ THE TABLE `tape` STATES — `None` for a tape that states none: a model whose vocabulary
    /// projection's weight is its table.
    pub fn of<E: EmbedState>(tape: &LoweredDecode<E>) -> Option<Self> {
        let source = tape.embed_table()?;
        let shape = tape.input.sources[source.index()];
        Some(Self {
            source,
            hidden: shape.rows.len(),
            vocab: shape.cols.len(),
        })
    }

    /// The table's tape source index.
    pub fn source(&self) -> usize {
        self.source.index()
    }

    /// The table's tensor in the graph lowered from its tape.
    pub fn tensor(&self) -> TensorId {
        TensorId::from_index(self.source.index())
    }

    /// The table as the kernel weight it is staged as: its tensor id and the `[k = hidden, n =
    /// vocab]` its checkpoint holds, as a vocabulary projection's weight is stated.
    pub fn kernel(&self) -> (u32, (u32, u32)) {
        (self.source.index() as u32, (self.hidden, self.vocab))
    }
}

/// ⭐ THE SOURCES OF `tape` STAGED AS KERNEL WEIGHTS — each `MatmulTile`'s weight operand, and
/// an untied model's embedding table: the sources whose checkpoint bytes are a `[k, n]` kernel's
/// `[n, k]` disk order.
pub fn kernel_operands<E: EmbedState>(tape: &LoweredDecode<E>) -> std::collections::HashSet<usize> {
    let mut kernels: std::collections::HashSet<usize> = (tape.input.ops.iter())
        .filter(|od| matches!(od.op, SubOp::MatmulTile { .. }))
        .filter_map(|od| match od.inputs.get(1) {
            Some(InputRef::Ext(e)) => Some(*e),
            _ => None,
        })
        .collect();
    kernels.extend(tape.embed_table().map(EmbedTableSource::index));
    kernels
}

#[cfg(test)]
mod tests {
    use super::*;
    use scratchy_subtile::handoff::SourceBinding;
    use scratchy_subtile::lower::{
        InputRef::{Ext, Op},
        LoweringInput, OpDesc,
    };
    use scratchy_subtile::subtile_ir::SourceShape;

    const HIDDEN: u32 = 128;
    const VOCAB: u32 = 1000;

    /// A forward's tail as the bridge states it: the embedded row, a vocabulary projection of it
    /// against source 1 and a logit scale — then `tables`, each an embedding table of the
    /// projection's shape.
    fn tape(tables: &[u32]) -> Result<LoweredDecode, scratchy_subtile::handoff::TwoEmbedRows> {
        let mut sources = vec![SourceShape::lit(1, HIDDEN), SourceShape::lit(HIDDEN, VOCAB)];
        let mut bindings = vec![
            SourceBinding::EmbeddedHidden,
            SourceBinding::Weight { id: 7, index: None },
        ];
        for &id in tables {
            sources.push(SourceShape::lit(HIDDEN, VOCAB));
            bindings.push(SourceBinding::EmbedTable { id });
        }
        let input = LoweringInput {
            dims: Default::default(),
            sources,
            ops: vec![
                OpDesc::literal(
                    SubOp::MatmulTile {
                        n: VOCAB,
                        weight: scratchy_subtile::lower::GemmWeight::Dense,
                    },
                    1,
                    vec![Ext(0), Ext(1)],
                ),
                OpDesc::literal(SubOp::ScalarMul { scale: 0.5 }, 1, vec![Op(0)]),
            ],
            result: 1,
            exported: None,
        };
        LoweredDecode::new(
            input,
            bindings,
            vec![None; 2],
            Default::default(),
            vec![None; 2],
            Vec::new(),
        )
    }

    /// ⭐ AN UNTIED MODEL'S TABLE IS READ OFF ITS TAPE — the source the bridge states it at, at
    /// its projection's shape, and a kernel weight beside the projection's own.
    #[test]
    fn an_untied_models_table_is_its_tapes_source() {
        let stated = tape(&[3]).expect("one table");
        let table = EmbedTable::of(&stated).expect("an untied model's");
        assert_eq!(table.source(), 2);
        assert_eq!(table.kernel(), (2, (HIDDEN, VOCAB)));
        assert_eq!(kernel_operands(&stated), [1, 2].into_iter().collect());
    }

    /// A tied model's tape states no table: its projection's weight is the table, and the
    /// projection's matmul the one fact that makes it a kernel.
    #[test]
    fn a_tied_models_tape_states_no_table_of_its_own() {
        let stated = tape(&[]).expect("no table");
        assert_eq!(EmbedTable::of(&stated), None);
        assert_eq!(kernel_operands(&stated), [1].into_iter().collect());
    }

    /// A model's embedding table is one: a tape that states two is no tape.
    #[test]
    fn a_tape_states_one_table() {
        let two = tape(&[3, 4]).expect_err("two tables");
        assert_eq!(
            (two.first, two.second, two.source),
            (2, 3, scratchy_subtile::handoff::EmbedSource::Table)
        );
    }
}
