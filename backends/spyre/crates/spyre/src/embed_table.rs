// SPDX-License-Identifier: Apache-2.0
//! ⭐ THE EMBEDDING TABLE OF A MODEL WHOSE DECODE HEAD IS A SECOND MATRIX.
//!
//! A decode step's input row is the embedding of the token the step before it drew, gathered on
//! the card by the chained head (`scratchy_subtile::subtile_ir::mint_embed_chain`). A model that
//! ties its word embeddings holds one matrix: its vocabulary projection's weight is the table, and
//! the projection's own matmul makes it a kernel weight of the graph. A model that does not holds
//! two, and no op of its forward reads the table (the tape begins at the embedded row). So the
//! target states it, once, on its own copy of the tape ([`EmbedTable::state`]): a source of the
//! projection's shape, bound to the embedding's weight, read back by that binding
//! ([`EmbedTable::of`]).
//!
//! The chain's gather reads a kernel's layout, so the table is staged as the projection's weight
//! is — its checkpoint's `[vocab, hidden]` rows are the `[hidden, vocab]` kernel's disk order —
//! and each place that asks which sources are kernel weights takes this fact beside the matmuls'
//! operands ([`EmbedTable::kernel`], [`kernel_operands`]).

use scratchy_subtile::handoff::{EmbedState, LoweredDecode, SourceBinding};
use scratchy_subtile::lower::InputRef;
use scratchy_subtile::subtile_ir::{SourceShape, SubOp, TensorId};

/// Whether a model's vocabulary projection is its embedding table: the model's own fact, which
/// the chained head's table follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbedTie {
    /// One matrix: the projection's weight is the table.
    Tied,
    /// Two: the table is the weight `embed`, which no op of the forward reads.
    Untied { embed: u32 },
}

/// ⭐ AN UNTIED MODEL'S EMBEDDING TABLE, A SOURCE OF ITS TAPE — by tape source index (which is
/// the graph's tensor id: a source keeps its index through every lowering and every later source
/// insert), with the `[hidden, vocab]` the tape states it at. No op of the tape reads it
/// ([`Self::of`] mints no other): the chained head's gather, minted on the lowered graph, is its
/// one reader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbedTable {
    source: usize,
    hidden: u32,
    vocab: u32,
}

/// Whether `binding` is the embedding weight `embed` itself.
fn binds(binding: &SourceBinding, embed: u32) -> bool {
    matches!(binding, SourceBinding::Weight { id, index: None } if *id == embed)
}

impl EmbedTable {
    /// ⭐ THE TABLE, STATED — `tape` with an untied model's embedding table appended as a source
    /// of its vocabulary projection's shape, under the embedding's weight binding. A tied model's
    /// tape is returned as it is: its projection's weight is the table. Refused where the forward
    /// ends in no vocabulary projection, or already binds the embedding's weight: a forward that
    /// reads its embedding table is tied.
    pub fn state(tape: LoweredDecode, tie: EmbedTie) -> Result<LoweredDecode, String> {
        let EmbedTie::Untied { embed } = tie else {
            return Ok(tape);
        };
        let Some(head) = tape.input.vocab_table() else {
            return Err(
                "its forward ends in no vocabulary projection, whose `[hidden, vocab]` an \
                 embedding table of its own is stated at"
                    .to_string(),
            );
        };
        if let Some(at) = tape.bindings().iter().position(|b| binds(b, embed)) {
            return Err(format!(
                "source {at} is bound to the embedding's weight already — a forward that reads \
                 its embedding table is tied"
            ));
        }
        let SourceShape { rows, cols } = tape.input.sources[head];
        let mut bindings = tape.bindings().to_vec();
        let LoweredDecode {
            mut input,
            op_tiles,
            norm_gain_add_tiles,
            op_expansion,
            unnamed_reads,
            ..
        } = tape;
        input.sources.push(SourceShape { rows, cols });
        bindings.push(SourceBinding::Weight {
            id: embed,
            index: None,
        });
        LoweredDecode::new(
            input,
            bindings,
            op_tiles,
            norm_gain_add_tiles,
            op_expansion,
            unnamed_reads,
        )
        .map_err(|e| format!("sources {} and {} are both embed rows", e.first, e.second))
    }

    /// ⭐ THE TABLE, READ — an untied model's embedding table, found on `tape` by its binding
    /// ([`Self::state`]'s). `None` for a tied model. Refused, naming what is missing, where an
    /// untied model's tape does not state exactly one, or an op of the tape reads it.
    pub fn of<E: EmbedState>(
        tape: &LoweredDecode<E>,
        tie: EmbedTie,
    ) -> Result<Option<Self>, String> {
        let EmbedTie::Untied { embed } = tie else {
            return Ok(None);
        };
        let mut at = (tape.bindings().iter().enumerate())
            .filter(|(_, b)| binds(b, embed))
            .map(|(i, _)| i);
        match (at.next(), at.next()) {
            (Some(source), None) => {
                if let Some(op) = (tape.input.ops.iter())
                    .position(|od| od.inputs.contains(&InputRef::Ext(source)))
                {
                    return Err(format!(
                        "op {op} reads source {source}, the embedding's weight — a forward that \
                         reads its embedding table is tied"
                    ));
                }
                let shape = tape.input.sources[source];
                Ok(Some(Self {
                    source,
                    hidden: shape.rows.len(),
                    vocab: shape.cols.len(),
                }))
            }
            (None, _) => Err(
                "the tape states no embedding table — an untied model's is stated by \
                 `EmbedTable::state`"
                    .to_string(),
            ),
            (Some(i), Some(j)) => Err(format!(
                "sources {i} and {j} are both bound to the embedding's weight"
            )),
        }
    }

    /// The table's tape source index.
    pub const fn source(&self) -> usize {
        self.source
    }

    /// The table's tensor in the graph lowered from its tape.
    pub fn tensor(&self) -> TensorId {
        TensorId::from_index(self.source)
    }

    /// The table as the kernel weight it is staged as: its tensor id and the `[k = hidden, n =
    /// vocab]` its checkpoint holds, as a vocabulary projection's weight is stated.
    pub const fn kernel(&self) -> (u32, (u32, u32)) {
        (self.source as u32, (self.hidden, self.vocab))
    }
}

/// ⭐ THE SOURCES OF `tape` STAGED AS KERNEL WEIGHTS — each `MatmulTile`'s weight operand, and
/// an untied model's embedding table: the sources whose checkpoint bytes are a `[k, n]` kernel's
/// `[n, k]` disk order.
pub fn kernel_operands<E: EmbedState>(
    tape: &LoweredDecode<E>,
    tie: EmbedTie,
) -> Result<std::collections::HashSet<usize>, String> {
    let mut kernels: std::collections::HashSet<usize> = (tape.input.ops.iter())
        .filter(|od| matches!(od.op, SubOp::MatmulTile { .. }))
        .filter_map(|od| match od.inputs.get(1) {
            Some(InputRef::Ext(e)) => Some(*e),
            _ => None,
        })
        .collect();
    kernels.extend(EmbedTable::of(tape, tie)?.map(|t| t.source));
    Ok(kernels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scratchy_subtile::lower::{
        InputRef::{Ext, Op},
        LoweringInput, OpDesc,
    };

    const HIDDEN: u32 = 128;
    const VOCAB: u32 = 1000;
    const HEAD: u32 = 7;
    const EMBED: u32 = 3;

    /// A forward's tail as the bridge states it: the embedded row, a vocabulary projection of it
    /// against source 1 and a logit scale — its weight bound to `head`.
    fn tape(head: u32) -> LoweredDecode {
        let input = LoweringInput {
            dims: Default::default(),
            sources: vec![SourceShape::lit(1, HIDDEN), SourceShape::lit(HIDDEN, VOCAB)],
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
            vec![
                SourceBinding::EmbeddedHidden,
                SourceBinding::Weight {
                    id: head,
                    index: None,
                },
            ],
            vec![None; 2],
            Default::default(),
            vec![None; 2],
            Vec::new(),
        )
        .expect("one embed row")
    }

    /// ⭐ AN UNTIED MODEL'S TABLE IS ONE MORE SOURCE, OF ITS PROJECTION'S SHAPE — stated after
    /// every source the bridge states, under the embedding's weight, read back at that index, and
    /// a kernel weight beside the projection's own.
    #[test]
    fn an_untied_models_table_is_stated_at_its_projections_shape() {
        let tie = EmbedTie::Untied { embed: EMBED };
        let stated = EmbedTable::state(tape(HEAD), tie).expect("the table, stated");
        assert_eq!(stated.input.sources.len(), 3);
        assert_eq!(stated.input.sources[2], SourceShape::lit(HIDDEN, VOCAB));
        assert_eq!(
            stated.bindings()[2],
            SourceBinding::Weight {
                id: EMBED,
                index: None
            }
        );
        let table = EmbedTable::of(&stated, tie)
            .expect("one table")
            .expect("an untied model's");
        assert_eq!(table.source(), 2);
        assert_eq!(table.kernel(), (2, (HIDDEN, VOCAB)));
        assert_eq!(
            kernel_operands(&stated, tie).expect("the kernels"),
            [1, 2].into_iter().collect()
        );
    }

    /// A tied model's tape is the bridge's own: its projection's weight is the table, and the
    /// projection's matmul the one fact that makes it a kernel.
    #[test]
    fn a_tied_models_tape_states_no_table_of_its_own() {
        let stated = EmbedTable::state(tape(EMBED), EmbedTie::Tied).expect("the tape, as it is");
        assert_eq!(stated.input.sources.len(), 2);
        assert_eq!(EmbedTable::of(&stated, EmbedTie::Tied), Ok(None));
        assert_eq!(
            kernel_operands(&stated, EmbedTie::Tied).expect("the kernels"),
            [1].into_iter().collect()
        );
    }

    /// The refusals: an untied model whose tape was never stated, one stated twice, and one
    /// whose forward already reads the embedding's weight — stated again, or read as it is.
    #[test]
    fn an_untied_models_table_is_stated_exactly_once() {
        let tie = EmbedTie::Untied { embed: EMBED };
        let missing = EmbedTable::of(&tape(HEAD), tie).expect_err("no table stated");
        assert!(missing.contains("states no embedding table"), "{missing}");
        let once = EmbedTable::state(tape(HEAD), tie).expect("the table, stated");
        let twice = EmbedTable::state(once, tie).expect_err("stated twice");
        assert!(twice.contains("already"), "{twice}");
        let bound = EmbedTable::state(tape(EMBED), tie).expect_err("the forward binds it");
        assert!(bound.contains("is tied"), "{bound}");
        let read = EmbedTable::of(&tape(EMBED), tie).expect_err("the forward reads it");
        assert!(read.contains("op 0 reads source 1"), "{read}");
    }
}
