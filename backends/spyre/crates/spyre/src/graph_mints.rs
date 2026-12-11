// SPDX-License-Identifier: Apache-2.0
//! ⭐ WHAT SPYRE MINTED INTO A GRAPH — the sources no step of the forward states, and the verdicts
//! that name them: the routed blocks found in the graph with their kernels' buffers
//! ([`RoutedBlocks`]), and its latent attentions' rotation tables and permutation
//! ([`LatentRotary`]). One value a graph: its walk, its wiring, its layout and its numeric gate
//! all read it, so a minted source cannot be known to one and unknown to another.

use scratchy_subtile::subtile_ir::{RopeForm, SubtileIR};

use crate::latent_rotary::LatentRotary;
use crate::routed_block::RoutedBlocks;

/// A graph's mints. The default is a graph nothing was minted into: no routed block, no latent
/// attention.
#[derive(Clone, Debug, Default)]
pub struct GraphMints {
    /// The routed blocks found in the graph, their kernels' buffers minted.
    pub blocks: RoutedBlocks,
    /// The rotation of the graph's latent attentions — `None` for a graph with none.
    pub latent_rotary: Option<LatentRotary>,
}

impl GraphMints {
    /// Each minted source that is staged once at load, with the constant it holds: the entries
    /// `load_consts_of_ir` lists beside the graph's own.
    pub fn load_consts(&self) -> impl Iterator<Item = (u32, crate::wiring::LoadConst)> + '_ {
        self.blocks
            .load_consts()
            .iter()
            .copied()
            .chain(self.latent_rotary.iter().map(LatentRotary::partner_const))
    }
}

/// A graph and what was minted into it — one fact, since the mints are verdicts about this
/// graph's own nodes and sources: a lowering takes both or neither.
#[derive(Clone, Copy, Debug)]
pub struct FoldedGraph<'a, F: RopeForm> {
    pub ir: &'a SubtileIR<F>,
    pub mints: &'a GraphMints,
}
