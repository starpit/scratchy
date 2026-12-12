//! ⭐ A LATENT ATTENTION'S SOURCES — what a multi-head latent attention's three steps read that
//! their tape does not name.
//!
//! The shared tape states a latent attention as `MlaRopeQ`, `MlaAppend { layer }` and
//! `MlaAttend { layer }`: a rotation's positions are the forward's and a layer's cache is its
//! layer's, so the ops carry neither rotary tables nor cache tensors as operands. This target
//! rotates by staged `cos`/`sin` tables and keeps each layer's cache as two paged pools, and every
//! pass of its lowering finds a tensor through a graph source. So the target states those sources
//! itself, once, on its own copy of the tape ([`LatentSources::state`]) under the bindings the
//! worker already stages (`Cos`/`Sin`, `PrefixK`/`PrefixV`), reads them back by those bindings
//! ([`LatentSources::of`]), and hands them to the lowering beside the graph ([`GraphFacts`]).
//!
//! The cache: a token's cached row is `[latent | rotated key]`, held once across the layer's two
//! pools — the K pool its rotated key (the attention's rope part), the V pool its latent — at one
//! kv head ([`scratchy_triton_splice::LatentLanes`]).

use scratchy_ir::model_facts::Mla;
use scratchy_subtile::extent::Extent;
use scratchy_subtile::handoff::{EmbedState, LoweredDecode, SourceBinding};
use scratchy_subtile::lower::OpDesc;
use scratchy_subtile::subtile_ir::{
    RopeForm, SourceShape, SubOp, SubtileIR, SubtileNode, TensorId, TensorShape, insert_sources,
};
use scratchy_triton_splice::{LatentLanes, LatentPools, RotaryTables};

/// ⭐ THE FACTS OF A GRAPH ITS NODES DO NOT STATE — the routed blocks found in it and their minted
/// buffers ([`crate::routed_block::RoutedBlocks`]), its latent attention's sources
/// ([`LatentGraph`]), and an untied model's embedding table
/// ([`crate::embed_table::EmbedTable`]). One value, since each is a verdict about this graph's own
/// nodes and sources: a lowering takes all of it or none.
#[derive(Clone, Debug, Default)]
pub struct GraphFacts {
    pub blocks: crate::routed_block::RoutedBlocks,
    pub latent: Option<LatentGraph>,
    pub table: Option<crate::embed_table::EmbedTable>,
}

/// ⭐ A LATENT ATTENTION'S TAPE SOURCES — its facts, the rotary tables its two rotations read and
/// each layer's pools, by tape source index (which is the graph's tensor id: a source keeps its
/// index through every lowering and every later source insert).
#[derive(Clone, Debug, PartialEq)]
pub struct LatentSources {
    latent: Mla,
    /// `MlaRopeQ`'s tables: `[tokens, heads · q_head]`, the identity outside each head's rope part.
    query: RotaryTables,
    /// `MlaAppend`'s tables: `[tokens, rope]`, the shared key's every lane rotated.
    key: RotaryTables,
    /// Each layer's pools, by layer.
    pools: Vec<LatentPools>,
}

/// The latent attention a tape's ops state.
struct Stated {
    latent: Mla,
    /// The rows its ops run at.
    rows: Extent,
    /// The layer of each cache write, in tape order.
    written: Vec<u32>,
    /// The layer of each attention, in tape order.
    read: Vec<u32>,
}

impl Stated {
    /// The latent attention `ops` state — `None` for a tape with no latent attention. Refused,
    /// naming the ops, where two ops state different attentions or rows: a model has one.
    fn of(ops: &[OpDesc]) -> Result<Option<Self>, String> {
        let mut found: Option<(usize, Mla, Extent)> = None;
        let (mut written, mut read) = (Vec::new(), Vec::new());
        for (i, &OpDesc { op, m, .. }) in ops.iter().enumerate() {
            let mla = match op {
                SubOp::MlaRopeQ { mla } => mla,
                SubOp::MlaAppend { mla, layer } => {
                    written.push(layer);
                    mla
                }
                SubOp::MlaAttend { mla, layer } => {
                    read.push(layer);
                    mla
                }
                _ => continue,
            };
            match found {
                None => found = Some((i, mla, m)),
                Some((first, a, rows)) if a != mla || rows != m => {
                    return Err(format!(
                        "ops {first} and {i} state two latent attentions ({a:?} over {rows:?} row(s), \
                     {mla:?} over {m:?}) — a model's latent attention is one"
                    ));
                }
                Some(_) => {}
            }
        }
        Ok(found.map(|(_, latent, rows)| Self {
            latent,
            rows,
            written,
            read,
        }))
    }

    /// The layers `0..n` its caches are, when its writes and its attentions each name exactly
    /// those: every layer writes its cache once and reads it once.
    fn layers(&self) -> Result<u32, String> {
        let n = self.written.len() as u32;
        let exact = |layers: &[u32]| {
            let mut sorted = layers.to_vec();
            sorted.sort_unstable();
            sorted.iter().copied().eq(0..n)
        };
        if n == 0 || !exact(&self.written) || !exact(&self.read) {
            return Err(format!(
                "its cache writes name layers {:?} and its attentions {:?} — each of layers \
                 0..n is written once and read once",
                self.written, self.read
            ));
        }
        Ok(n)
    }
}

impl LatentSources {
    /// ⭐ THE SOURCES, STATED — `tape` with its latent attention's tables and pools appended as
    /// sources under the bindings the worker stages: the query's `Cos`/`Sin`, the key's (where its
    /// width differs: at one width the two rotations are one), and each layer's
    /// `PrefixK`/`PrefixV` at `pool_slots` rows, in layer order. A tape with no latent attention
    /// is returned as it is. Refused where the tape already states one of those bindings: a
    /// standard attention beside a latent one would share its step's tables.
    pub fn state(
        tape: LoweredDecode,
        pool_slots: std::num::NonZeroU32,
    ) -> Result<LoweredDecode, String> {
        let Some(stated) = Stated::of(&tape.input.ops)? else {
            return Ok(tape);
        };
        let (mla, tokens, layers) = (stated.latent, stated.rows, stated.layers()?);
        if let Some(at) = tape.bindings().iter().position(|b| {
            matches!(
                b,
                SourceBinding::Cos { .. }
                    | SourceBinding::Sin { .. }
                    | SourceBinding::PrefixK { .. }
                    | SourceBinding::PrefixV { .. }
            )
        }) {
            return Err(format!(
                "source {at} is already a rotary table or a cache ({:?}) — a tape states a latent \
                 attention or a standard one",
                tape.bindings()[at]
            ));
        }
        let lanes = LatentLanes::of(mla)?;
        let mut bindings = tape.bindings().to_vec();
        let LoweredDecode {
            mut input,
            op_tiles,
            norm_gain_add_tiles,
            op_expansion,
            unnamed_reads,
            ..
        } = tape;
        let mut push = |rows: Extent, cols: u32, binding: SourceBinding| {
            input.sources.push(SourceShape {
                rows,
                cols: Extent::lit(cols),
            });
            bindings.push(binding);
        };
        let query = mla.heads().get() * lanes.query();
        let mut widths = vec![query];
        if lanes.key() != query {
            widths.push(lanes.key());
        }
        for cols in widths {
            push(tokens, cols, SourceBinding::Cos { local: false });
            push(tokens, cols, SourceBinding::Sin { local: false });
        }
        let slots = Extent::lit(pool_slots.get());
        for layer in 0..u64::from(layers) {
            push(slots, lanes.key(), SourceBinding::PrefixK { layer });
            push(slots, lanes.value(), SourceBinding::PrefixV { layer });
        }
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

    /// ⭐ THE SOURCES, READ — `tape`'s latent attention with its tables and pools found by their
    /// bindings ([`Self::state`]'s): the `Cos`/`Sin` pair at the query's width and the one at the
    /// key's, and each layer's `PrefixK`/`PrefixV`. `None` for a tape with no latent attention.
    /// Refused, naming what is missing, where the tape's sources are not those.
    pub fn of<E: EmbedState>(tape: &LoweredDecode<E>) -> Result<Option<Self>, String> {
        let Some(stated) = Stated::of(&tape.input.ops)? else {
            return Ok(None);
        };
        let (mla, layers) = (stated.latent, stated.layers()?);
        let lanes = LatentLanes::of(mla)?;
        let cols = |i: usize| tape.input.sources[i].cols.len();
        // The one source bound as `want` at `width` columns.
        let one = |what: &str, width: u32, want: &dyn Fn(&SourceBinding) -> bool| {
            let mut at = (tape.bindings().iter().enumerate())
                .filter(|(i, b)| want(b) && cols(*i) == width)
                .map(|(i, _)| i);
            match (at.next(), at.next()) {
                (Some(i), None) => Ok(TensorId::from_index(i)),
                (None, _) => Err(format!(
                    "the tape states no {what} of {width} column(s) — its latent attention's \
                     sources are stated by `LatentSources::state`"
                )),
                (Some(i), Some(j)) => Err(format!(
                    "sources {i} and {j} are both a {what} of {width} column(s)"
                )),
            }
        };
        let tables = |what: &str, width: u32| -> Result<RotaryTables, String> {
            Ok(RotaryTables {
                cos: one(&format!("{what} cos table"), width, &|b| {
                    matches!(b, SourceBinding::Cos { local: false })
                })?,
                sin: one(&format!("{what} sin table"), width, &|b| {
                    matches!(b, SourceBinding::Sin { local: false })
                })?,
            })
        };
        let pools = (0..u64::from(layers))
            .map(|layer| {
                Ok(LatentPools {
                    key: one(&format!("layer {layer} key pool"), lanes.key(), &|b| {
                        *b == SourceBinding::PrefixK { layer }
                    })?,
                    value: one(&format!("layer {layer} value pool"), lanes.value(), &|b| {
                        *b == SourceBinding::PrefixV { layer }
                    })?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Some(Self {
            latent: mla,
            query: tables("query", mla.heads().get() * lanes.query())?,
            key: tables("key", lanes.key())?,
            pools,
        }))
    }

    /// ⭐ THE ROTARY CLASS OF ONE OF ITS TABLES — what the worker fills the cos or sin source
    /// `table` by, at the model's rope base `theta_bits`: a window of each head
    /// ([`crate::wiring::RopeWindow`]), rotated a pair of adjacent lanes at a time
    /// ([`scratchy_triton_splice::LATENT_ROPE_UNIT`], the unit its rotations lower at). The
    /// query's window is a head's rope part, after its un-rotated lanes; the shared key is all
    /// window. Refused for a source that is neither table: a tape that states a latent attention
    /// states no other rotary source ([`Self::state`]).
    pub fn rotary_kind(
        &self,
        table: TensorId,
        theta_bits: u32,
    ) -> Result<crate::wiring::RotaryKind, String> {
        let mla = self.latent;
        let (head, first) = if [self.query.cos, self.query.sin].contains(&table) {
            (mla.q_head(), mla.nope().get())
        } else if [self.key.cos, self.key.sin].contains(&table) {
            (mla.rope().get(), 0)
        } else {
            return Err(format!(
                "source {} is a rotary table and not its latent attention's (the query's {:?}, \
                 the key's {:?})",
                table.index(),
                self.query,
                self.key
            ));
        };
        let unit = scratchy_triton_splice::LATENT_ROPE_UNIT.get();
        crate::wiring::RotUnit::of(unit)
            .and_then(|unit| crate::wiring::RopeWindow::of(head, first, mla.rope(), unit))
            .map(|window| crate::wiring::RotaryKind::Window { theta_bits, window })
            .ok_or_else(|| {
                format!(
                    "a head of {head} lane(s) whose {} rope lane(s) start at lane {first} has no \
                     rope window of {unit}-lane units",
                    mla.rope().get()
                )
            })
    }

    /// The latent attention.
    pub fn latent(&self) -> Mla {
        self.latent
    }

    /// `MlaRopeQ`'s tables.
    pub fn query_tables(&self) -> RotaryTables {
        self.query
    }

    /// `MlaAppend`'s tables.
    pub fn key_tables(&self) -> RotaryTables {
        self.key
    }

    /// Each layer's pools, by layer.
    pub fn pools(&self) -> &[LatentPools] {
        &self.pools
    }
}

/// ⭐ A GRAPH'S LATENT ATTENTION — its tape's sources ([`LatentSources`]) and the one source the
/// graph mints for it: the key-lane table its attention kernels read each head's key query
/// through ([`LatentLanes::picks`]), a load constant ([`Self::load_const`]).
#[derive(Clone, Debug, PartialEq)]
pub struct LatentGraph {
    sources: LatentSources,
    lanes: LatentLanes,
    key_lanes: TensorId,
}

impl LatentGraph {
    /// ⭐ THE KEY-LANE TABLE, MINTED — `ir` (the graph lowered from `sources`' tape) with the
    /// `[query lanes, key lanes]` table inserted as a source ([`insert_sources`]: every tape
    /// source keeps its id). Before the routed blocks' mint, which is the last.
    pub fn mint<F: RopeForm>(
        sources: LatentSources,
        ir: &mut SubtileIR<F>,
    ) -> Result<Self, String> {
        let lanes = LatentLanes::of(sources.latent)?;
        let key_lanes = insert_sources(ir, [TensorShape::lit(lanes.query(), lanes.key())])[0];
        Ok(Self {
            sources,
            lanes,
            key_lanes,
        })
    }

    /// The tape's sources.
    pub fn sources(&self) -> &LatentSources {
        &self.sources
    }

    /// The key-lane table's load constant: its tensor and its kind.
    pub fn load_const(&self) -> (u32, crate::wiring::LoadConst) {
        (
            self.key_lanes.index() as u32,
            crate::wiring::LoadConst::KeyLanes { lanes: self.lanes },
        )
    }

    /// `layer`'s pools — refused for a layer the tape states no cache of.
    fn pools_of(&self, layer: u32) -> Result<LatentPools, String> {
        self.sources
            .pools
            .get(layer as usize)
            .copied()
            .ok_or_else(|| {
                format!(
                    "layer {layer} has no latent cache — the tape states {} layer(s)",
                    self.sources.pools.len()
                )
            })
    }

    /// The pools `node`'s attention reads — an `MlaAttend`'s layer's; `None` for every other node.
    pub fn attention_pools<F: RopeForm>(
        &self,
        node: &SubtileNode<F>,
    ) -> Option<Result<LatentPools, String>> {
        match node.op {
            SubOp::MlaAttend { layer, .. } => Some(self.pools_of(layer)),
            _ => None,
        }
    }

    /// The pools `node` writes — an `MlaAppend`'s layer's; `None` for every other node.
    pub fn written_pools<F: RopeForm>(
        &self,
        node: &SubtileNode<F>,
    ) -> Option<Result<LatentPools, String>> {
        match node.op {
            SubOp::MlaAppend { layer, .. } => Some(self.pools_of(layer)),
            _ => None,
        }
    }

    /// ⭐ ONE OF THE LATENT ATTENTION'S THREE STEPS, LOWERED — `MlaRopeQ` as the rotary over the
    /// query's tables, `MlaAppend` as the rotary over the key's and the write of its layer's cache,
    /// `MlaAttend` as the attention over its layer's cache; `None` for every other node.
    pub(crate) fn lower<T: ktir_superdsc::collective::Tp, F: RopeForm>(
        &self,
        node: &SubtileNode<F>,
        ir: &SubtileIR<F>,
        active_cap: ktir_superdsc::ktir_node::ActiveCap,
        paged_rows: scratchy_triton_splice::PagedRows,
        query_rows: scratchy_triton_splice::GraphExtent,
    ) -> Option<Result<Vec<ktir_superdsc::emit::EmittedOp<T>>, String>> {
        use scratchy_triton_splice::{lower_latent_attn, lower_latent_rope, lower_latent_write};
        Some(match node.op {
            SubOp::MlaRopeQ { .. } => {
                lower_latent_rope(node, ir, self.sources.query, paged_rows).map(|e| vec![e])
            }
            SubOp::MlaAppend { layer, .. } => self.pools_of(layer).and_then(|pools| {
                Ok(vec![
                    lower_latent_rope(node, ir, self.sources.key, paged_rows)?,
                    lower_latent_write(node, ir, pools)?,
                ])
            }),
            SubOp::MlaAttend { layer, .. } => self.pools_of(layer).and_then(|pools| {
                lower_latent_attn(
                    node,
                    ir,
                    pools,
                    self.key_lanes,
                    active_cap,
                    query_rows,
                    paged_rows,
                )
            }),
            _ => return None,
        })
    }

    /// ⭐ A ROLLED BODY STEP'S POOLS, BY LAYER — `copies` is one body step in every layer its loop
    /// runs it as (the tape's `Compute::per_layer_out`, the body's own node first). Where the step
    /// names a latent cache (its writer or its attention), each of the body's two pools with that
    /// pool in every copy's layer: `(the body's pool, every iteration's)`, the key's then the
    /// value's — the per-layer table a standard attention's pools get from their operands
    /// (`ComputeInput::External::per_layer`), which a latent attention's ops do not have. Empty
    /// for every other step.
    pub(crate) fn per_layer_pools<F: RopeForm>(
        &self,
        ir: &SubtileIR<F>,
        copies: &[scratchy_subtile::subtile_ir::SubtileId],
    ) -> Result<Vec<(u32, Vec<u32>)>, String> {
        let mut by_layer: Vec<LatentPools> = Vec::with_capacity(copies.len());
        for copy in copies {
            let node = &ir.nodes[copy.index()];
            let Some(pools) = (self.written_pools(node)).or_else(|| self.attention_pools(node))
            else {
                return Ok(Vec::new());
            };
            by_layer.push(pools?);
        }
        let Some(body) = by_layer.first() else {
            return Ok(Vec::new());
        };
        let table = |pool: fn(&LatentPools) -> TensorId| {
            (
                pool(body).index() as u32,
                by_layer.iter().map(|p| pool(p).index() as u32).collect(),
            )
        };
        Ok(vec![table(|p| p.key), table(|p| p.value)])
    }

    /// Every layer's two pools, the key's then the value's, in layer order.
    pub fn pool_tids(&self) -> impl Iterator<Item = u32> + '_ {
        (self.sources.pools.iter()).flat_map(|p| [p.key.index() as u32, p.value.index() as u32])
    }

    /// The slots every layer's pools hold: the key pool's rows, which each pool of the cache
    /// shares ([`LatentSources::state`] states them all at one count).
    fn pool_slots<F: RopeForm>(&self, ir: &SubtileIR<F>) -> Result<u32, String> {
        let rows = |t: TensorId| ir.tensors[t.index()].rows.len();
        let slots = (self.sources.pools.first()).map_or(0, |p| rows(p.key));
        match self
            .pool_tids()
            .find(|&t| rows(TensorId::from_index(t as usize)) != slots)
        {
            None => Ok(slots),
            Some(t) => Err(format!(
                "latent pool t{t} holds {} slot(s) and the first layer's key pool {slots} — one \
                 block table serves every layer",
                rows(TensorId::from_index(t as usize))
            )),
        }
    }

    /// ⭐ THE PAGED STEP THE LATENT ATTENTION READS — one step for every layer, over the cache's
    /// one kv head ([`LatentLanes::step`], the geometry its kernels were built at), causal, at its
    /// class ([`scratchy_triton_splice::AttnStepKey::latent`]).
    pub fn step<F: RopeForm>(
        &self,
        ir: &SubtileIR<F>,
        active_cap: ktir_superdsc::ktir_node::ActiveCap,
        paged_rows: scratchy_triton_splice::PagedRows,
        query_rows: scratchy_triton_splice::GraphExtent,
    ) -> Result<crate::wiring::PagedStep, String> {
        crate::lower_subtile_tape_to_ktir::paged_step_over(
            self.pool_slots(ir)?,
            self.lanes.step(self.sources.latent.heads()),
            None,
            crate::wiring::AttnClass::of_index(
                scratchy_triton_splice::AttnStepKey::latent().class(),
            ),
            active_cap,
            paged_rows,
            query_rows,
        )
        .map_err(|e| format!("the latent attention: {e}"))
    }
}

impl GraphFacts {
    /// ⭐ A GRAPH'S FACTS, FOUND AND MINTED — for `ir`, the graph lowered from `forward` (`tape`'s
    /// ops): the latent attention's sources read off the tape and its key-lane table minted
    /// ([`LatentGraph::mint`]), then the routed blocks found and their buffers minted
    /// ([`crate::routed_block::RoutedBlocks::mint`]). In that order, and after every other source
    /// insert into `ir`: a routed block holds node ids, which a later insert moves. An untied
    /// model's embedding table (`tie`) is read off the tape, where the target stated it
    /// ([`crate::embed_table::EmbedTable::of`]).
    pub fn mint<E: EmbedState, F: RopeForm>(
        tape: &LoweredDecode<E>,
        forward: &scratchy_subtile::lower::LoweringInput,
        ir: &mut SubtileIR<F>,
        tie: crate::embed_table::EmbedTie,
    ) -> Result<Self, String> {
        let table = crate::embed_table::EmbedTable::of(tape, tie)?;
        let latent = match LatentSources::of(tape)? {
            Some(sources) => Some(LatentGraph::mint(sources, ir)?),
            None => None,
        };
        let mut blocks = crate::routed_block::RoutedBlocks::of(forward, ir)?;
        blocks.mint(ir)?;
        Ok(Self {
            blocks,
            latent,
            table,
        })
    }

    /// ⭐ THE KV POOLS — every attention's K and V cache tensors, each once, in layer order: a
    /// standard attention's are its operands, a latent one's its layer's
    /// ([`LatentGraph::pool_tids`]). What a card bake places in the KV segment and an emulator
    /// bake leaves to the emulator.
    pub fn kv_pool_tids<F: RopeForm>(&self, ir: &SubtileIR<F>) -> Vec<u32> {
        let mut pools: Vec<u32> = Vec::new();
        for n in &ir.nodes {
            if let SubOp::AttnDecode { layout: kv, .. } = &n.op {
                for t in [kv.cache_tensor(), kv.v_cache_tensor()] {
                    let tid = t.index() as u32;
                    if !pools.contains(&tid) {
                        pools.push(tid);
                    }
                }
            }
        }
        pools.extend(self.latent.iter().flat_map(|latent| latent.pool_tids()));
        pools
    }

    /// ⭐ EVERY KV POOL'S FORMAT, in [`Self::kv_pool_tids`]' order — a standard attention's off its
    /// cache's writer ([`scratchy_triton_splice::kv_pool_formats`]), a latent cache's the model's
    /// 16-bit values ([`scratchy_triton_splice::kv_pool_format`] at `MlaAppend`).
    pub fn kv_pool_formats<F: RopeForm>(
        &self,
        ir: &SubtileIR<F>,
    ) -> Result<Vec<(u32, scratchy_triton_splice::KvPoolFormat)>, String> {
        let mut formats = scratchy_triton_splice::kv_pool_formats(ir)?;
        if let Some(latent) = &self.latent {
            for writer in &ir.nodes {
                let Some(pools) = latent.written_pools(writer) else {
                    continue;
                };
                let (pools, format) = (pools?, scratchy_triton_splice::kv_pool_format(ir, writer)?);
                formats.extend([pools.key, pools.value].map(|t| (t.index() as u32, format)));
            }
        }
        Ok(formats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scratchy_subtile::lower::{
        InputRef::{Ext, Op},
        LoweringInput,
    };
    use scratchy_triton_splice::{AttnScale, HeadDim, LatentRank, QueryHeads, RotDim};
    use std::num::NonZeroU32;

    const HEADS: u32 = 4;
    const LATENT: u32 = 128;
    const NOPE: u32 = 192;
    const ROPE: u32 = 64;

    fn mla() -> Mla {
        Mla::new(
            QueryHeads::new(HEADS),
            LatentRank::new(LATENT),
            HeadDim::new(NOPE),
            RotDim::new(ROPE),
            HeadDim::new(256),
            AttnScale::new(0.0625),
        )
        .expect("a latent attention")
    }

    /// `layers` layers' latent attentions as the shared tape states them — three ops a layer over
    /// four sources that stand in for its projections — with the target's sources stated.
    fn tape_of(layers: u32) -> LoweredDecode {
        let shape = |cols| SourceShape::lit(1, cols);
        let (mut sources, mut ops) = (Vec::new(), Vec::new());
        for layer in 0..layers {
            let (s, o) = (4 * layer as usize, 3 * layer as usize);
            sources.extend([
                shape(HEADS * (NOPE + ROPE)), // the heads' query
                shape(HEADS * LATENT),        // the latent queries
                shape(LATENT),                // the latent
                shape(ROPE),                  // the shared key
            ]);
            ops.extend([
                OpDesc::literal(SubOp::MlaRopeQ { mla: mla() }, 1, vec![Ext(s)]),
                OpDesc::literal(
                    SubOp::MlaAppend { mla: mla(), layer },
                    1,
                    vec![Ext(s + 2), Ext(s + 3)],
                ),
                OpDesc::literal(
                    SubOp::MlaAttend { mla: mla(), layer },
                    1,
                    vec![Ext(s + 1), Op(o), Op(o + 1)],
                ),
            ]);
        }
        let input = LoweringInput {
            dims: Default::default(),
            sources,
            result: ops.len() - 1,
            ops,
            exported: None,
        };
        LatentSources::state(
            scratchy_subtile::fixtures::front_end_lowered(input),
            NonZeroU32::new(256).expect("256 != 0"),
        )
        .expect("the sources, stated")
    }

    /// ⭐ A ROLLED BODY'S LATENT POOLS ARE TABLED BY LAYER — the ops name a cache by layer and
    /// carry no pool operand, so the roll's per-layer tables hold the pools only because the
    /// target files them: each table lists, iteration by iteration, the pool of the layer that
    /// iteration runs, and between them the tables reach every layer's two pools.
    #[test]
    fn a_rolled_bodys_latent_pools_are_tabled_by_layer() {
        const LAYERS: u32 = 4;
        let tape = tape_of(LAYERS);
        let mut ir: SubtileIR = scratchy_subtile::subtile_ir::lower_region(
            &tape.input,
            NonZeroU32::new(8192).expect("8192 != 0"),
        );
        let facts = GraphFacts::mint(
            &tape,
            &tape.input,
            &mut ir,
            crate::embed_table::EmbedTie::Tied,
        )
        .expect("the graph's facts");
        let pools = facts
            .latent
            .as_ref()
            .expect("the tape states a latent attention")
            .sources()
            .pools()
            .to_vec();
        assert_eq!(pools.len(), LAYERS as usize);
        let rolled = crate::window_cuts::launch_tape(&ir).expect("the graph validates");
        let tables: std::collections::BTreeMap<u32, Vec<u32>> =
            crate::lower_subtile_tape_to_superdsc::per_layer_external_tids(&rolled, &ir, &facts)
                .expect("the roll's per-layer tables")
                .into_iter()
                .flatten()
                .collect();
        let mut reached = std::collections::BTreeSet::new();
        let halves: [fn(&LatentPools) -> TensorId; 2] = [|p| p.key, |p| p.value];
        for pool in halves {
            let of_layer: Vec<u32> = pools.iter().map(|p| pool(p).index() as u32).collect();
            for (first, body) in of_layer.iter().enumerate() {
                let Some(table) = tables.get(body) else {
                    continue;
                };
                assert!(table.len() > 1, "a table is a loop's: {table:?}");
                assert_eq!(
                    table[..],
                    of_layer[first..first + table.len()],
                    "iteration j of the body at layer {first} reads layer {first} + j's pool"
                );
                reached.extend(table.iter().copied());
            }
        }
        let every: std::collections::BTreeSet<u32> = facts
            .latent
            .iter()
            .flat_map(|latent| latent.pool_tids())
            .collect();
        assert_eq!(reached, every, "every layer's pools are a loop iteration's");
        // Without the latent attention's facts the tape's operands name no pool at all.
        let bare = crate::lower_subtile_tape_to_superdsc::per_layer_external_tids(
            &rolled,
            &ir,
            &GraphFacts::default(),
        )
        .expect("the operands' tables");
        assert!(
            bare.iter().flatten().all(|(t, _)| !every.contains(t)),
            "no operand names a latent pool"
        );
    }

    /// A latent attention's tables fill by a window of each head: the query's its rope part,
    /// after its un-rotated lanes, the key's every lane, both a pair of adjacent lanes at a time.
    #[test]
    fn a_latent_tables_rotary_class_is_its_window() {
        use crate::wiring::{RopeWindow, RotaryKind};
        let sources = LatentSources::of(&tape_of(1))
            .expect("the sources, read")
            .expect("the tape states a latent attention");
        let theta_bits = 1.0e6f32.to_bits();
        let window = |head, first| -> Result<RotaryKind, String> {
            Ok(RotaryKind::Window {
                theta_bits,
                window: RopeWindow::baked(head, first, ROPE, 2),
            })
        };
        let (query, key) = (sources.query_tables(), sources.key_tables());
        for table in [query.cos, query.sin] {
            assert_eq!(
                sources.rotary_kind(table, theta_bits),
                window(NOPE + ROPE, NOPE)
            );
        }
        for table in [key.cos, key.sin] {
            assert_eq!(sources.rotary_kind(table, theta_bits), window(ROPE, 0));
        }
        assert!(
            sources
                .rotary_kind(TensorId::from_index(0), theta_bits)
                .is_err(),
            "the heads' query is no rotary table"
        );
    }
}
