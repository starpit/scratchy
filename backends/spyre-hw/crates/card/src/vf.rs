//! 4b — THE VF ROLE: one open VF serving scratchy's [`CardSurface`].
//!
//! The laws this module keeps are the design's (STEP4B-DESIGN), each consumed from its ONE
//! home, never restated here:
//!
//! - **B7** — the step image is ROWS ([`CardStream::submit_step_image`]'s trait law): the PF
//!   concatenates and rings one doorbell; THIS role's images are sealed per-record wire
//!   (`VfCanvas`), so it submits them as consecutive pipelined groups — the fence on the
//!   first, the landing on the last. The trait states the door; this module states only the
//!   VF's reading of it.
//! - **B8** — the alloc door carries the VA segment slot ([`crate::plan::AllocSlot`]): the
//!   PF's `FlexAllocator` ignores it; THIS role's [`VfPool`] places each plan entry by its
//!   slot and its cover into the segment's LADDER of regions ([`open_regions`]'s packing),
//!   region id = the firmware's own allocation index. Several regions share a VA segment
//!   (the KV segment's pool spans one per 2^27 flits); each compute op binds its tensors'
//!   region ids per op, so a segment's translation switches by the chunk it reads, never
//!   one assumed region.
//! - **B9** — the plan is the one enumeration ([`crate::plan`]): [`open_regions`] sizes the
//!   regions from its entries and hands the pool each entry's placement, prepare allocates
//!   from the same sequence, so the pool can never disagree with the open about what a
//!   region holds.
//!
//! What is deliberately NOT here: P2P. flex-rs states that law as a type
//! (`StreamRole::P2p = Unported` for the VF — the launch doors do not exist on its stream),
//! so this module's render door refuses a collective's send/wait BY NAME
//! ([`HwError::P2pUnported`]) rather than carrying an arm it cannot serve. And there is no
//! quota check: the firmware's own `allocate_region` refusal IS the quota door — a second
//! number restating it here would be a second law.
//!
//! ⛔ THE PIN RIDES THE STREAM IT WAS MINTED ON ([`VfPremapped`]): the PF's cross-stream
//! ordering law, consumed by construction — the guard holds the `&VfStream` its
//! [`CardSurface::pin_h2d`] was called with, so a pinned send cannot land on any other
//! stream's FIFO.

use std::ops::Range;
use std::sync::{Arc, Mutex};

use flex_rs::address::RegionId;
use flex_rs::compute::ComputeParams;
use flex_rs::control_block_wire::Flits;
use flex_rs::dma::{DmaDirection, DmaParams, DmaPipelineShape, DmaShaping, HostVirtualAddress, IovaAddress};
use flex_rs::memory_region::{DomainId, MemoryType};
use flex_rs::numa::CardCpus;
use flex_rs::scheduler::{COMPUTE_CB_BARRIER, RuntimeScheduler, SchedulerBackend};
use flex_rs::scheduler::vf::{
    AllocIndex, Segment, VfBackend, VfCanvas, VfCanvasBatch, VfCard, VfH2dPin, VfRegions,
    VfAllocation, WindowLen, compute_pair,
};
use flex_rs::step::StepQueue;
use flex_rs::stream::{
    DeviceId, RuntimeStream, RuntimeStreamError, RuntimeStreamMode, RuntimeStreamPriority,
    SchedulerHandle, Vf,
};
use scratchy_target_spyre::bundle_code::BundleCode;
use scratchy_target_spyre::bundle_code::collective::{PerRank, RecvWindow};

use crate::plan::{AllocSlot, DevicePlan};
use crate::runtime::{
    AllocError, AttachRefusal, BatchedCb, BatchedCompute, ByteOffset, ByteSize, CardStream,
    CardSurface, Chunk0, DevAddr, HwError, ReadSignal, VfRegionRefusal, d2h_on_stream,
    fill_on_stream, h2d_on_stream, premapped_pairing,
};
use crate::superdsc_exec::{RankSeat, SeatRefusal};

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The pool — B8's placement law
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// ⭐ THE VF'S PLACEMENT GRANULARITY — every chunk the pool cuts is a WHOLE number of flits,
/// the byte cover of the bytes asked. The device's every address and length field is
/// flit-granular (flex-rs's `Flits` law), so a chunk that straddled a flit boundary could not
/// be addressed at all; the cover is the VF's own alignment pad, paralleling the PF
/// allocator's. Stated ONCE, here, with TWO consumers that must agree — [`open_regions`]'s
/// sizing walk and [`VfPool`]'s bump — so a region can never be sized smaller than the sum of
/// the covers its allocations take.
fn cover_flits(bytes: u64) -> u64 {
    bytes.div_ceil(Flits::BYTES)
}

/// One region as the pool holds it: the firmware's allocation index (the region id every
/// chunk placed in it carries), its opened length, and the cursor, in flits.
#[derive(Clone, Copy)]
struct RegionPool {
    index: u8,
    len_flits: u64,
    cursor_flits: u64,
}

/// One plan entry's placement, as the open handed it to the pool: the slot and cover the
/// entry stated (the key the pool matches a walk's alloc by — two entries at one slot
/// with DIFFERENT covers are different placements), and the regions the open's packing
/// assigned that key's occurrences to, in walk order. Occurrences of one key are
/// interchangeable: each pops one region and bumps it by its own cover, so the order the
/// parallel prepares arrive in cannot overfill a region — every region's bumped total is
/// the packing's own sum, whatever order the pops land in.
struct Placement {
    slot: AllocSlot,
    cover: u64,
    regions: std::collections::VecDeque<usize>,
}

/// The pool's whole state, under one lock: the regions (by the open's ordinal) and the
/// placements. One lock because a placement's pop and its region's bump are one fact —
/// the entry's placing.
struct PoolState {
    regions: Vec<RegionPool>,
    placements: Vec<Placement>,
}

/// ⭐ B8's POOL — the segment ladders' runtime half. [`open_regions`] walks the plans
/// once: it packs each segment's entries whole into regions of at most 2^27 flits and
/// hands the pool one [`Placement`] per (slot, cover) the plans name. The alloc door
/// matches the walk's (slot, cover) exactly, pops the placement's next region, and bumps
/// that region's cursor — the region id of every chunk this pool mints is the firmware's
/// own allocation index, so flex-rs's `VfRegions` (the region table `compute_pair`
/// resolves against) finds it by the chunk's region id alone: the table is the law, the
/// pool never restates a placement. Built ONLY by [`open_regions`], from the same plans
/// prepare walks (B9), so a placement's regions and a region's size are the same walk;
/// whatever order the parallel prepares arrive in, every region's bumps sum to what its
/// packing assigned.
pub struct VfPool {
    state: Mutex<PoolState>,
}

impl VfPool {
    fn empty() -> Self {
        Self {
            state: Mutex::new(PoolState {
                regions: Vec::new(),
                placements: Vec::new(),
            }),
        }
    }

    /// The alloc door's body — [`CardSurface::alloc`]'s VF arm. `kind` is ignored BY LAW: a
    /// region's kind is its segment's (the vendor's addressing law), so there is no second
    /// placement fact to read.
    fn alloc(&self, slot: AllocSlot, nbytes: ByteSize) -> Result<DevAddr, HwError> {
        if slot.segment().is_none() {
            return Err(HwError::Alloc(AllocError::VfRegion(VfRegionRefusal::Slotless)));
        }
        let flits = cover_flits(nbytes.0);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let unassigned = || {
            HwError::Alloc(AllocError::VfRegion(VfRegionRefusal::Unassigned {
                slot,
                asked: nbytes.0,
            }))
        };
        let placement = state
            .placements
            .iter_mut()
            .find(|p| p.slot == slot && p.cover == flits)
            .ok_or_else(unassigned)?;
        let ordinal = placement.regions.pop_front().ok_or_else(unassigned)?;
        let region = &mut state.regions[ordinal];
        let end = region.cursor_flits + flits;
        if end > region.len_flits {
            return Err(HwError::Alloc(AllocError::VfRegion(
                VfRegionRefusal::Exhausted {
                    slot,
                    cursor: Flits(region.cursor_flits).to_bytes(),
                    asked: Flits(flits).to_bytes(),
                    len: Flits(region.len_flits).to_bytes(),
                },
            )));
        }
        // The chunk names (region id, offset, size) over the placement's region — the exact
        // descriptor shape every `DevAddr` already is, so the executor's windows, shifts and
        // fills run over VF chunks unmodified.
        let chunk = Chunk0 {
            region: RegionId(u64::from(region.index)),
            offset: ByteOffset(Flits(region.cursor_flits).to_bytes()),
            size: ByteSize(Flits(flits).to_bytes()),
            domain: DomainId(0),
        };
        region.cursor_flits = end;
        Ok(DevAddr::from_chunk(chunk))
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The open — B9's one walk
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// ⭐ OPEN THE VF'S REGIONS FROM THE PLANS — B9's read: the plans' entries, walked once,
/// grouped per VA segment (the slot's own statement, [`AllocSlot::segment`]) and packed
/// WHOLE into a LADDER of regions per segment — one region per run of entries whose
/// covers sum to at most the translation length law's 2^27 flits, in walk order. The
/// packing is stated ONCE, here, and handed to [`VfPool`] as the placements (each entry's
/// (slot, cover) → its region), so the runtime's bump CONSUMES the packing, never
/// re-derives it — whatever order the parallel prepares arrive in, every region's bumps
/// sum to what this walk assigned. The whole packing must fit the activation protocol's
/// index space: an allocation index must be [1..16] (`xlat_activate_message_sbf.hpp`),
/// sixteen live allocations per VF ([`AllocIndex::MAX`]) — a packing past it refuses by
/// name ([`VfRegionRefusal::TooManyRegions`]). The vendor's own VF shape is one region
/// per segment (the traced kernel's regions 0xa..0xf at segments 1..6, its program at
/// 7); the per-op `SetAllocationIndex` switching is what lets a segment's ladder hold
/// more than one, and what one region still cannot be is LONGER than the 2^27-flit
/// window law — the packing never splits an entry past it ([`VfRegionRefusal::TooLarge`]).
/// The plans are the whole budget's statement: ONE session's plan (a lone run,
/// `bundle_run`'s leg) or a LADDER's (the worker's every session, each its own plan,
/// walked here together). The allocations are handed back in `owned` — the caller's
/// container — because the table borrows them: a `Box`'s address is stable, so the
/// table's references stay valid however the Vec grows. The firmware's own
/// `allocate_region` refusal is the quota door; no second number is checked here.
pub fn open_regions<'r>(
    card: &mut VfCard,
    plans: &[DevicePlan],
    owned: &'r mut Vec<Box<VfAllocation>>,
) -> Result<(VfRegions<'r>, VfPool), HwError> {
    // ── Walk: every entry of every plan, grouped per VA segment in walk order. The
    //    BTreeMap keeps the segments in segment order, so the same plans always pack the
    //    same regions. Every entry's cover is at least one flit by the plan's own
    //    constructors (`staging_extent`'s `.max(128)`, the placeholder's 128 B, the banks'
    //    extents) — the packing states no zero law of its own. ──
    let mut segments: std::collections::BTreeMap<usize, Vec<(AllocSlot, u64)>> =
        std::collections::BTreeMap::new();
    for plan in plans {
        for entry in plan.entries() {
            let seg = entry
                .slot
                .segment()
                .ok_or(HwError::Alloc(AllocError::VfRegion(VfRegionRefusal::Slotless)))?;
            let cover = cover_flits(entry.reserve);
            if cover > WindowLen::MAX_FLITS {
                return Err(HwError::Alloc(AllocError::VfRegion(
                    VfRegionRefusal::TooLarge {
                        slot: entry.slot,
                        flits: cover,
                    },
                )));
            }
            segments.entry(seg).or_default().push((entry.slot, cover));
        }
    }
    // ── Pack: per segment, whole entries into regions of at most 2^27 flits, in walk
    //    order. `region_lens` is the packing (global ordinal → its segment and length);
    //    `placements` is its runtime half — each (slot, cover)'s occurrences, in walk
    //    order, as the queue of ordinals this walk put them in. An entry that would pass
    //    the window law closes the run so far as its own region and starts the next. ──
    let mut region_lens: Vec<(usize, u64)> = Vec::new();
    let mut placements: Vec<Placement> = Vec::new();
    for (&seg, entries) in segments.iter() {
        let mut cur_len = 0u64;
        for &(slot, cover) in entries {
            if cur_len + cover > WindowLen::MAX_FLITS {
                region_lens.push((seg, cur_len));
                cur_len = 0;
            }
            cur_len += cover;
            let ordinal = region_lens.len();
            match placements
                .iter_mut()
                .find(|p| p.slot == slot && p.cover == cover)
            {
                Some(p) => p.regions.push_back(ordinal),
                None => placements.push(Placement {
                    slot,
                    cover,
                    regions: [ordinal].into(),
                }),
            }
        }
        if cur_len > 0 {
            region_lens.push((seg, cur_len));
        }
    }
    // ── The cap: the activation protocol names indexes [1..16] — a packing past sixteen
    //    regions can never be translated, whatever the firmware would grant. ──
    if region_lens.len() > usize::from(AllocIndex::MAX) {
        return Err(HwError::Alloc(AllocError::VfRegion(
            VfRegionRefusal::TooManyRegions {
                regions: region_lens.len(),
            },
        )));
    }
    // ── Open: one Allocate per region, in ordinal order. Phase 1 owns the Vec mutably
    //    (the pushes); phase 2 reborrows it as shared for `'r` and builds the region
    //    table over stable `Box` references — the two phases are the borrow-shaped
    //    statement of "the table borrows what the caller owns". ──
    let mut metas = Vec::new();
    let mut granted_flits = 0u64;
    for &(seg, len_flits) in region_lens.iter() {
        // A packing run is at most the window law by the walk's own push (every cover
        // was refused past it, and a run closes the moment the next entry would pass) —
        // `from_flits` cannot refuse here, and no second law is stated for it.
        let len = WindowLen::from_flits(len_flits)
            .expect("a packing run is at most the translation length law");
        let region = card.allocate_region(len).map_err(|e| {
            // The refusal names its facts — which region of the packing, how big, how much
            // the firmware had granted before it — because the firmware's own answer (a
            // Retry status past the vendor's retry budget) names none of them.
            HwError::Vf(
                anyhow::Error::new(e)
                    .context(format!(
                        "opening region {} of {} (segment {seg}, {len_flits} flits; \
                         {granted_flits} flits granted before it)",
                        metas.len() + 1,
                        region_lens.len(),
                    ))
                    .into(),
            )
        })?;
        granted_flits += region.length().flits();
        metas.push((seg, region.index().get(), region.length().flits()));
        owned.push(Box::new(region));
    }
    let shared: &'r Vec<Box<VfAllocation>> = &*owned;
    let mut regions = VfRegions::new();
    let pool = VfPool::empty();
    {
        let mut state = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        // `metas` and `owned` were pushed in lockstep — meta `i` names region `i`.
        for (i, &(seg, index, granted)) in metas.iter().enumerate() {
            state.regions.insert(
                i,
                RegionPool {
                    index,
                    len_flits: granted,
                    cursor_flits: 0,
                },
            );
            regions.insert(Segment::new(seg as u8), &shared[i]);
        }
        state.placements = placements;
    }
    Ok((regions, pool))
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The stream — the CardStream the VF serves
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The VF's stream: the role's own `RuntimeStream` (over the `Vf` role's scheduler) plus the
/// region table its render door resolves against. Every submission body is the ONE free fn
/// both roles share (`h2d_on_stream` / `d2h_on_stream` / `fill_on_stream`, or the role's own
/// `launch_*` doors) — no law is restated per role.
pub struct VfStream<'a> {
    stream: Arc<RuntimeStream<'a, Vf>>,
    regions: &'a VfRegions<'a>,
}

impl Clone for VfStream<'_> {
    fn clone(&self) -> Self {
        Self {
            stream: Arc::clone(&self.stream),
            regions: self.regions,
        }
    }
}

impl<'a> CardStream<'a> for VfStream<'a> {
    type Rendered = Arc<VfCanvas>;

    fn synchronize(&self) -> Result<(), HwError> {
        self.stream.synchronize().map_err(HwError::Stream)
    }

    fn is_dead(&self) -> bool {
        // The stream is held, never looked up — a gone stream is not a state this type has,
        // so the PF's "gone is dead by definition" arm cannot arise here.
        self.stream.needs_shutdown()
    }

    fn h2d(&self, bytes: &[u8], addr: &DevAddr) -> Result<(), HwError> {
        h2d_on_stream(&self.stream, bytes, addr, DmaShaping::default(), None)
    }

    fn d2h(&self, bytes: &mut [u8], addr: &DevAddr) -> Result<(), HwError> {
        d2h_on_stream(&self.stream, bytes, addr, DmaShaping::default(), None)
    }

    fn fill_zero(&self, addr: &DevAddr) -> Result<(), HwError> {
        fill_on_stream(&self.stream, addr)
    }

    fn h2d_on_compute_signaled(
        &self,
        bytes: &[u8],
        addr: &DevAddr,
    ) -> Result<ReadSignal, HwError> {
        // The #32 (E) WAR bit — PF's `h2d_on_compute_signaled` states the law; this is the
        // same shaping through the one shared body.
        let signal = ReadSignal::new();
        h2d_on_stream(
            &self.stream,
            bytes,
            addr,
            DmaShaping {
                pipeline_shape: DmaPipelineShape::ComputePipeline,
                pipeline_barrier: true,
                ..Default::default()
            },
            Some(&signal),
        )?;
        Ok(signal)
    }

    fn d2h_on_compute_signaled(
        &self,
        bytes: &mut [u8],
        addr: &DevAddr,
    ) -> Result<ReadSignal, HwError> {
        let signal = ReadSignal::new();
        d2h_on_stream(
            &self.stream,
            bytes,
            addr,
            DmaShaping {
                pipeline_shape: DmaPipelineShape::ComputePipeline,
                ..Default::default()
            },
            Some(&signal),
        )?;
        Ok(signal)
    }

    fn submit_batch(
        &self,
        items: &[BatchedCb],
        pipeline_barrier: bool,
        land: Option<&ReadSignal>,
    ) -> Result<(), HwError> {
        // The PF's own split, consumed: an all-compute batch takes the params door (the
        // VF backend's `submit_compute_batch` renders it per submission); anything else is
        // rendered once and submitted as wires.
        if items.iter().all(|i| matches!(i, BatchedCb::Compute(_))) {
            let params: Vec<ComputeParams> = items
                .iter()
                .filter_map(|i| match i {
                    BatchedCb::Compute(l) => Some(l),
                    _ => None,
                })
                .map(BatchedCompute::params)
                .collect();
            return self
                .stream
                .launch_compute_batch(params, pipeline_barrier, land.map(ReadSignal::arm))
                .map_err(HwError::Stream);
        }
        let canvas = self.render_batch(items, 0)?;
        self.stream
            .launch_compute_wires(
                VfCanvasBatch { canvas },
                pipeline_barrier,
                land.map(ReadSignal::arm),
            )
            .map_err(HwError::Stream)
    }

    fn render_batch(
        &self,
        items: &[BatchedCb],
        // ⭐ `first_tag` IS MEANINGLESS ON THIS ROLE, by flex-rs's own law: the VF's feeder
        // leases each group's tags at submit, out of the slot partition — a render-time tag
        // would only be overwritten. The door carries the parameter because the trait is the
        // one statement over both roles; this arm ignores it by name, never by silence.
        _first_tag: u32,
    ) -> Result<Self::Rendered, HwError> {
        let mut pairs = Vec::with_capacity(items.len());
        for item in items {
            // The PF's compute law verbatim: `COMPUTE_CB_BARRIER` for a plain compute
            // (flex-rs's own constant), the barrier PF's `with_ctrl_barrier` adds for a
            // consumer.
            let pair = match item {
                BatchedCb::Compute(l) => {
                    compute_pair(self.regions, &l.params(), COMPUTE_CB_BARRIER)
                }
                BatchedCb::Consume(l) => compute_pair(self.regions, &l.params(), true),
                BatchedCb::Send(_) | BatchedCb::Wait { .. } => return Err(HwError::P2pUnported),
            }
            .map_err(HwError::Vf)?;
            pairs.push(pair);
        }
        let canvas = VfCanvas::new(pairs).map_err(|e| HwError::Vf(Box::new(e)))?;
        Ok(Arc::new(canvas))
    }

    fn submit_step_image<'r>(
        &self,
        rows: impl Iterator<Item = &'r Self::Rendered>,
        pipeline_barrier: bool,
        land: Option<&ReadSignal>,
    ) -> Result<(), HwError> {
        let rows: Vec<&Arc<VfCanvas>> = rows.collect();
        // The submit door's own empty-batch refusal, produced here because the VF's canvas
        // cannot be empty by construction (`VfCanvas::new` refuses it) — the same named value
        // `launch_compute_wires` returns for an empty batch, never a second law.
        if rows.is_empty() {
            return Err(HwError::Stream(RuntimeStreamError::EmptyBatch(
                "RuntimeOperationCompute(wires)",
            )));
        }
        let last = rows.len() - 1;
        // B7's VF reading: consecutive pipelined groups — the step-head fence on the FIRST
        // (where the PF's one merged submission carries it), the landing on the LAST (the
        // step completes when its final group retires), the groups between riding the ring's
        // FIFO. Each row is one sealed group, replayed by reference.
        for (i, row) in rows.into_iter().enumerate() {
            let cb = if i == last {
                land.map(ReadSignal::arm)
            } else {
                None
            };
            self.stream
                .launch_compute_wires(
                    VfCanvasBatch { canvas: row.clone() },
                    pipeline_barrier && i == 0,
                    cb,
                )
                .map_err(HwError::Stream)?;
        }
        Ok(())
    }
}

/// The [`crate::runtime::RenderedCanvas`] law for the VF's image — the canvas's own CB count.
impl crate::runtime::RenderedCanvas for Arc<VfCanvas> {
    fn num_cbs(&self) -> usize {
        // Explicitly through the canvas: a bare `self.num_cbs()` would resolve to THIS impl
        // (the `Arc`'s own trait method) and recurse.
        (**self).num_cbs()
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The premapped pin — the cross-stream ordering law
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The VF's pre-mapped H2D guard: the role's own pin (flex-rs's `VfH2dPin`, mapped through
/// the VF's container by `VfBackend::pin_h2d`) PLUS the stream it was minted on — the PF's
/// cross-stream ordering law consumed by construction: a pinned send rides the FIFO of the
/// stream named at [`CardSurface::pin_h2d`], because the guard holds that stream and
/// [`CardSurface::send_pinned_window`] submits through it.
pub struct VfPremapped<'p, 'a: 'p> {
    pin: VfH2dPin<'a, 'p>,
    stream: &'p VfStream<'a>,
}

impl VfPremapped<'_, '_> {
    /// Send byte range `range` of the pinned shadow into `window` — PF's
    /// `H2dPin::send_window` recipe over the VF's pin: the pairing refusal
    /// (`premapped_pairing`, the one shared check), the pin's own iova advanced by the
    /// range's start (`Iova::offset`, the typed arithmetic), and the explicit-size DMA from
    /// the minting stream.
    fn send_window(&self, window: &DevAddr, range: Range<usize>) -> Result<(), HwError> {
        let bytes = self.pin.bytes().get(range.clone()).ok_or(HwError::PremappedH2d(
            crate::runtime::PremappedH2dRefusal::RangeOutsideShadow {
                start: range.start as u64,
                end: range.end as u64,
                shadow: self.pin.bytes().len() as u64,
            },
        ))?;
        premapped_pairing(bytes, window).map_err(HwError::PremappedH2d)?;
        let params = DmaParams::with_explicit_size(
            HostVirtualAddress(bytes.as_ptr() as usize),
            ByteSize(bytes.len() as u64),
            DmaDirection::HostToDevice,
            Some(window.0.clone()),
            DmaShaping {
                // `IovaAddress` speaks `usize` (the DMA param's own type); the host is
                // LP64, so the iova's `u64` widens no narrower than it.
                iova: Some(IovaAddress(
                    self.pin.iova().offset(range.start as u64).get() as usize,
                )),
                ..Default::default()
            },
        )
        .expect("device_address is Some, constructed from an owned DevAddr");
        self.stream
            .stream
            .launch_h2d(params, None)
            .map_err(HwError::Stream)
    }
}

impl Drop for VfPremapped<'_, '_> {
    fn drop(&mut self) {
        // ⭐ THE PIN OUTLIVES ITS DMA, ON EVERY EXIT — PF's `H2dPin::drop` law, over this
        // role's own guard: synchronize the minting stream BEFORE the mapping unpins
        // (`VfH2dPin::drop` returns the range through the card's door). Best-effort by the
        // same necessity the PF's is.
        if let Err(e) = self.stream.synchronize() {
            tracing::debug!("VF pre-mapped H2D pin: sync before unpin refused: {e}");
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The runtime — the CardSurface the VF serves
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// ⭐ THE VF RUNTIME — one open VF as a scratchy card: the `Vf` role's scheduler (its feeder
/// thread rides the caller's `Scope`, ended by the backend's drop), the card's one launch
/// stream and step queue over it, and the pool its alloc door bumps. Opened by
/// [`VfRuntime::new`] over regions [`open_regions`] sized from the session's plan, so the
/// runtime serves THAT plan's session — the regions are the budget, a second session's
/// prepare refuses at the pool's own named door.
pub struct VfRuntime<'a> {
    launch: VfStream<'a>,
    steps: StepQueue<'a, Vf>,
    pool: VfPool,
    cpus: CardCpus,
    key: usize,
    scheduler: Arc<RuntimeScheduler<'a, VfBackend<'a>>>,
}

impl<'a> VfRuntime<'a> {
    /// The feeder's stop-and-drain — the ONE body behind both of this role's stop doors: the
    /// trait's `reset` (the mid-process leak probe) and `halt` (the serve span's teardown).
    /// Inherent because the trait is implemented once per world `T`, and a call through it
    /// could not name which world's impl it meant — this body names no world fact at all.
    fn stop_feeder(&self) -> Result<(), HwError> {
        self.scheduler.backend().shutdown();
        self.launch.stream.drain_for_teardown().map_err(HwError::Stream)
    }

    /// The runtime over `card` — the backend's feeder thread spawned into `scope` (the
    /// `VfBackend::new` contract: the thread rides the caller's scope, the runtime's drop
    /// ends it). The stream values are the PF's own ([`crate::runtime::Stream::create`]'s):
    /// Normal priority, STRICT_ORDERING, untracked.
    pub fn new<'scope>(
        card: &'a mut VfCard,
        regions: &'a VfRegions<'a>,
        pool: VfPool,
        cpus: CardCpus,
        scope: &'scope std::thread::Scope<'scope, '_>,
    ) -> Result<Self, HwError>
    where
        'a: 'scope,
    {
        let backend = VfBackend::new(card, regions, scope).map_err(HwError::Vf)?;
        // Read before the scheduler consumes the backend — the key is the feeder's own
        // identity, recorded under by the RB telemetry ring.
        let key = backend.telemetry_key();
        let scheduler = RuntimeScheduler::new(backend);
        let handle = scheduler.clone() as Arc<dyn SchedulerHandle<'a, Vf> + 'a>;
        let stream = RuntimeStream::new(
            handle,
            DeviceId(0),
            RuntimeStreamPriority::Normal,
            RuntimeStreamMode::StrictOrdering,
            false,
        );
        let steps = StepQueue::on(&stream);
        Ok(Self {
            launch: VfStream { stream, regions },
            steps,
            pool,
            cpus,
            key,
            scheduler,
        })
    }
}

impl<'a, T: ktir_superdsc::collective::Tp> CardSurface<'a, T> for VfRuntime<'a> {
    type H2dPin<'p> = VfPremapped<'p, 'a> where 'a: 'p;
    type Role = Vf;
    type Stream = VfStream<'a>;

    fn launches(&self) -> &VfStream<'a> {
        &self.launch
    }

    fn steps(&self) -> &StepQueue<'a, Vf> {
        &self.steps
    }

    fn cpus(&self) -> &CardCpus {
        &self.cpus
    }

    fn telemetry_key(&self) -> usize {
        self.key
    }

    fn reset(&self) -> Result<(), HwError> {
        // The VF's teardown door: the backend's own shutdown (the feeder's stop — bounded
        // drain, then force, the vendor's law), then the launch stream's teardown drain —
        // the door that surfaces a deferred device error exactly once, the same door the
        // PF's own teardown drains through. The body is [`Self::stop_feeder`]'s, the one
        // home both stop doors share.
        self.stop_feeder()
    }

    fn halt(&self) {
        // The serve span's join-law door: the feeder must be stopped BEFORE the span's scope
        // joins it, exactly as the PF's completion threads are. The stop is the SAME body as
        // `reset`'s — there is no separate mid-process probe door on this role — drained
        // with the error logged (the span's teardown is past the point a caller could act on
        // it, the PF's own `shutdown` void-return law).
        if let Err(e) = self.stop_feeder() {
            tracing::debug!("VF teardown drain refused: {e}");
        }
    }

    fn tensor_capacity(&self) -> Option<u64> {
        // The role states NO capacity number: the firmware answers Allocate with
        // Grant-or-Refused and reports no total, so there is nothing to budget a fraction
        // against — the census that reads `None` funds no optional residency, and the
        // quota door is the refusal itself (never a second number here, the module's own law).
        None
    }

    fn link_peers(
        &self,
        _peers: &PerRank<T, Self>,
        _window: RecvWindow<T>,
    ) -> Result<(), AttachRefusal<T>> {
        // The no-link fact, refused by name — `seat()`'s `Unlinked` law for the same fact.
        // Unreachable in practice: only a sharded bundle bakes a window, and a sharded world
        // was refused at this role's bring-up ("a VF is one card").
        Err(AttachRefusal::Xseg(
            "a VF has no peer link — a sharded world cannot serve on one".to_string(),
        ))
    }

    fn point_landing_slots<'c>(
        &self,
        _peers: &PerRank<T, Self>,
        _sess: &mut crate::sdsc_runner::SuperDscSession<'a, 'c, T, Self>,
    ) -> anyhow::Result<()> {
        // The role's world law: a VF serves a world of ONE, so there are no slots to point —
        // the same fact the PF body's own `!SHARDED` early-return states. A sharded world on
        // this role was refused at its bring-up; this door cannot see one.
        Ok(())
    }

    fn alloc(
        &self,
        slot: crate::plan::AllocSlot,
        nbytes: ByteSize,
        _kind: MemoryType,
    ) -> Result<DevAddr, HwError> {
        self.pool.alloc(slot, nbytes)
    }

    fn seat(
        &self,
        code: &BundleCode<'_, T>,
    ) -> Result<RankSeat<T>, SeatRefusal<T>> {
        // A VF has no peer link — the seat law over "no link" is `RankSeat::of`'s own: a
        // world-of-one bundle seats alone, a sharded one refuses by name (`Unlinked`).
        RankSeat::of(code, None)
    }

    fn create_stream(&self) -> Result<VfStream<'a>, HwError> {
        // The PF's `Stream::create` values, over this role's scheduler: a second stream of
        // the same card, registered with the same handle — the load stream a session's
        // one-time uploads ride, never the launch stream.
        let handle = self.scheduler.clone() as Arc<dyn SchedulerHandle<'a, Vf> + 'a>;
        Ok(VfStream {
            stream: RuntimeStream::new(
                handle,
                DeviceId(0),
                RuntimeStreamPriority::Normal,
                RuntimeStreamMode::StrictOrdering,
                false,
            ),
            regions: self.launch.regions,
        })
    }

    fn pin_h2d<'p>(
        &self,
        stream: &'p VfStream<'a>,
        src: &'p [u8],
    ) -> Result<Self::H2dPin<'p>, HwError>
    where
        'a: 'p,
    {
        let pin = self.scheduler.backend().pin_h2d(src).map_err(HwError::Vf)?;
        Ok(VfPremapped { pin, stream })
    }

    fn send_pinned_window<'p>(
        &self,
        pin: &Self::H2dPin<'p>,
        window: &DevAddr,
        range: Range<usize>,
    ) -> Result<(), HwError>
    where
        'a: 'p,
    {
        pin.send_window(window, range)
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The serve span — the worker's bring-up door
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The VF bring-up's PLAN-INDEPENDENT product: the opened card (boxed so the value can cross
/// a thread join) and its CPUs. Everything past this point — the regions, the runtime — is
/// plan-dependent and waits for the loader's ladder facts.
pub struct VfOpened {
    /// The opened VF, greeting done. Leaked at [`finish_on_serve_span`], where the regions
    /// that borrow it are built.
    pub card: Box<VfCard>,
    /// The card's NUMA node's CPUs — the world's shared-work pinning reads them at the join.
    pub cpus: CardCpus,
}

/// ⭐ OPEN THE FIRST VF THE HOST ENUMERATES — this role's whole plan-independent bring-up,
/// stated ONCE for both callers that need an open VF ([`run_vf`]'s lone run and the worker's
/// bring-up thread): the scan, the deployment's token, the card's CPUs, and the open. The
/// one-card law is `run`'s own, consumed for the VF's table: the first VF the host
/// enumerates is the card this role serves.
pub fn open_first_vf() -> anyhow::Result<VfOpened> {
    use anyhow::Context as _;
    let scan = flex_rs::scheduler::vf::scan_vfs().context("VF scan")?;
    let dev = scan
        .first()
        .ok_or_else(|| anyhow::anyhow!("no VF on this host — the scan enumerated none"))?;
    let token = flex_rs::scheduler::vf::config_vf_token().context("VF token")?;
    let bdf = dev.bdf();
    let cpus = flex_rs::numa::CardCpus::read(&bdf.to_string_lossy()).context("VF cpus")?;
    let card = flex_rs::scheduler::vf::VfCard::open(dev.group(), bdf, token).context("VF open")?;
    Ok(VfOpened {
        card: Box::new(card),
        cpus,
    })
}

/// ⭐ BUILD THE VF RUNTIME ON A SERVE SPAN — [`WorldCards::build_on_serve_span`]'s mirror for
/// this role: a dedicated hosting thread runs the `thread::scope`, the runtime is built nested
/// inside it (the feeder thread is spawned ON that scope, exactly as the PF's completion
/// threads are), the built runtime — whose data borrows only the LEAKED card and regions,
/// never the scope — returns over a channel, and the thread parks until the span handle drops.
/// The world law is THIS door's own, stated in the rank walk itself: a VF is one card, so the
/// first rank past rank 0 is refused by name, never re-checked downstream.
pub fn build_on_serve_span<T: ktir_superdsc::collective::Tp>(
    card: &'static mut VfCard,
    regions: &'static VfRegions<'static>,
    pool: VfPool,
    cpus: CardCpus,
) -> crate::runtime::SpanBuild<T, VfRuntime<'static>> {
    let (built_tx, built_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let host = std::thread::Builder::new()
        .name("serve-span".to_string())
        .spawn(move || {
            std::thread::scope(|span| {
                let built = (|| -> Result<PerRank<T, VfRuntime<'static>>, String> {
                    let rt =
                        VfRuntime::new(card, regions, pool, cpus, span).map_err(|e| e.to_string())?;
                    // ⭐ THE ONE-CARD WORLD LAW, AS THE RANK WALK'S OWN ERROR: rank 0 takes the
                    //    runtime; a rank past it — a build whose world wants more than one card —
                    //    is refused by name here, at the constructor, never downstream.
                    let mut only = Some(rt);
                    PerRank::try_from_fn(|r| {
                        only.take().ok_or_else(|| {
                            format!(
                                "a VF is one card — rank {} of this build's world has no card \
                                 to run on",
                                r.get()
                            )
                        })
                    })
                })();
                // The channel-drop law, the PF span's own: if the worker died before taking
                // this, the send fails and DROPS the runtime — its feeder sees its scheduler
                // references go and exits — and the park below returns at once, because the
                // release sender died with the span handle.
                let _ = built_tx.send(built);
                // Park for the serve span: the feeder runs until this scope closes, and it
                // closes only when the span handle is dropped (the `halt` in its Drop stops
                // the feeder first — the join law).
                let _ = release_rx.recv();
            })
        })
        .expect(
            "spawn the serve-span hosting thread — a refusal here is boot-time resource \
             exhaustion, not a load error to route around",
        );
    let built = built_rx.recv().expect(
        "the serve-span host returns the build result before it parks, or dies with \
             the worker — neither leaves the channel silently empty",
    );
    (
        crate::runtime::ServeSpan::parked(release_tx, host),
        built,
    )
}

/// ⭐ THE JOIN'S OTHER HALF — finish this role's bring-up from the ladder's device plans:
/// open the regions their entries sum to (B9's one walk, [`open_regions`]), leak the card,
/// the allocations and the region table for the process, and build the runtime on the serve
/// span over them ([`build_on_serve_span`]). The worker's role door calls this with the
/// plans its census funded; every law consumed here is the module's own — the one-card
/// world, the channel-drop, the caller-owned allocation container.
pub fn finish_on_serve_span<T: ktir_superdsc::collective::Tp>(
    opened: VfOpened,
    plans: &[DevicePlan],
) -> Result<crate::runtime::SpanBuild<T, VfRuntime<'static>>, String> {
    let VfOpened { card, cpus } = opened;
    // ⭐ OPENED ONCE, FOR THE PROCESS — the worker's own leak law, mirrored: the sessions land
    // in `Loaded`, which the worker holds for the life of the process, and the runtime borrows
    // the card and the regions — `&'static` is the borrow that outlives them all, given once
    // here, the same as the bundles the load leaks.
    let card: &'static mut VfCard = Box::leak(card);
    // The allocations outlive the region table that borrows them (`open_regions`'s
    // caller-owned contract) — leaked as the container, once, for the process.
    let owned: &'static mut Vec<Box<VfAllocation>> = Box::leak(Box::new(Vec::new()));
    let (regions, pool) = open_regions(card, plans, owned).map_err(|e| e.to_string())?;
    let regions: &'static VfRegions<'static> = Box::leak(Box::new(regions));
    Ok(build_on_serve_span(card, regions, pool, cpus))
}
