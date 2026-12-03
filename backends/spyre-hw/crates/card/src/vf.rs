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
//!   PF's `FlexAllocator` ignores it; THIS role's [`VfPool`] pools by it, one region per
//!   segment, region id = the firmware's own allocation index.
//! - **B9** — the plan is the one enumeration ([`crate::plan`]): [`open_regions`] sizes the
//!   regions from its entries, prepare allocates from the same sequence, so the pool can
//!   never disagree with the open about what a segment holds.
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
    Segment, VfBackend, VfCanvas, VfCanvasBatch, VfCard, VfH2dPin, VfRegions, VfAllocation,
    WindowLen, compute_pair,
};
use flex_rs::step::StepQueue;
use flex_rs::stream::{
    DeviceId, RuntimeStream, RuntimeStreamError, RuntimeStreamMode, RuntimeStreamPriority,
    SchedulerHandle, Vf,
};
use scratchy_target_spyre::bundle_code::BundleCode;

use crate::plan::{AllocSlot, DevicePlan, VA_SEGMENTS};
use crate::runtime::{
    AllocError, BatchedCb, BatchedCompute, ByteOffset, ByteSize, CardStream, CardSurface,
    Chunk0, DevAddr, HwError, ReadSignal, VfRegionRefusal, d2h_on_stream, fill_on_stream,
    h2d_on_stream, premapped_pairing,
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

/// One segment's region as the pool holds it: the firmware's allocation index (the region id
/// every chunk of the segment carries) and the cursor, in flits.
#[derive(Clone, Copy)]
struct SegmentPool {
    index: u8,
    len_flits: u64,
    cursor_flits: u64,
}

/// ⭐ B8's POOL — one region per VA segment, bumped by [`cover_flits`] per allocation. The
/// region id of every chunk this pool mints is the firmware's own allocation index, so
/// flex-rs's `VfRegions` (the region table `compute_pair` resolves against) finds it by the
/// chunk's region id alone — the table is the law, the pool never restates a placement.
/// Built ONLY by [`open_regions`], from the same plan prepare walks (B9), so the cursor's
/// walk and the region's size are the same walk.
pub struct VfPool {
    table: Mutex<[Option<SegmentPool>; VA_SEGMENTS]>,
}

impl VfPool {
    fn empty() -> Self {
        Self {
            table: Mutex::new([None; VA_SEGMENTS]),
        }
    }

    /// The alloc door's body — [`CardSurface::alloc`]'s VF arm. `kind` is ignored BY LAW: a
    /// region's kind is its segment's (the vendor's addressing law), so there is no second
    /// placement fact to read.
    fn alloc(&self, slot: AllocSlot, nbytes: ByteSize) -> Result<DevAddr, HwError> {
        let seg = slot.segment().ok_or(HwError::Alloc(AllocError::VfRegion(
            VfRegionRefusal::Slotless,
        )))?;
        let flits = cover_flits(nbytes.0);
        let mut table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        let pool = table
            .get_mut(seg)
            .and_then(|e| e.as_mut())
            .ok_or(HwError::Alloc(AllocError::VfRegion(
                VfRegionRefusal::NoRegion { segment: seg },
            )))?;
        let end = pool.cursor_flits + flits;
        if end > pool.len_flits {
            return Err(HwError::Alloc(AllocError::VfRegion(
                VfRegionRefusal::Exhausted {
                    segment: seg,
                    cursor: Flits(pool.cursor_flits).to_bytes(),
                    asked: Flits(flits).to_bytes(),
                    len: Flits(pool.len_flits).to_bytes(),
                },
            )));
        }
        // The chunk names (region id, offset, size) over the segment's region — the exact
        // descriptor shape every `DevAddr` already is, so the executor's windows, shifts and
        // fills run over VF chunks unmodified.
        let chunk = Chunk0 {
            region: RegionId(u64::from(pool.index)),
            offset: ByteOffset(Flits(pool.cursor_flits).to_bytes()),
            size: ByteSize(Flits(flits).to_bytes()),
            domain: DomainId(0),
        };
        pool.cursor_flits = end;
        Ok(DevAddr::from_chunk(chunk))
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
//  The open — B9's one walk
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// ⭐ OPEN THE VF'S REGIONS FROM THE PLAN — B9's read: one region per VA segment the plan
/// names, sized by the SUM OF THE COVERS of that segment's entries ([`cover_flits`], the same
/// granularity the pool bumps by, so rounding can never exhaust a region), inserted into the
/// region table at its segment. The allocations are handed back in `owned` — the caller's
/// container — because the table borrows them: a `Box`'s address is stable, so the table's
/// references stay valid however the Vec grows. The firmware's own `allocate_region`
/// refusal is the quota door; no second number is checked here.
pub fn open_regions<'r>(
    card: &mut VfCard,
    plan: &DevicePlan,
    owned: &'r mut Vec<Box<VfAllocation>>,
) -> Result<(VfRegions<'r>, VfPool), HwError> {
    // ── Size: the cover of every entry, summed per segment. ──
    let mut flits = [0u64; VA_SEGMENTS];
    for entry in plan.entries() {
        let seg = entry.slot.segment().ok_or(HwError::Alloc(AllocError::VfRegion(
            VfRegionRefusal::Slotless,
        )))?;
        flits[seg] += cover_flits(entry.reserve);
    }
    // ── Open: one region per segment the plan names. Phase 1 owns the Vec mutably (the
    //    pushes); phase 2 reborrows it as shared for `'r` and builds the region table and
    //    the pool over stable `Box` references — the two phases are the borrow-shaped
    //    statement of "the table borrows what the caller owns". ──
    let mut metas = Vec::new();
    for seg in 0..VA_SEGMENTS {
        if flits[seg] == 0 {
            continue;
        }
        let len = WindowLen::from_flits(flits[seg]).ok_or(HwError::Alloc(AllocError::VfRegion(
            VfRegionRefusal::TooLarge {
                segment: seg,
                flits: flits[seg],
            },
        )))?;
        let region = card
            .allocate_region(len)
            .map_err(|e| HwError::Vf(Box::new(e)))?;
        metas.push((seg, region.index().get(), region.length().flits()));
        owned.push(Box::new(region));
    }
    let shared: &'r Vec<Box<VfAllocation>> = &*owned;
    let mut regions = VfRegions::new();
    let pool = VfPool::empty();
    {
        let mut table = pool.table.lock().unwrap_or_else(|e| e.into_inner());
        // `metas` and `owned` were pushed in lockstep — meta `i` names region `i`.
        for (i, &(seg, index, granted)) in metas.iter().enumerate() {
            table[seg] = Some(SegmentPool {
                index,
                len_flits: granted,
                cursor_flits: 0,
            });
            regions.insert(Segment::new(seg as u8), &shared[i]);
        }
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
        // PF's own teardown drains through.
        self.scheduler.backend().shutdown();
        self.launch.stream.drain_for_teardown().map_err(HwError::Stream)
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
