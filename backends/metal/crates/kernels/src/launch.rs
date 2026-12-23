// SPDX-License-Identifier: Apache-2.0
//! Metal's launch primitive: the one piece of this target written by hand. A generated shim
//! sets a kernel's pipeline, binds each buffer of its signature to an address and runs it over
//! a grid ([`Launcher`]); a generated state holds its buffers here ([`Buffer`], [`Sparse`],
//! [`Chunked`]), and the inferences of one model their regions ([`Regions`]).
//! Everything that says which kernel, which address and which grid is generated.

use std::marker::PhantomData;
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use block2::RcBlock;
use dispatch2::DispatchData;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::{class, msg_send, sel};
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer,
    MTL4CommandEncoder, MTL4CommandQueue, MTL4CommitFeedback, MTL4CommitOptions, MTL4Compiler,
    MTL4CompilerDescriptor, MTL4ComputeCommandEncoder, MTL4ComputePipelineDescriptor,
    MTL4FunctionDescriptor, MTL4LibraryFunctionDescriptor, MTL4UpdateSparseBufferMappingOperation,
    MTL4VisibilityOptions, MTLBuffer, MTLComputePipelineState, MTLCreateSystemDefaultDevice,
    MTLDevice, MTLHeap, MTLHeapDescriptor, MTLHeapType, MTLResourceOptions, MTLSharedEvent,
    MTLSize, MTLSparsePageSize, MTLSparseTextureMappingMode, MTLStages, MTLStorageMode,
};

/// What Metal refused: the call that returned nothing, or a step the device was handed and
/// did not run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Failure {
    Device,
    ArgumentTable,
    ResidencySet,
    Buffer,
    Heap,
    Compiler,
    Library,
    Pipeline,
    Queue,
    Allocator,
    Event,
    CommandBuffer,
    Encoder,
    Step,
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let made = match self {
            Self::Device => "no device",
            Self::ArgumentTable => "no argument table",
            Self::ResidencySet => "no residency set",
            Self::Buffer => "no buffer",
            Self::Heap => "no heap",
            Self::Compiler => "no compiler",
            Self::Library => "no library",
            Self::Pipeline => "no pipeline",
            Self::Queue => "no command queue",
            Self::Allocator => "no command allocator",
            Self::Event => "no shared event",
            Self::CommandBuffer => "no command buffer",
            Self::Encoder => "no compute encoder",
            Self::Step => "nothing of a step: the device failed it",
        };
        write!(f, "Metal made {made}")
    }
}

impl std::error::Error for Failure {}

/// A size in bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Bytes(u64);

impl Bytes {
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    pub const fn get(self) -> u64 {
        self.0
    }

    /// The larger of two sizes.
    pub const fn or_more(self, other: Self) -> Self {
        match self.0 < other.0 {
            true => other,
            false => self,
        }
    }
}

/// A count of layers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Layers(u64);

impl Layers {
    pub const fn new(layers: u64) -> Self {
        Self(layers)
    }
}

/// Which layer of a forward, from its first.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Layer(u64);

impl Layer {
    pub const fn new(layer: u64) -> Self {
        Self(layer)
    }
}

/// How far a step reaches into what is kept: every row before this one, of the rows a kind
/// holds for every sequence.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Reach(u64);

impl Reach {
    pub const fn new(rows: u64) -> Self {
        Self(rows)
    }
}

/// Where a kernel reads or writes: an address inside a buffer held here, wired for as long as
/// the buffer lives. Only a held buffer gives one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Address(u64);

/// What a launch runs over: its threadgroups, and the threads of each.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Grid {
    instances: [u64; 3],
    lanes: [u64; 3],
}

impl Grid {
    pub const fn new(instances: [u64; 3], lanes: [u64; 3]) -> Self {
        Self { instances, lanes }
    }

    /// Its threadgroups, an axis each.
    pub const fn instances(self) -> [u64; 3] {
        self.instances
    }

    /// The threads of each threadgroup, an axis each.
    pub const fn lanes(self) -> [u64; 3] {
        self.lanes
    }
}

/// The most buffers a kernel binds: the argument table's size.
const BINDS: usize = 31;

/// The smallest buffer Metal makes.
const SMALLEST: u64 = 16;

/// The pages a buffer placed as it is reached ([`Sparse`]) is placed in, and the size of one
/// tile of them: what is placed, and what a heap backs, is whole tiles.
const PAGE: MTLSparsePageSize = MTLSparsePageSize::Size64;
const TILE: u64 = 64 << 10;

fn object<T: ?Sized + objc2::Message>(it: &Retained<T>) -> *mut AnyObject {
    Retained::as_ptr(it) as *const AnyObject as *mut AnyObject
}

/// A residency set. Metal 4 tracks no resources, so every buffer a kernel reaches is in a
/// committed set its command buffer declares.
#[derive(Clone, Copy)]
struct Residency(NonNull<AnyObject>);

// SAFETY: a residency set is one Metal lets any thread send to; the thread that asks for its
// residency ([`Gpu::wire`]) is joined before the set is released ([`Gpu`]'s drop).
unsafe impl Send for Residency {}

impl Residency {
    fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, Failure> {
        // SAFETY: the selectors are those of `MTLDevice` and `MTLResidencySet`, each sent to an
        // object of that protocol with the argument types it declares; the descriptor is
        // autoreleased and the set is owned here until `drop` releases it.
        unsafe {
            let device = device as *const ProtocolObject<dyn MTLDevice> as *mut AnyObject;
            let responds: Bool = msg_send![
                device,
                respondsToSelector: sel!(newResidencySetWithDescriptor:error:)
            ];
            if !responds.as_bool() {
                return Err(Failure::ResidencySet);
            }
            let desc: *mut AnyObject = msg_send![class!(MTLResidencySetDescriptor), alloc];
            let desc: *mut AnyObject = msg_send![desc, init];
            let _: *mut AnyObject = msg_send![desc, autorelease];
            let mut error: *mut AnyObject = std::ptr::null_mut();
            let set: *mut AnyObject =
                msg_send![device, newResidencySetWithDescriptor: desc, error: &mut error];
            let set = NonNull::new(set).ok_or(Failure::ResidencySet)?;
            Ok(Self(set))
        }
    }

    /// Ask that what the set holds be wired, and wait until it is.
    fn request(self) {
        // SAFETY: `requestResidency` of `MTLResidencySet`, sent to the set.
        unsafe {
            let _: () = msg_send![self.0.as_ptr(), requestResidency];
        }
    }
}

/// What the device has said of the steps it was handed. It says how a step went on a thread of
/// its own, in no order against the event it signals as the step ends, and a step it failed
/// leaves what it wrote unwritten: a wait for a step is for the event and then for this.
#[derive(Default)]
struct Said {
    spoken: Mutex<Spoken>,
    arrived: Condvar,
}

/// Of the steps encoded in each of the two memories: the last one handed to the device and
/// the last one it has spoken of, and whether it failed any of them.
#[derive(Default)]
struct Spoken {
    handed: [u64; 2],
    steps: [u64; 2],
    failed: bool,
}

/// What the device says how a step went to.
type Handler = RcBlock<dyn Fn(NonNull<ProtocolObject<dyn MTL4CommitFeedback>>)>;

impl Said {
    fn spoken(&self) -> MutexGuard<'_, Spoken> {
        (self.spoken.lock()).unwrap_or_else(PoisonError::into_inner)
    }

    /// `step`, encoded in the memory `at`, is handed to the device.
    fn hand(&self, at: usize, step: Committed) {
        self.spoken().handed[at] = step.0;
    }

    /// The device speaks of the step last handed to it of the memory `at`, how it `went`: one
    /// step encoded there is the device's at a time.
    fn say(&self, at: usize, went: Result<(), Failure>) {
        let mut spoken = self.spoken();
        spoken.steps[at] = spoken.handed[at];
        spoken.failed |= went.is_err();
        self.arrived.notify_all();
    }

    /// Wait until the device has spoken of `step`. `Err`: it failed a step, this one or
    /// another.
    fn of(&self, step: Committed) -> Result<(), Failure> {
        // The steps are encoded in the two memories in turn, the first in the first.
        let at = ((step.0 + 1) % 2) as usize;
        let mut spoken = self.spoken();
        while spoken.steps[at] < step.0 {
            spoken = (self.arrived.wait(spoken)).unwrap_or_else(PoisonError::into_inner);
        }
        match spoken.failed {
            true => Err(Failure::Step),
            false => Ok(()),
        }
    }
}

/// The memory a step is encoded in, the command buffer it is encoded as, and what it is
/// committed with: the options, and the handler the device says how it went to. Each is made
/// once. The options hold the handler for one commit, so each step's adds it again.
struct Encoded {
    allocator: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    commands: Retained<ProtocolObject<dyn MTL4CommandBuffer>>,
    feedback: Retained<MTL4CommitOptions>,
    handler: Handler,
}

impl Encoded {
    /// The memory `at` of the two, whose steps the device speaks of to `said`.
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        at: usize,
        said: &Arc<Said>,
    ) -> Result<Self, Failure> {
        let said = Arc::clone(said);
        let handler = RcBlock::new(
            move |feedback: NonNull<ProtocolObject<dyn MTL4CommitFeedback>>| {
                // SAFETY: the feedback Metal hands its handler is alive for the call.
                let error = unsafe { feedback.as_ref() }.error();
                if let Some(error) = &error {
                    eprintln!("Metal failed a step: {error}");
                }
                said.say(at, error.map_or(Ok(()), |_| Err(Failure::Step)));
            },
        );
        Ok(Self {
            allocator: device.newCommandAllocator().ok_or(Failure::Allocator)?,
            commands: device.newCommandBuffer().ok_or(Failure::CommandBuffer)?,
            feedback: MTL4CommitOptions::new(),
            handler,
        })
    }
}

/// A step handed to the device, which may still be running it: the value the device's event
/// reaches as it finishes the step. Only [`Gpu::commit`] makes one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Committed(u64);

impl Committed {
    /// The step before any: the device has finished it.
    pub const NONE: Self = Self(0);
}

/// The device: what buffers are held on and pipelines are made by, the one argument table
/// every launch rebinds, and the residency sets every step declares.
pub struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    compiler: Retained<ProtocolObject<dyn MTL4Compiler>>,
    arguments: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    /// The set of the buffers the host and the kernels write ([`Buffer::hold`]): wired.
    residency: Residency,
    /// The set of the buffers a checkpoint's bytes are stored in ([`Buffer::stored`]), which
    /// nothing asks to be wired: a step declares it, so what it holds is in memory while the
    /// step runs, and it is the system's to page out between steps, as main's weights are.
    stored: Residency,
    /// The set of the buffers placed as they are reached ([`Sparse`]), apart from the
    /// others': what a growth places is wired as the growth commits this set, while the
    /// buffers held whole are wired on a thread of its own ([`Self::wire`]). A step declares
    /// both.
    reached: Residency,
    /// What a step is committed to, and the event the device signals as it finishes each.
    queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    /// The memory a step is encoded in and the command buffer it is encoded as, of two: a
    /// step takes the one the step before the last took, so one may be encoded while the
    /// device runs the one before it.
    encoded: [Encoded; 2],
    done: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    /// What the device has said of the steps committed.
    said: Arc<Said>,
    /// How many steps have been committed: the value `done` reaches at the last one's end.
    steps: u64,
    /// What a placement is queued on, apart from the steps: a step the device still runs
    /// names nothing a placement after it places. And the event the device signals as the
    /// placements queued so far are in place, with how many times it was asked to.
    placer: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    placed: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    placements: u64,
    /// The requests that the set's buffers be wired, each on a thread of its own while the
    /// load goes on ([`Self::wire`]): joined, and each ended, as the device drops.
    wiring: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // No step is the device's when what it reads and writes is released, however it went.
        let _ = self.finish(Committed(self.steps));
        let (set, reached) = (self.residency.0.as_ptr(), self.reached.0.as_ptr());
        let stored = self.stored.0.as_ptr();
        let asked = self
            .wiring
            .drain(..)
            .filter_map(|wiring| wiring.join().ok());
        // SAFETY: the sets are owned here, and no thread but this one reaches them now;
        // these are `MTLResidencySet`'s own selectors. Each `endResidency` balances a
        // request (a thread's of the one set, `system`'s of the other; the stored bytes' set
        // was asked for none), and `release` the `new` that made the set.
        unsafe {
            for () in asked {
                let _: () = msg_send![set, endResidency];
            }
            let _: () = msg_send![reached, endResidency];
            for set in [set, reached, stored] {
                let _: () = msg_send![set, removeAllAllocations];
                let _: () = msg_send![set, commit];
                let _: () = msg_send![set, release];
            }
        }
    }
}

// SAFETY: every object here is one Metal lets any thread use, one thread at a time. The ones
// that are not for several threads at once (the argument table, the allocator, the command
// buffer, the commit options, the residency set) are reached only through the `Gpu`, which is
// not `Sync`: moving it moves their one user. A handler is run by a thread of Metal's, and
// reaches only what the device has said, behind its mutex.
unsafe impl Send for Gpu {}

impl Gpu {
    /// The system's device.
    pub fn system() -> Result<Self, Failure> {
        let device = MTLCreateSystemDefaultDevice().ok_or(Failure::Device)?;
        let compiler = device
            .newCompilerWithDescriptor_error(&MTL4CompilerDescriptor::new())
            .map_err(|_| Failure::Compiler)?;
        let desc = MTL4ArgumentTableDescriptor::new();
        desc.setMaxBufferBindCount(BINDS);
        let arguments = device
            .newArgumentTableWithDescriptor_error(&desc)
            .map_err(|_| Failure::ArgumentTable)?;
        let residency = Residency::new(&device)?;
        let stored = Residency::new(&device)?;
        // Nothing is placed yet: the request wires what each growth commits from here on.
        let reached = Residency::new(&device)?;
        reached.request();
        let queue = device.newMTL4CommandQueue().ok_or(Failure::Queue)?;
        let said = Arc::new(Said::default());
        let encoded = [
            Encoded::new(&device, 0, &said)?,
            Encoded::new(&device, 1, &said)?,
        ];
        let done = device.newSharedEvent().ok_or(Failure::Event)?;
        let placer = device.newMTL4CommandQueue().ok_or(Failure::Queue)?;
        let placed = device.newSharedEvent().ok_or(Failure::Event)?;
        Ok(Self {
            device,
            compiler,
            arguments,
            residency,
            stored,
            reached,
            queue,
            encoded,
            done,
            said,
            steps: 0,
            placer,
            placed,
            placements: 0,
            wiring: Vec::new(),
        })
    }

    /// Whether this device is the chip `D`. Its architecture's name is
    /// `applegpu_g<generation><variant>`, and an Ultra's variant is `d`: the two facts a chip
    /// type is of.
    pub fn is<D: crate::Device>(&self) -> bool {
        let name = self.device.architecture().name().to_string();
        let Some(chip) = name.strip_prefix("applegpu_g") else {
            return false;
        };
        let generation = chip.trim_end_matches(|variant: char| !variant.is_ascii_digit());
        (generation.parse()).is_ok_and(|generation| D::is(generation, chip.ends_with('d')))
    }

    /// Commit every buffer held so far to the set a step declares it in, and bind every
    /// place of the argument table to `resident`, one of them: a kernel's signature may leave
    /// a place unbound, and an unbound one faults on some drivers.
    ///
    /// The buffers the host and the kernels write are wired, on a thread of its own while
    /// the load goes on: a step that starts before it is done waits on the device for what it
    /// declares, and no longer. A checkpoint's bytes are not, as main's are not: wiring
    /// gigabytes of them for as long as the process lives is what starves the system of
    /// memory under a large model.
    pub fn wire<Of>(&mut self, resident: &Buffer<Of>) {
        // SAFETY: `commit` of `MTLResidencySet`, sent to each set.
        unsafe {
            let _: () = msg_send![self.residency.0.as_ptr(), commit];
            let _: () = msg_send![self.stored.0.as_ptr(), commit];
        }
        let set = self.residency;
        let wiring = std::thread::Builder::new().name("resident".into());
        self.wiring.extend(wiring.spawn(move || set.request()));
        for index in 0..BINDS {
            // SAFETY: the address of a live buffer of a set a step declares, at a place of
            // the table.
            unsafe {
                self.arguments.setAddress_atIndex(resident.address, index);
            }
        }
    }

    /// The pipeline of the kernel `key` names, from what the build's table holds for it.
    pub fn built(&self, library: Library, key: &crate::Key) -> Result<Pipeline, Failure> {
        self.pipeline(library.0, key)
    }

    /// The pipeline of the kernel `key` names, from the metallib its bake compiled.
    pub fn pipeline(&self, metallib: &[u8], key: &crate::Key) -> Result<Pipeline, Failure> {
        let library = self
            .device
            .newLibraryWithData_error(&DispatchData::from_bytes(metallib))
            .map_err(|_| Failure::Library)?;
        let function = MTL4LibraryFunctionDescriptor::new();
        function.setName(Some(&NSString::from_str(key.symbol)));
        function.setLibrary(Some(&*library));
        let pipeline = MTL4ComputePipelineDescriptor::new();
        let function: &MTL4FunctionDescriptor = &function;
        pipeline.setComputeFunctionDescriptor(Some(function));
        self.compiler
            .newComputePipelineStateWithDescriptor_compilerTaskOptions_error(&pipeline, None)
            .map(Pipeline)
            .map_err(|_| Failure::Pipeline)
    }

    /// Hand the device one step, and do not wait for it: `launch` encodes its kernels, in
    /// order, and the device runs them after every step committed before. The buffers they
    /// reach are the ones wired ([`Self::wire`]).
    ///
    /// The step is encoded in the memory the step before the last was, so it waits for that
    /// one: no more than two steps are the device's at once. A step the device failed before
    /// this one fails it.
    pub fn commit(&mut self, launch: impl FnOnce(&mut Launcher<'_>)) -> Result<Committed, Failure> {
        self.declaring(&[self.residency, self.stored, self.reached], launch)
    }

    /// Hand the device one step that declares `sets`: every buffer its kernels reach is in
    /// one of them.
    fn declaring(
        &mut self,
        sets: &[Residency],
        launch: impl FnOnce(&mut Launcher<'_>),
    ) -> Result<Committed, Failure> {
        self.finish(Committed(self.steps.saturating_sub(1)))?;
        let at = (self.steps % 2) as usize;
        let Encoded {
            allocator,
            commands,
            feedback,
            handler,
        } = &self.encoded[at];
        allocator.reset();
        commands.beginCommandBufferWithAllocator(allocator);
        for set in sets {
            // SAFETY: `useResidencySet:` of `MTL4CommandBuffer`, sent to the command buffer
            // while it records, with a committed set.
            unsafe {
                let _: () = msg_send![object(commands), useResidencySet: set.0.as_ptr()];
            }
        }
        let Some(encoder) = commands.computeCommandEncoder() else {
            commands.endCommandBuffer();
            return Err(Failure::Encoder);
        };
        // The step is after the ones committed before it, and sees what they wrote: a step
        // reads the state the last one stepped, and what the last one returned.
        encoder.barrierAfterQueueStages_beforeStages_visibilityOptions(
            MTLStages::Dispatch,
            MTLStages::Dispatch,
            MTL4VisibilityOptions::Device,
        );
        launch(&mut Launcher {
            encoder: &encoder,
            arguments: &self.arguments,
        });
        encoder.endEncoding();
        commands.endCommandBuffer();
        self.steps += 1;
        self.said.hand(at, Committed(self.steps));
        let commands: &ProtocolObject<dyn MTL4CommandBuffer> = commands;
        let mut committed = [NonNull::from(commands)];
        // SAFETY: `handler` is a block of the handler's signature, which the options retain.
        // `committed` is one command buffer, ended, alive until the device is done: it is not
        // recorded again before the device has finished it (the wait above), and no other
        // step is committed with its options before the device has spoken of it.
        unsafe {
            feedback.addFeedbackHandler(RcBlock::as_ptr(handler));
            (self.queue).commit_count_options(NonNull::from(&mut committed[0]), 1, feedback);
        }
        self.queue
            .signalEvent_value(ProtocolObject::from_ref(&*self.done), self.steps);
        Ok(Committed(self.steps))
    }

    /// Wait until the device has finished `step` and said how it went. `Err`: it failed a
    /// step, this one or another, and what the steps wrote is not theirs.
    pub fn finish(&self, step: Committed) -> Result<(), Failure> {
        while !self.finished(step) && !self.done.waitUntilSignaledValue_timeoutMS(step.0, 60_000) {}
        self.said.of(step)
    }

    /// Whether the device has finished `step`, without waiting for it.
    pub fn finished(&self, step: Committed) -> bool {
        self.done.signaledValue() >= step.0
    }

    /// Whether the device has finished `step`, waiting for it no longer than the shortest
    /// wait its event has, a millisecond: what reads a step's answer as the device finishes
    /// it waits on the device's own word, and still looks up to hand it more.
    pub fn awaited(&self, step: Committed) -> bool {
        self.finished(step) || self.done.waitUntilSignaledValue_timeoutMS(step.0, 1)
    }

    /// Run one step: `launch` encodes its kernels, in order, and the device has finished them
    /// all when this returns.
    pub fn step(&mut self, launch: impl FnOnce(&mut Launcher<'_>)) -> Result<(), Failure> {
        let step = self.commit(launch)?;
        self.finish(step)
    }

    /// A heap of `tiles` tiles: what one growth of a kind's buffers is placed in. A growth
    /// whose rows the tiles placed before it all hold takes a heap of one tile it places
    /// nothing in: Metal makes no heap of none.
    pub fn placing(&self, tiles: Tiles) -> Result<Placing, Failure> {
        let desc = MTLHeapDescriptor::new();
        desc.setType(MTLHeapType::Placement);
        desc.setStorageMode(MTLStorageMode::Private);
        desc.setSize((tiles.0.max(1) * TILE) as usize);
        desc.setMaxCompatiblePlacementSparsePageSize(PAGE);
        let heap = (self.device.newHeapWithDescriptor(&desc)).ok_or(Failure::Heap)?;
        Ok(Placing { heap, taken: 0 })
    }

    /// Wait until every tile queued to be placed is in place, and wired; then have `zero`
    /// encode the rows among them that read zero until a kernel writes them, as one step,
    /// and wait for it. No step the device still runs names a row placed here, so this
    /// races none.
    pub fn place(&mut self, zero: impl FnOnce(&mut Launcher<'_>)) -> Result<(), Failure> {
        self.placements += 1;
        self.placer
            .signalEvent_value(ProtocolObject::from_ref(&*self.placed), self.placements);
        while !(self.placed).waitUntilSignaledValue_timeoutMS(self.placements, 60_000) {}
        // SAFETY: `commit` of `MTLResidencySet`, sent to the set: what was placed is wired
        // through the buffers the set holds.
        unsafe {
            let _: () = msg_send![self.reached.0.as_ptr(), commit];
        }
        // The step that zeroes them reaches no other buffer, and declares no other set: it
        // waits for no buffer held whole to be wired.
        let step = self.declaring(&[self.reached], zero)?;
        self.finish(step)
    }
}

/// A count of tiles.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Tiles(u64);

impl Tiles {
    pub const NONE: Self = Self(0);
}

impl std::ops::Add for Tiles {
    type Output = Self;

    fn add(self, more: Self) -> Self {
        Self(self.0 + more.0)
    }
}

/// One growth of a kind's buffers: the heap that backs it, and the tiles of it taken so far.
pub struct Placing {
    heap: Retained<ProtocolObject<dyn MTLHeap>>,
    taken: u64,
}

/// The rows one growth places, of the rows a kind holds for every sequence: from the last
/// row placed before it to the last it places. Only [`Mapped::grown`] makes one.
pub struct Growth(Range<u64>);

impl Growth {
    /// Whether it places no row: the rows a step reaches are placed already.
    pub fn places_none(&self) -> bool {
        self.0.is_empty()
    }
}

/// How far a kind's buffers are placed, in the rows it holds for every sequence, and the
/// heaps that back them: one a growth, held for as long as the buffers are.
pub struct Mapped {
    rows: u64,
    heaps: Vec<Retained<ProtocolObject<dyn MTLHeap>>>,
}

// SAFETY: a heap is one any thread may hold; nothing is sent to it once it backs a growth.
unsafe impl Send for Mapped {}

impl Mapped {
    /// Nothing placed. A growth at least doubles the rows placed, so there are no more of
    /// them than a count of rows has bits, and one: the heaps are held without growing.
    pub fn none() -> Self {
        Self {
            rows: 0,
            heaps: Vec::with_capacity(u64::BITS as usize + 1),
        }
    }

    /// The rows a growth places for a step that reaches `through`: none where they are
    /// placed already. Else from the last row placed, a whole number of `granule`s and at
    /// least as many rows again as are placed, so reaching `n` rows takes O(log n) growths;
    /// and no more than the `held` rows there are.
    pub fn grown(&self, through: Reach, granule: crate::Rows, held: crate::Rows) -> Growth {
        if through.0 <= self.rows {
            return Growth(self.rows..self.rows);
        }
        let to = (through.0.next_multiple_of(granule.get())).max(2 * self.rows);
        Growth(self.rows..to.min(held.get()))
    }

    /// The rows a growth places for a step that reaches `through`, and no more: none where
    /// they are placed already, and no more than the `held` rows there are.
    pub fn exactly(&self, through: Reach, held: crate::Rows) -> Growth {
        Growth(self.rows..through.0.min(held.get()).max(self.rows))
    }

    /// The growth `placing` backs is in place.
    pub fn took(&mut self, placing: Placing, growth: Growth) {
        self.heaps.push(placing.heap);
        self.rows = growth.0.end;
    }
}

/// How the device's compiler builds a kernel's library: plainly, or as one that reaches Metal
/// Performance Primitives (the matrix unit's), which the bake compiles at their own settings.
/// A kernel's declaration states the second (`build: crate::launch::Build::PRIMITIVES`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Build {
    primitives: bool,
}

impl Build {
    pub const PLAIN: Self = Self { primitives: false };
    pub const PRIMITIVES: Self = Self { primitives: true };

    /// Whether two builds are one, in a const.
    pub const fn same(self, other: Self) -> bool {
        self.primitives == other.primitives
    }
}

/// What the Metal compiler built from one key: the metallib that holds its kernel, as a
/// build's binary holds it. A launch that does not run has none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Library(&'static [u8]);

impl Library {
    /// What a launch that does not run has.
    pub const NONE: Self = Self(&[]);

    pub const fn new(metallib: &'static [u8]) -> Self {
        Self(metallib)
    }

    /// Whether it holds a kernel.
    pub const fn built(self) -> bool {
        !self.0.is_empty()
    }
}

/// A kernel compiled for one use. A step's launches of the same kernel share it.
#[derive(Clone)]
pub struct Pipeline(Retained<ProtocolObject<dyn MTLComputePipelineState>>);

/// A buffer the host and the kernels share, held for `Of`: what lies in it, and
/// where, are consts of the types that say they lie in `Of`'s buffer. It is laid out as its
/// fields are written, whatever `Of` is: a held kind is the same buffers under another weave.
#[repr(C)]
pub struct Buffer<Of> {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    address: u64,
    /// Where it starts in what Metal holds, and its size: all of that, or the part of it
    /// where a value of another buffer lies ([`Self::part`]).
    start: usize,
    size: usize,
    of: PhantomData<fn() -> Of>,
}

// SAFETY: a Metal buffer is one any thread may use, and its contents are shared memory read and
// written only through a borrow of the `Buffer`, which is not `Sync`: moving it moves the one
// place they are reached from.
unsafe impl<Of> Send for Buffer<Of> {}

impl<Of> Buffer<Of> {
    /// `Of`'s buffer on `gpu`, at the size `By` holds it at: wired.
    pub fn hold<By: crate::Holds<Of>>(gpu: &Gpu) -> Result<Self, Failure> {
        Self::sized(gpu, By::BYTES.0, gpu.residency)
    }

    /// `Of`'s buffer on `gpu`, at the size `By` holds it at, for a checkpoint's bytes: in
    /// memory while a step runs, and the system's to page out between steps.
    pub fn stored<By: crate::Holds<Of>>(gpu: &Gpu) -> Result<Self, Failure> {
        Self::sized(gpu, By::BYTES.0, gpu.stored)
    }

    fn sized(gpu: &Gpu, bytes: u64, set: Residency) -> Result<Self, Failure> {
        let buffer = gpu
            .device
            .newBufferWithLength_options(
                bytes.max(SMALLEST) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .ok_or(Failure::Buffer)?;
        // SAFETY: `addAllocation:` of `MTLResidencySet`, sent to the set with a live buffer.
        unsafe {
            let _: () = msg_send![set.0.as_ptr(), addAllocation: object(&buffer)];
        }
        let (address, size) = (buffer.gpuAddress(), buffer.length());
        Ok(Self {
            buffer,
            address,
            start: 0,
            size,
            of: PhantomData,
        })
    }

    /// Where the value `T` lies, as the buffer of `As`: the same bytes, held for the kernels
    /// that read them as `As`. What a kernel writes as `T`, one that binds `As`'s buffer
    /// reads where it was written: nothing is copied from one to the other.
    pub fn part<T: crate::Placed<In = Of>, As>(&self) -> Buffer<As> {
        Buffer {
            buffer: self.buffer.clone(),
            address: self.address + T::AT.0,
            start: self.start + T::AT.0 as usize,
            size: (T::ROWS.get() * T::COLS.get()) as usize * size_of::<T::Elem>(),
            of: PhantomData,
        }
    }

    /// Where the value `T` lies.
    pub fn of<T: crate::Placed<In = Of>>(&self) -> Address {
        Address(self.address + T::AT.0)
    }

    /// Where `layer`'s `T` lies.
    pub fn layer<T: crate::Layered<Of>>(&self, layer: Layer) -> Address {
        Address(self.address + T::AT.0 + layer.0 * T::STRIDE.0)
    }

    /// What the buffer holds, for the host to write: what is placed at load, and what the
    /// point of a step fixes.
    pub fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the buffer is `size` bytes from `start` of Metal's shared memory, inside
        // it (`sized`, `part`), and the host's through this borrow for as long as it lives.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.buffer.contents().as_ptr().cast::<u8>().add(self.start),
                self.size,
            )
        }
    }

    /// Have `fill` write the entries of `layer`'s `T` where they lie: what is computed or
    /// cast at load is written once, where the kernels read it.
    pub fn fill<T: crate::Layered<Of> + crate::Value>(
        &mut self,
        layer: Layer,
        fill: impl FnOnce(&mut [T::Elem]),
    ) where
        T::Elem: Plain,
    {
        const {
            assert!(
                T::AT.0.is_multiple_of(align_of::<T::Elem>() as u64)
                    && T::STRIDE.0.is_multiple_of(align_of::<T::Elem>() as u64),
                "a value lies where its element is aligned"
            )
        };
        let entries = (T::ROWS.get() * T::COLS.get()) as usize;
        let at = (T::AT.0 + layer.0 * T::STRIDE.0) as usize;
        let held = &mut self.bytes()[at..at + entries * size_of::<T::Elem>()];
        // SAFETY: `held` is `entries` of `T::Elem`, in page-aligned shared memory at a multiple
        // of the element's alignment (asserted above), this buffer's alone while it is
        // borrowed mutably, and every bit pattern is a `T::Elem` (`Plain`).
        fill(unsafe { std::slice::from_raw_parts_mut(held.as_mut_ptr().cast(), entries) });
    }

    /// What the buffer holds as entries of `E`, for the host to write a step's in place.
    pub fn entries<E: Plain>(&mut self) -> &mut [E] {
        let held = self.bytes();
        // SAFETY: a buffer's contents are page-aligned shared memory, this buffer's alone
        // while it is borrowed mutably, and every bit pattern is an `E` (`Plain`).
        unsafe {
            std::slice::from_raw_parts_mut(
                held.as_mut_ptr().cast::<E>(),
                held.len() / size_of::<E>(),
            )
        }
    }

    /// What the kernels left of the value `T`, read where it lies: nothing is copied.
    pub fn read<T: crate::Placed<In = Of>>(&self) -> &[T::Elem]
    where
        T::Elem: Plain,
    {
        const {
            assert!(
                T::AT.0.is_multiple_of(align_of::<T::Elem>() as u64),
                "a value lies where its element is aligned"
            )
        };
        let entries = (T::ROWS.get() * T::COLS.get()) as usize;
        let at = T::AT.0 as usize;
        // SAFETY: the buffer is `size` bytes from `start` of Metal's shared memory, inside
        // it (`sized`, `part`), live while this buffer is. The device writes a value only in
        // a step: it is the step's once the device has finished that one ([`Gpu::finish`]).
        let held = unsafe {
            std::slice::from_raw_parts(
                self.buffer.contents().as_ptr().cast::<u8>().add(self.start),
                self.size,
            )
        };
        let held = &held[at..at + entries * size_of::<T::Elem>()];
        // SAFETY: `held` is `entries` of `T::Elem`, in page-aligned memory at a multiple of the
        // element's alignment (asserted above), and every bit pattern is a `T::Elem` (`Plain`).
        unsafe { std::slice::from_raw_parts(held.as_ptr().cast(), entries) }
    }

    /// The buffer itself, for the host to write and read.
    pub fn shared(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.buffer
    }
}

/// What holds the values that lie in `Of`'s region, each at its place: a buffer the host
/// shares, or the region the inferences of a model share ([`Region`]). A kernel is bound a
/// value's address, whichever holds it.
pub trait Holding<Of> {
    /// Where the value `T` lies.
    fn of<T: crate::Placed<In = Of>>(&self) -> Address;
}

impl<Of> Holding<Of> for Buffer<Of> {
    fn of<T: crate::Placed<In = Of>>(&self) -> Address {
        Buffer::of::<T>(self)
    }
}

/// The two buffers the values of a step lie in: the region, which its kernels alone read
/// and write, and what the step returns, which the host reads. A value lies in the one its
/// type says (`Placed::In`).
pub struct Lain<'r, Held, Returned> {
    region: &'r Held,
    returned: &'r Buffer<Returned>,
}

impl<'r, Held, Returned> Lain<'r, Held, Returned> {
    pub fn new(region: &'r Held, returned: &'r Buffer<Returned>) -> Self {
        Self { region, returned }
    }

    /// What holds the region.
    pub fn region(&self) -> &'r Held {
        self.region
    }

    /// What the step returns.
    pub fn returned(&self) -> &'r Buffer<Returned> {
        self.returned
    }

    /// Where the value `T` lies: in the buffer of `T::In`.
    pub fn of<T: crate::Placed<In: Among<Self>>>(&self) -> Address {
        <T::In as Among<Self>>::of::<T>(self)
    }
}

/// The buffer of a step's two (`L`) that the values lying in `Self` are held in. A region
/// and what a step returns each say which is theirs.
pub trait Among<L>: Sized {
    /// Where the value `T` lies.
    fn of<T: crate::Placed<In = Self>>(of: &L) -> Address;
}

/// What says how large the largest region is among the inferences that share one buffer
/// of regions.
pub trait Widest {
    const REGION: Bytes;
}

/// The whole of the buffer the inferences `W` names share their regions in: its bytes, which
/// read zero until a kernel writes them, as a buffer held whole does.
pub struct Whole<W>(PhantomData<W>);

impl<W: Widest> crate::Reached for Whole<W> {
    const LAYERS: Layers = Layers(1);
    const ROWS: crate::Rows = crate::Rows::new(W::REGION.0);
    const ROW: Bytes = Bytes(1);
    const ZEROED: bool = true;
}

/// The regions of the inferences `W` names, in one buffer its kernels alone read and write:
/// each inference's values lie from its start, so what the widest of them takes is all that
/// is ever placed, and it is placed only as far as the inferences that have run reach. A
/// step's values are dead when the step ends, but what it returns, which lies in a buffer
/// of its own ([`Lain`]): so the steps of every inference, one after another on the
/// device, share this one.
pub struct Regions<W> {
    held: Sparse<Whole<W>>,
    mapped: Mapped,
}

impl<W: Widest> Regions<W> {
    /// The buffer on `gpu`, none of it placed.
    pub fn hold(gpu: &Gpu) -> Result<Self, Failure> {
        Ok(Self {
            held: Sparse::hold(gpu)?,
            mapped: Mapped::none(),
        })
    }

    /// The region of `I`, placed: what `I`'s region takes is in place, wired and, where a
    /// step first reaches it, zeroed when this returns. No step the device still runs names
    /// a byte placed here. An inference whose region is larger than the widest `W` names
    /// does not build.
    pub fn of<I: crate::Inference>(
        &mut self,
        gpu: &mut Gpu,
    ) -> Result<Region<'_, I::Region>, Failure> {
        const {
            assert!(
                <I as crate::Holds<I::Region>>::BYTES.0 <= W::REGION.0,
                "an inference's region is no larger than the widest of those it shares one with"
            )
        };
        let through = Reach(<I as crate::Holds<I::Region>>::BYTES.0);
        let growth = self.mapped.exactly(through, crate::Rows::new(W::REGION.0));
        if !growth.places_none() {
            let mut placing = gpu.placing(self.held.tiles(&growth))?;
            self.held.place(gpu, &mut placing, &growth);
            gpu.place(|on| self.held.zero(on, &growth))?;
            self.mapped.took(placing, growth);
        }
        Ok(Region {
            address: self.held.address,
            placed: PhantomData,
            of: PhantomData,
        })
    }
}

/// The region of one inference, in the buffer it shares with the others of its model, for
/// one step of it: placed as far as the inference's values lie.
pub struct Region<'r, Of> {
    address: u64,
    /// The buffer of regions is its alone while it lasts.
    placed: PhantomData<&'r mut ()>,
    of: PhantomData<fn() -> Of>,
}

impl<Of> Holding<Of> for Region<'_, Of> {
    fn of<T: crate::Placed<In = Of>>(&self) -> Address {
        Address(self.address + T::AT.0)
    }
}

/// An element whose every bit pattern is a value of it: what the host may write a buffer as.
/// The elements a kernel reads, and no other type.
pub trait Plain: plain::Sealed {}

mod plain {
    pub trait Sealed {}
}

impl plain::Sealed for u32 {}
impl plain::Sealed for i32 {}
impl plain::Sealed for u8 {}
impl plain::Sealed for i8 {}
impl plain::Sealed for f32 {}
impl plain::Sealed for half::f16 {}
impl plain::Sealed for half::bf16 {}
// No element has no bit pattern to be wrong.
impl plain::Sealed for crate::Unstated {}
impl<E: plain::Sealed> Plain for E {}

/// `Of`'s rows, which the kernels alone read and write: one buffer of every layer's, a
/// layer's rows after the last's, whose memory is placed as a step reaches its rows
/// ([`Mapped`]). Until then it takes none: a buffer held whole is wired whole. The host has
/// no door to it. It is laid out as its fields are written, whatever `Of` is, as a
/// [`Buffer`] is.
#[repr(C)]
pub struct Sparse<Of> {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    address: u64,
    of: PhantomData<fn() -> Of>,
}

// SAFETY: a Metal buffer is one any thread may use, and the host reaches no byte of this one.
unsafe impl<Of> Send for Sparse<Of> {}

impl<Of: crate::Reached> Sparse<Of> {
    /// The size of one layer: its rows', in whole tiles, so that a layer's rows are placed
    /// apart from the next layer's.
    const STRIDE: u64 = (Of::ROWS.get() * Of::ROW.0).next_multiple_of(TILE);

    /// Where the tiles that hold a layer's rows before `row` end, from the layer's first.
    /// The last of them may hold rows from `row` on too, which the growth that reaches
    /// them finds placed: and zeroed, where they read zero, as a growth zeroes whole tiles.
    const fn through(row: u64) -> u64 {
        (row * Of::ROW.0).next_multiple_of(TILE)
    }

    /// Every layer's rows on `gpu`, none of them placed.
    pub fn hold(gpu: &Gpu) -> Result<Self, Failure> {
        let bytes = (Of::LAYERS.0 * Self::STRIDE).max(TILE) as usize;
        let private = MTLResourceOptions::StorageModePrivate;
        // SAFETY: a new buffer of whole tiles, none placed: nothing reads it before a growth
        // places the rows read and is waited for ([`Gpu::place`]).
        let buffer = unsafe {
            (gpu.device).newBufferWithLength_options_placementSparsePageSize(bytes, private, PAGE)
        };
        let buffer = buffer.ok_or(Failure::Buffer)?;
        // SAFETY: `addAllocation:` of `MTLResidencySet`, sent to the set with a live buffer.
        unsafe {
            let _: () = msg_send![gpu.reached.0.as_ptr(), addAllocation: object(&buffer)];
        }
        let address = buffer.gpuAddress();
        Ok(Self {
            buffer,
            address,
            of: PhantomData,
        })
    }

    /// Where `layer`'s rows lie.
    pub fn layer(&self, layer: Layer) -> Address {
        Address(self.address + layer.0 * Self::STRIDE)
    }

    /// The tiles `growth` places, every layer's.
    pub fn tiles(&self, growth: &Growth) -> Tiles {
        let Range { start, end } = growth.0;
        Tiles(Of::LAYERS.0 * (Self::through(end) - Self::through(start)) / TILE)
    }

    /// Queue `growth`'s rows of every layer to be placed, in the next tiles of `into`.
    pub fn place(&self, gpu: &Gpu, into: &mut Placing, growth: &Growth) {
        let from = Self::through(growth.0.start);
        let tiles = (Self::through(growth.0.end) - from) / TILE;
        // Rows the last growth's last tile holds are placed.
        if tiles == 0 {
            return;
        }
        for layer in 0..Of::LAYERS.0 {
            let at = (layer * Self::STRIDE + from) / TILE;
            let op = MTL4UpdateSparseBufferMappingOperation {
                mode: MTLSparseTextureMappingMode::Map,
                bufferRange: NSRange::new(at as usize, tiles as usize),
                heapOffset: into.taken as usize,
            };
            // SAFETY: `op` maps whole tiles of this buffer, inside it and placed by no
            // growth before (a growth starts at the tile the last one ended at), from the
            // heap's next `tiles`: a heap is made of the tiles its growth places
            // ([`Gpu::placing`]).
            unsafe {
                (gpu.placer).updateBufferMappings_heap_operations_count(
                    &self.buffer,
                    Some(&into.heap),
                    NonNull::from(&op),
                    1,
                );
            }
            into.taken += tiles;
        }
    }

    /// Encode the zeroing of the tiles `growth` placed, where `Of`'s rows read zero until a
    /// kernel writes them.
    pub fn zero(&self, on: &mut Launcher<'_>, growth: &Growth) {
        let from = Self::through(growth.0.start);
        let bytes = Self::through(growth.0.end) - from;
        if !Of::ZEROED || bytes == 0 {
            return;
        }
        for layer in 0..Of::LAYERS.0 {
            let range = NSRange::new((layer * Self::STRIDE + from) as usize, bytes as usize);
            // SAFETY: the range is tiles of this buffer that are placed and wired
            // ([`Gpu::place`]), which no step names yet.
            unsafe {
                (on.encoder).fillBuffer_range_value(&self.buffer, range, 0);
            }
        }
    }
}

/// `Of`'s rows, which a kernel binds as the table of their chunks' addresses, a table a layer.
/// It is laid out as its fields are written, whatever `Of` is, as a [`Buffer`] is.
#[repr(C)]
pub struct Chunked<Of> {
    /// Held for the addresses its table names.
    rows: Sparse<Of>,
    table: Buffer<Of>,
}

impl<Of: crate::Chunks> Chunked<Of> {
    /// The chunks of one layer, and the size of the table of their addresses.
    const CHUNKS: u64 = (Of::ROWS.get() * Of::ROW.0).div_ceil(Of::CHUNK.0);
    const TABLE: u64 = Self::CHUNKS * size_of::<u64>() as u64;

    /// Each of `Of`'s layers holds its rows, addressed in its chunks, none of them placed.
    pub fn hold(gpu: &Gpu) -> Result<Self, Failure> {
        let rows = Sparse::<Of>::hold(gpu)?;
        let table = Buffer::<Of>::sized(gpu, Of::LAYERS.0 * Self::TABLE, gpu.residency)?;
        let entries = table.buffer.contents().as_ptr().cast::<u64>();
        for at in 0..Of::LAYERS.0 {
            for chunk in 0..Self::CHUNKS {
                let address = rows.address + at * Sparse::<Of>::STRIDE + chunk * Of::CHUNK.0;
                // SAFETY: the entry lies inside the table, which holds `CHUNKS` addresses a
                // layer and is shared memory aligned for one.
                unsafe {
                    entries
                        .add((at * Self::CHUNKS + chunk) as usize)
                        .write(address);
                }
            }
        }
        Ok(Self { rows, table })
    }

    /// The table of `layer`'s chunks.
    pub fn table(&self, layer: Layer) -> Address {
        Address(self.table.address + layer.0 * Self::TABLE)
    }

    /// The tiles `growth` places, every layer's.
    pub fn tiles(&self, growth: &Growth) -> Tiles {
        self.rows.tiles(growth)
    }

    /// Queue `growth`'s rows of every layer to be placed, in the next tiles of `into`.
    pub fn place(&self, gpu: &Gpu, into: &mut Placing, growth: &Growth) {
        self.rows.place(gpu, into, growth);
    }

    /// Encode the zeroing of the tiles `growth` placed, where `Of`'s rows read zero until a
    /// kernel writes them.
    pub fn zero(&self, on: &mut Launcher<'_>, growth: &Growth) {
        self.rows.zero(on, growth);
    }
}

/// A step's launches, encoded as the generated code makes them.
pub struct Launcher<'s> {
    encoder: &'s ProtocolObject<dyn MTL4ComputeCommandEncoder>,
    arguments: &'s ProtocolObject<dyn MTL4ArgumentTable>,
}

impl Launcher<'_> {
    /// The kernel the next launch runs.
    pub fn kernel(&mut self, pipeline: &Pipeline) {
        self.encoder.setComputePipelineState(&pipeline.0);
    }

    /// Bind the buffer at `INDEX` of the kernel's signature: a place of the argument table,
    /// or the build fails.
    pub fn bind<const INDEX: usize>(&mut self, at: Address) {
        const {
            assert!(
                INDEX < BINDS,
                "a kernel binds a place of the argument table"
            )
        };
        // SAFETY: `at` is inside a live, wired buffer (`Address`), and `INDEX` is a place of
        // the table, by the assertion above.
        unsafe {
            self.arguments.setAddress_atIndex(at.0, INDEX);
        }
    }

    /// Run the kernel over `grid`, with what is bound.
    pub fn run(&mut self, grid: Grid) {
        self.encoder.setArgumentTable(Some(self.arguments));
        let size = |n: [u64; 3]| MTLSize {
            width: n[0] as usize,
            height: n[1] as usize,
            depth: n[2] as usize,
        };
        self.encoder
            .dispatchThreadgroups_threadsPerThreadgroup(size(grid.instances), size(grid.lanes));
    }

    /// What is launched after waits for what was launched before, and sees what it wrote.
    pub fn barrier(&mut self) {
        self.encoder
            .barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                MTLStages::Dispatch,
                MTLStages::Dispatch,
                MTL4VisibilityOptions::Device,
            );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use objc2_metal::MTLDevice;

    use super::{Committed, Failure, Gpu, Mapped, PAGE, Reach, Said, TILE};

    /// A tile of the pages a buffer is placed in is the size the placements are counted in.
    /// Needs a Metal 4 GPU, to ask; nothing is launched.
    #[test]
    fn a_tile_is_the_size_placements_count_in() {
        let gpu = Gpu::system().expect("a Metal 4 GPU");
        let tile = gpu.device.sparseTileSizeInBytesForSparsePageSize(PAGE);
        assert_eq!(tile as u64, TILE);
    }

    /// A growth places whole granules, at least as many rows again as are placed and no
    /// more than there are, and a step that reaches rows already placed places none.
    #[test]
    fn a_growth_at_least_doubles_the_rows_placed() {
        let mut mapped = Mapped::none();
        let (granule, held) = (crate::Rows::new(2048), crate::Rows::new(131_072));
        let grow = |mapped: &mut Mapped, through: u64| {
            let growth = mapped.grown(Reach::new(through), granule, held);
            assert_eq!(growth.places_none(), growth.0.is_empty());
            mapped.rows = growth.0.end;
            growth.0
        };
        assert_eq!(grow(&mut mapped, 0), 0..0, "nothing reached");
        assert_eq!(grow(&mut mapped, 1), 0..2048, "a granule");
        assert_eq!(grow(&mut mapped, 2048), 2048..2048, "placed already");
        assert_eq!(grow(&mut mapped, 2049), 2048..4096);
        assert_eq!(grow(&mut mapped, 4097), 4096..8192, "twice what is placed");
        assert_eq!(
            grow(&mut mapped, 30_000),
            8192..30_720,
            "past twice: whole granules"
        );
        assert_eq!(grow(&mut mapped, 30_721), 30_720..61_440);
        assert_eq!(grow(&mut mapped, 61_441), 61_440..122_880);
        assert_eq!(
            grow(&mut mapped, 122_881),
            122_880..131_072,
            "no more than are held"
        );
        assert_eq!(grow(&mut mapped, 131_072), 131_072..131_072);
    }

    /// A wait that starts before the device has spoken of its step, as it can once the event
    /// has fired, gets the device's word, and of its own step: the two steps the device holds
    /// are encoded in two memories, and it speaks of each to its own.
    #[test]
    fn a_wait_before_the_device_speaks_gets_its_word() {
        let said = Arc::new(Said::default());
        said.hand(0, Committed(1));
        said.hand(1, Committed(2));
        let speaks = {
            let said = Arc::clone(&said);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                said.say(0, Ok(()));
                std::thread::sleep(Duration::from_millis(20));
                assert_eq!(
                    said.spoken().steps,
                    [1, 0],
                    "the second step is not spoken of"
                );
                said.say(1, Ok(()));
            })
        };
        assert_eq!(said.of(Committed(2)), Ok(()));
        assert_eq!(said.spoken().steps, [1, 2]);
        assert_eq!(said.of(Committed(1)), Ok(()), "a later wait");
        speaks.join().expect("the thread that speaks");
    }

    /// A step the device failed fails its wait, and every wait after it: what the steps after
    /// it read is not what a step wrote.
    #[test]
    fn a_step_the_device_failed_fails_every_wait_from_it() {
        let said = Said::default();
        said.hand(0, Committed(1));
        said.say(0, Ok(()));
        assert_eq!(said.of(Committed(1)), Ok(()));
        said.hand(1, Committed(2));
        said.say(1, Err(Failure::Step));
        assert_eq!(said.of(Committed(2)), Err(Failure::Step));
        said.hand(0, Committed(3));
        said.say(0, Ok(()));
        assert_eq!(said.of(Committed(3)), Err(Failure::Step));
        assert_eq!(said.of(Committed::NONE), Err(Failure::Step));
    }
}
