// SPDX-License-Identifier: Apache-2.0
//! Metal's launch primitive: the one piece of this target written by hand. A generated shim
//! sets a kernel's pipeline, binds each buffer of its signature to an address and runs it over
//! a grid ([`Launcher`]); a generated state holds its buffers here ([`Buffer`], [`Chunked`]).
//! Everything that says which kernel, which address and which grid is generated.

use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use block2::RcBlock;
use dispatch2::DispatchData;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::{class, msg_send, sel};
use objc2_foundation::NSString;
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer,
    MTL4CommandEncoder, MTL4CommandQueue, MTL4CommitFeedback, MTL4CommitOptions, MTL4Compiler,
    MTL4CompilerDescriptor, MTL4ComputeCommandEncoder, MTL4ComputePipelineDescriptor,
    MTL4FunctionDescriptor, MTL4LibraryFunctionDescriptor, MTL4VisibilityOptions, MTLBuffer,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions,
    MTLSharedEvent, MTLSize, MTLStages,
};

/// What Metal refused: the call that returned nothing, or a step the device was handed and
/// did not run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Failure {
    Device,
    ArgumentTable,
    ResidencySet,
    Buffer,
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
/// every launch rebinds, and the residency set every step declares, whose buffers are wired.
pub struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    compiler: Retained<ProtocolObject<dyn MTL4Compiler>>,
    arguments: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    residency: Residency,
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
    /// The requests that the set's buffers be wired, each on a thread of its own while the
    /// load goes on ([`Self::wire`]): joined, and each ended, as the device drops.
    wiring: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // No step is the device's when what it reads and writes is released, however it went.
        let _ = self.finish(Committed(self.steps));
        let set = self.residency.0.as_ptr();
        let asked = self
            .wiring
            .drain(..)
            .filter_map(|wiring| wiring.join().ok());
        // SAFETY: the set is owned here, and no thread but this one reaches it now; these are
        // `MTLResidencySet`'s own selectors. Each `endResidency` balances a request a thread
        // made, and `release` the `new` that made the set.
        unsafe {
            for () in asked {
                let _: () = msg_send![set, endResidency];
            }
            let _: () = msg_send![set, removeAllAllocations];
            let _: () = msg_send![set, commit];
            let _: () = msg_send![set, release];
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
        let queue = device.newMTL4CommandQueue().ok_or(Failure::Queue)?;
        let said = Arc::new(Said::default());
        let encoded = [
            Encoded::new(&device, 0, &said)?,
            Encoded::new(&device, 1, &said)?,
        ];
        let done = device.newSharedEvent().ok_or(Failure::Event)?;
        Ok(Self {
            device,
            compiler,
            arguments,
            residency,
            queue,
            encoded,
            done,
            said,
            steps: 0,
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

    /// Commit every buffer held so far to the set a step declares, and bind every place of
    /// the argument table to `resident`, one of them: a kernel's signature may leave a place
    /// unbound, and an unbound one faults on some drivers.
    ///
    /// The buffers are wired on a thread of its own while the load goes on, as main makes its
    /// weights resident: a step that starts before it is done waits on the device for what it
    /// declares, and no longer.
    pub fn wire<Of>(&mut self, resident: &Buffer<Of>) {
        // SAFETY: `commit` of `MTLResidencySet`, sent to the set.
        unsafe {
            let _: () = msg_send![self.residency.0.as_ptr(), commit];
        }
        let set = self.residency;
        let wiring = std::thread::Builder::new().name("resident".into());
        self.wiring.extend(wiring.spawn(move || set.request()));
        for index in 0..BINDS {
            // SAFETY: the address of a live, wired buffer, at a place of the table.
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
        // SAFETY: `useResidencySet:` of `MTL4CommandBuffer`, sent to the command buffer while
        // it records, with the committed set.
        unsafe {
            let _: () = msg_send![object(commands), useResidencySet: self.residency.0.as_ptr()];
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

    /// Run one step: `launch` encodes its kernels, in order, and the device has finished them
    /// all when this returns.
    pub fn step(&mut self, launch: impl FnOnce(&mut Launcher<'_>)) -> Result<(), Failure> {
        let step = self.commit(launch)?;
        self.finish(step)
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

/// A buffer the host and the kernels share, wired, held for `Of`: what lies in it, and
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
    /// `Of`'s buffer on `gpu`, at the size `By` holds it at.
    pub fn hold<By: crate::Holds<Of>>(gpu: &Gpu) -> Result<Self, Failure> {
        Self::sized(gpu, By::BYTES.0)
    }

    fn sized(gpu: &Gpu, bytes: u64) -> Result<Self, Failure> {
        let buffer = gpu
            .device
            .newBufferWithLength_options(
                bytes.max(SMALLEST) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .ok_or(Failure::Buffer)?;
        // SAFETY: `addAllocation:` of `MTLResidencySet`, sent to the set with a live buffer.
        unsafe {
            let _: () = msg_send![gpu.residency.0.as_ptr(), addAllocation: object(&buffer)];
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

    /// Copy `bytes` to where `layer`'s `T` lies, as the buffer holds `T`: as they are, or
    /// each word of four XOR `T`'s flip. The one copy that places a weight where the kernels
    /// read it, and as they read it.
    pub fn place<T: crate::Layered<Of> + crate::Held<Of>>(&mut self, layer: Layer, bytes: &[u8]) {
        let at = (T::AT.0 + layer.0 * T::STRIDE.0) as usize;
        let held = &mut self.bytes()[at..at + bytes.len()];
        if T::FLIP.get() == 0 {
            held.copy_from_slice(bytes);
            return;
        }
        const {
            assert!(
                T::STRIDE.0.is_multiple_of(4),
                "a flipped tensor is whole words"
            )
        };
        let (held, stored) = (held.as_chunks_mut::<4>().0, bytes.as_chunks::<4>().0);
        for (held, stored) in held.iter_mut().zip(stored) {
            *held = (u32::from_le_bytes(*stored) ^ T::FLIP.get()).to_le_bytes();
        }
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

/// `Of`'s rows, which a kernel binds as the table of their chunks' addresses, a table a layer.
/// It is laid out as its fields are written, whatever `Of` is, as a [`Buffer`] is.
#[repr(C)]
pub struct Chunked<Of> {
    /// Held for the addresses its table names.
    _rows: Buffer<Of>,
    table: Buffer<Of>,
    /// The size of one layer's table.
    layer: u64,
}

impl<Of: crate::Chunks> Chunked<Of> {
    /// Each of `Of`'s layers holds its bytes, addressed in its chunks.
    pub fn hold(gpu: &Gpu) -> Result<Self, Failure> {
        let (layers, bytes, chunk) = (Of::LAYERS.0, Of::BYTES.0, Of::CHUNK.0);
        let chunks = bytes.div_ceil(chunk);
        let layer = chunks * size_of::<u64>() as u64;
        let rows = Buffer::<Of>::sized(gpu, layers * bytes)?;
        let table = Buffer::<Of>::sized(gpu, layers * layer)?;
        let entries = table.buffer.contents().as_ptr().cast::<u64>();
        for at in 0..layers {
            for chunk_at in 0..chunks {
                let address = rows.address + at * bytes + chunk_at * chunk;
                // SAFETY: the entry lies inside the table, which holds `chunks` addresses a
                // layer and is shared memory aligned for one.
                unsafe {
                    entries
                        .add((at * chunks + chunk_at) as usize)
                        .write(address);
                }
            }
        }
        Ok(Self {
            _rows: rows,
            table,
            layer,
        })
    }

    /// The table of `layer`'s chunks.
    pub fn table(&self, layer: Layer) -> Address {
        Address(self.table.address + layer.0 * self.layer)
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

    use super::{Committed, Failure, Said};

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
