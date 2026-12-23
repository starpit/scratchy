// SPDX-License-Identifier: Apache-2.0
//! Metal's launch primitive: the one piece of this target written by hand. A generated shim
//! sets a kernel's pipeline, binds each buffer of its signature to an address and runs it over
//! a grid ([`Launcher`]); a generated state holds its buffers here ([`Buffer`], [`Chunked`]).
//! Everything that says which kernel, which address and which grid is generated.

use std::marker::PhantomData;
use std::ptr::NonNull;

use dispatch2::DispatchData;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::{class, msg_send, sel};
use objc2_foundation::NSString;
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer,
    MTL4CommandEncoder, MTL4CommandQueue, MTL4Compiler, MTL4CompilerDescriptor,
    MTL4ComputeCommandEncoder, MTL4ComputePipelineDescriptor, MTL4FunctionDescriptor,
    MTL4LibraryFunctionDescriptor, MTL4VisibilityOptions, MTLBuffer, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions, MTLSharedEvent, MTLSize,
    MTLStages,
};

/// What Metal refused: the call that returned nothing.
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
struct Residency(NonNull<AnyObject>);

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
            let _: () = msg_send![set.as_ptr(), requestResidency];
            Ok(Self(set))
        }
    }
}

impl Drop for Residency {
    fn drop(&mut self) {
        // SAFETY: the set is owned here; these are `MTLResidencySet`'s own selectors, and
        // `release` balances the `new` that made it.
        unsafe {
            let _: () = msg_send![self.0.as_ptr(), removeAllAllocations];
            let _: () = msg_send![self.0.as_ptr(), commit];
            let _: () = msg_send![self.0.as_ptr(), endResidency];
            let _: () = msg_send![self.0.as_ptr(), release];
        }
    }
}

/// The device: what buffers are held on and pipelines are made by, the one argument table
/// every launch rebinds, and the residency set that keeps every held buffer wired.
pub struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    compiler: Retained<ProtocolObject<dyn MTL4Compiler>>,
    arguments: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    residency: Residency,
    /// What a step is committed to, the memory it is encoded in, the one command buffer every
    /// step is encoded as, and the event the device signals as it finishes each.
    queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    allocator: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    commands: Retained<ProtocolObject<dyn MTL4CommandBuffer>>,
    done: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    /// How many steps have been committed: the value `done` reaches at the last one's end.
    steps: u64,
}

// SAFETY: every object here is one Metal lets any thread use, one thread at a time. The ones
// that are not for several threads at once (the argument table, the allocator, the command
// buffer, the residency set) are reached only through the `Gpu`, which is not `Sync`: moving
// it moves their one user.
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
        let allocator = device.newCommandAllocator().ok_or(Failure::Allocator)?;
        let commands = device.newCommandBuffer().ok_or(Failure::CommandBuffer)?;
        let done = device.newSharedEvent().ok_or(Failure::Event)?;
        Ok(Self {
            device,
            compiler,
            arguments,
            residency,
            queue,
            allocator,
            commands,
            done,
            steps: 0,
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

    /// Wire every buffer held so far, and bind every place of the argument table to
    /// `resident`, one of them: a kernel's signature may leave a place unbound, and an unbound
    /// one faults on some drivers.
    pub fn wire<Of>(&self, resident: &Buffer<Of>) {
        // SAFETY: `commit` of `MTLResidencySet`, sent to the set.
        unsafe {
            let _: () = msg_send![self.residency.0.as_ptr(), commit];
        }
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

    /// Run one step: `launch` encodes its kernels, in order, and the device has finished them
    /// all when this returns. The buffers they reach are the ones wired ([`Self::wire`]).
    pub fn step(&mut self, launch: impl FnOnce(&mut Launcher<'_>)) -> Result<(), Failure> {
        self.allocator.reset();
        self.commands
            .beginCommandBufferWithAllocator(&self.allocator);
        // SAFETY: `useResidencySet:` of `MTL4CommandBuffer`, sent to the command buffer while
        // it records, with the committed set.
        unsafe {
            let _: () =
                msg_send![object(&self.commands), useResidencySet: self.residency.0.as_ptr()];
        }
        let Some(encoder) = self.commands.computeCommandEncoder() else {
            self.commands.endCommandBuffer();
            return Err(Failure::Encoder);
        };
        // The event's wait puts this step after the one before it, and does not make that
        // one's writes seen: a step reads the state the last one stepped.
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
        self.commands.endCommandBuffer();
        self.steps += 1;
        let commands: &ProtocolObject<dyn MTL4CommandBuffer> = &self.commands;
        let mut committed = [NonNull::from(commands)];
        // SAFETY: `committed` is one command buffer, ended, alive until the device is done.
        unsafe {
            self.queue.commit_count(NonNull::from(&mut committed[0]), 1);
        }
        self.queue
            .signalEvent_value(ProtocolObject::from_ref(&*self.done), self.steps);
        while !self
            .done
            .waitUntilSignaledValue_timeoutMS(self.steps, 60_000)
        {}
        Ok(())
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
        let address = buffer.gpuAddress();
        Ok(Self {
            buffer,
            address,
            of: PhantomData,
        })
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
        // SAFETY: the buffer's contents are `length` bytes of shared memory, and this buffer's
        // alone for as long as it is borrowed mutably.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.buffer.contents().as_ptr().cast::<u8>(),
                self.buffer.length(),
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
        // SAFETY: the buffer's contents are `length` bytes of shared memory, live while this
        // buffer is. The device writes a value only in a step, and a step borrows the buffer
        // its values lie in mutably: none runs while this borrow lives.
        let held = unsafe {
            std::slice::from_raw_parts(
                self.buffer.contents().as_ptr().cast::<u8>(),
                self.buffer.length(),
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
