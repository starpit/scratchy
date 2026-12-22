// SPDX-License-Identifier: Apache-2.0
//! The device a build runs on: its Metal 4 queue, the ring of commands its steps are encoded
//! in, the event a step's end is waited on, the one argument table every launch rebinds, and
//! the residency set that keeps every buffer a kernel reaches wired.

use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::{class, msg_send, sel};
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer,
    MTL4CommandEncoder, MTL4CommandQueue, MTL4ComputeCommandEncoder, MTL4VisibilityOptions,
    MTLBuffer, MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions, MTLSharedEvent,
    MTLStages,
};
use scratchy_inference::state::Bytes;

pub(crate) type Device = Retained<ProtocolObject<dyn MTLDevice>>;
pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub(crate) type Encoder = Retained<ProtocolObject<dyn MTL4ComputeCommandEncoder>>;

/// What Metal refused: the call that returned nothing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Failure {
    Device,
    Queue,
    Allocator,
    CommandBuffer,
    Event,
    ArgumentTable,
    ResidencySet,
    Buffer,
    Compiler,
    Library,
    Pipeline,
    Encoder,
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
    fn new(device: &Device) -> Result<Self, Failure> {
        // SAFETY: the selectors are those of `MTLDevice` and `MTLResidencySet`, each sent to an
        // object of that protocol with the argument types it declares; the descriptor is
        // autoreleased and the set is owned here until `drop` releases it.
        unsafe {
            let device = object(device);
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

    fn add(&self, buffer: &Buffer) {
        // SAFETY: `addAllocation:` of `MTLResidencySet`, sent to the set with a live buffer.
        unsafe {
            let _: () = msg_send![self.0.as_ptr(), addAllocation: object(buffer)];
        }
    }

    fn commit(&self) {
        // SAFETY: `commit` of `MTLResidencySet`, sent to the set.
        unsafe {
            let _: () = msg_send![self.0.as_ptr(), commit];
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

/// The steps a build has encoded at once: the one in flight, the one queued behind it, and the
/// one being written.
pub(crate) const RING: usize = 3;

/// A turn of the ring's commands: an allocator, the command buffer it backs, and the event
/// value the last step encoded here signals when it ends.
struct Commands {
    allocator: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    buffer: Retained<ProtocolObject<dyn MTL4CommandBuffer>>,
    signal: u64,
}

/// A turn of the ring, taken for a step: the last step encoded in it has ended, so its commands
/// and the buffers the host writes for it are this step's alone.
pub struct Turn(usize);

impl Turn {
    /// This turn's among `each` turn's.
    pub(crate) fn of<'x, X>(&self, each: &'x [X]) -> &'x X {
        &each[self.0]
    }
}

/// A step committed to the queue: what [`Gpu::wait`] waits on.
pub struct Committed {
    signal: u64,
    turn: Turn,
}

impl Committed {
    /// The turn it was encoded in.
    pub(crate) fn turn(&self) -> &Turn {
        &self.turn
    }
}

/// A committed step that has ended: what it returned is the host's to read.
pub struct Ended<'c>(&'c Committed);

impl Ended<'_> {
    /// The turn it was encoded in.
    pub(crate) fn turn(&self) -> &Turn {
        &self.0.turn
    }
}

pub struct Gpu {
    pub(crate) device: Device,
    queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    ring: [Commands; RING],
    /// The turn the next step takes.
    next: usize,
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    /// The event value the last committed step signals.
    signal: u64,
    /// The one argument table every launch rebinds: its bindings are read at the dispatch.
    pub(crate) arguments: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    residency: Residency,
}

impl Gpu {
    /// The system's device.
    pub fn new() -> Result<Self, Failure> {
        let device = MTLCreateSystemDefaultDevice().ok_or(Failure::Device)?;
        let queue = device.newMTL4CommandQueue().ok_or(Failure::Queue)?;
        let commands = || {
            Ok(Commands {
                allocator: device.newCommandAllocator().ok_or(Failure::Allocator)?,
                buffer: device.newCommandBuffer().ok_or(Failure::CommandBuffer)?,
                signal: 0,
            })
        };
        let ring = [commands()?, commands()?, commands()?];
        let event = device.newSharedEvent().ok_or(Failure::Event)?;
        let desc = MTL4ArgumentTableDescriptor::new();
        desc.setMaxBufferBindCount(BINDS);
        let arguments = device
            .newArgumentTableWithDescriptor_error(&desc)
            .map_err(|_| Failure::ArgumentTable)?;
        let residency = Residency::new(&device)?;
        Ok(Self {
            device,
            queue,
            ring,
            next: 0,
            event,
            signal: 0,
            arguments,
            residency,
        })
    }

    /// A buffer of `bytes` the host and the kernels share.
    pub(crate) fn buffer(&self, bytes: Bytes) -> Result<Buffer, Failure> {
        self.device
            .newBufferWithLength_options(
                bytes.get().max(SMALLEST) as usize,
                MTLResourceOptions::StorageModeShared,
            )
            .ok_or(Failure::Buffer)
    }

    /// Wire `buffers`, and bind every place of the argument table to `resident`, one of them:
    /// a kernel's signature may leave a place unbound, and an unbound one faults on some
    /// drivers.
    pub(crate) fn wire<'b>(&self, buffers: impl Iterator<Item = &'b Buffer>, resident: &Buffer) {
        for buffer in buffers {
            self.residency.add(buffer);
        }
        self.residency.commit();
        for index in 0..BINDS {
            // SAFETY: the address of a live, wired buffer, at a place of the table.
            unsafe {
                self.arguments
                    .setAddress_atIndex(resident.gpuAddress(), index);
            }
        }
    }

    /// Take the ring's next turn for a step, once the last step encoded in it has ended.
    pub fn turn(&mut self) -> Turn {
        let taken = self.next;
        self.next = (taken + 1) % RING;
        self.until(self.ring[taken].signal);
        Turn(taken)
    }

    /// Begin a step's commands in its turn: its encoder, behind whatever the queue still runs.
    pub(crate) fn begin(&self, turn: &Turn) -> Result<Encoder, Failure> {
        let commands = turn.of(&self.ring);
        commands.allocator.reset();
        commands
            .buffer
            .beginCommandBufferWithAllocator(&commands.allocator);
        // SAFETY: `useResidencySet:` of `MTL4CommandBuffer`, sent to the command buffer with
        // the live set.
        unsafe {
            let _: () =
                msg_send![object(&commands.buffer), useResidencySet: self.residency.0.as_ptr()];
        }
        let encoder = commands
            .buffer
            .computeCommandEncoder()
            .ok_or(Failure::Encoder)?;
        // The queue's event wait orders this step after the one before it, and this makes that
        // one's writes visible to it.
        let stages = MTLStages::Dispatch | MTLStages::Blit;
        encoder.barrierAfterQueueStages_beforeStages_visibilityOptions(
            stages,
            stages,
            MTL4VisibilityOptions::Device,
        );
        Ok(encoder)
    }

    /// End a step's commands and commit them, behind the step committed before it: Metal 4
    /// does not order a queue's command buffers.
    pub(crate) fn commit(&mut self, turn: Turn, encoder: Encoder) -> Committed {
        encoder.endEncoding();
        let before = self.signal;
        self.signal += 1;
        let commands = &mut self.ring[turn.0];
        commands.buffer.endCommandBuffer();
        commands.signal = self.signal;
        let event = ProtocolObject::from_ref(&*self.event);
        if self.event.signaledValue() < before {
            self.queue.waitForEvent_value(event, before);
        }
        let buffer: &ProtocolObject<dyn MTL4CommandBuffer> = &commands.buffer;
        let mut committed = [NonNull::from(buffer)];
        // SAFETY: one live command buffer, ended, at the pointer and count given.
        unsafe {
            self.queue.commit_count(NonNull::from(&mut committed[0]), 1);
        }
        self.queue.signalEvent_value(event, self.signal);
        Committed {
            signal: self.signal,
            turn,
        }
    }

    /// Wait for a committed step to end.
    pub fn wait<'c>(&self, step: &'c Committed) -> Ended<'c> {
        self.until(step.signal);
        Ended(step)
    }

    /// Wait until the event has been signaled `signal`.
    fn until(&self, signal: u64) {
        while self.event.signaledValue() < signal
            && !self
                .event
                .waitUntilSignaledValue_timeoutMS(signal, u64::MAX)
        {}
    }
}
