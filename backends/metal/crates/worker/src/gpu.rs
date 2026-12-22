// SPDX-License-Identifier: Apache-2.0
//! The device a build runs on: its Metal 4 queue, the allocator and command buffer every step
//! encodes into, the event a step's end is waited on, the one argument table every launch
//! rebinds, and the residency set that keeps every buffer a kernel reaches wired.

use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::{class, msg_send, sel};
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer,
    MTL4CommandEncoder, MTL4CommandQueue, MTL4ComputeCommandEncoder, MTLBuffer,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions, MTLSharedEvent,
};
use scratchy_inference::state::Bytes;

pub(crate) type Device = Retained<ProtocolObject<dyn MTLDevice>>;
pub(crate) type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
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

/// A step committed to the queue: what [`Gpu::wait`] waits on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Committed(u64);

pub struct Gpu {
    pub(crate) device: Device,
    queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    allocator: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    commands: Retained<ProtocolObject<dyn MTL4CommandBuffer>>,
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    /// The one argument table every launch rebinds: its bindings are read at the dispatch.
    pub(crate) arguments: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    residency: Residency,
    committed: Committed,
}

impl Gpu {
    /// The system's device.
    pub fn new() -> Result<Self, Failure> {
        let device = MTLCreateSystemDefaultDevice().ok_or(Failure::Device)?;
        let queue = device.newMTL4CommandQueue().ok_or(Failure::Queue)?;
        let allocator = device.newCommandAllocator().ok_or(Failure::Allocator)?;
        let commands = device.newCommandBuffer().ok_or(Failure::CommandBuffer)?;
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
            allocator,
            commands,
            event,
            arguments,
            residency,
            committed: Committed(0),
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

    /// Begin a step's commands: its encoder.
    pub(crate) fn begin(&self) -> Result<Encoder, Failure> {
        self.allocator.reset();
        self.commands
            .beginCommandBufferWithAllocator(&self.allocator);
        // SAFETY: `useResidencySet:` of `MTL4CommandBuffer`, sent to the command buffer with
        // the live set.
        unsafe {
            let _: () =
                msg_send![object(&self.commands), useResidencySet: self.residency.0.as_ptr()];
        }
        self.commands
            .computeCommandEncoder()
            .ok_or(Failure::Encoder)
    }

    /// End a step's commands and commit them.
    pub(crate) fn commit(&mut self, encoder: Encoder) -> Committed {
        encoder.endEncoding();
        self.commands.endCommandBuffer();
        let commands: &ProtocolObject<dyn MTL4CommandBuffer> = &self.commands;
        let mut committed = [NonNull::from(commands)];
        // SAFETY: one live command buffer, ended, at the pointer and count given.
        unsafe {
            self.queue.commit_count(NonNull::from(&mut committed[0]), 1);
        }
        self.committed = Committed(self.committed.0 + 1);
        self.queue
            .signalEvent_value(ProtocolObject::from_ref(&*self.event), self.committed.0);
        self.committed
    }

    /// Wait for a committed step to end.
    pub fn wait(&self, step: Committed) {
        while !self
            .event
            .waitUntilSignaledValue_timeoutMS(step.0, u64::MAX)
        {}
    }
}
