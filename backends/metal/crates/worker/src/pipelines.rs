// SPDX-License-Identifier: Apache-2.0
//! A pipeline per kernel of a build's table, built once: each metallib decompressed from its
//! frame, made a library, and each kernel's function in it made a pipeline.

use std::marker::PhantomData;

use dispatch2::DispatchData;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTL4Compiler, MTL4CompilerDescriptor, MTL4ComputePipelineDescriptor, MTL4FunctionDescriptor,
    MTL4LibraryFunctionDescriptor, MTLComputePipelineState, MTLDevice, MTLLibrary,
};
use scratchy_inference::kernel::Kernel;
use scratchy_target_metal_kernels::table::{Metallib, Table, slot};

use crate::gpu::{Failure, Gpu};

pub(crate) type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Library = Retained<ProtocolObject<dyn MTLLibrary>>;

/// The pipelines of the build `T`'s kernels, in its table's order.
pub struct Pipelines<T> {
    each: Vec<Pipeline>,
    build: PhantomData<T>,
}

impl<T: Table> Pipelines<T> {
    pub fn build(gpu: &Gpu) -> Result<Self, Failure> {
        let compiler = gpu
            .device
            .newCompilerWithDescriptor_error(&MTL4CompilerDescriptor::new())
            .map_err(|_| Failure::Compiler)?;
        // Several kernels share a metallib: each is made a library once.
        let mut libraries: Vec<(&'static Metallib, Library)> = Vec::new();
        let mut each = Vec::with_capacity(T::KERNELS.len());
        for kernel in T::KERNELS {
            let made = libraries
                .iter()
                .position(|(of, _)| std::ptr::eq(*of, kernel.metallib));
            let library = match made {
                Some(at) => &libraries[at].1,
                None => {
                    libraries.push((kernel.metallib, library(gpu, kernel.metallib)?));
                    &libraries[libraries.len() - 1].1
                }
            };
            let function = MTL4LibraryFunctionDescriptor::new();
            function.setName(Some(&NSString::from_str(kernel.entry)));
            function.setLibrary(Some(&**library));
            let pipeline = MTL4ComputePipelineDescriptor::new();
            let function: &MTL4FunctionDescriptor = &function;
            pipeline.setComputeFunctionDescriptor(Some(function));
            each.push(
                compiler
                    .newComputePipelineStateWithDescriptor_compilerTaskOptions_error(
                        &pipeline, None,
                    )
                    .map_err(|_| Failure::Pipeline)?,
            );
        }
        Ok(Self {
            each,
            build: PhantomData,
        })
    }

    /// `K`'s pipeline. Where the build compiled no kernel for a launch of `K`, this does not
    /// compile.
    pub(crate) fn of<K: Kernel>(&self) -> &Pipeline {
        const { slot::<T, K>() }.of(&self.each)
    }
}

/// A metallib out of its frame, as a library.
fn library(gpu: &Gpu, metallib: &Metallib) -> Result<Library, Failure> {
    let mut frames = zstd::bulk::Decompressor::with_dictionary(metallib.dictionary)
        .map_err(|_| Failure::Library)?;
    let bytes = frames
        .decompress(metallib.frame, metallib.len.get() as usize)
        .map_err(|_| Failure::Library)?;
    gpu.device
        .newLibraryWithData_error(&DispatchData::from_bytes(&bytes))
        .map_err(|_| Failure::Library)
}
