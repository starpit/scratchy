// SPDX-License-Identifier: Apache-2.0
//! The inference macros. Each one turns the declaration of one axis into Rust types.

mod body;
mod checkpoint;
mod color;
mod cover;
mod device;
mod forward;
mod infer;
mod kernel;
mod output;
mod quant;
mod scan;
mod state;
mod workload;

/// A build error with no place yet: what a file of a declaration states wrongly. The macro
/// that read the file reports it at the declaration.
pub(crate) fn said(message: impl std::fmt::Display) -> syn::Error {
    syn::Error::new(proc_macro2::Span::call_site(), message)
}

/// `checkpoint!("<arch>")`: the arch's `Checkpoint` trait, and one type per
/// `configs/<arch>/<stem>.json` of the invoking crate, each under its `<stem>` feature.
#[proc_macro]
pub fn checkpoint(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match checkpoint::expand(input.into()) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// `state! { Name: Kind { layers, parts, storage, retention, rollback } }`: the state type
/// `Name<C>` over the arch's `Checkpoint` trait in scope.
#[proc_macro]
pub fn state(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match state::expand(input.into()) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// `device! { Name<const …> { FACT: Type = expr, … } }`: the device type, and the target's
/// `Device` trait with one const per fact.
#[proc_macro]
pub fn device(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match device::expand(input.into()) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// `quant!("<dir>")`: the `Quant` trait, and one type per `<dir>/<preset>.json` of the invoking
/// crate, each under its `<preset>` feature.
#[proc_macro]
pub fn quant(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match quant::expand(input.into()) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// `kernel! { name in "library", symbols, claims, const, bind, grid }`: the kernel at one use, a
/// type generic over the values it claims and the device, with its key, grid and buffer roles
/// as consts.
#[proc_macro]
pub fn kernel(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match kernel::expand(input.into()) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// `workload! { Name { AXIS: [rungs], AXIS, FACT = expr } }`: the target's `Workload` trait with
/// one const per fact, the point type over its axes, and each axis's rungs.
#[proc_macro]
pub fn workload(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match workload::expand(input.into()) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// `forward! { name in "<models crate>", checkpoint, quant, kernels: <crate> in "<sources>",
/// objective }`: the forward `dsl/<name>.py` as a generic Rust function that launches the
/// kernels its cover chose, with a type per value, weight and scalar those launches name.
#[proc_macro]
pub fn forward(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match forward::expand(input.into()) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// `output! { Name(values) -> Returned { ops }, kernels: <crate> in "<sources>", objective }`:
/// what an inference returns from a forward's values, as a generic Rust function that launches
/// the kernels its cover chose, with a type per value those launches write.
#[proc_macro]
pub fn output(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match output::expand(input.into()) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// `infer! { Name = forward o Output }`: the forward and then the output, as one generic Rust
/// function, with what the kinds of both are woven with and the inference's type.
#[proc_macro]
pub fn infer(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match infer::expand(input.into()) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}
