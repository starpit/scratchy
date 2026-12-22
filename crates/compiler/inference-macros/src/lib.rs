// SPDX-License-Identifier: Apache-2.0
//! The inference macros. Each one turns the declaration of one axis into Rust types.

mod checkpoint;

/// `checkpoint!("<arch>")`: the arch's `Checkpoint` trait, and one type per
/// `configs/<arch>/<stem>.json` of the invoking crate, each under its `<stem>` feature.
#[proc_macro]
pub fn checkpoint(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match checkpoint::expand(input.into()) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}
