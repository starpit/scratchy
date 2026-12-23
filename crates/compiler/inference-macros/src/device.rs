// SPDX-License-Identifier: Apache-2.0
//! `device!`: one chip and its hardware facts.
//!
//! ```text
//! device! {
//!     AppleGpu<const GEN: u32, const ULTRA: bool> {
//!         SIMD: u64 = 32,
//!         MAX_THREADS: u64 = 1024,
//!         NAX: bool = GEN >= 17,
//!     }
//! }
//! ```
//!
//! Emits the device type, and the target's `Device` trait with one const per fact, which the
//! type implements with the declared expressions. A fact may be an expression of the type's
//! const parameters.
//!
//! It also emits what the device's kernels are written against, in the target's crate: `Value`,
//! a value's element and shape; `Placed`, where one lies in a region; `Scalar`, a number a claim
//! reads; and `Kernel`, one launch of a
//! kernel at one use. `kernel!` implements `Kernel`, and a forward's values implement `Value`.

use proc_macro2::TokenStream;
use quote::quote;
use syn::parse::{Parse, ParseStream};
use syn::{Error, Expr, Generics, Ident, Result, Token, Type, braced};

struct Decl {
    name: Ident,
    generics: Generics,
    facts: Vec<(Ident, Type, Expr)>,
}

impl Parse for Decl {
    fn parse(input: ParseStream) -> Result<Self> {
        let name: Ident = input.parse()?;
        let generics: Generics = input.parse()?;
        let body;
        braced!(body in input);
        let mut facts: Vec<(Ident, Type, Expr)> = Vec::new();
        while !body.is_empty() {
            let fact: Ident = body.parse()?;
            if facts.iter().any(|(seen, ..)| *seen == fact) {
                return Err(Error::new(fact.span(), format!("`{fact}` is stated twice")));
            }
            body.parse::<Token![:]>()?;
            let ty: Type = body.parse()?;
            body.parse::<Token![=]>()?;
            let value: Expr = body.parse()?;
            facts.push((fact, ty, value));
            if !body.is_empty() {
                body.parse::<Token![,]>()?;
            }
        }
        if facts.is_empty() {
            return Err(Error::new(name.span(), format!("`{name}` states no fact")));
        }
        Ok(Self {
            name,
            generics,
            facts,
        })
    }
}

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    let Decl {
        name,
        generics,
        facts,
    } = syn::parse2(input)?;
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let declared = facts.iter().map(|(fact, ty, _)| {
        let doc = format!("The device's `{fact}`.");
        quote!(#[doc = #doc] const #fact: #ty;)
    });
    let stated = facts
        .iter()
        .map(|(fact, ty, value)| quote!(const #fact: #ty = #value;));
    let doc = format!("The device `{name}`.");
    // Each element a value may have is told from the others by its place among them.
    let elems = (crate::kernel::elems().into_iter().enumerate()).map(|(is, ty)| {
        let is = is as u64;
        quote!(impl Elem for #ty { const IS: u64 = #is; })
    });
    let [f16, bf16, f32, ..] = crate::kernel::elems();
    Ok(quote! {
        /// The target's device: its hardware facts.
        pub trait Device {
            #(#declared)*
        }

        /// An element of a value. A kernel's symbol is picked by the elements of what it
        /// reads and writes.
        pub trait Elem {
            /// Which of the elements it is.
            const IS: u64;
        }

        #(#elems)*

        /// An element a real number has: what a kernel fills at load is cast to it, from
        /// single precision, rounded to the nearest and a tie to the even one.
        pub trait Real: Elem + crate::launch::Plain + Send {
            fn of(x: f32) -> Self;
        }

        impl Real for #f16 {
            fn of(x: f32) -> Self {
                <#f16>::from_f32(x)
            }
        }

        impl Real for #bf16 {
            fn of(x: f32) -> Self {
                <#bf16>::from_f32(x)
            }
        }

        impl Real for #f32 {
            fn of(x: f32) -> Self {
                x
            }
        }

        /// A count of a value's rows.
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub struct Rows(u64);

        impl Rows {
            pub const fn new(rows: u64) -> Self {
                Self(rows)
            }

            pub const fn get(self) -> u64 {
                self.0
            }
        }

        /// A count of a value's columns: the elements of one row.
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub struct Cols(u64);

        impl Cols {
            pub const fn new(cols: u64) -> Self {
                Self(cols)
            }

            pub const fn get(self) -> u64 {
                self.0
            }
        }

        /// A value the device's kernels read or write: its element and its shape. Each use of
        /// a kernel is generic over the values it claims.
        pub trait Value {
            type Elem: Elem;
            const ROWS: Rows;
            const COLS: Cols;
        }

        /// A value that lies in a region: whose buffer it is, and where from its start.
        pub trait Placed: Value {
            type In;
            const AT: crate::launch::Bytes;
        }

        /// What lies in the buffer held for `In` a layer at a time: where its first layer's
        /// lies, and how far apart its layers are.
        pub trait Layered<In> {
            const AT: crate::launch::Bytes;
            const STRIDE: crate::launch::Bytes;
        }

        /// What holds the buffer of `Of`, and at what size.
        pub trait Holds<Of> {
            const BYTES: crate::launch::Bytes;
        }

        /// What is held a layer at a time and bound by the table of its chunks' addresses:
        /// its layers, a layer's size and a chunk's.
        pub trait Chunks {
            const LAYERS: crate::launch::Layers;
            const BYTES: crate::launch::Bytes;
            const CHUNK: crate::launch::Bytes;
        }

        /// A number a claim reads off the forward, such as an `eps`.
        pub trait Scalar {
            const VALUE: f64;
        }

        /// What the device's compiler builds one launch of a kernel from: its library, its
        /// symbol there and each constant it sets, by kind and under the name the library
        /// reads it by.
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct Key {
            pub library: &'static str,
            pub symbol: &'static str,
            pub uints: &'static [(&'static str, u64)],
            pub ulongs: &'static [(&'static str, u64)],
            pub ints: &'static [(&'static str, i64)],
            pub floats: &'static [(&'static str, f64)],
            pub bools: &'static [(&'static str, bool)],
            /// How the device's compiler builds its library.
            pub build: crate::launch::Build,
        }

        /// One launch of a kernel at one use: what the device's compiler builds it from,
        /// whether the use is one the kernel takes, and the grid it runs over.
        pub trait Kernel {
            const KEY: Key;
            const REQUIRES: bool;
            const GRID: crate::launch::Grid;
        }

        #[doc = #doc]
        pub struct #name #generics;

        impl #impl_generics Device for #name #ty_generics #where_clause {
            #(#stated)*
        }
    })
}
