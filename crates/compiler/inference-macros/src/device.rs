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
//! reads; `Kernel`, one launch of a kernel at one use; `Key`, what the device's compiler builds
//! a launch from; and `Built`, what it built for one build, with `built`, which finds an
//! instantiation's launches there in a const; and `Inference`, one inference at one
//! instantiation, which `infer!` implements and a worker is generic over; and `Stored`, a
//! checkpoint's file as a forward's loader reads it. `kernel!` implements `Kernel`, a forward's values
//! implement `Value`, and a build's script writes the type that implements `Built`.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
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
    // The facts the type is of, which a chip met at run time is matched by.
    let (of, of_ty): (Vec<&Ident>, Vec<&Type>) = (generics.const_params())
        .map(|param| (&param.ident, &param.ty))
        .unzip();
    let met: Vec<Ident> = (of.iter())
        .map(|of| format_ident!("of_{}", of.to_string().to_lowercase()))
        .collect();
    let doc = format!("The device `{name}`.");
    // Each element a value may have is told from the others by its place among them.
    let none = crate::kernel::elems().len() as u64;
    let [f16, bf16, f32, ..] = crate::kernel::elems();
    let elems = (crate::kernel::elems().into_iter().enumerate()).map(|(is, ty)| {
        // A real element is one a checkpoint's floats are cast to.
        let cast = (is < 3).then(|| {
            quote! {
                fn cast(from: impl Iterator<Item = f32>, into: &mut [Self]) -> bool {
                    for (to, from) in into.iter_mut().zip(from) {
                        *to = <Self as Real>::of(from);
                    }
                    true
                }
            }
        });
        let is = is as u64;
        quote! {
            impl Elem for #ty {
                const IS: u64 = #is;
                #cast
            }
        }
    });
    // A key's constants of each kind are the same where each is, name and value.
    let kinds = ["uints", "ulongs", "ints", "floats", "bools"].map(|kind| format_ident!("{kind}"));
    let same = (kinds.iter()).zip([
        (quote!(u64), quote!(a[at].1 == b[at].1)),
        (quote!(u64), quote!(a[at].1 == b[at].1)),
        (quote!(i64), quote!(a[at].1 == b[at].1)),
        (quote!(f64), quote!(a[at].1.to_bits() == b[at].1.to_bits())),
        (quote!(bool), quote!(a[at].1 == b[at].1)),
    ]);
    let same = same.map(|(kind, (ty, equal))| {
        quote! {
            const fn #kind(a: &[(&str, #ty)], b: &[(&str, #ty)]) -> bool {
                let mut at = 0;
                while at < a.len() && at < b.len() && text(a[at].0, b[at].0) && #equal {
                    at += 1;
                }
                at == a.len() && at == b.len()
            }
        }
    });
    let same: Vec<TokenStream> = same.collect();
    Ok(quote! {
        /// The target's device: its hardware facts.
        pub trait Device {
            #(#declared)*

            /// Whether a chip met at run time is this type's: each fact the type is of is
            /// the chip's. What loads a checkpoint matches the device against the build's
            /// device types by this.
            fn is(#(#met: #of_ty),*) -> bool;
        }

        /// An element of a value. A kernel's symbol is picked by the elements of what it
        /// reads and writes.
        pub trait Elem: Sized {
            /// Which of the elements it is.
            const IS: u64;

            /// Cast a tensor's elements, read as the floats its checkpoint stores, each to
            /// this element: whether this is an element a float is cast to.
            fn cast(_from: impl Iterator<Item = f32>, _into: &mut [Self]) -> bool {
                false
            }
        }

        #(#elems)*

        /// No element: what a tensor is of that its weight's storage does not state. A
        /// kernel's `symbols` name it `none`.
        pub struct Unstated;

        impl Elem for Unstated {
            const IS: u64 = #none;
        }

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
            /// How many of its rows a step runs: all of them, but for a value of a step that
            /// runs fewer rows than its point holds. A kernel's symbol, constants and whether
            /// it claims a use read none of this: only how far a launch's grid runs does.
            const LIVE: Rows = Self::ROWS;
            /// Whether its rows are gathered from a table, a row a token: rows no kernel
            /// computed from other rows. The kernel that writes it says so (`gathers`).
            const GATHERED: bool = false;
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

        /// The bits of a word that are flipped as it is placed: none where a tensor is held
        /// as its checkpoint stores it.
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub struct Flip(u32);

        impl Flip {
            pub const fn new(bits: u32) -> Self {
                Self(bits)
            }

            pub const fn get(self) -> u32 {
                self.0
            }
        }

        /// How `In` holds a tensor of a weight: the bits of each of its words that are
        /// flipped as it is placed.
        pub trait Held<In> {
            const FLIP: Flip;
        }

        /// A checkpoint's file, as a loader reads it: its header where the file's bytes
        /// are, and its tensors through a reader.
        pub trait Stored: Sync {
            /// The file. A loader reads its header here and none of its tensors, so the
            /// tensors of a mapped file are never resident.
            fn file(&self) -> &[u8];

            /// A reader of the file that is one thread's own: it fills what it is given
            /// from the file's bytes at an offset.
            fn reader(
                &self,
            ) -> ::std::io::Result<
                impl FnMut(crate::launch::Bytes, &mut [u8]) -> ::std::io::Result<()> + '_,
            >;
        }

        impl Stored for [u8] {
            fn file(&self) -> &[u8] {
                self
            }

            fn reader(
                &self,
            ) -> ::std::io::Result<
                impl FnMut(crate::launch::Bytes, &mut [u8]) -> ::std::io::Result<()> + '_,
            > {
                Ok(move |from: crate::launch::Bytes, into: &mut [u8]| {
                    let stored = (usize::try_from(from.get()).ok())
                        .and_then(|from| self.get(from..)?.get(..into.len()))
                        .ok_or(::std::io::ErrorKind::UnexpectedEof)?;
                    into.copy_from_slice(stored);
                    Ok(())
                })
            }
        }

        impl Stored for ::std::vec::Vec<u8> {
            fn file(&self) -> &[u8] {
                self
            }

            fn reader(
                &self,
            ) -> ::std::io::Result<
                impl FnMut(crate::launch::Bytes, &mut [u8]) -> ::std::io::Result<()> + '_,
            > {
                self[..].reader()
            }
        }

        impl<S: Stored + ?Sized> Stored for &S {
            fn file(&self) -> &[u8] {
                (**self).file()
            }

            fn reader(
                &self,
            ) -> ::std::io::Result<
                impl FnMut(crate::launch::Bytes, &mut [u8]) -> ::std::io::Result<()> + '_,
            > {
                (**self).reader()
            }
        }

        /// What holds the buffer of `Of`, and at what size.
        pub trait Holds<Of> {
            const BYTES: crate::launch::Bytes;
        }

        /// What the kernels alone hold, a layer at a time, and is held as a step reaches
        /// its rows: its layers, the rows of each and a row's size, and whether a row reads
        /// zero until a kernel writes it.
        pub trait Reached {
            const LAYERS: crate::launch::Layers;
            const ROWS: Rows;
            const ROW: crate::launch::Bytes;
            const ZEROED: bool;
        }

        /// What is bound by the table of its chunks' addresses: a chunk's size.
        pub trait Chunks: Reached {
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

        impl Key {
            /// Whether two keys are one: the same library, symbol and build, and the same
            /// constants under the same names, in the same order. In a const, where `==` is
            /// not; a float is the same by its bits.
            pub const fn same(&self, other: &Self) -> bool {
                const fn text(a: &str, b: &str) -> bool {
                    let (a, b) = (a.as_bytes(), b.as_bytes());
                    let mut at = 0;
                    while at < a.len() && at < b.len() && a[at] == b[at] {
                        at += 1;
                    }
                    at == a.len() && at == b.len()
                }
                #(#same)*
                text(self.library, other.library)
                    && text(self.symbol, other.symbol)
                    && self.build.same(other.build)
                    #(&& #kinds(self.#kinds, other.#kinds))*
            }
        }

        /// What the device's compiler built for one build: each key the build's instances
        /// launch, and what it built from that key. The build's script writes the type that
        /// implements it, from the keys rustc evaluated.
        pub trait Built {
            const KERNELS: &'static [(Key, crate::launch::Library)];
        }

        /// What the build `B` holds for each of an instantiation's launches, and nothing for a
        /// launch the instantiation does not run. Evaluated in a const, an instantiation that
        /// runs a launch the build compiled nothing for fails the build: it is not one of the
        /// build's.
        ///
        /// A launch's key is sought first among those its instantiation's earlier launches
        /// found, in the order they were: its layers launch the same few kernels over, and
        /// the build holds those of every instantiation.
        pub const fn built<B: Built, const N: usize>(
            launches: &[(bool, Key); N],
        ) -> [crate::launch::Library; N] {
            let mut built = [crate::launch::Library::NONE; N];
            // Where in the build's keys each distinct key found so far is.
            let (mut found, mut distinct) = ([0usize; N], 0);
            let mut launch = 0;
            while launch < N {
                if launches[launch].0 {
                    let key = &launches[launch].1;
                    let mut seen = 0;
                    while seen < distinct && !B::KERNELS[found[seen]].0.same(key) {
                        seen += 1;
                    }
                    if seen == distinct {
                        let mut at = 0;
                        while at < B::KERNELS.len() && !B::KERNELS[at].0.same(key) {
                            at += 1;
                        }
                        assert!(
                            at < B::KERNELS.len(),
                            "the build compiled nothing for a launch of this instantiation: it \
                             is not one the build names",
                        );
                        found[distinct] = at;
                        distinct += 1;
                    }
                    built[launch] = B::KERNELS[found[seen]].1;
                }
                launch += 1;
            }
            built
        }

        /// What an inference's kinds are woven with at one point: each kind's facts.
        /// `Whole` is it at the point's `Whole`, all there is of each axis that counts part
        /// of another. No kernel is picked or built by such an axis, so the kernels of a
        /// step and where its values lie are those of `Whole`, worked out once for every
        /// point that has it.
        pub trait Weave {
            type Whole: Weave<Whole = Self::Whole>;
        }

        /// One inference at one checkpoint, quant, point of the workload and device: what a
        /// worker holds for it, and the one call that runs a step of it. `infer!` implements
        /// it, so a worker is generic over it and names no arch.
        pub trait Inference:
            Holds<Self::Region> + Holds<Self::Answer> + Holds<Self::Weights>
        {
            /// The point of the workload it runs a step at.
            type Point: crate::Workload;
            /// Its one region: where its forward's and its output's values lie, but those
            /// a step returns. Its kernels alone read and write it.
            type Region;
            /// The buffer of what a step returns, which the host reads: each value its
            /// output returns lies there.
            type Answer;
            /// Its weights' one buffer.
            type Weights;
            /// What its kinds are woven with: each kind's facts, from its checkpoint and its
            /// point.
            type Woven;
            /// The states it keeps from step to step, held: the same type at every rung of
            /// a step, so the rungs of one build step one pool.
            type Kept;
            /// The kinds of a step's values it takes, held: each kind's buffers are its
            /// `AsRef` and `AsMut`, so what writes a step's values names the kinds it writes
            /// and no field.
            type Held;
            /// What it returns, which lies in its answer: the one value, or each of several.
            type Returns;
            /// What the host reads of a step: each value its output returns, under the
            /// value's name, where the kernels wrote it.
            type Returned<'r>;
            /// Why a checkpoint is not its weights.
            type Refused: ::core::error::Error + Send + Sync + 'static;

            /// How many launches its forward runs: the first of a step's pipelines.
            const FORWARD: usize;
            /// Every launch of its forward, then of its output, in order: whether it runs,
            /// and what the device's compiler builds it from.
            const LAUNCHES: [&'static [(bool, Key)]; 2];

            /// Whether a `config.json` read at run time is this inference's: it states, as
            /// the checkpoint's own config does, each field the inference reads of a
            /// checkpoint, and it states the quant. What loads a checkpoint matches its
            /// config against the build's instantiations by this.
            fn is(config: &::serde_json::Value) -> bool;

            /// What the build `B` holds for each launch of `LAUNCHES`, read in a const: an
            /// inference the build does not name does not build.
            fn built<B: Built>() -> [&'static [crate::launch::Library]; 2];

            /// The size of what it keeps from step to step: what the pool holds.
            const KEPT: crate::launch::Bytes;

            /// Hold what it keeps from step to step on a device, the rows held before any
            /// step placed.
            fn keep(gpu: &mut crate::launch::Gpu)
            -> Result<Self::Kept, crate::launch::Failure>;

            /// Place the rows a step reaches of what is kept, where they are not placed:
            /// every row before `through`, of the rows held for every sequence. What a step
            /// names is placed before the step is handed to the device.
            fn reach(
                gpu: &mut crate::launch::Gpu,
                kept: &mut Self::Kept,
                through: crate::launch::Reach,
            ) -> Result<(), crate::launch::Failure>;

            /// Hold the buffers of a step's values on a device.
            fn hold(gpu: &crate::launch::Gpu) -> Result<Self::Held, crate::launch::Failure>;

            /// Load a checkpoint from its files, each a safetensors file, into the weights'
            /// buffer: the one door its tensors come through.
            fn load<Files: Stored>(
                files: &[Files],
                into: &mut crate::launch::Buffer<Self::Weights>,
            ) -> Result<(), Self::Refused>;

            /// What the step last launched with `answer` returned.
            fn returned(answer: &crate::launch::Buffer<Self::Answer>) -> Self::Returned<'_>;

            /// One step: the forward's launches, then the output's, over the pipelines of
            /// the launches that run. Its values lie in `region`, whatever holds it, and
            /// what it returns in `answer`.
            fn step<RegionHeld: crate::launch::Holding<Self::Region>>(
                on: &mut crate::launch::Launcher<'_>,
                pipelines: &[crate::launch::Pipeline],
                region: &mut RegionHeld,
                answer: &mut crate::launch::Buffer<Self::Answer>,
                weights: &crate::launch::Buffer<Self::Weights>,
                kept: &Self::Kept,
                held: &Self::Held,
            );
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

            fn is(#(#met: #of_ty),*) -> bool {
                true #(&& #of == #met)*
            }
        }
    })
}
