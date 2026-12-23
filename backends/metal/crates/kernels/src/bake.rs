// SPDX-License-Identifier: Apache-2.0
//! The bake: the kernel a [`Key`] names, compiled with the key's constants compiled in
//! ([`bake`]). `xcrun metal -c` on the key's shader, each constant defined under the name
//! `shaders/baked.h` reads it by, then `xcrun metallib`: one metallib a key, holding its kernel
//! under its symbol.
//!
//! A key comes from a `kernel!` declaration at one use, so the Metal compiler checks every
//! instance: a constant the shader reads and the declaration does not state, or a symbol the
//! shader does not instantiate, fails here.
//!
//! A build's script bakes the keys its instances launch and writes the build's table
//! ([`write`]): the [`Built`](crate::Built) its crate includes, from each key to its metallib,
//! which an instantiation reads in a const.

use std::fmt::Write;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use crate::Key;

/// Why a key did not bake.
#[derive(Debug)]
pub enum Failure {
    /// A constant has no literal in the shading language: past a `uint` or an `int`, or not a
    /// finite `float`.
    Constant { name: &'static str },
    /// The compiler did not start.
    Toolchain,
    /// The shader did not compile with the key's constants.
    Compile,
    /// The compiled shader did not link into a metallib, or the metallib was not read back.
    Link,
    /// The metallib holds no kernel under the key's symbol.
    Symbol,
}

/// The shaders a key's library is one of.
const SHADERS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders");

/// A compile's place among its process's: two compiles never share a file.
static COMPILES: AtomicU64 = AtomicU64::new(0);

/// `-D<name>=<value>`.
fn defined(name: &str, value: &str) -> String {
    format!("-D{name}={value}")
}

/// What `baked.h` reads for a constant `name` of `literal`: its value, and that it is set.
fn constant(name: &str, literal: String) -> [String; 2] {
    [
        defined(&format!("SCRATCHY_CONSTANT_{name}"), &literal),
        defined(&format!("SCRATCHY_SET_{name}"), "~, 1"),
    ]
}

/// What a library that reaches Metal Performance Primitives is compiled with, and none for
/// one built plainly. On SDK 26.5 the offline compiler miscompiles `matmul2d` (each call
/// reduces half its K) below a deployment target of 26.2 (MLX issue #3586, fixed by its PR
/// #3622), so these libraries are built for 26.2, in the safe math mode and at the language
/// version mlx compiles them at; a metallib built for a newer OS does not load on an older
/// one. A shader that includes the primitives refuses to compile without `SCRATCHY_MPP`.
fn primitives(build: crate::launch::Build) -> impl Iterator<Item = &'static str> {
    [
        "-fno-fast-math",
        "-mmacosx-version-min=26.2",
        "-std=metal4.0",
        "-DSCRATCHY_MPP=1",
    ]
    .into_iter()
    .filter(move |_| build == crate::launch::Build::PRIMITIVES)
}

/// Each of `key`'s constants as the compiler is told it. A float is its shortest round-trip
/// decimal at the width the shader holds it in, which the compiler reads back to the same bits.
fn constants(key: &Key) -> Result<Vec<String>, Failure> {
    let mut flags = Vec::new();
    for &(name, value) in key.uints {
        let value = u32::try_from(value).map_err(|_| Failure::Constant { name })?;
        flags.extend(constant(name, format!("{value}u")));
    }
    for &(name, value) in key.ulongs {
        flags.extend(constant(name, format!("{value}ul")));
    }
    for &(name, value) in key.ints {
        let value = i32::try_from(value).map_err(|_| Failure::Constant { name })?;
        flags.extend(constant(name, format!("({value})")));
    }
    for &(name, value) in key.floats {
        let value = value as f32;
        if !value.is_finite() {
            return Err(Failure::Constant { name });
        }
        flags.extend(constant(name, format!("({value:e}f)")));
    }
    for &(name, value) in key.bools {
        flags.extend(constant(name, value.to_string()));
    }
    Ok(flags)
}

/// Whether `metallib` holds a function named `symbol`: a metallib names each function in a
/// `NAME` record, the name's length with its terminator and then the name.
fn names(metallib: &[u8], symbol: &str) -> bool {
    let Ok(len) = u16::try_from(symbol.len() + 1) else {
        return false;
    };
    let record = [b"NAME", &len.to_le_bytes()[..], symbol.as_bytes(), &[0]].concat();
    metallib.windows(record.len()).any(|w| w == record)
}

/// The metallib of the kernel `key` names, compiled in `scratch`, a directory that exists.
///
/// The compiler runs inside the shaders on the library's bare file name, so no path of this
/// build reaches the bytes: the same key bakes the same metallib.
pub fn bake(key: &Key, scratch: &Path) -> Result<Vec<u8>, Failure> {
    let compile = COMPILES.fetch_add(1, Ordering::Relaxed);
    let stem = format!("{}-{}-{compile}", key.library, std::process::id());
    let (air, lib) = (
        scratch.join(format!("{stem}.air")),
        scratch.join(format!("{stem}.metallib")),
    );
    let ran = |failure: Failure, command: &mut Command| match command.current_dir(SHADERS).status()
    {
        Ok(status) if status.success() => Ok(()),
        Ok(_) => Err(failure),
        Err(_) => Err(Failure::Toolchain),
    };
    ran(
        Failure::Compile,
        Command::new("xcrun")
            .args(["-sdk", "macosx", "metal", "-O3", "-c", "-I", "."])
            .arg("-Wno-modules-import-nested-redundant")
            .args(primitives(key.build))
            .args(constants(key)?)
            .arg(defined(&format!("SCRATCHY_KERNEL_{}", key.symbol), "~, 1"))
            .arg(format!("{}.metal", key.library))
            .arg("-o")
            .arg(&air),
    )?;
    ran(
        Failure::Link,
        Command::new("xcrun")
            .args(["-sdk", "macosx", "metallib"])
            .arg(&air)
            .arg("-o")
            .arg(&lib),
    )?;
    let metallib = std::fs::read(&lib).map_err(|_| Failure::Link)?;
    let _ = std::fs::remove_file(&air);
    let _ = std::fs::remove_file(&lib);
    match names(&metallib, key.symbol) {
        true => Ok(metallib),
        false => Err(Failure::Symbol),
    }
}

/// A key's constants of one kind as Rust source: each name and its value, as `value` spells it.
fn listed<T: Copy>(constants: &[(&str, T)], value: impl Fn(T) -> String) -> String {
    let each = constants
        .iter()
        .map(|&(name, v)| format!("({name:?}, {})", value(v)));
    format!("&[{}]", each.collect::<Vec<_>>().join(", "))
}

/// Bake each distinct key of `keys`, a build's launches, and write under `out` what the
/// build's crate includes: each kernel's metallib (`built/<n>.metallib`), and `built.rs`, which
/// declares `Kernels`, the build's [`Built`](crate::Built), with one `include_bytes!` a key.
/// The crate includes it with `include!(concat!(env!("OUT_DIR"), "/built.rs"))`.
///
/// It returns the keys that did not bake, each with why: the table is written when there are
/// none.
pub fn write(keys: &[Key], out: &Path) -> std::io::Result<Vec<(Key, Failure)>> {
    let mut distinct: Vec<Key> = Vec::new();
    for key in keys {
        if !distinct.iter().any(|seen| seen.same(key)) {
            distinct.push(*key);
        }
    }
    let dir = out.join("built");
    std::fs::create_dir_all(&dir)?;
    let baked: Vec<Result<Vec<u8>, Failure>> =
        distinct.par_iter().map(|key| bake(key, &dir)).collect();
    let mut refused = Vec::new();
    for (at, (key, baked)) in distinct.iter().zip(baked).enumerate() {
        match baked {
            Ok(metallib) => std::fs::write(dir.join(format!("{at}.metallib")), metallib)?,
            Err(failure) => refused.push((*key, failure)),
        }
    }
    if !refused.is_empty() {
        return Ok(refused);
    }

    let kernels = "::scratchy_target_metal_kernels";
    let mut source = format!(
        "// Written by the build's script: what the Metal compiler built for each key this \
         build's\n// instances launch.\n\n/// The kernels this build compiled.\npub struct \
         Kernels;\n\nimpl {kernels}::Built for Kernels {{\n    const KERNELS: &'static \
         [({kernels}::Key, {kernels}::launch::Library)] = &[\n"
    );
    for (at, key) in distinct.iter().enumerate() {
        let build = match key.build == crate::launch::Build::PRIMITIVES {
            true => "PRIMITIVES",
            false => "PLAIN",
        };
        let _ = writeln!(
            source,
            "        ({kernels}::Key {{ library: {:?}, symbol: {:?}, uints: {}, ulongs: {}, \
             ints: {}, floats: {}, bools: {}, build: {kernels}::launch::Build::{build} }}, \
             {kernels}::launch::Library::new(include_bytes!(concat!(env!(\"OUT_DIR\"), \
             \"/built/{at}.metallib\")))),",
            key.library,
            key.symbol,
            listed(key.uints, |v| v.to_string()),
            listed(key.ulongs, |v| v.to_string()),
            listed(key.ints, |v| v.to_string()),
            listed(key.floats, |v| format!(
                "f64::from_bits({:#x})",
                v.to_bits()
            )),
            listed(key.bools, |v| v.to_string()),
        );
    }
    source += "    ];\n}\n";
    std::fs::write(out.join("built.rs"), source)?;
    Ok(refused)
}
