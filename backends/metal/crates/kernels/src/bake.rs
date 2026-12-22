// SPDX-License-Identifier: Apache-2.0
//! The bake: each kernel a build's instances launch, compiled with its constants compiled in
//! ([`bake`]). A [`Key`] names the kernel: its library (a shader of `shaders/` that includes
//! `baked.h`), its symbol there, and its constants under the names the shader reads them by.
//! `xcrun metal -c` then `xcrun metallib`, one compile a batch of a library's kernels.
//!
//! Panics on `xcrun` failure: a kernel that does not compile is a build error.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;
use scratchy_inference::kernel::{Compiled, Key};

/// A library whose kernels compile only in the bake.
struct BakedLibrary {
    name: &'static str,
    /// Whether it reaches MPP: it compiles with [`MPP_FLAGS`].
    mpp: bool,
}

include!(concat!(env!("OUT_DIR"), "/baked_shaders_generated.rs"));

/// Per-call sequence, so concurrent compiles in one process (a build script's fan-out shares one
/// `std::process::id()`) get distinct temp dirs and never clobber or delete each other's files.
static SEQ: AtomicU64 = AtomicU64::new(0);

/// FNV-1a over `parts`, each closed by a separator so `["ab", "c"]` and `["a", "bc"]` differ.
fn fnv<'a>(parts: impl IntoIterator<Item = &'a [u8]>) -> u64 {
    parts.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, part| {
        let h = (part.iter()).fold(h, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
        (h ^ 0xff).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The hash of every [`BAKED_SOURCES`] file, path and text.
fn sources_hash() -> u64 {
    static HASH: OnceLock<u64> = OnceLock::new();
    *HASH.get_or_init(|| {
        fnv(BAKED_SOURCES
            .iter()
            .flat_map(|(p, t)| [p.as_bytes(), t.as_bytes()]))
    })
}

/// Every [`BAKED_SOURCES`] file at its path, written once per process — under the build's
/// `OUT_DIR` in a build, else the temp dir — and named by their [`sources_hash`]: every bake
/// compile includes from it.
fn baked_sources() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let root = std::env::var_os("OUT_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        let dir = root.join(format!("metal-bake/src-{:016x}", sources_hash()));
        write_missing(&dir, BAKED_SOURCES);
        dir
    })
}

/// Write each of `sources` that is missing under `dir`. The OS can purge one old file from a temp
/// dir that stays, so each file is checked, not the dir. A temp name and a rename mean another
/// process reads a whole file or none, and two writers write the same bytes.
fn write_missing(dir: &Path, sources: &[(&str, &str)]) {
    for (path, text) in sources {
        let path = dir.join(path);
        if path.exists() {
            continue;
        }
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!("{}.{seq}.tmp", std::process::id()));
        std::fs::create_dir_all(path.parent().expect("a source's dir"))
            .and_then(|()| std::fs::write(&tmp, text))
            .and_then(|()| std::fs::rename(&tmp, &path))
            .unwrap_or_else(|e| panic!("bake: write {}: {e}", path.display()));
    }
}

/// Compile `source` — including from [`baked_sources`] — with `flags` to a metallib; empty on a
/// host with no Metal toolchain.
fn compile_metallib(name: &str, source: &str, flags: &[&str]) -> Vec<u8> {
    if !cfg!(target_os = "macos") {
        return Vec::new();
    }
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("scratchy-bake-{name}-{pid}-{seq}"));
    std::fs::create_dir_all(&tmp_dir)
        .and_then(|()| std::fs::write(tmp_dir.join(format!("{name}.metal")), source))
        .unwrap_or_else(|e| panic!("bake: write {}: {e}", tmp_dir.display()));
    // The compiler runs INSIDE `tmp_dir` on BARE file names and without `-frecord-sources`, whose
    // source archive records the working directory: no build-specific path reaches the bytes, so
    // identical inputs bake identical metallibs.
    let run = |tool: &str, args: &[&str]| {
        let status = Command::new("xcrun")
            .current_dir(&tmp_dir)
            .args(["-sdk", "macosx", tool])
            .args(args)
            .status()
            .unwrap_or_else(|e| panic!("bake: spawn xcrun {tool}: {e}"));
        assert!(
            status.success(),
            "bake: `xcrun {tool}` failed for `{name}` (in {tmp_dir:?})"
        );
    };
    let include = baked_sources().to_str().expect("a UTF-8 bake source dir");
    let (src, air) = (format!("{name}.metal"), format!("{name}.air"));
    let lib = format!("{name}.metallib");
    let mut args = vec!["-O3", "-c", "-I", include];
    args.extend(flags);
    args.extend([src.as_str(), "-o", air.as_str()]);
    run("metal", &args);
    run("metallib", &[air.as_str(), "-o", lib.as_str()]);
    let bytes = std::fs::read(tmp_dir.join(&lib))
        .unwrap_or_else(|e| panic!("bake: read {}: {e}", tmp_dir.join(&lib).display()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    bytes
}

/// One kernel [`bake`] compiled: the metallib holding it — its batch's — and its name there.
#[derive(Clone)]
pub struct Baked {
    pub metallib: Arc<[u8]>,
    pub entry: String,
}

/// Kernels one bake compile holds at most. A compile starts the compiler and reads the shader's
/// headers once for all of its kernels — a kernel alone costs ~40 ms, one of a batch a few — and a
/// library's batches still spread over the cores.
const BATCH: usize = 32;

/// Compile the kernel each of `keys` names — its symbol of its library, with the key's constants
/// as `constexpr`s (`shaders/baked.h`) — and return each key's, in order. One compile per batch:
/// up to [`BATCH`] kernels of one library, in the order of their constants, each in its own
/// namespace. The batches are a function of the key set alone, so the same keys bake the same
/// metallibs; they compile in parallel, each once per process.
pub fn bake(keys: &[Key]) -> Vec<Baked> {
    type Cell = Arc<OnceLock<Arc<[u8]>>>;
    static BAKED: OnceLock<Mutex<HashMap<u64, Cell>>> = OnceLock::new();
    let named: Vec<Named> = keys.iter().map(Named::of).collect();
    let mut order = named.clone();
    order.sort();
    order.dedup();
    let runs = order.chunk_by(|a, b| a.library == b.library);
    let batches: Vec<&[Named]> = runs.flat_map(|r| r.chunks(BATCH)).collect();
    let baked: Vec<Vec<(&Named, Baked)>> = (batches.par_iter())
        .map(|batch| {
            let library = batch[0].library;
            let lib = (BAKED_LIBRARIES.iter().find(|l| l.name == library))
                .unwrap_or_else(|| panic!("bake: `{library}` is not a shader that is baked"));
            let source = batch_source(library, batch);
            let mut flags = vec!["-Wno-modules-import-nested-redundant"];
            flags.extend(MPP_FLAGS.iter().copied().filter(|_| lib.mpp));
            let inputs = [toolchain(), &source, &format!("{:016x}", sources_hash())];
            let hash = fnv(inputs
                .into_iter()
                .chain(flags.iter().copied())
                .map(str::as_bytes));
            let cell = (BAKED.get_or_init(Mutex::default).lock())
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .entry(hash)
                .or_default()
                .clone();
            let metallib = cell.get_or_init(|| kept_compile(hash, library, &source, &flags).into());
            let entries = batch.iter().enumerate().map(|(i, kernel)| {
                let entry = format!("k{i}::{}", kernel.symbol);
                let named = metallib.windows(entry.len()).any(|w| w == entry.as_bytes());
                assert!(
                    named || metallib.is_empty(),
                    "bake: no instantiation of `{library}.metal` is named `{entry}`"
                );
                let metallib = metallib.clone();
                (kernel, Baked { metallib, entry })
            });
            entries.collect()
        })
        .collect();
    let by_kernel: HashMap<&Named, Baked> = baked.into_iter().flatten().collect();
    named
        .iter()
        .map(|kernel| by_kernel[kernel].clone())
        .collect()
}

/// The macros `baked.h` reads for one kernel, by name: each of its constants' value and set flag,
/// and the kernel's own flag.
type Macros = Vec<(String, String)>;

/// One kernel as a compile names it: a library's kernels compile in the order of their macros.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Named {
    library: &'static str,
    macros: Macros,
    symbol: &'static str,
}

impl Named {
    fn of(key: &Key) -> Self {
        let set = || "~, 1".to_owned();
        let constants = key.constants.iter().flat_map(|c| {
            let name = c.name;
            [
                (format!("SCRATCHY_CONSTANT_{name}"), literal(name, c.value)),
                (format!("SCRATCHY_SET_{name}"), set()),
            ]
        });
        let kernel = (format!("SCRATCHY_KERNEL_{}", key.symbol), set());
        Self {
            library: key.library,
            macros: constants.chain([kernel]).collect(),
            symbol: key.symbol,
        }
    }
}

/// The constant `name`'s `value` as an MSL literal of its kind; a float as its shortest
/// round-trip decimal at the width the shader holds it in, which the compiler reads back to the
/// same bits.
fn literal(name: &str, value: Compiled) -> String {
    match value {
        Compiled::Uint(n) => {
            let n = u32::try_from(n)
                .unwrap_or_else(|_| panic!("bake: `{name}` is {n}, past a shader's `uint`"));
            format!("{n}u")
        }
        Compiled::Int(n) => {
            let n = i32::try_from(n)
                .unwrap_or_else(|_| panic!("bake: `{name}` is {n}, outside a shader's `int`"));
            format!("({n})")
        }
        Compiled::Float(f) => {
            let f = f as f32;
            assert!(f.is_finite(), "bake: `{name}` is {f}");
            format!("({f:e}f)")
        }
        Compiled::Bool(b) => b.to_string(),
    }
}

/// One bake compile of `library`'s kernels `batch`: the guarded headers its shader reaches, once,
/// then per kernel `i` its macros defined around the shader, included in namespace `k<i>`.
fn batch_source(library: &str, batch: &[Named]) -> String {
    let mut source: String = guarded_headers(library)
        .iter()
        .map(|h| format!("#include {h}\n"))
        .collect();
    for (i, Named { macros, .. }) in batch.iter().enumerate() {
        source.extend(
            macros
                .iter()
                .map(|(name, value)| format!("#define {name} {value}\n")),
        );
        source += &format!(
            "#define SCRATCHY_NS k{i}\nnamespace SCRATCHY_NS {{\n#include \"{library}.metal\"\n}}\n\
             #undef SCRATCHY_NS\n"
        );
        source.extend(macros.iter().map(|(name, _)| format!("#undef {name}\n")));
    }
    source
}

/// The `#pragma once` headers `library`'s shader reaches through its includes, in the order a
/// compile first reads them. A batch includes them ahead of its kernels, so each kernel's namespace
/// re-reads only the shader and the unguarded headers that declare its constants (`baked.h`).
fn guarded_headers(library: &str) -> Vec<String> {
    let text = |path: &str| {
        BAKED_SOURCES
            .iter()
            .find(|(p, _)| *p == path)
            .map(|(_, t)| *t)
    };
    fn walk(
        text: &impl Fn(&str) -> Option<&'static str>,
        path: &str,
        seen: &mut std::collections::HashSet<String>,
        out: &mut Vec<String>,
    ) {
        let dir = Path::new(path).parent().unwrap_or(Path::new(""));
        let includes = text(path).into_iter().flat_map(str::lines);
        for inc in includes.filter_map(|l| l.trim_start().strip_prefix("#include")) {
            let inc = inc.trim();
            if let Some(system) = inc.strip_prefix('<') {
                let header = format!("<{}>", system.split('>').next().unwrap_or_default());
                if seen.insert(header.clone()) {
                    out.push(header);
                }
                continue;
            }
            let name = inc
                .trim_start_matches('"')
                .split('"')
                .next()
                .unwrap_or_default();
            let beside = dir.join(name).to_string_lossy().into_owned();
            let path = if text(&beside).is_some() {
                beside
            } else {
                name.to_owned()
            };
            if !seen.insert(path.clone()) {
                continue;
            }
            walk(text, &path, seen, out);
            if text(&path).is_some_and(|t| t.contains("#pragma once")) {
                out.push(format!("\"{path}\""));
            }
        }
    }
    let mut out = Vec::new();
    walk(
        &text,
        &format!("{library}.metal"),
        &mut Default::default(),
        &mut out,
    );
    out
}

/// A build's metallibs as its binary holds them: one dictionary, trained on them all, and each
/// metallib's zstd frame against it.
pub struct Packed {
    pub dictionary: Vec<u8>,
    pub frames: Vec<Vec<u8>>,
}

/// The dictionary [`pack`] trains holds at most this much: the bytes a build's metallibs share.
const DICTIONARY: usize = 1 << 20;

/// The samples [`pack`] trains on are the metallibs cut to this size, so one metallib alone is
/// samples enough.
const SAMPLE: usize = 4 << 10;

/// The zstd level [`pack`] compresses at: the dictionary carries the shared bytes, and higher
/// levels save under a fifth more for several times the build time.
const LEVEL: i32 = 3;

/// `metallibs`, packed ([`Packed`]). Training on too few bytes for a dictionary (one small
/// kernel) leaves it empty: each frame then stands alone.
pub fn pack(metallibs: &[&[u8]]) -> Packed {
    let all = metallibs.concat();
    let samples: Vec<usize> = all.chunks(SAMPLE).map(<[u8]>::len).collect();
    let dictionary = zstd::dict::from_continuous(&all, &samples, DICTIONARY).unwrap_or_default();
    let frames = (metallibs.par_iter())
        .map(|metallib| {
            zstd::bulk::Compressor::with_dictionary(LEVEL, &dictionary)
                .and_then(|mut c| c.compress(metallib))
                .unwrap_or_else(|e| panic!("bake: compress a metallib: {e}"))
        })
        .collect();
    Packed { dictionary, frames }
}

/// Bake `keys` and write under `out` what the build's crate includes: each metallib's frame and
/// their dictionary (`metal-bake/`), and `kernels.rs`, which declares `Kernels`, the build's
/// [`Table`](crate::table::Table) from each distinct key to the metallib that holds its kernel.
/// The crate includes it with `include!(concat!(env!("OUT_DIR"), "/kernels.rs"))`.
pub fn write(keys: &[Key], out: &Path) {
    let mut distinct: Vec<Key> = Vec::new();
    for key in keys {
        if !distinct.iter().any(|seen| seen.same(key)) {
            distinct.push(*key);
        }
    }
    let baked = bake(&distinct);
    let mut metallibs: Vec<&Arc<[u8]>> = Vec::new();
    for kernel in &baked {
        if !metallibs.iter().any(|m| Arc::ptr_eq(m, &kernel.metallib)) {
            metallibs.push(&kernel.metallib);
        }
    }
    let packed = pack(&metallibs.iter().map(|m| &***m).collect::<Vec<_>>());
    let dir = out.join("metal-bake");
    // A file named by its bytes, as the expression that includes it.
    let file = |bytes: &[u8], extension: &str| {
        let name = format!("{:016x}-{}.{extension}", fnv([bytes]), bytes.len());
        keep(&dir.join(&name), bytes);
        format!("include_bytes!(concat!(env!(\"OUT_DIR\"), \"/metal-bake/{name}\"))")
    };
    let (kernel, table) = (
        "::scratchy_inference::kernel",
        "::scratchy_target_metal_kernels::table",
    );
    let mut source = format!(
        "// Written by the bake: the kernels this build's instances launch.\n\n\
         const DICTIONARY: &[u8] = {};\n",
        file(&packed.dictionary, "dict")
    );
    for (i, (metallib, frame)) in metallibs.iter().zip(&packed.frames).enumerate() {
        source += &format!(
            "static M{i}: {table}::Metallib = {table}::Metallib {{ frame: {}, dictionary: \
             DICTIONARY, len: ::scratchy_inference::state::Bytes::new({}) }};\n",
            file(frame, "metallib.zst"),
            metallib.len()
        );
    }
    source += &format!(
        "\n/// The kernels this build compiled.\npub struct Kernels;\n\n\
         impl {table}::Table for Kernels {{\n    const KERNELS: &'static [{table}::Embedded] = &[\n"
    );
    for (key, compiled) in distinct.iter().zip(&baked) {
        let constants: String = (key.constants.iter())
            .map(|c| {
                let value = match c.value {
                    Compiled::Uint(n) => format!("Uint({n})"),
                    Compiled::Int(n) => format!("Int({n})"),
                    Compiled::Float(f) => format!("Float(f64::from_bits({}))", f.to_bits()),
                    Compiled::Bool(b) => format!("Bool({b})"),
                };
                format!(
                    "{kernel}::Constant {{ name: {:?}, value: {kernel}::Compiled::{value} }}, ",
                    c.name
                )
            })
            .collect();
        let unset: String = (key.unset.iter())
            .map(|u| {
                format!(
                    "{kernel}::Unset {{ name: {:?}, kind: {kernel}::Kind::{:?} }}, ",
                    u.name, u.kind
                )
            })
            .collect();
        let metallib = (metallibs
            .iter()
            .position(|m| Arc::ptr_eq(m, &compiled.metallib)))
        .expect("each kernel's metallib is one of the build's");
        source += &format!(
            "        {table}::Embedded {{ key: {kernel}::Key {{ library: {:?}, symbol: {:?}, \
             constants: &[{constants}], unset: &[{unset}] }}, metallib: &M{metallib}, entry: {:?} \
             }},\n",
            key.library, key.symbol, compiled.entry
        );
    }
    source += "    ];\n}\n";
    let path = out.join("kernels.rs");
    if std::fs::read_to_string(&path).is_ok_and(|kept| kept == source) {
        return;
    }
    keep(&path, source.as_bytes());
}

/// Write `bytes` at `path`, whole: under a name of this process's own first, then renamed, so
/// another process reads a whole file or none.
fn keep(path: &Path, bytes: &[u8]) {
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("{}.{seq}.tmp", std::process::id()));
    std::fs::create_dir_all(path.parent().expect("a file's dir"))
        .and_then(|()| std::fs::write(&tmp, bytes))
        .and_then(|()| std::fs::rename(&tmp, path))
        .unwrap_or_else(|e| panic!("bake: keep {}: {e}", path.display()));
}

/// The Metal toolchain's identity — the compiler's `--version` and the SDK version — read once per
/// process: part of every kept compile's key, so an Xcode or SDK update recompiles.
fn toolchain() -> &'static str {
    static TOOLCHAIN: OnceLock<String> = OnceLock::new();
    TOOLCHAIN.get_or_init(|| {
        let run = |args: &[&str]| match Command::new("xcrun").args(args).output() {
            Ok(out) => String::from_utf8_lossy(&out.stdout).into_owned(),
            Err(e) => format!("xcrun {args:?}: {e}"),
        };
        run(&["-sdk", "macosx", "metal", "--version"])
            + &run(&["-sdk", "macosx", "--show-sdk-version"])
    })
}

/// The compile of `source` with `flags`, whose inputs hash to `hash`. In a build (`OUT_DIR`) it is
/// kept beside the build's other outputs under that hash — of every input: the Metal toolchain,
/// the source, its flags and every file it can include — so a build that changed none of them
/// reads it back instead of compiling it again.
fn kept_compile(hash: u64, library: &str, source: &str, flags: &[&str]) -> Vec<u8> {
    let kept = std::env::var_os("OUT_DIR")
        .map(|out| Path::new(&out).join(format!("metal-bake/batch-{hash:016x}.metallib")));
    if let Some(bytes) = kept.as_ref().and_then(|path| std::fs::read(path).ok()) {
        return bytes;
    }
    // Not `<library>.metal`: the source includes that file, and would find itself first.
    let bytes = compile_metallib(&format!("{library}-batch"), source, flags);
    if let Some(path) = kept {
        keep(&path, &bytes);
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::{pack, write_missing};

    /// A source the OS purged from a cache dir that stays is written again.
    #[test]
    fn write_missing_rewrites_a_purged_source() {
        let dir = std::env::temp_dir().join(format!("metal-bake-test-{}", std::process::id()));
        let sources = [("baked.h", "a"), ("sub/x.h", "b")];
        write_missing(&dir, &sources);
        std::fs::remove_file(dir.join("baked.h")).unwrap();
        write_missing(&dir, &sources);
        let read = |p: &str| std::fs::read_to_string(dir.join(p)).unwrap();
        assert_eq!((read("baked.h"), read("sub/x.h")), ("a".into(), "b".into()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Each of `metallibs`, packed then decompressed, and the packed size.
    fn round_trip(metallibs: &[&[u8]]) -> (usize, Vec<Vec<u8>>) {
        let packed = pack(metallibs);
        let size = packed.dictionary.len() + packed.frames.iter().map(Vec::len).sum::<usize>();
        let mut reader = zstd::bulk::Decompressor::with_dictionary(&packed.dictionary).unwrap();
        let bytes = (metallibs.iter().zip(&packed.frames))
            .map(|(m, frame)| reader.decompress(frame, m.len()).unwrap())
            .collect();
        (size, bytes)
    }

    /// Kernels specialized on different constants: one body, a few bytes apart.
    #[test]
    fn near_copies_pack_to_about_one_and_decompress_exactly() {
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        let body: Vec<u8> = (0..64 << 10)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        let copies: Vec<Vec<u8>> = (0..16u8)
            .map(|i| {
                let mut copy = body.clone();
                for at in [100, 9_000, 40_000] {
                    copy[at] = i;
                }
                copy
            })
            .collect();
        let metallibs: Vec<&[u8]> = copies.iter().map(Vec::as_slice).collect();
        let (size, bytes) = round_trip(&metallibs);
        assert!(bytes.iter().map(|b| &**b).eq(metallibs.iter().copied()));
        assert!(
            size < 2 * body.len(),
            "16 near-copies of {} bytes packed to {size}",
            body.len()
        );
    }

    /// Too few bytes to train on: no dictionary, and the frame stands alone.
    #[test]
    fn one_small_metallib_packs_without_a_dictionary() {
        let metallib: &[u8] = b"a kernel test's one small metallib";
        assert!(pack(&[metallib]).dictionary.is_empty());
        let (_, bytes) = round_trip(&[metallib]);
        assert_eq!(&*bytes[0], metallib);
    }
}
