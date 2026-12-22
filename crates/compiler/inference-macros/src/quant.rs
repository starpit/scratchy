// SPDX-License-Identifier: Apache-2.0
//! `quant!`: the quant presets and the storage schemes as Rust types, with every implicit value
//! and every override resolved.
//!
//! - **Storages.** Each key of the schemes file is a type of the `storage` module, with one
//!   const parameter per entry of its `params`: `"mlx-affine"` is
//!   `storage::MlxAffine<const BITS: u64, const GROUP_SIZE: u64>`, `"dense"` is `storage::Dense`.
//! - **Presets.** Every `<dir>/<preset>.json` is a type under `#[cfg(feature = "<preset>")]`
//!   implementing `Quant`, which states its `scheme` whole:
//!   - `default` is the storage it names with its parameters applied (`Quant::SchemeDefault`);
//!   - an entry of `overrides` or `modules` is the storage it states, with what it omits taken
//!     from the default: the default's storage where it names none, and the default's
//!     parameters where it is of the default's storage. `{"bits": 8}` over a default of
//!     `MlxAffine<4, 64>` is `MlxAffine<8, 64>`;
//!   - `Quant` has one associated type per override key and per module key any preset states. A
//!     preset that does not state a key has `storage::Unstated` there, and
//!     `storage::Or<Else>` picks the first storage stated;
//!   - `tables`, `embedding`, `norm_gain` and `kv_cache` have their implicit values where a
//!     preset omits them: dense tables, no embedding, the gain as its offset, no KV cache
//!     scheme;
//!   - each `ignore` entry any preset lists, a path suffix or a `re:<pattern>`, is an
//!     associated type of every preset: `storage::Dense` where it lists the entry, else
//!     `storage::Unstated`, so `storage::Or` reads an ignore before an override before the
//!     default.
//! - **Dense.** `Dense` is the quant of a checkpoint no preset applies to: it states no scheme,
//!   so every weight is `storage::Dense` and every implicit value holds.
//! - **`quantization_config`**, the block a checkpoint states in its own `config.json`: each
//!   number and boolean is a const of that preset's own type.
//!
//! The rules are the scheme's own (`presets/README.md`): an unknown key, a parameter the
//! storage does not declare or a value it does not allow fails the build, as do `tables`,
//! `overrides` and `modules` under a default whose codes do not pack into words.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use proc_macro2::{Ident, Literal, Span, TokenStream};
use quote::{format_ident, quote};
use serde_json::{Map, Value};
use syn::{Error, LitStr, Result};

use crate::checkpoint::{Stated, read, type_name};

type Fallible<T> = std::result::Result<T, String>;

/// The keys of a preset's `scheme`.
const SCHEME_KEYS: [&str; 10] = [
    "default",
    "experts",
    "tables",
    "embedding",
    "norm_gain",
    "overrides",
    "modules",
    "ignore",
    "sidecar",
    "kv_cache",
];

/// The keys of a storage scheme.
const STORAGE_KEYS: [&str; 5] = ["params", "codes", "scale", "offset", "act"];

/// One storage scheme: its parameters with the values each may take, and whether its codes pack
/// into words.
struct StorageScheme {
    params: Vec<(String, Vec<u64>)>,
    packs: bool,
}

type Schemes = BTreeMap<String, StorageScheme>;

fn schemes(json: &Value) -> Fallible<Schemes> {
    let obj = json.as_object().ok_or("not a JSON object")?;
    let mut out = Schemes::new();
    for (name, scheme) in obj {
        let scheme = scheme
            .as_object()
            .ok_or(format!("`{name}` is not an object"))?;
        if let Some(key) = scheme.keys().find(|k| !STORAGE_KEYS.contains(&k.as_str())) {
            return Err(format!("`{name}` has no key `{key}`"));
        }
        let mut params = Vec::new();
        for (param, allowed) in scheme
            .get("params")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            let allowed = (allowed.as_array())
                .and_then(|a| a.iter().map(Value::as_u64).collect::<Option<Vec<u64>>>())
                .ok_or(format!("`{name}.params.{param}` is not a list of integers"))?;
            params.push((param.clone(), allowed));
        }
        let packs = scheme
            .get("codes")
            .is_some_and(|codes| codes.get("word").is_some());
        out.insert(name.clone(), StorageScheme { params, packs });
    }
    Ok(out)
}

/// A storage at its parameters: a scheme name and one value per parameter the scheme declares.
#[derive(Clone)]
struct Storage {
    name: String,
    params: Vec<(String, u64)>,
}

impl Storage {
    /// The storage an entry states whole, `{"storage": <name>, <param>: <value>, …}`: the
    /// scheme's `default`, or its `sidecar`.
    fn stated(entry: &Value, what: &str, schemes: &Schemes) -> Fallible<Self> {
        let obj = entry
            .as_object()
            .ok_or(format!("`{what}` is not an object"))?;
        let name = (obj.get("storage").and_then(Value::as_str)).ok_or(format!(
            "`{what}.storage` names no storage, and inherits none"
        ))?;
        Self::with_params(obj, what, name, Vec::new(), schemes)
    }

    /// The storage an entry of `overrides` or `modules` states: its own storage and parameters,
    /// the default's where it states none of its own. A parameter is inherited only by an entry
    /// of the default's storage.
    fn entry(entry: &Value, what: &str, default: &Self, schemes: &Schemes) -> Fallible<Self> {
        let obj = entry
            .as_object()
            .ok_or(format!("`{what}` is not an object"))?;
        let name = match obj.get("storage") {
            Some(name) => name
                .as_str()
                .ok_or(format!("`{what}.storage` is not a string"))?,
            None => default.name.as_str(),
        };
        let inherited = match default.name == name {
            true => default.params.clone(),
            false => Vec::new(),
        };
        Self::with_params(obj, what, name, inherited, schemes)
    }

    /// The storage `name` at `params` with an entry's own parameters (its keys but `storage`)
    /// stated over them. Every parameter the storage declares is given, at one of the values it
    /// declares, and none other.
    fn with_params(
        obj: &Map<String, Value>,
        what: &str,
        name: &str,
        mut params: Vec<(String, u64)>,
        schemes: &Schemes,
    ) -> Fallible<Self> {
        let scheme = schemes.get(name).ok_or_else(|| {
            let known: Vec<&str> = schemes.keys().map(String::as_str).collect();
            format!(
                "`{what}` names the storage `{name}`, not one of: {}",
                known.join(", ")
            )
        })?;
        for (key, value) in obj.iter().filter(|(k, _)| *k != "storage") {
            let value = (value.as_u64()).ok_or(format!(
                "`{what}.{key}` is {value}, not an unsigned integer"
            ))?;
            match params.iter_mut().find(|(p, _)| p == key) {
                Some(slot) => slot.1 = value,
                None => params.push((key.clone(), value)),
            }
        }
        for (param, value) in &params {
            let Some((_, allowed)) = scheme.params.iter().find(|(p, _)| p == param) else {
                return Err(format!(
                    "`{what}.{param}`: `{name}` declares no such parameter"
                ));
            };
            if !allowed.contains(value) {
                return Err(format!(
                    "`{what}.{param}` is {value}; `{name}` takes one of {allowed:?}"
                ));
            }
        }
        // In the scheme's own parameter order, which is the storage type's.
        let params = (scheme.params.iter())
            .map(|(param, _)| {
                (params.iter().find(|(p, _)| p == param))
                    .cloned()
                    .ok_or(format!("`{what}` gives `{name}` no `{param}`"))
            })
            .collect::<Fallible<Vec<_>>>()?;
        Ok(Self {
            name: name.to_string(),
            params,
        })
    }

    /// Its type: `storage::<Name>`, with its parameters applied.
    fn ty(&self) -> TokenStream {
        let ident = format_ident!("{}", type_name(&self.name));
        let args = self.params.iter().map(|(_, v)| Literal::u64_unsuffixed(*v));
        match self.params.is_empty() {
            true => quote!(storage::#ident),
            false => quote!(storage::#ident<#(#args),*>),
        }
    }
}

/// A preset's `scheme`, every implicit value resolved.
struct Scheme {
    default: Storage,
    /// `tables: "quantized"`; absent, every table is dense.
    tables_quantized: bool,
    /// `embedding: true`, read only under quantized tables; absent, the embedding is not.
    embedding: bool,
    /// `norm_gain: "full"`; absent, a gain is stored as its offset.
    norm_gain_full: bool,
    /// `experts: "per_expert"`, else `"stacked"`.
    per_expert: bool,
    overrides: BTreeMap<String, Storage>,
    modules: BTreeMap<String, Storage>,
    ignore: Vec<String>,
    /// `kv_cache` is stated.
    kv_cache: bool,
    sidecar: Option<Storage>,
}

fn entries(
    obj: &Map<String, Value>,
    block: &str,
    default: &Storage,
    schemes: &Schemes,
) -> Fallible<BTreeMap<String, Storage>> {
    let Some(map) = obj.get(block) else {
        return Ok(BTreeMap::new());
    };
    let map = map
        .as_object()
        .ok_or(format!("`scheme.{block}` is not an object"))?;
    (map.iter())
        .map(|(key, entry)| {
            let what = format!("scheme.{block}.{key}");
            Ok((key.clone(), Storage::entry(entry, &what, default, schemes)?))
        })
        .collect()
}

fn scheme(root: &Value, schemes: &Schemes) -> Fallible<Scheme> {
    let obj = (root.get("scheme").and_then(Value::as_object)).ok_or("no `scheme` object")?;
    if let Some(key) = obj.keys().find(|k| !SCHEME_KEYS.contains(&k.as_str())) {
        return Err(format!("`scheme` has no key `{key}`"));
    }
    let default = obj.get("default").ok_or("`scheme.default` is missing")?;
    let default = Storage::stated(default, "scheme.default", schemes)?;

    let embedding = match obj.get("embedding") {
        None => false,
        Some(v) => v.as_bool().ok_or("`scheme.embedding` is not a boolean")?,
    };
    let tables_quantized = match (obj.get("tables"), embedding) {
        (None, false) => false,
        (None, true) => {
            return Err("`scheme.embedding` is read only under `\"tables\": \"quantized\"`".into());
        }
        (Some(v), _) if v.as_str() == Some("quantized") => true,
        (Some(v), _) => return Err(format!("`scheme.tables` is {v}, not `\"quantized\"`")),
    };
    let norm_gain_full = match obj.get("norm_gain") {
        None => false,
        Some(v) if v.as_str() == Some("full") => true,
        Some(v) => return Err(format!("`scheme.norm_gain` is {v}, not `\"full\"`")),
    };
    let per_expert = match obj.get("experts").and_then(Value::as_str) {
        Some("stacked") => false,
        Some("per_expert") => true,
        _ => return Err("`scheme.experts` is neither `\"stacked\"` nor `\"per_expert\"`".into()),
    };
    let overrides = entries(obj, "overrides", &default, schemes)?;
    let modules = entries(obj, "modules", &default, schemes)?;
    let packs = schemes.get(&default.name).is_some_and(|s| s.packs);
    if !packs && (tables_quantized || !overrides.is_empty() || !modules.is_empty()) {
        return Err(format!(
            "`tables`, `overrides` and `modules` are read only under a default whose codes pack \
             into words, and `{}`'s do not",
            default.name
        ));
    }
    let ignore = match obj.get("ignore") {
        None => Vec::new(),
        Some(v) => (v.as_array())
            .and_then(|a| a.iter().map(|e| e.as_str().map(str::to_string)).collect())
            .ok_or("`scheme.ignore` is not a list of strings")?,
    };
    let kv_cache = match obj.get("kv_cache") {
        None => false,
        Some(Value::Object(_)) => true,
        Some(_) => return Err("`scheme.kv_cache` is not an object".into()),
    };
    let sidecar = (obj.get("sidecar"))
        .map(|entry| Storage::stated(entry, "scheme.sidecar", schemes))
        .transpose()?;
    Ok(Scheme {
        default,
        tables_quantized,
        embedding,
        norm_gain_full,
        per_expert,
        overrides,
        modules,
        ignore,
        kv_cache,
        sidecar,
    })
}

/// The numbers and booleans beneath `v`, by dotted path.
fn leaves(v: &Value, path: &mut Vec<String>, out: &mut BTreeMap<String, Stated>) {
    match v {
        Value::Object(obj) => {
            for (key, inner) in obj {
                path.push(key.clone());
                leaves(inner, path, out);
                path.pop();
            }
        }
        other => {
            if let Some(stated) = Stated::of(other) {
                out.insert(path.join("."), stated);
            }
        }
    }
}

/// A path's words: split where a character is not a letter or a digit.
fn words(path: &str) -> impl Iterator<Item = &str> {
    path.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
}

fn screaming(path: &str) -> Ident {
    let name: Vec<String> = words(path).map(str::to_uppercase).collect();
    Ident::new(&name.join("_"), Span::call_site())
}

/// `quant!`'s input: the presets directory and the schemes file, each relative to the crate.
struct Input {
    dir: LitStr,
    schemes: LitStr,
}

impl syn::parse::Parse for Input {
    fn parse(input: syn::parse::ParseStream) -> Result<Self> {
        let dir = input.parse()?;
        input.parse::<syn::Token![,]>()?;
        let schemes = input.parse()?;
        Ok(Self { dir, schemes })
    }
}

/// One preset: its name, its file, its scheme and its `quantization_config`'s leaves.
struct Preset {
    stem: String,
    path: PathBuf,
    scheme: Scheme,
    config: BTreeMap<String, Stated>,
}

/// The keys any preset states in `block`, each with the associated type it becomes. Two keys
/// that would be one type fail the build.
fn keyed(
    presets: &[Preset],
    block: &str,
    prefix: &str,
    of: impl Fn(&Scheme) -> &BTreeMap<String, Storage>,
) -> Fallible<BTreeMap<String, Ident>> {
    let keys: BTreeSet<&String> = presets.iter().flat_map(|p| of(&p.scheme).keys()).collect();
    let mut out: BTreeMap<String, Ident> = BTreeMap::new();
    for key in keys {
        let ident = format_ident!("{prefix}{}", type_name(key));
        if let Some((other, _)) = out.iter().find(|(_, seen)| **seen == ident) {
            return Err(format!(
                "`scheme.{block}`: `{key}` and `{other}` are both `{ident}`"
            ));
        }
        out.insert(key.clone(), ident);
    }
    Ok(out)
}

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    let Input {
        dir: dir_name,
        schemes: schemes_name,
    } = syn::parse2(input)?;
    let fail = |msg: String| Error::new(dir_name.span(), msg);
    let manifest = std::env::var("CARGO_MANIFEST_DIR")
        .map_err(|e| fail(format!("CARGO_MANIFEST_DIR: {e}")))?;
    let dir = Path::new(&manifest).join(dir_name.value());
    let schemes_path = Path::new(&manifest).join(schemes_name.value());
    let at = |path: &Path, e: String| fail(format!("{}: {e}", path.display()));
    let schemes =
        schemes(&read(&schemes_path).map_err(&fail)?).map_err(|e| at(&schemes_path, e))?;

    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map_err(|e| fail(format!("{}: {e}", dir.display())))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    let mut presets: Vec<Preset> = Vec::new();
    for path in paths {
        let stem = (path.file_stem().and_then(|s| s.to_str()))
            .ok_or_else(|| at(&path, "not a UTF-8 file name".into()))?
            .to_string();
        let json = read(&path).map_err(&fail)?;
        let scheme = scheme(&json, &schemes).map_err(|e| at(&path, e))?;
        let mut config = BTreeMap::new();
        if let Some(block) = json.get("quantization_config") {
            leaves(
                block,
                &mut vec!["quantization_config".to_string()],
                &mut config,
            );
        }
        presets.push(Preset {
            stem,
            path,
            scheme,
            config,
        });
    }
    if presets.is_empty() {
        return Err(fail(format!("{}: no preset", dir.display())));
    }

    // What any preset states, which every preset then answers.
    let overrides = keyed(&presets, "overrides", "SchemeOverrides", |s| &s.overrides)
        .map_err(|e| at(&dir, e))?;
    let modules =
        keyed(&presets, "modules", "SchemeModules", |s| &s.modules).map_err(|e| at(&dir, e))?;
    let mut ignores: BTreeMap<String, Ident> = BTreeMap::new();
    for entry in presets.iter().flat_map(|p| &p.scheme.ignore) {
        if words(entry).next().is_none() {
            return Err(at(
                &dir,
                format!("`scheme.ignore` entry `{entry}` names nothing"),
            ));
        }
        let named: Vec<&str> = words(entry).collect();
        let ident = format_ident!("SchemeIgnore{}", type_name(&named.join("-")));
        if let Some((other, _)) = ignores
            .iter()
            .find(|(e, seen)| *e != entry && **seen == ident)
        {
            return Err(at(
                &dir,
                format!("`scheme.ignore`: `{entry}` and `{other}` are both `{ident}`"),
            ));
        }
        ignores.insert(entry.clone(), ident);
    }

    let storages = schemes.iter().map(|(name, scheme)| {
        let ident = format_ident!("{}", type_name(name));
        let names: Vec<Ident> = (scheme.params.iter())
            .map(|(param, _)| Ident::new(&param.to_uppercase(), Span::call_site()))
            .collect();
        let takes: Vec<String> = (scheme.params.iter())
            .map(|(param, allowed)| format!(" `{param}` is one of {allowed:?}."))
            .collect();
        let doc = format!("`\"{name}\"`.{}", takes.concat());
        match names.is_empty() {
            true => quote! {
                #[doc = #doc]
                pub struct #ident;
                impl<Else> Or<Else> for #ident {
                    type Out = Self;
                }
            },
            false => quote! {
                #[doc = #doc]
                pub struct #ident<#(const #names: u64),*>;
                impl<Else, #(const #names: u64),*> Or<Else> for #ident<#(#names),*> {
                    type Out = Self;
                }
            },
        }
    });

    let keyed_types = |keys: &BTreeMap<String, Ident>, block: &str| -> Vec<TokenStream> {
        (keys.iter())
            .map(|(key, ident)| {
                let doc = format!(
                    "`scheme.{block}.{key}`: the storage it states there, with what the entry \
                     omits taken from the default; `storage::Unstated` where it states none."
                );
                quote!(#[doc = #doc] type #ident;)
            })
            .collect()
    };
    let override_types = keyed_types(&overrides, "overrides");
    let module_types = keyed_types(&modules, "modules");
    let ignore_types = ignores.iter().map(|(entry, ident)| {
        let doc = match entry.strip_prefix("re:") {
            Some(pattern) => format!(
                "`scheme.ignore`'s pattern `{pattern}`: `storage::Dense` where the preset lists \
                 it, which keeps the modules whose checkpoint path it matches dense; \
                 `storage::Unstated` where it does not."
            ),
            None => format!(
                "`scheme.ignore`'s `{entry}`: `storage::Dense` where the preset lists it, which \
                 keeps the weights whose path ends with it dense; `storage::Unstated` where it \
                 does not."
            ),
        };
        quote!(#[doc = #doc] type #ident;)
    });

    let types = presets.iter().map(|preset| {
        let Preset {
            stem,
            scheme,
            config,
            ..
        } = preset;
        let ident = format_ident!("{}", type_name(stem));
        let doc = format!("`{}/{stem}.json`.", dir_name.value());
        let default = scheme.default.ty();
        let tables = match scheme.tables_quantized {
            true => quote!(scheme_tables::Quantized),
            false => quote!(scheme_tables::Dense),
        };
        let embedding = match scheme.embedding {
            true => quote!(scheme_embedding::Quantized),
            false => quote!(scheme_embedding::Dense),
        };
        let norm_gain = match scheme.norm_gain_full {
            true => quote!(scheme_norm_gain::Full),
            false => quote!(scheme_norm_gain::Offset),
        };
        let experts = match scheme.per_expert {
            true => quote!(scheme_experts::PerExpert),
            false => quote!(scheme_experts::Stacked),
        };
        let kv_cache = match scheme.kv_cache {
            true => quote!(scheme_kv_cache::Stated),
            false => quote!(scheme_kv_cache::Absent),
        };
        let or_unstated = |storage: Option<&Storage>| match storage {
            Some(storage) => storage.ty(),
            None => quote!(storage::Unstated),
        };
        let sidecar = or_unstated(scheme.sidecar.as_ref());
        let modules_map = match scheme.modules.is_empty() {
            true => quote!(scheme_modules::Absent),
            false => quote!(scheme_modules::Authoritative),
        };
        let own_overrides = overrides.iter().map(|(key, ident)| {
            let ty = or_unstated(scheme.overrides.get(key));
            quote!(type #ident = #ty;)
        });
        let own_modules = modules.iter().map(|(key, ident)| {
            let ty = or_unstated(scheme.modules.get(key));
            quote!(type #ident = #ty;)
        });
        let own_ignores =
            ignores
                .iter()
                .map(|(entry, ident)| match scheme.ignore.contains(entry) {
                    true => quote!(type #ident = storage::Dense;),
                    false => quote!(type #ident = storage::Unstated;),
                });
        let own_config = config.iter().map(|(path, v)| {
            let (ident, kind, doc) = (screaming(path), v.kind(), format!("`{path}`."));
            let (ty, lit) = (kind.ty(), v.literal(kind));
            quote!(#[doc = #doc] pub const #ident: #ty = #lit;)
        });
        quote! {
            #[doc = #doc]
            #[cfg(feature = #stem)]
            pub struct #ident;

            #[cfg(feature = #stem)]
            impl Quant for #ident {
                type SchemeDefault = #default;
                type SchemeTables = #tables;
                type SchemeEmbedding = #embedding;
                type SchemeNormGain = #norm_gain;
                type SchemeExperts = #experts;
                type SchemeKvCache = #kv_cache;
                type SchemeSidecar = #sidecar;
                type SchemeModulesMap = #modules_map;
                #(#own_overrides)*
                #(#own_modules)*
                #(#own_ignores)*
            }

            #[cfg(feature = #stem)]
            impl #ident {
                #(#own_config)*
            }
        }
    });

    let unstated = |keys: &BTreeMap<String, Ident>| -> Vec<TokenStream> {
        keys.values()
            .map(|ident| quote!(type #ident = storage::Unstated;))
            .collect()
    };
    let dense_overrides = unstated(&overrides);
    let dense_modules = unstated(&modules);
    let dense_ignores = unstated(&ignores);
    if !schemes.contains_key("dense") {
        return Err(at(
            &schemes_path,
            "no `dense` storage, which a dense checkpoint's weights take".into(),
        ));
    }

    // Every file read is a dependency of the expansion.
    let read_files = std::iter::once(&schemes_path).chain(presets.iter().map(|p| &p.path));
    let tracked = read_files.map(|path| {
        let path = path.to_string_lossy();
        quote!(
            const _: &[u8] = include_bytes!(#path);
        )
    });

    Ok(quote! {
        /// A quant preset: its `scheme`, with every implicit value and every override resolved.
        pub trait Quant {
            /// `scheme.default`: the storage of a quantized weight nothing else names.
            type SchemeDefault;
            /// `scheme.tables`: how the tables the forward gathers are stored. Dense where the
            /// preset states none.
            type SchemeTables;
            /// `scheme.embedding`: whether an untied embedding table is quantized too, under
            /// quantized tables. Dense where the preset states none.
            type SchemeEmbedding;
            /// `scheme.norm_gain`: how a zero-centered norm's gain is stored. Its offset where
            /// the preset states none.
            type SchemeNormGain;
            /// `scheme.experts`: how the exporter lays out a MoE's experts.
            type SchemeExperts;
            /// `scheme.kv_cache`: whether the checkpoint states a KV cache scheme.
            type SchemeKvCache;
            /// `scheme.sidecar`: the storage of a multi-token-prediction head's sidecar file;
            /// `storage::Unstated` where the preset states none.
            type SchemeSidecar;
            /// Whether it states `scheme.modules`, which is then authoritative: a module the
            /// map does not list is dense.
            type SchemeModulesMap;
            #(#override_types)*
            #(#module_types)*
            #(#ignore_types)*
        }

        /// How a weight is stored: the schemes, each with its parameters.
        pub mod storage {
            /// No storage: the preset states none here.
            pub struct Unstated;

            /// `Self`, or `Else` where `Self` is [`Unstated`]: the first storage stated.
            pub trait Or<Else> {
                /// The storage chosen.
                type Out;
            }

            impl<Else> Or<Else> for Unstated {
                type Out = Else;
            }

            #(#storages)*
        }

        /// The values of `scheme.tables`.
        pub mod scheme_tables {
            /// Every table the forward gathers is dense.
            pub struct Dense;
            /// The tables are stored at the scheme's storages.
            pub struct Quantized;
        }

        /// The values of `scheme.embedding`.
        pub mod scheme_embedding {
            /// An untied embedding table is dense.
            pub struct Dense;
            /// An untied embedding table is quantized too, at the scheme's storages.
            pub struct Quantized;
        }

        /// Whether a preset states `scheme.modules`.
        pub mod scheme_modules {
            /// It states no map: a weight is held by its overrides and the default.
            pub struct Absent;
            /// It states one: a module the map does not list is dense.
            pub struct Authoritative;
        }

        /// The values of `scheme.norm_gain`.
        pub mod scheme_norm_gain {
            /// The gain is stored as the model's weight, its offset from one.
            pub struct Offset;
            /// The gain is stored whole, the one already added.
            pub struct Full;
        }

        /// The values of `scheme.experts`.
        pub mod scheme_experts {
            /// Each projection's experts are one `[E, N, K]` tensor.
            pub struct Stacked;
            /// Each expert has its own `[N, K]` tensor.
            pub struct PerExpert;
            /// No scheme lays the experts out: the checkpoint is dense.
            pub struct Unstated;
        }

        /// The values of `scheme.kv_cache`.
        pub mod scheme_kv_cache {
            /// The checkpoint states no KV cache scheme.
            pub struct Absent;
            /// The checkpoint states one.
            pub struct Stated;
        }

        /// The quant of a checkpoint no preset applies to. It states no scheme: every weight is
        /// stored dense, as the checkpoint's own element.
        pub struct Dense;

        impl Quant for Dense {
            type SchemeDefault = storage::Dense;
            type SchemeTables = scheme_tables::Dense;
            type SchemeEmbedding = scheme_embedding::Dense;
            type SchemeNormGain = scheme_norm_gain::Offset;
            type SchemeExperts = scheme_experts::Unstated;
            type SchemeKvCache = scheme_kv_cache::Absent;
            type SchemeSidecar = storage::Unstated;
            type SchemeModulesMap = scheme_modules::Absent;
            #(#dense_overrides)*
            #(#dense_modules)*
            #(#dense_ignores)*
        }

        #(#types)*

        #(#tracked)*
    })
}
