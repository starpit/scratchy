// SPDX-License-Identifier: Apache-2.0
//! `quant!`: the quant presets and the storage schemes as Rust types, with every implicit value
//! and every override resolved.
//!
//! - **Storages.** Each key of the schemes file is a type of the `storage` module, with one
//!   const parameter per entry of its `params`: `"mlx-affine"` is
//!   `storage::MlxAffine<const BITS: u64, const GROUP_SIZE: u64>`, `"dense"` is `storage::Dense`.
//!   Each stores a weight as tensors, by role (`codes`, `scale`, `offset`, `act`): a role its
//!   scheme states is a type (`storage::MlxAffineScale<BITS, GROUP_SIZE>`), and one it does
//!   not is `storage::Unstated`. A tensor of the weight's own (`codes`, `scale`, `offset`) is a
//!   `storage::Role`, which answers what a loader and a kernel read it by: its name in the
//!   checkpoint, the element it is held in (the checkpoint's scale element, the activations',
//!   or a number of its own), whether a checkpoint's floats are cast to that element, how its
//!   elements pack into words, and the block of the weight `[N, K]` one element covers, so its
//!   extents follow from the weight's. `act`, what the activation is quantized to, states its
//!   element (`Tensor`), its block of the multiply (`Blocked`) and its name (`Named`).
//! - **Presets.** Every `<dir>/<preset>.json` is a type under `#[cfg(feature = "<preset>")]`
//!   implementing `Quant`, which states its `scheme` whole:
//!   - `default` is the storage it names with its parameters applied (`Quant::SchemeDefault`);
//!   - an entry of `overrides` or `modules` is the storage it states, with what it omits taken
//!     from the default: the default's storage where it names none, and the default's
//!     parameters where it is of the default's storage. `{"bits": 8}` over a default of
//!     `MlxAffine<4, 64>` is `MlxAffine<8, 64>`;
//!   - `Quant` has one associated type per override key and per module key any preset states. A
//!     preset that does not state a key has `storage::Unstated` there, and
//!     `<Key as storage::Or>::Out<Else>` picks the first storage stated;
//!   - `tables`, `embedding`, `norm_gain` and `kv_cache` have their implicit values where a
//!     preset omits them: dense tables, no embedding, the gain as its offset, no KV cache
//!     scheme. `tables`, `embedding` and whether it states a module map are pickers too:
//!     `<Q::SchemeTables as scheme_tables::Tables>::Of<Stated>` is the storage of a table,
//!     dense where the scheme keeps its tables dense, and `scheme_embedding::Embedding` and
//!     `scheme_modules::Map` answer the same way;
//!   - each `ignore` entry any preset lists, a path suffix or a `re:<pattern>`, is an
//!     associated type of every preset: `storage::Dense` where it lists the entry, else
//!     `storage::Unstated`, so `storage::Or` reads an ignore before an override before the
//!     default.
//! - **Dense.** `Dense` is the quant of a checkpoint no preset applies to: it states no scheme,
//!   so every weight is `storage::Dense` and every implicit value holds.
//! - **`quants!`** yields, as types, every quant the build selects: each selected preset, and
//!   `Dense` where it selects none.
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

/// Whether a preset's `scheme` has a key of this name.
fn scheme_key(key: &str) -> bool {
    matches!(
        key,
        "default"
            | "experts"
            | "tables"
            | "embedding"
            | "norm_gain"
            | "overrides"
            | "modules"
            | "ignore"
            | "sidecar"
            | "kv_cache"
    )
}

/// Whether a storage scheme has a key of this name: its parameters, and a tensor of each role.
fn storage_key(key: &str) -> bool {
    key == "params" || Role::ALL.iter().any(|role| role.key() == key)
}

/// One storage scheme: its parameters with the values each may take, and whether its codes pack
/// into words.
struct StorageScheme {
    params: Vec<(String, Vec<u64>)>,
    packs: bool,
    /// The tensors it stores a weight as, by role: `codes`, `scale`, `offset`, `act`.
    tensors: Vec<(Role, Tensor)>,
}

/// A role of a storage's tensors.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Role {
    Codes,
    Scale,
    Offset,
    Act,
}

impl Role {
    const ALL: [Self; 4] = [Self::Codes, Self::Scale, Self::Offset, Self::Act];
    /// The roles whose tensors are a weight's own, which a kernel reads by them: `w.codes`.
    pub(crate) const OF_WEIGHT: [Self; 3] = [Self::Codes, Self::Scale, Self::Offset];

    /// The key a scheme states its tensor under.
    pub(crate) fn key(self) -> &'static str {
        match self {
            Self::Codes => "codes",
            Self::Scale => "scale",
            Self::Offset => "offset",
            Self::Act => "act",
        }
    }
}

/// One tensor a storage stores, as its scheme states it: `None` where the scheme does not state
/// the key.
struct Tensor {
    elem: Elem,
    word: Option<Elem>,
    block: Option<[Side; 2]>,
    suffix: Option<String>,
}

/// An element, as a scheme states it.
struct Elem {
    /// Its type, of `storage::elem`.
    ty: TokenStream,
    /// Its bits, where it is a number format.
    bits: Option<TokenStream>,
    /// What holds one: a parameter of `Role::Held` (the checkpoint's element, the
    /// activation's), Rust's number of the format, or the format's own type where Rust has
    /// none.
    held: TokenStream,
    /// Whether the checkpoint's floats are cast to it: the activation's element is.
    cast: bool,
}

/// An element: a number format (`u4`, `i8`, `e4m3`, `ue8m0`), `checkpoint` (the dtype the
/// checkpoint stores) or `act` (the activation's). `{param}` is the storage's parameter.
fn elem(text: &str) -> Result<Elem> {
    // A width: digits, or `{param}`.
    fn width(text: &str) -> Option<TokenStream> {
        if let Some(param) = text.strip_prefix('{').and_then(|t| t.strip_suffix('}')) {
            let param = Ident::new(&param.to_uppercase(), Span::call_site());
            return Some(quote!(#param));
        }
        let n = Literal::u64_unsuffixed(text.parse().ok()?);
        Some(quote!(#n))
    }
    let float = |digits: &str| {
        let (e, m) = digits.split_once('m')?;
        Some((width(e)?, width(m)?))
    };
    // An integer of a width Rust has a number of is held as that number.
    let integer = |digits: &str, sign: char| {
        let bits = width(digits)?;
        let ty = match sign {
            'u' => quote!(elem::U<#bits>),
            _ => quote!(elem::I<#bits>),
        };
        let held = match (sign, digits) {
            ('u', "8") => quote!(u8),
            ('u', "32") => quote!(u32),
            ('i', "8") => quote!(i8),
            ('i', "32") => quote!(i32),
            _ => ty.clone(),
        };
        Some(Elem {
            ty,
            bits: Some(bits),
            held,
            cast: false,
        })
    };
    let named = |ty: TokenStream, held: TokenStream, cast: bool| Elem {
        ty,
        bits: None,
        held,
        cast,
    };
    let format = |ty: TokenStream, bits: TokenStream| Elem {
        held: ty.clone(),
        ty,
        bits: Some(bits),
        cast: false,
    };
    let found = match text {
        "act" => Some(named(quote!(elem::Act), quote!(Act), true)),
        "checkpoint" => Some(named(quote!(elem::Checkpoint), quote!(Checkpoint), false)),
        _ => None,
    };
    let found = found
        .or_else(|| {
            let (e, m) = text.strip_prefix("ue").and_then(float)?;
            Some(format(quote!(elem::Ue<#e, #m>), quote!((#e + #m))))
        })
        .or_else(|| {
            let (e, m) = text.strip_prefix('e').and_then(float)?;
            Some(format(quote!(elem::E<#e, #m>), quote!((1 + #e + #m))))
        })
        .or_else(|| {
            text.strip_prefix('u')
                .and_then(|digits| integer(digits, 'u'))
        })
        .or_else(|| {
            text.strip_prefix('i')
                .and_then(|digits| integer(digits, 'i'))
        });
    found.ok_or_else(|| {
        crate::said(format!(
            "`{text}` is no element: `act`, `checkpoint`, `u<N>`, `i<N>`, `e<E>m<M>` or `ue<E>m<M>`"
        ))
    })
}

/// One side of a block, as a scheme states it.
struct Side {
    /// Its type, of `storage::side`.
    ty: TokenStream,
    /// The count of elements it is, where it is one.
    count: Option<TokenStream>,
    /// The axis of the multiply it is the whole of, where it is one: `M`, `N` or `K`.
    axis: Option<char>,
}

/// One side of a block: a count (digits or `{param}`) or an axis of the multiply, `M`, `N`, `K`.
fn side(v: &Value) -> Result<Side> {
    let count = |count: TokenStream| Side {
        ty: quote!(side::Count<#count>),
        count: Some(count),
        axis: None,
    };
    let axis = |ty: TokenStream, axis: char| Side {
        ty,
        count: None,
        axis: Some(axis),
    };
    match v {
        Value::Number(n) => {
            let n = Literal::u64_unsuffixed(
                n.as_u64()
                    .ok_or_else(|| crate::said(format!("`{n}` is no count")))?,
            );
            Ok(count(quote!(#n)))
        }
        Value::String(text) => match text.as_str() {
            "M" => Ok(axis(quote!(side::M), 'M')),
            "N" => Ok(axis(quote!(side::N), 'N')),
            "K" => Ok(axis(quote!(side::K), 'K')),
            _ => match text.strip_prefix('{').and_then(|t| t.strip_suffix('}')) {
                Some(param) => {
                    let param = Ident::new(&param.to_uppercase(), Span::call_site());
                    Ok(count(quote!(#param)))
                }
                None => Err(crate::said(format!(
                    "`{text}` is no side: a count, `{{param}}`, `M`, `N` or `K`"
                ))),
            },
        },
        other => Err(crate::said(format!("{other} is no side of a block"))),
    }
}

fn tensor(role: &str, v: &Value) -> Result<Tensor> {
    let obj = v
        .as_object()
        .ok_or_else(|| crate::said(format!("`{role}` is not an object")))?;
    if let Some(key) = obj
        .keys()
        .find(|k| !["suffix", "elem", "word", "block"].contains(&k.as_str()))
    {
        return Err(crate::said(format!("`{role}` has no key `{key}`")));
    }
    let text = |key: &str| match obj.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_str()
            .map(Some)
            .ok_or_else(|| crate::said(format!("`{role}.{key}` is not a string"))),
    };
    let block = match obj.get("block") {
        None => None,
        Some(v) => match v.as_array().map(Vec::as_slice) {
            Some([rows, cols]) => Some([side(rows)?, side(cols)?]),
            _ => return Err(crate::said(format!("`{role}.block` is not two sides"))),
        },
    };
    Ok(Tensor {
        elem: elem(
            text("elem")?.ok_or_else(|| crate::said(format!("`{role}` states no `elem`")))?,
        )?,
        word: text("word")?.map(elem).transpose()?,
        block,
        suffix: text("suffix")?.map(str::to_string),
    })
}

/// What a tensor of a weight's own is stored as, the items of its `Role`: its name in the
/// checkpoint, what holds its elements, how they pack, and what of the weight `[N, K]` one of
/// them covers.
fn held(stated: &Tensor) -> Result<TokenStream> {
    let suffix = (stated.suffix.as_ref())
        .ok_or_else(|| crate::said("it states no `suffix`, its name in the checkpoint"))?;
    let (held, packs) = match &stated.word {
        Some(word) => {
            let (Some(code), Some(word_bits)) = (&stated.elem.bits, &word.bits) else {
                return Err(crate::said(
                    "what packs into a word is a number format, and so is the word",
                ));
            };
            (&word.held, quote!(Packs::new(#code, #word_bits)))
        }
        None => (&stated.elem.held, quote!(Packs::whole())),
    };
    // A block's rows are along the weight's outputs, its columns along its inputs.
    let covers = |side: Option<&Side>, along: char| match side {
        None => Ok(quote!(Covers::count(1))),
        Some(Side {
            count: Some(count), ..
        }) => Ok(quote!(Covers::count(#count))),
        Some(Side { axis, .. }) if *axis == Some(along) => Ok(quote!(Covers::whole())),
        Some(_) => Err(crate::said(format!(
            "a block of the weight `[N, K]` is a count or `{along}` along `{along}`"
        ))),
    };
    let [rows, cols] = match &stated.block {
        Some([rows, cols]) => [Some(rows), Some(cols)],
        None => [None, None],
    };
    let (rows, cols) = (covers(rows, 'N')?, covers(cols, 'K')?);
    let cast = stated.elem.cast;
    Ok(quote! {
        const STATED: bool = true;
        const SUFFIX: &'static str = #suffix;
        const CAST: bool = #cast;
        const PACKS: Packs = #packs;
        const ROWS: Covers = #rows;
        const COLS: Covers = #cols;
        type Held<Checkpoint, Act, No> = #held;
    })
}

type Schemes = BTreeMap<String, StorageScheme>;

fn schemes(json: &Value) -> Result<Schemes> {
    let obj = json
        .as_object()
        .ok_or_else(|| crate::said("not a JSON object"))?;
    let mut out = Schemes::new();
    for (name, scheme) in obj {
        let scheme = scheme
            .as_object()
            .ok_or_else(|| crate::said(format!("`{name}` is not an object")))?;
        if let Some(key) = scheme.keys().find(|k| !storage_key(k)) {
            return Err(crate::said(format!("`{name}` has no key `{key}`")));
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
                .ok_or_else(|| {
                    crate::said(format!("`{name}.params.{param}` is not a list of integers"))
                })?;
            params.push((param.clone(), allowed));
        }
        let packs = scheme
            .get("codes")
            .is_some_and(|codes| codes.get("word").is_some());
        let mut tensors = Vec::new();
        for role in Role::ALL {
            if let Some(stated) = scheme.get(role.key()) {
                let stated = tensor(role.key(), stated)
                    .map_err(|e| crate::said(format!("`{name}`: {e}")))?;
                tensors.push((role, stated));
            }
        }
        if !tensors.iter().any(|(role, _)| *role == Role::Codes) {
            return Err(crate::said(format!("`{name}` states no `codes`")));
        }
        out.insert(
            name.clone(),
            StorageScheme {
                params,
                packs,
                tensors,
            },
        );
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
    fn stated(entry: &Value, what: &str, schemes: &Schemes) -> Result<Self> {
        let obj = entry
            .as_object()
            .ok_or_else(|| crate::said(format!("`{what}` is not an object")))?;
        let name = (obj.get("storage").and_then(Value::as_str)).ok_or_else(|| {
            crate::said(format!(
                "`{what}.storage` names no storage, and inherits none"
            ))
        })?;
        Self::with_params(obj, what, name, Vec::new(), schemes)
    }

    /// The storage an entry of `overrides` or `modules` states: its own storage and parameters,
    /// the default's where it states none of its own. A parameter is inherited only by an entry
    /// of the default's storage.
    fn entry(entry: &Value, what: &str, default: &Self, schemes: &Schemes) -> Result<Self> {
        let obj = entry
            .as_object()
            .ok_or_else(|| crate::said(format!("`{what}` is not an object")))?;
        let name = match obj.get("storage") {
            Some(name) => name
                .as_str()
                .ok_or_else(|| crate::said(format!("`{what}.storage` is not a string")))?,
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
    ) -> Result<Self> {
        let scheme = schemes.get(name).ok_or_else(|| {
            let known: Vec<&str> = schemes.keys().map(String::as_str).collect();
            crate::said(format!(
                "`{what}` names the storage `{name}`, not one of: {}",
                known.join(", ")
            ))
        })?;
        for (key, value) in obj.iter().filter(|(k, _)| *k != "storage") {
            let value = (value.as_u64()).ok_or_else(|| {
                crate::said(format!(
                    "`{what}.{key}` is {value}, not an unsigned integer"
                ))
            })?;
            match params.iter_mut().find(|(p, _)| p == key) {
                Some(slot) => slot.1 = value,
                None => params.push((key.clone(), value)),
            }
        }
        for (param, value) in &params {
            let Some((_, allowed)) = scheme.params.iter().find(|(p, _)| p == param) else {
                return Err(crate::said(format!(
                    "`{what}.{param}`: `{name}` declares no such parameter"
                )));
            };
            if !allowed.contains(value) {
                return Err(crate::said(format!(
                    "`{what}.{param}` is {value}; `{name}` takes one of {allowed:?}"
                )));
            }
        }
        // In the scheme's own parameter order, which is the storage type's.
        let params = (scheme.params.iter())
            .map(|(param, _)| {
                (params.iter().find(|(p, _)| p == param))
                    .cloned()
                    .ok_or_else(|| crate::said(format!("`{what}` gives `{name}` no `{param}`")))
            })
            .collect::<Result<Vec<_>>>()?;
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
) -> Result<BTreeMap<String, Storage>> {
    let Some(map) = obj.get(block) else {
        return Ok(BTreeMap::new());
    };
    let map = map
        .as_object()
        .ok_or_else(|| crate::said(format!("`scheme.{block}` is not an object")))?;
    (map.iter())
        .map(|(key, entry)| {
            let what = format!("scheme.{block}.{key}");
            Ok((key.clone(), Storage::entry(entry, &what, default, schemes)?))
        })
        .collect()
}

fn scheme(root: &Value, schemes: &Schemes) -> Result<Scheme> {
    let obj = (root.get("scheme").and_then(Value::as_object))
        .ok_or_else(|| crate::said("no `scheme` object"))?;
    if let Some(key) = obj.keys().find(|k| !scheme_key(k)) {
        return Err(crate::said(format!("`scheme` has no key `{key}`")));
    }
    let default = obj
        .get("default")
        .ok_or_else(|| crate::said("`scheme.default` is missing"))?;
    let default = Storage::stated(default, "scheme.default", schemes)?;

    let embedding = match obj.get("embedding") {
        None => false,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| crate::said("`scheme.embedding` is not a boolean"))?,
    };
    let tables_quantized = match (obj.get("tables"), embedding) {
        (None, false) => false,
        (None, true) => {
            return Err(crate::said(
                "`scheme.embedding` is read only under `\"tables\": \"quantized\"`",
            ));
        }
        (Some(v), _) if v.as_str() == Some("quantized") => true,
        (Some(v), _) => {
            return Err(crate::said(format!(
                "`scheme.tables` is {v}, not `\"quantized\"`"
            )));
        }
    };
    let norm_gain_full = match obj.get("norm_gain") {
        None => false,
        Some(v) if v.as_str() == Some("full") => true,
        Some(v) => {
            return Err(crate::said(format!(
                "`scheme.norm_gain` is {v}, not `\"full\"`"
            )));
        }
    };
    let per_expert = match obj.get("experts").and_then(Value::as_str) {
        Some("stacked") => false,
        Some("per_expert") => true,
        _ => {
            return Err(crate::said(
                "`scheme.experts` is neither `\"stacked\"` nor `\"per_expert\"`",
            ));
        }
    };
    let overrides = entries(obj, "overrides", &default, schemes)?;
    let modules = entries(obj, "modules", &default, schemes)?;
    let packs = schemes.get(&default.name).is_some_and(|s| s.packs);
    if !packs && (tables_quantized || !overrides.is_empty() || !modules.is_empty()) {
        return Err(crate::said(format!(
            "`tables`, `overrides` and `modules` are read only under a default whose codes pack \
             into words, and `{}`'s do not",
            default.name
        )));
    }
    let ignore = match obj.get("ignore") {
        None => Vec::new(),
        Some(v) => (v.as_array())
            .and_then(|a| a.iter().map(|e| e.as_str().map(str::to_string)).collect())
            .ok_or_else(|| crate::said("`scheme.ignore` is not a list of strings"))?,
    };
    let kv_cache = match obj.get("kv_cache") {
        None => false,
        Some(Value::Object(_)) => true,
        Some(_) => return Err(crate::said("`scheme.kv_cache` is not an object")),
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

/// What the presets of a directory state by name, each with the associated type of `Quant` it
/// becomes: the keys of `scheme.overrides` and of `scheme.modules`, and the entries of
/// `scheme.ignore`.
pub(crate) struct Keys {
    pub(crate) overrides: BTreeMap<String, Ident>,
    pub(crate) modules: BTreeMap<String, Ident>,
    pub(crate) ignores: BTreeMap<String, Ident>,
}

impl Keys {
    /// The keys the presets state, each preset its `scheme` as its JSON has it. Two that would
    /// be one type fail the build.
    fn of<'a>(schemes: impl Iterator<Item = &'a Value> + Clone) -> Result<Self> {
        let block = |block: &str, prefix: &str| -> Result<BTreeMap<String, Ident>> {
            let keys: BTreeSet<&String> = (schemes.clone())
                .filter_map(|scheme| scheme.get(block).and_then(Value::as_object))
                .flat_map(Map::keys)
                .collect();
            let mut out: BTreeMap<String, Ident> = BTreeMap::new();
            for key in keys {
                let ident = format_ident!("{prefix}{}", type_name(key));
                if let Some((other, _)) = out.iter().find(|(_, seen)| **seen == ident) {
                    return Err(crate::said(format!(
                        "`scheme.{block}`: `{key}` and `{other}` are both `{ident}`"
                    )));
                }
                out.insert(key.clone(), ident);
            }
            Ok(out)
        };
        let mut ignores: BTreeMap<String, Ident> = BTreeMap::new();
        let listed = (schemes.clone())
            .filter_map(|scheme| scheme.get("ignore").and_then(Value::as_array))
            .flatten()
            .filter_map(Value::as_str);
        for entry in listed {
            if words(entry).next().is_none() {
                return Err(crate::said(format!(
                    "`scheme.ignore` entry `{entry}` names nothing"
                )));
            }
            let named: Vec<&str> = words(entry).collect();
            let ident = format_ident!("SchemeIgnore{}", type_name(&named.join("-")));
            if let Some((other, _)) = ignores
                .iter()
                .find(|(e, seen)| *e != entry && **seen == ident)
            {
                return Err(crate::said(format!(
                    "`scheme.ignore`: `{entry}` and `{other}` are both `{ident}`"
                )));
            }
            ignores.insert(entry.to_string(), ident);
        }
        Ok(Self {
            overrides: block("overrides", "SchemeOverrides")?,
            modules: block("modules", "SchemeModules")?,
            ignores,
        })
    }

    /// The keys the presets of `dir` state, and the files read for them.
    pub(crate) fn read(dir: &Path) -> Result<(Self, Vec<PathBuf>)> {
        let paths = preset_paths(dir)?;
        let mut schemes = Vec::new();
        for path in &paths {
            let json = read(path)?;
            schemes.push(json.get("scheme").cloned().unwrap_or(Value::Null));
        }
        let keys =
            Self::of(schemes.iter()).map_err(|e| crate::said(format!("{}: {e}", dir.display())))?;
        Ok((keys, paths))
    }
}

/// Every preset of a directory, by its file, in the order of their names.
fn preset_paths(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| crate::said(format!("{}: {e}", dir.display())))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    Ok(paths)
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
    let schemes = schemes(&read(&schemes_path).map_err(|e| fail(e.to_string()))?)
        .map_err(|e| at(&schemes_path, e.to_string()))?;

    let mut presets: Vec<Preset> = Vec::new();
    let mut stated: Vec<Value> = Vec::new();
    for path in preset_paths(&dir).map_err(|e| fail(e.to_string()))? {
        let stem = (path.file_stem().and_then(|s| s.to_str()))
            .ok_or_else(|| at(&path, "not a UTF-8 file name".into()))?
            .to_string();
        let json = read(&path).map_err(|e| fail(e.to_string()))?;
        let scheme = scheme(&json, &schemes).map_err(|e| at(&path, e.to_string()))?;
        stated.push(json.get("scheme").cloned().unwrap_or(Value::Null));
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
    let Keys {
        overrides,
        modules,
        ignores,
    } = Keys::of(stated.iter()).map_err(|e| at(&dir, e.to_string()))?;

    let mut storages = Vec::new();
    for (name, scheme) in &schemes {
        let ident = format_ident!("{}", type_name(name));
        let names: Vec<Ident> = (scheme.params.iter())
            .map(|(param, _)| Ident::new(&param.to_uppercase(), Span::call_site()))
            .collect();
        let takes: Vec<String> = (scheme.params.iter())
            .map(|(param, allowed)| format!(" `{param}` is one of {allowed:?}."))
            .collect();
        let doc = format!("`\"{name}\"`.{}", takes.concat());
        let generics = match names.is_empty() {
            true => quote!(),
            false => quote!(<#(const #names: u64),*>),
        };
        let args = match names.is_empty() {
            true => quote!(),
            false => quote!(<#(#names),*>),
        };
        // Each tensor it stores is a type of its own, with a trait per key its scheme states.
        let mut roles = Vec::new();
        let mut tensors = Vec::new();
        for role in Role::ALL {
            let (role, stated_as) = (role.key(), role);
            let role_ty = format_ident!("{}", type_name(role));
            let Some((_, stated)) = scheme.tensors.iter().find(|(r, _)| *r == stated_as) else {
                roles.push(quote!(type #role_ty = Unstated;));
                continue;
            };
            let part = format_ident!("{ident}{role_ty}");
            let doc = format!("`\"{name}\"`'s `{role}`.");
            // A tensor of the weight's own is one its kernels read by its role: what it is
            // stored as, whole. The activation's is its element, its block and its name.
            let facts = match Role::OF_WEIGHT.contains(&stated_as) {
                true => {
                    let facts = held(stated)
                        .map_err(|e| at(&schemes_path, format!("`{name}.{role}`: {e}")))?;
                    quote!(impl #generics Role for #part #args { #facts })
                }
                false => {
                    if stated.word.is_some() {
                        return Err(at(
                            &schemes_path,
                            format!("`{name}.{role}`: only a weight's tensors pack into a `word`"),
                        ));
                    }
                    let elem = &stated.elem.ty;
                    let block = stated.block.as_ref().map(|[rows, cols]| {
                        let (rows, cols) = (&rows.ty, &cols.ty);
                        quote! {
                            impl #generics Blocked for #part #args {
                                type Rows = #rows;
                                type Cols = #cols;
                            }
                        }
                    });
                    let suffix = stated.suffix.as_ref().map(|suffix| {
                        quote! {
                            impl #generics Named for #part #args {
                                const SUFFIX: &'static str = #suffix;
                            }
                        }
                    });
                    quote! {
                        impl #generics Tensor for #part #args {
                            type Elem = #elem;
                        }
                        #block
                        #suffix
                    }
                }
            };
            tensors.push(quote! {
                #[doc = #doc]
                pub struct #part #generics;
                #facts
            });
            roles.push(quote!(type #role_ty = #part #args;));
        }
        storages.push(quote! {
            #[doc = #doc]
            pub struct #ident #generics;
            impl #generics Or for #ident #args {
                type Out<Else: Stored> = Self;
            }
            impl #generics Stored for #ident #args {
                #(#roles)*
            }
            #(#tensors)*
        });
    }

    let keyed_types = |keys: &BTreeMap<String, Ident>, block: &str| -> Vec<TokenStream> {
        (keys.iter())
            .map(|(key, ident)| {
                let doc = format!(
                    "`scheme.{block}.{key}`: the storage it states there, with what the entry \
                     omits taken from the default; `storage::Unstated` where it states none."
                );
                quote!(#[doc = #doc] type #ident: storage::Or;)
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
        quote!(#[doc = #doc] type #ident: storage::Or;)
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
        // A config read at run time states this quant where its block states every number
        // and boolean the preset's does.
        let stated_alike = config.iter().map(|(path, v)| {
            let within = path.split('.').skip(1);
            let own = v.as_float();
            quote! {
                [#(#within),*]
                    .iter()
                    .try_fold(block, |at, key| at.get(key))
                    .and_then(__number)
                    == ::core::option::Option::Some(#own)
            }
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
                fn is(config: &::serde_json::Value) -> bool {
                    __block(config).is_some_and(|block| true #(&& #stated_alike)*)
                }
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

    // Whether the build selects a preset is this crate's to say: a macro that keeps what it is
    // given where it does, and drops it where it does not. `Dense` is selected where none is.
    let d = proc_macro2::Punct::new('$', proc_macro2::Spacing::Alone);
    let stems: Vec<&String> = presets.iter().map(|preset| &preset.stem).collect();
    let dense = quote!(not(any(#(feature = #stems),*)));
    let chosen = (stems
        .iter()
        .map(|stem| (type_name(stem), quote!(feature = #stem))))
    .chain([("Dense".to_owned(), dense)]);
    let (mut gates, mut gated, mut selected) = (Vec::new(), Vec::new(), Vec::new());
    for (name, holds) in chosen {
        let gate = format_ident!("__quant_{}", name.to_lowercase());
        gates.push(quote! {
            #[cfg(#holds)]
            #[doc(hidden)]
            #[macro_export]
            macro_rules! #gate {
                (#d (#d selected:tt)*) => { #d (#d selected)* };
            }

            #[cfg(not(#holds))]
            #[doc(hidden)]
            #[macro_export]
            macro_rules! #gate {
                (#d (#d selected:tt)*) => {};
            }
        });
        gated.push(gate);
        selected.push(format_ident!("{name}"));
    }

    // Every file read is a dependency of the expansion.
    let read_files = std::iter::once(&schemes_path).chain(presets.iter().map(|p| &p.path));
    let tracked = read_files.map(|path| {
        let path = path.to_string_lossy();
        quote!(
            const _: &[u8] = include_bytes!(#path);
        )
    });

    let number = crate::checkpoint::number();
    Ok(quote! {
        /// A quant preset: its `scheme`, with every implicit value and every override resolved.
        pub trait Quant {
            /// `scheme.default`: the storage of a quantized weight nothing else names.
            type SchemeDefault: storage::Stored;
            /// `scheme.tables`: how the tables the forward gathers are stored. Dense where the
            /// preset states none.
            type SchemeTables: scheme_tables::Tables;
            /// `scheme.embedding`: whether an untied embedding table is quantized too, under
            /// quantized tables. Dense where the preset states none.
            type SchemeEmbedding: scheme_embedding::Embedding;
            /// `scheme.norm_gain`: how a zero-centered norm's gain is stored. Its offset where
            /// the preset states none.
            type SchemeNormGain;
            /// `scheme.experts`: how the exporter lays out a MoE's experts.
            type SchemeExperts;
            /// `scheme.kv_cache`: whether the checkpoint states a KV cache scheme.
            type SchemeKvCache;
            /// `scheme.sidecar`: the storage of a multi-token-prediction head's sidecar file;
            /// `storage::Unstated` where the preset states none.
            type SchemeSidecar: storage::Or;
            /// Whether it states `scheme.modules`, which is then authoritative: a module the
            /// map does not list is dense.
            type SchemeModulesMap: scheme_modules::Map;
            #(#override_types)*
            #(#module_types)*
            #(#ignore_types)*

            /// Whether a `config.json` read at run time states this quant: its
            /// `quantization_config`, or the `quantization` MLX writes, states each number
            /// and boolean the preset's block does; `Dense`, that it states neither. Presets
            /// whose blocks agree are told apart by how the checkpoint stores its weights,
            /// which loading it checks.
            fn is(config: &::serde_json::Value) -> bool;
        }

        /// The block a `config.json` read at run time states its quant in.
        #[doc(hidden)]
        pub fn __block(
            config: &::serde_json::Value,
        ) -> ::core::option::Option<&::serde_json::Value> {
            (config.get("quantization_config")).or_else(|| config.get("quantization"))
        }

        #number

        /// How a weight is stored: the schemes, each with its parameters.
        pub mod storage {
            /// No storage: the preset states none here.
            pub struct Unstated;

            /// `Self`, or `Else` where `Self` is [`Unstated`]: the first storage stated.
            pub trait Or {
                /// The storage chosen.
                type Out<Else: Stored>: Stored;
            }

            impl Or for Unstated {
                type Out<Else: Stored> = Else;
            }

            /// What a storage stores a weight as: its tensors, by role. `Unstated` where its
            /// scheme states none.
            pub trait Stored {
                /// The weight's own tensor.
                type Codes: Role;
                /// One element a block of the weight.
                type Scale: Role;
                /// One element a block of the weight.
                type Offset: Role;
                /// The quant of the activation the weight multiplies.
                type Act;
            }

            /// One tensor a weight `[N, K]` is stored as, whole: every fact of it, for a
            /// role its storage states and for one it does not ([`Unstated`], which states
            /// no tensor: nothing reads the rest of what it answers).
            pub trait Role {
                /// Whether the storage states it.
                const STATED: bool;
                /// Its name in the checkpoint, after the weight's.
                const SUFFIX: &'static str;
                /// Whether the checkpoint's floats are cast to its element: a tensor at the
                /// activation's element is whatever float the checkpoint stores, cast.
                const CAST: bool;
                /// How its elements pack into what holds them.
                const PACKS: Packs;
                /// What of the weight's outputs one element covers.
                const ROWS: Covers;
                /// What of the weight's inputs one element covers.
                const COLS: Covers;
                /// What holds its elements: the checkpoint's element or the activation's,
                /// as its checkpoint has them; the word its elements pack into; Rust's
                /// number of its format, or the format's own type where Rust has none; and
                /// `No` where the storage states no such tensor.
                type Held<Checkpoint, Act, No>;
            }

            impl Role for Unstated {
                const STATED: bool = false;
                const SUFFIX: &'static str = "";
                const CAST: bool = false;
                const PACKS: Packs = Packs::whole();
                const ROWS: Covers = Covers::count(1);
                const COLS: Covers = Covers::count(1);
                type Held<Checkpoint, Act, No> = No;
            }

            /// What of a weight's elements along one axis one element of a tensor covers: a
            /// count of them, or the axis whole.
            #[derive(Clone, Copy)]
            pub struct Covers {
                count: u64,
                whole: bool,
            }

            impl Covers {
                pub const fn count(count: u64) -> Self {
                    Self { count, whole: false }
                }

                pub const fn whole() -> Self {
                    Self { count: 1, whole: true }
                }

                /// The tensor's elements along an axis of the weight's that is `len` long:
                /// one a block.
                pub const fn along(self, len: u64) -> u64 {
                    if self.whole {
                        return 1;
                    }
                    assert!(
                        self.count > 0 && len.is_multiple_of(self.count),
                        "a tensor's blocks tile the weight"
                    );
                    len / self.count
                }
            }

            /// How a tensor's elements pack into what holds them: an element's bits and its
            /// word's.
            #[derive(Clone, Copy)]
            pub struct Packs {
                code: u64,
                word: u64,
            }

            impl Packs {
                pub const fn new(code: u64, word: u64) -> Self {
                    Self { code, word }
                }

                /// One element in each of what holds them: not packed.
                pub const fn whole() -> Self {
                    Self { code: 1, word: 1 }
                }

                /// The bits of one element, where elements pack into a word: 0 where each
                /// is held whole.
                pub const fn bits(self) -> u64 {
                    match self.word {
                        1 => 0,
                        _ => self.code,
                    }
                }

                /// The top bit of each element of a word: what a word is XORed with to read
                /// its unsigned elements as signed ones, each less half its range.
                pub const fn signs(self) -> u32 {
                    assert!(
                        self.word == 32 && 32u64.is_multiple_of(self.code),
                        "a word of 32 bits holds whole elements"
                    );
                    let (mut signs, mut top) = (0u32, self.code - 1);
                    while top < 32 {
                        signs |= 1 << top;
                        top += self.code;
                    }
                    signs
                }

                /// What holds a row of `codes` elements: its words.
                pub const fn words(self, codes: u64) -> u64 {
                    assert!(
                        (codes * self.code).is_multiple_of(self.word),
                        "a row's codes fill its words"
                    );
                    codes * self.code / self.word
                }
            }

            /// What a storage quantizes the activation to: its element.
            pub trait Tensor {
                type Elem;
            }

            /// An activation quantized one scale a block of the multiply `[M, K]`: the block's
            /// two sides.
            pub trait Blocked {
                type Rows;
                type Cols;
            }

            /// An activation's scale the checkpoint stores: its name there, after the weight's.
            pub trait Named {
                const SUFFIX: &'static str;
            }

            /// What an element is.
            pub mod elem {
                /// The activation's element: a dense weight's.
                pub struct Act;
                /// The dtype the checkpoint stores.
                pub struct Checkpoint;
                /// An unsigned integer of `BITS` bits.
                pub struct U<const BITS: u64>;
                /// A signed integer of `BITS` bits.
                pub struct I<const BITS: u64>;
                /// A float of a sign, `E` exponent bits and `M` mantissa bits.
                pub struct E<const E: u64, const M: u64>;
                /// An unsigned float of `E` exponent bits and `M` mantissa bits.
                pub struct Ue<const E: u64, const M: u64>;
            }

            /// One side of a block.
            pub mod side {
                /// A count of elements.
                pub struct Count<const N: u64>;
                /// The multiply's rows: the activation's.
                pub struct M;
                /// The weight's outputs.
                pub struct N;
                /// The weight's inputs.
                pub struct K;
            }

            #(#storages)*
        }

        /// The values of `scheme.tables`.
        pub mod scheme_tables {
            use super::storage::Stored;

            /// Every table the forward gathers is dense.
            pub struct Dense;
            /// The tables are stored at the scheme's storages.
            pub struct Quantized;

            /// What a table is stored as, where the scheme's storages state `Stated` of it.
            pub trait Tables {
                type Of<Stated: Stored>: Stored;
            }

            impl Tables for Dense {
                type Of<Stated: Stored> = super::storage::Dense;
            }

            impl Tables for Quantized {
                type Of<Stated: Stored> = Stated;
            }
        }

        /// The values of `scheme.embedding`.
        pub mod scheme_embedding {
            use super::storage::Stored;

            /// An untied embedding table is dense.
            pub struct Dense;
            /// An untied embedding table is quantized too, at the scheme's storages.
            pub struct Quantized;

            /// What an untied embedding table nothing names is stored as, where the
            /// scheme's default is `Default`.
            pub trait Embedding {
                type Of<Default: Stored>: Stored;
            }

            impl Embedding for Dense {
                type Of<Default: Stored> = super::storage::Dense;
            }

            impl Embedding for Quantized {
                type Of<Default: Stored> = Default;
            }
        }

        /// Whether a preset states `scheme.modules`.
        pub mod scheme_modules {
            use super::storage::{Or, Stored};

            /// It states no map: a weight is held by its overrides and the default.
            pub struct Absent;
            /// It states one: a module the map does not list is dense.
            pub struct Authoritative;

            /// What a weight is stored as, where the map lists it at `Listed` and its
            /// overrides and the default state `Else`.
            pub trait Map {
                type Of<Listed: Or, Else: Stored>: Stored;
            }

            impl Map for Absent {
                type Of<Listed: Or, Else: Stored> = Else;
            }

            impl Map for Authoritative {
                type Of<Listed: Or, Else: Stored> = Listed::Out<super::storage::Dense>;
            }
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

            fn is(config: &::serde_json::Value) -> bool {
                __block(config).is_none()
            }
        }

        #(#types)*

        #(#gates)*

        /// Every quant this build selects, in the order of the presets' names, as types:
        /// `quants! { visit! { with } }` is `visit! { with Q }` once a selected preset `Q`,
        /// and once at `Dense` where the build selects none. A build's instantiations are
        /// named with it.
        #[macro_export]
        macro_rules! quants {
            (#d (#d visit:tt)::+ ! { #d (#d with:tt)* }) => {
                #(#d crate::#gated! { #d (#d visit)::+! { #d (#d with)* #d crate::#selected } })*
            };
        }

        #(#tracked)*
    })
}
