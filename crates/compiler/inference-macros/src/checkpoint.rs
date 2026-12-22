// SPDX-License-Identifier: Apache-2.0
//! `checkpoint!`: an arch's HF configs as Rust types.
//!
//! The arch's `Checkpoint` trait has one associated const per numeric or boolean field every one
//! of the arch's configs states, and one per field that has a default. A default is a const
//! expression in the trait: the arch's own (`arch.json`'s `scalar_defaults` and
//! `bound_defaults`), or one derived from other fields ([`derived`]). Each
//! `configs/<arch>/<stem>.json` becomes a type under `#[cfg(feature = "<stem>")]` implementing
//! the trait with the values its JSON states, so a field with no default that a JSON omits is
//! rustc's error at that impl.
//!
//! A config is the checkpoint's own `config.json`, verbatim, with `<stem>.overrides.json`
//! deep-merged onto it where the arch has one (the dense base's drift). It states no quant: a
//! config with a `scheme`, `quantization` or `quantization_config` fails the build. The
//! `<stem>-<preset>.overrides.json` files are a (checkpoint, preset) pair's and are not read
//! here.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use proc_macro2::{Literal, Span, TokenStream};
use quote::{format_ident, quote};
use serde_json::Value;
use syn::{Error, LitStr, Result};

/// The files of `configs/<arch>/` that are not a checkpoint's config.
const NOT_CONFIGS: [&str; 3] = ["arch.json", "weights.json", "quantizations.json"];

/// The keys that state a quant, which a checkpoint's config does not.
const QUANT_KEYS: [&str; 3] = ["scheme", "quantization", "quantization_config"];

/// Merge `overlay` onto `base`: where both are objects, key by key; elsewhere the overlay's
/// value replaces the base's.
pub(crate) fn deep_merge(base: &mut Value, overlay: &Value) {
    match (base, overlay) {
        (Value::Object(base), Value::Object(overlay)) => {
            for (key, value) in overlay {
                deep_merge(base.entry(key.clone()).or_insert(Value::Null), value);
            }
        }
        (slot, value) => *slot = value.clone(),
    }
}

/// What a trait const holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Bool,
    Int,
    Float,
}

/// One value a config states.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Stated {
    Bool(bool),
    Int(u64),
    Float(f64),
}

impl Stated {
    /// The value of a numeric or boolean JSON field. `None` for anything else: a string, a
    /// `null`, an object, a list, or an integer a `u64` cannot hold.
    pub(crate) fn of(v: &Value) -> Option<Self> {
        match v {
            Value::Bool(b) => Some(Self::Bool(*b)),
            Value::Number(n) => match (n.as_u64(), n.is_f64()) {
                (Some(i), _) => Some(Self::Int(i)),
                (None, true) => n.as_f64().map(Self::Float),
                (None, false) => None,
            },
            _ => None,
        }
    }

    pub(crate) fn kind(self) -> Kind {
        match self {
            Self::Bool(_) => Kind::Bool,
            Self::Int(_) => Kind::Int,
            Self::Float(_) => Kind::Float,
        }
    }

    /// The value as a const of `kind`: an integer a float field states is that float.
    pub(crate) fn literal(self, kind: Kind) -> TokenStream {
        match (self, kind) {
            (Self::Bool(b), _) => quote!(#b),
            (Self::Int(i), Kind::Float) => float(i as f64),
            (Self::Int(i), _) => {
                let lit = Literal::u64_unsuffixed(i);
                quote!(#lit)
            }
            (Self::Float(f), _) => float(f),
        }
    }
}

fn float(f: f64) -> TokenStream {
    let lit = Literal::f64_unsuffixed(f);
    quote!(#lit)
}

/// One checkpoint config: its stem, its file and its normalized JSON.
struct Config {
    stem: String,
    path: PathBuf,
    json: Value,
}

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    let arch: LitStr = syn::parse2(input)?;
    let fail = |msg: String| Error::new(arch.span(), msg);
    let manifest = std::env::var("CARGO_MANIFEST_DIR")
        .map_err(|e| fail(format!("CARGO_MANIFEST_DIR: {e}")))?;
    let dir = Path::new(&manifest).join("configs").join(arch.value());

    let arch_path = dir.join("arch.json");
    let arch_json = read(&arch_path).map_err(&fail)?;
    for unbuilt in ["params", "moe"] {
        if arch_json.get(unbuilt).is_some() {
            return Err(fail(format!(
                "{}: `checkpoint!` does not generate `{unbuilt}` yet",
                arch_path.display()
            )));
        }
    }
    let aliases = string_map(&arch_json, "config_aliases");

    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map_err(|e| fail(format!("{}: {e}", dir.display())))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| !NOT_CONFIGS.contains(&n) && !n.ends_with(".overrides.json"))
        })
        .collect();
    paths.sort();
    let mut drift: Vec<PathBuf> = Vec::new();
    let mut configs: Vec<Config> = Vec::new();
    for path in paths {
        let stem = (path.file_stem().and_then(|s| s.to_str()))
            .ok_or_else(|| fail(format!("{}: not a UTF-8 file name", path.display())))?
            .to_string();
        let mut json = read(&path).map_err(&fail)?;
        if let Some(quant) = QUANT_KEYS.iter().find(|key| json.get(**key).is_some()) {
            return Err(fail(format!(
                "{}: a checkpoint's config states no quant, and this one has `{quant}`; a \
                 quantized checkpoint is its dense config and a preset",
                path.display()
            )));
        }
        let overrides = dir.join(format!("{stem}.overrides.json"));
        if overrides.is_file() {
            deep_merge(&mut json, &read(&overrides).map_err(&fail)?);
            drift.push(overrides);
        }
        let json = normalize(json, &aliases);
        configs.push(Config { stem, path, json });
    }
    if configs.is_empty() {
        return Err(fail(format!("{}: no checkpoint config", dir.display())));
    }

    // What each config states, field by field.
    let mut stated: BTreeMap<&str, Vec<Option<Stated>>> = BTreeMap::new();
    for (i, config) in configs.iter().enumerate() {
        let Some(obj) = config.json.as_object() else {
            return Err(fail(format!(
                "{}: not a JSON object",
                config.path.display()
            )));
        };
        for (key, value) in obj {
            if let Some(v) = Stated::of(value) {
                stated
                    .entry(key)
                    .or_insert_with(|| vec![None; configs.len()])[i] = Some(v);
            }
        }
    }

    // The arch's own defaults, then the derived ones over the fields the trait has.
    let mut defaults: BTreeMap<String, (Kind, TokenStream)> = BTreeMap::new();
    for (key, kind) in [
        ("scalar_defaults", Kind::Float),
        ("bound_defaults", Kind::Int),
    ] {
        for (name, value) in arch_json
            .get(key)
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            let v = Stated::of(value)
                .filter(|v| v.kind() != Kind::Bool)
                .ok_or_else(|| {
                    fail(format!(
                        "{}: `{key}.{name}` is not a number",
                        arch_path.display()
                    ))
                })?;
            defaults.insert(name.clone(), (kind, v.literal(kind)));
        }
    }
    let everywhere = |name: &str| {
        stated
            .get(name)
            .is_some_and(|vs| vs.iter().all(Option::is_some))
            || defaults.contains_key(name)
    };
    for (name, kind, expr) in derived(&everywhere) {
        defaults.entry(name.to_string()).or_insert((kind, expr));
    }

    // The trait's fields: stated by every config, or defaulted.
    let mut fields: BTreeMap<String, Kind> = BTreeMap::new();
    for (name, values) in &stated {
        let default = defaults.get(*name);
        if default.is_none() && values.iter().any(Option::is_none) {
            continue;
        }
        let kinds: Vec<Kind> = (values.iter().flatten().map(|v| v.kind()))
            .chain(default.map(|(kind, _)| *kind))
            .collect();
        let kind = match (kinds.contains(&Kind::Bool), kinds.contains(&Kind::Float)) {
            (true, _) if kinds.iter().all(|k| *k == Kind::Bool) => Kind::Bool,
            (false, true) => Kind::Float,
            (false, false) => Kind::Int,
            (true, _) => {
                return Err(fail(format!(
                    "{}: `{name}` is a boolean in some configs and a number in others",
                    dir.display()
                )));
            }
        };
        fields.insert(name.to_string(), kind);
    }
    for (name, (kind, _)) in &defaults {
        fields.entry(name.clone()).or_insert(*kind);
    }

    let consts = fields.iter().map(|(name, kind)| {
        let ident = const_ident(name);
        let ty = kind.ty();
        let doc = format!("`{name}`.");
        match defaults.get(name) {
            Some((_, expr)) => quote!(#[doc = #doc] const #ident: #ty = #expr;),
            None => quote!(#[doc = #doc] const #ident: #ty;),
        }
    });

    let mut types = Vec::new();
    for (i, config) in configs.iter().enumerate() {
        let feature = &config.stem;
        let ident = format_ident!("{}", type_name(&config.stem));
        let doc = format!("`configs/{}/{}.json`.", arch.value(), config.stem);
        let elem = match config.json.get("torch_dtype") {
            None => None,
            Some(Value::String(dtype)) => Some(match dtype.as_str() {
                "bfloat16" => quote!(
                    type Elem = ::half::bf16;
                ),
                "float16" => quote!(
                    type Elem = ::half::f16;
                ),
                "float32" => quote!(
                    type Elem = f32;
                ),
                other => {
                    return Err(fail(format!(
                        "{}: `torch_dtype` is `{other}`, not bfloat16, float16 or float32",
                        config.path.display()
                    )));
                }
            }),
            Some(other) => {
                return Err(fail(format!(
                    "{}: `torch_dtype` is {other}, not a string",
                    config.path.display()
                )));
            }
        };
        let values = fields.iter().filter_map(|(name, kind)| {
            let v = stated.get(name.as_str())?[i]?;
            let (ident, ty, lit) = (const_ident(name), kind.ty(), v.literal(*kind));
            Some(quote!(const #ident: #ty = #lit;))
        });
        types.push(quote! {
            #[doc = #doc]
            #[cfg(feature = #feature)]
            pub struct #ident;

            #[cfg(feature = #feature)]
            impl Checkpoint for #ident {
                #elem
                #(#values)*
            }
        });
    }

    // Every file read is a dependency of the expansion.
    let read_files =
        (std::iter::once(&arch_path).chain(configs.iter().map(|c| &c.path))).chain(&drift);
    let tracked = read_files.map(|p| {
        let path = p.to_string_lossy();
        quote!(
            const _: &[u8] = include_bytes!(#path);
        )
    });

    let trait_doc = format!(
        "A `{}` checkpoint: what its `config.json` states, and what the arch derives from it.",
        arch.value()
    );
    Ok(quote! {
        #[doc = #trait_doc]
        pub trait Checkpoint {
            /// The element its weights are stored as (`torch_dtype`).
            type Elem;
            #(#consts)*
        }

        #(#types)*

        #(#tracked)*
    })
}

impl Kind {
    pub(crate) fn ty(self) -> TokenStream {
        match self {
            Self::Bool => quote!(bool),
            Self::Int => quote!(u64),
            Self::Float => quote!(f64),
        }
    }
}

/// The defaults a field gets from the arch's other fields, each as a const expression of the
/// trait. `has` says whether every checkpoint has a field (stated or defaulted). A default the
/// arch declares itself is never replaced by one of these.
fn derived(has: &dyn Fn(&str) -> bool) -> Vec<(&'static str, Kind, TokenStream)> {
    let mut out = Vec::new();
    if has("qk_nope_head_dim") && has("qk_rope_head_dim") {
        let expr = quote!(Self::QK_NOPE_HEAD_DIM + Self::QK_ROPE_HEAD_DIM);
        out.push(("head_dim", Kind::Int, expr));
    } else if has("hidden_size") && has("num_attention_heads") {
        let expr = quote!(Self::HIDDEN_SIZE / Self::NUM_ATTENTION_HEADS);
        out.push(("head_dim", Kind::Int, expr));
    }
    if has("num_attention_heads") {
        let expr = quote!(Self::NUM_ATTENTION_HEADS);
        out.push(("num_key_value_heads", Kind::Int, expr));
    }
    if has("sliding_window_pattern") {
        let expr = quote!(Self::SLIDING_WINDOW_PATTERN - 1);
        out.push(("sliding_window_global_remainder", Kind::Int, expr));
    }
    out
}

pub(crate) fn read(path: &Path) -> std::result::Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// `arch.json`'s `key`, a map of strings.
fn string_map(arch_json: &Value, key: &str) -> Vec<(String, String)> {
    (arch_json
        .get(key)
        .and_then(Value::as_object)
        .into_iter()
        .flatten())
    .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
    .collect()
}

/// A config as the trait reads it: `text_config` and `rope_parameters` hoisted (an explicit top
/// level wins), then the arch's key aliases: where the standard key is absent, its value is the
/// alternate spelling's, a dotted path into the hoisted config.
fn normalize(mut json: Value, aliases: &[(String, String)]) -> Value {
    let Some(obj) = json.as_object_mut() else {
        return json;
    };
    for nested in ["text_config", "rope_parameters"] {
        if let Some(Value::Object(inner)) = obj.get(nested).cloned() {
            for (k, v) in inner {
                obj.entry(k).or_insert(v);
            }
        }
    }
    let hoisted = Value::Object(obj.clone());
    for (standard, alternate) in aliases {
        if obj.contains_key(standard) {
            continue;
        }
        let found = alternate
            .split('.')
            .try_fold(&hoisted, |at, seg| at.get(seg));
        if let Some(v) = found {
            obj.insert(standard.clone(), v.clone());
        }
    }
    json
}

/// A field's const: its key in SCREAMING_SNAKE_CASE.
fn const_ident(key: &str) -> proc_macro2::Ident {
    proc_macro2::Ident::new(&key.to_uppercase(), Span::call_site())
}

/// A config's type: its stem in UpperCamelCase. A `-` or `.` starts a new word; between two
/// digits it becomes `_`, so `3.2` stays readable and `smollm2-135m` is `Smollm2_135m`.
pub(crate) fn type_name(stem: &str) -> String {
    let mut out = String::new();
    let mut boundary = true;
    for c in stem.chars() {
        if c == '-' || c == '.' || c == '_' {
            boundary = true;
            continue;
        }
        if boundary {
            if c.is_ascii_digit() && out.ends_with(|p: char| p.is_ascii_digit()) {
                out.push('_');
            }
            out.extend(c.to_uppercase());
        } else {
            out.push(c);
        }
        boundary = false;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stem_names_its_type() {
        assert_eq!(type_name("smollm2-135m"), "Smollm2_135m");
        assert_eq!(type_name("llama-3.2-1b"), "Llama3_2_1b");
        assert_eq!(type_name("llama-2-13b-parity-tiny"), "Llama2_13bParityTiny");
    }

    /// gemma-3-12b-it's drift file adds one field to its verbatim config and changes no other.
    #[test]
    fn a_drift_file_merges_onto_its_config() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/arch/configs/gemma3");
        let verbatim = read(&dir.join("gemma-3-12b-it.json")).expect("the config");
        let mut merged = verbatim.clone();
        deep_merge(
            &mut merged,
            &read(&dir.join("gemma-3-12b-it.overrides.json")).expect("its drift file"),
        );
        assert_eq!(merged["decoder_safetensors_prefix"], "language_model");
        let mut without = merged.clone();
        (without.as_object_mut().expect("an object")).remove("decoder_safetensors_prefix");
        assert_eq!(without, verbatim);
    }
}
