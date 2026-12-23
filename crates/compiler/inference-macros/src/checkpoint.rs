// SPDX-License-Identifier: Apache-2.0
//! `checkpoint!`: an arch's HF configs as Rust types.
//!
//! The arch's `Checkpoint` trait has one associated const per numeric or boolean field every one
//! of the arch's configs states, and one per field that has a default. A default is a const
//! expression in the trait: the arch's own (`arch.json`'s `scalar_defaults` and
//! `bound_defaults`), or one derived from other fields ([`derived`]). Each
//! The arch's `params` are read in declaration order: a `from` or `len_of` value is read from
//! each config (kept where the config states the name itself, unless the param `replaces` it),
//! and a `value` or `expr` is the arch's default. Each
//! `configs/<arch>/<stem>.json` becomes a type under `#[cfg(feature = "<stem>")]` implementing
//! the trait with the values its JSON states, so a field with no default that a JSON omits is
//! rustc's error at that impl.
//!
//! Beside the consts, the trait states as types what the forward's types are chosen by:
//! `Elem`, the element the checkpoint stores its weights in (`torch_dtype`); `Scale`, the one it
//! states its scales, offsets and norm gains in (`scale_dtype`, the config's, else `arch.json`'s,
//! else f16); and for each fact `arch.json`'s `tied` ties a weight under,
//! `Whether<Fact>`, `Yes` or `No` as the config states it.
//!
//! A config is the checkpoint's own `config.json`, verbatim, with `<stem>.overrides.json`
//! deep-merged onto it where the arch has one (the dense base's drift). It states no quant: a
//! config with a `scheme`, `quantization` or `quantization_config` fails the build. The
//! `<stem>-<preset>.overrides.json` files are a (checkpoint, preset) pair's and are not read
//! here.
//!
//! `checkpoints!` yields, as types, the checkpoints the build selects: a selection is this
//! crate's features, which no other crate's `cfg` reads, so each config has a macro that keeps
//! what it is given where its feature is on, and `checkpoints! { visit! { with } }` is
//! `visit! { with C }` once a selected `C`. The arch's module is named as the arch
//! (`configs/llama` in `crate::llama`), which is where the macro names the types.
//!
//! A head that ships inside its targets' checkpoints (`arch.json`'s `checkpoint_of`) has no
//! config of its own: its checkpoints are its targets' configs that carry it, the ones that
//! state a positive count where its `num_hidden_layers` is read from.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use proc_macro2::{Literal, Span, TokenStream};
use quote::{format_ident, quote};
use serde_json::Value;
use syn::{Error, LitStr, Result};

/// Whether a file of `configs/<arch>/` is one of those that are not a checkpoint's config.
fn not_config(file: &str) -> bool {
    matches!(file, "arch.json" | "weights.json" | "quantizations.json")
        || file.ends_with(".overrides.json")
}

/// Whether a key states a quant, which a checkpoint's config does not.
fn states_quant(key: &str) -> bool {
    matches!(key, "scheme" | "quantization" | "quantization_config")
}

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

    /// The value as a float, a boolean as its 0 or 1: what a config read at run time is
    /// compared with.
    pub(crate) fn as_float(self) -> TokenStream {
        match self {
            Self::Bool(holds) => float(f64::from(u8::from(holds))),
            Self::Int(whole) => float(whole as f64),
            Self::Float(real) => float(real),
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
            (Self::Bool(b), Kind::Int) => {
                let lit = Literal::u64_unsuffixed(u64::from(b));
                quote!(#lit)
            }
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

/// One checkpoint config: its stem, its file, its normalized JSON, and the same before the
/// arch's drift is merged onto it, which is what the checkpoint's own `config.json` states.
struct Config {
    stem: String,
    path: PathBuf,
    json: Value,
    verbatim: Value,
}

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    let arch: LitStr = syn::parse2(input)?;
    let fail = |msg: String| Error::new(arch.span(), msg);
    let manifest = std::env::var("CARGO_MANIFEST_DIR")
        .map_err(|e| fail(format!("CARGO_MANIFEST_DIR: {e}")))?;
    let dir = Path::new(&manifest).join("configs").join(arch.value());

    let arch_path = dir.join("arch.json");
    // An arch with nothing to declare has no `arch.json`.
    let arch_json = match arch_path.is_file() {
        true => read(&arch_path).map_err(|e| fail(e.to_string()))?,
        false => Value::Object(serde_json::Map::new()),
    };
    let params = params(&arch_json).map_err(|e| fail(format!("{}: {e}", arch_path.display())))?;
    let aliases = string_map(&arch_json, "config_aliases");
    // The dims the arch's weight shapes name: a derived dim is generated only where one does.
    let weights_path = dir.join("weights.json");
    let mut named: BTreeSet<String> = BTreeSet::new();
    if weights_path.is_file() {
        names(
            &read(&weights_path).map_err(|e| fail(e.to_string()))?,
            &mut named,
        );
    }

    // The arch's own configs, then those of the archs whose checkpoints it ships in
    // (`checkpoint_of`): a head has no config of its own, and reads its target's.
    let mut homes: Vec<PathBuf> = vec![dir.clone()];
    for target in arch_json
        .get("checkpoint_of")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let target = target.as_str().ok_or_else(|| {
            fail(format!(
                "{}: `checkpoint_of` is not a list of archs",
                arch_path.display()
            ))
        })?;
        homes.push(dir.with_file_name(target));
    }
    // Where a head's layer count comes from in its target's config: the path its
    // `num_hidden_layers` replaces the target's from. A target's config carries the head where
    // it states a positive count there.
    let head_layers = params.iter().find_map(|p| match &p.source {
        Source::From { path, .. } if p.replaces && p.name == "num_hidden_layers" => Some(path),
        _ => None,
    });
    let mut paths: Vec<(PathBuf, PathBuf)> = Vec::new();
    for home in &homes {
        let found = std::fs::read_dir(home)
            .map_err(|e| fail(format!("{}: {e}", home.display())))?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "json"))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| !not_config(n))
            });
        paths.extend(found.map(|p| (home.clone(), p)));
    }
    paths.sort();
    let mut drift: Vec<PathBuf> = Vec::new();
    let mut configs: Vec<Config> = Vec::new();
    for (home, path) in paths {
        let stem = (path.file_stem().and_then(|s| s.to_str()))
            .ok_or_else(|| fail(format!("{}: not a UTF-8 file name", path.display())))?
            .to_string();
        let mut json = read(&path).map_err(|e| fail(e.to_string()))?;
        let stated = json
            .as_object()
            .into_iter()
            .flat_map(|stated| stated.keys());
        if let Some(quant) = { stated }.find(|key| states_quant(key)) {
            return Err(fail(format!(
                "{}: a checkpoint's config states no quant, and this one has `{quant}`; a \
                 quantized checkpoint is its dense config and a preset",
                path.display()
            )));
        }
        let verbatim = normalize(json.clone(), &aliases);
        // The config as its own arch reads it, then as this arch does where it is a target's.
        let mut drifts = vec![home.join(format!("{stem}.overrides.json"))];
        if home != dir {
            drifts.push(dir.join(format!("{stem}.overrides.json")));
        }
        for overrides in drifts.into_iter().filter(|p| p.is_file()) {
            deep_merge(
                &mut json,
                &read(&overrides).map_err(|e| fail(e.to_string()))?,
            );
            drift.push(overrides);
        }
        let json = normalize(json, &aliases);
        if home != dir {
            let layers = head_layers
                .and_then(|path| path.split('.').try_fold(&json, at_segment))
                .and_then(Value::as_u64);
            if !layers.is_some_and(|n| n > 0) {
                continue;
            }
        }
        configs.push(Config {
            stem,
            path,
            json,
            verbatim,
        });
    }
    if configs.is_empty() {
        return Err(fail(format!("{}: no checkpoint config", dir.display())));
    }

    let merged: Vec<&Value> = configs.iter().map(|config| &config.json).collect();
    let (stated, param_defaults) = stated_by(&configs, &merged, &params, &arch_path, &fail)?;
    // The same reading of what each checkpoint's own `config.json` states: what a config read
    // at run time is compared with.
    let own: Vec<&Value> = configs.iter().map(|config| &config.verbatim).collect();
    let (verbatim, _) = stated_by(&configs, &own, &params, &arch_path, &fail)?;

    // The arch's own defaults, then the derived ones over the fields the trait has.
    let mut defaults: BTreeMap<String, (Kind, TokenStream)> = BTreeMap::new();
    for (name, expr) in param_defaults {
        defaults.insert(name.to_string(), (Kind::Int, expr));
    }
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
            defaults
                .entry(name.clone())
                .or_insert((kind, v.literal(kind)));
        }
    }
    let everywhere = |name: &str| {
        stated
            .get(name)
            .is_some_and(|vs| vs.iter().all(Option::is_some))
            || defaults.contains_key(name)
    };
    let boolean = |name: &str| {
        (stated.get(name).into_iter().flatten().flatten()).any(|v| v.kind() == Kind::Bool)
    };
    for (name, kind, expr) in derived(&everywhere, &boolean, &named) {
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
        // A flag some configs state as a boolean and others (or the arch's default) as 0 or 1
        // is an integer, the boolean its 0 or 1.
        let kind = match (kinds.contains(&Kind::Bool), kinds.contains(&Kind::Float)) {
            (true, _) if kinds.iter().all(|k| *k == Kind::Bool) => Kind::Bool,
            (true, false) => Kind::Int,
            (false, true) => Kind::Float,
            (false, false) => Kind::Int,
            (true, true) => {
                return Err(fail(format!(
                    "{}: `{name}` is a boolean in some configs and a float in others",
                    dir.display()
                )));
            }
        };
        fields.insert(name.to_string(), kind);
    }
    for (name, (kind, _)) in &defaults {
        fields.entry(name.clone()).or_insert(*kind);
    }

    // What a config read at run time states for a field, as a number: read as the configs
    // here are, its own value, then where a `params` entry reads it from.
    let read_at_run_time = |name: &str| -> TokenStream {
        let own = quote!(__at(config, &[#name]).and_then(__number));
        let Some(param) = params.iter().find(|param| param.name == name) else {
            return own;
        };
        let from = match &param.source {
            Source::From { path, default } => {
                let segments = path.split('.');
                let default = default.map(|default| {
                    let default = float(default as f64);
                    quote!(.or(::core::option::Option::Some(#default)))
                });
                quote! {
                    __at(config, &[#(#segments),*])
                        .filter(|stated| !stated.is_boolean())
                        .and_then(__number)
                        #default
                }
            }
            Source::LenOf(path) => {
                let segments = path.split('.');
                quote! {
                    __at(config, &[#(#segments),*])
                        .and_then(::serde_json::Value::as_array)
                        .map(|list| list.len() as f64)
                }
            }
            Source::Value(_) | Source::Expr(_) => quote!(::core::option::Option::<f64>::None),
        };
        match (param.replaces, &param.source) {
            (true, _) => from,
            (false, Source::Value(_) | Source::Expr(_)) => own,
            (false, _) => quote!(#own.or_else(|| #from)),
        }
    };
    let is_fns = fields.keys().map(|name| {
        let ident = is_ident(name);
        let doc = format!(
            "Whether a `config.json` read at run time states `{name}` as this checkpoint's \
             own does."
        );
        quote!(#[doc = #doc] fn #ident(config: &::serde_json::Value) -> bool;)
    });

    let consts = fields.iter().map(|(name, kind)| {
        let ident = const_ident(name);
        let ty = kind.ty();
        let doc = format!("`{name}`.");
        match defaults.get(name) {
            Some((_, expr)) => quote!(#[doc = #doc] const #ident: #ty = #expr;),
            None => quote!(#[doc = #doc] const #ident: #ty;),
        }
    });

    // The facts the arch ties weights under (`tied`), each a boolean of the checkpoint.
    let tying: Vec<String> = (arch_json.get("tied").and_then(Value::as_object))
        .map(|tied| tied.keys().cloned().collect())
        .unwrap_or_default();
    let whether_types = tying.iter().map(|fact| {
        let ident = format_ident!("Whether{}", type_name(fact));
        let doc = format!(
            "Whether `{fact}` holds, as a type ([`Yes`] or [`No`]): what a weight the arch \
             ties under it is stored as follows it."
        );
        quote!(#[doc = #doc] type #ident;)
    });

    // The arch's module in its crate, which names its checkpoints' types: the arch's name.
    let module = format_ident!("{}", snake(&arch.value()));
    let d = proc_macro2::Punct::new('$', proc_macro2::Spacing::Alone);
    let (mut types, mut selected, mut gates) = (Vec::new(), Vec::new(), Vec::new());
    for (i, config) in configs.iter().enumerate() {
        let feature = &config.stem;
        let ident = format_ident!("{}", type_name(&config.stem));
        let doc = format!("`configs/{}/{}.json`.", arch.value(), config.stem);
        // `torch_dtype`, which newer `transformers` writes as `dtype`.
        let dtype = (config.json.get("torch_dtype")).or_else(|| config.json.get("dtype"));
        let elem = match dtype {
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
        // `scale_dtype`: the config's own, else the arch's, else half precision.
        let scale = (config.json.get("scale_dtype")).or_else(|| arch_json.get("scale_dtype"));
        let scale = match scale.map(|stated| (stated, stated.as_str())) {
            None | Some((_, Some("f16"))) => quote!(::half::f16),
            Some((_, Some("bf16"))) => quote!(::half::bf16),
            Some((other, _)) => {
                return Err(fail(format!(
                    "{}: `scale_dtype` is {other}, not `\"f16\"` or `\"bf16\"`",
                    config.path.display()
                )));
            }
        };
        // Each fact the arch ties weights under, as a type: whether it holds here.
        let mut whether = Vec::new();
        for fact in &tying {
            let holds = match stated.get(fact.as_str()).and_then(|of| of[i]) {
                Some(Stated::Bool(true)) => quote!(Yes),
                Some(Stated::Bool(false)) => quote!(No),
                _ => {
                    return Err(fail(format!(
                        "{}: `{fact}`, which `{}` ties weights under, is a boolean every \
                         config states",
                        config.path.display(),
                        arch_path.display()
                    )));
                }
            };
            let ident = format_ident!("Whether{}", type_name(fact));
            whether.push(quote!(type #ident = #holds;));
        }
        let values = fields.iter().filter_map(|(name, kind)| {
            let v = stated.get(name.as_str())?[i]?;
            let (ident, ty, lit) = (const_ident(name), kind.ty(), v.literal(*kind));
            Some(quote!(const #ident: #ty = #lit;))
        });
        // Whether a config read at run time is this checkpoint's, field by field: what it
        // states is what the checkpoint's own config states. A field neither states is the
        // arch's default, which is this checkpoint's where the fields it reads are.
        let is = fields.iter().map(|(name, kind)| {
            let (ident, read) = (is_ident(name), read_at_run_time(name));
            let own = verbatim.get(name.as_str()).and_then(|of| of[i]);
            if let Some(own) = own {
                let own = own.as_float();
                return quote! {
                    fn #ident(config: &::serde_json::Value) -> bool {
                        #read == ::core::option::Option::Some(#own)
                    }
                };
            }
            let field = const_ident(name);
            let this = match kind {
                Kind::Bool => quote!(f64::from(u8::from(Self::#field))),
                Kind::Int => quote!(Self::#field as f64),
                Kind::Float => quote!(Self::#field),
            };
            let mut reads = BTreeSet::new();
            if let Some((_, default)) = defaults.get(name) {
                facts_read(default.clone(), "Self", &mut reads);
            }
            let reads = reads.iter().map(|read| is_ident(read));
            quote! {
                fn #ident(config: &::serde_json::Value) -> bool {
                    match #read {
                        ::core::option::Option::Some(stated) => stated == #this,
                        ::core::option::Option::None => true #(&& Self::#reads(config))*,
                    }
                }
            }
        });
        // Whether the build selects it is this crate's to say: a macro that keeps what it is
        // given where it does, and drops it where it does not.
        let gate = format_ident!("__{module}_{}", snake(&config.stem));
        selected.push(quote! {
            #d crate::#gate! { #d (#d visit)::+! { #d (#d with)* #d crate::#module::#ident } }
        });
        gates.push(quote! {
            #[cfg(feature = #feature)]
            #[doc(hidden)]
            #[macro_export]
            macro_rules! #gate {
                (#d (#d selected:tt)*) => { #d (#d selected)* };
            }

            #[cfg(not(feature = #feature))]
            #[doc(hidden)]
            #[macro_export]
            macro_rules! #gate {
                (#d (#d selected:tt)*) => {};
            }
        });
        types.push(quote! {
            #[doc = #doc]
            #[cfg(feature = #feature)]
            pub struct #ident;

            #[cfg(feature = #feature)]
            impl Checkpoint for #ident {
                #elem
                type Scale = #scale;
                #(#whether)*
                #(#values)*
                #(#is)*
            }
        });
    }

    // Every file read is a dependency of the expansion.
    let declared = [&arch_path, &weights_path];
    let read_files = (declared.into_iter().filter(|p| p.is_file()))
        .chain(configs.iter().map(|c| &c.path))
        .chain(&drift);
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
    let each_doc = format!(
        "Every `{}` checkpoint this build selects, in the order of their configs' names, as \
         types: `checkpoints! {{ visit! {{ with }} }}` is `visit! {{ with C }}` once a selected \
         checkpoint `C`. A build's instantiations are named with it: what an instantiation \
         asks of its checkpoint is checked at each type.",
        arch.value()
    );
    let number = number();
    let all = format_ident!("__{module}_checkpoints");
    // Where the arch's other name for a field is, for a config that states it there.
    let aliased = match aliases.is_empty() {
        true => quote!(hoisted(key)),
        false => {
            let standards = aliases.iter().map(|(standard, _)| standard);
            let alternates = aliases.iter().map(|(_, alternate)| {
                let segments = alternate.split('.');
                quote!(#(#segments),*)
            });
            quote! {
                hoisted(key).or_else(|| {
                    let other: &[&str] = match key {
                        #(#standards => &[#alternates],)*
                        _ => return ::core::option::Option::None,
                    };
                    let (first, rest) = other.split_first()?;
                    rest.iter().try_fold(hoisted(first)?, |at, segment| at.get(segment))
                })
            }
        }
    };
    Ok(quote! {
        #[doc = #trait_doc]
        pub trait Checkpoint {
            /// The element its weights are stored as (`torch_dtype`).
            type Elem;
            /// The element its checkpoints state their scales, their offsets and their
            /// norms' gains in (`scale_dtype`): half precision unless the arch or the config
            /// states `bf16`.
            type Scale;
            #(#whether_types)*
            #(#consts)*
            #(#is_fns)*
        }

        /// What a `config.json` read at run time states under `key`, read as the arch's
        /// configs are: at its top level, else in its `text_config`, else in its
        /// `rope_parameters`, else where the arch's other name for `key` is.
        #[doc(hidden)]
        pub fn __stated<'a>(
            config: &'a ::serde_json::Value,
            key: &str,
        ) -> ::core::option::Option<&'a ::serde_json::Value> {
            let hoisted = |key: &str| {
                config
                    .get(key)
                    .or_else(|| config.get("text_config")?.as_object()?.get(key))
                    .or_else(|| config.get("rope_parameters")?.as_object()?.get(key))
            };
            #aliased
        }

        /// What a `config.json` read at run time states at a path: a key of an object or an
        /// index of a list a step.
        #[doc(hidden)]
        pub fn __at<'a>(
            config: &'a ::serde_json::Value,
            path: &[&str],
        ) -> ::core::option::Option<&'a ::serde_json::Value> {
            let (first, rest) = path.split_first()?;
            rest.iter()
                .try_fold(__stated(config, first)?, |at, segment| match at {
                    ::serde_json::Value::Array(list) => list.get(segment.parse::<usize>().ok()?),
                    other => other.get(segment),
                })
        }

        #number

        /// A fact of a checkpoint that holds, as a type.
        pub struct Yes;
        /// A fact of a checkpoint that does not hold, as a type.
        pub struct No;

        #(#types)*

        #(#gates)*

        #[doc(hidden)]
        #[macro_export]
        macro_rules! #all {
            (#d (#d visit:tt)::+ ! { #d (#d with:tt)* }) => {
                #(#selected)*
            };
        }

        #[doc = #each_doc]
        pub use #all as checkpoints;

        #(#tracked)*
    })
}

/// What every config states for each field, a value a config, and the arch's own defaults.
type Stating<'a> = (
    BTreeMap<&'a str, Vec<Option<Stated>>>,
    Vec<(&'a str, TokenStream)>,
);

/// What each config states, field by field, and the arch's own defaults: a config's numbers
/// and booleans, then the arch's `params` in declaration order. `jsons` is what is read of
/// each config: its normalized JSON, with or without the arch's drift.
fn stated_by<'a>(
    configs: &[Config],
    jsons: &[&'a Value],
    params: &'a [Param],
    arch_path: &Path,
    fail: &dyn Fn(String) -> Error,
) -> Result<Stating<'a>> {
    // What each config states, field by field.
    let mut stated: BTreeMap<&str, Vec<Option<Stated>>> = BTreeMap::new();
    for (i, (config, json)) in configs.iter().zip(jsons).enumerate() {
        let Some(obj) = json.as_object() else {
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

    // The arch's `params`, in declaration order: a value read from the config is that config's
    // (kept where the config states the name itself, unless the param replaces it); a literal or
    // an expression is the arch's default.
    let mut param_defaults: Vec<(&str, TokenStream)> = Vec::new();
    for param in params {
        let name = param.name.as_str();
        match &param.source {
            Source::From { path, default } => {
                for (i, (config, json)) in configs.iter().zip(jsons).enumerate() {
                    let slot = &mut stated
                        .entry(name)
                        .or_insert_with(|| vec![None; configs.len()])[i];
                    if slot.is_some() && !param.replaces {
                        continue;
                    }
                    let v = (path.split('.').try_fold(*json, at_segment))
                        .and_then(Stated::of)
                        .filter(|v| v.kind() != Kind::Bool)
                        .or(default.map(Stated::Int))
                        .ok_or_else(|| {
                            fail(format!(
                                "{}: `params` field `{name}`: the config has no number at \
                                 `{path}`",
                                config.path.display()
                            ))
                        })?;
                    *slot = Some(v);
                }
            }
            Source::LenOf(path) => {
                for (i, (config, json)) in configs.iter().zip(jsons).enumerate() {
                    let slot = &mut stated
                        .entry(name)
                        .or_insert_with(|| vec![None; configs.len()])[i];
                    if slot.is_some() && !param.replaces {
                        continue;
                    }
                    let len = (path.split('.').try_fold(*json, at_segment))
                        .and_then(Value::as_array)
                        .map(Vec::len)
                        .ok_or_else(|| {
                            fail(format!(
                                "{}: `params` field `{name}`: the config has no array `{path}`",
                                config.path.display()
                            ))
                        })?;
                    *slot = Some(Stated::Int(len as u64));
                }
            }
            Source::Value(_) | Source::Expr(_) => {
                let expr = match &param.source {
                    Source::Value(v) => Stated::Int(*v).literal(Kind::Int),
                    Source::Expr(e) => param_expr(e).map_err(|err| {
                        fail(format!(
                            "{}: `params` field `{name}`: {err}",
                            arch_path.display()
                        ))
                    })?,
                    _ => continue,
                };
                if param.replaces {
                    stated.remove(name);
                }
                param_defaults.push((name, expr));
            }
        }
    }
    Ok((stated, param_defaults))
}

/// The function a stated value is read as a number by, where a macro's types say whether a
/// config read at run time states what they do: a boolean is its 0 or 1.
pub(crate) fn number() -> TokenStream {
    quote! {
        /// The number a stated value is, a boolean as its 0 or 1: what a field is read as.
        #[doc(hidden)]
        pub fn __number(stated: &::serde_json::Value) -> ::core::option::Option<f64> {
            match stated {
                ::serde_json::Value::Bool(holds) => {
                    ::core::option::Option::Some(f64::from(u8::from(*holds)))
                }
                ::serde_json::Value::Number(number) => match (number.as_u64(), number.is_f64()) {
                    (::core::option::Option::Some(whole), _) => {
                        ::core::option::Option::Some(whole as f64)
                    }
                    (::core::option::Option::None, true) => number.as_f64(),
                    (::core::option::Option::None, false) => ::core::option::Option::None,
                },
                _ => ::core::option::Option::None,
            }
        }
    }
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
/// trait, in derivation order: a rule may read one derived above it. `has` says whether every
/// checkpoint has a field (stated or defaulted by the arch), `boolean` whether a field is a
/// boolean, and `named` is what the arch's weight shapes name. A rule applies only where every
/// field it reads exists; none treats an absent field as zero. A default the arch declares
/// itself is never replaced by one of these.
fn derived(
    has: &dyn Fn(&str) -> bool,
    boolean: &dyn Fn(&str) -> bool,
    named: &BTreeSet<String>,
) -> Vec<(&'static str, Kind, TokenStream)> {
    let mut out: Vec<(&'static str, Kind, TokenStream)> = Vec::new();
    let mut rule = |name: &'static str, reads: &[&str], expr: TokenStream| {
        let known = |n: &str| has(n) || out.iter().any(|(d, ..)| *d == n);
        if !out.iter().any(|(d, ..)| *d == name) && reads.iter().all(|r| known(r)) {
            out.push((name, Kind::Int, expr));
        }
    };

    // Every arch.
    rule(
        "head_dim",
        &["qk_nope_head_dim", "qk_rope_head_dim"],
        quote!(Self::QK_NOPE_HEAD_DIM + Self::QK_ROPE_HEAD_DIM),
    );
    rule(
        "head_dim",
        &["hidden_size", "num_attention_heads"],
        quote!(Self::HIDDEN_SIZE / Self::NUM_ATTENTION_HEADS),
    );
    rule(
        "num_key_value_heads",
        &["num_attention_heads"],
        quote!(Self::NUM_ATTENTION_HEADS),
    );
    rule(
        "sliding_window_global_remainder",
        &["sliding_window_pattern"],
        quote!(Self::SLIDING_WINDOW_PATTERN - 1),
    );
    // An all-MoE decoder has no dense MLP and states no `intermediate_size`: its one unrouted
    // SwiGLU is the shared expert's.
    if !has("intermediate_size") {
        rule(
            "intermediate_size",
            &["moe_intermediate_size", "shared_expert_intermediate_size"],
            quote!(Self::SHARED_EXPERT_INTERMEDIATE_SIZE),
        );
    }

    // The dims a weight shape names, and what those read.
    let gate = match boolean("attn_output_gate") {
        true => quote!(Self::ATTN_OUTPUT_GATE),
        false => quote!(Self::ATTN_OUTPUT_GATE != 0),
    };
    let dims: [(&'static str, &[&str], TokenStream); 14] = [
        (
            "attn_q_dim",
            &["num_attention_heads", "head_dim"],
            quote!(Self::NUM_ATTENTION_HEADS * Self::HEAD_DIM),
        ),
        (
            "q_gate_dim",
            &["attn_output_gate", "attn_q_dim"],
            quote!(if #gate { 2 * Self::ATTN_Q_DIM } else { Self::ATTN_Q_DIM }),
        ),
        (
            "kv_dim",
            &["num_key_value_heads", "head_dim"],
            quote!(Self::NUM_KEY_VALUE_HEADS * Self::HEAD_DIM),
        ),
        (
            "gdn_value_dim",
            &["linear_num_value_heads", "linear_value_head_dim"],
            quote!(Self::LINEAR_NUM_VALUE_HEADS * Self::LINEAR_VALUE_HEAD_DIM),
        ),
        (
            "gdn_conv_dim",
            &[
                "linear_num_key_heads",
                "linear_key_head_dim",
                "gdn_value_dim",
            ],
            quote!(
                2 * Self::LINEAR_NUM_KEY_HEADS * Self::LINEAR_KEY_HEAD_DIM + Self::GDN_VALUE_DIM
            ),
        ),
        (
            "q_proj_out",
            &[
                "num_attention_heads",
                "qk_nope_head_dim",
                "qk_rope_head_dim",
            ],
            quote!(Self::NUM_ATTENTION_HEADS * (Self::QK_NOPE_HEAD_DIM + Self::QK_ROPE_HEAD_DIM)),
        ),
        (
            "kv_lora_out",
            &["num_attention_heads", "qk_nope_head_dim", "v_head_dim"],
            quote!(Self::NUM_ATTENTION_HEADS * (Self::QK_NOPE_HEAD_DIM + Self::V_HEAD_DIM)),
        ),
        (
            "attn_out",
            &["num_attention_heads", "v_head_dim"],
            quote!(Self::NUM_ATTENTION_HEADS * Self::V_HEAD_DIM),
        ),
        (
            "kv_a_proj_out",
            &["kv_lora_rank", "qk_rope_head_dim"],
            quote!(Self::KV_LORA_RANK + Self::QK_ROPE_HEAD_DIM),
        ),
        (
            "backbone_hidden_size",
            &["hidden_size"],
            quote!(Self::HIDDEN_SIZE),
        ),
        ("global_head_dim", &["head_dim"], quote!(Self::HEAD_DIM)),
        (
            "num_global_key_value_heads",
            &["num_key_value_heads"],
            quote!(Self::NUM_KEY_VALUE_HEADS),
        ),
        (
            "q_global_dim",
            &["num_attention_heads", "global_head_dim"],
            quote!(Self::NUM_ATTENTION_HEADS * Self::GLOBAL_HEAD_DIM),
        ),
        (
            "k_global_dim",
            &["num_global_key_value_heads", "global_head_dim"],
            quote!(Self::NUM_GLOBAL_KEY_VALUE_HEADS * Self::GLOBAL_HEAD_DIM),
        ),
    ];
    // What a shape names, and from the last dim back, what a needed dim reads.
    let mut needed: BTreeSet<&str> = named.iter().map(String::as_str).collect();
    for (name, reads, _) in dims.iter().rev() {
        if needed.contains(name) {
            needed.extend(reads.iter().copied());
        }
    }
    for (name, reads, expr) in dims {
        if needed.contains(name) && !has(name) {
            rule(name, reads, expr);
        }
    }
    out
}

/// One `params` entry of an `arch.json`: the field it defines and where its value comes from.
struct Param {
    name: String,
    source: Source,
    /// It overwrites the config's own field of the same name, where it otherwise only fills an
    /// absent one.
    replaces: bool,
}

enum Source {
    /// `from`: a dotted path into the config, with a `default` for a config that omits it.
    From { path: String, default: Option<u64> },
    /// `expr`: arithmetic over other fields and integers.
    Expr(String),
    /// `value`: a literal.
    Value(u64),
    /// `len_of`: the length of the config's array at a dotted path.
    LenOf(String),
}

fn params(arch_json: &Value) -> Result<Vec<Param>> {
    let Some(list) = arch_json.get("params") else {
        return Ok(Vec::new());
    };
    let list = list
        .as_array()
        .ok_or_else(|| crate::said("`params` is not a list"))?;
    let mut out = Vec::new();
    for entry in list {
        let name = (entry.get("name").and_then(Value::as_str))
            .ok_or_else(|| crate::said("a `params` entry has no `name`"))?
            .to_string();
        let text = |key: &str| entry.get(key).and_then(Value::as_str).map(str::to_string);
        let source = match (
            text("from"),
            text("expr"),
            entry.get("value"),
            text("len_of"),
        ) {
            (Some(path), None, None, None) => Source::From {
                path,
                default: entry.get("default").and_then(Value::as_u64),
            },
            (None, Some(expr), None, None) => Source::Expr(expr),
            (None, None, Some(value), None) => Source::Value(value.as_u64().ok_or_else(|| {
                crate::said(format!(
                    "`params` field `{name}`: `value` is not an unsigned integer"
                ))
            })?),
            (None, None, None, Some(path)) => Source::LenOf(path),
            _ => {
                return Err(crate::said(format!(
                    "`params` field `{name}` states one of `from`, `expr`, `value` and `len_of`"
                )));
            }
        };
        let replaces = entry
            .get("replaces")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        out.push(Param {
            name,
            source,
            replaces,
        });
    }
    Ok(out)
}

/// One step of a dotted path: a key of an object, or an index of a list.
fn at_segment<'a>(at: &'a Value, segment: &str) -> Option<&'a Value> {
    match at {
        Value::Array(list) => list.get(segment.parse::<usize>().ok()?),
        other => other.get(segment),
    }
}

/// A `params` expression as a const expression of the trait: a name is that field, with
/// integers, `+ - * /` (`//` is `/`: the floor quotient), parentheses and `sqrt(x)`, an exact
/// integer root.
fn param_expr(src: &str) -> Result<TokenStream> {
    fn tokens(e: &syn::Expr) -> Result<TokenStream> {
        match e {
            syn::Expr::Path(p) if p.path.get_ident().is_some() => {
                let field = const_ident(&p.path.segments[0].ident.to_string());
                Ok(quote!(Self::#field))
            }
            syn::Expr::Lit(lit) if matches!(lit.lit, syn::Lit::Int(_)) => Ok(quote!(#lit)),
            syn::Expr::Paren(inner) => {
                let inner = tokens(&inner.expr)?;
                Ok(quote!((#inner)))
            }
            syn::Expr::Binary(b)
                if matches!(
                    b.op,
                    syn::BinOp::Add(_)
                        | syn::BinOp::Sub(_)
                        | syn::BinOp::Mul(_)
                        | syn::BinOp::Div(_)
                ) =>
            {
                let (lhs, op, rhs) = (tokens(&b.left)?, &b.op, tokens(&b.right)?);
                Ok(quote!(#lhs #op #rhs))
            }
            syn::Expr::Call(call)
                if matches!(&*call.func, syn::Expr::Path(f) if f.path.is_ident("sqrt"))
                    && call.args.len() == 1 =>
            {
                let inner = tokens(&call.args[0])?;
                Ok(quote!({
                    let n: u64 = #inner;
                    let root = n.isqrt();
                    assert!(root * root == n, "not a perfect square");
                    root
                }))
            }
            _ => Err(crate::said(
                "not a name, an integer, `+ - * /`, parentheses or `sqrt(x)`",
            )),
        }
    }
    let parsed: syn::Expr = syn::parse_str(&src.replace("//", "/"))
        .map_err(|e| crate::said(format!("`{src}` is not an expression: {e}")))?;
    tokens(&parsed).map_err(|e| crate::said(format!("`{src}`: {e}")))
}

/// Every name beneath `v`: the identifiers of its strings (a weight's shape is a list of dim
/// expressions).
fn names(v: &Value, out: &mut BTreeSet<String>) {
    match v {
        Value::String(text) => {
            let words = text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'));
            out.extend(
                words
                    .filter(|w| w.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_'))
                    .map(str::to_string),
            );
        }
        Value::Array(list) => list.iter().for_each(|inner| names(inner, out)),
        Value::Object(obj) => obj.values().for_each(|inner| names(inner, out)),
        _ => {}
    }
}

pub(crate) fn read(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| crate::said(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| crate::said(format!("{}: {e}", path.display())))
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

/// The function that says whether a config read at run time states a field as a checkpoint's
/// own does: `is_<field>`.
pub(crate) fn is_ident(field: &str) -> proc_macro2::Ident {
    format_ident!("is_{}", field.to_lowercase())
}

/// The fields emitted code reads of a checkpoint named `through` there (`Self`, or the type
/// parameter it is generic over): each const it names, `through::FIELD` or
/// `<through as Trait>::FIELD`, by the field's name.
pub(crate) fn facts_read(tokens: TokenStream, through: &str, out: &mut BTreeSet<String>) {
    use proc_macro2::TokenTree;
    let tokens: Vec<TokenTree> = tokens.into_iter().collect();
    let is = |at: usize, punct: char| matches!(tokens.get(at), Some(TokenTree::Punct(p)) if p.as_char() == punct);
    let named = |at: usize, name: &str| matches!(tokens.get(at), Some(TokenTree::Ident(ident)) if ident == name);
    for (at, token) in tokens.iter().enumerate() {
        match token {
            TokenTree::Group(group) => facts_read(group.stream(), through, out),
            TokenTree::Ident(ident) if ident == through => {
                // `through::FIELD`, or `through as Trait>::FIELD`.
                let path = match named(at + 1, "as") {
                    false => Some(at + 1),
                    true => (at + 2..tokens.len())
                        .find(|end| is(*end, '>'))
                        .map(|end| end + 1),
                };
                let Some(path) = path.filter(|path| is(*path, ':') && is(path + 1, ':')) else {
                    continue;
                };
                if let Some(TokenTree::Ident(field)) = tokens.get(path + 2) {
                    let field = field.to_string();
                    let shouted =
                        |c: char| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_';
                    if field.chars().all(shouted) {
                        out.insert(field.to_lowercase());
                    }
                }
            }
            _ => {}
        }
    }
}

/// A field's const: its key in SCREAMING_SNAKE_CASE.
fn const_ident(key: &str) -> proc_macro2::Ident {
    proc_macro2::Ident::new(&key.to_uppercase(), Span::call_site())
}

/// A name as a Rust identifier in snake case: what is no letter or digit becomes `_`.
fn snake(name: &str) -> String {
    let lower = name.chars().map(|c| match c.is_ascii_alphanumeric() {
        true => c.to_ascii_lowercase(),
        false => '_',
    });
    lower.collect()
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

    /// The fields emitted code reads of a checkpoint are the consts it names through the
    /// checkpoint, by either path and at any depth; a type it names there is none.
    #[test]
    fn the_fields_read_are_the_consts_named_through_the_checkpoint() {
        let emitted = quote! {
            const ROWS: u64 = C::HIDDEN_SIZE * W::TOKENS;
            fn eps() -> f64 { [<C as path::Checkpoint>::RMS_NORM_EPS][0] }
            type Elem = <C as path::Checkpoint>::Elem;
            type Tied = C::WhetherTieWordEmbeddings;
        };
        let mut reads = BTreeSet::new();
        facts_read(emitted, "C", &mut reads);
        let reads: Vec<&str> = reads.iter().map(String::as_str).collect();
        assert_eq!(reads, ["hidden_size", "rms_norm_eps"]);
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
