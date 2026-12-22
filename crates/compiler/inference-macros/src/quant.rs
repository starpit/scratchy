// SPDX-License-Identifier: Apache-2.0
//! `quant!`: the quant presets as Rust types, flattened.
//!
//! - **Storages.** Each key of the schemes file is a type of the `storage` module, with one
//!   const parameter per entry of its `params`: `"mlx-affine"` is
//!   `storage::MlxAffine<const BITS: u64, const GROUP_SIZE: u64>`, `"dense"` is `storage::Dense`.
//! - **Presets.** Every `<dir>/<preset>.json` is a type under `#[cfg(feature = "<preset>")]`
//!   implementing `Quant`. Its `scheme.default` is the storage type it names with its
//!   parameters applied, `Quant::SchemeDefault` (`storage::MlxAffine<4, 64>`).
//! - **The other leaves** are named by their path (`scheme.experts`). `Quant` has one item per
//!   leaf every preset states: a const for a number or a boolean, and an associated type for a
//!   string, whose values are the types of a module named after the path (`"stacked"` is
//!   `scheme_experts::Stacked`). A number or a boolean only some presets state is a const of
//!   those presets' own types. A string only some presets state, a list and a `null` are not
//!   generated.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use proc_macro2::{Ident, Span, TokenStream};
use quote::{format_ident, quote};
use serde_json::Value;
use syn::{Error, LitStr, Result};

use crate::checkpoint::{Kind, Stated, read, type_name};

/// One leaf a preset states.
#[derive(Clone, Debug)]
enum Leaf {
    Value(Stated),
    Name(String),
}

/// A preset's leaves by path, objects descended.
fn leaves(v: &Value, path: &mut Vec<String>, out: &mut BTreeMap<String, Leaf>) {
    match v {
        Value::Object(obj) => {
            for (key, inner) in obj {
                path.push(key.clone());
                leaves(inner, path, out);
                path.pop();
            }
        }
        Value::String(s) => {
            out.insert(path.join("."), Leaf::Name(s.clone()));
        }
        other => {
            if let Some(stated) = Stated::of(other) {
                out.insert(path.join("."), Leaf::Value(stated));
            }
        }
    }
}

/// A path's words: its segments, split where a character is not a letter or a digit.
fn words(path: &str) -> impl Iterator<Item = &str> {
    path.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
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

/// The path of a preset's default storage, which becomes [`storage_type`] rather than leaves.
const DEFAULT: &str = "scheme.default";

/// A storage scheme's parameters and the values each may take, by scheme name.
type Schemes = BTreeMap<String, Vec<(String, Vec<u64>)>>;

fn schemes(json: &Value, at: &Path) -> std::result::Result<Schemes, String> {
    let obj = json
        .as_object()
        .ok_or_else(|| format!("{}: not a JSON object", at.display()))?;
    let mut out = Schemes::new();
    for (name, scheme) in obj {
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
                    format!(
                        "{}: `{name}.params.{param}` is not a list of integers",
                        at.display()
                    )
                })?;
            params.push((param.clone(), allowed));
        }
        out.insert(name.clone(), params);
    }
    Ok(out)
}

/// A preset's `scheme.default`, `{"storage": <scheme>, <param>: <value>, …}`, as that scheme's
/// storage type with its parameters applied.
fn storage_type(
    default: Option<&Value>,
    schemes: &Schemes,
) -> std::result::Result<TokenStream, String> {
    let obj = (default.and_then(Value::as_object)).ok_or(format!("no `{DEFAULT}` object"))?;
    let name = (obj.get("storage").and_then(Value::as_str))
        .ok_or(format!("`{DEFAULT}.storage` names no scheme"))?;
    let params = schemes.get(name).ok_or_else(|| {
        let known: Vec<&str> = schemes.keys().map(String::as_str).collect();
        format!(
            "`{DEFAULT}.storage` is `{name}`, not one of the schemes: {}",
            known.join(", ")
        )
    })?;
    if let Some(extra) = obj
        .keys()
        .find(|k| *k != "storage" && params.iter().all(|(p, _)| p != *k))
    {
        return Err(format!("`{DEFAULT}.{extra}` is no parameter of `{name}`"));
    }
    let mut args = Vec::new();
    for (param, allowed) in params {
        let value = (obj.get(param).and_then(Value::as_u64)).ok_or(format!(
            "`{DEFAULT}` states no `{param}`, which `{name}` takes"
        ))?;
        if !allowed.contains(&value) {
            return Err(format!(
                "`{DEFAULT}.{param}` is {value}; `{name}` takes one of {allowed:?}"
            ));
        }
        args.push(proc_macro2::Literal::u64_unsuffixed(value));
    }
    let ident = format_ident!("{}", type_name(name));
    Ok(match args.is_empty() {
        true => quote!(storage::#ident),
        false => quote!(storage::#ident<#(#args),*>),
    })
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
    let schemes = schemes(&read(&schemes_path).map_err(&fail)?, &schemes_path).map_err(&fail)?;

    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map_err(|e| fail(format!("{}: {e}", dir.display())))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    let mut presets: Vec<(String, PathBuf, BTreeMap<String, Leaf>)> = Vec::new();
    let mut defaults: Vec<TokenStream> = Vec::new();
    for path in paths {
        let stem = (path.file_stem().and_then(|s| s.to_str()))
            .ok_or_else(|| fail(format!("{}: not a UTF-8 file name", path.display())))?
            .to_string();
        let json = read(&path).map_err(&fail)?;
        let default = storage_type(json.pointer("/scheme/default"), &schemes)
            .map_err(|e| fail(format!("{}: {e}", path.display())))?;
        defaults.push(default);
        let mut found = BTreeMap::new();
        leaves(&json, &mut Vec::new(), &mut found);
        found.retain(|leaf, _| !leaf.starts_with(&format!("{DEFAULT}.")));
        presets.push((stem, path, found));
    }
    let Some((_, _, first)) = presets.first() else {
        return Err(fail(format!("{}: no preset", dir.display())));
    };

    // The trait's items: the leaves every preset states.
    let mut consts: BTreeMap<&str, Kind> = BTreeMap::new();
    let mut names: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for path in first.keys() {
        let stated: Vec<&Leaf> = presets.iter().filter_map(|(.., l)| l.get(path)).collect();
        if stated.len() != presets.len() {
            continue;
        }
        let kinds: Vec<Option<Kind>> = (stated.iter())
            .map(|leaf| match leaf {
                Leaf::Value(v) => Some(v.kind()),
                Leaf::Name(_) => None,
            })
            .collect();
        if kinds.iter().all(Option::is_none) {
            let mut values: Vec<&str> = (stated.iter())
                .filter_map(|leaf| match leaf {
                    Leaf::Name(n) => Some(n.as_str()),
                    Leaf::Value(_) => None,
                })
                .collect();
            values.sort();
            values.dedup();
            names.insert(path, values);
            continue;
        }
        let kinds: Vec<Kind> = kinds.into_iter().flatten().collect();
        let all = |k: Kind| kinds.iter().all(|x| *x == k);
        let kind = match () {
            () if kinds.len() != presets.len() => None,
            () if all(Kind::Bool) => Some(Kind::Bool),
            () if kinds.contains(&Kind::Bool) => None,
            () if kinds.contains(&Kind::Float) => Some(Kind::Float),
            () => Some(Kind::Int),
        };
        let Some(kind) = kind else {
            return Err(fail(format!(
                "{}: `{path}` is not one kind of value in every preset",
                dir.display()
            )));
        };
        consts.insert(path, kind);
    }

    let const_ident = |path: &str| {
        let name: Vec<String> = words(path).map(str::to_uppercase).collect();
        Ident::new(&name.join("_"), Span::call_site())
    };
    let type_ident = |path: &str| format_ident!("{}", type_name(path));
    let module_ident = |path: &str| {
        let name: Vec<String> = words(path).map(str::to_lowercase).collect();
        Ident::new(&name.join("_"), Span::call_site())
    };

    let trait_consts = consts.iter().map(|(path, kind)| {
        let (ident, ty, doc) = (const_ident(path), kind.ty(), format!("`{path}`."));
        quote!(#[doc = #doc] const #ident: #ty;)
    });
    let trait_types = names.keys().map(|path| {
        let (ident, doc) = (type_ident(path), format!("`{path}`."));
        quote!(#[doc = #doc] type #ident;)
    });
    let modules = names.iter().map(|(path, values)| {
        let module = module_ident(path);
        let doc = format!("The values of `{path}`.");
        let types = values.iter().map(|value| {
            let (ident, doc) = (type_ident(value), format!("`\"{value}\"`."));
            quote!(#[doc = #doc] pub struct #ident;)
        });
        quote! {
            #[doc = #doc]
            pub mod #module {
                #(#types)*
            }
        }
    });

    let storages = schemes.iter().map(|(name, params)| {
        let ident = type_ident(name);
        let generics = params.iter().map(|(param, _)| {
            let param = Ident::new(&param.to_uppercase(), Span::call_site());
            quote!(const #param: u64)
        });
        let takes: Vec<String> = (params.iter())
            .map(|(param, allowed)| format!(" `{param}` is one of {allowed:?}."))
            .collect();
        let doc = format!("`\"{name}\"`.{}", takes.concat());
        match params.is_empty() {
            true => quote!(#[doc = #doc] pub struct #ident;),
            false => quote!(#[doc = #doc] pub struct #ident<#(#generics),*>;),
        }
    });

    let types = presets
        .iter()
        .zip(&defaults)
        .map(|((stem, _, found), default)| {
            let ident = type_ident(stem);
            let doc = format!("`{}/{stem}.json`.", dir_name.value());
            let own = found.iter().filter_map(|(path, leaf)| {
                let Leaf::Value(v) = leaf else {
                    return None;
                };
                if consts.contains_key(path.as_str()) {
                    return None;
                }
                let (ident, kind, doc) = (const_ident(path), v.kind(), format!("`{path}`."));
                let (ty, lit) = (kind.ty(), v.literal(kind));
                Some(quote!(#[doc = #doc] pub const #ident: #ty = #lit;))
            });
            let values = consts.iter().filter_map(|(path, kind)| {
                let Leaf::Value(v) = found.get(*path)? else {
                    return None;
                };
                let (ident, ty, lit) = (const_ident(path), kind.ty(), v.literal(*kind));
                Some(quote!(const #ident: #ty = #lit;))
            });
            let chosen = names.keys().filter_map(|path| {
                let Leaf::Name(value) = found.get(*path)? else {
                    return None;
                };
                let (ident, module, value) =
                    (type_ident(path), module_ident(path), type_ident(value));
                Some(quote!(type #ident = #module::#value;))
            });
            quote! {
                #[doc = #doc]
                #[cfg(feature = #stem)]
                pub struct #ident;

                #[cfg(feature = #stem)]
                impl Quant for #ident {
                    type SchemeDefault = #default;
                    #(#chosen)*
                    #(#values)*
                }

                #[cfg(feature = #stem)]
                impl #ident {
                    #(#own)*
                }
            }
        });

    // Every file read is a dependency of the expansion.
    let read_files = std::iter::once(&schemes_path).chain(presets.iter().map(|(_, p, _)| p));
    let tracked = read_files.map(|path| {
        let path = path.to_string_lossy();
        quote!(
            const _: &[u8] = include_bytes!(#path);
        )
    });

    Ok(quote! {
        /// A quant preset: what every preset's JSON states.
        pub trait Quant {
            /// `scheme.default`: the storage of a weight no override names.
            type SchemeDefault;
            #(#trait_types)*
            #(#trait_consts)*
        }

        /// How a weight is stored: the schemes, each with its parameters.
        pub mod storage {
            #(#storages)*
        }

        #(#modules)*

        #(#types)*

        #(#tracked)*
    })
}
