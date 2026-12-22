// SPDX-License-Identifier: Apache-2.0
//! The declarations written in a crate's sources. A macro that reads another's declarations
//! reads them here, as they are written: the declarations are the scan, and nothing else says
//! what they state.

use std::path::{Path, PathBuf};

use proc_macro2::{Span, TokenStream};
use syn::{Error, Result};

/// What went wrong reading `path`, as an error of the macro that reads it.
pub(crate) fn within(path: &Path, error: impl std::fmt::Display) -> Error {
    Error::new(Span::call_site(), format!("{}: {error}", path.display()))
}

/// One `name! { … }` as it stands in a file: the module it is in, and what it holds.
pub(crate) struct Written {
    pub(crate) file: PathBuf,
    pub(crate) module: Vec<String>,
    pub(crate) tokens: TokenStream,
}

/// Every `name! { … }` written in `source`, a Rust file's text: wherever it stands, under any
/// path and in any module. Each comes with the modules of the file it is inside.
pub(crate) fn written(source: &str, name: &str) -> Result<Vec<(Vec<String>, TokenStream)>> {
    fn walk(
        tokens: TokenStream,
        name: &str,
        module: &mut Vec<String>,
        out: &mut Vec<(Vec<String>, TokenStream)>,
    ) {
        use proc_macro2::{Delimiter, TokenTree};
        let tokens: Vec<TokenTree> = tokens.into_iter().collect();
        for (at, token) in tokens.iter().enumerate() {
            let TokenTree::Group(group) = token else {
                continue;
            };
            let invoked = at >= 2
                && matches!(&tokens[at - 2], TokenTree::Ident(found) if found == name)
                && matches!(&tokens[at - 1], TokenTree::Punct(bang) if bang.as_char() == '!');
            if invoked && group.delimiter() == Delimiter::Brace {
                out.push((module.clone(), group.stream()));
                continue;
            }
            // `mod name { … }`: what it declares is in that module.
            let inner = match (at >= 2).then(|| (&tokens[at - 2], &tokens[at - 1])) {
                Some((TokenTree::Ident(word), TokenTree::Ident(name))) if word == "mod" => {
                    Some(name.to_string())
                }
                _ => None,
            };
            let entered = inner.is_some();
            module.extend(inner);
            walk(group.stream(), name, module, out);
            if entered {
                module.pop();
            }
        }
    }
    let mut out = Vec::new();
    walk(source.parse()?, name, &mut Vec::new(), &mut out);
    Ok(out)
}

/// Every `name! { … }` of the Rust files under `dir`, in the files' order by path. A file's
/// own module is its path under `dir`, a crate root or a `mod.rs` being its directory's.
pub(crate) fn invocations(dir: &Path, name: &str) -> Result<Vec<Written>> {
    let mut out = Vec::new();
    for path in sources(dir)? {
        let source = std::fs::read_to_string(&path).map_err(|e| within(&path, e))?;
        let found = written(&source, name).map_err(|e| within(&path, e))?;
        let under = path.strip_prefix(dir).unwrap_or(&path).with_extension("");
        let mut file: Vec<String> = (under.iter())
            .map(|part| part.to_string_lossy().into_owned())
            .collect();
        if matches!(
            file.last().map(String::as_str),
            Some("lib" | "main" | "mod")
        ) {
            file.pop();
        }
        for (module, tokens) in found {
            out.push(Written {
                file: path.clone(),
                module: [file.clone(), module].concat(),
                tokens,
            });
        }
    }
    Ok(out)
}

/// The Rust files under `dir`, in order by path.
pub(crate) fn sources(dir: &Path) -> Result<Vec<PathBuf>> {
    fn files(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_dir() {
                files(&path, out)?;
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
        Ok(())
    }
    let mut paths = Vec::new();
    files(dir, &mut paths).map_err(|e| within(dir, e))?;
    paths.sort();
    Ok(paths)
}
