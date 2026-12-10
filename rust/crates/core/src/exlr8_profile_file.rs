//! One unambiguous profile file, with owned JSON or mapped safetensors
//! lifetime and validated qheal targets.
//!
//! Port of `zig/src/core/exlr8_profile_file.zig` (66 lines). The safetensors
//! mapping is leaked into the view (the port's arena stand-in), so the file's
//! bytes live as long as the process, as upstream's mapping lives as long as
//! the file.

use std::path::{Path, PathBuf};

use crate::exlr8_metadata::View;
use crate::exlr8_profiles::Document;
use crate::exlr8_qheal::Overlay;

/// Why a profile is refused (its own set over the manifest's and the qheal's).
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    BadExlr8ProfileName,
    AmbiguousExlr8Manifest,
    FileNotFound,
    Exlr8ManifestIdentity,
    Io,
    Profiles,
    Qheal,
    Metadata,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadExlr8ProfileName => "BadExlr8ProfileName",
            Error::AmbiguousExlr8Manifest => "AmbiguousExlr8Manifest",
            Error::FileNotFound => "FileNotFound",
            Error::Exlr8ManifestIdentity => "Exlr8ManifestIdentity",
            Error::Io => "Io",
            Error::Profiles => "Profiles",
            Error::Qheal => "Qheal",
            Error::Metadata => "Metadata",
        })
    }
}

impl std::error::Error for Error {}

impl From<crate::exlr8_profiles::Error> for Error {
    fn from(_: crate::exlr8_profiles::Error) -> Self {
        Error::Profiles
    }
}

impl From<crate::exlr8_qheal::Error> for Error {
    fn from(_: crate::exlr8_qheal::Error) -> Self {
        Error::Qheal
    }
}

impl From<crate::exlr8_metadata::Error> for Error {
    fn from(_: crate::exlr8_metadata::Error) -> Self {
        Error::Metadata
    }
}

/// One opened profile: the manifest view when it was a safetensors file, and
/// the document (exlr8_profile_file.zig:7 File).
pub struct File {
    pub mapping: Option<View<'static>>,
    pub document: Document<'static>,
}

impl File {
    /// Opens `root/manifests/exlr8-manifest-{name}.json` or its
    /// `.safetensors` twin, exactly one of them, checking the identity and
    /// every qheal target of the payload (exlr8_profile_file.zig:14).
    ///
    /// # Errors
    /// A bad name, both files or neither, a mismatched identity, a read
    /// failure, or the manifest's or the overlay's refusal.
    pub fn open(root: &Path, name: &str) -> Result<File, Error> {
        if name.is_empty() || name == "." || name == ".." {
            return Err(Error::BadExlr8ProfileName);
        }
        if name.contains(['/', '\\', '\0']) {
            return Err(Error::BadExlr8ProfileName);
        }
        let json = root.join(format!("manifests/exlr8-manifest-{name}.json"));
        let tensor = root.join(format!("manifests/exlr8-manifest-{name}.safetensors"));
        let has_json = json.exists();
        let has_tensor = tensor.exists();
        if has_json && has_tensor {
            return Err(Error::AmbiguousExlr8Manifest);
        }
        if !has_json && !has_tensor {
            return Err(Error::FileNotFound);
        }
        let (mapping, document) = if has_json {
            let text = std::fs::read_to_string(&json).map_err(|_| Error::Io)?;
            (None, Document::parse(&text)?)
        } else {
            let bytes = std::fs::read(&tensor).map_err(|_| Error::Io)?;
            let memory: &'static [u8] = Box::leak(bytes.into_boxed_slice());
            let view = View::parse(memory)?;
            let document = Document::from_view(view.clone())?;
            (Some(view), document)
        };
        if document.name != name {
            return Err(Error::Exlr8ManifestIdentity);
        }
        if let Some(payload) = &document.payload {
            let overlay = Overlay::init(payload.clone())?;
            let mut seen = std::collections::HashSet::new();
            for key in payload.names.keys() {
                let target = crate::exlr8_qheal::address(key)?;
                if target.slice || !seen.insert(target.namespace) {
                    continue;
                }
                let base_bytes =
                    std::fs::read(target_path(root, target.namespace)).map_err(|_| Error::Io)?;
                let base_memory: &'static [u8] = Box::leak(base_bytes.into_boxed_slice());
                let base = View::parse(base_memory)?;
                overlay.validate(&base, target.namespace)?;
            }
        }
        Ok(File { mapping, document })
    }
}

/// The file a namespace lives in (exlr8_profile_file.zig:53 targetPath).
///
/// # Panics
/// For a namespace with no dot that is neither the vocabulary nor an extra.
pub fn target_path(root: &Path, namespace: &str) -> PathBuf {
    if namespace == "vocab" {
        return root.join("dense/exlr8-vocab.safetensors");
    }
    if let Some(rest) = namespace.strip_prefix("extra.") {
        return root.join(format!("dense/exlr8-extra-{rest}.safetensors"));
    }
    let dot = namespace.find('.').expect("a dotted namespace");
    let layer = &namespace[dot + 2..];
    if namespace.starts_with("experts.") {
        root.join(format!("experts/exlr8-layer-{layer}.index.safetensors"))
    } else {
        root.join(format!("dense/exlr8-dense-{layer}.safetensors"))
    }
}
