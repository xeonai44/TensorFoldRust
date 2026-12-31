//! Validated, read-only GLM-OCR checkpoint manifest and its host admission.
//!
//! Port of the host side of `zig/src/families/glm_ocr/checkpoint.zig` (38 lines):
//! `open` validates `config.json` and `preprocessor_config.json` (each bounded to
//! 4 MiB), reads the `model.safetensors` header, and admits all 526 BF16 tensors
//! through `schema::validate`. `get` looks a tensor up in the validated header.
//!
//! The Zig `Checkpoint` owns a mapped `st.File`; the host port keeps only the
//! parsed header (`Metadata::read`, no payload bytes read or mapped), so device
//! upload and payload access stay with the unported HIP loader.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use tensorfold_safetensors::safetensors::Metadata;
use tensorfold_safetensors::safetensors::Entry as StEntry;

use crate::config;
use crate::schema;

/// Largest manifest file read, matching upstream's `.limited(4 << 20)`.
pub const MANIFEST_LIMIT: u64 = 4 << 20;

#[derive(Debug)]
pub enum Error {
    Io,
    ManifestTooLarge,
    BadUtf8,
    Config(config::Error),
    Processor(config::Error),
    Schema(schema::Error),
    Safetensors(tensorfold_safetensors::Error),
    MissingGlmOcrTensor,
}

impl Error {
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Error::Io => "Io",
            Error::ManifestTooLarge => "ManifestTooLarge",
            Error::BadUtf8 => "BadUtf8",
            Error::Config(e) => e.name(),
            Error::Processor(e) => e.name(),
            Error::Schema(e) => e.name(),
            Error::Safetensors(_) => "BadSafetensors",
            Error::MissingGlmOcrTensor => "MissingGlmOcrTensor",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl From<config::Error> for Error {
    fn from(e: config::Error) -> Self {
        Error::Config(e)
    }
}

impl From<schema::Error> for Error {
    fn from(e: schema::Error) -> Self {
        Error::Schema(e)
    }
}

impl From<tensorfold_safetensors::Error> for Error {
    fn from(e: tensorfold_safetensors::Error) -> Self {
        Error::Safetensors(e)
    }
}

/// A validated, header-only GLM-OCR checkpoint.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    dir: PathBuf,
    names: BTreeMap<String, schema::Entry>,
    data_start: usize,
    file_size: usize,
}

/// Read one manifest file bounded by [`MANIFEST_LIMIT`].
fn read_manifest(dir: &Path, name: &str) -> Result<String, Error> {
    let path = dir.join(name);
    let len = fs::metadata(&path).map_err(|_| Error::Io)?.len();
    if len > MANIFEST_LIMIT {
        return Err(Error::ManifestTooLarge);
    }
    let bytes = fs::read(&path).map_err(|_| Error::Io)?;
    String::from_utf8(bytes).map_err(|_| Error::BadUtf8)
}

impl Checkpoint {
    /// Validate the two JSON manifests and the safetensors tensor schema.
    ///
    /// Upstream: `checkpoint.zig:11  pub fn open`.
    ///
    /// # Errors
    /// [`Error::Config`] / [`Error::Processor`] for an incompatible manifest,
    /// [`Error::Safetensors`] for a malformed header, [`Error::Schema`] when the
    /// tensor schema disagrees, or the file refusals (`Io`, `ManifestTooLarge`,
    /// `BadUtf8`).
    pub fn open(dir: &Path) -> Result<Checkpoint, Error> {
        let config_bytes = read_manifest(dir, "config.json")?;
        config::validate(&config_bytes).map_err(Error::Config)?;
        let processor_bytes = read_manifest(dir, "preprocessor_config.json")?;
        config::validate_processor(&processor_bytes).map_err(Error::Processor)?;
        let meta = Metadata::read(&dir.join("model.safetensors"))?;
        let mut names = BTreeMap::new();
        for (name, entry) in &meta.names {
            names.insert(
                name.clone(),
                schema::Entry {
                    dtype: entry.dtype,
                    shape: entry.shape.clone(),
                },
            );
        }
        schema::validate(&names)?;
        Ok(Checkpoint {
            dir: dir.to_path_buf(),
            names,
            data_start: meta.data,
            file_size: meta.file_size,
        })
    }

    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    #[must_use]
    pub fn names(&self) -> &BTreeMap<String, schema::Entry> {
        &self.names
    }

    #[must_use]
    pub fn data_start(&self) -> usize {
        self.data_start
    }

    #[must_use]
    pub fn file_size(&self) -> usize {
        self.file_size
    }

    /// One admitted tensor's dtype and shape from the validated header.
    ///
    /// Upstream: `checkpoint.zig:27  pub fn get` (the mapped payload bytes are
    /// not read here).
    ///
    /// # Errors
    /// [`Error::MissingGlmOcrTensor`] when the validated header lacks the name.
    pub fn get(&self, name: &str) -> Result<&schema::Entry, Error> {
        self.names.get(name).ok_or(Error::MissingGlmOcrTensor)
    }

    /// One tensor's header entry (dtype, shape, data-range offsets).
    ///
    /// # Errors
    /// [`Error::MissingGlmOcrTensor`] when the validated header lacks the name.
    pub fn entry(&self, name: &str) -> Result<StEntry, Error> {
        let meta = Metadata::read(&self.dir.join("model.safetensors"))?;
        meta.names
            .get(name)
            .cloned()
            .ok_or(Error::MissingGlmOcrTensor)
    }
}
