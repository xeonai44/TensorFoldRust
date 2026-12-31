//! Validated, read-only Nemotron Parse checkpoint manifest and its host admission.
//!
//! Port of `zig/src/families/nemotron_parse/checkpoint.zig` (42 lines): `open`
//! validates `config.json` and `preprocessor_config.json` (each bounded to
//! 4 MiB), reads the `model.safetensors` header, admits all 510 tensors through
//! `schema::validate`, and checks the neck's `summary_idxs` values `[0, 1]`.
//! `get` looks a tensor up in the validated header.
//!
//! The Zig `Checkpoint` owns a mapped `st.File`; this host port keeps only the
//! parsed header plus the 16 summary bytes read at open (no payload bytes are
//! mapped), so device upload and payload access stay with the unported HIP
//! loader.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use tensorfold_safetensors::safetensors::{Entry as StEntry, Metadata};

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
    MissingParseTensor,
    BadParseSummary,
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
            Error::MissingParseTensor => "MissingParseTensor",
            Error::BadParseSummary => "BadParseSummary",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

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

/// A validated, header-only Nemotron Parse checkpoint.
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

/// Read the 16 bytes of `summary_idxs` and require the i64 pair `[0, 1]`.
fn check_summary(dir: &Path, meta: &Metadata) -> Result<(), Error> {
    let entry = meta
        .names
        .get(&format!("{}summary_idxs", schema::RADIO))
        .ok_or(Error::MissingParseTensor)?;
    let mut file = fs::File::open(dir.join("model.safetensors")).map_err(|_| Error::Io)?;
    file.seek(SeekFrom::Start((meta.data + entry.start) as u64))
        .map_err(|_| Error::Io)?;
    let mut bytes = [0u8; 16];
    file.read_exact(&mut bytes).map_err(|_| Error::Io)?;
    let first = i64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
    let second = i64::from_le_bytes(bytes[8..].try_into().expect("8 bytes"));
    if first != 0 || second != 1 {
        return Err(Error::BadParseSummary);
    }
    Ok(())
}

impl Checkpoint {
    /// Validate the two JSON manifests, the safetensors tensor schema and the
    /// neck's summary order.
    ///
    /// Upstream: `checkpoint.zig:11  pub fn open`.
    ///
    /// # Errors
    /// [`Error::Config`] / [`Error::Processor`] for an incompatible manifest,
    /// [`Error::Safetensors`] for a malformed header, [`Error::Schema`] when
    /// the tensor schema disagrees, [`Error::BadParseSummary`] when the neck's
    /// indices are not `[0, 1]`, or the file refusals (`Io`, `ManifestTooLarge`,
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
        check_summary(dir, &meta)?;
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
    /// [`Error::MissingParseTensor`] when the validated header lacks the name.
    pub fn get(&self, name: &str) -> Result<&schema::Entry, Error> {
        self.names.get(name).ok_or(Error::MissingParseTensor)
    }

    /// One tensor's header entry (dtype, shape, data-range offsets).
    ///
    /// # Errors
    /// [`Error::MissingParseTensor`] when the validated header lacks the name.
    pub fn entry(&self, name: &str) -> Result<StEntry, Error> {
        let meta = Metadata::read(&self.dir.join("model.safetensors"))?;
        meta.names
            .get(name)
            .cloned()
            .ok_or(Error::MissingParseTensor)
    }
}
