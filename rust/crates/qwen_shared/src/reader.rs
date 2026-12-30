//! Owned EXLR8 mappings (format and releases by Kindling AI): manifest format
//! recognition, host directory selection, placement planning, dense matrix
//! record/checksum verification, hash sidecars, the pinned Tessa head identity
//! and the reader identity digest.
//!
//! Port of `zig/src/families/qwen_shared/exlr8_reader.zig` (`manifestFormat`
//! `:7`, `Reader` `:10`, `probe` `:31`, `selected` `:37`, `open` `:88`,
//! `mapped` `:173`, `entry` `:177`, `tensor` `:183`, `matrix` `:186`, `hash`
//! `:223`, `roleBytes` `:243`, `arenaBound` `:251`, `verifyHash` `:273`,
//! `tessa_head` `:299`/`verify` `:304`).
//!
//! Labelled host adaptations: files are read into owned byte buffers instead of
//! mapped through `std.Io.File.MemoryMap` (no device/NVMe and no `unsafe`
//! mmap), so `mapped` parses a `View` borrowing the owned bytes per call and
//! `matrix` hands the verified `Matrix` to a callback rather than returning a
//! self-referential borrow. `deinit` is Rust's `Drop` of the owned buffers and
//! the manifest file's owned mapping. Errors carry the upstream names.

use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use tensorfold_core::exl3_format::f64_of_f16_bits;
use tensorfold_core::exlr8_codebooks::Codebook;
use tensorfold_core::exlr8_dense::{self as dense, Format, Matrix, Side};
use tensorfold_core::exlr8_metadata::{self as metadata, View};
use tensorfold_core::exlr8_profile_file;
use tensorfold_core::exlr8_shapes::{TESSA_VOCAB, by_profile};
use tensorfold_core::safetensors::{Header, Tensor};
use tensorfold_core::wyhash::Wyhash;

use crate::plan::{Plan, PlanError, Problem, Role};

/// Upstream: `exlr8_reader.zig:4  pub const default_profile`.
pub const DEFAULT_PROFILE: &str = "bit235";
/// With no `--variant`, a release without bit235 serves its K4 manifest.
/// Upstream: `exlr8_reader.zig:6  pub const default_variant`.
pub const DEFAULT_VARIANT: &str = "k4";

/// The reader's refusals: upstream's error names plus the host read failures.
#[derive(Debug)]
pub enum Error {
    Plan(PlanError),
    QwenExlr8Profile,
    QwenExlr8Book,
    QwenExlr8Shape,
    QwenExlr8Width,
    QwenExlr8MissingTensor,
    QwenExlr8UnknownTensor,
    QwenExlr8Layers,
    QwenExlr8Experts,
    QwenExlr8File,
    QwenExlr8Version,
    QwenExlr8Geometry,
    QwenExlr8Hash,
    QwenExlr8Overlay,
    QwenExlr8MissingFile,
    SuhNotBlockConstant,
    Exlr8ChecksumMismatch,
    NoExlr8Checksums,
    Dense(dense::Error),
    Metadata(metadata::Error),
    ProfileFile(exlr8_profile_file::Error),
    Io(std::io::Error),
    Json(serde_json::Error),
    StreamTooLong,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Plan(e) => e.fmt(f),
            Error::QwenExlr8Profile => f.write_str("QwenExlr8Profile"),
            Error::QwenExlr8Book => f.write_str("QwenExlr8Book"),
            Error::QwenExlr8Shape => f.write_str("QwenExlr8Shape"),
            Error::QwenExlr8Width => f.write_str("QwenExlr8Width"),
            Error::QwenExlr8MissingTensor => f.write_str("QwenExlr8MissingTensor"),
            Error::QwenExlr8UnknownTensor => f.write_str("QwenExlr8UnknownTensor"),
            Error::QwenExlr8Layers => f.write_str("QwenExlr8Layers"),
            Error::QwenExlr8Experts => f.write_str("QwenExlr8Experts"),
            Error::QwenExlr8File => f.write_str("QwenExlr8File"),
            Error::QwenExlr8Version => f.write_str("QwenExlr8Version"),
            Error::QwenExlr8Geometry => f.write_str("QwenExlr8Geometry"),
            Error::QwenExlr8Hash => f.write_str("QwenExlr8Hash"),
            Error::QwenExlr8Overlay => f.write_str("QwenExlr8Overlay"),
            Error::QwenExlr8MissingFile => f.write_str("QwenExlr8MissingFile"),
            Error::SuhNotBlockConstant => f.write_str("SuhNotBlockConstant"),
            Error::Exlr8ChecksumMismatch => f.write_str("Exlr8ChecksumMismatch"),
            Error::NoExlr8Checksums => f.write_str("NoExlr8Checksums"),
            Error::Dense(e) => e.fmt(f),
            Error::Metadata(e) => e.fmt(f),
            Error::ProfileFile(e) => e.fmt(f),
            Error::Io(e) => f.write_str(io_name(e)),
            Error::Json(_) => f.write_str("Json"),
            Error::StreamTooLong => f.write_str("StreamTooLong"),
            Error::Overflow => f.write_str("Overflow"),
        }
    }
}

impl std::error::Error for Error {}

impl From<PlanError> for Error {
    fn from(e: PlanError) -> Error {
        match e {
            PlanError::QwenExlr8Metadata => Error::Plan(e),
            PlanError::QwenExlr8Shape => Error::QwenExlr8Shape,
            PlanError::QwenExlr8MissingTensor => Error::QwenExlr8MissingTensor,
            PlanError::QwenExlr8UnknownTensor => Error::QwenExlr8UnknownTensor,
            PlanError::QwenExlr8Width => Error::QwenExlr8Width,
            PlanError::QwenExlr8Profile => Error::QwenExlr8Profile,
            PlanError::QwenExlr8Book => Error::QwenExlr8Book,
            PlanError::QwenExlr8Layers => Error::QwenExlr8Layers,
            PlanError::QwenExlr8Experts => Error::QwenExlr8Experts,
            PlanError::QwenExlr8File => Error::QwenExlr8File,
            PlanError::QwenExlr8Version => Error::QwenExlr8Version,
            PlanError::QwenExlr8Geometry => Error::QwenExlr8Geometry,
            PlanError::QwenExlr8Hash => Error::QwenExlr8Hash,
            PlanError::NotQwenExlr8Manifest => Error::Plan(e),
        }
    }
}

/// Upstream: `exlr8_reader.zig:7  pub fn manifestFormat`.
#[must_use]
pub fn manifest_format(text: &str) -> bool {
    text == "exlr8-v2-manifest" || text == "exlr8-v4-manifest"
}

fn io_name(e: &std::io::Error) -> &'static str {
    match e.kind() {
        std::io::ErrorKind::NotFound => "FileNotFound",
        std::io::ErrorKind::PermissionDenied => "AccessDenied",
        _ => "Io",
    }
}

const SELECT_LIMIT: u64 = 4 << 20;
const HASH_LIMIT: u64 = 4096;

fn read_limited(path: &Path, limit: u64) -> Result<Vec<u8>, Error> {
    let file = std::fs::File::open(path).map_err(Error::Io)?;
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(Error::Io)?;
    if bytes.len() as u64 > limit {
        return Err(Error::StreamTooLong);
    }
    Ok(bytes)
}

/// One mapped release file: its relative path, owned bytes, data start and
/// parsed header. Upstream holds a `std.Io.File.MemoryMap` in `Mapped`
/// (`exlr8_reader.zig:13`); the port owns the bytes.
pub struct Mapped {
    pub relative: String,
    pub bytes: Vec<u8>,
    data_start: usize,
    header: Header,
}

impl Mapped {
    #[cfg(test)]
    fn parse(relative: String, bytes: Vec<u8>) -> Result<Mapped, Error> {
        let (data_start, header) = {
            let view = View::parse(&bytes).map_err(Error::Metadata)?;
            (view.data, view.names.clone())
        };
        Ok(Mapped {
            relative,
            bytes,
            data_start,
            header,
        })
    }
}

/// The live EXLR8 reader over owned host buffers.
pub struct Reader {
    pub root: PathBuf,
    pub profile: Option<exlr8_profile_file::File>,
    pub files: Vec<Mapped>,
    pub plan: Option<Plan>,
    pub head_verified: bool,
    pub fingerprint: u64,
    pub digest: [u8; 32],
    profile_name: String,
}

impl Reader {
    /// Upstream: `exlr8_reader.zig:31  pub fn probe`.
    ///
    /// # Errors
    /// The manifest directory selection's read or parse refusal.
    pub fn probe(root: &Path) -> Result<bool, Error> {
        Ok(Reader::selected(root, None)?.is_some())
    }

    /// The manifest name `open` reads: `wanted` when present, else bit235,
    /// else k4, else the first found.
    ///
    /// Upstream: `exlr8_reader.zig:37  pub fn selected`.
    ///
    /// # Errors
    /// The manifest directory's read, a JSON parse, a safetensors manifest
    /// read/parse, or an oversized (> 4 MiB) JSON manifest.
    pub fn selected(root: &Path, wanted: Option<&str>) -> Result<Option<String>, Error> {
        let dir_path = root.join("manifests");
        let dir = match std::fs::read_dir(&dir_path) {
            Ok(dir) => dir,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Error::Io(e)),
        };
        let mut fallback: Option<String> = None;
        for item in dir {
            let item = item.map_err(Error::Io)?;
            let file_name = item.file_name();
            let Some(name) = file_name.to_str() else {
                continue;
            };
            let json = name.ends_with(".json");
            let tensors = name.ends_with(".safetensors");
            if !name.starts_with("exlr8-manifest-") || (!json && !tensors) {
                continue;
            }
            let v: Value = if json {
                let path = dir_path.join(name);
                let bytes = read_limited(&path, SELECT_LIMIT)?;
                serde_json::from_slice(&bytes).map_err(Error::Json)?
            } else {
                let path = dir_path.join(name);
                let bytes = read_limited(&path, u64::MAX - 1)?;
                let view = View::parse(&bytes).map_err(Error::Metadata)?;
                let mut tags = Map::new();
                for key in ["format", "name"] {
                    if let Some(Value::String(s)) = view.meta.get(key) {
                        tags.insert(key.to_owned(), Value::String(s.clone()));
                    }
                }
                Value::Object(tags)
            };
            let Some(object) = v.as_object() else {
                continue;
            };
            let Some(format) = object.get("format").and_then(Value::as_str) else {
                continue;
            };
            if !manifest_format(format) {
                continue;
            }
            let name_owned = match object.get("name") {
                Some(Value::String(s)) => s.clone(),
                _ => name.to_owned(),
            };
            if name_owned == wanted.unwrap_or(DEFAULT_PROFILE) {
                return Ok(Some(name_owned));
            }
            let preferred = wanted.is_none() && name_owned == DEFAULT_VARIANT;
            if fallback.is_none() || preferred {
                fallback = Some(name_owned);
            }
        }
        Ok(fallback)
    }

    /// `variant` is `--variant` (None: bit235, else k4); a release without
    /// that manifest is refused by name.
    ///
    /// Upstream: `exlr8_reader.zig:88  pub fn open`.
    ///
    /// # Errors
    /// The selected manifest's, the profile file's, the dense directory's, the
    /// plan's, a matrix record/checksum's, or a sidecar hash's refusal.
    pub fn open(
        root: &Path,
        variant: Option<&str>,
        why: &mut Problem,
    ) -> Result<Option<Reader>, Error> {
        let chosen = match Reader::selected(root, variant) {
            Ok(Some(chosen)) => chosen,
            Ok(None) => return Ok(None),
            Err(e) => {
                why.set(
                    "manifests",
                    variant.unwrap_or(DEFAULT_PROFILE),
                    &e.to_string(),
                );
                return Err(e);
            }
        };
        if by_profile(&chosen).is_none() {
            why.set("manifest", &chosen, "unknown Qwen EXLR8 profile");
            return Err(Error::QwenExlr8Profile);
        }
        if let Some(name) = variant {
            if chosen != name {
                why.set(
                    "manifest",
                    name,
                    "this release has no manifest for the variant",
                );
                return Err(Error::QwenExlr8Profile);
            }
        }
        let profile_file = match exlr8_profile_file::File::open(root, &chosen) {
            Ok(file) => file,
            Err(e) => {
                why.set("manifest", &chosen, &e.to_string());
                return Err(Error::ProfileFile(e));
            }
        };
        if profile_file.document.payload.is_some() {
            why.set(
                "manifest",
                &chosen,
                "safetensors manifest payload has no Qwen27 placement",
            );
            return Err(Error::QwenExlr8Overlay);
        }
        let manifest_value = Value::Object(profile_file.document.root.clone());
        let mut reader = Reader {
            root: root.to_path_buf(),
            profile: Some(profile_file),
            files: Vec::new(),
            plan: None,
            head_verified: false,
            fingerprint: 0,
            digest: [0u8; 32],
            profile_name: chosen.clone(),
        };
        let dense_path = root.join("dense");
        let dir = std::fs::read_dir(&dense_path).map_err(Error::Io)?;
        let mut catalog = Map::new();
        for item in dir {
            let item = item.map_err(Error::Io)?;
            let file_name = item.file_name();
            let Some(name) = file_name.to_str() else {
                continue;
            };
            if !name.ends_with(".safetensors") {
                continue;
            }
            let rel = format!("dense/{name}");
            let path = root.join(&rel);
            let bytes = match std::fs::read(&path) {
                Ok(bytes) => bytes,
                Err(e) => {
                    why.set(&rel, "file", io_name(&e));
                    return Err(Error::Io(e));
                }
            };
            if chosen == "bit215" && rel == tessa_head::FILE {
                tessa_head::verify(&bytes, why)?;
                reader.head_verified = true;
            }
            let (data_start, header_entries) = {
                let view = View::parse(&bytes).map_err(Error::Metadata)?;
                (view.data, view.names.clone())
            };
            let mut len_bytes = [0u8; 8];
            len_bytes.copy_from_slice(
                bytes
                    .get(..8)
                    .ok_or(Error::Metadata(metadata::Error::BadSafetensors))?,
            );
            let length = usize::try_from(u64::from_le_bytes(len_bytes))
                .map_err(|_| Error::Metadata(metadata::Error::BadSafetensors))?;
            let header_slice = bytes
                .get(8..8usize.saturating_add(length))
                .ok_or(Error::Metadata(metadata::Error::BadSafetensors))?;
            let header: Value = serde_json::from_slice(header_slice).map_err(Error::Json)?;
            catalog.insert(rel.clone(), header);
            reader.files.push(Mapped {
                relative: rel,
                bytes,
                data_start,
                header: header_entries,
            });
        }
        let plan =
            match crate::plan::inspect(&Value::Object(catalog), &manifest_value, &chosen, why) {
                Ok(plan) => plan,
                Err(e) => {
                    if why.text().is_empty() {
                        why.set("manifest", &chosen, &e.to_string());
                    }
                    return Err(Error::from(e));
                }
            };
        reader.plan = Some(plan);
        let entry_count = reader.plan().entries.len();
        for index in 0..entry_count {
            let ent = &reader.plan().entries[index];
            if !ent.matrix() {
                continue;
            }
            let file = ent.file.clone();
            let stored = ent.stored.clone();
            let ent = &reader.plan().entries[index];
            if let Err(e) = reader.verify_matrix(ent, why) {
                if why.text().is_empty() {
                    why.set(&file, &stored, &e.to_string());
                }
                return Err(e);
            }
        }
        reader.seal(why)?;
        Ok(Some(reader))
    }

    /// The plan of an opened reader.
    #[must_use]
    pub fn plan(&self) -> &Plan {
        self.plan.as_ref().expect("an opened reader has a plan")
    }

    /// The manifest profile name the reader was opened with.
    #[must_use]
    pub fn profile_name(&self) -> &str {
        &self.profile_name
    }

    /// The reader's identity fingerprint (Wyhash `| 1`).
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// The reader's SHA-256 identity digest.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    fn file(&self, relative: &str) -> Result<&Mapped, Error> {
        self.files
            .iter()
            .find(|file| file.relative == relative)
            .ok_or(Error::QwenExlr8MissingFile)
    }

    /// The parsed view of the mapped file `relative`.
    ///
    /// Upstream: `exlr8_reader.zig:173  pub fn mapped`.
    ///
    /// # Errors
    /// [`Error::QwenExlr8MissingFile`] or the metadata parse's refusal.
    pub fn mapped(&self, relative: &str) -> Result<View<'_>, Error> {
        let file = self.file(relative)?;
        View::parse(&file.bytes).map_err(Error::Metadata)
    }

    /// The plan entry for a canonical tensor name.
    ///
    /// Upstream: `exlr8_reader.zig:177  pub fn entry`.
    ///
    /// # Errors
    /// [`Error::QwenExlr8MissingTensor`] with `why` filled.
    pub fn entry<'a>(
        &'a self,
        canonical: &str,
        why: &mut Problem,
    ) -> Result<&'a crate::plan::Entry, Error> {
        self.plan().find(canonical).ok_or_else(|| {
            why.set("family", canonical, "missing tensor");
            Error::QwenExlr8MissingTensor
        })
    }

    /// The stored tensor of an entry.
    ///
    /// Upstream: `exlr8_reader.zig:183  pub fn tensor`.
    ///
    /// # Errors
    /// A missing file or stored tensor.
    pub fn tensor(&self, e: &crate::plan::Entry) -> Result<Tensor<'_>, Error> {
        let file = self.file(&e.file)?;
        let entry = file
            .header
            .get(&e.stored)
            .ok_or(Error::QwenExlr8MissingTensor)?;
        let start = file.data_start + entry.start;
        let end = file.data_start + entry.end;
        let data = file
            .bytes
            .get(start..end)
            .ok_or(Error::QwenExlr8MissingTensor)?;
        Ok(Tensor {
            dtype: entry.dtype,
            shape: &entry.shape,
            data,
        })
    }

    /// The matrix of `e`, record and checksum verified, handed to `inspect`
    /// before its borrowed view drops.
    ///
    /// Upstream: `exlr8_reader.zig:186  pub fn matrix`. Labelled adaptation:
    /// the verified matrix is borrowed for the callback instead of returned,
    /// because the owned file bytes and the parsed `View` cannot both be
    /// stored self-referentially without leaking.
    ///
    /// # Errors
    /// The matrix's parse/check refusal, [`Error::QwenExlr8Shape`] for a
    /// record that disagrees, [`Error::SuhNotBlockConstant`],
    /// [`Error::QwenExlr8Hash`] for an unverified packed head,
    /// [`Error::Exlr8ChecksumMismatch`] or [`Error::NoExlr8Checksums`].
    pub fn matrix<R>(
        &self,
        e: &crate::plan::Entry,
        why: &mut Problem,
        inspect: impl FnOnce(&Matrix<'_>) -> R,
    ) -> Result<R, Error> {
        let view = self.mapped(&e.file)?;
        let mut m = match Matrix::from_view(&view, &e.stored) {
            Ok(m) => m,
            Err(err) => {
                why.set(&e.file, &e.stored, &err.to_string());
                return Err(Error::Dense(err));
            }
        };
        if e.packed_head {
            // Kindling AI's Tessa head has no trellis checksum; require its
            // pinned publisher file hash instead.
            if !self.head_verified || e.file != tessa_head::FILE {
                return Err(Error::QwenExlr8Hash);
            }
            let r = m.record;
            if r.format != Format::Int4
                || r.side == Side::Input
                || r.out != e.shape[0]
                || r.r#in != e.shape[1]
                || r.rotation != 0
                || r.group != 32
            {
                why.set(
                    &e.file,
                    &e.stored,
                    "int4 g32 head record disagrees with FORMAT.md",
                );
                return Err(Error::QwenExlr8Shape);
            }
            m.base_verified = true;
            return Ok(inspect(&m));
        }
        if m.record.format != Format::Trellis
            || m.book != Codebook::Pmcgx
            || m.record.half_width() != 2 * e.width
            || m.record.out != e.shape[0]
            || m.record.r#in != e.shape[1]
        {
            why.set(
                &e.file,
                &e.stored,
                "record disagrees with selected profile or family shape",
            );
            return Err(Error::QwenExlr8Shape);
        }
        if m.record.rotation != 0 {
            let bytes = m.data[1]
                .as_ref()
                .expect("the trellis format fills suh")
                .data;
            for block in 0..m.record.r#in / 128 {
                let first = f64_of_f16_bits(u16::from_le_bytes(
                    bytes[block * 256..][..2].try_into().expect("2 bytes"),
                ));
                for i in 0..128 {
                    let scale = f64_of_f16_bits(u16::from_le_bytes(
                        bytes[(block * 128 + i) * 2..][..2]
                            .try_into()
                            .expect("2 bytes"),
                    ));
                    if scale.abs() != first.abs() {
                        why.set(&e.file, &e.stored, "shared suh is not block constant");
                        return Err(Error::SuhNotBlockConstant);
                    }
                }
            }
        }
        match m.verify() {
            Ok(true) => {}
            Ok(false) => {
                why.set(&e.file, &e.stored, "original checksum");
                return Err(Error::Exlr8ChecksumMismatch);
            }
            Err(dense::Error::NoExlr8Checksums) => return Err(Error::NoExlr8Checksums),
            Err(err) => return Err(Error::Dense(err)),
        }
        Ok(inspect(&m))
    }

    /// Verify `e`'s matrix without retaining its borrowed view.
    ///
    /// # Errors
    /// As [`Reader::matrix`].
    pub fn verify_matrix(&self, e: &crate::plan::Entry, why: &mut Problem) -> Result<(), Error> {
        self.matrix(e, why, |_| ())
    }

    fn hash_text(&self, file: &Mapped, why: &mut Problem) -> Result<String, Error> {
        if self.plan().dims.text_only {
            // Tessa ships no hash sidecars; trellis records were verified and
            // the vocabulary file is pinned.
            if file.relative == tessa_head::FILE {
                return Ok(tessa_head::SHA256.to_owned());
            }
            let sum: [u8; 32] = Sha256::digest(&file.bytes).into();
            return Ok(hex_lower(&sum));
        }
        let path = self
            .root
            .join("hashes")
            .join(format!("{}.sha256", file.relative));
        let bytes = match read_limited(&path, HASH_LIMIT) {
            Ok(bytes) => bytes,
            Err(e) => {
                why.set(&file.relative, "sha256", &e.to_string());
                return Err(e);
            }
        };
        let Ok(text) = String::from_utf8(bytes) else {
            why.set(&file.relative, "sha256", "QwenExlr8Hash");
            return Err(Error::QwenExlr8Hash);
        };
        if let Err(e) = verify_hash(&text, &file.relative, &file.bytes, why) {
            let e = Error::from(e);
            if why.text().is_empty() {
                why.set(&file.relative, "sha256", &e.to_string());
            }
            return Err(e);
        }
        let trimmed = text.trim_matches([' ', '\t', '\r', '\n']);
        let hex_text = trimmed.get(..64).ok_or(Error::QwenExlr8Hash)?;
        Ok(hex_text.to_owned())
    }

    fn seal(&mut self, why: &mut Problem) -> Result<(), Error> {
        self.files
            .sort_by(|left, right| left.relative.cmp(&right.relative));
        let mut identity = Wyhash::init(0x0065_786c_7238);
        let mut digest = Sha256::new();
        identity.update(self.profile_name.as_bytes());
        digest.update(self.profile_name.as_bytes());
        for file in &self.files {
            let hash_text = self.hash_text(file, why)?;
            identity.update(file.relative.as_bytes());
            identity.update(hash_text.as_bytes());
            digest.update(file.relative.as_bytes());
            digest.update([0u8]);
            digest.update(hash_text.as_bytes());
        }
        self.fingerprint = identity.final_() | 1;
        self.digest = digest.finalize().into();
        Ok(())
    }

    /// Bytes the plan entries of `role` take as stored tensors, each aligned
    /// to 256 bytes.
    ///
    /// Upstream: `exlr8_reader.zig:243  pub fn roleBytes`.
    ///
    /// # Errors
    /// A missing tensor, an overflow, or a mapped file refusal.
    pub fn role_bytes(&self, role: Role) -> Result<usize, Error> {
        let mut bytes = 0usize;
        for ent in &self.plan().entries {
            if ent.role != role {
                continue;
            }
            let t = self.tensor(ent)?;
            let aligned = t
                .data
                .len()
                .checked_add(255)
                .map(|n| n / 256 * 256)
                .ok_or(Error::Overflow)?;
            bytes = bytes.checked_add(aligned).ok_or(Error::Overflow)?;
        }
        Ok(bytes)
    }

    /// The arena bound of the opened plan.
    ///
    /// Upstream: `exlr8_reader.zig:251  pub fn arenaBound`.
    #[must_use]
    pub fn arena_bound(&self) -> usize {
        arena_bound(self.plan())
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Upstream: `exlr8_reader.zig:273  pub fn verifyHash`.
///
/// # Errors
/// [`PlanError::QwenExlr8Hash`] for a missing, malformed, missized or mismatched
/// digest line.
pub fn verify_hash(
    line: &str,
    relative: &str,
    bytes: &[u8],
    why: &mut Problem,
) -> Result<(), PlanError> {
    let mut fields = line.split_whitespace();
    let Some(hex) = fields.next() else {
        return Err(PlanError::QwenExlr8Hash);
    };
    let Some(second) = fields.next() else {
        return Err(PlanError::QwenExlr8Hash);
    };
    if fields.next().is_some() || hex.len() != 64 {
        return Err(PlanError::QwenExlr8Hash);
    }
    if second != relative {
        let Ok(size) = second.parse::<usize>() else {
            why.set(relative, "sha256", "hash filename");
            return Err(PlanError::QwenExlr8Hash);
        };
        if size != bytes.len() {
            why.set(relative, "sha256", "hash size");
            return Err(PlanError::QwenExlr8Hash);
        }
    }
    let mut wanted = [0u8; 32];
    if decode_hex(hex, &mut wanted).is_err() {
        return Err(PlanError::QwenExlr8Hash);
    }
    let actual: [u8; 32] = Sha256::digest(bytes).into();
    if actual != wanted {
        why.set(relative, "sha256", "file digest");
        return Err(PlanError::QwenExlr8Hash);
    }
    Ok(())
}

fn decode_hex(hex: &str, out: &mut [u8; 32]) -> Result<(), ()> {
    let b = hex.as_bytes();
    if b.len() != 64 {
        return Err(());
    }
    for i in 0..32 {
        let hi = hex_val(b[2 * i]).ok_or(())?;
        let lo = hex_val(b[2 * i + 1]).ok_or(())?;
        out[i] = hi << 4 | lo;
    }
    Ok(())
}

fn hex_val(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

/// The publisher's file identity at kindlingai/ornith-1.5-9b-exlr8-tessa
/// revision e3d1ebe79b.
///
/// Upstream: `exlr8_reader.zig:299  pub const tessa_head`.
pub mod tessa_head {
    use super::{PlanError, Problem, TESSA_VOCAB, verify_hash};

    pub const FILE: &str = TESSA_VOCAB.file;
    pub const SHA256: &str = TESSA_VOCAB.sha256;
    pub const BYTES: usize = TESSA_VOCAB.bytes;

    /// Upstream: `exlr8_reader.zig:304  pub fn verify`.
    ///
    /// # Errors
    /// [`PlanError::QwenExlr8Hash`] when the file size or digest disagrees.
    pub fn verify(data: &[u8], why: &mut Problem) -> Result<(), PlanError> {
        if data.len() != BYTES {
            why.set(FILE, "sha256", "pinned publisher file size");
            return Err(PlanError::QwenExlr8Hash);
        }
        verify_hash(&format!("{SHA256} 2606375888"), FILE, data, why)
    }
}

/// Bytes a packed head entry takes in the arena.
///
/// Upstream: `exlr8_reader.zig:256  arenaBound` packed-head branch.
#[must_use]
pub fn packed_head_bytes(n: usize, k: usize) -> usize {
    n * k / 2 + n * (k / 32) * 2 + n.div_ceil(32) * 8 + 1024
}

/// Bytes a trellis matrix entry takes in the arena (including its jobs at
/// `size_of::<Job>()` each).
///
/// Upstream: `exlr8_reader.zig:261  arenaBound` matrix branch.
#[must_use]
pub fn matrix_bytes(n: usize, k: usize, width: u8) -> usize {
    let job = std::mem::size_of::<tensorfold_core::exlr8_job::Job>();
    n * k * width as usize / 8
        + 2 * (n + k)
        + k
        + (n / 128) * (k / 128) * 8
        + (n / 128) * job
        + 6 * 256
}

/// Bytes a plain BF16 tensor entry takes in the arena.
///
/// Upstream: `exlr8_reader.zig:263  arenaBound` plain branch.
#[must_use]
pub fn plain_bytes(shape: &[usize]) -> usize {
    let mut size = 2usize;
    for &dim in shape {
        size = size.saturating_mul(dim);
    }
    size + 256
}

/// The arena bound: every vision/mtp entry skipped, each entry's bytes summed
/// and the total aligned to 256.
///
/// Upstream: `exlr8_reader.zig:251  pub fn arenaBound`.
#[must_use]
pub fn arena_bound(plan: &Plan) -> usize {
    let mut bytes = 0usize;
    for e in &plan.entries {
        if e.role == Role::Vision || e.role == Role::Mtp {
            continue;
        }
        let size = if e.packed_head {
            packed_head_bytes(e.shape[0], e.shape[1])
        } else if e.matrix() {
            matrix_bytes(e.shape[0], e.shape[1], e.width)
        } else {
            plain_bytes(&e.shape)
        };
        bytes = bytes.saturating_add(size);
    }
    bytes.div_ceil(256) * 256
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::Entry;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tensorfold_core::exl3_format::f64_of_f16_rounded;
    use tensorfold_core::exlr8_job::dense_groups;
    use tensorfold_core::exlr8_layer_fixture::Builder;
    use tensorfold_core::exlr8_pack::Pack;
    use tensorfold_core::exlr8_shapes::ALL;
    use tensorfold_core::xxhash64;

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> TempDir {
            let id = NEXT.fetch_add(1, Ordering::SeqCst);
            let root = std::env::temp_dir()
                .join(format!("tf-qwen-shared-reader-{}-{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).expect("temp dir");
            TempDir(root)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn dummy_plan(dims: tensorfold_core::exlr8_shapes::Dims) -> Plan {
        Plan {
            entries: Vec::new(),
            physical: 0,
            matrices: 0,
            profile: "k4".to_owned(),
            dims,
            unselected: 0,
        }
    }

    fn empty_reader(plan: Plan) -> Reader {
        Reader {
            root: PathBuf::new(),
            profile: None,
            files: Vec::new(),
            plan: Some(plan),
            head_verified: false,
            fingerprint: 0,
            digest: [0u8; 32],
            profile_name: String::new(),
        }
    }

    fn mapped(relative: &str, bytes: Vec<u8>) -> Mapped {
        Mapped::parse(relative.to_owned(), bytes).expect("a mapped fixture")
    }

    fn raw_mapped(relative: &str, bytes: &[u8]) -> Mapped {
        Mapped {
            relative: relative.to_owned(),
            bytes: bytes.to_vec(),
            data_start: 0,
            header: Header::new(),
        }
    }

    fn write_manifests(root: &Path, names: &[&str]) {
        std::fs::create_dir_all(root.join("manifests")).unwrap();
        for name in names {
            let text = format!(
                "{{\"format\":\"exlr8-v4-manifest\",\"name\":\"{name}\",\"layers\":{{}},\"dense\":{{}}}}"
            );
            std::fs::write(
                root.join(format!("manifests/exlr8-manifest-{name}.json")),
                text,
            )
            .unwrap();
        }
    }

    fn half_bytes(bits: &[u16]) -> Vec<u8> {
        bits.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn add(builder: &mut Builder, name: &str, dtype: &str, shape: &[usize], data: &[u8]) {
        let _ = builder.add(name, dtype, shape, Some(data), data.len());
    }

    fn synthetic_ornith(dir: &Path, path: &str, corrupt: bool) -> Result<(), String> {
        let meta = "{\"format\":\"exlr8-v4\",\"scheme\":\"exlr8-trellis-v4\",\"codebooks\":\"pmcgx V2 L20 0xCBAC1FED 0xBCA14C51, E4M3 rounding\",\"layer\":\"0\"}";
        let mut builder = Builder::init(meta);
        let su: Vec<u16> = (0..256)
            .map(|i| f64_of_f16_rounded((1 + i % 7) as f64 / 8.0))
            .collect();
        let sv: Vec<u16> = (0..256)
            .map(|i| f64_of_f16_rounded((2 + i % 5) as f64 / 4.0))
            .collect();
        let su_bytes = half_bytes(&su);
        let sv_bytes = half_bytes(&sv);
        for k in [2u8, 3, 4] {
            let rec: [i64; 8] = [1, 256, 256, i64::from(k), 2, 128, 0, 0];
            let rec_bytes: Vec<u8> = rec.iter().flat_map(|v| v.to_le_bytes()).collect();
            let data_len = 2 * 256 * 16 * usize::from(k);
            let data: Vec<u8> = (0..data_len)
                .map(|i| ((i.wrapping_mul(37) ^ (i >> 8) ^ usize::from(k)) & 255) as u8)
                .collect();
            let mut sums = [0u64; 2];
            for (blk, sum) in sums.iter_mut().enumerate() {
                let mut hasher = xxhash64::Hasher::init(0);
                hasher.update(&data[blk * data.len() / 2..][..data.len() / 2]);
                hasher.update(&su_bytes[blk * 128 * 2..][..128 * 2]);
                hasher.update(&sv_bytes);
                *sum = hasher.final_() ^ u64::from(corrupt && k == 4);
            }
            let sums_bytes: Vec<u8> = sums.iter().flat_map(|v| v.to_le_bytes()).collect();
            let name = |part: &str| format!("mlp.down_proj.k{k}.{part}");
            add(&mut builder, &name("checksum"), "U64", &[2], &sums_bytes);
            add(&mut builder, &name("record"), "I64", &[8], &rec_bytes);
            add(&mut builder, &name("suh"), "F16", &[256], &su_bytes);
            add(&mut builder, &name("svh"), "F16", &[256], &sv_bytes);
            add(
                &mut builder,
                &name("trellis.pmcgx"),
                "U8",
                &[2, data.len() / 2],
                &data,
            );
        }
        builder.write(dir, path).map_err(|e| format!("{e}"))
    }

    fn load_mapped(root: &Path, relative: &str, file: &str) -> Mapped {
        let bytes = std::fs::read(root.join(file)).expect("fixture file");
        mapped(relative, bytes)
    }

    /// Port-added: manifest format recognition matches upstream's two manifest formats.
    #[test]
    fn port_added_manifest_format_recognises_only_the_two_release_formats() {
        assert!(manifest_format("exlr8-v2-manifest"));
        assert!(manifest_format("exlr8-v4-manifest"));
        assert!(!manifest_format("exlr8-manifest"));
        assert!(!manifest_format(""));
    }

    /// Port-added: verify_hash accepts a matching digest (with name or byte size) and refuses mismatches.
    #[test]
    fn port_added_verify_hash_accepts_matching_digest_and_refuses_mismatches() {
        let data = b"exlr8 test bytes";
        let digest = Sha256::digest(data);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        let mut why = Problem::default();
        let rel = "dense/exlr8-dense-000.safetensors";
        verify_hash(&format!("{hex}  {rel}\n"), rel, data, &mut why).unwrap();
        verify_hash(&format!("{hex}  {}", data.len()), rel, data, &mut why).unwrap();
        assert!(verify_hash(&format!("{hex}  wrong"), rel, data, &mut why).is_err());
        assert_eq!(why.text(), format!("EXLR8 {rel}: sha256: hash filename"));
        assert!(verify_hash(&format!("{}  {}", hex, data.len() + 1), rel, data, &mut why).is_err());
        assert_eq!(why.text(), format!("EXLR8 {rel}: sha256: hash size"));
        let bad_digest = format!("{}  {rel}", "0".repeat(64));
        assert!(verify_hash(&bad_digest, rel, data, &mut why).is_err());
        assert_eq!(why.text(), format!("EXLR8 {rel}: sha256: file digest"));
        assert!(verify_hash("short a b", rel, data, &mut why).is_err());
        assert!(verify_hash(&hex, rel, data, &mut why).is_err());
    }

    /// Mirrors `qwen_exlr8_tessa_host.zig:108  test "Tessa EXLR8 publisher
    /// identity refuses changed file size and bytes by filename"`.
    #[test]
    fn tessa_publisher_identity_refuses_changed_file_size_and_bytes_by_filename() {
        let mut why = Problem::default();
        assert!(matches!(
            tessa_head::verify(b"bad bytes", &mut why),
            Err(PlanError::QwenExlr8Hash)
        ));
        assert!(why.text().contains(tessa_head::FILE));
        let original = b"synthetic head bytes";
        let digest: [u8; 32] = Sha256::digest(original).into();
        let hex = hex_lower(&digest);
        let line = format!("{hex} {}", original.len());
        verify_hash(&line, tessa_head::FILE, original, &mut why).unwrap();
        assert!(matches!(
            verify_hash(&line, tessa_head::FILE, b"synthetic head byteX", &mut why),
            Err(PlanError::QwenExlr8Hash)
        ));
        assert!(why.text().contains(tessa_head::FILE));
        assert!(matches!(
            verify_hash(
                &format!("{} 19", tessa_head::SHA256),
                tessa_head::FILE,
                original,
                &mut why
            ),
            Err(PlanError::QwenExlr8Hash)
        ));
    }

    /// Port-added: the pinned Tessa head refuses a file of the wrong size before hashing.
    #[test]
    fn port_added_tessa_head_refuses_wrong_size() {
        let mut why = Problem::default();
        assert_eq!(
            tessa_head::verify(b"not the file", &mut why),
            Err(PlanError::QwenExlr8Hash)
        );
        assert_eq!(
            why.text(),
            format!(
                "EXLR8 {}: sha256: pinned publisher file size",
                tessa_head::FILE
            )
        );
        assert_eq!(tessa_head::BYTES, 2_606_375_888);
    }

    /// Port-added: arena bounds sum entry formulas, skip extras and align to 256.
    #[test]
    fn port_added_arena_bound_sums_entries_skips_extras_and_aligns() {
        let plan = Plan {
            entries: vec![
                Entry {
                    file: "a".into(),
                    stored: "t".into(),
                    canonical: "a".into(),
                    role: Role::Target,
                    layer: Some(0),
                    shape: vec![128, 128],
                    width: 2,
                    packed_head: false,
                },
                Entry {
                    file: "v".into(),
                    stored: "lm_head".into(),
                    canonical: "lm_head.weight".into(),
                    role: Role::Vocab,
                    layer: None,
                    shape: vec![128, 128],
                    width: 0,
                    packed_head: true,
                },
                Entry {
                    file: "m".into(),
                    stored: "mtp.fc.weight".into(),
                    canonical: "mtp.fc.weight".into(),
                    role: Role::Mtp,
                    layer: None,
                    shape: vec![128, 256],
                    width: 0,
                    packed_head: false,
                },
            ],
            physical: 1,
            matrices: 1,
            profile: "bit235".into(),
            dims: ALL[0],
            unselected: 0,
        };
        let want = (matrix_bytes(128, 128, 2) + packed_head_bytes(128, 128)).div_ceil(256) * 256;
        assert_eq!(arena_bound(&plan), want);
    }

    /// Mirrors `qwen_exlr8_ornith_host.zig:152  test "Ornith EXLR8 variant: no
    /// flag reads k4, --variant reads its manifest, and an absent variant is
    /// refused by name"`.
    #[test]
    fn ornith_variant_no_flag_reads_k4_and_absent_variant_refuses_by_name() {
        let tmp = TempDir::new();
        let root = &tmp.0;
        write_manifests(root, &["k2", "k3", "k4"]);
        for (variant, want) in [
            (None, "k4"),
            (Some("k2"), "k2"),
            (Some("k3"), "k3"),
            (Some("k4"), "k4"),
        ] {
            assert_eq!(
                Reader::selected(root, variant).unwrap().as_deref(),
                Some(want)
            );
        }
        let mut why = Problem::default();
        assert!(matches!(
            Reader::open(root, Some("k5"), &mut why),
            Err(Error::QwenExlr8Profile)
        ));
        assert!(why.text().contains("k5"));
        assert!(matches!(
            Reader::open(root, Some("bit235"), &mut why),
            Err(Error::QwenExlr8Profile)
        ));
        assert!(why.text().contains("bit235"));
        write_manifests(root, &["bit235"]);
        assert_eq!(
            Reader::selected(root, None).unwrap().as_deref(),
            Some("bit235")
        );
    }

    /// Mirrors `qwen_exlr8_tessa_host.zig:56  test "Tessa EXLR8 default and
    /// explicit bit215 select the only manifest; unknown variants refuse by
    /// name"` (the external packet's bit215 manifest text is represented by
    /// the equivalent synthetic manifest; no fixture file exists in the repo).
    #[test]
    fn tessa_default_and_explicit_bit215_select_the_only_manifest() {
        let tmp = TempDir::new();
        let root = &tmp.0;
        write_manifests(root, &["bit215"]);
        for variant in [None, Some("bit215")] {
            assert_eq!(
                Reader::selected(root, variant).unwrap().as_deref(),
                Some("bit215")
            );
        }
        let mut why = Problem::default();
        assert!(matches!(
            Reader::open(root, Some("k4"), &mut why),
            Err(Error::QwenExlr8Profile)
        ));
        assert!(why.text().contains("k4"));
    }

    /// Mirrors `qwen_exlr8_ornith_host.zig:209  test "Ornith EXLR8 records: the
    /// selected K4 record and checksum validate, and a flipped checksum or
    /// other width refuses"`.
    #[test]
    fn ornith_records_selected_k4_validates_and_flipped_checksum_or_other_width_refuses() {
        let tmp = TempDir::new();
        let root = &tmp.0;
        synthetic_ornith(root, "good.safetensors", false).unwrap();
        synthetic_ornith(root, "bad.safetensors", true).unwrap();
        let mut reader = empty_reader(dummy_plan(ALL[1]));
        for relative in ["good.safetensors", "bad.safetensors"] {
            let bytes = std::fs::read(root.join(relative)).unwrap();
            reader.files.push(mapped(relative, bytes));
        }
        let mut why = Problem::default();
        let mut e = Entry {
            file: "good.safetensors".to_owned(),
            stored: "mlp.down_proj.k4".to_owned(),
            canonical: "model.layers.0.mlp.down_proj.weight".to_owned(),
            role: Role::Target,
            layer: Some(0),
            shape: vec![256, 256],
            width: 4,
            packed_head: false,
        };
        reader
            .matrix(&e, &mut why, |m| {
                assert_eq!(m.record.half_width(), 8);
            })
            .unwrap();
        e.width = 3;
        assert!(matches!(
            reader.verify_matrix(&e, &mut why),
            Err(Error::QwenExlr8Shape)
        ));
        assert!(why.text().contains("mlp.down_proj.k4"));
        e.width = 4;
        e.file = "bad.safetensors".to_owned();
        assert!(matches!(
            reader.verify_matrix(&e, &mut why),
            Err(Error::Exlr8ChecksumMismatch)
        ));
        assert_eq!(
            why.text(),
            "EXLR8 bad.safetensors: mlp.down_proj.k4: original checksum"
        );
        e.stored = "mlp.down_proj.k2".to_owned();
        e.width = 2;
        reader.verify_matrix(&e, &mut why).unwrap();
    }

    /// Mirrors `qwen_exlr8_tessa_host.zig:122  test "Tessa EXLR8 packed int4
    /// head keeps codes and F16 scales and decodes every nibble exactly"`.
    #[test]
    fn tessa_packed_int4_head_keeps_codes_and_scales_and_decodes_every_nibble() {
        let tmp = TempDir::new();
        let root = &tmp.0;
        let mut builder = Builder::init("{\"format\":\"exlr8-v4\"}");
        let fields: [i64; 8] = [2, 256, 128, 0, 0, 0, 0, 0];
        let fields_bytes: Vec<u8> = fields.iter().flat_map(|v| v.to_le_bytes()).collect();
        let codes: Vec<u8> = (0..256 * 64).map(|i| (i * 37) as u8).collect();
        let scales: Vec<u16> = (0..256 * 4)
            .map(|i| f64_of_f16_rounded((1 + i % 7) as f64 / 8.0))
            .collect();
        let scales_bytes = half_bytes(&scales);
        add(&mut builder, "lm_head.record", "I64", &[8], &fields_bytes);
        add(&mut builder, "lm_head.q4", "U8", &[256, 64], &codes);
        add(&mut builder, "lm_head.s4", "F16", &[256, 4], &scales_bytes);
        builder.write(root, "head.safetensors").unwrap();
        let bytes = std::fs::read(root.join("head.safetensors")).unwrap();
        let mut reader = empty_reader(dummy_plan(ALL[2]));
        reader.files.push(mapped(tessa_head::FILE, bytes));
        let e = Entry {
            file: tessa_head::FILE.to_owned(),
            stored: "lm_head".to_owned(),
            canonical: "lm_head.weight".to_owned(),
            role: Role::Vocab,
            layer: None,
            shape: vec![256, 128],
            width: 0,
            packed_head: true,
        };
        let mut why = Problem::default();
        assert!(matches!(
            reader.verify_matrix(&e, &mut why),
            Err(Error::QwenExlr8Hash)
        ));
        // This fixture models the state after a file hash passes; it is not a
        // receipt for the real publisher payload.
        reader.head_verified = true;
        reader
            .matrix(&e, &mut why, |m| {
                let mut pack = Pack::init();
                let linear = pack.linear(m, [0, 256], [0, 128]).unwrap();
                let tensor = match linear {
                    tensorfold_core::exlr8_pack::Linear::Rows(rows) => rows,
                    tensorfold_core::exlr8_pack::Linear::Trellis(_) => {
                        panic!("the packed head is row-stored")
                    }
                };
                let job = pack.dense_jobs[tensor.job as usize];
                assert_eq!(job.format, 2);
                assert_eq!(
                    &pack.bytes[job.w as usize..][..codes.len()],
                    codes.as_slice()
                );
                assert_eq!(
                    &pack.bytes[job.s as usize..][..scales_bytes.len()],
                    scales_bytes.as_slice()
                );
                let mut decoded = vec![0f32; 256 * 128];
                m.rows(0, 256, &mut decoded).unwrap();
                for (i, got) in decoded.iter().enumerate() {
                    let q: i32 = if i % 2 == 0 {
                        i32::from(codes[i / 2] & 15)
                    } else {
                        i32::from(codes[i / 2] >> 4)
                    };
                    let scale = f64_of_f16_bits(scales[i / 32]) as f32;
                    let want = (q - 8) as f32 * scale;
                    assert_eq!(want.to_bits(), got.to_bits());
                }
                let groups = dense_groups(&pack.dense_jobs);
                assert_eq!(groups.len(), 8);
                for (i, group) in groups.iter().enumerate() {
                    assert_eq!(*group, [0, i as u32]);
                }
            })
            .unwrap();
    }

    /// Mirrors `qwen_exlr8_tessa_host.zig:169  test "Tessa EXLR8 K2 and K3
    /// still require their own record and checksum after head verification"`.
    #[test]
    fn tessa_k2_and_k3_still_require_their_own_record_and_checksum_after_head_verification() {
        for width in [2u8, 3] {
            let tmp = TempDir::new();
            let root = &tmp.0;
            let base = format!("mlp.up_proj.k{width}");
            let rec: [i64; 8] = [1, 128, 128, i64::from(width), 1, 128, 0, 0];
            let rec_bytes: Vec<u8> = rec.iter().flat_map(|v| v.to_le_bytes()).collect();
            let data_len = 128 * 128 * usize::from(width) / 8;
            let data = vec![0x71u8; data_len];
            let scales: Vec<u16> = vec![f64_of_f16_rounded(0.5); 128];
            let scales_bytes = half_bytes(&scales);
            let mut hasher = xxhash64::Hasher::init(0);
            hasher.update(&data);
            hasher.update(&scales_bytes);
            hasher.update(&scales_bytes);
            let sums = [hasher.final_()];
            for case in ["good", "bad", "missing"] {
                let mut builder = Builder::init(
                    "{\"format\":\"exlr8-v4\",\"codebooks\":\"pmcgx V2 L20 0xCBAC1FED 0xBCA14C51, E4M3 rounding\"}",
                );
                add(
                    &mut builder,
                    &format!("{base}.record"),
                    "I64",
                    &[8],
                    &rec_bytes,
                );
                add(
                    &mut builder,
                    &format!("{base}.trellis.pmcgx"),
                    "U8",
                    &[1, data.len()],
                    &data,
                );
                add(
                    &mut builder,
                    &format!("{base}.suh"),
                    "F16",
                    &[128],
                    &scales_bytes,
                );
                add(
                    &mut builder,
                    &format!("{base}.svh"),
                    "F16",
                    &[128],
                    &scales_bytes,
                );
                if case != "missing" {
                    let sum = [sums[0] ^ u64::from(case == "bad")];
                    let sum_bytes: Vec<u8> = sum.iter().flat_map(|v| v.to_le_bytes()).collect();
                    add(
                        &mut builder,
                        &format!("{base}.checksum"),
                        "U64",
                        &[1],
                        &sum_bytes,
                    );
                }
                builder.write(root, &format!("{case}.safetensors")).unwrap();
            }
            let mut reader = empty_reader(dummy_plan(ALL[2]));
            reader.head_verified = true;
            for case in ["good", "bad", "missing"] {
                let rel = format!("{case}.safetensors");
                reader.files.push(load_mapped(root, &rel, &rel));
            }
            let mut e = Entry {
                file: "good.safetensors".to_owned(),
                stored: base.clone(),
                canonical: "unused".to_owned(),
                role: Role::Target,
                layer: Some(0),
                shape: vec![128, 128],
                width,
                packed_head: false,
            };
            let mut why = Problem::default();
            reader.verify_matrix(&e, &mut why).unwrap();
            e.width = if width == 2 { 3 } else { 2 };
            assert!(matches!(
                reader.verify_matrix(&e, &mut why),
                Err(Error::QwenExlr8Shape)
            ));
            e.width = width;
            e.file = "bad.safetensors".to_owned();
            assert!(matches!(
                reader.verify_matrix(&e, &mut why),
                Err(Error::Exlr8ChecksumMismatch)
            ));
            e.file = "missing.safetensors".to_owned();
            assert!(matches!(
                reader.verify_matrix(&e, &mut why),
                Err(Error::NoExlr8Checksums)
            ));
        }
    }

    /// Mirrors `qwen27_exlr8_host.zig:76  test "qwen27 EXLR8: legacy checkpoint
    /// formats never enter manifest-only refusal gates"`.
    #[test]
    fn qwen27_legacy_checkpoint_formats_never_enter_manifest_only_refusal_gates() {
        let tmp = TempDir::new();
        let root = &tmp.0;
        for kind in [
            "BF16",
            "NVFP4",
            "TFQ3",
            "MLX-4bit",
            "EXL3-3.00bpw",
            "EXL3-4.00bpw",
            "Q4_K_M",
            "exlr8-v1",
        ] {
            std::fs::write(
                root.join("config.json"),
                format!("{{\"quantization_config\":{{\"quant_method\":\"{kind}\"}}}}"),
            )
            .unwrap();
            let mut why = Problem::default();
            assert!(
                Reader::open(root, Some("unknown"), &mut why)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(why.text(), "");
        }
    }

    /// Mirrors `qwen27_exlr8_host.zig:128  test "qwen27 EXLR8: legacy manifests
    /// bypass new gates and an unknown v4 profile is named before weight
    /// allocation"`.
    #[test]
    fn qwen27_legacy_manifests_bypass_new_gates_and_unknown_v4_profile_is_named() {
        let tmp = TempDir::new();
        let root = &tmp.0;
        std::fs::create_dir_all(root.join("manifests")).unwrap();
        std::fs::write(
            root.join("manifests/exlr8-manifest-home.json"),
            "{\"format\":\"exlr8-manifest\",\"name\":\"home\"}",
        )
        .unwrap();
        assert!(!Reader::probe(root).unwrap());
        std::fs::write(
            root.join("manifests/exlr8-manifest-future.json"),
            "{\"format\":\"exlr8-v4-manifest\",\"name\":\"future\",\"layers\":{},\"dense\":{}}",
        )
        .unwrap();
        let mut why = Problem::default();
        assert!(matches!(
            Reader::open(root, Some("bit235"), &mut why),
            Err(Error::QwenExlr8Profile)
        ));
        assert!(why.text().contains("future"));
        std::fs::write(
            root.join("manifests/exlr8-manifest-bit235.json"),
            "{\"format\":\"exlr8-v4-manifest\",\"name\":\"bit235\",\"layers\":{},\"dense\":{}}",
        )
        .unwrap();
        assert!(Reader::probe(root).unwrap());
    }

    /// Mirrors `qwen27_exlr8_host.zig:144  test "qwen27 EXLR8: unknown
    /// safetensors manifest profiles are named before weight allocation"`.
    #[test]
    fn qwen27_unknown_safetensors_manifest_profiles_are_named() {
        let tmp = TempDir::new();
        let root = &tmp.0;
        std::fs::create_dir_all(root.join("manifests")).unwrap();
        let header = "{\"__metadata__\":{\"format\":\"exlr8-v4-manifest\",\"name\":\"future-st\"}}";
        let mut bytes = vec![0u8; 8 + header.len()];
        bytes[..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
        bytes[8..].copy_from_slice(header.as_bytes());
        std::fs::write(
            root.join("manifests/exlr8-manifest-future-st.safetensors"),
            &bytes,
        )
        .unwrap();
        let mut why = Problem::default();
        assert!(matches!(
            Reader::open(root, Some("bit235"), &mut why),
            Err(Error::QwenExlr8Profile)
        ));
        assert!(why.text().contains("future-st"));
    }

    /// Port-added: opening a manifest that names a known profile whose release
    /// files are absent fails on the dense directory instead of pretending the
    /// profile is unknown; probe reads a legacy manifest directory as absent.
    #[test]
    fn port_added_known_profile_with_absent_dense_files_fails_on_files_not_profile() {
        let tmp = TempDir::new();
        let root = &tmp.0;
        std::fs::write(root.join("manifests-placeholder.json"), "not a manifest").unwrap();
        assert!(!Reader::probe(root).unwrap());
        write_manifests(root, &["bit235"]);
        // A valid v2 manifest for a known profile without its release files
        // fails on the missing dense directory, not as an unknown profile.
        std::fs::write(
            root.join("manifests/exlr8-manifest-bit235.json"),
            "{\"format\":\"exlr8-v2-manifest\",\"name\":\"bit235\",\"layers\":{}}",
        )
        .unwrap();
        let mut why = Problem::default();
        let err = match Reader::open(root, None, &mut why) {
            Err(e) => e,
            Ok(_) => panic!("missing dense directory must refuse"),
        };
        assert!(matches!(err, Error::Io(_)));
    }

    /// Port-added: the reader digest and fingerprint follow upstream's sorted
    /// file order, pinned Tessa vocabulary hash and SHA-256/Wyhash updates.
    #[test]
    fn port_added_seal_digest_and_fingerprint_follow_sorted_files_and_pinned_tessa_hash() {
        let mut reader = empty_reader(dummy_plan(ALL[2]));
        reader.profile_name = "bit215".to_owned();
        reader.files.push(raw_mapped("dense/b.safetensors", b"bbb"));
        reader.files.push(raw_mapped("dense/a.safetensors", b"aaa"));
        reader
            .files
            .push(raw_mapped(tessa_head::FILE, b"synthetic pinned file"));
        let mut why = Problem::default();
        reader.seal(&mut why).unwrap();
        let hash = |bytes: &[u8]| hex_lower(&Sha256::digest(bytes));
        let mut digest = Sha256::new();
        digest.update(b"bit215");
        let mut identity = Wyhash::init(0x0065_786c_7238);
        identity.update(b"bit215");
        for (rel, text) in [
            ("dense/a.safetensors", hash(b"aaa")),
            ("dense/b.safetensors", hash(b"bbb")),
            (tessa_head::FILE, tessa_head::SHA256.to_owned()),
        ] {
            digest.update(rel.as_bytes());
            digest.update([0u8]);
            digest.update(text.as_bytes());
            identity.update(rel.as_bytes());
            identity.update(text.as_bytes());
        }
        let want_digest: [u8; 32] = digest.finalize().into();
        assert_eq!(reader.digest(), want_digest);
        assert_eq!(reader.fingerprint(), identity.final_() | 1);
        assert_eq!(
            reader
                .files
                .iter()
                .map(|f| f.relative.as_str())
                .collect::<Vec<_>>(),
            vec![
                "dense/a.safetensors",
                "dense/b.safetensors",
                tessa_head::FILE
            ]
        );
    }

    /// Port-added: a non-text-only release verifies each file's hash sidecar
    /// and keeps the trimmed 64-hex digest text in the reader digest.
    #[test]
    fn port_added_sidecar_hash_verifies_and_feeds_the_digest() {
        let tmp = TempDir::new();
        let root = &tmp.0;
        std::fs::create_dir_all(root.join("hashes/dense")).unwrap();
        let bytes = b"dense release bytes";
        let digest: [u8; 32] = Sha256::digest(bytes).into();
        let hex = hex_lower(&digest);
        std::fs::write(
            root.join("hashes/dense/a.safetensors.sha256"),
            format!("{hex}  dense/a.safetensors\n"),
        )
        .unwrap();
        let mut reader = empty_reader(dummy_plan(ALL[1]));
        reader.root = root.clone();
        reader.profile_name = "k4".to_owned();
        reader.files.push(raw_mapped("dense/a.safetensors", bytes));
        let mut why = Problem::default();
        reader.seal(&mut why).unwrap();
        let mut sha = Sha256::new();
        sha.update(b"k4");
        sha.update(b"dense/a.safetensors");
        sha.update([0u8]);
        sha.update(hex.as_bytes());
        let want: [u8; 32] = sha.finalize().into();
        assert_eq!(reader.digest(), want);
        // A missing sidecar names the file and refuses.
        let mut broken = empty_reader(dummy_plan(ALL[1]));
        broken.root = root.clone();
        broken.profile_name = "k4".to_owned();
        broken
            .files
            .push(raw_mapped("dense/missing.safetensors", b"x"));
        let mut why = Problem::default();
        assert!(matches!(broken.seal(&mut why), Err(Error::Io(_))));
        assert!(why.text().contains("dense/missing.safetensors"));
    }

    /// Port-added: roleBytes aligns each stored tensor to 256 bytes and entry
    /// names a missing canonical tensor.
    #[test]
    fn port_added_role_bytes_aligns_stored_tensors_and_entry_names_missing() {
        let tmp = TempDir::new();
        let root = &tmp.0;
        let mut builder = Builder::init("{\"format\":\"exlr8-v4\"}");
        let data = vec![7u8; 300];
        add(&mut builder, "lm_head.weight", "BF16", &[150], &data);
        builder.write(root, "vocab.safetensors").unwrap();
        let bytes = std::fs::read(root.join("vocab.safetensors")).unwrap();
        let mut plan = dummy_plan(ALL[2]);
        plan.entries.push(Entry {
            file: "dense/exlr8-vocab.safetensors".to_owned(),
            stored: "lm_head.weight".to_owned(),
            canonical: "lm_head.weight".to_owned(),
            role: Role::Vocab,
            layer: None,
            shape: vec![150],
            width: 0,
            packed_head: false,
        });
        let mut reader = empty_reader(plan);
        reader
            .files
            .push(mapped("dense/exlr8-vocab.safetensors", bytes));
        assert_eq!(reader.role_bytes(Role::Vocab).unwrap(), 512);
        let mut why = Problem::default();
        assert!(matches!(
            reader.entry("missing.weight", &mut why),
            Err(Error::QwenExlr8MissingTensor)
        ));
        assert!(matches!(
            reader.mapped("dense/nope.safetensors"),
            Err(Error::QwenExlr8MissingFile)
        ));
    }
}
