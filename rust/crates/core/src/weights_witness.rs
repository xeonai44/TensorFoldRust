//! An engine witness's backend-neutral half: stamps before the load, every weight byte once ready, one hash thread.
//!
//! Port of `zig/src/native/weights_witness.zig` (247 lines). Upstream's
//! allocator/IO/thread become owned paths and synchronous publication on
//! `start` (the observable pending -> known transition is the same for the
//! host tests); the backend's stamp/keep/tail become [`WitnessBackend`].

use crate::checkpoint_identity::{self, Content, Options};
use crate::digest_key::Key;
use crate::disk_identity::{self};
use crate::engine_witness::{Facts, Known, Reason, Source};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::path::{Path, PathBuf};

/// Shard workers beside live serving: one, so a hash takes one core and one stream of reads from the decode.
///
/// Upstream: `weights_witness.zig:13  pub const workers`.
pub const WORKERS: usize = 1;

/// The backend half of an engine's attestation: domain, extra file stamps, kept facts and tail.
pub trait WitnessBackend: Default {
    const DOMAIN: &'static str;

    /// Extra files the load reads and must stamp (e.g. a captured kernel set).
    fn stamp(&mut self, _paths: &mut Vec<PathBuf>) {}

    /// What the path binds beside the weights.
    fn keep(&mut self, _h: &mut Sha256) {}

    /// The backend's trailing words, hashed last.
    fn tail(&self) -> Vec<u8>;
}

/// Why an execution witness refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    FilesChanged,
    UnindexedExtraShards,
    DigestFileChanged,
    ShardBytesDiffer,
    FileShrank,
    Stopped,
    FileNotFound,
    BadIndex,
    UnverifiedPersistence,
    IndexedShardMissing,
    IdentityTfq3TableTruncated,
    BadHeader,
    NoPath,
    Other(String),
}

impl Error {
    pub fn name(&self) -> &str {
        match self {
            Error::FilesChanged => "FilesChanged",
            Error::UnindexedExtraShards => "UnindexedExtraShards",
            Error::DigestFileChanged => "DigestFileChanged",
            Error::ShardBytesDiffer => "ShardBytesDiffer",
            Error::FileShrank => "FileShrank",
            Error::Stopped => "Stopped",
            Error::FileNotFound => "FileNotFound",
            Error::BadIndex => "BadIndex",
            Error::UnverifiedPersistence => "UnverifiedPersistence",
            Error::IndexedShardMissing => "IndexedShardMissing",
            Error::IdentityTfq3TableTruncated => "IdentityTfq3TableTruncated",
            Error::BadHeader => "BadHeader",
            Error::NoPath => "NoPath",
            Error::Other(s) => s,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}
impl std::error::Error for Error {}

impl From<checkpoint_identity::Error> for Error {
    fn from(e: checkpoint_identity::Error) -> Error {
        match e {
            checkpoint_identity::Error::DigestFileChanged => Error::DigestFileChanged,
            checkpoint_identity::Error::ShardBytesDiffer => Error::ShardBytesDiffer,
            checkpoint_identity::Error::FileShrank => Error::FileShrank,
            checkpoint_identity::Error::Stopped => Error::Stopped,
            checkpoint_identity::Error::FileNotFound => Error::FileNotFound,
            checkpoint_identity::Error::BadIndex => Error::BadIndex,
            other => Error::Other(other.to_string()),
        }
    }
}

impl From<disk_identity::Error> for Error {
    fn from(e: disk_identity::Error) -> Error {
        match e {
            disk_identity::Error::FileNotFound => Error::FileNotFound,
            disk_identity::Error::IndexedShardMissing => Error::IndexedShardMissing,
            disk_identity::Error::IdentityTfq3TableTruncated => Error::IdentityTfq3TableTruncated,
            disk_identity::Error::DigestFileChanged => Error::DigestFileChanged,
            disk_identity::Error::UnverifiedPersistence => Error::UnverifiedPersistence,
            disk_identity::Error::BadIndex => Error::BadIndex,
            other => Error::Other(other.to_string()),
        }
    }
}

/// One file the load reads, stamped before it reads it (None: absent then).
#[derive(Clone)]
struct Stamp {
    path: PathBuf,
    key: Option<Key>,
}

/// The open flags `wanted` reads (upstream `engine_api.Open`), mirrored so core stays independent of the engine crate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wanted<'a> {
    pub execution_witness: bool,
    pub tp: u32,
    pub vision: bool,
    pub glp: bool,
    pub slide: bool,
    pub record: bool,
    pub learn: bool,
    pub recall: bool,
    pub mtp_drafts: Option<u32>,
    pub drafter: Option<&'a str>,
}

/// Before weights load: opt-in flag, one rank, text; no learning, vision or steering (`wanted` excludes drafting).
///
/// Upstream: `weights_witness.zig:16  pub fn wantedWithDrafter`.
#[must_use]
pub fn wanted_with_drafter(o: &Wanted<'_>) -> bool {
    o.execution_witness
        && o.tp == 1
        && !o.vision
        && !o.glp
        && !o.slide
        && !o.record
        && !o.learn
        && !o.recall
        && o.mtp_drafts.unwrap_or(0) == 0
}

/// Before weights load: the opt-in flag, one rank and text; no learning, drafting or steering.
///
/// Upstream: `weights_witness.zig:22  pub fn wanted`.
#[must_use]
pub fn wanted(o: &Wanted<'_>) -> bool {
    wanted_with_drafter(o) && o.drafter.is_none()
}

fn append_dir_paths(
    dir: &Path,
    paths: &mut Vec<PathBuf>,
    strict_shards: bool,
) -> Result<(), Error> {
    for name in ["config.json", "model.safetensors.index.json"] {
        paths.push(dir.join(name));
    }
    if strict_shards {
        let idx = dir.join("model.safetensors.index.json");
        if !idx.exists() {
            let entries = std::fs::read_dir(dir).map_err(|e| Error::Other(e.to_string()))?;
            for entry in entries {
                let entry = entry.map_err(|e| Error::Other(e.to_string()))?;
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with("model")
                    && name.ends_with(".safetensors")
                    && name != "model.safetensors"
                {
                    return Err(Error::UnindexedExtraShards);
                }
            }
        }
    }
    for name in checkpoint_identity::shard_names(dir)? {
        paths.push(dir.join(name));
    }
    Ok(())
}

fn key_of(path: &Path) -> Result<Option<Key>, Error> {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Error::Other(e.to_string())),
    };
    Key::of(&file)
        .map(Some)
        .map_err(|e| Error::Other(e.to_string()))
}

/// One engine's attestation over backend `B`: its `domain`, the files it `stamp`s, what it `keep`s and its `tail`.
///
/// Upstream: `weights_witness.zig:39  pub fn Witness`.
pub struct Witness<B: WitnessBackend> {
    dir: PathBuf,
    extra_dir: Option<PathBuf>,
    /// True when an auxiliary drafter directory was stamped.
    pub has_extra: bool,
    stamps: Vec<Stamp>,
    /// The supported path's label once bound.
    pub path: Option<&'static str>,
    /// The backend's facts.
    pub backend: B,
    /// Set once the host owns it: `release` then leaves it to the host's close.
    pub adopted: bool,
    /// The published attestation.
    pub state: Facts,
    begun: bool,
    stopping: bool,
}

impl<B: WitnessBackend> Witness<B> {
    /// Stamps config.json, the index, every shard it names and the backend's own files, before the load.
    ///
    /// Upstream: `weights_witness.zig:49  pub fn open`.
    ///
    /// # Errors
    /// Unreadable/stampable files, malformed index, or unindexed extra shards.
    pub fn open(dir: &Path, backend: B) -> Result<Witness<B>, Error> {
        Witness::open_with_extra(dir, None, backend)
    }

    /// Like `open`, also stamping every file in an auxiliary drafter directory before load.
    ///
    /// Upstream: `weights_witness.zig:54  pub fn openWithExtra`.
    ///
    /// # Errors
    /// As [`Witness::open`].
    pub fn open_with_extra(
        dir: &Path,
        extra_dir: Option<&Path>,
        mut backend: B,
    ) -> Result<Witness<B>, Error> {
        let mut paths = Vec::new();
        append_dir_paths(dir, &mut paths, false)?;
        if let Some(ed) = extra_dir {
            append_dir_paths(ed, &mut paths, true)?;
        }
        backend.stamp(&mut paths);
        let mut stamps = Vec::with_capacity(paths.len());
        for path in paths {
            let key = key_of(&path)?;
            stamps.push(Stamp { path, key });
        }
        Ok(Witness {
            dir: dir.to_path_buf(),
            extra_dir: extra_dir.map(Path::to_path_buf),
            has_extra: extra_dir.is_some(),
            stamps,
            path: None,
            backend,
            adopted: false,
            state: Facts::Pending,
            begun: false,
            stopping: false,
        })
    }

    /// `open`, or when a file cannot be stamped a witness that reads hash_failed; only OutOfMemory fails the load.
    ///
    /// Upstream: `weights_witness.zig:78  pub fn openOrFailed`.
    pub fn open_or_failed(dir: &Path, backend: B) -> Witness<B> {
        Witness::open_or_failed_with_extra(dir, None, backend)
    }

    /// Like `openOrFailed`, also stamping an auxiliary drafter directory when present.
    ///
    /// Upstream: `weights_witness.zig:83  pub fn openOrFailedWithExtra`.
    pub fn open_or_failed_with_extra(dir: &Path, extra_dir: Option<&Path>, backend: B) -> Witness<B> {
        match Witness::open_with_extra(dir, extra_dir, backend) {
            Ok(w) => w,
            Err(e) => {
                eprintln!(
                    "execution witness: the checkpoint's files cannot be stamped ({}); the witness reads hash_failed",
                    e.name()
                );
                Witness {
                    dir: PathBuf::new(),
                    extra_dir: None,
                    has_extra: extra_dir.is_some(),
                    stamps: Vec::new(),
                    path: None,
                    backend: B::default(),
                    adopted: false,
                    state: Facts::Unknown(Reason::HashFailed),
                    begun: true,
                    stopping: false,
                }
            }
        }
    }

    /// The engine's witness source (`Info.witness` shape); this port returns the witness itself.
    ///
    /// Upstream: `weights_witness.zig:94  pub fn source`.
    pub fn source(&mut self) -> &mut Witness<B> {
        self
    }

    /// The number of stamped files (0: stamping failed and the witness reads hash_failed).
    pub fn stamp_count(&self) -> usize {
        self.stamps.len()
    }

    /// The engine's digest: the path, the checkpoint's structure and every shard byte, what the backend keeps.
    ///
    /// Upstream: `weights_witness.zig:127  pub fn digest`.
    ///
    /// # Errors
    /// [`Error::FilesChanged`] when a stamped file moved since open, or a digest failure.
    pub fn digest(&mut self) -> Result<[u8; 32], Error> {
        let path = self.path.ok_or(Error::NoPath)?;
        self.unchanged()?;
        let mut h = Sha256::new();
        field(&mut h, B::DOMAIN.as_bytes());
        field(&mut h, path.as_bytes());
        let id = checkpoint_identity::identity(&self.dir)?;
        field(&mut h, &id);
        let weights = self.weights_of(&self.dir)?;
        field(&mut h, &weights);
        if let Some(ed) = self.extra_dir.clone() {
            let id = checkpoint_identity::identity(&ed)?;
            field(&mut h, &id);
            let weights = self.weights_of(&ed)?;
            field(&mut h, &weights);
        }
        let mut kept = Sha256::new();
        self.backend.keep(&mut kept);
        self.unchanged()?; // after the shards and the backend's files are read: none moved since the load
        field(&mut h, &kept.finalize());
        let tail = self.backend.tail();
        field(&mut h, &tail);
        Ok(h.finalize().into())
    }

    /// Every shard byte in `dir`, read in full (no digest cache), on one worker.
    fn weights_of(&self, dir: &Path) -> Result<[u8; 32], Error> {
        let options = Options {
            storage_workers: WORKERS,
            ..Options::default()
        };
        let content = Content::start_with_options(dir, false, None, options)?;
        content.wait();
        Ok(content.finish()?)
    }

    /// Each file as the load found it: present with the same stamps, or still absent (else FilesChanged).
    fn unchanged(&self) -> Result<(), Error> {
        for s in &self.stamps {
            let now = key_of(&s.path)?;
            if now.is_some() != s.key.is_some() {
                return Err(Error::FilesChanged);
            }
            if let (Some(now), Some(then)) = (now, s.key) {
                if !Key::equal(now, then) {
                    return Err(Error::FilesChanged);
                }
            }
        }
        Ok(())
    }

    /// Waits for a begun hash to publish its result (the port computes it synchronously in `start`).
    ///
    /// Upstream: `weights_witness.zig:179  pub fn wait`.
    pub fn wait(&mut self) {}

    /// Stops a hash in progress and frees everything.
    ///
    /// Upstream: `weights_witness.zig:186  pub fn close`.
    pub fn close(&mut self) {
        self.stopping = true;
    }

    /// A witness the host did not adopt (a refusal or failure after `open`), freed.
    ///
    /// Upstream: `weights_witness.zig:196  pub fn release`.
    pub fn release(w: Option<Witness<B>>) {
        if let Some(x) = w {
            if !x.adopted {
                drop(x);
            }
        }
    }

    /// `Info.witness` for an adopted witness on its path; None otherwise (unsupported_path).
    ///
    /// Upstream: `weights_witness.zig:202  pub fn sourceOf`.
    pub fn source_of(w: Option<&Witness<B>>) -> Option<&Witness<B>> {
        let x = w?;
        if x.path.is_some() { Some(x) } else { None }
    }
}


impl<B: WitnessBackend> Witness<B> {
    /// The attestation now (`Source::facts` inherent form).
    pub fn facts(&self) -> Facts {
        self.state
    }

    /// Starts hashing once (the server calls it when ready).
    pub fn start(&mut self) {
        Source::start(self);
    }

    /// True when an attached drafter was stamped.
    pub fn drafter(&self) -> bool {
        self.has_extra
    }
}

impl<B: WitnessBackend> Source for Witness<B> {
    fn facts(&self) -> Facts {
        self.state
    }

    fn start(&mut self) {
        if self.begun || self.stopping {
            return;
        }
        self.begun = true;
        let got = match self.digest() {
            Ok(d) => Facts::Known(Known {
                path: self.path.unwrap_or(""),
                digest: d,
            }),
            Err(e) => Facts::Unknown(reason_of(&e)),
        };
        self.state = got;
    }

    fn drafter(&self) -> bool {
        self.has_extra
    }
}

/// `reasonOf` (weights_witness.zig:215): changed files map to files_changed, the rest to hash_failed.
fn reason_of(e: &Error) -> Reason {
    match e {
        Error::FilesChanged
        | Error::DigestFileChanged
        | Error::ShardBytesDiffer
        | Error::FileShrank => Reason::FilesChanged,
        _ => Reason::HashFailed,
    }
}

/// `bytes` behind its little-endian u64 length, so no two field lists hash the same.
///
/// Upstream: `weights_witness.zig:224  pub fn field`.
pub fn field(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// `Profile` is re-exported for family backends implementing `keep`.
pub use disk_identity::Profile as WitnessProfile;
