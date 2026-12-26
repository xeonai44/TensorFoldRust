//! Complete no-dump packs are immutable cache entries, published by one
//! directory rename.
//!
//! Port of `zig/src/families/flashnext/pack_cache.zig` (140 lines) and its
//! lifecycle walk `pack_cache_test.zig` (420 lines).

use crate::pack_io::{self, PackError};
use crate::proposal_table;
use std::fs::{self, File, OpenOptions};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

const PACK_NAMES: [&str; 3] = [
    "pack.safetensors",
    "pack_mlx.safetensors",
    "pack_mtp_mlx.safetensors",
];

/// The pack cache's refusals (upstream's ad hoc error set).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    CacheHomeMissing,
    IncompletePackBuild,
    Io,
    Pack(PackError),
    /// A builder's own failure, kept by name/message.
    Builder(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::CacheHomeMissing => f.write_str("CacheHomeMissing"),
            Error::IncompletePackBuild => f.write_str("IncompletePackBuild"),
            Error::Io => f.write_str("Io"),
            Error::Pack(e) => write!(f, "{e}"),
            Error::Builder(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(_: std::io::Error) -> Self {
        Error::Io
    }
}

impl From<PackError> for Error {
    fn from(e: PackError) -> Self {
        Error::Pack(e)
    }
}

/// A builder of one identity's pack directory.
pub trait PackBuilder {
    fn build(&mut self, model_dir: &str, dir: &str, vocab_path: &str) -> Result<(), Error>;

    /// Whether this builder writes the MTP pack; the default matches
    /// upstream's `builderHasMtp` (true when the field is absent).
    fn has_mtp(&self) -> bool {
        true
    }
}

/// Upstream: `pack_cache.zig:8  pub fn requiredNames`.
pub fn required_names(has_mtp: bool) -> &'static [&'static str] {
    if has_mtp {
        &PACK_NAMES[..3]
    } else {
        &PACK_NAMES[..2]
    }
}

/// A persistent lock file held for the identity's whole build; released by
/// unlinking on drop (the workspace MSRV predates `File::lock`).
struct FileLock {
    path: String,
}

impl FileLock {
    fn acquire(path: &str) -> Result<FileLock, Error> {
        loop {
            match OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(_) => return Ok(FileLock { path: path.to_string() }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(e) => return Err(e.into()),
            }
        }
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn join(a: &str, b: &str) -> String {
    if a.ends_with('/') {
        format!("{a}{b}")
    } else {
        format!("{a}/{b}")
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Upstream: `pack_cache.zig:22  pub fn defaultRoot`.
///
/// # Errors
/// [`Error::CacheHomeMissing`] without an absolute home.
pub fn default_root(home: &str) -> Result<String, Error> {
    if home.is_empty() || !Path::new(home).is_absolute() {
        return Err(Error::CacheHomeMissing);
    }
    Ok(join(&join(&join(home, ".cache"), "tensorfold"), "packs"))
}

/// Upstream: `pack_cache.zig:27  pub fn directory`.
pub fn directory(root: &str, identity: &str) -> String {
    join(root, &hex(&pack_io::hash_bytes(identity.as_bytes())))
}

/// Upstream: `pack_cache.zig:31  pub fn ready`.
///
/// # Errors
/// [`Error::Pack`] for a non-source pack refusal.
pub fn ready(dir: &str, identity: &str) -> Result<bool, Error> {
    ready_for(dir, identity, true)
}

/// Upstream: `pack_cache.zig:35  pub fn readyFor`.
///
/// # Errors
/// [`Error::Pack`] for a non-source pack refusal.
pub fn ready_for(dir: &str, identity: &str, has_mtp: bool) -> Result<bool, Error> {
    for name in required_names(has_mtp) {
        let path = join(dir, name);
        if !pack_io::pack_ready(&path, identity) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// A lookup never creates a cache root, lock, output directory or weight pack.
///
/// Upstream: `pack_cache.zig:44  pub fn lookup`.
///
/// # Errors
/// [`Error::Pack`] for a non-source pack refusal.
pub fn lookup(
    model_dir: &str,
    cache_root: &str,
    identity: &str,
) -> Result<Option<String>, Error> {
    lookup_for(model_dir, cache_root, identity, true)
}

/// Upstream: `pack_cache.zig:48  pub fn lookupFor`.
///
/// # Errors
/// [`Error::Pack`] for a non-source pack refusal.
pub fn lookup_for(
    model_dir: &str,
    cache_root: &str,
    identity: &str,
    has_mtp: bool,
) -> Result<Option<String>, Error> {
    let legacy = join(model_dir, "zig-pack");
    if ready_for(&legacy, identity, has_mtp)? && source_ready(&legacy, model_dir, has_mtp)? {
        return Ok(Some(legacy));
    }
    let dir = directory(cache_root, identity);
    if ready_for(&dir, identity, has_mtp)? && source_ready(&dir, model_dir, has_mtp)? {
        return Ok(Some(dir));
    }
    Ok(None)
}

/// Upstream: `pack_cache.zig:63  pub fn ensure`.
///
/// # Errors
/// As [`ensure_for`].
pub fn ensure<B: PackBuilder>(
    model_dir: &str,
    cache_root: &str,
    identity: &str,
    builder: &mut B,
) -> Result<String, Error> {
    let has_mtp = builder.has_mtp();
    ensure_for(model_dir, cache_root, identity, has_mtp, builder)
}

/// Upstream: `pack_cache.zig:67  pub fn ensureFor`.
///
/// # Errors
/// [`Error::CacheHomeMissing`], [`Error::IncompletePackBuild`], [`Error::Io`],
/// [`Error::Pack`], or [`Error::Builder`] from the builder.
pub fn ensure_for<B: PackBuilder>(
    model_dir: &str,
    cache_root: &str,
    identity: &str,
    has_mtp: bool,
    builder: &mut B,
) -> Result<String, Error> {
    if let Some(dir) = lookup_for(model_dir, cache_root, identity, has_mtp)? {
        return Ok(dir);
    }
    let dir = directory(cache_root, identity);
    fs::create_dir_all(cache_root)?;
    let lock_path = format!("{dir}.lock");
    let _lock = FileLock::acquire(&lock_path)?;
    // Every writer for this identity holds the persistent lock before
    // touching its stale or final entries.
    let key = Path::new(&dir)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(identity)
        .to_string();
    clean_stale(cache_root, &key)?;
    if ready_for(&dir, identity, has_mtp)? && source_ready(&dir, model_dir, has_mtp)? {
        return Ok(dir);
    }
    let temp = loop {
        let random = random_hex16();
        let candidate = format!("{dir}.part-{random}");
        match fs::create_dir(&candidate) {
            Ok(()) => break candidate,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    let outcome = build_into(&temp, model_dir, &dir, identity, has_mtp, builder);
    if let Err(e) = outcome {
        let _ = fs::remove_dir_all(&temp);
        return Err(e);
    }
    let _ = fs::remove_dir_all(&temp);
    Ok(dir)
}

fn build_into<B: PackBuilder>(
    temp: &str,
    model_dir: &str,
    dir: &str,
    identity: &str,
    has_mtp: bool,
    builder: &mut B,
) -> Result<(), Error> {
    let path = join(temp, "draft_vocab.txt");
    fs::write(&path, proposal_table::TEXT)?;
    builder.build(model_dir, temp, &path)?;
    if !ready_for(temp, identity, has_mtp)? || !source_ready(temp, model_dir, has_mtp)? {
        return Err(Error::IncompletePackBuild);
    }
    for name in required_names(has_mtp) {
        sync_file(temp, name)?;
    }
    sync_file(temp, "draft_vocab.txt")?;
    match fs::remove_dir_all(dir) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    fs::rename(temp, dir)?;
    Ok(())
}

fn sync_file(dir: &str, name: &str) -> Result<(), Error> {
    let path = join(dir, name);
    let file = File::open(&path)?;
    file.sync_all()?;
    Ok(())
}

fn source_ready(dir: &str, model: &str, has_mtp: bool) -> Result<bool, Error> {
    for name in required_names(has_mtp) {
        let path = join(dir, name);
        match pack_io::check_known_content_path(&path, model) {
            Ok(()) => {}
            Err(PackError::PackHasNoSource) | Err(PackError::PackSourceMismatch) => return Ok(false),
            Err(PackError::BadPack)
            | Err(PackError::Io)
            | Err(PackError::Json)
            | Err(PackError::DigestFileChanged) => return Ok(false),
        }
    }
    Ok(true)
}

fn clean_stale(root: &str, key: &str) -> Result<(), Error> {
    let entries = match fs::read_dir(root) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    let prefix = format!("{key}.part-");
    for entry in entries {
        let entry = entry?;
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if name.len() != prefix.len() + 32 || !name.starts_with(&prefix) {
            continue;
        }
        let rest = &name[prefix.len()..];
        if !rest.bytes().all(|c| c.is_ascii_hexdigit()) {
            continue;
        }
        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
        if is_dir {
            fs::remove_dir_all(entry.path())?;
        }
    }
    Ok(())
}

static RANDOM_COUNTER: AtomicU64 = AtomicU64::new(0);

fn random_hex16() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let count = RANDOM_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let pid = u64::from(std::process::id());
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&nanos.to_le_bytes());
    bytes[8..].copy_from_slice(&(pid.wrapping_shl(32) ^ count).to_le_bytes());
    hex(&bytes)
}

