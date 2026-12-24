//! A rank's checkpoint for the ranks' agreement: its identity before any
//! weight loads, then every byte as it loads.
//!
//! Port of `zig/src/core/checkpoint_identity.zig` (414 lines). Upstream's
//! allocator and `Io` arguments become owned paths and values; the worker
//! threads are safe `std::thread::Builder` threads sharing an `Arc<Inner>`.
//! Upstream's `checkpoint_index.zig` is already the ported
//! `checkpoint_names` module, and SHA256 goes through the ported
//! `runtime_sha256` wrapper around `sha2::Sha256`.

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Instant;

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::checkpoint_drop;
use crate::checkpoint_names;
use crate::digest_cache::{self, Loader};
use crate::digest_key::DigestStatError;
use crate::digest_lock::DigestLockError;
use crate::runtime_sha256;

/// The bounded read for config, index, header and manifest files: 64 MiB.
///
/// Upstream: `checkpoint_identity.zig:16` `.limited(1 << 26)`.
const LIMIT: usize = 1 << 26;

/// Why a checkpoint identity or digest was refused.
///
/// Upstream's error set (named refusals plus wrapped I/O, JSON and cache
/// causes), with the names callers match on.
#[derive(Debug)]
pub enum Error {
    BadHeader,
    FileNotFound,
    Stopped,
    FileShrank,
    StreamTooLong,
    ShardBytesDiffer,
    NoManifest,
    DigestFileChanged,
    CorruptDigestCache,
    DigestProjectionMissing,
    BadDigestCacheLimit,
    CacheHomeMissing,
    DigestCacheUnsupported,
    BadIndex,
    Sha256HardwareUnavailable,
    OutOfMemory,
    Json(serde_json::Error),
    Io(std::io::Error),
    Stat(DigestStatError),
    Lock(DigestLockError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadHeader => f.write_str("BadHeader"),
            Error::FileNotFound => f.write_str("FileNotFound"),
            Error::Stopped => f.write_str("Stopped"),
            Error::FileShrank => f.write_str("FileShrank"),
            Error::StreamTooLong => f.write_str("StreamTooLong"),
            Error::ShardBytesDiffer => f.write_str("ShardBytesDiffer"),
            Error::NoManifest => f.write_str("NoManifest"),
            Error::DigestFileChanged => f.write_str("DigestFileChanged"),
            Error::CorruptDigestCache => f.write_str("CorruptDigestCache"),
            Error::DigestProjectionMissing => f.write_str("DigestProjectionMissing"),
            Error::BadDigestCacheLimit => f.write_str("BadDigestCacheLimit"),
            Error::CacheHomeMissing => f.write_str("CacheHomeMissing"),
            Error::DigestCacheUnsupported => f.write_str("DigestCacheUnsupported"),
            Error::BadIndex => f.write_str("BadIndex"),
            Error::Sha256HardwareUnavailable => f.write_str("Sha256HardwareUnavailable"),
            Error::OutOfMemory => f.write_str("OutOfMemory"),
            Error::Json(e) => write!(f, "{e}"),
            Error::Io(e) => write!(f, "{e}"),
            Error::Stat(e) => write!(f, "{e}"),
            Error::Lock(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Json(e) => Some(e),
            Error::Io(e) => Some(e),
            Error::Stat(e) => Some(e),
            Error::Lock(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        if e.kind() == std::io::ErrorKind::NotFound {
            Error::FileNotFound
        } else {
            Error::Io(e)
        }
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Error {
        Error::Json(e)
    }
}

impl From<DigestStatError> for Error {
    fn from(e: DigestStatError) -> Error {
        Error::Stat(e)
    }
}

impl From<DigestLockError> for Error {
    fn from(e: DigestLockError) -> Error {
        Error::Lock(e)
    }
}

impl From<checkpoint_names::NamesError> for Error {
    fn from(_: checkpoint_names::NamesError) -> Error {
        Error::BadIndex
    }
}

impl From<runtime_sha256::SelectError> for Error {
    fn from(_: runtime_sha256::SelectError) -> Error {
        Error::Sha256HardwareUnavailable
    }
}

impl From<digest_cache::Error> for Error {
    fn from(e: digest_cache::Error) -> Error {
        match e {
            digest_cache::Error::BadDigestCacheLimit => Error::BadDigestCacheLimit,
            digest_cache::Error::CacheHomeMissing => Error::CacheHomeMissing,
            digest_cache::Error::CorruptDigestCache => Error::CorruptDigestCache,
            digest_cache::Error::DigestCacheUnsupported => Error::DigestCacheUnsupported,
            digest_cache::Error::DigestFileChanged => Error::DigestFileChanged,
            digest_cache::Error::DigestProjectionMissing => Error::DigestProjectionMissing,
            digest_cache::Error::Io(e) => Error::from(e),
            digest_cache::Error::Stat(e) => Error::Stat(e),
            digest_cache::Error::Lock(e) => Error::Lock(e),
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Upstream's `if (!builtin.is_test) std.log.err(...)` and `.info(...)`.
fn log_hash_failed(at: &str) {
    #[cfg(not(test))]
    eprintln!("hashing the checkpoint failed at {at}");
    #[cfg(test)]
    let _ = at;
}

fn log_manifest_missing(err: &Error) {
    #[cfg(not(test))]
    eprintln!(
        "a split checkpoint needs its tensorfold-export-manifest.json to check its expert bytes ({err})"
    );
    #[cfg(test)]
    let _ = err;
}

fn log_bytes_differ(name: &str, split: bool) {
    #[cfg(not(test))]
    {
        let source = if split {
            "the export manifest"
        } else {
            "its Hugging Face blob name"
        };
        eprintln!(
            "{name}'s bytes differ from its recorded sha256 ({source}): the copy is damaged or another revision"
        );
    }
    #[cfg(test)]
    let _ = (name, split);
}

fn log_digest(bytes_read: u64, seconds: f64, cache_hits: usize, files: usize) {
    #[cfg(not(test))]
    eprintln!(
        "checkpoint digest: {:.1} GiB read in {:.1} s, {}/{} cached files",
        bytes_read as f64 / (1u64 << 30) as f64,
        seconds,
        cache_hits,
        files
    );
    #[cfg(test)]
    let _ = (bytes_read, seconds, cache_hits, files);
}

/// Read at most `limit` bytes, refusing a longer file rather than reading it
/// whole (upstream's `readFileAlloc(.limited(...))`).
fn read_limited(path: &Path, limit: usize) -> Result<Vec<u8>, Error> {
    let file = File::open(path)?;
    let mut bytes = Vec::new();
    file.take(limit as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(Error::StreamTooLong);
    }
    Ok(bytes)
}

/// Up to `buf.len()` bytes at `offset`, stopping early at end of file.
fn read_at_some(file: &File, buf: &mut [u8], offset: u64) -> Result<usize, Error> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt as _;
        let mut done = 0;
        while done < buf.len() {
            match file.read_at(&mut buf[done..], offset + done as u64) {
                Ok(0) => break,
                Ok(n) => done += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(Error::from(e)),
            }
        }
        Ok(done)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt as _;
        let mut done = 0;
        while done < buf.len() {
            match file.seek_read(&mut buf[done..], offset + done as u64) {
                Ok(0) => break,
                Ok(n) => done += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(Error::from(e)),
            }
        }
        Ok(done)
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Read as _, Seek as _, SeekFrom};
        let mut clone = file.try_clone()?;
        clone.seek(SeekFrom::Start(offset))?;
        let mut done = 0;
        while done < buf.len() {
            match clone.read(&mut buf[done..]) {
                Ok(0) => break,
                Ok(n) => done += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(Error::from(e)),
            }
        }
        Ok(done)
    }
}

/// Before any weight loads: config.json (a split's rank left out), the index,
/// each shard's name, size and header.
///
/// Upstream: `checkpoint_identity.zig:11  pub fn identity`.
///
/// # Errors
/// Missing or unreadable files, malformed JSON or index, or a bad header.
pub fn identity(dir: &Path) -> Result<[u8; 32], Error> {
    let config = read_limited(&dir.join("config.json"), LIMIT)?;
    let config: Value = serde_json::from_slice(&config)?;
    let mut h = Sha256::new();
    hash_value(&mut h, &config, false);
    for name in shards(dir, Some(&mut h))? {
        h.update(name.as_bytes());
        let file = File::open(dir.join(&name))?;
        let size = file.metadata()?.len();
        h.update(size.to_ne_bytes());
        h.update(&header(&file, size)?);
    }
    Ok(h.finalize().into())
}

/// The shard names `Content` reads, in name order: the index's,
/// model.safetensors, or the numbered shards.
///
/// Upstream: `checkpoint_identity.zig:30  pub fn shardNames`.
///
/// # Errors
/// An unreadable or malformed index, a missing directory, or no shards.
pub fn shard_names(dir: &Path) -> Result<Vec<String>, Error> {
    shards(dir, None)
}

/// The index's shard names (or the one model.safetensors) in name order, each
/// once; the index text goes into `h`.
///
/// Upstream: `checkpoint_identity.zig:35  fn shards`.
fn shards(dir: &Path, h: Option<&mut Sha256>) -> Result<Vec<String>, Error> {
    let mut names: Vec<String> = Vec::new();
    let index = dir.join("model.safetensors.index.json");
    match read_limited(&index, LIMIT) {
        Ok(text) => {
            if let Some(x) = h {
                x.update(&text);
            }
            let root: Value = serde_json::from_slice(&text)?;
            let map = checkpoint_names::weight_map(&root)?;
            for value in map.values() {
                let name = value.as_str().ok_or(Error::BadIndex)?;
                names.push(name.to_string());
            }
        }
        Err(Error::FileNotFound) => unindexed(dir, &mut names)?,
        Err(err) => return Err(err),
    }
    names.sort();
    names.dedup();
    Ok(names)
}

/// No index: model.safetensors when it is there (the one file, as before),
/// else every model-N-of-M.safetensors shard.
///
/// Upstream: `checkpoint_identity.zig:54  fn unindexed`.
fn unindexed(dir: &Path, names: &mut Vec<String>) -> Result<(), Error> {
    match std::fs::metadata(dir.join("model.safetensors")) {
        Ok(_) => {
            names.push("model.safetensors".to_string());
            return Ok(());
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(Error::from(e)),
    }
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        if !numbered_shard(name) {
            continue;
        }
        // a file system that reports no entry type (some NFS, FUSE and XFS
        // mounts) is asked per entry
        let is_file = match entry.file_type() {
            Ok(kind) if kind.is_file() || kind.is_symlink() => true,
            Ok(_) => false,
            Err(_) => std::fs::metadata(entry.path())
                .map(|m| m.is_file())
                .unwrap_or(false),
        };
        if is_file {
            names.push(name.to_string());
        }
    }
    if names.is_empty() {
        return Err(Error::FileNotFound);
    }
    Ok(())
}

/// model-00001-of-00004.safetensors: digits on both sides of "-of-".
///
/// Upstream: `checkpoint_identity.zig:75  fn numberedShard`.
fn numbered_shard(name: &str) -> bool {
    let Some(mid) = name
        .strip_prefix("model-")
        .and_then(|rest| rest.strip_suffix(".safetensors"))
    else {
        return false;
    };
    let Some(of) = mid.find("-of-") else {
        return false;
    };
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit());
    digits(&mid[..of]) && digits(&mid[of + 4..])
}

/// A shard's JSON header, checked against its size.
///
/// Upstream: `checkpoint_identity.zig:92  fn header`.
fn header(file: &File, size: u64) -> Result<Vec<u8>, Error> {
    let mut head = [0u8; 8];
    if read_at_some(file, &mut head, 0)? != 8 {
        return Err(Error::BadHeader);
    }
    let n = u64::from_le_bytes(head);
    let length = tensorfold_safetensors::header_size(n, size).map_err(|_| Error::BadHeader)?;
    let mut text = vec![0u8; length];
    if read_at_some(file, &mut text, 8)? != text.len() {
        return Err(Error::BadHeader);
    }
    Ok(text)
}

fn hash_string(h: &mut Sha256, s: &str) {
    h.update(b"s");
    h.update(s.len().to_ne_bytes());
    h.update(s.as_bytes());
}

/// A JSON value in a fixed form; our split's record (tensorfold_tp) is
/// digested without its rank, which differs.
///
/// Upstream: `checkpoint_identity.zig:103  fn hashValue`.
fn hash_value(h: &mut Sha256, v: &Value, in_split: bool) {
    match v {
        Value::Null => h.update(b"n"),
        Value::Bool(true) => h.update(b"t"),
        Value::Bool(false) => h.update(b"f"),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                h.update(b"i");
                h.update(i.to_ne_bytes());
            } else {
                // Zig's std.json.Value has i64 integers and f64 floats; a
                // number outside i64 hashes as the float it fell back to.
                let f = n.as_f64().unwrap_or(0.0);
                h.update(b"d");
                h.update(f.to_ne_bytes());
            }
        }
        Value::String(s) => hash_string(h, s),
        Value::Array(x) => {
            h.update(b"[");
            for item in x {
                hash_value(h, item, false);
            }
            h.update(b"]");
        }
        Value::Object(o) => {
            h.update(b"{");
            for (k, item) in o {
                if in_split && k == "rank" {
                    continue;
                }
                hash_string(h, k);
                hash_value(h, item, k == "tensorfold_tp");
            }
            h.update(b"}");
        }
    }
}

/// An expert tensor (routed or shared): a split checkpoint's halves hold
/// different shares of it.
///
/// Upstream: `checkpoint_identity.zig:138  fn expert`.
fn expert(name: &str) -> bool {
    name.contains(".experts.") || name.contains(".shared_experts.")
}

/// A byte range of a shard: a non-expert tensor's payload.
#[derive(Clone, Copy)]
struct Range {
    lo: u64,
    hi: u64,
}

#[derive(Clone, Copy)]
struct FileDigest {
    files: [u8; 32],
    plain: [u8; 32],
    key: digest_cache::Key,
}

/// Every byte of every shard, hashed in a few threads while the weights load
/// (whole: all of it; split: see [`Content::finish`]).
///
/// Upstream: `checkpoint_identity.zig:154  pub const Content`.
pub struct Content {
    inner: Arc<Inner>,
}

struct Inner {
    dir: std::path::PathBuf,
    split: bool,
    names: Vec<String>,
    cache_root: Option<std::path::PathBuf>,
    hash_backend: runtime_sha256::Backend,
    t0: Instant,
    hits: AtomicUsize,
    next: AtomicUsize,
    failed: AtomicUsize,
    stop: AtomicBool,
    bytes: AtomicU64,
    results: Mutex<Vec<Option<FileDigest>>>,
    errors: Mutex<Vec<Option<Error>>>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

/// Upstream: `checkpoint_identity.zig:177  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub serving_threads: usize,
    pub storage_workers: usize,
    pub hash_mode: runtime_sha256::Mode,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            serving_threads: 2,
            storage_workers: Content::MAX_WORKERS,
            hash_mode: runtime_sha256::Mode::Auto,
        }
    }
}

/// One finished checkpoint digest and its work counters.
///
/// Upstream: `checkpoint_identity.zig:324  pub const Stats`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stats {
    pub digest: [u8; 32],
    pub bytes_read: u64,
    pub cache_hits: usize,
}

impl Content {
    /// Upstream: `checkpoint_identity.zig:175  pub const max_workers`.
    pub const MAX_WORKERS: usize = 8;

    /// Upstream: `checkpoint_identity.zig:176  const block`.
    const BLOCK: usize = 8 << 20;

    /// Upstream: `checkpoint_identity.zig:179  pub fn workerCount`.
    pub fn worker_count(cpus: usize, serving: usize, files: usize, storage: usize) -> usize {
        files
            .min(Self::MAX_WORKERS)
            .min(cpus.saturating_sub(serving).max(1))
            .min(storage.max(1))
    }

    /// Upstream: `checkpoint_identity.zig:183  pub fn start`.
    ///
    /// # Errors
    /// Shard discovery or backend selection failed.
    pub fn start(dir: &Path, split: bool) -> Result<Content, Error> {
        let root = digest_cache::environment_root()?;
        Self::start_with_cache(dir, split, root.as_deref())
    }

    /// Upstream: `checkpoint_identity.zig:189  pub fn startWithCache`.
    ///
    /// # Errors
    /// As [`Content::start`].
    pub fn start_with_cache(dir: &Path, split: bool, root: Option<&Path>) -> Result<Content, Error> {
        Self::start_with_options(dir, split, root, Options::default())
    }

    /// Upstream: `checkpoint_identity.zig:193  pub fn startWithOptions`.
    ///
    /// # Errors
    /// Shard discovery or backend selection failed.
    pub fn start_with_options(
        dir: &Path,
        split: bool,
        root: Option<&Path>,
        options: Options,
    ) -> Result<Content, Error> {
        let backend = runtime_sha256::select(options.hash_mode)?;
        let names = shards(dir, None)?;
        let n = names.len();
        let mut errors = Vec::new();
        errors.resize_with(n, || None);
        let inner = Inner {
            dir: dir.to_path_buf(),
            split,
            names,
            cache_root: root.map(Path::to_path_buf),
            hash_backend: backend,
            t0: Instant::now(),
            hits: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            failed: AtomicUsize::new(usize::MAX),
            stop: AtomicBool::new(false),
            bytes: AtomicU64::new(0),
            results: Mutex::new(vec![None; n]),
            errors: Mutex::new(errors),
            threads: Mutex::new(Vec::new()),
        };
        let content = Content {
            inner: Arc::new(inner),
        };
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let workers = Self::worker_count(
            cpus,
            options.serving_threads,
            n,
            options.storage_workers,
        );
        let mut started = 0usize;
        for _ in 0..workers {
            let inner = Arc::clone(&content.inner);
            if let Ok(handle) = std::thread::Builder::new()
                .name("tf-checkpoint-digest".to_string())
                .spawn(move || inner.work())
            {
                lock(&content.inner.threads).push(handle);
                started += 1;
            }
        }
        if workers > 0 && started == 0 {
            content.inner.work();
        }
        Ok(content)
    }

    /// Wait for every worker; a worker's failure stops the rest.
    ///
    /// Upstream: `checkpoint_identity.zig:304  pub fn wait`.
    pub fn wait(&self) {
        let handles = std::mem::take(&mut *lock(&self.inner.threads));
        for handle in handles {
            let _ = handle.join();
        }
    }

    /// Stops the threads and frees everything (a load that failed first).
    ///
    /// Upstream: `checkpoint_identity.zig:312  pub fn abandon`.
    pub fn abandon(self) {
        self.inner.stop.store(true, Ordering::Release);
        self.wait();
    }

    /// Each file checked against its manifest or blob name; the digest: a
    /// whole one's bytes, a split's non-experts.
    ///
    /// Upstream: `checkpoint_identity.zig:320  pub fn finish`.
    ///
    /// # Errors
    /// A worker's failure, a changed file, a missing manifest or a shard that
    /// differs from its recorded digest.
    pub fn finish(self) -> Result<[u8; 32], Error> {
        Ok(self.finish_with_stats()?.digest)
    }

    /// As [`Content::finish`], returning the read byte and cache hit counters.
    ///
    /// Upstream: `checkpoint_identity.zig:326  pub fn finishWithStats`.
    ///
    /// # Errors
    /// As [`Content::finish`].
    pub fn finish_with_stats(self) -> Result<Stats, Error> {
        self.wait();
        let bad = self.inner.failed.load(Ordering::Acquire);
        if bad != usize::MAX {
            let at = if bad < self.inner.names.len() {
                self.inner.names[bad].as_str()
            } else {
                "a buffer"
            };
            log_hash_failed(at);
            let err = {
                let mut errors = lock(&self.inner.errors);
                if bad < errors.len() {
                    errors[bad].take()
                } else {
                    None
                }
            };
            return Err(err.unwrap_or(Error::OutOfMemory));
        }
        let mut digests: Vec<FileDigest> = Vec::with_capacity(self.inner.names.len());
        {
            let mut results = lock(&self.inner.results);
            for slot in results.iter_mut() {
                let Some(got) = slot.take() else {
                    return Err(Error::OutOfMemory);
                };
                digests.push(got);
            }
        }
        for (name, got) in self.inner.names.iter().zip(&digests) {
            let file = File::open(self.inner.dir.join(name))?;
            if !digest_cache::Key::equal(got.key, digest_cache::Key::of(&file)?) {
                return Err(Error::DigestFileChanged);
            }
        }
        let want = if self.inner.split {
            manifest(&self.inner.dir, &self.inner.names)?
        } else {
            blob_names(&self.inner.dir, &self.inner.names)?
        };
        for ((name, got), want) in self.inner.names.iter().zip(&digests).zip(want) {
            if let Some(expected) = want {
                if got.files != expected {
                    log_bytes_differ(name, self.inner.split);
                    return Err(Error::ShardBytesDiffer);
                }
            }
        }
        let mut h = Sha256::new();
        for (name, got) in self.inner.names.iter().zip(&digests) {
            h.update(name.as_bytes());
            if self.inner.split {
                h.update(got.plain);
            } else {
                h.update(got.files);
            }
        }
        let bytes_read = self.inner.bytes.load(Ordering::Relaxed);
        let cache_hits = self.inner.hits.load(Ordering::Relaxed);
        let seconds = self.inner.t0.elapsed().as_secs_f64();
        log_digest(bytes_read, seconds, cache_hits, self.inner.names.len());
        Ok(Stats {
            digest: h.finalize().into(),
            bytes_read,
            cache_hits,
        })
    }
}

impl Drop for Content {
    fn drop(&mut self) {
        self.inner.stop.store(true, Ordering::Release);
        self.wait();
    }
}

impl Inner {
    /// Upstream: `checkpoint_identity.zig:218  fn work`.
    fn work(&self) {
        let mut buf: Vec<u8> = Vec::new();
        if buf.try_reserve_exact(Content::BLOCK).is_err() {
            self.fail(self.names.len(), Error::OutOfMemory);
            return;
        }
        buf.resize(Content::BLOCK, 0);
        while !self.stop.load(Ordering::Acquire) {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.names.len() {
                return;
            }
            if let Err(err) = self.file(i, &mut buf) {
                self.fail(i, err);
                return;
            }
        }
    }

    /// Upstream: `checkpoint_identity.zig:228  fn fail`.
    fn fail(&self, i: usize, err: Error) {
        {
            let mut errors = lock(&self.errors);
            if i < errors.len() {
                errors[i] = Some(err);
            }
        }
        self.failed.fetch_min(i, Ordering::Relaxed);
        self.stop.store(true, Ordering::Release);
    }

    /// Reuse both the whole-file and shared-tensor digests under the same
    /// descriptor identity.
    ///
    /// Upstream: `checkpoint_identity.zig:235  fn file`.
    fn file(&self, i: usize, buf: &mut [u8]) -> Result<(), Error> {
        let path = self.dir.join(&self.names[i]);
        struct Reader<'a> {
            owner: &'a Inner,
            buffer: &'a mut [u8],
        }
        impl Loader for Reader<'_> {
            type Error = Error;

            fn read(&mut self, file: &File, size: u64) -> Result<digest_cache::Value, Error> {
                self.owner.read(file, size, &mut *self.buffer)
            }
        }
        let cache = digest_cache::Cache {
            root: self.cache_root.clone(),
            limit: digest_cache::MAX_ENTRIES,
        };
        let mut reader = Reader {
            owner: self,
            buffer: buf,
        };
        let got = cache.get(&path, true, &mut reader)?;
        let Some(shared) = got.value.shared else {
            return Err(Error::DigestProjectionMissing);
        };
        lock(&self.results)[i] = Some(FileDigest {
            files: got.value.sha256,
            plain: shared,
            key: got.key,
        });
        if got.hit {
            self.hits.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Upstream: `checkpoint_identity.zig:252  fn read`.
    fn read(&self, file: &File, size: u64, buf: &mut [u8]) -> Result<digest_cache::Value, Error> {
        let text = header(file, size)?;
        let root: Value = serde_json::from_slice(&text)?;
        let Value::Object(map) = &root else {
            return Err(Error::BadHeader);
        };
        let start_at = 8 + text.len() as u64;
        let available = size.checked_sub(start_at).ok_or(Error::BadHeader)?;
        let mut ranges: Vec<Range> = Vec::new();
        for (k, t) in map {
            if expert(k) || k == "__metadata__" {
                continue;
            }
            let Value::Object(entry) = t else {
                return Err(Error::BadHeader);
            };
            let Some(Value::Array(pair)) = entry.get("data_offsets") else {
                return Err(Error::BadHeader);
            };
            if pair.len() != 2 {
                return Err(Error::BadHeader);
            }
            let (Some(b0), Some(b1)) = (pair[0].as_i64(), pair[1].as_i64()) else {
                return Err(Error::BadHeader);
            };
            if b0 < 0 || b1 < 0 {
                return Err(Error::BadHeader);
            }
            let b0 = b0 as u64;
            let b1 = b1 as u64;
            if b1 < b0 || b1 > available {
                return Err(Error::BadHeader);
            }
            ranges.push(Range {
                lo: start_at + b0,
                hi: start_at + b1,
            });
        }
        ranges.sort_by_key(|range| range.lo);
        for i in 1..ranges.len() {
            if ranges[i].lo < ranges[i - 1].hi {
                return Err(Error::BadHeader);
            }
        }
        let mut all = runtime_sha256::Hash::init(self.hash_backend);
        let mut part = runtime_sha256::Hash::init(self.hash_backend);
        let mut at = 0u64;
        let mut r = 0usize;
        while at < size {
            if self.stop.load(Ordering::Acquire) {
                return Err(Error::Stopped);
            }
            let want = (size - at).min(buf.len() as u64) as usize;
            let n = read_at_some(file, &mut buf[..want], at)?;
            if n == 0 {
                return Err(Error::FileShrank);
            }
            all.update(&buf[..n]);
            let end = at + n as u64;
            while r < ranges.len() && ranges[r].lo < end {
                let lo = ranges[r].lo.max(at);
                let hi = ranges[r].hi.min(end);
                if hi > lo {
                    part.update(&buf[(lo - at) as usize..(hi - at) as usize]);
                }
                if ranges[r].hi > end {
                    break;
                }
                r += 1;
            }
            checkpoint_drop::range(file, at, n);
            at = end;
            self.bytes.fetch_add(n as u64, Ordering::Relaxed);
        }
        Ok(digest_cache::Value {
            sha256: all.final_result(),
            shared: Some(part.final_result()),
        })
    }
}

/// A split's export manifest: each file's sha256 (every file must be listed).
///
/// Upstream: `checkpoint_identity.zig:357  fn manifest`.
fn manifest(dir: &Path, names: &[String]) -> Result<Vec<Option<[u8; 32]>>, Error> {
    let path = dir.join("tensorfold-export-manifest.json");
    let text = match read_limited(&path, LIMIT) {
        Ok(text) => text,
        Err(err) => {
            log_manifest_missing(&err);
            return Err(Error::NoManifest);
        }
    };
    let root: Value = serde_json::from_slice(&text)?;
    let files = match &root {
        Value::Object(object) => object.get("files"),
        _ => None,
    };
    let Some(Value::Object(files)) = files else {
        return Err(Error::NoManifest);
    };
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let Some(Value::Object(entry)) = files.get(name) else {
            return Err(Error::NoManifest);
        };
        let Some(Value::String(sha)) = entry.get("sha256") else {
            return Err(Error::NoManifest);
        };
        out.push(Some(hex(sha).ok_or(Error::NoManifest)?));
    }
    Ok(out)
}

/// Each file's sha256 from its Hugging Face blob name (a snapshot's links
/// into blobs/), or None.
///
/// Upstream: `checkpoint_identity.zig:377  fn blobNames`.
fn blob_names(dir: &Path, names: &[String]) -> Result<Vec<Option<[u8; 32]>>, Error> {
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let mut digest = None;
        if let Ok(real) = std::fs::canonicalize(dir.join(name)) {
            if let Some(parent) = real.parent() {
                if parent.file_name().and_then(|n| n.to_str()) == Some("blobs") {
                    if let Some(base) = real.file_name().and_then(|n| n.to_str()) {
                        digest = hex(base);
                    }
                }
            }
        }
        out.push(digest);
    }
    Ok(out)
}

fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Upstream: `checkpoint_identity.zig:388  fn hex`.
fn hex(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 || !s.is_ascii() {
        return None;
    }
    let mut out = [0u8; 32];
    for (byte, pair) in out.iter_mut().zip(s.as_bytes().chunks_exact(2)) {
        *byte = (hex_digit(pair[0])? << 4) | hex_digit(pair[1])?;
    }
    Some(out)
}

/// Metadata identity plus every shard byte, with no folder-name dependency.
///
/// Upstream: `checkpoint_identity.zig:396  pub fn fullIdentity`.
///
/// # Errors
/// As [`identity`] or [`Content::finish`], plus the cache root lookup.
pub fn full_identity(dir: &Path) -> Result<[u8; 32], Error> {
    let root = digest_cache::environment_root()?;
    full_with_cache(dir, root.as_deref())
}

/// [`full_identity`] with an explicit cache root.
///
/// Upstream: `checkpoint_identity.zig:402  pub fn fullWithCache`.
///
/// # Errors
/// As [`identity`] or [`Content::finish`].
pub fn full_with_cache(dir: &Path, root: Option<&Path>) -> Result<[u8; 32], Error> {
    let meta = identity(dir)?;
    let bytes = Content::start_with_cache(dir, false, root)?.finish()?;
    let mut h = Sha256::new();
    h.update(b"TensorFold full checkpoint v1");
    h.update(meta);
    h.update(bytes);
    Ok(h.finalize().into())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::digest_fixture;
    use crate::digest_key::PERSISTENT;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicU64;

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        root: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "tf-checkpoint-identity-{}-{tag}-{serial}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(&root).expect("a temp dir");
            TempDir { root }
        }

        fn path(&self, sub: &str) -> PathBuf {
            self.root.join(sub)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn sha256(bytes: &[u8]) -> [u8; 32] {
        Sha256::digest(bytes).into()
    }

    fn hex_lower(bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            out.push_str(&format!("{b:02x}"));
        }
        out
    }

    /// A test checkpoint: config.json, a dense and a 1 MiB expert tensor, a
    /// manifest of `manifest_sha` (else the shard's).
    ///
    /// Upstream: `checkpoint_identity_test.zig:14  pub fn write`.
    fn write(
        dir: &Path,
        sub: &str,
        config: &str,
        dense: u8,
        flip: Option<usize>,
        manifest_sha: Option<[u8; 32]>,
    ) {
        let mib = 1usize << 20;
        let head = "{\"m.layers.0.d.weight\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},\
\"m.layers.1.mixer.experts.0.up_proj.weight\":{\"dtype\":\"U8\",\"shape\":[1048576],\"data_offsets\":[4,1048580]}}";
        let mut bytes = vec![0u8; 8 + head.len() + 4 + mib];
        bytes[..8].copy_from_slice(&(head.len() as u64).to_le_bytes());
        bytes[8..8 + head.len()].copy_from_slice(head.as_bytes());
        let body_start = 8 + head.len();
        for (i, b) in bytes[body_start..].iter_mut().enumerate() {
            *b = (i.wrapping_mul(13)) as u8;
        }
        bytes[body_start] = dense;
        if let Some(at) = flip {
            bytes[body_start + 4 + at] ^= 1;
        }
        let sub_dir = dir.join(sub);
        fs::create_dir_all(&sub_dir).expect("sub dir");
        fs::write(sub_dir.join("config.json"), config).expect("config");
        fs::write(sub_dir.join("model.safetensors"), &bytes).expect("shard");
        let sha = manifest_sha.unwrap_or_else(|| sha256(&bytes));
        let manifest = format!(
            "{{\"files\": {{\"model.safetensors\": {{\"sha256\": \"{}\"}}}}}}",
            hex_lower(&sha)
        );
        fs::write(sub_dir.join("tensorfold-export-manifest.json"), manifest).expect("manifest");
    }

    fn content_of(path: &Path, split: bool) -> Result<[u8; 32], Error> {
        Content::start(path, split)?.finish()
    }

    /// Upstream: `checkpoint_identity_test.zig:44  test "every byte counts:
    /// one bit at 8 KiB into a 1 MiB expert payload changes the digest, or
    /// fails a split's manifest"`.
    #[test]
    fn every_byte_counts_one_bit_at_8_kib_into_a_1_mib_expert_payload_changes_the_digest_or_fails_a_splits_manifest()
    {
        let tmp = TempDir::new("every-byte");
        let cfg = "{\"hidden_size\": 8, \"tensorfold_tp\": {\"rank\": 0, \"world\": 2}}";
        write(&tmp.root, "a", cfg, 9, None, None);
        write(
            &tmp.root,
            "b",
            "{\"hidden_size\": 8, \"tensorfold_tp\": {\"rank\": 1, \"world\": 2}}",
            9,
            None,
            None,
        );
        write(&tmp.root, "c", cfg, 9, Some(8192), None);
        write(&tmp.root, "d", cfg, 10, None, None);
        write(&tmp.root, "e", cfg, 9, Some(8192), Some(sha256(b"not this shard")));
        let a = tmp.path("a");
        let b = tmp.path("b");
        let c = tmp.path("c");
        let d = tmp.path("d");
        let e = tmp.path("e");
        // before loading: the split's rank leaves the identity alone, its
        // bytes are not read
        assert_eq!(identity(&a).expect("a"), identity(&b).expect("b"));
        assert_eq!(identity(&a).expect("a"), identity(&c).expect("c"));
        // whole: every byte, so the unsampled expert byte changes the digest
        assert_ne!(
            content_of(&a, false).expect("a whole"),
            content_of(&c, false).expect("c whole")
        );
        // split: the halves share their non-expert bytes; a dense byte
        // differs; a damaged expert byte fails the manifest
        assert_eq!(
            content_of(&a, true).expect("a split"),
            content_of(&b, true).expect("b split")
        );
        assert_ne!(
            content_of(&a, true).expect("a split"),
            content_of(&d, true).expect("d split")
        );
        assert!(matches!(content_of(&e, true), Err(Error::ShardBytesDiffer)));
    }

    /// Upstream: `checkpoint_identity_test.zig:71  test "a Hugging Face
    /// snapshot's shard is checked against its blob name: the right sha256
    /// passes, another refuses"`.
    #[test]
    fn a_hugging_face_snapshots_shard_is_checked_against_its_blob_name_the_right_sha256_passes_another_refuses()
    {
        let tmp = TempDir::new("hf-snapshot");
        write(&tmp.root, "src", "{\"hidden_size\": 8}", 9, None, None);
        let bytes = fs::read(tmp.path("src/model.safetensors")).expect("shard bytes");
        let good = sha256(&bytes);
        let other = sha256(b"another revision");
        for (repo, name) in [("good", good), ("bad", other)] {
            let blobs = tmp.path(repo).join("blobs");
            fs::create_dir_all(&blobs).expect("blobs dir");
            let hexname = hex_lower(&name);
            fs::write(blobs.join(&hexname), &bytes).expect("blob");
            let snap = tmp.path(repo).join("snapshots").join("r1");
            fs::create_dir_all(&snap).expect("snapshot dir");
            fs::write(snap.join("config.json"), "{\"hidden_size\": 8}").expect("config");
            std::os::unix::fs::symlink(
                format!("../../blobs/{hexname}"),
                snap.join("model.safetensors"),
            )
            .expect("symlink");
        }
        content_of(&tmp.path("good").join("snapshots").join("r1"), false).expect("good snapshot");
        assert!(matches!(
            content_of(&tmp.path("bad").join("snapshots").join("r1"), false),
            Err(Error::ShardBytesDiffer)
        ));
    }

    /// Upstream: `checkpoint_identity_test.zig:103  test "the identity reads
    /// headers, not tensor bytes or the folder's name: another tensor name
    /// changes it"`.
    #[test]
    fn the_identity_reads_headers_not_tensor_bytes_or_the_folders_name_another_tensor_name_changes_it() {
        let tmp = TempDir::new("identity-header");
        let cfg = "{\"hidden_size\": 8}";
        write(&tmp.root, "a", cfg, 9, None, None);
        write(&tmp.root, "b", cfg, 10, None, None);
        write(&tmp.root, "n", cfg, 9, None, None);
        let mut bytes = fs::read(tmp.path("n/model.safetensors")).expect("shard bytes");
        bytes[10] = b'n';
        fs::write(tmp.path("n/model.safetensors"), &bytes).expect("changed shard");
        let a = identity(&tmp.path("a")).expect("a");
        assert_eq!(a, identity(&tmp.path("b")).expect("b"));
        assert_ne!(a, identity(&tmp.path("n")).expect("n"));
    }

    /// Upstream: `checkpoint_identity_test.zig:130  test "whole and split
    /// consumers share cached file digests and still check manifests"`.
    #[test]
    fn whole_and_split_consumers_share_cached_file_digests_and_still_check_manifests() {
        if !PERSISTENT {
            return;
        }
        let tmp = TempDir::new("shared-cache");
        write(&tmp.root, "model", "{\"hidden_size\":8}", 9, None, None);
        let path = tmp.path("model");
        let cache = tmp.path("cache");
        let cold = Content::start_with_cache(&path, false, Some(&cache))
            .expect("starts")
            .finish_with_stats()
            .expect("cold");
        assert!(cold.bytes_read > 1 << 20);
        assert_eq!(cold.cache_hits, 0);
        let warm = Content::start_with_cache(&path, false, Some(&cache))
            .expect("starts")
            .finish_with_stats()
            .expect("warm");
        assert_eq!(cold.digest, warm.digest);
        assert_eq!(warm.bytes_read, 0);
        assert_eq!(warm.cache_hits, 1);
        let split = Content::start_with_cache(&path, true, Some(&cache))
            .expect("starts")
            .finish_with_stats()
            .expect("split");
        assert_eq!(split.bytes_read, 0);
        assert_eq!(split.cache_hits, 1);
        assert_eq!(content_of(&path, true).expect("split"), split.digest);
        fs::write(
            path.join("tensorfold-export-manifest.json"),
            "{\"files\":{\"model.safetensors\":{\"sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\"}}}",
        )
        .expect("bad manifest");
        assert!(matches!(
            Content::start_with_cache(&path, true, Some(&cache))
                .expect("starts")
                .finish(),
            Err(Error::ShardBytesDiffer)
        ));
    }

    /// Upstream: `checkpoint_identity_test.zig:156  test "full checkpoint
    /// identity includes payloads and detects changed files at ready"`.
    #[test]
    fn full_checkpoint_identity_includes_payloads_and_detects_changed_files_at_ready() {
        let tmp = TempDir::new("full-identity");
        write(&tmp.root, "model", "{\"hidden_size\":8}", 9, None, None);
        let path = tmp.path("model");
        let cache = tmp.path("cache");
        let first = full_with_cache(&path, Some(&cache)).expect("first");
        let c = Content::start_with_cache(&path, false, Some(&cache)).expect("starts");
        c.wait();
        write(&tmp.root, "model", "{\"hidden_size\":8}", 10, None, None);
        assert!(matches!(c.finish(), Err(Error::DigestFileChanged)));
        let next = full_with_cache(&path, Some(&cache)).expect("next");
        assert_ne!(first, next);
    }

    /// Upstream: `checkpoint_identity_test.zig:175  test "a corrupt shared
    /// digest cache refuses the real content consumer"`.
    #[test]
    fn a_corrupt_shared_digest_cache_refuses_the_real_content_consumer() {
        if !PERSISTENT {
            return;
        }
        let tmp = TempDir::new("corrupt-cache");
        write(&tmp.root, "model", "{}", 9, None, None);
        let path = tmp.path("model");
        let cache = tmp.path("cache");
        Content::start_with_cache(&path, false, Some(&cache))
            .expect("starts")
            .finish()
            .expect("seeds");
        fs::write(cache.join("index.bin"), "broken").expect("corrupt index");
        assert!(matches!(
            Content::start_with_cache(&path, false, Some(&cache))
                .expect("starts")
                .finish(),
            Err(Error::CorruptDigestCache)
        ));
    }

    /// Upstream: `checkpoint_parallel_test.zig:7  test "checkpoint parallel:
    /// worker limits reserve serving CPUs and bound storage and buffers"`.
    #[test]
    fn checkpoint_parallel_worker_limits_reserve_serving_cpus_and_bound_storage_and_buffers() {
        assert_eq!(Content::worker_count(20, 2, 0, 8), 0);
        assert_eq!(Content::worker_count(1, 2, 9, 8), 1);
        assert_eq!(Content::worker_count(4, 2, 9, 8), 2);
        assert_eq!(Content::worker_count(20, 2, 9, 3), 3);
        assert_eq!(Content::worker_count(20, 2, 4, 8), 4);
        assert_eq!(Content::worker_count(128, 2, 100, 128), 8);
    }

    /// Upstream: `checkpoint_parallel_test.zig:16  test "checkpoint parallel:
    /// serial software and parallel auto produce equal records and whole and
    /// split identities"`.
    #[test]
    fn checkpoint_parallel_serial_software_and_parallel_auto_produce_equal_records_and_whole_and_split_identities()
    {
        if !PERSISTENT {
            return;
        }
        let tmp = TempDir::new("parallel-identity");
        digest_fixture::write(&tmp.root, 8, 1 << 20).expect("fixture");
        let path = tmp.root.clone();
        let serial = path.join("serial");
        let parallel = path.join("parallel");
        let serial_opts = Options {
            storage_workers: 1,
            hash_mode: runtime_sha256::Mode::Software,
            ..Options::default()
        };
        let before = Content::start_with_options(&path, false, Some(&serial), serial_opts)
            .expect("serial starts")
            .finish_with_stats()
            .expect("serial");
        let after = Content::start_with_options(&path, false, Some(&parallel), Options::default())
            .expect("parallel starts")
            .finish_with_stats()
            .expect("parallel");
        assert_eq!(before.digest, after.digest);
        assert_eq!(before.bytes_read, after.bytes_read);
        assert!(before.bytes_read > 8 << 20);
        assert_eq!(before.cache_hits, 0);
        assert_eq!(after.cache_hits, 0);
        digest_fixture::equal_records(&serial, &parallel, 8).expect("equal records");
        let shared_before = Content::start_with_options(
            &path,
            true,
            Some(&serial),
            Options {
                storage_workers: 1,
                ..Options::default()
            },
        )
        .expect("serial split starts")
        .finish_with_stats()
        .expect("serial split");
        let shared_after = Content::start_with_options(&path, true, Some(&parallel), Options::default())
            .expect("parallel split starts")
            .finish_with_stats()
            .expect("parallel split");
        assert_eq!(shared_before.digest, shared_after.digest);
        assert_eq!(shared_after.cache_hits, 8);
        assert_eq!(shared_after.bytes_read, 0);
        assert_eq!(shared_before.bytes_read, 0);
        assert_ne!(before.digest, shared_after.digest);
    }
}
