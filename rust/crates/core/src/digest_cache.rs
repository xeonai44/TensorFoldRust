//! Shared per-file SHA256 cache: bounded records, descriptor identity, locked
//! atomic publication and integrity checks.
//!
//! Port of `zig/src/core/digest_cache.zig` (224 lines). Upstream's allocator
//! arguments become owning collections; `Io.Dir`/`Io.File` become
//! `std::path::Path`/`std::fs::File`; the `anytype` loader becomes the
//! [`Loader`] trait. The descriptor never reads the payload on a lookup, and
//! metadata-only checks keep a write-only descriptor usable.

use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use crate::digest_key::{self, DigestStatError};
use crate::digest_lock;

pub use crate::digest_key::Key;

/// The bounded record count.
///
/// Upstream: `digest_cache.zig:9  pub const max_entries`.
pub const MAX_ENTRIES: usize = 1024;

/// One record's encoded size.
///
/// Upstream: `digest_cache.zig:10  pub const record_size`.
pub const RECORD_SIZE: usize = 128;

/// The largest index, including its header and checksum.
///
/// Upstream: `digest_cache.zig:11  pub const max_bytes`.
pub const MAX_BYTES: usize = 12 + MAX_ENTRIES * RECORD_SIZE + 32;

/// The index schema magic.
///
/// Upstream: `digest_cache.zig:12  const magic`.
const MAGIC: &[u8; 8] = b"TFDG0001";

/// One cached hash and its optional checkpoint projection.
///
/// Upstream: `digest_cache.zig:14  pub const Value`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Value {
    pub sha256: [u8; 32],
    pub shared: Option<[u8; 32]>,
}

/// One index entry: a file's descriptor identity and its cached value.
///
/// Upstream: `digest_cache.zig:15  pub const Record`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    pub key: Key,
    pub value: Value,
}

/// A lookup's answer: the identity it matched, its value, and whether the
/// loader ran.
///
/// Upstream: `digest_cache.zig:16  pub const Result` (renamed so Rust's
/// prelude `Result` stays usable).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lookup {
    pub key: Key,
    pub value: Value,
    pub hit: bool,
}

/// Why the cache refused a lookup or publication.
///
/// Upstream: `digest_cache.zig`'s error set plus its I/O, descriptor and lock
/// errors.
#[derive(Debug)]
pub enum Error {
    BadDigestCacheLimit,
    CacheHomeMissing,
    CorruptDigestCache,
    DigestCacheUnsupported,
    DigestFileChanged,
    DigestProjectionMissing,
    Io(io::Error),
    Stat(DigestStatError),
    Lock(digest_lock::DigestLockError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::BadDigestCacheLimit => f.write_str("BadDigestCacheLimit"),
            Error::CacheHomeMissing => f.write_str("CacheHomeMissing"),
            Error::CorruptDigestCache => f.write_str("CorruptDigestCache"),
            Error::DigestCacheUnsupported => f.write_str("DigestCacheUnsupported"),
            Error::DigestFileChanged => f.write_str("DigestFileChanged"),
            Error::DigestProjectionMissing => f.write_str("DigestProjectionMissing"),
            Error::Io(e) => write!(f, "digest cache I/O failed: {e}"),
            Error::Stat(e) => write!(f, "digest cache stat failed: {e}"),
            Error::Lock(e) => write!(f, "digest cache lock failed: {e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            Error::Stat(e) => Some(e),
            Error::Lock(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Error {
        Error::Io(e)
    }
}

impl From<DigestStatError> for Error {
    fn from(e: DigestStatError) -> Error {
        Error::Stat(e)
    }
}

impl From<digest_lock::DigestLockError> for Error {
    fn from(e: digest_lock::DigestLockError) -> Error {
        Error::Lock(e)
    }
}

/// What a loader does: hash the open file, returning its digest and optional
/// checkpoint projection.
///
/// Upstream: `digest_cache.zig:74  loader: anytype` (`read(file, size)`).
pub trait Loader {
    /// The loader's own error; cache errors convert into it.
    type Error: From<Error>;

    /// Reads `file`'s `size` bytes and returns their digest.
    fn read(&mut self, file: &File, size: u64) -> Result<Value, Self::Error>;
}

impl<F> Loader for F
where
    F: FnMut(&File, u64) -> Result<Value, Error>,
{
    type Error = Error;

    fn read(&mut self, file: &File, size: u64) -> Result<Value, Error> {
        self(file, size)
    }
}

/// The bounded per-file digest cache.
///
/// Upstream: `digest_cache.zig:17  pub const Cache`.
#[derive(Clone, Debug)]
pub struct Cache {
    pub root: Option<PathBuf>,
    pub limit: usize,
}

impl Default for Cache {
    fn default() -> Cache {
        Cache {
            root: None,
            limit: MAX_ENTRIES,
        }
    }
}

impl Cache {
    /// Only an existing verified digest; a miss never reads payloads or
    /// creates a cache directory.
    ///
    /// Upstream: `digest_cache.zig:22  pub fn lookupFile`.
    ///
    /// # Errors
    /// [`Error::BadDigestCacheLimit`], I/O errors, or a descriptor that
    /// changed while its index was loaded.
    pub fn lookup_file(&self, file: &File) -> Result<Option<Lookup>, Error> {
        self.lookup_file_mode(file, false)
    }

    /// A previously verified local inode with changed stamps needs
    /// verification, never a silent metadata fallback.
    ///
    /// Upstream: `digest_cache.zig:27  pub fn checkedFile`.
    ///
    /// # Errors
    /// As [`Cache::lookup_file`], plus [`Error::DigestFileChanged`] for the
    /// same device and inode with a changed key.
    pub fn checked_file(&self, file: &File) -> Result<Option<Lookup>, Error> {
        self.lookup_file_mode(file, true)
    }

    fn lookup_file_mode(&self, file: &File, refuse_stale: bool) -> Result<Option<Lookup>, Error> {
        if !digest_key::PERSISTENT || self.root.is_none() {
            return Ok(None);
        }
        if !(1..=MAX_ENTRIES).contains(&self.limit) {
            return Err(Error::BadDigestCacheLimit);
        }
        let Some(root) = self.root.as_deref() else {
            return Ok(None);
        };
        if let Err(e) = std::fs::read_dir(root) {
            return if e.kind() == io::ErrorKind::NotFound {
                Ok(None)
            } else {
                Err(Error::Io(e))
            };
        }
        let before = Key::of(file)?;
        let records = load(root)?;
        if !Key::equal(before, Key::of(file)?) {
            return Err(Error::DigestFileChanged);
        }
        for e in &records {
            if Key::equal(e.key, before) {
                return Ok(Some(Lookup {
                    key: before,
                    value: e.value,
                    hit: true,
                }));
            }
        }
        if refuse_stale {
            for e in &records {
                if e.key.device == before.device && e.key.inode == before.inode {
                    return Err(Error::DigestFileChanged);
                }
            }
        }
        Ok(None)
    }

    /// Look up `path`, validating both the descriptor and the reopened path
    /// around the lookup.
    ///
    /// Upstream: `digest_cache.zig:48  pub fn lookup`.
    ///
    /// # Errors
    /// I/O errors, the lookup's refusals, or [`Error::DigestFileChanged`]
    /// when the path's identity moved.
    pub fn lookup(&self, path: &Path) -> Result<Option<Lookup>, Error> {
        if self.root.is_none() {
            return Ok(None);
        }
        let file = File::open(path).map_err(Error::Io)?;
        let before = Key::of(&file)?;
        let got = self.lookup_file(&file)?;
        validate(path, &file, before)?;
        Ok(got)
    }

    /// Publish a digest computed while writing bytes, checked against the
    /// completed file's descriptor identity.
    ///
    /// Upstream: `digest_cache.zig:59  pub fn remember`.
    ///
    /// # Errors
    /// The cache's refusals, or [`Error::DigestFileChanged`] when the file's
    /// identity no longer matches `key` or the published digest differs.
    pub fn remember(&self, path: &Path, key: Key, sha256: [u8; 32]) -> Result<(), Error> {
        if self.root.is_none() {
            return Ok(());
        }
        struct Known {
            key: Key,
            sha256: [u8; 32],
        }
        impl Loader for Known {
            type Error = Error;

            fn read(&mut self, file: &File, _: u64) -> Result<Value, Error> {
                if !Key::equal(self.key, Key::of(file)?) {
                    return Err(Error::DigestFileChanged);
                }
                Ok(Value {
                    sha256: self.sha256,
                    shared: None,
                })
            }
        }
        let mut known = Known { key, sha256 };
        let got = self.get(path, false, &mut known)?;
        if !Key::equal(got.key, key) || got.value.sha256 != sha256 {
            return Err(Error::DigestFileChanged);
        }
        Ok(())
    }

    /// Return a cached value or hash `path` with `loader` and publish it
    /// under the work and index locks.
    ///
    /// Upstream: `digest_cache.zig:74  pub fn get`.
    ///
    /// # Errors
    /// The cache's refusals, the loader's error, or
    /// [`Error::DigestProjectionMissing`] when `need_shared` is set and no
    /// projection exists.
    pub fn get<L: Loader>(
        &self,
        path: &Path,
        need_shared: bool,
        loader: &mut L,
    ) -> Result<Lookup, L::Error> {
        if !(1..=MAX_ENTRIES).contains(&self.limit) {
            return Err(Error::BadDigestCacheLimit.into());
        }
        let file = File::open(path).map_err(Error::Io)?;
        let before = Key::of(&file).map_err(Error::Stat)?;
        if !digest_key::PERSISTENT || self.root.is_none() {
            let result = compute(path, &file, before, loader)?;
            if need_shared && result.value.shared.is_none() {
                return Err(Error::DigestProjectionMissing.into());
            }
            return Ok(result);
        }
        let Some(root) = self.root.as_deref() else {
            let result = compute(path, &file, before, loader)?;
            if need_shared && result.value.shared.is_none() {
                return Err(Error::DigestProjectionMissing.into());
            }
            return Ok(result);
        };
        let _work_lock = digest_lock::Guard::open(root, Some(digest_lock::stripe(before)))
            .map_err(Error::Lock)?;
        {
            let _index = digest_lock::Guard::open(root, None).map_err(Error::Lock)?;
            validate(path, &file, before)?;
            let records = load(root)?;
            for e in &records {
                if Key::equal(e.key, before) && (!need_shared || e.value.shared.is_some()) {
                    validate(path, &file, before)?;
                    return Ok(Lookup {
                        key: before,
                        value: e.value,
                        hit: true,
                    });
                }
            }
        }
        let mut result = compute(path, &file, before, loader)?;
        if need_shared && result.value.shared.is_none() {
            return Err(Error::DigestProjectionMissing.into());
        }
        {
            let _index = digest_lock::Guard::open(root, None).map_err(Error::Lock)?;
            validate(path, &file, before)?;
            let mut records = load(root)?;
            for e in &records {
                if Key::equal(e.key, before) && result.value.shared.is_none() {
                    result.value.shared = e.value.shared;
                }
            }
            records.retain(|e| {
                !(e.key.device == before.device && e.key.inode == before.inode)
            });
            while records.len() >= self.limit {
                records.remove(0);
            }
            records.push(Record {
                key: before,
                value: result.value,
            });
            publish(root, &records)?;
            validate(path, &file, before)?;
        }
        Ok(result)
    }
}

fn compute<L: Loader>(
    path: &Path,
    file: &File,
    before: Key,
    loader: &mut L,
) -> Result<Lookup, L::Error> {
    let value = loader.read(file, before.size)?;
    validate(path, file, before)?;
    Ok(Lookup {
        key: before,
        value,
        hit: false,
    })
}

fn validate(path: &Path, file: &File, before: Key) -> Result<(), Error> {
    if !Key::equal(before, Key::of(file)?) {
        return Err(Error::DigestFileChanged);
    }
    let now = File::open(path).map_err(Error::Io)?;
    if !Key::equal(before, Key::of(&now)?) {
        return Err(Error::DigestFileChanged);
    }
    Ok(())
}

/// The per-user cache root under an absolute `home`.
///
/// Upstream: `digest_cache.zig:140  pub fn defaultRoot`.
///
/// # Errors
/// [`Error::CacheHomeMissing`] when `home` is empty or relative.
pub fn default_root(home: &Path) -> Result<PathBuf, Error> {
    if home.as_os_str().is_empty() || !home.is_absolute() {
        return Err(Error::CacheHomeMissing);
    }
    Ok(home
        .join(".cache")
        .join("tensorfold")
        .join("file-digests")
        .join("v1"))
}

/// The environment's cache root, or `None` without an absolute `HOME`.
///
/// Upstream: `digest_cache.zig:145  pub fn environmentRoot`. Unit tests never
/// see an implicit home (upstream's `builtin.is_test`).
///
/// # Errors
/// I/O errors building the root; a missing or relative `HOME` is `None`.
#[cfg(test)]
pub fn environment_root() -> Result<Option<PathBuf>, Error> {
    Ok(None)
}

/// The environment's cache root, or `None` without an absolute `HOME`.
///
/// Upstream: `digest_cache.zig:145  pub fn environmentRoot`.
///
/// # Errors
/// I/O errors building the root; a missing or relative `HOME` is `None`.
#[cfg(not(test))]
pub fn environment_root() -> Result<Option<PathBuf>, Error> {
    let Some(home) = std::env::var_os("HOME") else {
        return Ok(None);
    };
    match default_root(Path::new(&home)) {
        Ok(root) => Ok(Some(root)),
        Err(Error::CacheHomeMissing) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Generated packs must not evict source digests used by their own input
/// identity.
///
/// Upstream: `digest_cache.zig:155  pub fn generatedRoot`.
pub fn generated_root(root: &Path) -> PathBuf {
    root.join("generated")
}

fn load(root: &Path) -> Result<Vec<Record>, Error> {
    match read_bounded(&root.join("index.bin"), MAX_BYTES)? {
        None => Ok(Vec::new()),
        Some(bytes) => decode(&bytes),
    }
}

/// Read at most `max` bytes; `None` when the file is absent. A longer file is
/// refused as corruption rather than read whole.
fn read_bounded(path: &Path, max: usize) -> Result<Option<Vec<u8>>, Error> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Error::Io(e)),
    };
    let mut bytes = Vec::new();
    file.take(max as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(Error::Io)?;
    if bytes.len() > max {
        return Err(Error::CorruptDigestCache);
    }
    Ok(Some(bytes))
}

/// Decode a bounded index and verify its magic, length, checksum, record
/// flags and unique keys.
///
/// Upstream: `digest_cache.zig:169  pub fn decode`.
///
/// # Errors
/// [`Error::CorruptDigestCache`] on any malformed or duplicate record.
pub fn decode(bytes: &[u8]) -> Result<Vec<Record>, Error> {
    if bytes.len() < 44 || &bytes[0..8] != MAGIC {
        return Err(Error::CorruptDigestCache);
    }
    let count = u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes")) as usize;
    if count > MAX_ENTRIES || bytes.len() != 12 + count * RECORD_SIZE + 32 {
        return Err(Error::CorruptDigestCache);
    }
    let checksum = <Sha256 as Digest>::digest(&bytes[..bytes.len() - 32]);
    let stored = &bytes[bytes.len() - 32..];
    if checksum.as_slice() != stored {
        return Err(Error::CorruptDigestCache);
    }
    let mut records: Vec<Record> = Vec::with_capacity(count);
    for i in 0..count {
        let b = &bytes[12 + i * RECORD_SIZE..][..RECORD_SIZE];
        if b[120] > 1
            || !b[121..].iter().all(|&x| x == 0)
            || (b[120] == 0 && !b[88..120].iter().all(|&x| x == 0))
        {
            return Err(Error::CorruptDigestCache);
        }
        let key = Key {
            device: u64::from_le_bytes(b[0..8].try_into().expect("8 bytes")),
            inode: u128::from(u64::from_le_bytes(b[8..16].try_into().expect("8 bytes"))),
            size: u64::from_le_bytes(b[16..24].try_into().expect("8 bytes")),
            mtime: i128::from_le_bytes(b[24..40].try_into().expect("16 bytes")),
            ctime: i128::from_le_bytes(b[40..56].try_into().expect("16 bytes")),
        };
        for other in &records {
            if Key::equal(other.key, key) {
                return Err(Error::CorruptDigestCache);
            }
        }
        let sha256: [u8; 32] = b[56..88].try_into().expect("32 bytes");
        let shared = if b[120] == 1 {
            Some(b[88..120].try_into().expect("32 bytes"))
        } else {
            None
        };
        records.push(Record {
            key,
            value: Value { sha256, shared },
        });
    }
    Ok(records)
}

/// Encode records into the checksummed versioned index format.
///
/// Upstream: `digest_cache.zig:189  pub fn encode`.
///
/// # Errors
/// [`Error::BadDigestCacheLimit`] above [`MAX_ENTRIES`], or
/// [`Error::DigestCacheUnsupported`] for an inode that does not fit 64 bits.
pub fn encode(records: &[Record]) -> Result<Vec<u8>, Error> {
    if records.len() > MAX_ENTRIES {
        return Err(Error::BadDigestCacheLimit);
    }
    let mut bytes = vec![0u8; 12 + records.len() * RECORD_SIZE + 32];
    bytes[0..8].copy_from_slice(MAGIC);
    bytes[8..12].copy_from_slice(&(records.len() as u32).to_le_bytes());
    for (i, e) in records.iter().enumerate() {
        let b = &mut bytes[12 + i * RECORD_SIZE..][..RECORD_SIZE];
        b[0..8].copy_from_slice(&e.key.device.to_le_bytes());
        let inode = u64::try_from(e.key.inode).map_err(|_| Error::DigestCacheUnsupported)?;
        b[8..16].copy_from_slice(&inode.to_le_bytes());
        b[16..24].copy_from_slice(&e.key.size.to_le_bytes());
        b[24..40].copy_from_slice(&e.key.mtime.to_le_bytes());
        b[40..56].copy_from_slice(&e.key.ctime.to_le_bytes());
        b[56..88].copy_from_slice(&e.value.sha256);
        if let Some(shared) = e.value.shared {
            b[120] = 1;
            b[88..120].copy_from_slice(&shared);
        }
    }
    let checksum = <Sha256 as Digest>::digest(&bytes[..bytes.len() - 32]);
    let at = bytes.len() - 32;
    bytes[at..].copy_from_slice(&checksum);
    Ok(bytes)
}

fn publish(root: &Path, records: &[Record]) -> Result<(), Error> {
    let bytes = encode(records)?;
    let pending = root.join("index.pending");
    let result = (|| -> Result<(), Error> {
        let mut temp = File::create(&pending).map_err(Error::Io)?;
        use std::io::Write;
        temp.write_all(&bytes).map_err(Error::Io)?;
        temp.sync_all().map_err(Error::Io)?;
        drop(temp);
        std::fs::rename(&pending, root.join("index.bin")).map_err(Error::Io)?;
        Ok(())
    })();
    let _ = std::fs::remove_file(&pending);
    result
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::fs::{self, File, FileTimes, OpenOptions};
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    /// A unique scratch directory removed on drop, so concurrent walks never
    /// share cache roots or fixtures.
    struct TempDir {
        root: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "tf-digest-cache-{}-{tag}-{serial}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(&root).expect("a temp dir");
            TempDir { root }
        }

        fn path(&self) -> &Path {
            &self.root
        }

        fn join(&self, sub: &str) -> PathBuf {
            self.root.join(sub)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn cache(root: &Path, limit: usize) -> Cache {
        Cache {
            root: Some(root.to_path_buf()),
            limit,
        }
    }

    fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        let mut done = 0;
        while done < buf.len() {
            let n = file.read_at(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "FileShrank"));
            }
            done += n;
        }
        Ok(done)
    }

    fn write_all_at(file: &File, mut bytes: &[u8], mut offset: u64) -> io::Result<()> {
        while !bytes.is_empty() {
            let n = file.write_at(bytes, offset)?;
            if n == 0 {
                return Err(io::Error::new(io::ErrorKind::WriteZero, "write zero"));
            }
            bytes = &bytes[n..];
            offset += n as u64;
        }
        Ok(())
    }

    fn system_time_from_nanos(ns: i128) -> SystemTime {
        let duration = Duration::from_nanos(u64::try_from(ns.unsigned_abs()).expect("nanos"));
        if ns >= 0 {
            UNIX_EPOCH + duration
        } else {
            UNIX_EPOCH - duration
        }
    }

    fn set_modified_nanos(file: &File, ns: i128) -> io::Result<()> {
        file.set_times(FileTimes::new().set_modified(system_time_from_nanos(ns)))
    }

    fn hash_file(file: &File, size: u64) -> Result<[u8; 32], Error> {
        let mut hash = Sha256::new();
        let mut at: u64 = 0;
        let mut bytes = [0u8; 4096];
        while at < size {
            let want = ((size - at) as usize).min(bytes.len());
            read_exact_at(file, &mut bytes[..want], at).map_err(Error::Io)?;
            hash.update(&bytes[..want]);
            at += want as u64;
        }
        Ok(hash.finalize().into())
    }

    struct Reader<'a> {
        calls: Option<&'a mut usize>,
        change: bool,
    }

    impl Loader for Reader<'_> {
        type Error = Error;

        fn read(&mut self, file: &File, size: u64) -> Result<Value, Error> {
            if let Some(n) = self.calls.as_deref_mut() {
                *n += 1;
            }
            let sha256 = hash_file(file, size)?;
            if self.change {
                set_modified_nanos(file, 1).map_err(Error::Io)?;
            }
            Ok(Value {
                sha256,
                shared: None,
            })
        }
    }

    fn get(c: &Cache, file: &Path, calls: &mut usize) -> Result<Lookup, Error> {
        let mut reader = Reader {
            calls: Some(calls),
            change: false,
        };
        c.get(file, false, &mut reader)
    }

    fn is_corrupt<T: std::fmt::Debug>(got: Result<T, Error>) -> bool {
        matches!(got, Err(Error::CorruptDigestCache))
    }

    /// Upstream: `digest_cache_test.zig:8  test "digest cache lookup never
    /// reads a payload, even through a write-only descriptor"`.
    #[test]
    fn digest_cache_lookup_never_reads_a_payload_even_through_a_write_only_descriptor() {
        if !digest_key::PERSISTENT {
            return;
        }
        let tmp = TempDir::new("lookup");
        let root = tmp.join("cache");
        let file_path = tmp.join("file");
        let mut file = File::create(&file_path).expect("a write-only file");
        use std::io::Write;
        file.write_all(b"bytes already written").expect("written");
        file.sync_all().expect("synced");
        let key = Key::of(&file).expect("a key");
        let c = cache(&root, MAX_ENTRIES);
        assert!(c.lookup_file(&file).expect("a miss").is_none());
        assert_eq!(
            fs::read_dir(&root).expect_err("no cache dir").kind(),
            io::ErrorKind::NotFound
        );
        fs::create_dir(&root).expect("cache dir");
        assert!(c.lookup_file(&file).expect("still a miss").is_none());
        assert_eq!(
            File::open(root.join("index.lock"))
                .expect_err("no lock before remember")
                .kind(),
            io::ErrorKind::NotFound
        );
        let mut sha = [0u8; 32];
        sha.copy_from_slice(&Sha256::digest(b"bytes already written"));
        c.remember(&file_path, key, sha).expect("remembered");
        let known = c.lookup_file(&file).expect("a lookup").expect("known");
        assert_eq!(known.value.sha256, sha);
        let checked = c.checked_file(&file).expect("a check").expect("known");
        assert_eq!(checked.value.sha256, sha);
        write_all_at(&file, b"Bytes already written", 0).expect("rewritten");
        set_modified_nanos(&file, 1).expect("timestamp");
        assert!(c.lookup_file(&file).expect("a miss").is_none());
        assert!(matches!(
            c.checked_file(&file),
            Err(Error::DigestFileChanged)
        ));
        assert!(matches!(
            c.remember(&file_path, key, sha),
            Err(Error::DigestFileChanged)
        ));
    }

    /// Upstream: `digest_cache_test.zig:75  test "digest cache reads once
    /// until mtime or size changes"`.
    #[test]
    fn digest_cache_reads_once_until_mtime_or_size_changes() {
        if !digest_key::PERSISTENT {
            return;
        }
        let tmp = TempDir::new("mtime");
        fs::write(tmp.join("file"), b"first").expect("written");
        let root = tmp.join("cache");
        let file = tmp.join("file");
        let c = cache(&root, MAX_ENTRIES);
        let mut calls = 0usize;
        let first = get(&c, &file, &mut calls).expect("first");
        assert!(!first.hit);
        assert!(get(&c, &file, &mut calls).expect("second").hit);
        assert_eq!(calls, 1);
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&file)
            .expect("read-write file");
        set_modified_nanos(&f, first.key.mtime + 1_000_000_000).expect("timestamp");
        assert!(!get(&c, &file, &mut calls).expect("changed mtime").hit);
        assert_eq!(calls, 2);
        write_all_at(&f, b"more", 5).expect("appended");
        let bigger = get(&c, &file, &mut calls).expect("bigger");
        assert!(!bigger.hit);
        assert_eq!(calls, 3);
        assert_ne!(first.value.sha256, bigger.value.sha256);
    }

    /// Upstream: `digest_cache_test.zig:102  test "digest cache detects
    /// same-size rewrites even when mtime is restored"`.
    #[test]
    fn digest_cache_detects_same_size_rewrites_even_when_mtime_is_restored() {
        if !digest_key::PERSISTENT {
            return;
        }
        let tmp = TempDir::new("same-size");
        fs::write(tmp.join("file"), b"first").expect("written");
        let root = tmp.join("cache");
        let file = tmp.join("file");
        let c = cache(&root, MAX_ENTRIES);
        let mut calls = 0usize;
        let old = get(&c, &file, &mut calls).expect("old");
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&file)
            .expect("read-write file");
        write_all_at(&f, b"other", 0).expect("rewritten");
        set_modified_nanos(&f, old.key.mtime).expect("timestamp restored");
        let now = get(&c, &file, &mut calls).expect("now");
        assert_eq!(old.key.mtime, now.key.mtime);
        assert!(!now.hit && calls == 2);
        assert_ne!(old.value.sha256, now.value.sha256);
    }

    /// Upstream: `digest_cache_test.zig:124  test "digest cache refuses
    /// changed device inode or key fields with a valid checksum"`.
    #[test]
    fn digest_cache_refuses_changed_device_inode_or_key_fields_with_a_valid_checksum() {
        if !digest_key::PERSISTENT {
            return;
        }
        let tmp = TempDir::new("key-fields");
        fs::write(tmp.join("file"), b"first").expect("written");
        let root = tmp.join("cache");
        let file = tmp.join("file");
        let c = cache(&root, MAX_ENTRIES);
        let mut calls = 0usize;
        let good = get(&c, &file, &mut calls).expect("good");
        let changes: [fn(&mut Key); 5] = [
            |k| k.device += 1,
            |k| k.inode += 1,
            |k| k.size += 1,
            |k| k.mtime += 1,
            |k| k.ctime += 1,
        ];
        for change in changes {
            let mut changed = good.key;
            change(&mut changed);
            let bytes = encode(&[Record {
                key: changed,
                value: Value {
                    sha256: [9; 32],
                    shared: None,
                },
            }])
            .expect("encoded");
            fs::write(root.join("index.bin"), bytes).expect("written index");
            let now = get(&c, &file, &mut calls).expect("now");
            assert!(!now.hit);
            assert_eq!(good.value.sha256, now.value.sha256);
        }
        assert_eq!(calls, 6);
    }

    /// Upstream: `digest_cache_test.zig:151  test "digest cache refuses
    /// corruption without returning or recomputing a trusted value"`.
    #[test]
    fn digest_cache_refuses_corruption_without_returning_or_recomputing_a_trusted_value() {
        if !digest_key::PERSISTENT {
            return;
        }
        let tmp = TempDir::new("corrupt");
        fs::write(tmp.join("file"), b"first").expect("written");
        let root = tmp.join("cache");
        let file = tmp.join("file");
        let c = cache(&root, MAX_ENTRIES);
        let mut calls = 0usize;
        get(&c, &file, &mut calls).expect("seeded");
        let mut bytes =
            read_bounded(&root.join("index.bin"), MAX_BYTES)
                .expect("read")
                .expect("index exists");
        bytes[12 + 56] ^= 1;
        fs::write(root.join("index.bin"), &bytes).expect("corrupted index");
        assert!(matches!(
            get(&c, &file, &mut calls),
            Err(Error::CorruptDigestCache)
        ));
        assert_eq!(calls, 1);
        for n in [0usize, 7, bytes.len() - 1] {
            assert!(is_corrupt(decode(&bytes[..n])));
        }
    }

    /// Upstream: `digest_cache_test.zig:174  test "digest cache refuses a
    /// file that changes while it is hashed"`.
    #[test]
    fn digest_cache_refuses_a_file_that_changes_while_it_is_hashed() {
        if !digest_key::PERSISTENT {
            return;
        }
        let tmp = TempDir::new("changing");
        fs::write(tmp.join("file"), b"first").expect("written");
        let root = tmp.join("cache");
        let file = tmp.join("file");
        let mut reader = Reader {
            calls: None,
            change: true,
        };
        assert!(matches!(
            cache(&root, MAX_ENTRIES).get(&file, false, &mut reader),
            Err(Error::DigestFileChanged)
        ));
        assert_eq!(
            File::open(root.join("index.bin"))
                .expect_err("nothing published")
                .kind(),
            io::ErrorKind::NotFound
        );
    }

    /// Upstream: `digest_cache_test.zig:189  test "digest cache stays bounded
    /// and evicts old identities"`.
    #[test]
    fn digest_cache_stays_bounded_and_evicts_old_identities() {
        if !digest_key::PERSISTENT {
            return;
        }
        let tmp = TempDir::new("bounded");
        let root = tmp.join("cache");
        let c = cache(&root, 3);
        let mut calls = 0usize;
        for i in 0..7 {
            let name = format!("file-{i}");
            let file = tmp.join(&name);
            fs::write(&file, name.as_bytes()).expect("written");
            get(&c, &file, &mut calls).expect("stored");
        }
        let bytes =
            read_bounded(&root.join("index.bin"), MAX_BYTES)
                .expect("read")
                .expect("index exists");
        let records = decode(&bytes).expect("decoded");
        assert_eq!(records.len(), 3);
        let mut count = 0usize;
        for entry in fs::read_dir(&root).expect("cache dir").flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            assert!(
                name == "index.bin"
                    || name == "index.lock"
                    || (name.starts_with("hash-") && name.ends_with(".lock")),
                "unexpected cache entry {name}"
            );
            count += 1;
        }
        assert!(count <= 2 + digest_lock::STRIPES);
        let first = tmp.join("file-0");
        assert!(!get(&c, &first, &mut calls).expect("recomputed").hit);
    }

    const PROBE_ROOT_ENV: &str = "TF_DIGEST_CACHE_PROBE_ROOT";
    const PROBE_FILES_ENV: &str = "TF_DIGEST_CACHE_PROBE_FILES";
    const PROBE_OUT_ENV: &str = "TF_DIGEST_CACHE_PROBE_OUT";

    fn run_probe(root: &Path, files: &Path, out: &Path) -> Result<usize, String> {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let module = module_path!();
        let prefix = format!("{}::", env!("CARGO_CRATE_NAME"));
        let name = format!(
            "{}::digest_cache_writer_probe",
            module.strip_prefix(&prefix).unwrap_or(module)
        );
        let output = std::process::Command::new(exe)
            .arg("--exact")
            .arg(&name)
            .arg("--ignored")
            .arg("--nocapture")
            .env(PROBE_ROOT_ENV, root)
            .env(PROBE_FILES_ENV, files)
            .env(PROBE_OUT_ENV, out)
            .output()
            .map_err(|e| e.to_string())?;
        if !output.status.success() {
            return Err(format!(
                "digest child failed: {}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        let text = fs::read_to_string(out).map_err(|e| e.to_string())?;
        text.trim().parse::<usize>().map_err(|e| e.to_string())
    }

    /// The child side of the concurrent-writer walk, adapted from upstream's
    /// separate `digest_cache_probe.zig` executable: run only when spawned by
    /// [`concurrent_rank_processes_read_shards_once_and_publish_complete_indexes_atomically`].
    #[test]
    #[ignore = "spawned by the concurrent rank process walk"]
    fn digest_cache_writer_probe() {
        let Some(root) = std::env::var_os(PROBE_ROOT_ENV) else {
            return;
        };
        let files = std::env::var_os(PROBE_FILES_ENV).expect("probe files");
        let out = std::env::var_os(PROBE_OUT_ENV).expect("probe output");
        let root = PathBuf::from(root);
        let files = PathBuf::from(files);
        let mut calls = 0usize;
        for i in 0..16 {
            let file = files.join(format!("file-{i}"));
            let mut reader = Reader {
                calls: Some(&mut calls),
                change: false,
            };
            cache(&root, MAX_ENTRIES)
                .get(&file, false, &mut reader)
                .expect("child digest");
        }
        fs::write(PathBuf::from(out), format!("{calls}\n")).expect("child output");
    }

    /// Upstream: `digest_cache_test.zig:284  test "concurrent rank processes
    /// read shards once and publish complete indexes atomically"`.
    #[test]
    fn concurrent_rank_processes_read_shards_once_and_publish_complete_indexes_atomically() {
        if !digest_key::PERSISTENT || !cfg!(any(target_os = "macos", target_os = "linux")) {
            return;
        }
        let tmp = TempDir::new("concurrent");
        let root = tmp.join("cache");
        fs::create_dir_all(&root).expect("cache root");
        for i in 0..16 {
            let name = format!("file-{i}");
            fs::write(tmp.join(&name), name.as_bytes()).expect("written");
        }
        let files = tmp.path().to_path_buf();

        let ready = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let bad = Arc::new(AtomicBool::new(false));
        let reads = Arc::new(AtomicUsize::new(0));
        let scan = {
            let root = root.clone();
            let ready = Arc::clone(&ready);
            let stop = Arc::clone(&stop);
            let bad = Arc::clone(&bad);
            let reads = Arc::clone(&reads);
            std::thread::spawn(move || {
                ready.store(true, Ordering::Release);
                if fs::read_dir(&root).is_err() {
                    bad.store(true, Ordering::Release);
                    return;
                }
                while !stop.load(Ordering::Acquire) {
                    match read_bounded(&root.join("index.bin"), MAX_BYTES) {
                        Ok(None) => {}
                        Ok(Some(bytes)) => match decode(&bytes) {
                            Ok(_) => {
                                reads.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(_) => bad.store(true, Ordering::Release),
                        },
                        Err(_) => bad.store(true, Ordering::Release),
                    }
                    std::thread::yield_now();
                }
            })
        };

        let start = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::new();
        for idx in 0..2 {
            let root = root.clone();
            let files = files.clone();
            let start = Arc::clone(&start);
            let out = tmp.join(&format!("writer-{idx}.out"));
            handles.push(std::thread::spawn(move || -> Result<usize, String> {
                while !start.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
                run_probe(&root, &files, &out)
            }));
        }
        while !ready.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        start.store(true, Ordering::Release);
        let results: Vec<Result<usize, String>> = handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("writer panicked".to_string())))
            .collect();
        stop.store(true, Ordering::Release);
        scan.join().expect("scanner joined");
        for result in &results {
            assert!(result.is_ok(), "{result:?}");
        }
        let total: usize = results
            .iter()
            .map(|r| *r.as_ref().unwrap_or(&0))
            .sum();
        assert_eq!(total, 16);
        assert!(!bad.load(Ordering::Acquire));
        assert!(reads.load(Ordering::Acquire) > 0);
    }

    /// Upstream: `digest_cache_test.zig:317  test "digest cache shares whole
    /// hashes and retains the checkpoint projection"`.
    #[test]
    fn digest_cache_shares_whole_hashes_and_retains_the_checkpoint_projection() {
        if !digest_key::PERSISTENT {
            return;
        }
        let tmp = TempDir::new("projection");
        fs::write(tmp.join("file"), b"first").expect("written");
        let root = tmp.join("cache");
        let file = tmp.join("file");

        struct Projector<'a> {
            calls: &'a mut usize,
        }
        impl Loader for Projector<'_> {
            type Error = Error;

            fn read(&mut self, file: &File, size: u64) -> Result<Value, Error> {
                let mut reader = Reader {
                    calls: Some(self.calls),
                    change: false,
                };
                let mut value = reader.read(file, size)?;
                value.shared = Some([7; 32]);
                Ok(value)
            }
        }

        let mut calls = 0usize;
        let c = cache(&root, MAX_ENTRIES);
        let first = {
            let mut projector = Projector { calls: &mut calls };
            c.get(&file, true, &mut projector).expect("projected")
        };
        let whole = get(&c, &file, &mut calls).expect("whole");
        assert!(whole.hit);
        assert_eq!(first.value.sha256, whole.value.sha256);
        let shared = {
            let mut projector = Projector { calls: &mut calls };
            c.get(&file, true, &mut projector).expect("shared")
        };
        assert!(shared.hit);
        assert_eq!(first.value.shared, shared.value.shared);
        assert_eq!(calls, 1);
        let mut reader = Reader {
            calls: None,
            change: false,
        };
        assert!(matches!(
            Cache::default().get(&file, true, &mut reader),
            Err(Error::DigestProjectionMissing)
        ));
    }

    /// Upstream: `digest_cache_test.zig:347  test "digest cache schema is
    /// bounded versioned and has no implicit home in tests"`.
    #[test]
    fn digest_cache_schema_is_bounded_versioned_and_has_no_implicit_home_in_tests() {
        if !digest_key::PERSISTENT {
            return;
        }
        assert_eq!(environment_root().expect("root"), None);
        assert!(matches!(
            default_root(Path::new("relative")),
            Err(Error::CacheHomeMissing)
        ));
        let mut bytes = [0u8; 44];
        bytes[0..8].copy_from_slice(b"TFDG0001");
        bytes[8..12].copy_from_slice(&((MAX_ENTRIES + 1) as u32).to_le_bytes());
        assert!(is_corrupt(decode(&bytes)));
        let key = Key {
            device: 1,
            inode: 2,
            size: 3,
            mtime: 4,
            ctime: 5,
        };
        let record = Record {
            key,
            value: Value {
                sha256: [1; 32],
                shared: None,
            },
        };
        let duplicate = encode(&[record, record]).expect("encoded duplicate");
        assert!(is_corrupt(decode(&duplicate)));
        assert_eq!(
            generated_root(Path::new("/cache/v1")),
            Path::new("/cache/v1/generated")
        );
    }

    const PARALLEL_TIMEOUT: Duration = Duration::from_millis(200);

    #[derive(Default)]
    struct Gate {
        active: AtomicUsize,
        peak: AtomicUsize,
    }

    impl Gate {
        fn enter(&self) -> usize {
            let active = self.active.fetch_add(1, Ordering::AcqRel) + 1;
            self.peak.fetch_max(active, Ordering::AcqRel);
            active
        }

        fn leave(&self) {
            self.active.fetch_sub(1, Ordering::AcqRel);
        }
    }

    impl Loader for &Gate {
        type Error = Error;

        fn read(&mut self, file: &File, size: u64) -> Result<Value, Error> {
            self.enter();
            let result = (|| -> Result<Value, Error> {
                let start = Instant::now();
                while self.peak.load(Ordering::Acquire) < 2
                    && start.elapsed() < PARALLEL_TIMEOUT
                {
                    std::thread::yield_now();
                }
                let mut hash = Sha256::new();
                let mut buf = [0u8; 16384];
                let mut at = 0u64;
                while at < size {
                    let want = ((size - at) as usize).min(buf.len());
                    read_exact_at(file, &mut buf[..want], at).map_err(Error::Io)?;
                    hash.update(&buf[..want]);
                    at += want as u64;
                }
                Ok(Value {
                    sha256: hash.finalize().into(),
                    shared: None,
                })
            })();
            self.leave();
            result
        }
    }

    /// Upstream: `digest_parallel_test.zig:41  test "digest parallel:
    /// distinct persistent loaders overlap and publication retains every
    /// record"`.
    #[test]
    fn digest_parallel_distinct_persistent_loaders_overlap_and_publication_retains_every_record() {
        if !digest_key::PERSISTENT {
            return;
        }
        let tmp = TempDir::new("parallel-overlap");
        let index = tmp.join("cache");
        let gate = Gate::default();
        let results: Vec<Result<Lookup, Error>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|i| {
                    let name = format!("file-{i}");
                    let path = tmp.join(&name);
                    fs::write(&path, name.as_bytes()).expect("written");
                    let cache_root = index.clone();
                    let gate = &gate;
                    scope.spawn(move || {
                        let mut loader = gate;
                        cache(&cache_root, MAX_ENTRIES).get(&path, false, &mut loader)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("loader joined"))
                .collect()
        });
        for result in &results {
            let got = result.as_ref().expect("loaded");
            assert!(!got.hit);
        }
        assert!(gate.peak.load(Ordering::Acquire) >= 2);
        let bytes =
            read_bounded(&index.join("index.bin"), MAX_BYTES)
                .expect("read")
                .expect("index exists");
        let records = decode(&bytes).expect("decoded");
        assert_eq!(results.len(), records.len());
        for result in &results {
            let got = result.as_ref().expect("loaded");
            let mut found = false;
            for record in &records {
                if Key::equal(record.key, got.key) {
                    assert_eq!(got.value.sha256, record.value.sha256);
                    found = true;
                }
            }
            assert!(found);
        }
    }

    /// Upstream: `digest_parallel_test.zig:83  test "digest parallel:
    /// duplicate real-file work computes once while the index lock is
    /// released"`.
    #[test]
    fn digest_parallel_duplicate_real_file_work_computes_once_while_the_index_lock_is_released() {
        if !digest_key::PERSISTENT {
            return;
        }
        let tmp = TempDir::new("parallel-duplicate");
        fs::write(tmp.join("file"), b"first").expect("written");
        let root = tmp.join("cache");
        let file = tmp.join("file");
        let gate = Gate::default();
        let results: [Result<Lookup, Error>; 2] = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|_| {
                    let cache_root = root.clone();
                    let file = file.clone();
                    let gate = &gate;
                    scope.spawn(move || {
                        let mut loader = gate;
                        cache(&cache_root, MAX_ENTRIES).get(&file, false, &mut loader)
                    })
                })
                .collect();
            let mut iter = handles.into_iter();
            [
                iter.next().expect("first").join().expect("first joined"),
                iter.next().expect("second").join().expect("second joined"),
            ]
        });
        let first = results[0].as_ref().expect("first loaded");
        let second = results[1].as_ref().expect("second loaded");
        assert_eq!(gate.peak.load(Ordering::Acquire), 1);
        assert_ne!(first.hit, second.hit);
        assert_eq!(first.value.sha256, second.value.sha256);
    }

    /// Upstream: `digest_parallel_test.zig:109  test "digest parallel:
    /// pathname replacement after hashing refuses the unchanged original
    /// descriptor"`.
    #[test]
    fn digest_parallel_pathname_replacement_after_hashing_refuses_the_unchanged_original_descriptor() {
        if !digest_key::PERSISTENT {
            return;
        }
        let tmp = TempDir::new("parallel-replace");
        fs::write(tmp.join("file"), b"first").expect("written");
        fs::write(tmp.join("replacement"), b"other").expect("written");
        let dir = tmp.path().to_path_buf();
        let root = tmp.join("cache");
        let file = tmp.join("file");
        struct Replace {
            dir: PathBuf,
        }
        impl Loader for Replace {
            type Error = Error;

            fn read(&mut self, file: &File, _: u64) -> Result<Value, Error> {
                let mut bytes = [0u8; 5];
                assert_eq!(read_exact_at(file, &mut bytes, 0).expect("read"), 5);
                assert_eq!(&bytes, b"first");
                fs::rename(self.dir.join("replacement"), self.dir.join("file"))
                    .expect("renamed");
                let mut digest = [0u8; 32];
                digest.copy_from_slice(&Sha256::digest(bytes));
                Ok(Value {
                    sha256: digest,
                    shared: None,
                })
            }
        }
        let mut replace = Replace { dir };
        assert!(matches!(
            cache(&root, MAX_ENTRIES).get(&file, false, &mut replace),
            Err(Error::DigestFileChanged)
        ));
        assert_eq!(
            File::open(root.join("index.bin"))
                .expect_err("nothing published")
                .kind(),
            io::ErrorKind::NotFound
        );
    }
}
