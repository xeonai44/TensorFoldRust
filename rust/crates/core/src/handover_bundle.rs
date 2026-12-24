//! #2349: a bundle of store files beside a manifest; import is owner-only, no
//! links, extra files refused.
//!
//! Port of `zig/src/core/handover_bundle.zig` (597 lines). Descriptor-relative
//! opens (`openat`/`fstatat`) keep the swap-after-open walks on the directory
//! the verifier opened first; the JSON manifest keeps upstream's exact field
//! order and escaping. Windows refuses `--handover`, so the Unix rules are the
//! ones kept here (as in `handover_copy`).

use std::ffi::{CStr, CString, OsStr};
use std::fs::File as FsFile;
use std::io::{self, Read as _};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::handover_copy as copy;

#[cfg(test)]
use std::cell::RefCell;

// Tests may swap the path after the first no-follow open; production leaves
// this unset. A thread-local keeps parallel walks from seeing another walk's
// hook.
//
// Upstream: `handover_bundle.zig:10  pub var after_open`.
#[cfg(test)]
thread_local! {
    static AFTER_OPEN: RefCell<Option<fn(&Path)>> = const { RefCell::new(None) };
}

#[cfg(test)]
fn call_after_open(dir: &Path) {
    AFTER_OPEN.with(|slot| {
        if let Some(f) = *slot.borrow() {
            f(dir);
        }
    });
}

/// The manifest's name in a bundle.
///
/// Upstream: `handover_bundle.zig:12  pub const manifest_name`.
pub const MANIFEST_NAME: &str = "manifest.json";
/// A bundle holds at most this many files; a manifest past it is refused
/// before anything is read.
///
/// Upstream: `handover_bundle.zig:14  pub const max_files`.
pub const MAX_FILES: usize = 4096;
/// A bundle holds at most this many bytes; a manifest past it is refused
/// before anything is read.
///
/// Upstream: `handover_bundle.zig:15  pub const max_bytes`.
pub const MAX_BYTES: u64 = 32 << 30;
/// The manifest format version written and accepted.
///
/// Upstream: `handover_bundle.zig:16  pub const format`.
pub const FORMAT: u32 = 1;
/// A store bookkeeping file (rewritten on every open), never a state: not in
/// the manifest, allowed beside listed files.
///
/// Upstream: `handover_bundle.zig:51  pub const bookkeeping`.
pub const BOOKKEEPING: &str = "used";

/// One store file in the bundle: its name inside the store directory, its size
/// and its sha256 (lowercase hex).
///
/// Upstream: `handover_bundle.zig:19  pub const File`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct File {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

/// A bundle's manifest.
///
/// Upstream: `handover_bundle.zig:21  pub const Manifest`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub format: u32,
    /// The handover id, hex.
    pub id: String,
    /// Hex; the token itself is never written.
    pub token_sha256: String,
    /// The store family's identity on the exporting server.
    pub identity: u64,
    /// The store's own directory name under its root.
    pub store: String,
    pub model: String,
    pub tokens: u32,
    pub created_ms: i64,
    pub expires_ms: i64,
    pub files: Vec<File>,
}

/// Why a bundle can't be imported: each maps to one of the handover refusals.
///
/// Upstream: `handover_bundle.zig:35  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    HandoverNotFound,
    HandoverDenied,
    HandoverForeignBuild,
    HandoverCorrupt,
    HandoverTooLarge,
    HandoverSync,
    HandoverPermissions,
    PathAlreadyExists,
    FileNotFound,
    StreamTooLong,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::HandoverNotFound => "HandoverNotFound",
            Error::HandoverDenied => "HandoverDenied",
            Error::HandoverForeignBuild => "HandoverForeignBuild",
            Error::HandoverCorrupt => "HandoverCorrupt",
            Error::HandoverTooLarge => "HandoverTooLarge",
            Error::HandoverSync => "HandoverSync",
            Error::HandoverPermissions => "HandoverPermissions",
            Error::PathAlreadyExists => "PathAlreadyExists",
            Error::FileNotFound => "FileNotFound",
            Error::StreamTooLong => "StreamTooLong",
            Error::Io => "Io",
        })
    }
}

impl std::error::Error for Error {}

impl From<copy::Error> for Error {
    fn from(_: copy::Error) -> Self {
        Error::HandoverCorrupt
    }
}

/// What `write` copies: the store directory's path and the names of the
/// state's files in it.
///
/// Upstream: `handover_bundle.zig:38  pub const Source`.
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    pub dir: &'a Path,
    pub names: &'a [&'a str],
}

/// A name the manifest may carry: a plain file name of the store, never a
/// path.
///
/// Upstream: `handover_bundle.zig:41  pub fn safeName`.
#[must_use]
pub fn safe_name(name: &str) -> bool {
    safe_name_bytes(name.as_bytes())
}

fn safe_name_bytes(name: &[u8]) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name[0] != b'.'
        && name
            .iter()
            .all(|&c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
}

/// A directory opened on a descriptor, so a path swap cannot redirect later
/// reads or writes.
struct Dir {
    file: FsFile,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryKind {
    File,
    Dir,
    Other,
}

struct Entry {
    name: Vec<u8>,
    kind: EntryKind,
}

impl Dir {
    fn open_path(path: &Path, nofollow: bool) -> io::Result<Dir> {
        let c = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| io::Error::from_raw_os_error(libc::EINVAL))?;
        let mut flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC;
        if nofollow {
            flags |= libc::O_NOFOLLOW;
        }
        // Safety: `c` is NUL-terminated; the returned descriptor is owned by
        // the File.
        let fd = unsafe { libc::open(c.as_ptr(), flags) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // Safety: `fd` is a fresh non-negative descriptor from open.
        Ok(Dir {
            file: unsafe { FsFile::from_raw_fd(fd) },
        })
    }

    fn subdir(&self, name: &CStr) -> io::Result<Dir> {
        // Safety: `name` is NUL-terminated and `self.file` is open.
        let fd = unsafe {
            libc::openat(
                self.file.as_raw_fd(),
                name.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // Safety: `fd` is a fresh non-negative descriptor from openat.
        Ok(Dir {
            file: unsafe { FsFile::from_raw_fd(fd) },
        })
    }

    fn subdir_str(&self, name: &str) -> io::Result<Dir> {
        let c = CString::new(name).map_err(|_| io::Error::from_raw_os_error(libc::EINVAL))?;
        self.subdir(&c)
    }

    fn open_file_nofollow(&self, name: &str) -> io::Result<FsFile> {
        let c = CString::new(name).map_err(|_| io::Error::from_raw_os_error(libc::EINVAL))?;
        self.open_file_nofollow_c(&c)
    }

    fn open_file_nofollow_c(&self, name: &CStr) -> io::Result<FsFile> {
        // Safety: `name` is NUL-terminated and `self.file` is open.
        let fd = unsafe {
            libc::openat(
                self.file.as_raw_fd(),
                name.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // Safety: `fd` is a fresh non-negative descriptor from openat.
        Ok(unsafe { FsFile::from_raw_fd(fd) })
    }

    fn create_dir(&self, name: &CStr, mode: u32) -> io::Result<()> {
        // Safety: `name` is NUL-terminated and `self.file` is open.
        let rc = unsafe {
            libc::mkdirat(
                self.file.as_raw_fd(),
                name.as_ptr(),
                mode as libc::mode_t,
            )
        };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn is_directory(&self) -> bool {
        self.file
            .metadata()
            .is_ok_and(|m| m.file_type().is_dir())
    }

    fn entries(&self) -> Result<Vec<Entry>, Error> {
        // A fresh descriptor on the same directory with its own offset, so
        // the directory can be listed more than once.
        // Safety: `self.file` is open; the returned descriptor is owned.
        let fd = unsafe {
            libc::openat(
                self.file.as_raw_fd(),
                c".".as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(Error::HandoverCorrupt);
        }
        // Safety: `fd` is a fresh directory descriptor; fdopendir owns it.
        let dirp = unsafe { libc::fdopendir(fd) };
        if dirp.is_null() {
            // Safety: `fd` was not taken by fdopendir.
            unsafe { libc::close(fd) };
            return Err(Error::HandoverCorrupt);
        }
        let mut out = Vec::new();
        let mut bad = false;
        loop {
            // Safety: the errno slot is this thread's.
            unsafe { *errno_slot() = 0 };
            // Safety: `dirp` is a live DIR from fdopendir.
            let ent = unsafe { libc::readdir(dirp) };
            if ent.is_null() {
                // Safety: the errno slot is this thread's.
                if unsafe { *errno_slot() } != 0 {
                    bad = true;
                }
                break;
            }
            // Safety: `d_name` is NUL-terminated within the live dirent.
            let name = unsafe { CStr::from_ptr((*ent).d_name.as_ptr()) }.to_bytes();
            if name == b"." || name == b".." {
                continue;
            }
            let Ok(c) = CString::new(name) else {
                bad = true;
                break;
            };
            // Safety: `st` is a plain out-parameter; the call is relative to
            // the live directory descriptor with no symlink following.
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            let rc = unsafe {
                libc::fstatat(
                    self.file.as_raw_fd(),
                    c.as_ptr(),
                    &mut st,
                    libc::AT_SYMLINK_NOFOLLOW,
                )
            };
            if rc != 0 {
                bad = true;
                break;
            }
            let mode = (st.st_mode as u32) & (libc::S_IFMT as u32);
            let kind = if mode == libc::S_IFREG as u32 {
                EntryKind::File
            } else if mode == libc::S_IFDIR as u32 {
                EntryKind::Dir
            } else {
                EntryKind::Other
            };
            out.push(Entry {
                name: name.to_vec(),
                kind,
            });
        }
        // Safety: `dirp` is a live DIR and closes its descriptor.
        unsafe { libc::closedir(dirp) };
        if bad {
            Err(Error::HandoverCorrupt)
        } else {
            Ok(out)
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn errno_slot() -> *mut libc::c_int {
    // Safety: the thread-local errno pointer is always valid on this platform.
    unsafe { libc::__error() }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn errno_slot() -> *mut libc::c_int {
    // Safety: the thread-local errno pointer is always valid on this platform.
    unsafe { libc::__errno_location() }
}

fn current_uid() -> u32 {
    // Safety: getuid always succeeds and has no preconditions.
    unsafe { libc::getuid() }
}

/// This user's owner-only descriptor: matching uid, no group or world bits.
fn owned_file(f: &FsFile) -> Result<(), Error> {
    let st = f.metadata().map_err(|_| Error::HandoverCorrupt)?;
    if st.uid() != current_uid() || st.mode() & 0o077 != 0 {
        return Err(Error::HandoverCorrupt);
    }
    Ok(())
}

fn owned(dir: &Dir) -> Result<(), Error> {
    owned_file(&dir.file)
}

/// A checked bundle: its manifest, and a private 0700 copy of the listed store
/// files (free with `deinit`).
///
/// Upstream: `handover_bundle.zig:266  pub const Checked`.
#[derive(Debug)]
pub struct Checked {
    pub value: Manifest,
    pub copy: PathBuf,
}

impl Checked {
    /// Remove the private copy.
    ///
    /// Upstream: `handover_bundle.zig:272  pub fn deinit`.
    pub fn deinit(self) {
        copy::drop(self.copy);
    }
}

/// Bundle at `<root>/<id>`: files copied into `<root>/.<id>.part/<store>/`,
/// then sealed; failure removes the part.
///
/// Upstream: `handover_bundle.zig:54  pub fn write`.
///
/// # Errors
/// A bad name ([`Error::HandoverCorrupt`]), a missing source
/// ([`Error::FileNotFound`]), an existing bundle
/// ([`Error::PathAlreadyExists`]), or a seal refusal.
pub fn write(root: &Path, src: Source<'_>, m: &Manifest) -> Result<(), Error> {
    for n in src.names {
        if !safe_name(n) {
            return Err(Error::HandoverCorrupt);
        }
    }
    if !safe_name(&m.id) || !safe_name(&m.store) {
        return Err(Error::HandoverCorrupt);
    }
    let part = part_path(root, &m.id);
    delete_tree(&part);
    let outcome = (|| -> Result<(), Error> {
        prepare(root, &part)?;
        let store_dir = part.join(&m.store);
        std::fs::create_dir_all(&store_dir).map_err(|_| Error::Io)?;
        for n in src.names {
            let from = src.dir.join(n);
            let data = read_file_limited(&from, MAX_BYTES)?;
            let to = store_dir.join(n);
            std::fs::write(&to, &data).map_err(|_| Error::Io)?;
        }
        seal(root, &part, m)
    })();
    if outcome.is_err() {
        delete_tree(&part);
    }
    outcome
}

/// Remove a file, symlink or directory tree; failures are ignored.
fn delete_tree(path: &Path) {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_dir() => {
            let _ = std::fs::remove_dir_all(path);
        }
        Ok(_) => {
            let _ = std::fs::remove_file(path);
        }
        Err(_) => {}
    }
}

/// Read a source file up to `max` bytes, as `readFileAlloc(.limited(max))`.
fn read_file_limited(path: &Path, max: u64) -> Result<Vec<u8>, Error> {
    let mut f = match FsFile::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Err(Error::FileNotFound),
        Err(_) => return Err(Error::Io),
    };
    let mut out = Vec::new();
    let mut buf = [0u8; 1 << 16];
    loop {
        let n = f.read(&mut buf).map_err(|_| Error::Io)?;
        if n == 0 {
            break;
        }
        if out.len() as u64 + n as u64 > max {
            return Err(Error::StreamTooLong);
        }
        out.extend_from_slice(&buf[..n]);
    }
    Ok(out)
}

/// Bundles root and part directory made owner-only (0700) before anything is
/// written, whatever the umask.
///
/// Upstream: `handover_bundle.zig:79  pub fn prepare`.
///
/// # Errors
/// [`Error::Io`] when a directory cannot be made, or
/// [`Error::HandoverPermissions`] when its mode cannot be set.
pub fn prepare(root: &Path, part: &Path) -> Result<(), Error> {
    std::fs::create_dir_all(root).map_err(|_| Error::Io)?;
    owner_only(root, 0o700)?;
    std::fs::create_dir_all(part).map_err(|_| Error::Io)?;
    owner_only(part, 0o700)?;
    Ok(())
}

/// Where a bundle is made before it is sealed: `<root>/.<id>.part`.
///
/// Upstream: `handover_bundle.zig:88  pub fn partPath`.
#[must_use]
pub fn part_path(root: &Path, id: &str) -> PathBuf {
    root.join(format!(".{id}.part"))
}

/// Hash `<part>/<m.store>/` into the manifest, write it, rename the part to
/// `<root>/<m.id>`; never replace a bundle.
///
/// Upstream: `handover_bundle.zig:95  pub fn seal`.
///
/// # Errors
/// [`Error::HandoverCorrupt`] for a bad name, link or extra kind or an empty
/// store, [`Error::HandoverTooLarge`] past the file or byte cap,
/// [`Error::PathAlreadyExists`] when the bundle already exists, and the sync
/// or permission refusals.
pub fn seal(root: &Path, part: &Path, m: &Manifest) -> Result<(), Error> {
    if !safe_name(&m.id) || !safe_name(&m.store) {
        return Err(Error::HandoverCorrupt);
    }
    let final_path = root.join(&m.id);
    if std::fs::metadata(&final_path).is_ok() {
        return Err(Error::PathAlreadyExists);
    }
    let store_dir = part.join(&m.store);
    let d = Dir::open_path(&store_dir, false).map_err(|e| {
        if e.kind() == io::ErrorKind::NotFound {
            Error::FileNotFound
        } else {
            Error::Io
        }
    })?;
    let mut files = Vec::new();
    let mut total: u64 = 0;
    for e in d.entries()? {
        if e.kind != EntryKind::File {
            return Err(Error::HandoverCorrupt);
        }
        if e.name.as_slice() == BOOKKEEPING.as_bytes() {
            continue;
        }
        if !safe_name_bytes(&e.name) {
            return Err(Error::HandoverCorrupt);
        }
        if files.len() >= MAX_FILES {
            return Err(Error::HandoverTooLarge);
        }
        let name_os = OsStr::from_bytes(&e.name);
        let p = store_dir.join(name_os);
        owner_only(&p, 0o600)?;
        let c = CString::new(e.name.as_slice()).map_err(|_| Error::HandoverCorrupt)?;
        let got = hash_at(&d, &c, MAX_BYTES.saturating_sub(total))?;
        total += got.bytes;
        sync_path(&p, Synced::File)?;
        let name = String::from_utf8(e.name).map_err(|_| Error::HandoverCorrupt)?;
        files.push(File {
            name,
            bytes: got.bytes,
            sha256: hex_lower(&got.digest),
        });
    }
    if files.is_empty() {
        return Err(Error::HandoverCorrupt);
    }
    drop(d);
    let mut full = m.clone();
    full.files = files;
    let text = manifest_text(&full);
    let mpath = part.join(MANIFEST_NAME);
    std::fs::write(&mpath, text.as_bytes()).map_err(|_| Error::Io)?;
    owner_only(&mpath, 0o600)?;
    sync_path(&mpath, Synced::File)?;
    owner_only(&store_dir, 0o700)?;
    owner_only(part, 0o700)?;
    sync_path(&store_dir, Synced::Dir)?;
    sync_path(part, Synced::Dir)?;
    owner_only(root, 0o700)?;
    match std::fs::rename(part, &final_path) {
        Ok(()) => {}
        Err(e) if e.raw_os_error() == Some(libc::EEXIST) => {
            return Err(Error::PathAlreadyExists);
        }
        Err(_) => return Err(Error::Io),
    }
    sync_path(root, Synced::Dir)?;
    Ok(())
}

struct Hashed {
    digest: [u8; 32],
    bytes: u64,
}

/// File sha256 and size from an already-open file, read in pieces, refused
/// past `most`.
///
/// Upstream: `handover_bundle.zig:173  fn hashFile`.
fn hash_file(f: &FsFile, most: u64) -> Result<Hashed, Error> {
    let mut buf = vec![0u8; 1 << 20];
    let mut h = Sha256::new();
    let mut bytes: u64 = 0;
    loop {
        let n = f
            .read_at(&mut buf, bytes)
            .map_err(|_| Error::HandoverCorrupt)?;
        if n == 0 {
            break;
        }
        bytes += n as u64;
        if bytes > most {
            return Err(Error::HandoverTooLarge);
        }
        h.update(&buf[..n]);
    }
    Ok(Hashed {
        digest: h.finalize().into(),
        bytes,
    })
}

/// File sha256 from `dir`/`name`, opened with no link following, so the path
/// cannot be swapped.
///
/// Upstream: `handover_bundle.zig:192  fn hashAt`.
fn hash_at(dir: &Dir, name: &CStr, most: u64) -> Result<Hashed, Error> {
    let f = dir
        .open_file_nofollow_c(name)
        .map_err(|_| Error::HandoverCorrupt)?;
    owned_file(&f)?;
    hash_file(&f, most)
}

/// Bytes of `name` in `dir`, opened with no link following; refused past
/// `most`.
///
/// Upstream: `handover_bundle.zig:200  fn slurp`.
fn slurp(dir: &Dir, name: &str, most: usize) -> Result<Vec<u8>, Error> {
    let f = match dir.open_file_nofollow(name) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Err(Error::FileNotFound),
        Err(_) => return Err(Error::HandoverCorrupt),
    };
    owned_file(&f)?;
    let mut out = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        let offset = out.len() as u64;
        let n = f
            .read_at(&mut tmp, offset)
            .map_err(|_| Error::HandoverCorrupt)?;
        if n == 0 {
            break;
        }
        if out.len() + n > most {
            return Err(Error::HandoverCorrupt);
        }
        out.extend_from_slice(&tmp[..n]);
    }
    Ok(out)
}

/// Whether a path sync is a file's data or a directory's entries (a rename
/// into it).
///
/// Upstream: `handover_bundle.zig:216  pub const Synced`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Synced {
    File,
    Dir,
}

/// The platform tags the sync-access rule distinguishes.
///
/// Upstream: `handover_bundle.zig:230  syncAccess`'s `std.Target.Os.Tag`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OsTag {
    Windows,
    Linux,
    MacOs,
}

/// The open access a sync needs.
///
/// Upstream: `handover_bundle.zig:230  syncAccess`'s `ACCMODE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncAccess {
    RdOnly,
    RdWr,
}

/// Windows flushes a file only through a handle that may write
/// (FlushFileBuffers); POSIX fsyncs a read-only one.
///
/// Upstream: `handover_bundle.zig:230  pub fn syncAccess`.
#[must_use]
pub fn sync_access(os: OsTag, kind: Synced) -> SyncAccess {
    if os == OsTag::Windows && kind == Synced::File {
        SyncAccess::RdWr
    } else {
        SyncAccess::RdOnly
    }
}

fn current_os() -> OsTag {
    if cfg!(target_os = "macos") {
        OsTag::MacOs
    } else {
        OsTag::Linux
    }
}

/// `path` synced to stable storage: a file's data, or a directory's entries.
///
/// Upstream: `handover_bundle.zig:219  fn syncPath`.
fn sync_path(path: &Path, kind: Synced) -> Result<(), Error> {
    let c = CString::new(path.as_os_str().as_bytes()).map_err(|_| Error::HandoverSync)?;
    let flags = match sync_access(current_os(), kind) {
        SyncAccess::RdWr => libc::O_RDWR,
        SyncAccess::RdOnly => libc::O_RDONLY,
    };
    // Safety: `c` is NUL-terminated; the descriptor is closed below.
    let fd = unsafe { libc::open(c.as_ptr(), flags) };
    if fd < 0 {
        return Err(Error::HandoverSync);
    }
    // Safety: `fd` is open for the duration of the fsync and close.
    let synced = unsafe { libc::fsync(fd) } == 0;
    // Safety: `fd` is the descriptor opened above and is not used again.
    unsafe { libc::close(fd) };
    if synced {
        Ok(())
    } else {
        Err(Error::HandoverSync)
    }
}

/// Owner-only: `mode` on `path` (0700 a directory, 0600 a file).
///
/// Upstream: `handover_bundle.zig:235  fn ownerOnly`.
fn owner_only(path: &Path, mode: u32) -> Result<(), Error> {
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
        .map_err(|_| Error::HandoverPermissions)
}

fn manifest_text(m: &Manifest) -> String {
    let mut out = Vec::new();
    out.extend_from_slice(
        format!(
            "{{\"format\":{},\"id\":\"{}\",\"token_sha256\":\"{}\",\"identity\":{},\"store\":\"{}\",\"model\":",
            m.format, m.id, m.token_sha256, m.identity, m.store
        )
        .as_bytes(),
    );
    quote(&mut out, &m.model);
    out.extend_from_slice(
        format!(
            ",\"tokens\":{},\"created_ms\":{},\"expires_ms\":{},\"files\":[",
            m.tokens, m.created_ms, m.expires_ms
        )
        .as_bytes(),
    );
    for (i, f) in m.files.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(
            format!(
                "{{\"name\":\"{}\",\"bytes\":{},\"sha256\":\"{}\"}}",
                f.name, f.bytes, f.sha256
            )
            .as_bytes(),
        );
    }
    out.extend_from_slice(b"]}\n");
    String::from_utf8(out).expect("manifest text is UTF-8")
}

/// JSON-quote `s` as upstream's `quote`: quotes, backslashes and control bytes
/// (as lowercase `\u00xx`); all other bytes pass through.
fn quote(out: &mut Vec<u8>, s: &str) {
    out.push(b'"');
    for &c in s.as_bytes() {
        match c {
            b'"' | b'\\' => {
                out.push(b'\\');
                out.push(c);
            }
            0..=0x1f => {
                out.extend_from_slice(format!("\\u{c:04x}").as_bytes());
            }
            _ => out.push(c),
        }
    }
    out.push(b'"');
}

fn json_obj(v: &Value) -> Result<&serde_json::Map<String, Value>, Error> {
    match v {
        Value::Object(o) => Ok(o),
        _ => Err(Error::HandoverCorrupt),
    }
}

fn json_str(o: &serde_json::Map<String, Value>, k: &str) -> Result<String, Error> {
    match o.get(k) {
        Some(Value::String(s)) => Ok(s.clone()),
        _ => Err(Error::HandoverCorrupt),
    }
}

fn json_u64(o: &serde_json::Map<String, Value>, k: &str) -> Result<u64, Error> {
    match o.get(k) {
        Some(Value::Number(n)) => n.as_u64().ok_or(Error::HandoverCorrupt),
        _ => Err(Error::HandoverCorrupt),
    }
}

fn json_i64(o: &serde_json::Map<String, Value>, k: &str) -> Result<i64, Error> {
    match o.get(k) {
        Some(Value::Number(n)) => n.as_i64().ok_or(Error::HandoverCorrupt),
        _ => Err(Error::HandoverCorrupt),
    }
}

fn json_u32(o: &serde_json::Map<String, Value>, k: &str) -> Result<u32, Error> {
    let n = json_u64(o, k)?;
    u32::try_from(n).map_err(|_| Error::HandoverCorrupt)
}

// Value parse, not a typed Manifest parse, as upstream does.
fn manifest_of(v: &Value) -> Result<Manifest, Error> {
    let o = json_obj(v)?;
    let list = match o.get("files") {
        Some(Value::Array(a)) => a,
        _ => return Err(Error::HandoverCorrupt),
    };
    let mut files = Vec::with_capacity(list.len());
    for item in list {
        let fo = json_obj(item)?;
        files.push(File {
            name: json_str(fo, "name")?,
            bytes: json_u64(fo, "bytes")?,
            sha256: json_str(fo, "sha256")?,
        });
    }
    Ok(Manifest {
        format: json_u32(o, "format")?,
        id: json_str(o, "id")?,
        token_sha256: json_str(o, "token_sha256")?,
        identity: json_u64(o, "identity")?,
        store: json_str(o, "store")?,
        model: json_str(o, "model")?,
        tokens: json_u32(o, "tokens")?,
        created_ms: json_i64(o, "created_ms")?,
        expires_ms: json_i64(o, "expires_ms")?,
        files,
    })
}

fn hex_val(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

fn parse_hex_32(s: &str) -> Option<[u8; 32]> {
    let b = s.as_bytes();
    if b.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        let hi = hex_val(b[2 * i])?;
        let lo = hex_val(b[2 * i + 1])?;
        *o = (hi << 4) | lo;
    }
    Some(out)
}

fn digest_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
}

fn hex_lower(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        write!(out, "{b:02x}").expect("a string write");
    }
    out
}

/// Import: no-follow parent (this uid, no group/world write), id dir
/// relative, listed files hashed into a private copy.
///
/// Upstream: `handover_bundle.zig:318  pub fn verify`.
///
/// # Errors
/// [`Error::HandoverNotFound`], [`Error::HandoverDenied`],
/// [`Error::HandoverForeignBuild`] or [`Error::HandoverCorrupt`]; a corrupt
/// file, link or extra entry names itself in `detail`.
pub fn verify(
    dir: &Path,
    identity: u64,
    token_sha256: &str,
    now_ms: i64,
    detail: &mut [u8; 128],
) -> Result<Checked, Error> {
    let mut proven = false;
    verify_proven(
        dir,
        identity,
        token_sha256,
        now_ms,
        detail,
        &mut proven,
    )
}

/// As [`verify`]; `proven` is set once the bundle is found and the caller's
/// token is its own and unexpired.
///
/// Upstream: `handover_bundle.zig:324  pub fn verifyProven`.
///
/// # Errors
/// As [`verify`].
pub fn verify_proven(
    dir: &Path,
    identity: u64,
    token_sha256: &str,
    now_ms: i64,
    detail: &mut [u8; 128],
    proven: &mut bool,
) -> Result<Checked, Error> {
    detail.fill(0);
    *proven = false;
    let Some(id_os) = dir.file_name() else {
        return Err(Error::HandoverCorrupt);
    };
    let Some(parent) = dir.parent() else {
        return Err(Error::HandoverCorrupt);
    };
    if parent.as_os_str().is_empty() {
        return Err(Error::HandoverCorrupt);
    }
    let Some(id) = id_os.to_str() else {
        return Err(Error::HandoverCorrupt);
    };
    if !safe_name(id) {
        return Err(Error::HandoverCorrupt);
    }
    let root = match Dir::open_path(parent, true) {
        Ok(d) => d,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Err(Error::HandoverNotFound),
        Err(_) => return Err(Error::HandoverCorrupt),
    };
    if !root.is_directory() {
        return Err(Error::HandoverCorrupt);
    }
    copy::root_owned(&root.file)?;
    let d = match root.subdir_str(id) {
        Ok(d) => d,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Err(Error::HandoverNotFound),
        Err(_) => return Err(Error::HandoverCorrupt),
    };
    if !d.is_directory() {
        return Err(Error::HandoverCorrupt);
    }
    owned(&d)?;
    #[cfg(test)]
    call_after_open(dir);
    let dest = copy::make(parent)?;
    let outcome = (|| -> Result<Manifest, Error> {
        let dest_name = dest
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or(Error::HandoverCorrupt)?;
        let dd = root.subdir_str(dest_name).map_err(|_| Error::HandoverCorrupt)?;
        plain_manifest(&d, detail)?; // never read through a link
        let text = match slurp(&d, MANIFEST_NAME, 1 << 20) {
            Ok(text) => text,
            Err(Error::FileNotFound) => return Err(Error::HandoverNotFound),
            Err(e) => return Err(e),
        };
        let parsed: Value =
            serde_json::from_slice(&text).map_err(|_| Error::HandoverCorrupt)?;
        let m = manifest_of(&parsed)?;
        if m.format != FORMAT || !safe_name(&m.store) || !safe_name(&m.id) {
            return Err(Error::HandoverCorrupt);
        }
        if m.token_sha256.len() != 64 || token_sha256.len() != 64 {
            return Err(Error::HandoverDenied);
        }
        let want = parse_hex_32(&m.token_sha256).ok_or(Error::HandoverCorrupt)?;
        let got = parse_hex_32(token_sha256).ok_or(Error::HandoverDenied)?;
        if !digest_eq(&want, &got) {
            return Err(Error::HandoverDenied);
        }
        if now_ms >= m.expires_ms {
            return Err(Error::HandoverDenied);
        }
        *proven = true; // later refusals are this caller's own bundle failing
        if m.identity != identity {
            return Err(Error::HandoverForeignBuild);
        }
        if m.files.len() > MAX_FILES {
            return Err(Error::HandoverCorrupt);
        }
        let mut listed_bytes: u64 = 0;
        for f in &m.files {
            listed_bytes = listed_bytes.saturating_add(f.bytes);
        }
        if listed_bytes > MAX_BYTES {
            return Err(Error::HandoverCorrupt);
        }
        kinds(&d, &m.store, detail)?;
        let sd = d.subdir_str(&m.store).map_err(|_| Error::HandoverCorrupt)?;
        owned(&sd)?;
        let store_c = CString::new(m.store.as_str()).map_err(|_| Error::HandoverCorrupt)?;
        dd.create_dir(&store_c, 0o700).map_err(|_| Error::HandoverCorrupt)?;
        let ds = dd.subdir(&store_c).map_err(|_| Error::HandoverCorrupt)?;
        // Safety: `ds.file` is an open directory descriptor.
        if unsafe { libc::fchmod(ds.file.as_raw_fd(), 0o700 as libc::mode_t) } != 0 {
            return Err(Error::HandoverCorrupt);
        }
        for f in &m.files {
            if !safe_name(&f.name) {
                return Err(named(detail, f.name.as_bytes()));
            }
            let read = copy::file_in(&sd.file, &f.name, &ds.file, f.bytes)
                .map_err(|_| named(detail, f.name.as_bytes()))?;
            if read.bytes != f.bytes {
                return Err(named(detail, f.name.as_bytes()));
            }
            if hex_lower(&read.digest) != f.sha256 {
                return Err(named(detail, f.name.as_bytes()));
            }
        }
        for e in sd.entries()? {
            if e.kind != EntryKind::File {
                return Err(named(detail, &e.name));
            }
            let mut listed = false;
            for f in &m.files {
                if f.name.as_bytes() == e.name.as_slice() {
                    listed = true;
                    break;
                }
            }
            if !listed && e.name.as_slice() != BOOKKEEPING.as_bytes() {
                return Err(named(detail, &e.name));
            }
        }
        Ok(m)
    })();
    match outcome {
        Ok(value) => Ok(Checked { value, copy: dest }),
        Err(e) => {
            copy::drop(dest);
            Err(e)
        }
    }
}

/// The manifest is a plain file in the bundle, not a link (a missing bundle or
/// manifest: not found).
///
/// Upstream: `handover_bundle.zig:404  fn plainManifest`.
fn plain_manifest(d: &Dir, detail: &mut [u8; 128]) -> Result<(), Error> {
    for e in d.entries()? {
        if e.name.as_slice() == MANIFEST_NAME.as_bytes() {
            if e.kind != EntryKind::File {
                return Err(named(detail, &e.name));
            }
            return Ok(());
        }
    }
    Err(Error::HandoverNotFound)
}

/// Manifest a plain file, store a directory, nothing a link; every store entry
/// a plain file. Checked before any read.
///
/// Upstream: `handover_bundle.zig:414  fn kinds`.
fn kinds(d: &Dir, store: &str, detail: &mut [u8; 128]) -> Result<(), Error> {
    let store_bytes = store.as_bytes();
    let mut saw_store = false;
    for e in d.entries()? {
        if e.name.as_slice() == store_bytes {
            if e.kind != EntryKind::Dir {
                return Err(named(detail, &e.name));
            }
            saw_store = true;
        } else if e.kind != EntryKind::File {
            return Err(named(detail, &e.name));
        }
    }
    if !saw_store {
        return Err(Error::HandoverCorrupt);
    }
    let sd = d.subdir_str(store).map_err(|_| Error::HandoverCorrupt)?;
    owned(&sd)?;
    for e in sd.entries()? {
        if e.kind != EntryKind::File {
            return Err(named(detail, &e.name));
        }
    }
    Ok(())
}

fn named(detail: &mut [u8; 128], name: &[u8]) -> Error {
    let n = name.len().min(detail.len());
    detail[..n].copy_from_slice(&name[..n]);
    Error::HandoverCorrupt
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::{PermissionsExt, symlink};

    const DIGEST_HEX: &str = concat!(
        "aabbccdd00112233445566778899abcd",
        "aabbccdd00112233445566778899abcd"
    );
    const OTHER_HEX: &str = concat!(
        "ffbbccdd00112233445566778899abcd",
        "aabbccdd00112233445566778899abcd"
    );

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(name: &str) -> TempDir {
            let path = std::env::temp_dir().join(format!(
                "tensorfold-handover-bundle-{name}-{}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            TempDir { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// Upstream: `handover_bundle.zig:439  fn fixture`, and
    /// `handover_bundle_test.zig:11  fn fixture`.
    fn fixture(tmp: &TempDir) -> PathBuf {
        let base = fs::canonicalize(&tmp.path).unwrap();
        let store = base.join("store/0123abcd");
        fs::create_dir_all(&store).unwrap();
        fs::write(store.join("s1.st"), "state metadata").unwrap();
        fs::write(store.join("b1.blk"), "rows of block one").unwrap();
        fs::write(store.join("b2.blk"), "rows of block two").unwrap();
        base
    }

    /// Upstream: `handover_bundle.zig:455  fn sample`.
    fn sample(store: &str) -> Manifest {
        Manifest {
            format: FORMAT,
            id: "00112233445566778899aabbccddeeff".into(),
            token_sha256: DIGEST_HEX.into(),
            identity: 7,
            store: store.into(),
            model: "nemotron \"test\"".into(),
            tokens: 4096,
            created_ms: 1,
            expires_ms: 1000,
            files: Vec::new(),
        }
    }

    fn detail_text(detail: &[u8; 128]) -> String {
        let n = detail
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(detail.len());
        String::from_utf8_lossy(&detail[..n]).into_owned()
    }

    /// Reset the test-only hook even if an assertion unwinds.
    struct HookGuard;

    impl HookGuard {
        fn set(hook: Option<fn(&Path)>) -> HookGuard {
            AFTER_OPEN.with(|slot| *slot.borrow_mut() = hook);
            HookGuard
        }
    }

    impl Drop for HookGuard {
        fn drop(&mut self) {
            AFTER_OPEN.with(|slot| *slot.borrow_mut() = None);
        }
    }

    fn link_dir(target: &str, link: &Path) {
        symlink(target, link).unwrap();
    }

    /// Upstream: `handover_bundle.zig:459  test "a written bundle verifies,
    /// and every planted fault is refused by name"`.
    #[test]
    fn a_written_bundle_verifies_and_every_planted_fault_is_refused_by_name() {
        if cfg!(windows) {
            return;
        }
        let tmp = TempDir::new("verify");
        let base = fixture(&tmp);
        let src_dir = base.join("store/0123abcd");
        let root = base.join("handovers");
        let m = sample("0123abcd");
        write(
            &root,
            Source {
                dir: &src_dir,
                names: &["s1.st", "b1.blk", "b2.blk"],
            },
            &m,
        )
        .unwrap();
        assert_eq!(
            write(
                &root,
                Source {
                    dir: &src_dir,
                    names: &["s1.st"],
                },
                &m,
            ),
            Err(Error::PathAlreadyExists)
        );
        let dir = root.join(&m.id);
        let mut detail = [0u8; 128];
        {
            let ok = verify(&dir, 7, DIGEST_HEX, 5, &mut detail).unwrap();
            assert_eq!(4096, ok.value.tokens);
            assert_eq!(3, ok.value.files.len());
            assert_eq!("nemotron \"test\"", ok.value.model);
            ok.deinit();
        }
        assert_eq!(
            verify(&dir, 7, OTHER_HEX, 5, &mut detail).unwrap_err(),
            Error::HandoverDenied
        );
        assert_eq!(
            verify(&dir, 7, DIGEST_HEX, 1000, &mut detail).unwrap_err(),
            Error::HandoverDenied
        );
        assert_eq!(
            verify(&dir, 8, DIGEST_HEX, 5, &mut detail).unwrap_err(),
            Error::HandoverForeignBuild
        );
        let missing = root.join("ffffffffffffffffffffffffffffffff");
        assert_eq!(
            verify(&missing, 7, DIGEST_HEX, 5, &mut detail).unwrap_err(),
            Error::HandoverNotFound
        );

        let b1 = dir.join("0123abcd/b1.blk");
        fs::write(&b1, "rows of block onE").unwrap(); // one byte flipped
        assert_eq!(
            verify(&dir, 7, DIGEST_HEX, 5, &mut detail).unwrap_err(),
            Error::HandoverCorrupt
        );
        assert_eq!("b1.blk", detail_text(&detail));
        fs::write(&b1, "rows of").unwrap(); // truncated
        assert_eq!(
            verify(&dir, 7, DIGEST_HEX, 5, &mut detail).unwrap_err(),
            Error::HandoverCorrupt
        );
        fs::write(&b1, "rows of block one").unwrap();
        verify(&dir, 7, DIGEST_HEX, 5, &mut detail)
            .unwrap()
            .deinit();

        let planted = dir.join("0123abcd/s9.st");
        fs::write(&planted, "a state nobody exported").unwrap();
        assert_eq!(
            verify(&dir, 7, DIGEST_HEX, 5, &mut detail).unwrap_err(),
            Error::HandoverCorrupt
        );
        assert_eq!("s9.st", detail_text(&detail));
        fs::remove_file(&planted).unwrap();

        fs::remove_file(&b1).unwrap(); // a block deleted
        assert_eq!(
            verify(&dir, 7, DIGEST_HEX, 5, &mut detail).unwrap_err(),
            Error::HandoverCorrupt
        );
    }

    /// Upstream: `handover_bundle.zig:512  test "a failed write leaves no
    /// bundle and no part directory"`.
    #[test]
    fn a_failed_write_leaves_no_bundle_and_no_part_directory() {
        if cfg!(windows) {
            return;
        }
        let tmp = TempDir::new("failed-write");
        let base = fixture(&tmp);
        let src_dir = base.join("store/0123abcd");
        let root = base.join("handovers");
        let m = sample("0123abcd");
        assert_eq!(
            write(
                &root,
                Source {
                    dir: &src_dir,
                    names: &["s1.st", "gone.blk"],
                },
                &m,
            ),
            Err(Error::FileNotFound)
        );
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
        assert_eq!(
            write(
                &root,
                Source {
                    dir: &src_dir,
                    names: &["../s1.st"],
                },
                &m,
            ),
            Err(Error::HandoverCorrupt)
        );
    }

    /// Upstream: `handover_bundle.zig:533  test "names are plain store file
    /// names"`.
    #[test]
    fn names_are_plain_store_file_names() {
        if cfg!(windows) {
            return;
        }
        assert!(safe_name("v3-0a1b.blk"));
        assert!(!safe_name("../etc"));
        assert!(!safe_name("a/b"));
        assert!(!safe_name(".hidden"));
        assert!(!safe_name(""));
    }

    /// Upstream: `handover_bundle.zig:542  test "links in a bundle are refused
    /// before anything is read through them"`.
    #[test]
    fn links_in_a_bundle_are_refused_before_anything_is_read_through_them() {
        if cfg!(windows) {
            return;
        }
        let tmp = TempDir::new("links");
        let base = fixture(&tmp);
        let src_dir = base.join("store/0123abcd");
        let root = base.join("handovers");
        let m = sample("0123abcd");
        write(
            &root,
            Source {
                dir: &src_dir,
                names: &["s1.st", "b1.blk"],
            },
            &m,
        )
        .unwrap();
        let dir = root.join(&m.id);
        let mut detail = [0u8; 128];
        verify(&dir, 7, DIGEST_HEX, 5, &mut detail)
            .unwrap()
            .deinit();
        let bd = dir.clone();
        symlink("/etc/hosts", bd.join("0123abcd/b9.blk")).unwrap();
        assert_eq!(
            verify(&dir, 7, DIGEST_HEX, 5, &mut detail).unwrap_err(),
            Error::HandoverCorrupt
        );
        assert_eq!("b9.blk", detail_text(&detail));
        fs::remove_file(bd.join("0123abcd/b9.blk")).unwrap();
        verify(&dir, 7, DIGEST_HEX, 5, &mut detail)
            .unwrap()
            .deinit();
        fs::rename(bd.join(MANIFEST_NAME), bd.join("real.json")).unwrap();
        symlink("real.json", bd.join(MANIFEST_NAME)).unwrap();
        assert_eq!(
            verify(&dir, 7, DIGEST_HEX, 5, &mut detail).unwrap_err(),
            Error::HandoverCorrupt
        );
        assert_eq!(MANIFEST_NAME, detail_text(&detail));
    }

    /// Upstream: `handover_bundle.zig:573  test "a manifest past the size cap
    /// is refused before anything is read"`.
    #[test]
    fn a_manifest_past_the_size_cap_is_refused_before_anything_is_read() {
        if cfg!(windows) {
            return;
        }
        let tmp = TempDir::new("size-cap");
        let base = fixture(&tmp);
        let src_dir = base.join("store/0123abcd");
        let root = base.join("handovers");
        let m = sample("0123abcd");
        write(
            &root,
            Source {
                dir: &src_dir,
                names: &["s1.st"],
            },
            &m,
        )
        .unwrap();
        let mpath = root.join(&m.id).join(MANIFEST_NAME);
        let text = fs::read_to_string(&mpath).unwrap();
        let big = text.replace("\"bytes\":14", "\"bytes\":99999999999999");
        assert_ne!(big, text);
        fs::write(&mpath, big).unwrap();
        let mut detail = [0u8; 128];
        assert_eq!(
            verify(
                &root.join(&m.id),
                7,
                DIGEST_HEX,
                5,
                &mut detail,
            )
            .unwrap_err(),
            Error::HandoverCorrupt
        );
    }

    /// Upstream: `handover_bundle_test.zig:59  test "a symlink as the bundle id
    /// directory is refused"`.
    #[test]
    fn a_symlink_as_the_bundle_id_directory_is_refused() {
        if cfg!(windows) {
            return;
        }
        let tmp = TempDir::new("id-symlink");
        let base = fixture(&tmp);
        let src_dir = base.join("store/0123abcd");
        let root = base.join("handovers");
        let m = sample("0123abcd");
        write(
            &root,
            Source {
                dir: &src_dir,
                names: &["s1.st", "b1.blk"],
            },
            &m,
        )
        .unwrap();
        fs::rename(root.join(&m.id), root.join("real")).unwrap();
        link_dir("real", &root.join(&m.id));
        let mut detail = [0u8; 128];
        let dir = root.join(&m.id);
        assert_eq!(
            verify(&dir, 7, DIGEST_HEX, 5, &mut detail).unwrap_err(),
            Error::HandoverCorrupt
        );
        let real = root.join("real");
        verify(&real, 7, DIGEST_HEX, 5, &mut detail)
            .unwrap()
            .deinit();
        assert_eq!(0, copy::leftovers(&root).unwrap());
    }

    /// Upstream: `handover_bundle_test.zig:87  test "import refuses a bundle
    /// another user could read or write"`.
    #[test]
    fn import_refuses_a_bundle_another_user_could_read_or_write() {
        if cfg!(windows) {
            return;
        }
        let tmp = TempDir::new("other-user");
        let base = fixture(&tmp);
        let src_dir = base.join("store/0123abcd");
        let root = base.join("handovers");
        let m = sample("0123abcd");
        write(
            &root,
            Source {
                dir: &src_dir,
                names: &["s1.st", "b1.blk"],
            },
            &m,
        )
        .unwrap();
        let dir = root.join(&m.id);
        let mut detail = [0u8; 128];
        verify(&dir, 7, DIGEST_HEX, 5, &mut detail)
            .unwrap()
            .deinit();
        let b1 = dir.join("0123abcd/b1.blk");
        fs::set_permissions(&b1, fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(
            verify(&dir, 7, DIGEST_HEX, 5, &mut detail).unwrap_err(),
            Error::HandoverCorrupt
        );
        fs::set_permissions(&b1, fs::Permissions::from_mode(0o600)).unwrap();
        verify(&dir, 7, DIGEST_HEX, 5, &mut detail)
            .unwrap()
            .deinit();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(
            verify(&dir, 7, DIGEST_HEX, 5, &mut detail).unwrap_err(),
            Error::HandoverCorrupt
        );
        assert_eq!(0, copy::leftovers(&root).unwrap());
    }

    /// Upstream: `handover_bundle_test.zig:34  const Hook`.
    fn hook_dir_only(dir: &Path) {
        let Some(parent) = dir.parent() else {
            return;
        };
        let Some(id) = dir.file_name() else {
            return;
        };
        if fs::rename(parent.join(id), parent.join("real")).is_err() {
            return;
        }
        if fs::create_dir(parent.join(id)).is_err() {
            return;
        }
        let _ = fs::write(parent.join(id).join("evil"), "EVIL-DIR");
    }

    fn hook_file_and_dir(dir: &Path) {
        let b1 = dir.join("0123abcd/b1.blk");
        if fs::write(&b1, "EVIL-FILE").is_err() {
            return;
        }
        hook_dir_only(dir);
    }

    /// Upstream: `handover_bundle_test.zig:120  test "a directory swap after
    /// the first open still copies the verified bytes"`.
    #[test]
    fn a_directory_swap_after_the_first_open_still_copies_the_verified_bytes() {
        if cfg!(windows) {
            return;
        }
        let tmp = TempDir::new("dir-swap");
        let base = fixture(&tmp);
        let src_dir = base.join("store/0123abcd");
        let root = base.join("handovers");
        let m = sample("0123abcd");
        write(
            &root,
            Source {
                dir: &src_dir,
                names: &["s1.st", "b1.blk"],
            },
            &m,
        )
        .unwrap();
        let dir = root.join(&m.id);
        let _hook = HookGuard::set(Some(hook_dir_only));
        let mut detail = [0u8; 128];
        {
            let ok = verify(&dir, 7, DIGEST_HEX, 5, &mut detail).unwrap();
            let copied = ok.copy.join("0123abcd/b1.blk");
            let got = fs::read_to_string(copied).unwrap();
            assert_eq!("rows of block one", got);
            let planted = fs::read_to_string(dir.join("evil")).unwrap();
            assert_eq!("EVIL-DIR", planted);
            ok.deinit();
        }
        assert_eq!(0, copy::leftovers(&root).unwrap());
    }

    /// Upstream: `handover_bundle_test.zig:157  test "a file and directory
    /// swap after the first open never loads the swapped bytes"`.
    #[test]
    fn a_file_and_directory_swap_after_the_first_open_never_loads_the_swapped_bytes() {
        if cfg!(windows) {
            return;
        }
        let tmp = TempDir::new("file-dir-swap");
        let base = fixture(&tmp);
        let src_dir = base.join("store/0123abcd");
        let root = base.join("handovers");
        let m = sample("0123abcd");
        write(
            &root,
            Source {
                dir: &src_dir,
                names: &["s1.st", "b1.blk"],
            },
            &m,
        )
        .unwrap();
        let dir = root.join(&m.id);
        let _hook = HookGuard::set(Some(hook_file_and_dir));
        let mut detail = [0u8; 128];
        assert_eq!(
            verify(&dir, 7, DIGEST_HEX, 5, &mut detail).unwrap_err(),
            Error::HandoverCorrupt
        );
        assert_eq!(0, copy::leftovers(&root).unwrap());
    }

    /// Upstream: `handover_bundle_test.zig:181  test "a handovers root that is
    /// a symlink is refused"`.
    #[test]
    fn a_handovers_root_that_is_a_symlink_is_refused() {
        if cfg!(windows) {
            return;
        }
        let tmp = TempDir::new("root-symlink");
        let base = fixture(&tmp);
        let src_dir = base.join("store/0123abcd");
        let root = base.join("handovers");
        let m = sample("0123abcd");
        write(
            &root,
            Source {
                dir: &src_dir,
                names: &["s1.st", "b1.blk"],
            },
            &m,
        )
        .unwrap();
        fs::rename(&root, base.join("handovers.real")).unwrap();
        link_dir("handovers.real", &root);
        let mut detail = [0u8; 128];
        let dir = root.join(&m.id);
        assert_eq!(
            verify(&dir, 7, DIGEST_HEX, 5, &mut detail).unwrap_err(),
            Error::HandoverCorrupt
        );
        let real_root = base.join("handovers.real");
        let real = real_root.join(&m.id);
        verify(&real, 7, DIGEST_HEX, 5, &mut detail)
            .unwrap()
            .deinit();
        assert_eq!(0, copy::leftovers(&real_root).unwrap());
    }

    /// Upstream: `handover_bundle_test.zig:211  test "a world-writable
    /// handovers root is refused"`.
    #[test]
    fn a_world_writable_handovers_root_is_refused() {
        if cfg!(windows) {
            return;
        }
        let tmp = TempDir::new("world-root");
        let base = fixture(&tmp);
        let src_dir = base.join("store/0123abcd");
        let root = base.join("handovers");
        let m = sample("0123abcd");
        write(
            &root,
            Source {
                dir: &src_dir,
                names: &["s1.st", "b1.blk"],
            },
            &m,
        )
        .unwrap();
        let dir = root.join(&m.id);
        let mut detail = [0u8; 128];
        fs::set_permissions(&root, fs::Permissions::from_mode(0o777)).unwrap();
        assert_eq!(
            verify(&dir, 7, DIGEST_HEX, 5, &mut detail).unwrap_err(),
            Error::HandoverCorrupt
        );
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
        verify(&dir, 7, DIGEST_HEX, 5, &mut detail)
            .unwrap()
            .deinit();
        assert_eq!(0, copy::leftovers(&root).unwrap());
    }

    /// Upstream: `handover_bundle_test.zig:237  test "handover sync: a Windows
    /// file opens to write so its flush can succeed; directories and POSIX
    /// stay read-only"`.
    #[test]
    fn handover_sync_windows_file_opens_to_write_and_directories_and_posix_stay_read_only() {
        assert_eq!(
            sync_access(OsTag::Windows, Synced::File),
            SyncAccess::RdWr
        );
        assert_eq!(
            sync_access(OsTag::Windows, Synced::Dir),
            SyncAccess::RdOnly
        );
        for os in [OsTag::Linux, OsTag::MacOs] {
            for kind in [Synced::File, Synced::Dir] {
                assert_eq!(sync_access(os, kind), SyncAccess::RdOnly);
            }
        }
    }

    /// Upstream has no walk; this pins the exact manifest text and that a
    /// bookkeeping file beside listed files is allowed and never copied.
    #[test]
    fn the_manifest_has_the_exact_fields_and_order() {
        if cfg!(windows) {
            return;
        }
        let tmp = TempDir::new("manifest");
        let base = fixture(&tmp);
        let src_dir = base.join("store/0123abcd");
        let root = base.join("handovers");
        let m = sample("0123abcd");
        write(
            &root,
            Source {
                dir: &src_dir,
                names: &["s1.st"],
            },
            &m,
        )
        .unwrap();
        let dir = root.join(&m.id);
        let text = fs::read_to_string(dir.join(MANIFEST_NAME)).unwrap();
        let sum = hex_lower(&Sha256::digest(b"state metadata"));
        let expected = format!(
            concat!(
                "{{\"format\":1,\"id\":\"00112233445566778899aabbccddeeff\",",
                "\"token_sha256\":\"{digest}\",\"identity\":7,\"store\":\"0123abcd\",",
                "\"model\":\"nemotron \\\"test\\\"\",\"tokens\":4096,",
                "\"created_ms\":1,\"expires_ms\":1000,\"files\":[",
                "{{\"name\":\"s1.st\",\"bytes\":14,\"sha256\":\"{sha}\"}}]}}\n"
            ),
            digest = DIGEST_HEX,
            sha = sum,
        );
        assert_eq!(text, expected);

        fs::write(dir.join("0123abcd/used"), "bookkeeping").unwrap();
        let mut detail = [0u8; 128];
        let ok = verify(&dir, 7, DIGEST_HEX, 5, &mut detail).unwrap();
        assert_eq!(1, ok.value.files.len());
        assert_eq!("s1.st", ok.value.files[0].name);
        assert!(!ok.copy.join("0123abcd/used").exists());
        ok.deinit();
    }
}
