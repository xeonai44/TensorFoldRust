//! Checked page and cut files, published atomically; called only by the page
//! tier's I/O worker.
//!
//! Port of `zig/src/core/page_disk_files.zig` (157 lines).

use std::io::{Read, Seek, SeekFrom, Write};

use tensorfold_core::rows_chain::{self, Name};
use tensorfold_core::rows_file::{self, Kind, Trailer};

use crate::learned_disk::Admission;
use crate::{learned_dirs, rows_store};

/// The page file format's magic stored in the trailer's flags.
///
/// Upstream: `page_disk_files.zig:8  pub const magic`.
pub const MAGIC: u32 = 0x5047_4431;

/// The page tier's bounds.
///
/// Upstream: `page_disk_files.zig:9  pub const Limits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub cap: u64,
    pub daily: u64,
    pub floor: u64,
    pub staging: u64,
    pub reads: u64,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            cap: 0,
            daily: 0,
            floor: 0,
            staging: 1 << 30,
            reads: 16 << 30,
        }
    }
}

/// A read failure's class.
///
/// Upstream: `page_disk_files.zig:10  pub const Reason`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    NoPage,
    KeyMismatch,
    Budget,
    Corrupt,
    Io,
}

/// A page read's checked payload and metadata.
///
/// Upstream: `page_disk_files.zig:11  pub const Data`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Data {
    pub bytes: Vec<u8>,
    pub len: usize,
    pub meta: Vec<u8>,
    pub at: u32,
}

impl Data {
    /// Releases the buffers (upstream's `deinit`; the Vecs drop here).
    ///
    /// Upstream: `page_disk_files.zig:17  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.bytes = Vec::new();
        self.meta = Vec::new();
        self.len = 0;
    }
}

/// A page-tier file failure.
///
/// Upstream's `anyerror` names become these variants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    PageDiskPlatform,
    PageDiskDirectory,
    PageDiskLock,
    NoPage,
    PageDiskRead,
    Corrupt,
    KeyMismatch,
    Budget,
    PageDiskBudget,
    Io(String),
}

impl Error {
    pub fn name(&self) -> &str {
        match self {
            Error::PageDiskPlatform => "PageDiskPlatform",
            Error::PageDiskDirectory => "PageDiskDirectory",
            Error::PageDiskLock => "PageDiskLock",
            Error::NoPage => "NoPage",
            Error::PageDiskRead => "PageDiskRead",
            Error::Corrupt => "Corrupt",
            Error::KeyMismatch => "KeyMismatch",
            Error::Budget => "Budget",
            Error::PageDiskBudget => "PageDiskBudget",
            Error::Io(s) => s,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

fn io_err(e: std::io::Error) -> Error {
    Error::Io(e.to_string())
}

/// A harness symlink that only redirects the platform temp root (`/var` to
/// `/private/var` on macOS) stays followed; any other existing symlink
/// component is refused like upstream's `O_NOFOLLOW` openat walk.
fn harness_symlink(cur: &std::path::Path) -> bool {
    let Ok(target) = std::fs::canonicalize(cur) else {
        return false;
    };
    let raw_temp = std::env::temp_dir();
    let Ok(temp) = std::fs::canonicalize(&raw_temp) else {
        return false;
    };
    raw_temp.starts_with(cur) && temp.starts_with(&target)
}

fn existing_ok(cur: &std::path::Path) -> bool {
    match std::fs::symlink_metadata(cur) {
        Ok(m) if m.is_dir() => true,
        Ok(m) if m.file_type().is_symlink() => harness_symlink(cur),
        _ => false,
    }
}

/// Makes every component of `path`, mode 0700, refusing existing symlink
/// components except the platform temp root's harness symlink.
///
/// Upstream: `page_disk_files.zig:24  pub fn mkdir`.
pub fn mkdir(path: &str) -> Result<(), Error> {
    #[cfg(target_os = "windows")]
    {
        let _ = path;
        return Err(Error::PageDiskPlatform);
    }
    #[cfg(unix)]
    {
        let p = std::path::Path::new(path);
        let mut cur = std::path::PathBuf::new();
        for comp in p.components() {
            cur.push(comp.as_os_str());
            if matches!(
                comp,
                std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
                    | std::path::Component::CurDir
            ) {
                continue;
            }
            let mut b = std::fs::DirBuilder::new();
            {
                use std::os::unix::fs::DirBuilderExt;
                b.mode(0o700);
            }
            match b.create(&cur) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if !existing_ok(&cur) {
                        return Err(Error::PageDiskDirectory);
                    }
                }
                Err(_) => return Err(Error::PageDiskDirectory),
            }
        }
        if !path.is_empty() && !existing_ok(p) {
            return Err(Error::PageDiskDirectory);
        }
        Ok(())
    }
}

/// Takes the root's exclusive page-tier lock file.
///
/// Upstream: `page_disk_files.zig:41  pub fn rootLock`.
pub fn root_lock(root: &str) -> Result<i32, Error> {
    let path = format!("{root}/page-tier.lock");
    let c = std::ffi::CString::new(path).map_err(|_| Error::PageDiskLock)?;
    #[cfg(unix)]
    {
        // Safety: `c` is a live NUL-terminated path; the mode is 0600 and
        // O_NOFOLLOW refuses links. The returned fd is closed by unlock.
        let fd = unsafe {
            libc::open(
                c.as_ptr(),
                libc::O_RDWR | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600,
            )
        };
        if fd < 0 {
            return Err(Error::PageDiskLock);
        }
        // Safety: fd is an open file descriptor we own; flock reads only it.
        if unsafe { libc::flock(fd, libc::LOCK_EX) } != 0 {
            // Safety: closing our own descriptor.
            unsafe { libc::close(fd) };
            return Err(Error::PageDiskLock);
        }
        Ok(fd)
    }
    #[cfg(not(unix))]
    {
        let _ = c;
        Err(Error::PageDiskLock)
    }
}

/// Releases the root lock and closes its descriptor.
///
/// Upstream: `page_disk_files.zig:51  pub fn unlock`.
pub fn unlock(fd: i32) {
    #[cfg(unix)]
    {
        // Safety: fd is the descriptor root_lock returned; the calls only act
        // on it and close it once.
        unsafe {
            libc::flock(fd, libc::LOCK_UN);
            libc::close(fd);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = fd;
    }
}

fn hex(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|ch| ch.is_ascii_digit() || (b'a'..=b'f').contains(&ch))
}

fn temporary(name: &str) -> bool {
    if name.len() < 32 + 5 + 1 + 5
        || !hex(&name[..32])
        || !name.ends_with(".part")
    {
        return false;
    }
    let tail = &name[32..name.len() - 5];
    let off: usize = if tail.starts_with(".pblk.") {
        6
    } else if tail.starts_with(".pst.") {
        5
    } else {
        return false;
    };
    tail.len() > off && tail.len() - off <= 16 && hex(&tail[off..])
}

/// Prepares the page root and directory: stale temporary files go.
///
/// Upstream: `page_disk_files.zig:68  pub fn prepare`.
pub fn prepare(root: &str, dir: &str) -> Result<(), Error> {
    mkdir(dir)?;
    let lock = root_lock(root)?;
    let result = (|| -> Result<(), Error> {
        let rd = std::fs::read_dir(root).map_err(|_| Error::PageDiskDirectory)?;
        for ent in rd {
            let ent = ent.map_err(|_| Error::PageDiskDirectory)?;
            let name = ent.file_name();
            let Some(name) = name.to_str() else { continue };
            if name.len() != 16 || !hex(name) {
                continue;
            }
            let meta = std::fs::symlink_metadata(ent.path())
                .map_err(|_| Error::PageDiskDirectory)?;
            if !meta.is_dir() {
                return Err(Error::PageDiskDirectory);
            }
            let sub = std::fs::read_dir(ent.path())
                .map_err(|_| Error::PageDiskDirectory)?;
            for e in sub {
                let e = e.map_err(|_| Error::PageDiskDirectory)?;
                let Ok(ft) = e.file_type() else { continue };
                if !ft.is_file() {
                    continue;
                }
                let n = e.file_name();
                let Some(n) = n.to_str() else { continue };
                if !temporary(n) {
                    continue;
                }
                match std::fs::remove_file(e.path()) {
                    Ok(()) => {}
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                    Err(_) => return Err(Error::PageDiskDirectory),
                }
            }
        }
        Ok(())
    })();
    unlock(lock);
    result
}

/// Reads and checks one page or cut file.
///
/// Upstream: `page_disk_files.zig:100  pub fn read`.
pub fn read(
    dir: &str,
    name: Name,
    kind: Kind,
    page: u32,
    max: u64,
) -> Result<Data, Error> {
    let ext = if kind == Kind::Block { ".pblk" } else { ".pst" };
    let stem = rows_chain::hex(&name);
    let stem = std::str::from_utf8(&stem).map_err(|_| Error::PageDiskRead)?;
    let p = rows_file::path(dir, stem, ext, false);
    match std::fs::symlink_metadata(&p) {
        Ok(m) if m.is_file() => {}
        Ok(_) => return Err(Error::PageDiskRead),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(Error::NoPage);
        }
        Err(_) => return Err(Error::PageDiskRead),
    }
    let o = rows_file::open(&p, kind, None).map_err(|_| Error::Corrupt)?;
    if o.trailer.name != name || o.trailer.block != page || o.trailer.flags != MAGIC {
        return Err(Error::KeyMismatch);
    }
    if o.trailer.payload > max || o.trailer.meta > max - o.trailer.payload {
        return Err(Error::Budget);
    }
    let mut bytes = rows_file::stage(o.trailer.payload);
    let len = o
        .payload(&mut bytes)
        .map_err(|_| Error::Corrupt)?
        .len();
    let meta = o.meta().map_err(|_| Error::Corrupt)?;
    Ok(Data {
        bytes,
        len,
        meta,
        at: o.trailer.at,
    })
}

/// The reason class a file error counts under.
///
/// Upstream: `page_disk_files.zig:118  pub fn reason`.
pub fn reason(err: &Error) -> Reason {
    match err {
        Error::NoPage => Reason::NoPage,
        Error::KeyMismatch => Reason::KeyMismatch,
        Error::Budget => Reason::Budget,
        Error::Corrupt => Reason::Corrupt,
        _ => Reason::Io,
    }
}

fn encode_day(day: u64, bytes: u64) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&day.to_ne_bytes());
    out[8..].copy_from_slice(&bytes.to_ne_bytes());
    out
}

fn decode_day(buf: &[u8; 16]) -> (u64, u64) {
    (
        u64::from_ne_bytes(buf[..8].try_into().expect("8 bytes")),
        u64::from_ne_bytes(buf[8..].try_into().expect("8 bytes")),
    )
}

fn day() -> u64 {
    rows_store::day_now()
}

/// Writes one page or cut file atomically, charging the root's shared daily
/// budget before publication.
///
/// Upstream: `page_disk_files.zig:130  pub fn write`.
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn write(
    root: &str,
    dir: &str,
    limits: Limits,
    name: Name,
    kind: Kind,
    page: u32,
    at: u32,
    payload: &[u8],
    meta: &[u8],
    nonce: u64,
) -> Result<(), Error> {
    #[cfg(target_os = "windows")]
    {
        let _ = (root, dir, limits, name, kind, page, at, payload, meta, nonce);
        return Err(Error::PageDiskPlatform);
    }
    #[cfg(unix)]
    {
        // The root lock also protects the shared daily counter and cap across
        // page-tier processes.
        let fd = root_lock(root)?;
        let result = (|| -> Result<(), Error> {
            if let Ok(old) = read(dir, name, kind, page, payload.len() as u64 + meta.len() as u64)
                && old.len == payload.len()
                && old.at == at
                && &old.bytes[..old.len] == payload
                && old.meta.as_slice() == meta
            {
                return Ok(());
            }
            let total = learned_dirs::total(root).map_err(|_| Error::PageDiskDirectory)?;
            let needed = (payload.len() + meta.len()) as u64
                + std::mem::size_of::<Trailer>() as u64;
            if needed > limits.cap.saturating_sub(total) {
                return Err(Error::Budget);
            }
            let mut admission = Admission::default();
            admission.floor = limits.floor;
            if admission.reserve(dir, needed) != crate::learned_disk::Result_::Ready {
                return Err(Error::Budget);
            }
            let used_path = format!("{root}/written");
            let mut o = std::fs::OpenOptions::new();
            o.read(true).write(true).create(true);
            {
                use std::os::unix::fs::OpenOptionsExt;
                o.mode(0o600).custom_flags(libc::O_NOFOLLOW);
            }
            let mut used_fd = o.open(&used_path).map_err(|_| Error::PageDiskBudget)?;
            let today = day();
            let (mut used_day, mut used_bytes) = (today, 0u64);
            let size = used_fd.metadata().map(|m| m.len()).unwrap_or(0);
            if size != 0 {
                if size != 16 {
                    return Err(Error::Budget);
                }
                let mut buf = [0u8; 16];
                used_fd
                    .seek(SeekFrom::Start(0))
                    .map_err(|_| Error::PageDiskBudget)?;
                used_fd
                    .read_exact(&mut buf)
                    .map_err(|_| Error::PageDiskBudget)?;
                let (prev_day, prev_bytes) = decode_day(&buf);
                if prev_day > today {
                    return Err(Error::Budget);
                }
                if prev_day == today {
                    used_day = prev_day;
                    used_bytes = prev_bytes;
                }
            }
            if needed > limits.daily.saturating_sub(used_bytes) {
                return Err(Error::Budget);
            }
            // Charge before publication: a failed/torn write may consume
            // budget, never grant extra writes.
            used_bytes += needed;
            used_fd
                .seek(SeekFrom::Start(0))
                .map_err(|_| Error::PageDiskBudget)?;
            used_fd
                .write_all(&encode_day(used_day, used_bytes))
                .map_err(|_| Error::PageDiskBudget)?;
            used_fd.sync_all().map_err(|_| Error::PageDiskBudget)?;
            let ext = if kind == Kind::Block { ".pblk" } else { ".pst" };
            let stem = rows_chain::hex(&name);
            let stem = std::str::from_utf8(&stem).map_err(|_| Error::PageDiskDirectory)?;
            let mut w = rows_file::Writer::open_unique(dir, stem, ext, nonce).map_err(io_err)?;
            w.append(payload).map_err(io_err)?;
            let trailer = Trailer {
                kind: kind.code(),
                flags: MAGIC,
                name,
                block: page,
                at,
                ..Trailer::default()
            };
            if let Err(e) = w.finish(trailer, &[meta], true) {
                w.abort();
                return Err(io_err(e));
            }
            Ok(())
        })();
        unlock(fd);
        result
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    /// The port-added walk writes and reads a checked page file, ignores an
    /// identical rewrite, and prepares away a stale temporary file.
    #[test]
    fn a_page_round_trips_and_prepare_removes_stale_parts() {
        let root = std::env::temp_dir().join(format!("tf-page-files-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("0123456789abcdef");
        let root_s = root.to_str().unwrap();
        let dir_s = dir.to_str().unwrap();
        prepare(root_s, dir_s).unwrap();
        assert!(root.join("page-tier.lock").exists());
        let limits = Limits {
            cap: 1 << 20,
            daily: 1 << 20,
            floor: 0,
            ..Limits::default()
        };
        let name = [5u8; 32];
        write(
            root_s,
            dir_s,
            limits,
            name,
            Kind::Block,
            4,
            0,
            &[1, 2, 3],
            &[9, 9],
            1,
        )
        .unwrap();
        let got = read(dir_s, name, Kind::Block, 4, 1 << 20).unwrap();
        assert_eq!(got.len, 3);
        assert_eq!(&got.bytes[..got.len], &[1, 2, 3]);
        assert_eq!(got.meta, vec![9, 9]);
        // an identical rewrite keeps the one file and budget
        write(
            root_s,
            dir_s,
            limits,
            name,
            Kind::Block,
            4,
            0,
            &[1, 2, 3],
            &[9, 9],
            2,
        )
        .unwrap();
        // a wrong key is refused
        assert_eq!(
            read(dir_s, [6u8; 32], Kind::Block, 4, 1 << 20).err().unwrap(),
            Error::NoPage
        );
        let mut wrong = name;
        wrong[0] = 9;
        assert_eq!(
            read(dir_s, wrong, Kind::Block, 4, 1 << 20).err().unwrap(),
            Error::NoPage
        );
        // a stale temporary goes at prepare
        let tmp = dir.join(format!("{}.pblk.1.part", std::str::from_utf8(&rows_chain::hex(&name)).unwrap()));
        std::fs::write(&tmp, b"x").unwrap();
        prepare(root_s, dir_s).unwrap();
        assert!(!tmp.exists());
        assert!(dir.join(format!("{}.pblk", std::str::from_utf8(&rows_chain::hex(&name)).unwrap())).exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
