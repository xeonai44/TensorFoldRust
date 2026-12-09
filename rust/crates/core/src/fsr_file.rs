//! Phase-one Metal cold storage: no mapped payload and mandatory macOS
//! cache-bypass setup.
//!
//! Port of `zig/src/core/fsr/file.zig` (102 lines). The descriptor is a real
//! file's; reads are `pread` (the offset is never the descriptor's), and the
//! cache bypass is `F_NOCACHE`, refused when the kernel will not set it.

use crate::fsr_reader::{FsrReader, ReadError};
use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// The file's refusals: the read contract's and the descriptor's own
/// (upstream's inferred set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileError {
    Reader(ReadError),
    FsrNeedsMacOS,
    OpenFailed,
    StatFailed,
    ReadFailed,
    CacheBypassFailed,
}

impl std::fmt::Display for FileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FileError::Reader(e) => e.fmt(f),
            FileError::FsrNeedsMacOS => f.write_str("FsrNeedsMacOS"),
            FileError::OpenFailed => f.write_str("OpenFailed"),
            FileError::StatFailed => f.write_str("StatFailed"),
            FileError::ReadFailed => f.write_str("ReadFailed"),
            FileError::CacheBypassFailed => f.write_str("CacheBypassFailed"),
        }
    }
}

impl std::error::Error for FileError {}

impl From<ReadError> for FileError {
    fn from(e: ReadError) -> Self {
        FileError::Reader(e)
    }
}

/// An uncached read-only file (file.zig:5 File). Closing is the drop; the
/// checkpoint owner drops borrowed descriptors only after every arena reader
/// has joined.
#[derive(Debug)]
pub struct File {
    fd: libc::c_int,
    size: u64,
}

impl File {
    /// Open a file uncached (file.zig:9 open);
    ///
    /// # Errors
    /// [`FileError::OpenFailed`] for an unopenable or NUL-bearing path;
    /// [`FileError::CacheBypassFailed`] when the kernel refuses the bypass;
    /// [`FileError::StatFailed`] when its size cannot be read.
    pub fn open(path: &Path) -> Result<File, FileError> {
        let path = CString::new(path.as_os_str().as_bytes()).map_err(|_| FileError::OpenFailed)?;
        // SAFETY: `path` is a live NUL-terminated string; the descriptor is
        // checked below and closed on a later failure.
        let fd = unsafe { libc::open(path.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(FileError::OpenFailed);
        }
        match File::borrow(fd) {
            Ok(file) => Ok(file),
            Err(err) => {
                // SAFETY: just opened, and no File owns it yet (errdefer).
                unsafe { libc::close(fd) };
                Err(err)
            }
        }
    }

    /// Take an already-open descriptor, set the bypass and record its size
    /// (file.zig:18 borrow).
    ///
    /// # Errors
    /// [`FileError::CacheBypassFailed`] or [`FileError::StatFailed`].
    pub fn borrow(fd: libc::c_int) -> Result<File, FileError> {
        bypass(fd)?;
        Ok(File {
            fd,
            size: measure(fd)?,
        })
    }

    /// The descriptor, for a queue that submits asynchronous reads on it.
    pub(crate) fn descriptor(&self) -> libc::c_int {
        self.fd
    }
}

impl Drop for File {
    fn drop(&mut self) {
        // SAFETY: `fd` is this File's own open descriptor and is closed once.
        unsafe { libc::close(self.fd) };
    }
}

/// The descriptor's current end offset (file.zig:28 sizeOf).
fn measure(fd: libc::c_int) -> Result<u64, FileError> {
    // SAFETY: the fd is open; lseek only reads the end offset.
    let size = unsafe { libc::lseek(fd, 0, libc::SEEK_END) };
    if size < 0 {
        return Err(FileError::StatFailed);
    }
    Ok(size as u64)
}

/// Refuse if the kernel cannot enable bypass (file.zig:53 bypass). Readahead
/// hints are not a cache-bypass substitute.
///
/// # Errors
/// [`FileError::CacheBypassFailed`].
pub fn bypass(fd: libc::c_int) -> Result<(), FileError> {
    // SAFETY: the fd is open; fcntl only sets the descriptor's flag.
    require_cache_bypass(fd, |fd, command, value| unsafe {
        libc::fcntl(fd, command, value)
    })
}

/// The bypass' one syscall, injected so its exact command can be pinned
/// (file.zig:58 requireCacheBypass over upstream's comptime `C`).
///
/// # Errors
/// [`FileError::CacheBypassFailed`] when `fcntl` reports a failure.
pub fn require_cache_bypass<F>(fd: libc::c_int, fcntl: F) -> Result<(), FileError>
where
    F: FnOnce(libc::c_int, libc::c_int, libc::c_int) -> libc::c_int,
{
    if fcntl(fd, libc::F_NOCACHE, 1) < 0 {
        return Err(FileError::CacheBypassFailed);
    }
    Ok(())
}

impl FsrReader for File {
    type Error = FileError;

    /// Only one file exists here; the size is checked against the open's
    /// (file.zig:34 fileSize).
    fn file_size(&mut self, which: usize) -> Result<u64, FileError> {
        if which != 0 {
            return Err(ReadError::NoFile.into());
        }
        let actual = measure(self.fd)?;
        if actual != self.size {
            return Err(ReadError::CheckpointChanged.into());
        }
        Ok(actual)
    }

    /// Positional reads, retrying `EINTR` (file.zig:41 readAt).
    fn read_at(&mut self, which: usize, out: &mut [u8], offset: u64) -> Result<usize, FileError> {
        if which != 0 {
            return Err(ReadError::NoFile.into());
        }
        if offset > i64::MAX as u64 {
            return Err(ReadError::InvalidTensorSpan.into());
        }
        loop {
            // SAFETY: `out` is live and writable for its length; pread does
            // not touch the descriptor's offset.
            let n = unsafe {
                libc::pread(
                    self.fd,
                    out.as_mut_ptr().cast(),
                    out.len(),
                    offset as libc::off_t,
                )
            };
            if n >= 0 {
                return Ok(n as usize);
            }
            if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                return Err(FileError::ReadFailed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fsr_reader::{self as reader, Span};
    use std::cell::Cell;

    /// Upstream's fake C (file.zig:62): the exact command, the failure switch.
    #[test]
    fn the_cache_bypass_is_mandatory_with_the_exact_nocache_command() {
        let failed = Cell::new(false);
        let calls = Cell::new(0);
        let fake = |fd: libc::c_int, command: libc::c_int, value: libc::c_int| {
            assert_eq!((fd, command, value), (7, libc::F_NOCACHE, 1));
            calls.set(calls.get() + 1);
            if failed.get() { -1 } else { 0 }
        };
        require_cache_bypass(7, fake).unwrap();
        failed.set(true);
        assert_eq!(
            require_cache_bypass(7, fake),
            Err(FileError::CacheBypassFailed)
        );
        assert_eq!(calls.get(), 2);
    }

    fn temp_path(name: &str) -> std::path::PathBuf {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        std::env::temp_dir().join(format!(
            "tensorfold-fsr-file-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ))
    }

    /// Upstream's real uncached fixture (file.zig:83).
    #[test]
    fn a_real_uncached_file_reads_exact_bytes_and_refuses_a_file_truncated_after_open() {
        let path = temp_path("weights");
        std::fs::write(&path, "stored-components").unwrap();
        let mut file = File::open(&path).unwrap();
        let mut bytes = [0u8; 6];
        reader::read(
            &mut file,
            Span {
                file: 0,
                offset: 7,
                length: bytes.len(),
            },
            &mut bytes,
        )
        .unwrap();
        assert_eq!(&bytes, b"compon");
        std::fs::write(&path, "short").unwrap();
        assert_eq!(
            reader::read(
                &mut file,
                Span {
                    file: 0,
                    offset: 0,
                    length: bytes.len()
                },
                &mut bytes,
            ),
            Err(FileError::Reader(ReadError::CheckpointChanged))
        );
        drop(file);
        std::fs::remove_file(&path).unwrap();
    }
}
