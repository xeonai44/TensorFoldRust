//! Best-effort release of a copied shard's file-cache pages when its read-only
//! descriptor is about to close.
//!
//! Port of `zig/src/core/checkpoint_file_cache.zig` (72 lines). Upstream's
//! `anytype` descriptor (a C fd or a Zig `File` handle) is the raw C fd here;
//! callers pass `std::os::fd::AsRawFd::as_raw_fd()`. Only macOS reads it;
//! elsewhere `release` is a no-op, matching upstream's platform gate.

/// Only after all readers joined and any deferred copies finished; this never
/// touches the copied Metal buffers.
///
/// Upstream: `checkpoint_file_cache.zig:7  pub fn release`.
pub fn release(fd: i32) {
    #[cfg(target_os = "macos")]
    {
        release_macos(fd);
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = fd;
    }
}

#[cfg(target_os = "macos")]
fn release_macos(fd: i32) {
    // SAFETY: `lseek` reads only the descriptor's offset; an invalid descriptor
    // returns -1 and no memory is touched.
    let end = unsafe { libc::lseek(fd, 0, libc::SEEK_END) };
    if end <= 0 {
        return;
    }
    let Ok(len) = usize::try_from(end) else {
        return;
    };
    // SAFETY: a read-only shared mapping of `fd`'s first `len` bytes; the
    // descriptor stays open for the call and the mapping is unmapped below.
    let map = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_SHARED,
            fd,
            0,
        )
    };
    if map == libc::MAP_FAILED {
        return;
    }
    // std.posix.msync treats EBUSY as unreachable; a cache hint must also
    // tolerate locked pages and I/O errors.
    // SAFETY: `map` is the live mapping of `len` bytes made above; `msync`
    // only reads it and its return value is ignored.
    let _ = unsafe { libc::msync(map, len, libc::MS_SYNC | libc::MS_INVALIDATE) };
    // SAFETY: `map` is the mapping made above, unmapped once.
    let _ = unsafe { libc::munmap(map, len) };
}

#[cfg(test)]
mod tests {
    /// Upstream: `checkpoint_file_cache.zig:32  test "copied shard pages leave
    /// the file cache without changing the copy or stored bytes"`.
    #[test]
    fn copied_shard_pages_leave_the_file_cache_without_changing_the_copy_or_stored_bytes() {
        #[cfg(not(target_os = "macos"))]
        {
            return;
        }
        #[cfg(target_os = "macos")]
        {
            macos::copied_shard_pages_leave_the_file_cache();
        }
    }

    /// Upstream: `checkpoint_file_cache.zig:63  test "empty shards need no
    /// mapping to release their cache"`.
    #[test]
    fn empty_shards_need_no_mapping_to_release_their_cache() {
        #[cfg(not(target_os = "macos"))]
        {
            return;
        }
        #[cfg(target_os = "macos")]
        {
            macos::empty_shards_need_no_mapping();
        }
    }

    #[cfg(target_os = "macos")]
    mod macos {
        use super::super::release;
        use std::fs::File;
        use std::io::{Read, Write};
        use std::os::fd::AsRawFd;
        use std::path::{Path, PathBuf};
        use std::sync::atomic::{AtomicU64, Ordering};

        /// A unique temp path removed when the test ends, pass or fail.
        struct TempFile {
            path: PathBuf,
        }

        impl TempFile {
            fn new(tag: &str) -> TempFile {
                static NEXT: AtomicU64 = AtomicU64::new(0);
                let path = std::env::temp_dir().join(format!(
                    "tf-checkpoint-file-cache-{tag}-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
                let _ = std::fs::remove_file(&path);
                TempFile { path }
            }

            fn path(&self) -> &Path {
                &self.path
            }
        }

        impl Drop for TempFile {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.path);
            }
        }

        /// Resident file-cache pages of `fd`'s first `len` bytes, read through a
        /// PROT_NONE shared mapping so the check faults no pages itself.
        /// Upstream: `cached` (`checkpoint_file_cache.zig:21`).
        fn cached(fd: i32, len: usize) -> usize {
            // SAFETY: `sysconf` reads the process page size; no pointers.
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            assert!(page > 0);
            let pages = len.div_ceil(page as usize);
            // SAFETY: a PROT_NONE shared mapping of the descriptor's `len`
            // bytes, unmapped below; it faults no file page in.
            let map = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_NONE,
                    libc::MAP_SHARED,
                    fd,
                    0,
                )
            };
            assert_ne!(map, libc::MAP_FAILED);
            let mut vec = vec![0u8; pages];
            // SAFETY: `map` is a live mapping of `len` bytes and `vec` holds one
            // byte per page; `mincore` writes exactly that vector.
            let rc = unsafe { libc::mincore(map, len, vec.as_mut_ptr().cast()) };
            // SAFETY: `map` is the mapping made above, unmapped once.
            let _ = unsafe { libc::munmap(map, len) };
            assert_eq!(rc, 0);
            vec.iter().map(|v| (v & 1) as usize).sum()
        }

        pub(super) fn copied_shard_pages_leave_the_file_cache() {
            let tmp = TempFile::new("copied");
            let len = (4 << 20) + 17;
            let mut data = vec![0u8; len];
            for (i, v) in data.iter_mut().enumerate() {
                *v = (i.wrapping_mul(1772).wrapping_add(1039)) as u8;
            }
            let mut writer = File::create(tmp.path()).expect("create shard");
            writer.write_all(&data).expect("write shard");
            writer.sync_all().expect("fsync shard");
            drop(writer);

            let mut file = File::open(tmp.path()).expect("open shard");
            let fd = file.as_raw_fd();
            file.sync_all().expect("fsync read-only shard");
            let mut copy = vec![0u8; len];
            file.read_exact(&mut copy).expect("read shard into copy");
            assert!(cached(fd, len) > 0);
            release(fd);
            assert_eq!(0, cached(fd, len));
            assert_eq!(data, copy);
            let stored = std::fs::read(tmp.path()).expect("read stored shard");
            assert_eq!(data, stored);
            // Failure of a hint cannot become a checkpoint-open failure.
            release(-1);
        }

        pub(super) fn empty_shards_need_no_mapping() {
            let tmp = TempFile::new("empty");
            let file = File::create(tmp.path()).expect("create empty shard");
            release(file.as_raw_fd());
            assert_eq!(0, file.metadata().expect("empty shard metadata").len());
        }
    }
}
