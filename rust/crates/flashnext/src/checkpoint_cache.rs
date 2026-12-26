//! Drop fully copied sources after construction, preserving descriptors
//! borrowed by runtime SSD readers.
//!
//! Port of `zig/src/families/flashnext/checkpoint_cache.zig` (61 lines): the
//! `finish` release filter and its macOS file-cache test.

use tensorfold_core::checkpoint_file_cache;

/// A descriptor a runtime SSD reader still borrows (upstream's fsr `File.fd`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Live {
    pub fd: i32,
}

/// Release the page cache of every copied descriptor not in `runtime`.
///
/// Upstream: `checkpoint_cache.zig:8  pub fn finish`.
pub fn finish(fds: &[i32], runtime: &[Live]) {
    'copied: for &fd in fds {
        for file in runtime {
            if file.fd == fd {
                continue 'copied;
            }
        }
        checkpoint_file_cache::release(fd);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Resident file-cache pages of `fd`'s first `len` bytes.
    #[cfg(target_os = "macos")]
    fn cached(fd: i32, len: usize) -> usize {
        // SAFETY: `sysconf` reads the process page size; no pointers.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        assert!(page > 0);
        let pages = len.div_ceil(page as usize);
        // SAFETY: a PROT_NONE shared mapping of the descriptor's `len` bytes,
        // unmapped below; it faults no page in.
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

    /// Mirrors checkpoint_cache.zig:29.
    #[cfg(target_os = "macos")]
    #[test]
    fn flash_next_copied_cache_drops_runtime_ssd_cache_stays_both_descriptors_and_bytes_survive() {
        use std::io::Write;
        use std::os::fd::AsRawFd;

        let len = (4 << 20) + 17;
        let mut data = vec![0u8; len];
        for (i, v) in data.iter_mut().enumerate() {
            *v = (i.wrapping_mul(1868).wrapping_add(1039) & 0xff) as u8;
        }
        let base = std::env::temp_dir().join(format!(
            "tf-flashnext-checkpoint-cache-{}",
            std::process::id()
        ));
        let copy_path = base.with_extension("copy");
        let runtime_path = base.with_extension("runtime");
        for path in [&copy_path, &runtime_path] {
            let mut w = std::fs::File::create(path).expect("create shard");
            w.write_all(&data).expect("write shard");
            w.sync_all().expect("fsync shard");
        }
        let copy = std::fs::File::open(&copy_path).expect("open copy");
        let runtime = std::fs::File::open(&runtime_path).expect("open runtime");
        let fd_copy = copy.as_raw_fd();
        let fd_runtime = runtime.as_raw_fd();
        let fds = [fd_copy, fd_runtime];
        let mut got = vec![0u8; len];
        for &fd in &fds {
            // read through the descriptor to make the file-cache pages resident
            // SAFETY: `fd` is one of the two open descriptors and `got` owns
            // `len` writable bytes; `pread` only writes into it.
            let n = unsafe { libc::pread(fd, got.as_mut_ptr().cast(), len, 0) };
            assert_eq!(len as isize, n);
            assert!(cached(fd, len) > 0);
        }
        let live = [Live { fd: fd_runtime }];
        finish(&fds, &live);
        assert_eq!(0, cached(fd_copy, len));
        assert!(cached(fd_runtime, len) > 0);
        let mut got_copy = vec![0u8; len];
        for &fd in &fds {
            // SAFETY: same as above, reading into a fresh owned buffer.
            let n = unsafe { libc::pread(fd, got_copy.as_mut_ptr().cast(), len, 0) };
            assert_eq!(len as isize, n);
            assert_eq!(data, got_copy);
        }
        assert_eq!(data, std::fs::read(&copy_path).expect("read stored copy"));
        assert_eq!(
            data,
            std::fs::read(&runtime_path).expect("read stored runtime")
        );
        // Omitting the live descriptor would evict its cache too: the
        // exemption has a real positive control.
        finish(&fds, &[]);
        assert_eq!(0, cached(fd_runtime, len));
        drop(copy);
        drop(runtime);
        let _ = std::fs::remove_file(&copy_path);
        let _ = std::fs::remove_file(&runtime_path);
    }

    /// Mirrors checkpoint_cache.zig:29 on non-macOS (upstream's SkipZigTest):
    /// the release call is a no-op and the filter still runs.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn flash_next_copied_cache_drops_runtime_ssd_cache_stays_both_descriptors_and_bytes_survive() {
        finish(&[1, 2], &[Live { fd: 2 }]);
    }
}
