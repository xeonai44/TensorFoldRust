//! Checkpoint reads that keep out of the page cache and wait for free
//! memory: a load never outruns the kernel's reclaim.
//!
//! Port of `zig/src/core/paced_read.zig` (62 lines) — macOS-only, like the
//! Metal loads it serves.

/// Offsets, lengths and buffers of uncached reads align to the VM page
/// (F_NOCACHE only skips the cache for aligned reads).
///
/// Upstream: `paced_read.zig:5  alignment`.
pub const ALIGNMENT: usize = 16384;

/// Bytes as the paced reads count them: free pages, and pages the kernel
/// drops unwritten (file cache, purgeable).
///
/// Upstream: `paced_read.zig:20  pub const Memory`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub free: u64,
    pub reclaimable: u64,
}

impl Memory {
    /// Room for the next read: with the page cache full, free pages sit near
    /// the kernel's target, far under the floor.
    ///
    /// Upstream: `paced_read.zig:25  pub fn room`.
    pub fn room(&self) -> u64 {
        self.free.saturating_add(self.reclaimable)
    }
}

/// A counter of 4 or 8 bytes (macOS 27 keeps `vm.page_purgeable_count` in 8,
/// the page counts in 4).
///
/// Upstream: `paced_read.zig:60  fn sysctl`.
fn sysctl_value(name: &str) -> Option<u64> {
    let c = std::ffi::CString::new(name).ok()?;
    let mut v: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // Safety: sysctlbyname writes at most `len` bytes into `v`.
    let ok = unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            &mut v as *mut u64 as *mut libc::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if ok != 0 {
        return None;
    }
    match len {
        8 => Some(v),
        4 => Some(u64::from(v as u32)),
        _ => None,
    }
}

fn page_bytes() -> u64 {
    sysctl_value("hw.pagesize").unwrap_or(ALIGNMENT as u64)
}

/// This Mac's counters now; None where they can't be read (the reads then go
/// on unpaced).
///
/// Upstream: `paced_read.zig:47  pub fn memory`.
pub fn memory() -> Option<Memory> {
    let page = page_bytes();
    let free = sysctl_value("vm.page_free_count")?;
    let file = sysctl_value("vm.page_pageable_external_count")?;
    let purgeable = sysctl_value("vm.page_purgeable_count").unwrap_or(0);
    Some(Memory {
        free: free.saturating_mul(page),
        reclaimable: file.saturating_add(purgeable).saturating_mul(page),
    })
}

/// A reading thread's aligned staging buffer.
///
/// Upstream: `paced_read.zig:8  Stage` — an aligned slice. The port wraps
/// the allocation (a `Vec` plus the aligned offset into it), so the drop is
/// the Vec's own.
pub struct Stage {
    buf: Vec<u8>,
    at: usize,
    len: usize,
}

impl Stage {
    /// The aligned bytes (a multiple of `ALIGNMENT`).
    pub fn as_slice(&self) -> &[u8] {
        &self.buf[self.at..self.at + self.len]
    }

    /// The aligned bytes, mutable for the preads.
    pub fn as_mut_ptr(&self) -> *mut u8 {
        // SAFETY: the slice's own bytes, aligned and owned.
        unsafe { self.buf.as_ptr().add(self.at) as *mut u8 }
    }
}

/// A thread's staging buffer of `bytes` (a multiple of `ALIGNMENT`).
///
/// Upstream: `paced_read.zig:11  stage`.
pub fn stage(bytes: usize) -> std::io::Result<Stage> {
    if bytes == 0 || bytes % ALIGNMENT != 0 {
        return Err(std::io::Error::other("the stage's bytes must page-align"));
    }
    let buf = vec![0u8; bytes + ALIGNMENT];
    let base = buf.as_ptr() as usize;
    // the slack block keeps the `bytes` after it aligned, and `bytes` being
    // a multiple of the page keeps the far end aligned too
    let at = base.next_multiple_of(ALIGNMENT) - base;
    Ok(Stage { buf, at, len: bytes })
}

fn sysctl_u64(name: &str) -> u64 {
    let mut v: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // Safety: sysctlbyname writes into `v` only when `len` matches.
    let ok = unsafe {
        libc::sysctlbyname(
            std::ffi::CString::new(name).unwrap().as_ptr(),
            &mut v as *mut u64 as *mut libc::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if ok != 0 {
        0
    } else {
        v
    }
}

/// Free memory the system keeps before a read goes ahead: 3% of RAM, at
/// least 8 GB.
///
/// Upstream: `paced_read.zig:15  floor`.
fn floor() -> u64 {
    let mem = sysctl_u64("hw.memsize");
    std::cmp::max(8 << 30, mem / 100 * 3)
}

/// Upstream: `paced_read.zig:23  freeBytes` — `vm.page_free_count` times the
/// page size; unknown is unbounded (nothing waits).
fn free_bytes() -> u64 {
    let mut pages: u32 = 0;
    let mut len = std::mem::size_of::<u32>();
    // Safety: as sysctl_u64.
    let ok = unsafe {
        libc::sysctlbyname(
            c"vm.page_free_count".as_ptr(),
            &mut pages as *mut u32 as *mut libc::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if ok != 0 {
        return u64::MAX;
    }
    let size = sysctl_u64("hw.pagesize");
    pages as u64 * (if size == 0 { ALIGNMENT as u64 } else { size })
}

/// The wait's limit — upstream's constant 10,000 ms, overridable for the
/// port's tests (the floor is `max(8 GB, 3% of RAM)`, a real-load safety
/// for the big-RAM serving Macs; a small dev Mac's free pages sit under it
/// always, so the encode-path smoke shortens the wait through this seam —
/// the reads still pace through the same stages and F_NOCACHE).
static WAIT_LIMIT_MS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(10_000);

#[doc(hidden)]
pub fn set_wait_limit_ms(ms: u32) {
    WAIT_LIMIT_MS.store(ms, std::sync::atomic::Ordering::Relaxed);
}

/// Wait (up to `limit_ms`) while free memory is under the floor, so the
/// kernel reclaims before the next read commits pages.
///
/// Upstream: `paced_read.zig:34  waitForRoom`.
fn wait_for_room(limit_ms: u32) {
    let want = floor();
    let limit_ms = limit_ms.min(WAIT_LIMIT_MS.load(std::sync::atomic::Ordering::Relaxed));
    let mut waited: u32 = 0;
    while waited < limit_ms && free_bytes() < want {
        // Safety: nanosleep with a valid timespec.
        unsafe {
            let ts = libc::timespec { tv_sec: 0, tv_nsec: 2 * 1_000_000 };
            libc::nanosleep(&ts, std::ptr::null_mut());
        }
        waited += 2;
    }
}

/// `dest.len` bytes at `at` of `fd` (opened with F_NOCACHE) through
/// page-aligned reads into `buf`, pausing for free memory.
///
/// Upstream: `paced_read.zig:44  read`. The stage is the port's aligned
/// `Stage`; `dest` may sit anywhere (its bytes land through the aligned
/// buffer).
pub fn read(fd: i32, dest: &mut [u8], at: u64, stage: &Stage) -> Result<(), std::io::Error> {
    let buf = stage.as_slice();
    let mut done: usize = 0;
    while done < dest.len() {
        wait_for_room(10_000);
        let pos = at + done as u64;
        let lo = pos - (pos % ALIGNMENT as u64);
        let skip: usize = (pos - lo) as usize;
        let want = std::cmp::min(dest.len() - done, buf.len() - skip);
        let span = (skip + want).next_multiple_of(ALIGNMENT);
        let mut got: usize = 0;
        while got < skip + want {
            // a read past the file's end comes back short once the bytes
            // asked for are in
            // Safety: the stage's span-got bytes are in bounds and free.
            let n = unsafe { libc::pread(fd, stage.as_mut_ptr().add(got) as *mut libc::c_void, span - got, (lo + got as u64) as i64) };
            if n <= 0 {
                return Err(std::io::Error::other("short read"));
            }
            got += n as usize;
        }
        dest[done..done + want].copy_from_slice(&buf[skip..skip + want]);
        done += want;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port's own live gate: a paced read returns the file's bytes (the
    /// wait never trips on an idle machine).
    #[test]
    fn a_paced_read_returns_the_bytes() {
        let dir = std::env::temp_dir().join(format!("paced-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("shard.bin");
        let want: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&file, &want).unwrap();
        // the read's span rounds to a page past the end, exactly like a
        // shard's last tensor: the wanted bytes are in before the span ends
        let fd = unsafe {
            libc::open(
                std::ffi::CString::new(file.as_os_str().as_encoded_bytes()).unwrap().as_ptr(),
                libc::O_RDONLY,
            )
        };
        assert!(fd >= 0);
        unsafe {
            libc::fcntl(fd, 48, 1); // F_NOCACHE
        }
        let stage = stage(1 << 20).unwrap();
        let mut got = vec![0u8; want.len() - 7];
        read(fd, &mut got, 7, &stage).unwrap();
        assert_eq!(want[7..], got[..]);
        unsafe {
            libc::close(fd);
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
