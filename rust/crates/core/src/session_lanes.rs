//! The NVMe tier's lane threads, which hash and write (or read and check)
//! 4 KiB chunks, and their staging buffers.
//!
//! Port of `zig/src/sessions/lanes.zig` (386 lines): this is the staging pool
//! and positional I/O half; the lane threads and their queue follow.

use std::os::fd::RawFd;
use std::sync::{Condvar, Mutex};

/// The chunk unit every staging buffer and file offset rounds to.
///
/// Upstream: `lanes.zig:8  pub const block`.
pub const BLOCK: usize = 4096;

/// `n` rounded up to a whole block.
///
/// Upstream: `lanes.zig:10  pub fn up`.
#[must_use]
pub fn up(n: u64) -> u64 {
    n.div_ceil(BLOCK as u64) * BLOCK as u64
}

/// Why a staging pool was not made or a buffer not taken.
///
/// Upstream: `error.BadStaging` (and the allocator's failure, which Rust has no
/// value for).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StagingError {
    BadStaging,
}

impl std::fmt::Display for StagingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadStaging")
    }
}

impl std::error::Error for StagingError {}

/// Bounded, aligned staging buffers (allocated once; [`Staging::release`] gives
/// the memory back while idle).
///
/// Upstream: `lanes.zig:15  pub const Staging`. The mutex and its condition
/// guard the free list; a handed-out index owns its buffer's bytes until
/// [`Staging::put`] (the accessor's contract).
pub struct Staging {
    size: usize,
    count: u32,
    inner: Mutex<Inner>,
    cond: Condvar,
}

struct Inner {
    /// Each mapped buffer: `size + BLOCK` bytes with its aligned slice at
    /// `offs[i]` (empty until first use).
    bufs: Vec<Vec<u8>>,
    offs: Vec<usize>,
    free: Vec<u32>,
}

impl Staging {
    /// A pool of `count` buffers of `size` bytes.
    ///
    /// Upstream: `lanes.zig:26  pub fn init`.
    ///
    /// # Errors
    /// [`StagingError::BadStaging`] for no buffers or a size off the block.
    pub fn init(count: u32, size: usize) -> Result<Staging, StagingError> {
        if count == 0 || size % BLOCK != 0 {
            return Err(StagingError::BadStaging);
        }
        Ok(Staging {
            size,
            count,
            inner: Mutex::new(Inner {
                bufs: vec![Vec::new(); count as usize],
                offs: vec![0; count as usize],
                free: (0..count).collect(),
            }),
            cond: Condvar::new(),
        })
    }

    /// A free buffer's index, waiting for one; its memory is mapped on first
    /// use.
    ///
    /// Upstream: `lanes.zig:47  pub fn get`.
    pub fn get(&self) -> u32 {
        let mut inner = self.inner.lock().expect("staging lock");
        while inner.free.is_empty() {
            inner = self.cond.wait(inner).expect("staging lock");
        }
        let i = inner.free.pop().expect("a free buffer");
        if inner.bufs[i as usize].is_empty() {
            let mem = vec![0u8; self.size + BLOCK];
            let off = mem.as_ptr().align_offset(BLOCK);
            inner.offs[i as usize] = off;
            inner.bufs[i as usize] = mem;
        }
        i
    }

    /// Gives buffer `i` back.
    ///
    /// Upstream: `lanes.zig:57  pub fn put`.
    pub fn put(&self, i: u32) {
        let mut inner = self.inner.lock().expect("staging lock");
        inner.free.push(i);
        self.cond.notify_one();
    }

    /// The bytes of staging buffer `i`, block-aligned.
    ///
    /// Upstream: `lanes.zig:65  pub fn buf`.
    #[expect(
        clippy::mut_from_ref,
        reason = "buffer i is owned by the caller from get() to put(): the exclusive slice is the ownership contract, not a shared mutation"
    )]
    pub fn buf(&self, i: u32) -> &mut [u8] {
        let inner = self.inner.lock().expect("staging lock");
        let off = inner.offs[i as usize];
        let ptr = inner.bufs[i as usize].as_ptr() as *mut u8;
        drop(inner);
        // SAFETY: index i was handed out by get() and is not handed out again
        // until put(), so no other reference to its bytes exists; the Vec is
        // never reallocated after its first mapping, and off + size is inside it.
        unsafe { std::slice::from_raw_parts_mut(ptr.add(off), self.size) }
    }

    /// Unmaps every buffer (all must be free): the memory goes back between
    /// operations.
    ///
    /// Upstream: `lanes.zig:70  pub fn release`.
    pub fn release(&self) {
        let mut inner = self.inner.lock().expect("staging lock");
        assert_eq!(inner.free.len(), self.count as usize, "every buffer is free");
        for i in 0..inner.bufs.len() {
            inner.bufs[i] = Vec::new();
            inner.offs[i] = 0;
        }
    }

    /// The pool's whole size.
    ///
    /// Upstream: `lanes.zig:78  pub fn bytes`.
    pub fn bytes(&self) -> u64 {
        u64::from(self.count) * self.size as u64
    }
}

/// Why a positional read or write failed.
///
/// Upstream: `pwriteAll`/`preadAll`'s error names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IoError {
    NoSpaceLeft,
    WriteFailed,
    ReadFailed,
    ShortRead,
}

impl std::fmt::Display for IoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            IoError::NoSpaceLeft => "NoSpaceLeft",
            IoError::WriteFailed => "WriteFailed",
            IoError::ReadFailed => "ReadFailed",
            IoError::ShortRead => "ShortRead",
        })
    }
}

impl std::error::Error for IoError {}

/// Every byte of `data` at `off`.
///
/// Upstream: `lanes.zig:266  pub fn pwriteAll`.
///
/// # Errors
/// [`IoError::NoSpaceLeft`] or [`IoError::WriteFailed`].
pub fn pwrite_all(fd: RawFd, data: &[u8], off: u64) -> Result<(), IoError> {
    let mut done = 0;
    while done < data.len() {
        // SAFETY: the descriptor is the caller's open file; the slice is valid
        // for its whole length.
        let rc = unsafe {
            libc::pwrite(
                fd,
                data[done..].as_ptr().cast(),
                data.len() - done,
                (off + done as u64) as libc::off_t,
            )
        };
        if rc < 0 {
            match std::io::Error::last_os_error().raw_os_error() {
                Some(libc::EINTR) => continue,
                Some(libc::ENOSPC) => return Err(IoError::NoSpaceLeft),
                _ => return Err(IoError::WriteFailed),
            }
        }
        if rc == 0 {
            return Err(IoError::WriteFailed);
        }
        done += rc as usize;
    }
    Ok(())
}

/// Every byte of `out` from `off`.
///
/// Upstream: `lanes.zig:281  pub fn preadAll`.
///
/// # Errors
/// [`IoError::ReadFailed`], or [`IoError::ShortRead`] at the file's end.
pub fn pread_all(fd: RawFd, out: &mut [u8], off: u64) -> Result<(), IoError> {
    let mut done = 0;
    while done < out.len() {
        // SAFETY: the descriptor is the caller's open file; the slice is valid
        // for its whole length.
        let rc = unsafe {
            libc::pread(
                fd,
                out[done..].as_mut_ptr().cast(),
                out.len() - done,
                (off + done as u64) as libc::off_t,
            )
        };
        if rc < 0 {
            match std::io::Error::last_os_error().raw_os_error() {
                Some(libc::EINTR) => continue,
                _ => return Err(IoError::ReadFailed),
            }
        }
        if rc == 0 {
            return Err(IoError::ShortRead);
        }
        done += rc as usize;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("tf-lanes-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The staging half of `lanes.zig:295` (the pool, without the threads):
    /// buffers come out mapped once, go back, and release unmaps them.
    #[test]
    fn staging_hands_out_mapped_buffers_and_releases_them() {
        let st = Staging::init(3, 2 * BLOCK).unwrap();
        let a = st.get();
        let b = st.get();
        assert_eq!(st.buf(a).len(), 2 * BLOCK);
        // the aligned slice is whole inside its allocation
        assert_eq!(st.buf(a).as_ptr() as usize % BLOCK, 0);
        st.buf(a)[0] = 7;
        st.put(a);
        st.put(b);
        st.release();
        let c = st.get();
        st.buf(c)[0] = 9;
        st.put(c);
        st.release();
        assert_eq!(st.bytes(), 3 * 2 * BLOCK as u64);
    }

    /// The I/O half of `lanes.zig:295`: chunks round-trip through positional
    /// reads and writes, and a read past the file's end is short.
    #[test]
    fn positional_reads_and_writes_round_trip_and_short_read() {
        let dir = scratch("io");
        let path = dir.join("lanes.bin");
        let mut file = std::fs::File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        use std::os::fd::AsRawFd;
        let fd = file.as_raw_fd();
        let st = Staging::init(2, BLOCK).unwrap();
        let s = st.get();
        let n = BLOCK - 7;
        for (k, b) in st.buf(s)[..n].iter_mut().enumerate() {
            *b = (k * 31) as u8;
        }
        pwrite_all(fd, &st.buf(s)[..n], 0).unwrap();
        let mut out = vec![0u8; BLOCK];
        pread_all(fd, &mut out[..n], 0).unwrap();
        assert_eq!(&out[..n], &st.buf(s)[..n]);
        assert_eq!(pread_all(fd, &mut out, BLOCK as u64), Err(IoError::ShortRead));
        file.flush().unwrap();
        st.put(s);
        st.release();
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
