//! The NVMe tier's lane threads, which hash and write (or read and check)
//! 4 KiB chunks, and their staging buffers.
//!
//! Port of `zig/src/sessions/lanes.zig` (386 lines): this is the staging pool
//! and positional I/O half; the lane threads and their queue follow.

use std::collections::VecDeque;
use std::os::fd::RawFd;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::thread::JoinHandle;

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
    /// The bytes of one staging buffer (upstream's size field).
    pub fn size(&self) -> usize {
        self.size
    }

    /// The buffers the pool holds.
    pub fn count(&self) -> u32 {
        self.count
    }

    /// The buffers currently free (a handed-out buffer is not free until
    /// `put`).
    pub fn free_count(&self) -> u32 {
        let inner = self.inner.lock().expect("staging lock");
        inner.free.len() as u32
    }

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

/// What a lane job does.
///
/// Upstream: `lanes.zig:83  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Write,
    Read,
}

/// One chunk's I/O: buf[0..span] at file offset off (span: the chunk padded to
/// 4 KiB; data: the chunk's own bytes).
///
/// Upstream: `lanes.zig:86  pub const Job`.
pub struct Job {
    pub kind: Kind,
    pub fd: RawFd,
    pub staging: u32,
    pub data: u32,
    pub span: u32,
    pub off: u64,
    /// Write: the chunk's digest goes here; read: the digest it must have.
    pub digest: DigestSlot,
    pub op: std::sync::Arc<Op>,
    /// The pump's tag for a finished read.
    pub tag: u32,
}

/// A digest slot a job writes or checks: the caller keeps it alive until its
/// `Op` waits, and one job at a time owns it.
#[derive(Clone, Copy, Debug)]
pub struct DigestSlot(pub *mut [u8; 32]);

// SAFETY: the slot is the caller's, alive for the whole job (`Op::wait`'s'
// contract), and one job at a time owns it.
unsafe impl Send for DigestSlot {}

/// A finished read the pump takes: its staging buffer and what to check.
///
/// Upstream: the finished `Job` itself in `Op.done`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Done {
    pub staging: u32,
    pub data: u32,
    pub tag: u32,
}

/// A lane job's refusal.
///
/// Upstream: the jobs' `anyerror`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpError {
    Io(IoError),
    ChecksumMismatch,
}

impl std::fmt::Display for OpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OpError::Io(e) => write!(f, "{e}"),
            OpError::ChecksumMismatch => f.write_str("ChecksumMismatch"),
        }
    }
}

impl std::error::Error for OpError {}

/// A park's or restore's chunks in flight: how many are pending, the first
/// error, and the finished reads for the pump.
///
/// Upstream: `lanes.zig:101  pub const Op` (its done queue holds the Job; the
/// port keeps only what the pump reads, so the queue never holds the Op
/// itself).
pub struct Op {
    inner: Mutex<OpInner>,
    cond: Condvar,
    staging: std::sync::Arc<Staging>,
}

struct OpInner {
    pending: u32,
    err: Option<OpError>,
    done: VecDeque<Done>,
}

impl Op {
    /// An in-flight set over `staging`.
    ///
    /// Upstream: `lanes.zig:113  pub fn init`.
    pub fn init(staging: std::sync::Arc<Staging>) -> Op {
        let cap = staging_count(&staging);
        Op {
            inner: Mutex::new(OpInner {
                pending: 0,
                err: None,
                done: VecDeque::with_capacity(cap),
            }),
            cond: Condvar::new(),
            staging,
        }
    }

    /// One job finished: its error kept first, its read queued or its buffer
    /// freed.
    ///
    /// Upstream: `lanes.zig:123  fn finish`.
    fn finish(&self, j: &Job, err: Option<OpError>) {
        let mut inner = self.inner.lock().expect("op lock");
        inner.pending -= 1;
        if let Some(e) = err
            && inner.err.is_none()
        {
            inner.err = Some(e);
        }
        match j.kind {
            Kind::Read => inner.done.push_back(Done {
                staging: j.staging,
                data: j.data,
                tag: j.tag,
            }),
            Kind::Write => self.staging.put(j.staging),
        }
        self.cond.notify_all();
    }

    /// The next finished read, waiting for one; None when none is pending.
    ///
    /// Upstream: `lanes.zig:135  pub fn next`.
    pub fn next(&self) -> Option<Done> {
        let mut inner = self.inner.lock().expect("op lock");
        while inner.done.is_empty() && inner.pending > 0 {
            inner = self.cond.wait(inner).expect("op lock");
        }
        inner.done.pop_front()
    }

    /// Waits for every pending job; the first error, if any.
    ///
    /// Upstream: `lanes.zig:143  pub fn wait`.
    ///
    /// # Errors
    /// The first job's refusal.
    pub fn wait(&self) -> Result<(), OpError> {
        let mut inner = self.inner.lock().expect("op lock");
        while inner.pending > 0 {
            inner = self.cond.wait(inner).expect("op lock");
        }
        match inner.err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// The first error so far, if any.
    ///
    /// Upstream: `lanes.zig:150  pub fn failed`.
    pub fn failed(&self) -> Option<OpError> {
        self.inner.lock().expect("op lock").err
    }
}

fn staging_count(s: &Staging) -> usize {
    s.count as usize
}

/// The lane threads and their queue.
///
/// Upstream: `lanes.zig:158  pub const Lanes` (the threads hold the Lanes
/// alive; [`Lanes::shutdown`] joins them and ends the cycle).
pub struct Lanes {
    staging: std::sync::Arc<Staging>,
    threads: Mutex<Vec<JoinHandle<()>>>,
    ring: Mutex<Ring>,
    cond: Condvar,
    /// Nanoseconds the lanes spent hashing and in I/O (summed over lanes).
    hash_ns: AtomicU64,
    io_ns: AtomicU64,
}

struct Ring {
    /// As long as the staging set (every queued job holds a buffer).
    jobs: Vec<Option<Job>>,
    head: usize,
    len: usize,
    stop: bool,
}

impl Lanes {
    /// `n` lane threads over `staging`, shared.
    ///
    /// Upstream: `lanes.zig:174  pub fn start`.
    pub fn start(staging: std::sync::Arc<Staging>, n: u32) -> std::sync::Arc<Lanes> {
        let ring = Ring {
            jobs: (0..staging_count(&staging)).map(|_| None).collect(),
            head: 0,
            len: 0,
            stop: false,
        };
        let l = std::sync::Arc::new(Lanes {
            staging,
            threads: Mutex::new(Vec::with_capacity(n as usize)),
            ring: Mutex::new(ring),
            cond: Condvar::new(),
            hash_ns: AtomicU64::new(0),
            io_ns: AtomicU64::new(0),
        });
        for _ in 0..n {
            let worker = std::sync::Arc::clone(&l);
            let t = std::thread::Builder::new()
                .stack_size(1 << 20)
                .spawn(move || worker.run())
                .expect("a lane thread");
            l.threads.lock().expect("threads lock").push(t);
        }
        l
    }

    fn halt(&self) {
        let mut ring = self.ring.lock().expect("ring lock");
        ring.stop = true;
        self.cond.notify_all();
    }

    /// Stops the threads and joins them.
    ///
    /// Upstream: `lanes.zig:200  pub fn shutdown`.
    pub fn shutdown(&self) {
        self.halt();
        for t in self.threads.lock().expect("threads lock").drain(..) {
            t.join().expect("a lane thread");
        }
    }

    /// Queues a job (each holds a staging buffer, so the ring never overflows).
    ///
    /// Upstream: `lanes.zig:209  pub fn submit`.
    pub fn submit(&self, j: Job) {
        {
            let mut inner = j.op.inner.lock().expect("op lock");
            inner.pending += 1;
        }
        let mut ring = self.ring.lock().expect("ring lock");
        assert!(ring.len < ring.jobs.len(), "a queued job holds a staging buffer");
        let at = (ring.head + ring.len) % ring.jobs.len();
        ring.jobs[at] = Some(j);
        ring.len += 1;
        self.cond.notify_one();
    }

    /// One lane thread's loop.
    ///
    /// Upstream: `lanes.zig:223  fn run`.
    fn run(&self) {
        loop {
            let j = {
                let mut ring = self.ring.lock().expect("ring lock");
                while ring.len == 0 && !ring.stop {
                    ring = self.cond.wait(ring).expect("ring lock");
                }
                if ring.len == 0 {
                    return;
                }
                let head = ring.head;
                let j = ring.jobs[head].take().expect("a queued job");
                ring.head = (ring.head + 1) % ring.jobs.len();
                ring.len -= 1;
                j
            };
            let err = self.work(&j);
            j.op.finish(&j, err);
        }
    }

    /// Hashes and writes (or reads and checks) one chunk.
    ///
    /// Upstream: `lanes.zig:239  fn work`.
    fn work(&self, j: &Job) -> Option<OpError> {
        use sha2::{Digest, Sha256};
        let b = self.staging.buf(j.staging);
        let mut t0 = std::time::Instant::now();
        match j.kind {
            Kind::Write => {
                let d: [u8; 32] = Sha256::digest(&b[..j.data as usize]).into();
                // SAFETY: the digest slot outlives the job (its Op's contract).
                unsafe { *j.digest.0 = d };
                let t1 = std::time::Instant::now();
                self.hash_ns
                    .fetch_add(t1.duration_since(t0).as_nanos() as u64, Ordering::Relaxed);
                t0 = t1;
                b[j.data as usize..j.span as usize].fill(0);
                if let Err(e) = pwrite_all(j.fd, &b[..j.span as usize], j.off) {
                    return Some(OpError::Io(e));
                }
                self.io_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            Kind::Read => {
                if let Err(e) = pread_all(j.fd, &mut b[..j.span as usize], j.off) {
                    return Some(OpError::Io(e));
                }
                let t1 = std::time::Instant::now();
                self.io_ns
                    .fetch_add(t1.duration_since(t0).as_nanos() as u64, Ordering::Relaxed);
                let d: [u8; 32] = Sha256::digest(&b[..j.data as usize]).into();
                self.hash_ns
                    .fetch_add(t1.elapsed().as_nanos() as u64, Ordering::Relaxed);
                // SAFETY: the digest slot outlives the job (its Op's contract).
                if d != unsafe { *j.digest.0 } {
                    return Some(OpError::ChecksumMismatch);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod lane_tests {
    use super::*;
    use std::os::fd::AsRawFd;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("tf-lane-thr-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Mirrors `lanes.zig:295`: lanes write, read back and check chunks through
    /// bounded staging (upstream gates it on Linux; positional I/O is the same
    /// here).
    #[test]
    fn lanes_write_read_back_and_check_chunks_through_bounded_staging() {
        let st = std::sync::Arc::new(Staging::init(3, 2 * BLOCK).unwrap());
        let l = Lanes::start(std::sync::Arc::clone(&st), 2);
        let dir = scratch("rw");
        let file = std::fs::File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(dir.join("lanes.bin"))
            .unwrap();
        let fd = file.as_raw_fd();
        let mut digests = [[0u8; 32]; 7];
        let op = std::sync::Arc::new(Op::init(std::sync::Arc::clone(&st)));
        for (i, digest) in digests.iter_mut().enumerate() {
            let s = st.get();
            let n: u32 = if i == 6 { 1000 } else { 2 * BLOCK as u32 - 7 };
            for (k, b) in st.buf(s)[..n as usize].iter_mut().enumerate() {
                *b = (k * 31 + i) as u8;
            }
            l.submit(Job {
                kind: Kind::Write,
                fd,
                staging: s,
                data: n,
                span: up(u64::from(n)) as u32,
                off: i as u64 * 2 * BLOCK as u64,
                digest: DigestSlot(std::ptr::from_mut(digest)),
                op: std::sync::Arc::clone(&op),
                tag: 0,
            });
        }
        op.wait().unwrap();
        let rop = std::sync::Arc::new(Op::init(std::sync::Arc::clone(&st)));
        let mut seen = 0usize;
        let mut sent = 0usize;
        while seen < 7 {
            while sent < 7 && sent - seen < 3 {
                let n: u32 = if sent == 6 { 1000 } else { 2 * BLOCK as u32 - 7 };
                l.submit(Job {
                    kind: Kind::Read,
                    fd,
                    staging: st.get(),
                    data: n,
                    span: up(u64::from(n)) as u32,
                    off: sent as u64 * 2 * BLOCK as u64,
                    digest: DigestSlot(&raw mut digests[sent]),
                    op: std::sync::Arc::clone(&rop),
                    tag: sent as u32,
                });
                sent += 1;
            }
            let j = rop.next().unwrap();
            for (k, b) in st.buf(j.staging)[..j.data as usize].iter().enumerate() {
                assert_eq!(*b, (k * 31 + j.tag as usize) as u8);
            }
            st.put(j.staging);
            seen += 1;
        }
        rop.wait().unwrap();
        // a damaged chunk is refused
        digests[2][0] ^= 1;
        l.submit(Job {
            kind: Kind::Read,
            fd,
            staging: st.get(),
            data: 2 * BLOCK as u32 - 7,
            span: 2 * BLOCK as u32,
            off: 2 * 2 * BLOCK as u64,
            digest: DigestSlot(&raw mut digests[2]),
            op: std::sync::Arc::clone(&rop),
            tag: 0,
        });
        st.put(rop.next().unwrap().staging);
        assert_eq!(rop.wait(), Err(OpError::ChecksumMismatch));
        l.shutdown();
        drop(file);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
