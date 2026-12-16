//! Linux advice waits for TP load readiness; mappings can discard their own
//! PTEs while peers still read the file.
//!
//! Port of `zig/src/core/checkpoint_drop.zig` (244 lines). Upstream's
//! `Queue(comptime Ops)` becomes [`Queue`] over an [`Ops`] trait; the real
//! `Files` op is the Linux descriptor (std metadata for `statx`'s device and
//! inode, `try_clone` for `F_DUPFD_CLOEXEC`, and libc's `posix_fadvise` for
//! the advice, which std does not expose), and the no-op on other OSes keeps
//! Linux calls off their handles (upstream's `NoFiles`, #1887). The port
//! borrows the caller's `File` where upstream takes `Io.File` by value: the
//! queued copy owns its own duplicate, as upstream's does.

use std::fs::File;
use std::sync::Mutex;

/// The advice's file operations; upstream's `comptime Ops` struct.
///
/// `identity` and `copy` return `None` where upstream returns an error.
pub trait Ops {
    /// The file handle the queue holds.
    type File;
    /// A process-wide identity (device and inode), if it can be had.
    fn identity(file: &Self::File) -> Option<u128>;
    /// A duplicate the queue owns and closes.
    fn copy(file: &Self::File) -> Option<Self::File>;
    /// Release a queued copy.
    fn close(file: Self::File);
    /// Drop one range's cache.
    fn advise_range(file: &Self::File, offset: u64, len: usize);
    /// Drop the whole file's cache.
    fn advise(file: &Self::File);
}

/// The queue's guarded state; upstream's `Queue`'s fields under its spin lock.
struct Inner<F> {
    users: usize,
    failed: bool,
    files: Vec<(u128, F)>,
}

/// Process-wide, so loader helper threads share the same deferred advice and
/// concurrent opens fail closed.
///
/// Upstream: `checkpoint_drop.zig:8  fn Queue`.
pub struct Queue<O: Ops> {
    inner: Mutex<Inner<O::File>>,
}

impl<O: Ops> Default for Queue<O> {
    fn default() -> Self {
        Self::new()
    }
}

impl<O: Ops> Queue<O> {
    /// An empty queue, no load begun.
    pub const fn new() -> Self {
        Queue {
            inner: Mutex::new(Inner {
                users: 0,
                failed: false,
                files: Vec::new(),
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner<O::File>> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Upstream: `checkpoint_drop.zig:16  fn begin`.
    pub fn begin(&self) {
        let mut g = self.lock();
        if g.users == 0 {
            g.failed = false;
        }
        g.users += 1;
    }

    /// Upstream: `checkpoint_drop.zig:24  fn hold`.
    pub fn hold(&self, file: &O::File) -> bool {
        let mut g = self.lock();
        if g.users == 0 {
            return false;
        }
        let Some(id) = O::identity(file) else {
            return true;
        };
        if g.files.iter().any(|(entry, _)| *entry == id) {
            return true;
        }
        let Some(copy) = O::copy(file) else {
            return true;
        };
        // upstream closes the copy when its append fails; Rust's Vec aborts
        // instead of returning, so there is no failure path to close
        g.files.push((id, copy));
        true
    }

    /// Upstream: `checkpoint_drop.zig:34  fn deferring`.
    pub fn deferring(&self) -> bool {
        self.lock().users > 0
    }

    /// Upstream: `checkpoint_drop.zig:39  fn end`.
    pub fn end(&self, success: bool) {
        let mut g = self.lock();
        assert!(
            g.users > 0,
            "a tensor-parallel load must begin before it ends"
        );
        g.failed = g.failed || !success;
        g.users -= 1;
        if g.users > 0 {
            return;
        }
        let failed = g.failed;
        for (_, file) in g.files.drain(..) {
            if !failed {
                O::advise(&file);
            }
            O::close(file);
        }
    }
}

/// Whether advice may name Linux calls at all.
const ENABLED: bool = cfg!(target_os = "linux");

/// The real files: Linux advice and descriptor identity; nothing on other
/// OSes.
///
/// Upstream: `checkpoint_drop.zig:55  const Files`.
pub struct Files;

/// Other OSes keep no deferred advice: nothing here may name a Linux call on
/// their handles (#1887, zig-windows).
///
/// Upstream: `checkpoint_drop.zig:57  const NoFiles`.
#[cfg(not(target_os = "linux"))]
impl Ops for Files {
    type File = File;

    fn identity(_: &File) -> Option<u128> {
        None
    }

    fn copy(_: &File) -> Option<File> {
        None
    }

    fn close(_: File) {}

    fn advise_range(_: &File, _: u64, _: usize) {}

    fn advise(_: &File) {}
}

/// Upstream: `checkpoint_drop.zig:69  const LinuxFiles`.
#[cfg(target_os = "linux")]
impl Ops for Files {
    type File = File;

    fn identity(file: &File) -> Option<u128> {
        use std::os::unix::fs::MetadataExt;
        let md = file.metadata().ok()?;
        let dev = md.dev() as libc::dev_t;
        // statx's dev_major / dev_minor / ino packing
        Some(
            ((libc::major(dev) as u128) << 96)
                | ((libc::minor(dev) as u128) << 64)
                | u128::from(md.ino()),
        )
    }

    fn copy(file: &File) -> Option<File> {
        // std's clone is F_DUPFD_CLOEXEC on Linux
        file.try_clone().ok()
    }

    fn close(file: File) {
        drop(file);
    }

    fn advise_range(file: &File, offset: u64, len: usize) {
        use std::os::fd::AsRawFd;
        // SAFETY: `file` owns the descriptor for the whole call and
        // `posix_fadvise` only reads it; offset and length are plain counts.
        let _ = unsafe {
            libc::posix_fadvise(
                file.as_raw_fd(),
                offset as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            )
        };
    }

    fn advise(file: &File) {
        Self::advise_range(file, 0, 0);
    }
}

/// The process-wide queue.
///
/// Upstream: `checkpoint_drop.zig:92  var pending`.
static PENDING: Queue<Files> = Queue::new();

/// One load's hold on the deferred advice.
///
/// Upstream: `checkpoint_drop.zig:94  pub const Load`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Load {
    active: bool,
}

impl Load {
    /// Begin a load; a non-TP load or another OS keeps no hold.
    ///
    /// Upstream: `checkpoint_drop.zig:96  pub fn begin`.
    pub fn begin(tp: bool) -> Load {
        if !ENABLED || !tp {
            return Load { active: false };
        }
        PENDING.begin();
        Load { active: true }
    }

    /// Only after the all-rank load-ready exchange succeeds, including side
    /// heads and vision reads.
    ///
    /// Upstream: `checkpoint_drop.zig:102  pub fn finish`.
    pub fn finish(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        PENDING.end(true);
    }

    /// Upstream: `checkpoint_drop.zig:107  pub fn finishAfter`.
    pub fn finish_after<T, E>(&mut self, wait: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
        after(self, wait)
    }

    /// A refusal or failed rendezvous keeps the page cache for ranks still
    /// loading; descriptors still close.
    ///
    /// Upstream: `checkpoint_drop.zig:111  pub fn deinit`.
    pub fn deinit(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        PENDING.end(false);
    }
}

/// What [`after`] finishes: upstream takes any type with a `finish` method.
pub trait Finish {
    /// The all-rank exchange succeeded; let the load's advice go.
    fn finish(&mut self);
}

impl Finish for Load {
    fn finish(&mut self) {
        Load::finish(self);
    }
}

/// Wait, then finish the load.
///
/// Upstream: `checkpoint_drop.zig:117  fn after` (`wait` called with `args`).
pub fn after<L: Finish, T, E>(load: &mut L, wait: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
    let value = wait()?;
    load.finish();
    Ok(value)
}

/// Drop a file's cache now, or defer it while a load holds the queue.
///
/// Upstream: `checkpoint_drop.zig:121  pub fn drop`.
pub fn drop_file(file: &File) {
    if !ENABLED {
        return;
    }
    if !PENDING.hold(file) {
        Files::advise(file);
    }
}

/// Range hash/read advice is suppressed during TP; the final owner selects
/// only load-only files for the queue.
///
/// Upstream: `checkpoint_drop.zig:127  pub fn range`.
pub fn range(file: &File, offset: u64, len: usize) {
    if !ENABLED {
        return;
    }
    range_when_ready::<Files>(&PENDING, file, offset, len);
}

/// Upstream: `checkpoint_drop.zig:131  fn rangeWhenReady`.
fn range_when_ready<O: Ops>(q: &Queue<O>, file: &O::File, offset: u64, len: usize) {
    if q.deferring() {
        return;
    }
    O::advise_range(file, offset, len);
}

#[cfg(test)]
mod tests {
    use super::*;

    mod deferred_loads {
        use super::*;
        use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

        struct Fake;
        static READS: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];
        static ADVISED: AtomicUsize = AtomicUsize::new(0);
        static RANGED: AtomicUsize = AtomicUsize::new(0);
        static CLOSED: AtomicUsize = AtomicUsize::new(0);

        impl Ops for Fake {
            type File = u32;

            fn identity(file: &u32) -> Option<u128> {
                if *file == 99 {
                    return None;
                }
                Some(u128::from(*file))
            }

            fn copy(file: &u32) -> Option<u32> {
                if *file == 88 {
                    return None;
                }
                Some(*file)
            }

            fn close(_: u32) {
                CLOSED.fetch_add(1, Ordering::SeqCst);
            }

            fn advise_range(_: &u32, _: u64, _: usize) {
                RANGED.fetch_add(1, Ordering::SeqCst);
            }

            fn advise(_: &u32) {
                assert!(
                    READS[0].load(Ordering::SeqCst) == 3 && READS[1].load(Ordering::SeqCst) == 3
                );
                ADVISED.fetch_add(1, Ordering::SeqCst);
            }
        }

        /// Upstream: `checkpoint_drop.zig:136  test "checkpoint TP: two fake
        /// ranks finish all reads before advice, duplicate inodes close once"`.
        #[test]
        fn two_fake_ranks_finish_all_reads_before_advice_duplicate_inodes_close_once() {
            let q: Queue<Fake> = Queue::new();
            q.begin();
            q.begin();
            assert!(q.deferring());
            range_when_ready(&q, &7u32, 0, 4096);
            assert_eq!(RANGED.load(Ordering::SeqCst), 0);
            READS[0].store(3, Ordering::SeqCst);
            assert!(q.hold(&7));
            assert!(q.hold(&7));
            assert!(q.hold(&99));
            assert!(q.hold(&88));
            q.end(true);
            assert_eq!(ADVISED.load(Ordering::SeqCst), 0);
            READS[1].store(3, Ordering::SeqCst);
            assert!(q.hold(&7));
            assert!(q.hold(&11));
            q.end(true);
            assert_eq!(ADVISED.load(Ordering::SeqCst), 2);
            assert_eq!(CLOSED.load(Ordering::SeqCst), 2);
            q.begin();
            q.begin();
            assert!(q.hold(&7));
            q.end(false);
            q.end(true);
            assert_eq!(ADVISED.load(Ordering::SeqCst), 2);
            assert_eq!(CLOSED.load(Ordering::SeqCst), 3);
            assert!(!q.hold(&11));
            assert!(!q.deferring());
            range_when_ready(&q, &7u32, 0, 4096);
            assert_eq!(RANGED.load(Ordering::SeqCst), 1);
        }
    }

    mod separate_queues {
        use super::*;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        #[derive(Debug, PartialEq)]
        enum PeerError {
            PeerFailed,
            PeerStillReading,
        }

        struct Fake;
        static READ: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];
        static ADVISED: AtomicUsize = AtomicUsize::new(0);
        static CLOSED: AtomicUsize = AtomicUsize::new(0);

        impl Ops for Fake {
            type File = u32;

            fn identity(file: &u32) -> Option<u128> {
                Some(u128::from(*file))
            }

            fn copy(file: &u32) -> Option<u32> {
                Some(*file)
            }

            fn close(_: u32) {
                CLOSED.fetch_add(1, Ordering::SeqCst);
            }

            fn advise_range(_: &u32, _: u64, _: usize) {}

            fn advise(_: &u32) {
                assert!(READ[0].load(Ordering::SeqCst) && READ[1].load(Ordering::SeqCst));
                ADVISED.fetch_add(1, Ordering::SeqCst);
            }
        }

        fn wait(fail: bool) -> Result<(), PeerError> {
            if fail {
                return Err(PeerError::PeerFailed);
            }
            if !READ[0].load(Ordering::SeqCst) || !READ[1].load(Ordering::SeqCst) {
                return Err(PeerError::PeerStillReading);
            }
            Ok(())
        }

        struct Rank {
            q: Queue<Fake>,
        }

        impl Finish for Rank {
            fn finish(&mut self) {
                self.q.end(true);
            }
        }

        /// Upstream: `checkpoint_drop.zig:198  test "checkpoint TP: separate
        /// fake rank queues wait for peer head reads and never advise on
        /// barrier failure"`.
        #[test]
        fn separate_fake_rank_queues_wait_for_peer_head_reads_and_never_advise_on_barrier_failure()
        {
            READ[0].store(true, Ordering::SeqCst);
            let mut ranks = [Rank { q: Queue::new() }, Rank { q: Queue::new() }];
            for rank in &ranks {
                rank.q.begin();
                assert!(rank.q.hold(&7));
            }
            assert_eq!(
                after(&mut ranks[0], || wait(false)).err(),
                Some(PeerError::PeerStillReading)
            );
            assert_eq!(ADVISED.load(Ordering::SeqCst), 0);
            READ[1].store(true, Ordering::SeqCst);
            after(&mut ranks[0], || wait(false)).ok();
            assert_eq!(
                after(&mut ranks[1], || wait(true)).err(),
                Some(PeerError::PeerFailed)
            );
            ranks[1].q.end(false);
            assert_eq!(ADVISED.load(Ordering::SeqCst), 1);
            assert_eq!(CLOSED.load(Ordering::SeqCst), 2);
        }
    }
}
