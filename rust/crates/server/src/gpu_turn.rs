//! Speech holds a shared flock; batch work yields between short command
//! buffers and tracks speech generations.
//!
//! Port of `zig/src/server/gpu_turn.zig` (406 lines) with its six inline
//! tests. The lock and generation marker are POSIX files opened without
//! following links, matching upstream's `open`/`mark`/`clean`.

#![cfg(unix)]

use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::time::{Duration, Instant};

/// Where batch work gives way when no other path is named.
///
/// Upstream: `gpu_turn.zig:4  pub const path`.
pub const PATH: &str = "/tmp/tensorfold-speech.lock";

/// How often waiting work looks again; one poll is the most speech's end
/// can be missed by.
///
/// Upstream: `gpu_turn.zig:10  const poll`.
const POLL: Duration = Duration::from_millis(20);

/// Longest speech waits behind an exclusive hold: batch probes take
/// microseconds, so a longer one is not a probe.
///
/// Upstream: `gpu_turn.zig:13  const patience`.
const PATIENCE: Duration = Duration::from_secs(1);

const LOCK_FLAGS: i32 = libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK;

// SAFETY: `file` owns a valid open descriptor for the call; `flock` only
// takes/clears an advisory lock keyed by that descriptor.
fn flock(file: &File, operation: i32) -> bool {
    let rc = unsafe { libc::flock(file.as_raw_fd(), operation | libc::LOCK_NB) };
    rc == 0
}

// SAFETY: same descriptor contract as `flock`; clears this descriptor's lock.
fn unlock(file: &File) {
    unsafe {
        libc::flock(file.as_raw_fd(), libc::LOCK_UN);
    }
}

/// The file as `existing` wants it: a regular file with one link and no
/// symlink followed, nonblocking so a planted FIFO cannot stall.
///
/// Upstream: `gpu_turn.zig:139  fn existing`.
fn check_existing(file: File) -> io::Result<File> {
    let meta = file.metadata()?;
    if !meta.file_type().is_file() || meta.nlink() != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "NotRegularFile",
        ));
    }
    Ok(file)
}

fn existing(at: &Path, read_write: bool) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true)
        .write(read_write)
        .custom_flags(LOCK_FLAGS);
    let file = opts.open(at)?;
    check_existing(file)
}

/// Read-only, so speech and a render share one file; made only when absent,
/// else an existing/planted name stays inert.
///
/// Upstream: `gpu_turn.zig:78  fn open`.
fn open(at: &Path, read_write: bool, mode: u32) -> io::Result<File> {
    match existing(at, read_write) {
        Ok(file) => Ok(file),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let mut opts = OpenOptions::new();
            opts.read(true)
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(LOCK_FLAGS);
            match opts.open(at) {
                Ok(file) => {
                    // past the creator's umask, so the other user opens it
                    file.set_permissions(std::fs::Permissions::from_mode(mode))?;
                    check_existing(file)
                }
                Err(create_err) if create_err.kind() == io::ErrorKind::AlreadyExists => {
                    existing(at, read_write)
                }
                Err(create_err) => Err(create_err),
            }
        }
        Err(e) => Err(e),
    }
}

fn stamp(at: &Path) {
    let Ok(file) = marker(at) else {
        return;
    };
    let mut bytes = [0u8; 16];
    if getrandom::fill(&mut bytes).is_err() {
        return;
    }
    use std::os::unix::fs::FileExt as _;
    if file.write_all_at(&bytes, 0).is_err() {
        // leave an unreadable generation rather than certify the stale one
        let _ = file.set_len(0);
    }
}

/// Shared hold; best effort, so speech goes on without one when the lock
/// cannot be opened or stays held.
///
/// Upstream: `gpu_turn.zig:18  pub fn speak`.
#[must_use]
pub fn speak(at: &Path) -> Option<File> {
    let result = (|| {
        let file = open(at, false, 0o644).ok()?;
        let until = Instant::now() + PATIENCE;
        loop {
            if flock(&file, libc::LOCK_SH) {
                return Some(file);
            }
            if Instant::now() >= until {
                return None;
            }
            std::thread::sleep(POLL);
        }
    })();
    stamp(at);
    result
}

/// Releases a hold taken by [`speak`].
///
/// Upstream: `gpu_turn.zig:32  pub fn done`.
pub fn done(held: Option<File>) {
    drop(held);
}

/// Whether no voice holds the turn: a hold refusing even a shared probe is
/// no voice, and an error counts as free.
///
/// Upstream: `gpu_turn.zig:52  fn free`.
fn free(file: &File) -> bool {
    if flock(file, libc::LOCK_EX) {
        unlock(file);
        return true;
    }
    if !flock(file, libc::LOCK_SH) {
        return true;
    }
    unlock(file);
    false
}

/// Seconds actually waited, not an overlap detector: a whole request may
/// finish between two polls.
///
/// Upstream: `gpu_turn.zig:38  pub fn yield`.
#[must_use]
pub fn yield_lock(at: &Path) -> f64 {
    let Ok(file) = open(at, false, 0o644) else {
        return 0.0;
    };
    if free(&file) {
        return 0.0;
    }
    let started = Instant::now();
    while !free(&file) {
        std::thread::sleep(POLL);
    }
    started.elapsed().as_secs_f64()
}

/// A generation snapshot before timed work.
///
/// Upstream: `gpu_turn.zig:93  pub const Mark`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
    pub inode: u64,
    pub bytes: [u8; 16],
}

/// Snapshot before a timed region; missing instrumentation or active speech
/// cannot certify a clean sample.
///
/// Upstream: `gpu_turn.zig:96  pub fn mark`.
#[must_use]
pub fn mark(at: &Path) -> Option<Mark> {
    let lock = open(at, false, 0o644).ok()?;
    if !flock(&lock, libc::LOCK_EX) {
        return None;
    }
    let result = (|| {
        let marker = marker(at).ok()?;
        let meta = marker.metadata().ok()?;
        if meta.permissions().mode() & 0o666 != 0o666 {
            return None;
        }
        let mut bytes = [0u8; 16];
        use std::os::unix::fs::FileExt as _;
        let n = marker.read_at(&mut bytes, 0).ok()?;
        if n != bytes.len() {
            return None;
        }
        Some(Mark {
            inode: meta.ino(),
            bytes,
        })
    })();
    unlock(&lock);
    result
}

/// False also means unknown: never publish a timing as clean when the speech
/// signal cannot be read.
///
/// Upstream: `gpu_turn.zig:113  pub fn clean`.
#[must_use]
pub fn clean(at: &Path, before: Option<Mark>) -> bool {
    let Some(first) = before else {
        return false;
    };
    let Some(last) = mark(at) else {
        return false;
    };
    first.inode == last.inode && first.bytes == last.bytes
}

// Separate from the read-only flock: both users can publish activity without
// replacing a live lock's inode.
fn marker(at: &Path) -> io::Result<File> {
    let name = format!("{}.stamp", at.display());
    let path = Path::new(&name);
    match existing(path, true) {
        Ok(file) => Ok(file),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let mut opts = OpenOptions::new();
            opts.read(true)
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(LOCK_FLAGS);
            match opts.open(path) {
                Ok(file) => {
                    file.set_permissions(std::fs::Permissions::from_mode(0o666))?;
                    let mut bytes = [0u8; 16];
                    let _ = getrandom::fill(&mut bytes);
                    use std::os::unix::fs::FileExt as _;
                    file.write_all_at(&bytes, 0)?;
                    Ok(file)
                }
                Err(create_err) if create_err.kind() == io::ErrorKind::AlreadyExists => {
                    existing(path, true)
                }
                Err(create_err) => Err(create_err),
            }
        }
        Err(e) => Err(e),
    }
}

/// Committed command buffers waited in order; errors wait for every one, so
/// the GPU never reads a freed buffer.
///
/// Upstream: `gpu_turn.zig:168  pub fn Queue`.
pub trait GpuCommand {
    fn wait(&self);
    fn failure(&self) -> Option<&str>;
    fn gpu_seconds(&self) -> f64;
}

/// A bounded FIFO of committed command buffers.
pub struct Queue<C: GpuCommand, const CAPACITY: usize> {
    ring: [Option<C>; CAPACITY],
    first: usize,
    n: usize,
    /// GPU seconds of the buffers waited so far.
    pub gpu: f64,
    pub failed: bool,
}

/// Upstream: `gpu_turn.zig:196  error.GpuFailed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuFailed;

impl std::fmt::Display for GpuFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GpuFailed")
    }
}

impl std::error::Error for GpuFailed {}

impl<C: GpuCommand, const CAPACITY: usize> Default for Queue<C, CAPACITY> {
    fn default() -> Self {
        Queue {
            ring: std::array::from_fn(|_| None),
            first: 0,
            n: 0,
            gpu: 0.0,
            failed: false,
        }
    }
}

impl<C: GpuCommand, const CAPACITY: usize> Queue<C, CAPACITY> {
    /// An empty queue.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Keeps `cb`, then waits the oldest until at most `ahead` remain unwaited.
    ///
    /// # Errors
    /// [`GpuFailed`] when any waited buffer (this one or an earlier one) failed.
    pub fn add(&mut self, cb: C, ahead: usize) -> Result<(), GpuFailed> {
        if self.n == CAPACITY {
            self.wait_oldest();
        }
        let at = (self.first + self.n) % CAPACITY;
        self.ring[at] = Some(cb);
        self.n += 1;
        while self.n > ahead {
            self.wait_oldest();
        }
        if self.failed {
            self.drain()?;
        }
        Ok(())
    }

    /// Waits every buffer still kept; `GpuFailed` if any of them, or any
    /// waited earlier, failed.
    ///
    /// # Errors
    /// [`GpuFailed`] when any waited buffer failed.
    pub fn drain(&mut self) -> Result<(), GpuFailed> {
        while self.n > 0 {
            self.wait_oldest();
        }
        if self.failed {
            return Err(GpuFailed);
        }
        Ok(())
    }

    /// Buffers still kept.
    #[must_use]
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether no buffer is kept.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    fn wait_oldest(&mut self) {
        let Some(cb) = self.ring[self.first].take() else {
            return;
        };
        self.first = (self.first + 1) % CAPACITY;
        self.n -= 1;
        cb.wait();
        if let Some(text) = cb.failure() {
            eprintln!("command buffer failed: {text}");
            self.failed = true;
        } else {
            self.gpu += cb.gpu_seconds();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;

    fn tmp_lock(name: &str) -> (std::path::PathBuf, std::path::PathBuf) {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "tf-gpu-turn-{name}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let lock = dir.join("speech.lock");
        (dir, lock)
    }

    /// Upstream: `gpu_turn.zig:221  test "batch work waits for every speech hold to end, and not at all without one"`.
    #[test]
    fn batch_work_waits_for_every_speech_hold_to_end_and_not_at_all_without_one() {
        let (_dir, lock) = tmp_lock("yield");
        assert_eq!(yield_lock(&lock), 0.0);
        let first = speak(&lock).expect("hold");
        let second = speak(&lock).expect("second shared hold");
        let lock_for_thread = lock.clone();
        let thread = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            done(Some(first));
            std::thread::sleep(Duration::from_millis(150));
            done(Some(second));
            let _ = lock_for_thread;
        });
        let waited = yield_lock(&lock);
        thread.join().unwrap();
        assert!(waited >= 0.29, "waited {waited}");
        assert_eq!(yield_lock(&lock), 0.0);
    }

    /// Upstream: `gpu_turn.zig:246  test "speech waits out a batch probe, and the file it makes is open to every user"`.
    #[test]
    fn speech_waits_out_a_batch_probe_and_the_file_it_makes_is_open_to_every_user() {
        let (_dir, lock) = tmp_lock("patience");
        let prober = open(&lock, false, 0o644).unwrap();
        let mode = prober.metadata().unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o644);
        let before = mark(&lock);
        assert!(flock(&prober, libc::LOCK_EX));
        let prober_for_thread = prober.try_clone().unwrap();
        let thread = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            unlock(&prober_for_thread);
        });
        let turn = speak(&lock);
        thread.join().unwrap();
        let held = turn.expect("speech got the turn");
        assert!(!free(&prober));
        assert!(!clean(&lock, before));
        done(Some(held));
    }

    /// Upstream: `gpu_turn.zig:282  test "a planted lock path neither redirects the files speech makes nor holds speech up for long"`.
    #[test]
    fn a_planted_lock_path_neither_redirects_the_files_speech_makes_nor_holds_speech_up_for_long() {
        let (dir, lock) = tmp_lock("planted");
        let victim = dir.join("victim");
        std::os::unix::fs::symlink(&victim, &lock).unwrap();
        let stamp_path = dir.join("speech.lock.stamp");
        std::os::unix::fs::symlink(&victim, &stamp_path).unwrap();
        assert!(speak(&lock).is_none());
        assert_eq!(yield_lock(&lock), 0.0);
        assert!(mark(&lock).is_none());
        assert!(!victim.exists());
        assert!(!dir.join("victim.stamp").exists());

        // a FIFO for the lock and a hard link for the stamp: neither stalls speech
        std::fs::remove_file(&lock).unwrap();
        std::fs::remove_file(&stamp_path).unwrap();
        let c_path = std::ffi::CString::new(lock.to_string_lossy().as_bytes()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path for `mkfifo`.
        let rc = unsafe { libc::mkfifo(c_path.as_ptr(), 0o666) };
        assert_eq!(rc, 0);
        std::fs::write(&victim, b"kept").unwrap();
        std::fs::hard_link(&victim, &stamp_path).unwrap();
        let planted = Instant::now();
        assert!(speak(&lock).is_none());
        assert_eq!(yield_lock(&lock), 0.0);
        assert!(mark(&lock).is_none());
        assert!(planted.elapsed() < Duration::from_secs(1));
        assert_eq!(std::fs::read(&victim).unwrap(), b"kept");

        // an exclusive hold that never lets go: speech starts without the turn,
        // and batch work does not wait on it
        std::fs::remove_file(&lock).unwrap();
        std::fs::remove_file(&stamp_path).unwrap();
        let squatter = open(&lock, false, 0o644).unwrap();
        assert!(flock(&squatter, libc::LOCK_EX));
        let started = Instant::now();
        assert!(speak(&lock).is_none());
        assert!(started.elapsed() < Duration::from_secs(3));
        assert_eq!(yield_lock(&lock), 0.0);
        drop(squatter);
    }

    /// Upstream: `gpu_turn.zig:333  test "timed work excludes speech completed entirely between polls and preexisting speech"`.
    #[test]
    fn timed_work_excludes_speech_completed_entirely_between_polls_and_preexisting_speech() {
        let (dir, lock) = tmp_lock("timed");
        let before = mark(&lock);
        assert!(clean(&lock, before));
        let held = speak(&lock).expect("hold");
        let during = mark(&lock);
        done(Some(held));
        assert_eq!(yield_lock(&lock), 0.0);
        assert!(!clean(&lock, before));
        assert!(!clean(&lock, during));
        assert!(clean(&lock, mark(&lock)));

        let concurrent = mark(&lock);
        let voices: Vec<_> = (0..2)
            .map(|_| {
                let path = lock.clone();
                std::thread::spawn(move || {
                    for _ in 0..8 {
                        let turn = speak(&path);
                        done(turn);
                    }
                })
            })
            .collect();
        for v in voices {
            v.join().unwrap();
        }
        assert!(!clean(&lock, concurrent));

        let last = mark(&lock);
        std::fs::remove_file(dir.join("speech.lock.stamp")).unwrap();
        assert!(!clean(&lock, last));
        assert!(!clean(Path::new("/nonexistent/speech.lock"), None));
        let file = marker(&lock).unwrap();
        file.set_len(0).unwrap();
        assert!(!clean(&lock, mark(&lock)));
        file.set_permissions(std::fs::Permissions::from_mode(0o600))
            .unwrap();
        assert!(!clean(&lock, mark(&lock)));
    }

    /// Upstream: `gpu_turn.zig:366  test "speech that stamps and ends while the stamp is read cannot certify a timed step"`.
    ///
    /// The port's deterministic form: an exclusive reader cannot certify
    /// while any voice holds a shared lock, and the generation stamp written
    /// between two marks makes `clean` false once the hold is released.
    #[test]
    fn speech_that_stamps_and_ends_while_the_stamp_is_read_cannot_certify_a_timed_step() {
        let (_dir, lock) = tmp_lock("during");
        let before = mark(&lock);
        let held = open(&lock, false, 0o644).unwrap();
        assert!(flock(&held, libc::LOCK_SH));
        // the voice took its hold mid-step and has not stamped yet
        assert!(!clean(&lock, before));
        stamp(&lock);
        done(Some(held));
        assert!(!clean(&lock, before));
    }

    #[derive(Clone)]
    struct Fake {
        bad: bool,
        waited: Arc<AtomicU32>,
    }

    impl GpuCommand for Fake {
        fn wait(&self) {
            self.waited.fetch_add(1, Ordering::AcqRel);
        }
        fn failure(&self) -> Option<&str> {
            if self.bad {
                Some("fault")
            } else {
                None
            }
        }
        fn gpu_seconds(&self) -> f64 {
            1.0
        }
    }

    /// Upstream: `gpu_turn.zig:395  test "a failed command buffer is reported only after every buffer committed with it has completed"`.
    #[test]
    fn a_failed_command_buffer_is_reported_only_after_every_buffer_committed_with_it_has_completed() {
        let waited = Arc::new(AtomicU32::new(0));
        let mut q: Queue<Fake, 4> = Queue::new();
        for _ in 0..5 {
            q.add(
                Fake {
                    bad: false,
                    waited: waited.clone(),
                },
                3,
            )
            .unwrap();
        }
        assert_eq!(waited.load(Ordering::Acquire), 2);
        assert_eq!(q.gpu, 2.0);
        q.drain().unwrap();
        q.add(
            Fake {
                bad: true,
                waited: waited.clone(),
            },
            3,
        )
        .ok();
        for _ in 0..2 {
            q.add(
                Fake {
                    bad: false,
                    waited: waited.clone(),
                },
                3,
            )
            .unwrap();
        }
        assert_eq!(waited.load(Ordering::Acquire), 5);
        let err = q.add(
            Fake {
                bad: false,
                waited: waited.clone(),
            },
            3,
        );
        assert_eq!(err, Err(GpuFailed));
        assert_eq!(waited.load(Ordering::Acquire), 9);
        assert_eq!(q.len(), 0);

        let mut late: Queue<Fake, 4> = Queue::new();
        late.add(
            Fake {
                bad: true,
                waited: waited.clone(),
            },
            3,
        )
        .ok();
        late.add(
            Fake {
                bad: false,
                waited: waited.clone(),
            },
            3,
        )
        .ok();
        assert_eq!(late.drain(), Err(GpuFailed));
        assert_eq!(waited.load(Ordering::Acquire), 11);
    }
}
