//! The n-gram gather's parked host workers; parts claimed from one counter,
//! each claim waking one more worker.
//!
//! Port of `zig/src/families/flashnext/host_pool.zig` (310 lines). Zig's
//! futexes become a condition variable per worker and one for the caller; the
//! task the workers share is an `Arc` rather than upstream's borrowed pointer,
//! so the module needs no `unsafe`.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// The most parts a call may have (the caller beside up to 127 workers).
pub const MAX_PARTS: usize = 128;

/// One part of a call: `run(part)`.
///
/// Upstream: `host_pool.zig:8  pub const Task`.
pub trait Task: Send + Sync {
    /// Run one part; the pool returns when every part is done.
    fn run(&self, part: usize) -> Result<(), Box<dyn std::error::Error + Send + Sync>>;
}

/// The failure stored by one part.
type Failed = Option<Box<dyn std::error::Error + Send + Sync>>;

struct Shared {
    /// One call at a time.
    call: Mutex<()>,
    /// The current call's task (None between calls).
    task: Mutex<Option<Arc<dyn Task>>>,
    /// Generation << 32 | parts << 16 | parts claimed.
    state: AtomicU64,
    /// Parts finished.
    done: AtomicU32,
    /// Workers woken.
    waking: AtomicU32,
    stopping: AtomicBool,
    /// Each worker's wake counter.
    wakes: Vec<(Mutex<u64>, Condvar)>,
    /// The caller's wait for `done`.
    done_lock: Mutex<()>,
    done_cv: Condvar,
    /// Each part's error, in part order.
    failed: Vec<Mutex<Failed>>,
}

impl Shared {
    fn new() -> Shared {
        Shared {
            call: Mutex::new(()),
            task: Mutex::new(None),
            state: AtomicU64::new(0),
            done: AtomicU32::new(0),
            waking: AtomicU32::new(0),
            stopping: AtomicBool::new(false),
            wakes: (0..MAX_PARTS - 1)
                .map(|_| (Mutex::new(0), Condvar::new()))
                .collect(),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
            failed: (0..MAX_PARTS).map(|_| Mutex::new(None)).collect(),
        }
    }
}

/// The parked worker pool.
///
/// Upstream: `host_pool.zig:13  pub const Pool`. Upstream's `create` is
/// [`Pool::new`] and its `destroy` is `Drop`.
pub struct Pool {
    shared: Arc<Shared>,
    threads: Mutex<Vec<JoinHandle<()>>>,
    /// Every `run` accepted, as upstream `pool.calls`.
    calls: AtomicU64,
}

/// The pool's refusals.
#[derive(Debug)]
pub enum Error {
    TooManyParts,
    Io(std::io::Error),
    /// A part failed; the first in part order is returned.
    Part(Box<dyn std::error::Error + Send + Sync>),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::TooManyParts => f.write_str("TooManyParts"),
            Error::Io(e) => e.fmt(f),
            Error::Part(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::TooManyParts => None,
            Error::Io(e) => Some(e),
            Error::Part(e) => Some(e.as_ref()),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl Pool {
    /// A pool with no workers yet.
    ///
    /// Upstream: `host_pool.zig:30  pub fn create`.
    pub fn new() -> Pool {
        Pool {
            shared: Arc::new(Shared::new()),
            threads: Mutex::new(Vec::new()),
            calls: AtomicU64::new(0),
        }
    }

    /// The workers spawned so far (upstream's `spawned`).
    pub fn spawned(&self) -> usize {
        self.threads.lock().expect("threads lock").len()
    }

    /// Every `run` accepted so far (upstream `pool.calls`).
    pub fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    /// Runs parts 0..parts-1 of `task` and returns when all are done: the first
    /// failed part's error, in part order.
    ///
    /// Upstream: `host_pool.zig:48  pub fn run`.
    ///
    /// # Errors
    /// [`Error::TooManyParts`] past [`MAX_PARTS`], a thread's [`Error::Io`], or
    /// the first failed part's [`Error::Part`].
    pub fn run(&self, parts: usize, task: Arc<dyn Task>) -> Result<(), Error> {
        self.run_with(parts, task, |shared, w| {
            let shared = shared.clone();
            std::thread::Builder::new()
                .spawn(move || work(shared, w))
                .map_err(Error::Io)
        })
    }

    /// [`run`](Pool::run) with an injectable thread start (the partial-spawn
    /// walk).
    ///
    /// Upstream: `host_pool.zig:58  fn runWith`.
    fn run_with(
        &self,
        parts: usize,
        task: Arc<dyn Task>,
        mut start: impl FnMut(&Arc<Shared>, usize) -> Result<JoinHandle<()>, Error>,
    ) -> Result<(), Error> {
        if parts == 0 {
            return Ok(());
        }
        if parts > MAX_PARTS {
            return Err(Error::TooManyParts);
        }
        self.calls.fetch_add(1, Ordering::Relaxed);
        let _call = self.shared.call.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut threads = self.threads.lock().unwrap_or_else(|e| e.into_inner());
            while threads.len() < parts - 1 {
                let w = threads.len();
                *self.shared.wakes[w].0.lock().unwrap_or_else(|e| e.into_inner()) = 0;
                threads.push(start(&self.shared, w)?);
            }
        }
        *self.shared.task.lock().unwrap_or_else(|e| e.into_inner()) = Some(task);
        for failed in &self.shared.failed[..parts] {
            *failed.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        self.shared.done.store(0, Ordering::Relaxed);
        self.shared.waking.store(0, Ordering::Relaxed);
        let generation = (self.shared.state.load(Ordering::Relaxed) >> 32).wrapping_add(1);
        self.shared
            .state
            .store(generation << 32 | (parts as u64) << 16, Ordering::Release);
        drain(&self.shared);
        let mut guard = self.shared.done_lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.shared.done.load(Ordering::Acquire) != parts as u32 {
            guard = self.shared.done_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        drop(guard);
        *self.shared.task.lock().unwrap_or_else(|e| e.into_inner()) = None;
        for failed in &self.shared.failed[..parts] {
            if let Some(err) = failed.lock().unwrap_or_else(|e| e.into_inner()).take() {
                return Err(Error::Part(err));
            }
        }
        Ok(())
    }
}

impl Default for Pool {
    fn default() -> Self {
        Pool::new()
    }
}

impl Drop for Pool {
    /// Wakes every worker to exit and joins them (upstream's `destroy`).
    fn drop(&mut self) {
        self.shared.stopping.store(true, Ordering::Release);
        let threads = self.threads.get_mut().expect("threads lock");
        for (lock, cv) in &self.shared.wakes[..threads.len()] {
            *lock.lock().unwrap_or_else(|e| e.into_inner()) += 1;
            cv.notify_one();
        }
        for thread in threads.drain(..) {
            // a panicking part is caught in `drain`; do not panic in Drop if a
            // worker still unwound by another path
            let _ = thread.join();
        }
    }
}

/// Claims and runs parts of the current call until none is left unclaimed.
///
/// Upstream: `host_pool.zig:85  fn drain`.
fn drain(shared: &Shared) {
    let mut s = shared.state.load(Ordering::Acquire);
    loop {
        let parts: u32 = ((s >> 16) & 0xffff) as u32;
        let part: u32 = (s & 0xffff) as u32;
        if part >= parts {
            return;
        }
        match shared
            .state
            .compare_exchange_weak(s, s + 1, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => {}
            Err(now) => {
                s = now;
                continue;
            }
        }
        if part + 1 < parts {
            wake_one(shared, parts - 1);
        }
        let task = {
            let slot = shared.task.lock().unwrap_or_else(|e| e.into_inner());
            slot.as_ref().expect("a task in a call").clone()
        };
        // Rust port addition: a panicking part is turned into an error so the
        // other parts keep running and the caller's wait still completes
        // (upstream tasks return errors and cannot panic).
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            task.run(part as usize)
        }))
        .unwrap_or_else(|_| {
            Err(Box::new(Error::Io(std::io::Error::other("a pool part panicked")))
                as Box<dyn std::error::Error + Send + Sync>)
        });
        *shared.failed[part as usize]
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = result.err();
        if shared.done.fetch_add(1, Ordering::AcqRel) + 1 == parts {
            let _guard = shared.done_lock.lock().unwrap_or_else(|e| e.into_inner());
            shared.done_cv.notify_all();
        }
        s = shared.state.load(Ordering::Acquire);
    }
}

/// Wakes the next parked worker: a call of quick parts stays mostly on the
/// caller, one of slow parts fans out.
///
/// Upstream: `host_pool.zig:103  fn wakeOne`.
fn wake_one(shared: &Shared, workers: u32) {
    let w = shared.waking.fetch_add(1, Ordering::Relaxed);
    if w >= workers {
        return;
    }
    let (lock, cv) = &shared.wakes[w as usize];
    *lock.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    cv.notify_one();
}

/// A worker: wait for a wake, then help drain the current call.
///
/// Upstream: `host_pool.zig:110  fn work`.
fn work(shared: Arc<Shared>, w: usize) {
    let (lock, cv) = &shared.wakes[w];
    let mut seen: u64 = 0;
    loop {
        let mut now = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *now == seen {
            now = cv.wait(now).unwrap_or_else(|e| e.into_inner());
        }
        seen = *now;
        drop(now);
        if shared.stopping.load(Ordering::Acquire) {
            return;
        }
        drain(&shared);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::{Duration, Instant};

    fn wait_flag(flag: &AtomicBool) -> Result<(), &'static str> {
        let before = Instant::now();
        while !flag.load(Ordering::Acquire) {
            if before.elapsed() > Duration::from_secs(5) {
                return Err("TestWorkerTimeout");
            }
            std::thread::yield_now();
        }
        Ok(())
    }

    /// Mirrors host_pool.zig:125: parts run once each across calls of changing
    /// size, and the first failed part's error wins.
    #[test]
    fn parts_run_once_each_across_calls_of_changing_size() {
        struct Job {
            hits: [AtomicU32; MAX_PARTS],
            fail_from: AtomicUsize,
        }
        impl Task for Job {
            fn run(&self, part: usize) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                self.hits[part].fetch_add(1, Ordering::Relaxed);
                let fail_from = self.fail_from.load(Ordering::Relaxed);
                if part >= fail_from {
                    return Err(if part == fail_from {
                        "First".into()
                    } else {
                        "Later".into()
                    });
                }
                Ok(())
            }
        }
        let job = Arc::new(Job {
            hits: std::array::from_fn(|_| AtomicU32::new(0)),
            fail_from: AtomicUsize::new(MAX_PARTS),
        });
        let p = Pool::new();
        let sizes = [4usize, 16, 1, 128, 16, 4];
        for n in sizes {
            p.run(n, job.clone()).expect("parts run");
        }
        assert_eq!(p.spawned(), 127);
        for (part, h) in job.hits.iter().enumerate() {
            let calls: u32 = sizes.iter().filter(|&&n| part < n).count() as u32;
            assert_eq!(h.load(Ordering::Relaxed), calls);
        }
        job.fail_from.store(5, Ordering::Relaxed);
        assert_eq!(
            p.run(64, job.clone()).unwrap_err().to_string(),
            "First",
            "the first failed part wins, not a later one"
        );
        p.run(5, job.clone()).expect("five parts");
        assert!(matches!(
            p.run(MAX_PARTS + 1, job),
            Err(Error::TooManyParts)
        ));
    }

    /// Mirrors host_pool.zig:165: a partial spawn failure leaves an idle owner
    /// reusable and destroyable.
    #[test]
    fn a_partial_spawn_failure_leaves_an_idle_owner_reusable() {
        struct Fail {
            calls: usize,
            most: usize,
        }
        impl Fail {
            fn start(&mut self, shared: &Arc<Shared>, w: usize) -> Result<JoinHandle<()>, Error> {
                self.calls += 1;
                if w == self.most {
                    return Err(Error::Io(std::io::Error::other("PlantedThreadFailure")));
                }
                let shared = shared.clone();
                std::thread::Builder::new()
                    .spawn(move || work(shared, w))
                    .map_err(Error::Io)
            }
        }
        struct Job {
            hits: AtomicU32,
        }
        impl Task for Job {
            fn run(&self, _: usize) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                self.hits.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        }
        let job = Arc::new(Job {
            hits: AtomicU32::new(0),
        });
        let p = Pool::new();
        let mut fail = Fail { calls: 0, most: 1 };
        assert!(matches!(
            p.run_with(4, job.clone(), |shared, w| fail.start(shared, w)),
            Err(Error::Io(_))
        ));
        assert_eq!(p.spawned(), 1);
        assert_eq!(fail.calls, 2);
        assert_eq!(job.hits.load(Ordering::Acquire), 0);
        p.run(2, job.clone()).expect("two parts");
        assert_eq!(job.hits.load(Ordering::Acquire), 2);
        fail.most = 3;
        assert!(matches!(
            p.run_with(8, job.clone(), |shared, w| fail.start(shared, w)),
            Err(Error::Io(_))
        ));
        assert_eq!(p.spawned(), 3);
        assert_eq!(job.hits.load(Ordering::Acquire), 2);
        p.run(4, job.clone()).expect("four parts");
        assert_eq!(job.hits.load(Ordering::Acquire), 6);
    }

    /// Mirrors host_pool.zig:203: overlapping callers serialize publication and
    /// drain before returning.
    #[test]
    fn overlapping_callers_serialize_publication_and_drain() {
        struct Job {
            p: Arc<Pool>,
            first: bool,
            release: Arc<AtomicBool>,
            entered: Arc<AtomicBool>,
            first_live: Arc<AtomicBool>,
            attempted: AtomicBool,
            crossed: AtomicBool,
            hits: [AtomicU32; 8],
            failure: Mutex<Option<String>>,
        }
        impl Task for Job {
            fn run(&self, i: usize) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                if self.first && i == 0 {
                    self.first_live.store(true, Ordering::Release);
                    self.entered.store(true, Ordering::Release);
                    wait_flag(&self.release)?;
                    self.first_live.store(false, Ordering::Release);
                } else if !self.first && self.first_live.load(Ordering::Acquire) {
                    self.crossed.store(true, Ordering::Release);
                }
                self.hits[i].fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        }
        impl Job {
            fn call(self: &Arc<Self>) {
                self.attempted.store(true, Ordering::Release);
                if let Err(e) = self.p.run(8, self.clone()) {
                    *self.failure.lock().expect("failure lock") = Some(e.to_string());
                }
            }
        }
        let p = Arc::new(Pool::new());
        let release = Arc::new(AtomicBool::new(false));
        let entered = Arc::new(AtomicBool::new(false));
        let first_live = Arc::new(AtomicBool::new(false));
        let first = Arc::new(Job {
            p: p.clone(),
            first: true,
            release: release.clone(),
            entered: entered.clone(),
            first_live: first_live.clone(),
            attempted: AtomicBool::new(false),
            crossed: AtomicBool::new(false),
            hits: std::array::from_fn(|_| AtomicU32::new(0)),
            failure: Mutex::new(None),
        });
        let second = Arc::new(Job {
            p: p.clone(),
            first: false,
            release: release.clone(),
            entered: entered.clone(),
            first_live: first_live.clone(),
            attempted: AtomicBool::new(false),
            crossed: AtomicBool::new(false),
            hits: std::array::from_fn(|_| AtomicU32::new(0)),
            failure: Mutex::new(None),
        });
        std::thread::scope(|scope| {
            let one = scope.spawn(|| first.call());
            wait_flag(&entered).expect("the first part entered");
            let two = scope.spawn(|| second.call());
            wait_flag(&second.attempted).expect("the second call attempted");
            for h in &second.hits {
                assert_eq!(h.load(Ordering::Acquire), 0);
            }
            release.store(true, Ordering::Release);
            one.join().expect("one");
            two.join().expect("two");
        });
        assert_eq!(*first.failure.lock().expect("failure lock"), None);
        assert_eq!(*second.failure.lock().expect("failure lock"), None);
        assert!(!second.crossed.load(Ordering::Acquire));
        for (a, b) in first.hits.iter().zip(&second.hits) {
            assert_eq!(a.load(Ordering::Acquire), 1);
            assert_eq!(b.load(Ordering::Acquire), 1);
        }
    }

    /// Mirrors host_pool.zig:267: every failed part finishes and delayed part
    /// zero keeps error precedence.
    #[test]
    fn every_failed_part_finishes_and_delayed_part_zero_wins() {
        struct Job {
            last: AtomicBool,
            hits: [AtomicU32; 4],
            fail: AtomicBool,
        }
        impl Task for Job {
            fn run(&self, i: usize) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                let fail = self.fail.load(Ordering::Relaxed);
                if fail && i == 0 {
                    wait_flag(&self.last)?;
                }
                self.hits[i].fetch_add(1, Ordering::Relaxed);
                if fail {
                    if i == 3 {
                        self.last.store(true, Ordering::Release);
                    }
                    return Err(if i == 0 { "FirstPart" } else { "LaterPart" }.into());
                }
                Ok(())
            }
        }
        let p = Pool::new();
        let job = Arc::new(Job {
            last: AtomicBool::new(false),
            hits: std::array::from_fn(|_| AtomicU32::new(0)),
            fail: AtomicBool::new(true),
        });
        assert_eq!(p.run(4, job.clone()).unwrap_err().to_string(), "FirstPart");
        for h in &job.hits {
            assert_eq!(h.load(Ordering::Acquire), 1);
        }
        job.fail.store(false, Ordering::Relaxed);
        p.run(4, job.clone()).expect("four parts");
        for h in &job.hits {
            assert_eq!(h.load(Ordering::Acquire), 2);
        }
    }

    /// Mirrors host_pool.zig:294 without its allocation-failure half (Rust
    /// allocation failure aborts): empty and oversized calls leave no worker
    /// ownership.
    #[test]
    fn empty_and_oversized_calls_leave_no_worker_ownership() {
        struct Unused;
        impl Task for Unused {
            fn run(&self, _: usize) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                Err("TaskMustNotRun".into())
            }
        }
        let p = Pool::new();
        let task = Arc::new(Unused);
        p.run(0, task.clone()).expect("no parts");
        assert!(matches!(
            p.run(MAX_PARTS + 1, task),
            Err(Error::TooManyParts)
        ));
        assert_eq!(p.spawned(), 0);
        assert_eq!(p.shared.state.load(Ordering::Acquire), 0);
    }
    /// Port-added: a panicking part becomes the call's error, does not hang
    /// the other parts or later calls, and workers exit cleanly on drop.
    #[test]
    fn panicking_part_is_reported_and_pool_stays_usable() {
        struct Boom;
        impl Task for Boom {
            fn run(&self, part: usize) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                if part == 1 {
                    panic!("part one exploded");
                }
                std::thread::sleep(Duration::from_millis(5));
                Ok(())
            }
        }
        struct Ok0;
        impl Task for Ok0 {
            fn run(&self, _part: usize) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                Ok(())
            }
        }
        let p = Pool::new();
        let err = p.run(4, Arc::new(Boom)).expect_err("panicking part fails");
        assert!(matches!(err, Error::Part(_)), "got {err:?}");
        p.run(4, Arc::new(Ok0)).expect("pool reusable after panic");
    }
}
