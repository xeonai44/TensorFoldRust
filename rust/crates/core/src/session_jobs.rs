//! Parks and restores off the round: a tier thread runs each job's file I/O
//! until the plan settles it (`Store.settle`).
//!
//! Port of `zig/src/sessions/jobs.zig` (149 lines): the job's shared state, its
//! payload and the runner's inline path. Tranche 1 adds the typed error
//! carrier, monotonic `Instant` timing and owned park/restore task payloads
//! for the store's pending queue; the optional tier thread still follows (the
//! Disk is shared between the store and the thread upstream by a raw pointer,
//! whose Rust ownership needs its own decision -- ADR-070).

use crate::session_disk::{Blob, Disk, Error as DiskError, Extent, OwnedBlob, Restored, WriteSrc};
use crate::session_disk_pages::ReadSink;
use crate::session_pagestore::PageStore;
use crate::session_pool::Family;
use crate::session_prefix::Digest;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// What a job does.
///
/// Upstream: `jobs.zig:8  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Park,
    Restore,
}

/// A job's life.
///
/// Upstream: `jobs.zig:9  pub const State`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum State {
    Queued = 0,
    Running = 1,
    Done = 2,
    Failed = 3,
}

impl State {
    fn of(code: u8) -> State {
        match code {
            1 => State::Running,
            2 => State::Done,
            3 => State::Failed,
            _ => State::Queued,
        }
    }
}

/// A job's typed refusal: the original disk error classified without keeping
/// non-`Clone` OS handles, plus the textual carrier the port's inline walks
/// used before the typed carrier landed.
///
/// Upstream: `jobs.zig:16  err: ?anyerror`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobError {
    NoBase,
    FileNotFound,
    Namespace(String),
    Io(String),
    BadStaging,
    PageTooLarge,
    BadHeader,
    HeaderTooLarge,
    Truncated,
    HasDependents,
    Lane(String),
    Foreign,
    UnsupportedSessionVersion,
    ChecksumMismatch,
    /// A refusal that only has its text (the legacy `finish` path and other
    /// job-level messages).
    Other(String),
}

impl From<&DiskError> for JobError {
    fn from(e: &DiskError) -> JobError {
        match e {
            DiskError::NoBase => JobError::NoBase,
            DiskError::FileNotFound => JobError::FileNotFound,
            DiskError::Namespace(e) => JobError::Namespace(e.to_string()),
            DiskError::Io(e) => JobError::Io(e.to_string()),
            DiskError::BadStaging => JobError::BadStaging,
            DiskError::PageTooLarge => JobError::PageTooLarge,
            DiskError::BadHeader => JobError::BadHeader,
            DiskError::HeaderTooLarge => JobError::HeaderTooLarge,
            DiskError::Truncated => JobError::Truncated,
            DiskError::HasDependents => JobError::HasDependents,
            DiskError::Lane(e) => JobError::Lane(e.to_string()),
            DiskError::Foreign => JobError::Foreign,
            DiskError::UnsupportedSessionVersion => JobError::UnsupportedSessionVersion,
            DiskError::ChecksumMismatch => JobError::ChecksumMismatch,
        }
    }
}

impl From<DiskError> for JobError {
    fn from(e: DiskError) -> JobError {
        JobError::from(&e)
    }
}

impl From<String> for JobError {
    fn from(s: String) -> JobError {
        JobError::Other(s)
    }
}

impl From<&str> for JobError {
    fn from(s: &str) -> JobError {
        JobError::Other(s.to_string())
    }
}

impl std::fmt::Display for JobError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            JobError::NoBase => f.write_str("NoBase"),
            JobError::FileNotFound => f.write_str("FileNotFound"),
            JobError::Namespace(e) => f.write_str(e),
            JobError::Io(e) => f.write_str(e),
            JobError::BadStaging => f.write_str("BadStaging"),
            JobError::PageTooLarge => f.write_str("PageTooLarge"),
            JobError::BadHeader => f.write_str("BadHeader"),
            JobError::HeaderTooLarge => f.write_str("HeaderTooLarge"),
            JobError::Truncated => f.write_str("Truncated"),
            JobError::HasDependents => f.write_str("HasDependents"),
            JobError::Lane(e) => f.write_str(e),
            JobError::Foreign => f.write_str("Foreign"),
            JobError::UnsupportedSessionVersion => f.write_str("UnsupportedSessionVersion"),
            JobError::ChecksumMismatch => f.write_str("ChecksumMismatch"),
            JobError::Other(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for JobError {}

/// The state a store thread and the tier thread share: the job's life, its
/// first error and its timings.
///
/// Upstream: `Job`'s `state`, `err`, `started_ns`, `elapsed_ns` and `size`
/// fields (the `anyerror` becomes [`JobError`]; the monotonic i96 becomes u64
/// nanoseconds, with the live path timed by [`Instant`]).
#[derive(Debug, Default)]
pub struct JobState {
    state: AtomicU8,
    err: Mutex<Option<JobError>>,
    started_ns: AtomicU64,
    started: Mutex<Option<Instant>>,
    elapsed_ns: AtomicU64,
    /// The park's written size.
    size: AtomicU64,
}

impl JobState {
    /// A queued job.
    ///
    /// Upstream: the fields' defaults (`jobs.zig:15`).
    pub fn new() -> JobState {
        JobState::default()
    }

    /// Whether the job has finished (well or failed).
    ///
    /// Upstream: `jobs.zig:35  pub fn done`.
    pub fn done(&self) -> bool {
        matches!(self.state(), State::Done | State::Failed)
    }

    /// The job's current state.
    pub fn state(&self) -> State {
        State::of(self.state.load(Ordering::Acquire))
    }

    /// Marks the job running at an explicit `started_ns` (the deterministic
    /// clock the port's walk uses).
    ///
    /// Upstream: `jobs.zig:56  fn run`'s start.
    pub fn start(&self, started_ns: u64) {
        self.started_ns.store(started_ns, Ordering::Relaxed);
        *self.started.lock().expect("job start lock") = None;
        self.state.store(State::Running as u8, Ordering::Release);
    }

    /// Marks the job running at the monotonic instant `started`.
    ///
    /// Upstream: `jobs.zig:56  fn run`'s start (`Io.Clock.awake.now`).
    pub fn start_instant(&self, started: Instant) {
        *self.started.lock().expect("job start lock") = Some(started);
        self.state.store(State::Running as u8, Ordering::Release);
    }

    fn record(&self, err: Option<JobError>, size: u64, elapsed_ns: u64) {
        let failed = err.is_some();
        if let Some(e) = err {
            let mut slot = self.err.lock().expect("job error lock");
            if slot.is_none() {
                *slot = Some(e);
            }
        }
        self.size.store(size, Ordering::Relaxed);
        self.elapsed_ns.store(elapsed_ns, Ordering::Relaxed);
        self.state.store(
            if failed { State::Failed as u8 } else { State::Done as u8 },
            Ordering::Release,
        );
    }

    /// Marks the job finished at an explicit `now_ns`: its error (the first
    /// kept, as text through the legacy carrier) and the park's size.
    ///
    /// Upstream: `jobs.zig:66  fn run`'s end.
    pub fn finish(&self, err: Option<String>, size: u64, now_ns: u64) {
        let started = self.started_ns.load(Ordering::Relaxed);
        self.record(
            err.map(JobError::Other),
            size,
            now_ns.saturating_sub(started),
        );
    }

    /// Marks the job finished at an explicit `now_ns` with a typed error.
    ///
    /// Upstream: `jobs.zig:66  fn run`'s end.
    pub fn finish_error(&self, err: Option<JobError>, size: u64, now_ns: u64) {
        let started = self.started_ns.load(Ordering::Relaxed);
        self.record(err, size, now_ns.saturating_sub(started));
    }

    /// Marks the job finished at `now`: its typed error (the first kept), the
    /// park's size and the monotonic elapsed nanoseconds.
    ///
    /// Upstream: `jobs.zig:65  j.elapsed_ns = Io.Clock.awake.now(io) - t0`.
    pub fn finish_instant(&self, err: Option<JobError>, size: u64, now: Instant) {
        let started = *self.started.lock().expect("job start lock");
        let elapsed = started.map_or(0, |t0| {
            u64::try_from(now.saturating_duration_since(t0).as_nanos()).unwrap_or(u64::MAX)
        });
        self.record(err, size, elapsed);
    }

    /// The first error, typed, if any.
    pub fn error(&self) -> Option<JobError> {
        self.err.lock().expect("job error lock").clone()
    }

    /// The first error's text, if any (the port's original accessor).
    pub fn err(&self) -> Option<String> {
        self.error().map(|e| e.to_string())
    }

    /// The park's written size.
    pub fn size(&self) -> u64 {
        self.size.load(Ordering::Relaxed)
    }

    /// The job's run time in nanoseconds.
    pub fn elapsed_ns(&self) -> u64 {
        self.elapsed_ns.load(Ordering::Relaxed)
    }
}

/// An owned park payload: every buffer the job writes, with the store's page
/// store and families supplied when it runs. Upstream's `Job` owns these
/// buffers and borrows them into its `WriteSrc` (`store.zig:295` beginPark);
/// the port keeps them together so a deferred job borrows nothing from the
/// store that queues it.
#[derive(Clone, Debug, Default)]
pub struct ParkTask {
    /// The store's entry.
    pub entry: u32,
    pub key: Digest,
    /// The delta base and the first page this file leads with.
    pub base: Option<Digest>,
    pub tag: u32,
    /// The entry's content kind (upstream `WriteSrc.kind`).
    pub kind: u32,
    pub page: u32,
    pub pos: u64,
    pub first_page: u32,
    pub npages: u32,
    /// The entry's ids, all `pos` of them; the source slices from
    /// `first_page * page`.
    pub ids: Vec<i32>,
    /// Per family: this rank's family-tensor pages from `first_page`.
    pub lists: Vec<Vec<u32>>,
    pub blobs: Vec<OwnedBlob>,
    pub fence: u64,
    pub measure: u64,
}

impl ParkTask {
    /// Builds the upstream `WriteSrc` over this owned payload and hands it to
    /// `f`; the blob and page reference lists stay alive for the call.
    fn with_src<R>(
        &self,
        store: &mut dyn PageStore,
        families: &[Family<'_>],
        f: impl FnOnce(&mut WriteSrc<'_>) -> R,
    ) -> R {
        let page_refs: Vec<&[u32]> = self.lists.iter().map(Vec::as_slice).collect();
        let blob_refs: Vec<Blob<'_>> = self
            .blobs
            .iter()
            .map(|b| Blob { name: &b.name, bytes: &b.bytes })
            .collect();
        let off = self.first_page as usize * self.page as usize;
        let mut src = WriteSrc {
            key: self.key,
            base: self.base,
            tag: self.tag,
            kind: self.kind,
            page: self.page,
            pos: self.pos,
            first_page: self.first_page,
            npages: self.npages,
            ids: &self.ids[off..],
            store,
            fence: self.fence,
            families,
            pages: &page_refs,
            blobs: &blob_refs,
            measure: self.measure,
        };
        f(&mut src)
    }

    /// Streams the park's file to the tier.
    ///
    /// Upstream: `jobs.zig:59  d.writeFile(&j.src)`.
    ///
    /// # Errors
    /// The disk's plan, page-store or lane refusal.
    pub fn write(
        &self,
        disk: &mut Disk<'_>,
        store: &mut dyn PageStore,
        families: &[Family<'_>],
    ) -> Result<u64, DiskError> {
        self.with_src(store, families, |src| disk.write_file(src))
    }

    /// Records the written file in the disk index (the settle-point register).
    ///
    /// Upstream: `store.zig:332  d.register(&j.src, j.size)`.
    ///
    /// # Errors
    /// As [`Disk::register`].
    pub fn register(
        &self,
        disk: &mut Disk<'_>,
        size: u64,
        store: &mut dyn PageStore,
        families: &[Family<'_>],
    ) -> Result<u32, DiskError> {
        self.with_src(store, families, |src| disk.register(src, size))
    }
}

/// An owned restore payload: the extents to read and the slot's per-family
/// page lists. Upstream's restore `Job` (`store.zig:223` beginRestore) owns
/// these beside its `ReadSink`; the port keeps the sink out of the queued
/// payload and builds it at run time.
#[derive(Clone, Debug, Default)]
pub struct RestoreTask {
    /// The store's entry.
    pub entry: u32,
    /// The slot it fills.
    pub slot: u32,
    /// Files base first.
    pub extents: Vec<Extent>,
    /// Per family: the slot's family-tensor pages for logical pages
    /// `[0, npages)`.
    pub lists: Vec<Vec<u32>>,
}

impl RestoreTask {
    /// Every extent read into the sink, the last one's blobs kept, then the
    /// sink published.
    ///
    /// Upstream: `jobs.zig:69  fn restore`.
    ///
    /// # Errors
    /// The disk's read refusal or the page store's publish refusal.
    pub fn read(
        &self,
        disk: &mut Disk<'_>,
        store: &mut dyn PageStore,
        families: &[Family<'_>],
        page: u32,
        world: u32,
        rank: u32,
    ) -> Result<Option<Restored>, DiskError> {
        let refs: Vec<&[u32]> = self.lists.iter().map(Vec::as_slice).collect();
        let mut sink = ReadSink { store, families, page, world, rank, pages: &refs };
        let mut restored = None;
        for (i, e) in self.extents.iter().enumerate() {
            let last = i + 1 == self.extents.len();
            let r = disk.read_file(*e, &mut sink, last)?;
            if last {
                restored = r;
            }
        }
        sink.store
            .publish()
            .map_err(|e| DiskError::Io(std::io::Error::other(e)))?;
        Ok(restored)
    }
}

/// A queued job's owned payload.
///
/// Upstream: the `Job` payload fields (`jobs.zig:11`); the inline path keeps
/// using the borrowed legacy fields below, while store jobs use these owned
/// tasks.
#[derive(Clone, Debug)]
pub enum Task {
    Park(ParkTask),
    Restore(RestoreTask),
}

/// One park or restore: its shared state and the payload the runner executes.
///
/// Upstream: `jobs.zig:11  pub const Job` (the payload's self-referential
/// buffers are owned as [`Task`] here; the legacy inline fields keep the
/// borrowed runner path working).
pub struct Job<'a> {
    pub state: JobState,
    pub kind: Kind,
    /// The store's entry.
    pub entry: u32,
    /// Park: the file to write (its buffers the caller keeps alive).
    pub src: Option<WriteSrc<'a>>,
    /// Park: the written size.
    pub size: u64,
    /// Restore: files base first, the sink, the bounded state read.
    pub extents: Vec<Extent>,
    pub sink: Option<ReadSink<'a>>,
    pub restored: Option<Restored>,
    /// Restore: the slot it fills.
    pub slot: u32,
    /// Pool pages the job holds until settled.
    pub held: Vec<u32>,
    /// Owned buffers.
    pub ids: Vec<i32>,
    pub lists: Vec<Vec<u32>>,
    pub blobs: Vec<OwnedBlob>,
    /// Owned task payload when the job is queued by the store.
    pub task: Option<Task>,
}

impl Default for Job<'_> {
    fn default() -> Self {
        Job {
            state: JobState::new(),
            kind: Kind::Park,
            entry: 0,
            src: None,
            size: 0,
            extents: Vec::new(),
            sink: None,
            restored: None,
            slot: 0,
            held: Vec::new(),
            ids: Vec::new(),
            lists: Vec::new(),
            blobs: Vec::new(),
            task: None,
        }
    }
}

impl Job<'_> {
    /// Runs the job's file I/O now, recording its outcome.
    ///
    /// Upstream: `jobs.zig:55  fn run`.
    ///
    /// # Errors
    /// The disk's or the sink's refusal.
    pub fn run(&mut self, disk: &mut Disk<'_>) -> Result<(), DiskError> {
        let t0 = Instant::now();
        self.state.start_instant(t0);
        let result = match self.kind {
            Kind::Park => match &mut self.src {
                Some(src) => disk.write_file(src).map(|n| {
                    self.size = n;
                }),
                None => Err(DiskError::BadHeader),
            },
            Kind::Restore => self.restore(disk),
        };
        self.state.finish_instant(
            result.as_ref().err().map(JobError::from),
            self.size,
            Instant::now(),
        );
        result
    }

    /// Runs an owned [`Task`] against the store's page store and families now,
    /// recording the same life, size, restored state and monotonic timing.
    ///
    /// Upstream: `jobs.zig:55  fn run` (the store thread hands the job its
    /// disk, store and family layout at run time here).
    ///
    /// # Errors
    /// The disk's, the page store's or the payload's refusal.
    pub fn run_task(
        &mut self,
        disk: &mut Disk<'_>,
        store: &mut dyn PageStore,
        families: &[Family<'_>],
        page: u32,
        world: u32,
        rank: u32,
    ) -> Result<(), DiskError> {
        let t0 = Instant::now();
        self.state.start_instant(t0);
        let result = match self.task.as_ref() {
            Some(Task::Park(task)) => match task.write(disk, store, families) {
                Ok(n) => {
                    self.size = n;
                    Ok(())
                }
                Err(e) => Err(e),
            },
            Some(Task::Restore(task)) => match task.read(disk, store, families, page, world, rank) {
                Ok(restored) => {
                    self.restored = restored;
                    Ok(())
                }
                Err(e) => Err(e),
            },
            None => Err(DiskError::BadHeader),
        };
        self.state.finish_instant(
            result.as_ref().err().map(JobError::from),
            self.size,
            Instant::now(),
        );
        result
    }

    /// Every extent read into the sink, the last one's blobs kept, then the sink published.
    ///
    /// Upstream: `jobs.zig:69  fn restore`.
    fn restore(&mut self, disk: &mut Disk<'_>) -> Result<(), DiskError> {
        let sink = self.sink.as_mut().ok_or(DiskError::BadHeader)?;
        let mut restored = None;
        for (i, e) in self.extents.iter().enumerate() {
            let last = i + 1 == self.extents.len();
            let r = disk.read_file(*e, sink, last)?;
            if last {
                restored = r;
            }
        }
        sink.store
            .publish()
            .map_err(|e| DiskError::Io(std::io::Error::other(e)))?;
        self.restored = restored;
        Ok(())
    }
}

/// The tier runner: jobs run inline on the caller's thread (`async_io` off).
///
/// Upstream: `jobs.zig:81  pub const Runner` (its optional thread follows).
#[derive(Default)]
pub struct Runner;

impl Runner {
    /// A runner with no tier thread.
    ///
    /// Upstream: `jobs.zig:93  pub fn init`.
    pub fn init() -> Runner {
        Runner
    }

    /// Runs a job now.
    ///
    /// Upstream: `jobs.zig:114  pub fn submit` (the null-thread path; the
    /// threaded path follows with the Disk sharing).
    ///
    /// # Errors
    /// The job's refusal.
    pub fn submit(&self, disk: &mut Disk<'_>, job: &mut Job<'_>) -> Result<(), DiskError> {
        job.run(disk)
    }

    /// Waits for a job: an inline one is already done.
    ///
    /// Upstream: `jobs.zig:127  pub fn wait`.
    pub fn wait(&self, _job: &Job<'_>) {}

    /// Stops the tier thread (none inline).
    ///
    /// Upstream: `jobs.zig:103  pub fn deinit`.
    pub fn deinit(self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// The port adds this walk: a job runs to done or failed, keeps its first
    /// error, and records its size and elapsed time.
    #[test]
    fn a_job_runs_to_done_or_failed_and_keeps_its_first_error() {
        let j = JobState::new();
        assert_eq!(j.state(), State::Queued);
        assert!(!j.done());
        j.start(100);
        assert_eq!(j.state(), State::Running);
        j.finish(Some("BadHeader".to_string()), 4096, 250);
        assert!(j.done());
        assert_eq!(j.state(), State::Failed);
        assert_eq!(j.elapsed_ns(), 150);
        assert_eq!(j.size(), 4096);
        // a second finish keeps the first error
        j.finish(Some("Truncated".to_string()), 0, 300);
        assert_eq!(j.err(), Some("BadHeader".to_string()));

        let k = JobState::new();
        k.start(10);
        k.finish(None, 512, 20);
        assert!(k.done());
        assert_eq!(k.state(), State::Done);
        assert!(k.err().is_none());
        assert_eq!(k.elapsed_ns(), 10);
    }

    /// The port adds this walk: the typed error carrier classifies a disk
    /// error, keeps the first error, and Instant timing is monotonic.
    #[test]
    fn a_job_state_keeps_a_typed_error_and_uses_instant_timing() {
        let j = JobState::new();
        let t0 = Instant::now();
        j.start_instant(t0);
        assert_eq!(j.state(), State::Running);
        j.finish_instant(
            Some(JobError::from(DiskError::Truncated)),
            64,
            t0 + Duration::from_nanos(250),
        );
        assert_eq!(j.state(), State::Failed);
        assert_eq!(j.error(), Some(JobError::Truncated));
        assert_eq!(j.err(), Some("Truncated".to_string()));
        assert_eq!(j.elapsed_ns(), 250);
        // a later finish does not replace the first error
        j.finish_instant(
            Some(JobError::from(DiskError::BadHeader)),
            0,
            t0 + Duration::from_nanos(999),
        );
        assert_eq!(j.error(), Some(JobError::Truncated));
        assert_eq!(j.err(), Some("Truncated".to_string()));
        // the explicit clock still retains the first error too
        let k = JobState::new();
        k.start(0);
        k.finish_error(Some(JobError::Io("first".to_string())), 1, 5);
        k.finish_error(Some(JobError::NoBase), 2, 9);
        assert_eq!(k.error(), Some(JobError::Io("first".to_string())));
        assert_eq!(k.err(), Some("first".to_string()));
        assert_eq!(JobError::from(DiskError::BadHeader), JobError::BadHeader);
        assert_eq!(JobError::from("synthetic".to_string()), JobError::Other("synthetic".to_string()));
    }

    /// The port adds this walk: the inline runner parks an entry and reads it
    /// back as a restore job.
    #[test]
    fn the_inline_runner_parks_and_restores_a_job() {
        use crate::session_disk::{Blob, Extent, Options};
        use crate::session_pagestore::{Error as StoreError, PageStore};
        struct NoStore;
        impl PageStore for NoStore {
            fn read(&mut self, _fam: u32, _pages: &[u32], _dst: &mut [u8]) -> Result<(), StoreError> {
                Ok(())
            }
            fn write(&mut self, _fam: u32, _pages: &[u32], _src: &[u8]) -> Result<(), StoreError> {
                Ok(())
            }
            fn copy_page(&mut self, _fam: u32, _src: u32, _dst: u32) -> Result<(), StoreError> {
                Ok(())
            }
            fn fence(&mut self) -> Result<u64, StoreError> {
                Ok(0)
            }
            fn wait_fence(&mut self, _token: u64) -> Result<(), StoreError> {
                Ok(())
            }
            fn publish(&mut self) -> Result<(), StoreError> {
                Ok(())
            }
        }
        let mut store = NoStore;
        let root = std::env::temp_dir().join(format!("tf-jobs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let mut d = Disk::open(Options { root: &root_text, world: 1, ..Options::default() }).unwrap();
        let ids = [1i32, 2];
        let mut park = Job {
            kind: Kind::Park,
            src: Some(WriteSrc {
                key: [3; 16],
                base: None,
                tag: 0,
                kind: 0,
                page: 256,
                pos: 2,
                first_page: 0,
                npages: 2,
                ids: &ids,
                store: &mut store,
                fence: 0,
                families: &[],
                pages: &[],
                blobs: &[Blob { name: "taps", bytes: &[9; 4] }],
                measure: 0,
            }),
            ..Job::default()
        };
        let r = Runner::init();
        r.submit(&mut d, &mut park).unwrap();
        assert!(park.state.done());
        assert_eq!(park.state.state(), State::Done);
        assert!(park.size > 0);
        let mut sink_store = NoStore;
        let sink = ReadSink {
            store: &mut sink_store,
            families: &[],
            page: 256,
            world: 1,
            rank: 0,
            pages: &[],
        };
        let mut back = Job {
            kind: Kind::Restore,
            extents: vec![Extent { key: [3; 16], first_page: 0, lo: 0, hi: 2 }],
            sink: Some(sink),
            ..Job::default()
        };
        r.submit(&mut d, &mut back).unwrap();
        assert_eq!(
            back.restored.as_ref().unwrap().blobs.as_slice(),
            &[OwnedBlob { name: "taps".into(), bytes: vec![9; 4] }][..]
        );
        r.wait(&back);
        r.deinit();
        drop(d);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The port adds this walk: an owned park task writes and registers its
    /// file and an owned restore task reads its blob back through `run_task`.
    #[test]
    fn owned_tasks_run_through_the_job() {
        use crate::session_disk::Options;
        use crate::session_pagestore::Error as StoreError;
        struct NoStore;
        impl PageStore for NoStore {
            fn read(&mut self, _fam: u32, _pages: &[u32], _dst: &mut [u8]) -> Result<(), StoreError> {
                Ok(())
            }
            fn write(&mut self, _fam: u32, _pages: &[u32], _src: &[u8]) -> Result<(), StoreError> {
                Ok(())
            }
            fn copy_page(&mut self, _fam: u32, _src: u32, _dst: u32) -> Result<(), StoreError> {
                Ok(())
            }
            fn fence(&mut self) -> Result<u64, StoreError> {
                Ok(0)
            }
            fn wait_fence(&mut self, _token: u64) -> Result<(), StoreError> {
                Ok(())
            }
            fn publish(&mut self) -> Result<(), StoreError> {
                Ok(())
            }
        }
        let mut store = NoStore;
        let root = std::env::temp_dir().join(format!("tf-jobs-task-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let mut d = Disk::open(Options { root: &root_text, world: 1, ..Options::default() }).unwrap();
        let task = ParkTask {
            entry: 7,
            key: [5; 16],
            base: None,
            tag: 0,
            kind: 0,
            page: 256,
            pos: 2,
            first_page: 0,
            npages: 2,
            ids: vec![1, 2],
            lists: Vec::new(),
            blobs: vec![OwnedBlob { name: "taps".into(), bytes: vec![4, 5, 6] }],
            fence: 0,
            measure: 0,
        };
        let mut park = Job {
            kind: Kind::Park,
            entry: 7,
            task: Some(Task::Park(task)),
            ..Job::default()
        };
        park.run_task(&mut d, &mut store, &[], 256, 1, 0).unwrap();
        assert_eq!(park.state.state(), State::Done);
        assert!(park.size > 0);
        match park.task.as_ref() {
            Some(Task::Park(task)) => {
                task.register(&mut d, park.size, &mut store, &[]).unwrap();
            }
            _ => panic!("park task"),
        }
        let restore = RestoreTask {
            entry: 7,
            slot: 0,
            extents: vec![Extent { key: [5; 16], first_page: 0, lo: 0, hi: 2 }],
            lists: Vec::new(),
        };
        let mut back = Job {
            kind: Kind::Restore,
            entry: 7,
            task: Some(Task::Restore(restore)),
            ..Job::default()
        };
        back.run_task(&mut d, &mut store, &[], 256, 1, 0).unwrap();
        assert_eq!(
            back.restored.as_ref().unwrap().blobs,
            vec![OwnedBlob { name: "taps".into(), bytes: vec![4, 5, 6] }]
        );
        drop(d);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
