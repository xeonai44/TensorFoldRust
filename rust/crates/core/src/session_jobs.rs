//! Parks and restores off the round: a tier thread runs each job's file I/O
//! until the plan settles it (`Store.settle`).
//!
//! Port of `zig/src/sessions/jobs.zig` (149 lines): the job's shared state, its
//! payload and the runner's inline path. Tranche 1 adds the typed error
//! carrier, monotonic `Instant` timing and owned park/restore task payloads
//! for the store's pending queue; the optional tier thread still follows (the
//! Disk is shared between the store and the thread upstream by a raw pointer,
//! whose Rust ownership needs its own decision -- ADR-070).

use crate::session_disk::{Blob, Disk, DiskIo, Error as DiskError, Extent, OwnedBlob, Restored, WriteSrc};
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
    MissingLogicalCharge,
    NotParkable,
    BadChain,
    Lane(String),
    Foreign,
    UnsupportedSessionVersion,
    ChecksumMismatch,
    /// The borrowed inline runner was handed an owned store task; run it
    /// through [`Job::run_task`]/[`Runner::submit_task`] with a page store.
    TaskNeedsStore,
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
            DiskError::MissingLogicalCharge => JobError::MissingLogicalCharge,
            DiskError::NotParkable => JobError::NotParkable,
            DiskError::BadChain => JobError::BadChain,
            DiskError::Lane(e) => JobError::Lane(e.to_string()),
            DiskError::Foreign => JobError::Foreign,
            DiskError::UnsupportedSessionVersion => JobError::UnsupportedSessionVersion,
            DiskError::ChecksumMismatch => JobError::ChecksumMismatch,
            DiskError::TaskNeedsStore => JobError::TaskNeedsStore,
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
            JobError::MissingLogicalCharge => f.write_str("MissingLogicalCharge"),
            JobError::NotParkable => f.write_str("NotParkable"),
            JobError::BadChain => f.write_str("BadChain"),
            JobError::Lane(e) => f.write_str(e),
            JobError::Foreign => f.write_str("Foreign"),
            JobError::UnsupportedSessionVersion => f.write_str("UnsupportedSessionVersion"),
            JobError::ChecksumMismatch => f.write_str("ChecksumMismatch"),
            JobError::TaskNeedsStore => f.write_str("TaskNeedsStore"),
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
/// Which clock a running job was started on; one active clock at a time.
#[derive(Clone, Copy, Debug, Default)]
enum StartClock {
    /// No `start` call was recorded.
    #[default]
    Unset,
    /// The deterministic explicit-nanosecond clock.
    Explicit(u64),
    /// The monotonic instant clock.
    Instant(Instant),
}

#[derive(Debug, Default)]
pub struct JobState {
    state: AtomicU8,
    err: Mutex<Option<JobError>>,
    clock: Mutex<StartClock>,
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
    /// clock the port's walk uses), replacing any instant start. A finished
    /// job is not revived.
    ///
    /// Upstream: `jobs.zig:56  fn run`'s start.
    pub fn start(&self, started_ns: u64) {
        if self.done() {
            return;
        }
        *self.clock.lock().expect("job start lock") = StartClock::Explicit(started_ns);
        self.state.store(State::Running as u8, Ordering::Release);
    }

    /// Marks the job running at the monotonic instant `started`, replacing any
    /// explicit start. A finished job is not revived.
    ///
    /// Upstream: `jobs.zig:56  fn run`'s start (`Io.Clock.awake.now`).
    pub fn start_instant(&self, started: Instant) {
        if self.done() {
            return;
        }
        *self.clock.lock().expect("job start lock") = StartClock::Instant(started);
        self.state.store(State::Running as u8, Ordering::Release);
    }

    /// Records the first terminal transition only: once `Done` or `Failed`,
    /// later calls leave the state, error, size and elapsed time untouched so
    /// the kept first error always agrees with the state.
    fn record(&self, err: Option<JobError>, size: u64, elapsed_ns: u64) {
        let failed = err.is_some();
        let mut slot = self.err.lock().expect("job error lock");
        if matches!(self.state(), State::Done | State::Failed) {
            return;
        }
        if let Some(e) = err
            && slot.is_none()
        {
            *slot = Some(e);
        }
        self.size.store(size, Ordering::Relaxed);
        self.elapsed_ns.store(elapsed_ns, Ordering::Relaxed);
        self.state.store(
            if failed { State::Failed as u8 } else { State::Done as u8 },
            Ordering::Release,
        );
    }

    fn elapsed_explicit(&self, now_ns: u64) -> u64 {
        match *self.clock.lock().expect("job start lock") {
            StartClock::Explicit(started) => now_ns.saturating_sub(started),
            // no start or a mismatched clock: never derive a bogus huge span
            StartClock::Unset | StartClock::Instant(_) => 0,
        }
    }

    fn elapsed_instant(&self, now: Instant) -> u64 {
        match *self.clock.lock().expect("job start lock") {
            StartClock::Instant(started) => {
                u64::try_from(now.saturating_duration_since(started).as_nanos()).unwrap_or(u64::MAX)
            }
            // no start or a mismatched clock: never derive a bogus huge span
            StartClock::Unset | StartClock::Explicit(_) => 0,
        }
    }

    /// Marks the job finished at an explicit `now_ns`: its error (the first
    /// kept, as text through the legacy carrier) and the park's size.
    ///
    /// Upstream: `jobs.zig:66  fn run`'s end.
    pub fn finish(&self, err: Option<String>, size: u64, now_ns: u64) {
        let elapsed = self.elapsed_explicit(now_ns);
        self.record(err.map(JobError::Other), size, elapsed);
    }

    /// Marks the job finished at an explicit `now_ns` with a typed error.
    ///
    /// Upstream: `jobs.zig:66  fn run`'s end.
    pub fn finish_error(&self, err: Option<JobError>, size: u64, now_ns: u64) {
        let elapsed = self.elapsed_explicit(now_ns);
        self.record(err, size, elapsed);
    }

    /// Marks the job finished at `now`: its typed error (the first kept), the
    /// park's size and the monotonic elapsed nanoseconds.
    ///
    /// Upstream: `jobs.zig:65  j.elapsed_ns = Io.Clock.awake.now(io) - t0`.
    pub fn finish_instant(&self, err: Option<JobError>, size: u64, now: Instant) {
        let elapsed = self.elapsed_instant(now);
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
    /// Disk record id of `base` held while this park is unsettled (released
    /// exactly once by record id, never by re-looking up the key).
    pub base_hold: Option<u32>,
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

    /// Streams the park's file through a sendable [`DiskIo`] handle (the
    /// Phase A worker-facing half; the page store is still supplied by the
    /// round thread, ADR-413).
    ///
    /// # Errors
    /// As [`ParkTask::write`].
    pub fn write_io(
        &self,
        io: &DiskIo,
        store: &mut dyn PageStore,
        families: &[Family<'_>],
    ) -> Result<u64, DiskError> {
        self.with_src(store, families, |src| io.write_file(src))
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
    /// The entry's key and position at begin time (settle verifies the id
    /// still names this live entry before mutating slots, index or stats).
    pub key: Digest,
    pub pos: u64,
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

    /// Every extent read through a sendable [`DiskIo`] handle into the sink,
    /// the last one's blobs kept, then the sink published (the Phase A
    /// worker-facing half; the page store stays on the round thread, ADR-413).
    ///
    /// # Errors
    /// As [`RestoreTask::read`].
    pub fn read_io(
        &self,
        io: &DiskIo,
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
            let r = io.read_file(*e, &mut sink, last)?;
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
    /// Park: the disk record id of the held delta base, if any. Kept on the
    /// job as well as the task so cleanup still releases it if the task is
    /// stale or mismatched.
    pub base_hold: Option<u32>,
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
            base_hold: None,
        }
    }
}

impl Job<'_> {
    /// Takes the held delta-base record id out of the job/task, so a settle
    /// or cleanup releases the exact record once.
    pub fn take_base_hold(&mut self) -> Option<u32> {
        let from_task = match self.task.as_mut() {
            Some(Task::Park(task)) => task.base_hold.take(),
            _ => None,
        };
        let from_job = self.base_hold.take();
        from_task.or(from_job)
    }

    /// Runs the job's borrowed file I/O now, recording its outcome.
    ///
    /// This is the legacy inline path (`src`/`sink`); a job carrying an owned
    /// [`Task`] needs the store's page store and families and refuses with
    /// [`DiskError::TaskNeedsStore`] here — run it through [`Job::run_task`]
    /// or [`Runner::submit_task`] instead.
    ///
    /// Upstream: `jobs.zig:55  fn run`.
    ///
    /// # Errors
    /// The disk's or the sink's refusal, or [`DiskError::TaskNeedsStore`].
    pub fn run(&mut self, disk: &mut Disk<'_>) -> Result<(), DiskError> {
        let t0 = Instant::now();
        self.state.start_instant(t0);
        let result = if self.task.is_some() {
            Err(DiskError::TaskNeedsStore)
        } else {
            match self.kind {
                Kind::Park => match &mut self.src {
                    Some(src) => disk.write_file(src).map(|n| {
                        self.size = n;
                    }),
                    None => Err(DiskError::BadHeader),
                },
                Kind::Restore => self.restore(disk),
            }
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

/// A queued tier job: the sendable owned payload and shared state the store's
/// pending queue holds. Unlike [`Job`], it carries no legacy borrowed
/// `src`/`sink` fields (whose `WriteSrc`/`ReadSink` hold `&mut dyn PageStore`),
/// so it is `Send + Sync` and is the unit a future background runner can move
/// across threads (Phase A; ADR-413). The borrowed inline [`Job`] path remains
/// for legacy callers and walks.
///
/// Upstream: the store-owned `jobs.Job` payload/state (`jobs.zig:11`) while the
/// disk index and page store stay on the round thread.
#[derive(Debug)]
pub struct QueuedJob {
    pub state: JobState,
    pub kind: Kind,
    /// The store's entry.
    pub entry: u32,
    /// Owned payload; `None` is an invariant-broken job (settle rolls back).
    pub task: Option<Task>,
    /// Park: disk record id of the held delta base, if any.
    pub base_hold: Option<u32>,
    /// Park: the written size.
    pub size: u64,
    /// Restore: the bounded state read.
    pub restored: Option<Restored>,
    /// Restore: the slot it fills.
    pub slot: u32,
}

impl Default for QueuedJob {
    fn default() -> Self {
        QueuedJob {
            state: JobState::new(),
            kind: Kind::Park,
            entry: 0,
            task: None,
            base_hold: None,
            size: 0,
            restored: None,
            slot: 0,
        }
    }
}

impl QueuedJob {
    /// Takes the held delta-base record id out of the queued job/task, so a
    /// settle or cleanup releases the exact record once.
    pub fn take_base_hold(&mut self) -> Option<u32> {
        let from_task = match self.task.as_mut() {
            Some(Task::Park(task)) => task.base_hold.take(),
            _ => None,
        };
        let from_job = self.base_hold.take();
        from_task.or(from_job)
    }

    /// Runs the queued job's owned [`Task`] against the disk's file-I/O half
    /// and the store's page store/families now, recording the same life, size,
    /// restored state and monotonic timing as [`Job::run_task`].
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
            Some(Task::Restore(task)) => {
                match task.read(disk, store, families, page, world, rank) {
                    Ok(restored) => {
                        self.restored = restored;
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            None => Err(DiskError::BadHeader),
        };
        self.state.finish_instant(
            result.as_ref().err().map(JobError::from),
            self.size,
            Instant::now(),
        );
        result
    }

    /// Runs the queued job's owned [`Task`] through a sendable [`DiskIo`]
    /// handle instead of borrowing the whole [`Disk`] index (the Phase A
    /// worker-facing run path; the page store is still supplied by the round
    /// thread until Phase B, ADR-413).
    ///
    /// # Errors
    /// The disk I/O handle's, the page store's or the payload's refusal.
    pub fn run_task_io(
        &mut self,
        io: &DiskIo,
        store: &mut dyn PageStore,
        families: &[Family<'_>],
        page: u32,
        world: u32,
        rank: u32,
    ) -> Result<(), DiskError> {
        let t0 = Instant::now();
        self.state.start_instant(t0);
        let result = match self.task.as_ref() {
            Some(Task::Park(task)) => match task.write_io(io, store, families) {
                Ok(n) => {
                    self.size = n;
                    Ok(())
                }
                Err(e) => Err(e),
            },
            Some(Task::Restore(task)) => {
                match task.read_io(io, store, families, page, world, rank) {
                    Ok(restored) => {
                        self.restored = restored;
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            None => Err(DiskError::BadHeader),
        };
        self.state.finish_instant(
            result.as_ref().err().map(JobError::from),
            self.size,
            Instant::now(),
        );
        result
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

    /// Runs a borrowed legacy job (`src`/`sink`) now.
    ///
    /// Owned [`Task`] payloads need the page store and families and are
    /// refused here with [`DiskError::TaskNeedsStore`]; use
    /// [`Runner::submit_task`] for those.
    ///
    /// Upstream: `jobs.zig:114  pub fn submit` (the null-thread path; the
    /// threaded path follows with the Disk sharing).
    ///
    /// # Errors
    /// The job's refusal, or [`DiskError::TaskNeedsStore`].
    pub fn submit(&self, disk: &mut Disk<'_>, job: &mut Job<'_>) -> Result<(), DiskError> {
        job.run(disk)
    }

    /// Runs a job's owned [`Task`] payload now through the page store and
    /// family layout (the store's queue settles with this).
    ///
    /// # Errors
    /// The disk's, page store's or payload's refusal.
    #[expect(clippy::too_many_arguments, reason = "mirrors the job's runtime inputs")]
    pub fn submit_task(
        &self,
        disk: &mut Disk<'_>,
        store: &mut dyn PageStore,
        families: &[Family<'_>],
        page: u32,
        world: u32,
        rank: u32,
        job: &mut Job<'_>,
    ) -> Result<(), DiskError> {
        job.run_task(disk, store, families, page, world, rank)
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
            base_hold: None,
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
            key: [5; 16],
            pos: 2,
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

    /// The port adds this walk: only the first terminal transition counts; a
    /// later finish (failure after success, success after failure, different
    /// error/size/time) leaves state, error, size and elapsed untouched, and a
    /// start after done does not revive the job.
    #[test]
    fn only_the_first_terminal_finish_sets_state_error_size_and_elapsed() {
        let failed = JobState::new();
        failed.start(100);
        failed.finish(Some("BadHeader".to_string()), 4096, 250);
        assert_eq!((failed.state(), failed.err(), failed.size(), failed.elapsed_ns()), (State::Failed, Some("BadHeader".to_string()), 4096, 150));
        failed.finish(Some("Truncated".to_string()), 0, 300);
        failed.finish(None, 77, 999);
        failed.finish_error(Some(JobError::NoBase), 1, 500);
        assert_eq!(failed.state(), State::Failed);
        assert_eq!(failed.error(), Some(JobError::Other("BadHeader".to_string())));
        assert_eq!(failed.err(), Some("BadHeader".to_string()));
        assert_eq!((failed.size(), failed.elapsed_ns()), (4096, 150));
        failed.start(5);
        failed.start_instant(Instant::now());
        assert_eq!(failed.state(), State::Failed);

        let done = JobState::new();
        done.start(10);
        done.finish(None, 512, 20);
        assert_eq!((done.state(), done.err(), done.size(), done.elapsed_ns()), (State::Done, None, 512, 10));
        // a later failure must not flip Done to Failed nor add an error
        done.finish_error(Some(JobError::Truncated), 0, 40);
        done.finish(Some("late".to_string()), 1, 50);
        assert_eq!((done.state(), done.error(), done.size(), done.elapsed_ns()), (State::Done, None, 512, 10));
        done.start(1);
        assert_eq!(done.state(), State::Done);

        // a finish after an Instant start and after a second start keeps the
        // first Instant terminal record
        let instant = JobState::new();
        let t0 = Instant::now();
        instant.start_instant(t0);
        instant.finish_instant(Some(JobError::Truncated), 64, t0 + Duration::from_nanos(250));
        instant.finish_instant(None, 0, t0 + Duration::from_nanos(9999));
        instant.finish_error(None, 0, 5000);
        assert_eq!(
            (instant.state(), instant.error(), instant.size(), instant.elapsed_ns()),
            (State::Failed, Some(JobError::Truncated), 64, 250)
        );
    }

    /// The port adds this walk: mixed explicit/Instant clocks never derive a
    /// stale huge span; the last start alone defines the active clock and a
    /// mismatched finish clock records zero elapsed.
    #[test]
    fn mixed_explicit_and_instant_clocks_do_not_produce_stale_elapsed() {
        let t0 = Instant::now();
        // explicit start then Instant finish: no huge now_ns - stale start
        let a = JobState::new();
        a.start(100);
        a.finish_instant(None, 8, t0 + Duration::from_nanos(50));
        assert_eq!((a.state(), a.elapsed_ns()), (State::Done, 0));

        // Instant start then explicit finish: no huge explicit now - stale zero
        let b = JobState::new();
        b.start_instant(t0);
        b.finish(None, 8, 1_000_000);
        assert_eq!((b.state(), b.elapsed_ns()), (State::Done, 0));
        let c = JobState::new();
        c.start_instant(t0);
        c.finish_error(None, 8, 1_000_000);
        assert_eq!((c.state(), c.elapsed_ns()), (State::Done, 0));

        // an explicit start replaces the Instant start, so the Instant finish
        // refuses to mix instead of subtracting an Instant from an explicit one
        let d = JobState::new();
        d.start_instant(t0);
        d.start(40);
        d.finish_instant(None, 3, t0 + Duration::from_nanos(999));
        assert_eq!((d.state(), d.elapsed_ns()), (State::Done, 0));
        // and the explicit finish uses only the replacement explicit start
        let e = JobState::new();
        e.start_instant(t0);
        e.start(40);
        e.finish(None, 3, 65);
        assert_eq!((e.state(), e.elapsed_ns()), (State::Done, 25));

        // an Instant start replaces the explicit start, so a late explicit
        // finish does not use the stale explicit value and Instant elapsed is
        // measured from the instant alone
        let f = JobState::new();
        f.start(100);
        f.start_instant(t0);
        f.finish(None, 3, 1000);
        assert_eq!((f.state(), f.elapsed_ns()), (State::Done, 0));
        let g = JobState::new();
        g.start(100);
        g.start_instant(t0);
        g.finish_instant(None, 3, t0 + Duration::from_nanos(77));
        assert_eq!((g.state(), g.elapsed_ns()), (State::Done, 77));
    }

    /// The port adds this walk: the legacy borrowed runner refuses an owned
    /// task with the distinct `TaskNeedsStore` error instead of misleading
    /// `BadHeader`, records that error on the job, and `submit_task` runs it.
    #[test]
    fn borrowed_runner_refuses_an_owned_task_with_a_distinct_error() {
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
        let root = std::env::temp_dir().join(format!("tf-jobs-owned-refusal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let mut d = Disk::open(Options { root: &root_text, world: 1, ..Options::default() }).unwrap();
        let task = ParkTask {
            entry: 1,
            key: [8; 16],
            base: None,
            base_hold: None,
            tag: 0,
            kind: 0,
            page: 256,
            pos: 2,
            first_page: 0,
            npages: 2,
            ids: vec![1, 2],
            lists: Vec::new(),
            blobs: Vec::new(),
            fence: 0,
            measure: 0,
        };
        let mut job = Job {
            kind: Kind::Park,
            entry: 1,
            task: Some(Task::Park(task)),
            ..Job::default()
        };
        let r = Runner::init();
        let err = r.submit(&mut d, &mut job).unwrap_err();
        assert!(matches!(err, DiskError::TaskNeedsStore), "unexpected error: {err}");
        assert_eq!(job.state.state(), State::Failed);
        assert_eq!(job.state.error(), Some(JobError::TaskNeedsStore));
        assert_eq!(job.state.err(), Some("TaskNeedsStore".to_string()));
        assert_ne!(job.state.error(), Some(JobError::BadHeader));
        // a fresh owned job runs through the task path
        let mut store = NoStore;
        let task2 = ParkTask {
            entry: 2,
            key: [9; 16],
            ..ParkTask::default()
        };
        let mut fresh = Job {
            kind: Kind::Park,
            entry: 2,
            task: Some(Task::Park(task2)),
            ..Job::default()
        };
        r.submit_task(&mut d, &mut store, &[], 256, 1, 0, &mut fresh).unwrap();
        assert_eq!(fresh.state.state(), State::Done);
        assert!(fresh.size > 0);
        drop(d);
        std::fs::remove_dir_all(&root).unwrap();
    }
    /// The port adds this compile-time walk: the queued tier job (owned task,
    /// no borrowed `PageStore` fields) and the sendable disk I/O handle are
    /// `Send + Sync`, along with their payload/state pieces. This is the
    /// Phase A thread-safety precondition for a background tier runner
    /// (ADR-413); the borrowed legacy `Job` is intentionally not asserted.
    #[test]
    fn queued_job_and_disk_io_handle_are_send_and_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<QueuedJob>();
        assert_sync::<QueuedJob>();
        assert_send::<Task>();
        assert_sync::<Task>();
        assert_send::<ParkTask>();
        assert_sync::<ParkTask>();
        assert_send::<RestoreTask>();
        assert_sync::<RestoreTask>();
        assert_send::<JobState>();
        assert_sync::<JobState>();
        assert_send::<DiskIo>();
        assert_sync::<DiskIo>();
    }

    /// The port adds this walk: a queued park/restore task runs through a
    /// cloned sendable `DiskIo` handle while the index stays on the disk; the
    /// handle's shared byte counters reflect the I/O and can be merged back
    /// into `Disk.stats`.
    #[test]
    fn a_queued_job_runs_through_the_disk_io_handle() {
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
        let root = std::env::temp_dir().join(format!("tf-jobs-io-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let mut d = Disk::open(Options { root: &root_text, world: 1, ..Options::default() }).unwrap();
        let io = d.io_handle();
        let task = ParkTask {
            entry: 3,
            key: [6; 16],
            base: None,
            base_hold: None,
            tag: 0,
            kind: 0,
            page: 256,
            pos: 2,
            first_page: 0,
            npages: 2,
            ids: vec![1, 2],
            lists: Vec::new(),
            blobs: vec![OwnedBlob { name: "taps".into(), bytes: vec![7, 8, 9] }],
            fence: 0,
            measure: 0,
        };
        let mut park = QueuedJob {
            kind: Kind::Park,
            entry: 3,
            task: Some(Task::Park(task)),
            ..QueuedJob::default()
        };
        park.run_task_io(&io, &mut store, &[], 256, 1, 0).unwrap();
        assert_eq!(park.state.state(), State::Done);
        assert!(park.size > 0);
        assert!(io.bytes_written() > 0);
        assert_eq!(io.bytes_read(), 0);
        match park.task.as_ref() {
            Some(Task::Park(task)) => {
                task.register(&mut d, park.size, &mut store, &[]).unwrap();
            }
            _ => panic!("park task"),
        }
        let restore = RestoreTask {
            entry: 3,
            slot: 0,
            key: [6; 16],
            pos: 2,
            extents: vec![Extent { key: [6; 16], first_page: 0, lo: 0, hi: 2 }],
            lists: Vec::new(),
        };
        let mut back = QueuedJob {
            kind: Kind::Restore,
            entry: 3,
            task: Some(Task::Restore(restore)),
            ..QueuedJob::default()
        };
        back.run_task_io(&io, &mut store, &[], 256, 1, 0).unwrap();
        assert_eq!(back.state.state(), State::Done);
        assert_eq!(
            back.restored.as_ref().unwrap().blobs,
            vec![OwnedBlob { name: "taps".into(), bytes: vec![7, 8, 9] }]
        );
        assert!(io.bytes_read() > 0);
        d.sync_io_stats();
        assert_eq!(d.stats.bytes_read, io.bytes_read());
        drop(d);
        std::fs::remove_dir_all(&root).unwrap();
    }

}
