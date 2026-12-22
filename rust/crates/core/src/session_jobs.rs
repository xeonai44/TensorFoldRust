//! Parks and restores off the round: a tier thread runs each job's file I/O
//! until the plan settles it (`Store.settle`).
//!
//! Port of `zig/src/sessions/jobs.zig` (149 lines): the job's shared state, its
//! payload and the runner's inline path. The optional tier thread follows (the
//! Disk is shared between the store and the thread upstream by a raw pointer,
//! whose Rust ownership needs its own decision).

use crate::session_disk::{Disk, Extent, OwnedBlob, Restored, WriteSrc};
use crate::session_disk_pages::ReadSink;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;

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

/// The state a store thread and the tier thread share: the job's life, its
/// first error and its timings.
///
/// Upstream: `Job`'s `state`, `err`, `started_ns`, `elapsed_ns` and `size`
/// fields (the `anyerror` is kept as its text; the monotonic i96 becomes u64
/// nanoseconds).
#[derive(Debug, Default)]
pub struct JobState {
    state: AtomicU8,
    err: Mutex<Option<String>>,
    started_ns: AtomicU64,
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

    /// Marks the job running at `started_ns`.
    ///
    /// Upstream: `jobs.zig:56  fn run`'s start.
    pub fn start(&self, started_ns: u64) {
        self.started_ns.store(started_ns, Ordering::Relaxed);
        self.state.store(State::Running as u8, Ordering::Release);
    }

    /// Marks the job finished at `now_ns`: its error (the first kept) and the
    /// park's size.
    ///
    /// Upstream: `jobs.zig:66  fn run`'s end.
    pub fn finish(&self, err: Option<String>, size: u64, now_ns: u64) {
        let failed = err.is_some();
        if let Some(e) = err {
            let mut slot = self.err.lock().expect("job error lock");
            if slot.is_none() {
                *slot = Some(e);
            }
        }
        self.size.store(size, Ordering::Relaxed);
        let started = self.started_ns.load(Ordering::Relaxed);
        self.elapsed_ns.store(now_ns.saturating_sub(started), Ordering::Relaxed);
        self.state.store(
            if failed { State::Failed as u8 } else { State::Done as u8 },
            Ordering::Release,
        );
    }

    /// The first error's text, if any.
    pub fn err(&self) -> Option<String> {
        self.err.lock().expect("job error lock").clone()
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


/// The monotonically increasing nanoseconds the timings use.
fn now_ns() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

/// One park or restore: its shared state and the payload the runner executes.
///
/// Upstream: `jobs.zig:11  pub const Job` (the payload's self-referential
/// buffers are the caller's stable storage here).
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
    pub fn run(&mut self, disk: &mut Disk<'_>) -> Result<(), crate::session_disk::Error> {
        let t0 = now_ns();
        self.state.start(t0);
        let result = match self.kind {
            Kind::Park => match &mut self.src {
                Some(src) => disk.write_file(src).map(|n| {
                    self.size = n;
                }),
                None => Err(crate::session_disk::Error::BadHeader),
            },
            Kind::Restore => self.restore(disk),
        };
        self.state.finish(
            result.as_ref().err().map(ToString::to_string),
            self.size,
            now_ns(),
        );
        result
    }

    /// Every extent read into the sink, the last one's blobs kept, then the sink published.
    ///
    /// Upstream: `jobs.zig:69  fn restore`.
    fn restore(&mut self, disk: &mut Disk<'_>) -> Result<(), crate::session_disk::Error> {
        let sink = self.sink.as_mut().ok_or(crate::session_disk::Error::BadHeader)?;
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
            .map_err(|e| crate::session_disk::Error::Io(std::io::Error::other(e)))?;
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
    pub fn submit(
        &self,
        disk: &mut Disk<'_>,
        job: &mut Job<'_>,
    ) -> Result<(), crate::session_disk::Error> {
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

}
