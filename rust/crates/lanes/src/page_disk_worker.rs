//! File-only worker: bounded private payloads and read-ahead results; no
//! tree, family, device or request pointers.
//!
//! Port of `zig/src/core/page_disk_worker.zig` (420 lines): the slots and job
//! flags become `Arc<Job>` with a slot mutex and atomics (the ADR-079 shape).

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use tensorfold_core::page_disk_manifest::Ref;
use tensorfold_core::rows_chain::Name;
use tensorfold_core::rows_file::Kind;

use crate::page_disk_files as fs;
use crate::rows_io as clock;

/// One candidate state file a read job tries.
///
/// Upstream: `page_disk_worker.zig:10  pub const Candidate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub name: Name,
    pub at: u32,
    pub pages: usize,
}

/// A read's state and page payloads.
///
/// Upstream: `page_disk_worker.zig:11  pub const Bundle`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bundle {
    pub state: fs::Data,
    pub pages: Vec<fs::Data>,
}

impl Bundle {
    /// Releases the buffers.
    ///
    /// Upstream: `page_disk_worker.zig:14  fn deinit`.
    pub fn deinit(&mut self) {
        self.state.deinit();
        for p in &mut self.pages {
            p.deinit();
        }
        self.pages.clear();
    }
}

/// What a job does.
///
/// Upstream: `page_disk_worker.zig:22  tag`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tag {
    Write,
    Read,
}

/// One staged page write or read-ahead.
///
/// Upstream: `page_disk_worker.zig:21  pub const Job`.
pub struct Job {
    pub tag: Tag,
    pub name: Name,
    pub kind: Kind,
    pub at: AtomicU32,
    pub payload: Vec<u8>,
    pub meta: Vec<u8>,
    pub candidates: Vec<Candidate>,
    pub bundle: Mutex<Option<Bundle>>,
    done: AtomicBool,
    taken: AtomicBool,
    discard: AtomicBool,
    failure: Mutex<Option<fs::Reason>>,
    charge: AtomicU64,
}

impl Job {
    /// A page or cut write job.
    pub fn new_write(
        name: Name,
        kind: Kind,
        at: u32,
        payload: Vec<u8>,
        meta: Vec<u8>,
    ) -> Job {
        Job {
            tag: Tag::Write,
            name,
            kind,
            at: AtomicU32::new(at),
            payload,
            meta,
            candidates: Vec::new(),
            bundle: Mutex::new(None),
            done: AtomicBool::new(false),
            taken: AtomicBool::new(false),
            discard: AtomicBool::new(false),
            failure: Mutex::new(None),
            charge: AtomicU64::new(0),
        }
    }

    /// A read-ahead job over `candidates`.
    pub fn new_read(name: Name, candidates: Vec<Candidate>) -> Job {
        Job {
            tag: Tag::Read,
            name,
            kind: Kind::Block,
            at: AtomicU32::new(0),
            payload: Vec::new(),
            meta: Vec::new(),
            candidates,
            bundle: Mutex::new(None),
            done: AtomicBool::new(false),
            taken: AtomicBool::new(false),
            discard: AtomicBool::new(false),
            failure: Mutex::new(None),
            charge: AtomicU64::new(0),
        }
    }

    pub fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    pub fn mark_done(&self) {
        self.done.store(true, Ordering::Release);
    }

    pub fn failure(&self) -> Option<fs::Reason> {
        *self.failure.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn set_failure(&self, r: fs::Reason) {
        *self.failure.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
    }

    pub fn is_discard(&self) -> bool {
        self.discard.load(Ordering::Acquire)
    }

    pub fn mark_discard(&self) {
        self.discard.store(true, Ordering::Release);
    }

    pub fn charge(&self) -> u64 {
        self.charge.load(Ordering::Acquire)
    }

    /// Marks a fixture job taken (upstream's `Job.taken` is public).
    #[cfg(test)]
    pub(crate) fn set_taken(&self, taken: bool) {
        self.taken.store(taken, Ordering::Release);
    }

    /// Forces a fixture job's completion flag (upstream writes `Job.done`
    /// directly in the faults walk).
    #[cfg(test)]
    pub(crate) fn set_done(&self, done: bool) {
        self.done.store(done, Ordering::Release);
    }

    /// The job's completion flag (upstream waits on `job.done` directly).
    #[cfg(test)]
    pub(crate) fn done_flag(&self) -> &AtomicBool {
        &self.done
    }
}

impl std::fmt::Debug for Job {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Job")
            .field("tag", &self.tag)
            .field("name", &self.name)
            .field("kind", &self.kind)
            .finish()
    }
}

/// A test's hold on a read job (upstream's test-only `ReadGate`).
///
/// Upstream: `page_disk_worker.zig:46  pub const ReadGate`.
#[derive(Default, Debug)]
pub struct ReadGate {
    pub entered: AtomicBool,
    pub proceed: AtomicBool,
}

struct Inner {
    slots: [Option<Arc<Job>>; SLOTS],
    known: HashSet<Name>,
    used: u64,
    read_used: u64,
}

/// The slots a page worker holds.
///
/// Upstream: `page_disk_worker.zig:43  slots: [128]?*Job`.
pub const SLOTS: usize = 128;

/// One file-only worker thread over a page root and directory.
///
/// Upstream: `page_disk_worker.zig:48  pub const Worker`.
pub struct Worker {
    root: String,
    dir: String,
    limits: fs::Limits,
    page: u32,
    page_bytes: u64,
    slots: Mutex<Inner>,
    stopping: AtomicBool,
    exited: AtomicBool,
    ready: AtomicBool,
    writes: AtomicU64,
    failure: Mutex<Option<fs::Error>>,
    nonce: AtomicU64,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    io_thread: Mutex<Option<std::thread::ThreadId>>,
    /// The test seam (None in production).
    #[cfg(test)]
    read_gate: Mutex<Option<Arc<ReadGate>>>,
}

impl Worker {
    /// Opens the worker and starts its thread, waiting for its directory.
    ///
    /// Upstream: `page_disk_worker.zig:67  pub fn open`.
    pub fn open(
        root: &str,
        dir: &str,
        limits: fs::Limits,
        page: u32,
        page_bytes: u64,
    ) -> Result<Arc<Worker>, fs::Error> {
        let w = Arc::new(Worker {
            root: root.to_string(),
            dir: dir.to_string(),
            limits,
            page,
            page_bytes,
            slots: Mutex::new(Inner {
                slots: std::array::from_fn(|_| None),
                known: HashSet::new(),
                used: 0,
                read_used: 0,
            }),
            stopping: AtomicBool::new(false),
            exited: AtomicBool::new(false),
            ready: AtomicBool::new(false),
            writes: AtomicU64::new(0),
            failure: Mutex::new(None),
            nonce: AtomicU64::new(clock::now_ns() as u64),
            thread: Mutex::new(None),
            io_thread: Mutex::new(None),
            #[cfg(test)]
            read_gate: Mutex::new(None),
        });
        let worker = w.clone();
        let handle = std::thread::Builder::new()
            .name("tf-page-disk".to_string())
            .spawn(move || run(worker))
            .map_err(|e| fs::Error::Io(e.to_string()))?;
        *w.thread.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
        while !w.ready.load(Ordering::Acquire) {
            clock::nap();
        }
        if let Some(err) = w.failure.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            w.close();
            return Err(err);
        }
        Ok(w)
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.slots.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether the page is known or a write for it is still current.
    ///
    /// Upstream: `page_disk_worker.zig:96  pub fn has`.
    pub fn has(&self, name: Name) -> bool {
        let inner = self.lock();
        if inner.known.contains(&name) {
            return true;
        }
        inner.slots.iter().any(|slot| {
            slot.as_ref().is_some_and(|j| {
                j.tag == Tag::Write
                    && j.name == name
                    && (!j.is_done() || j.failure().is_none())
            })
        })
    }

    /// Whether `bytes` fit the staging bound and a slot is free.
    ///
    /// Upstream: `page_disk_worker.zig:104  pub fn fits`.
    pub fn fits(&self, bytes: u64) -> bool {
        let inner = self.lock();
        if self.stopping.load(Ordering::Acquire)
            || bytes > self.limits.staging.saturating_sub(inner.used)
        {
            return false;
        }
        inner.slots.iter().any(|s| s.is_none())
    }

    /// Submits a job; false when stopping or the staging bound is full.
    ///
    /// Upstream: `page_disk_worker.zig:111  pub fn submit`.
    pub fn submit(&self, j: Arc<Job>) -> bool {
        let mut inner = self.lock();
        if self.stopping.load(Ordering::Acquire) {
            return false;
        }
        let cost = if j.tag == Tag::Write {
            (j.payload.len() + j.meta.len()) as u64
        } else {
            0
        };
        if j.tag == Tag::Write && cost > self.limits.staging.saturating_sub(inner.used) {
            return false;
        }
        for i in 0..inner.slots.len() {
            if inner.slots[i].is_none() {
                inner.slots[i] = Some(j);
                if cost > 0 {
                    inner.used += cost;
                }
                return true;
            }
        }
        false
    }

    /// A read-ahead job for `name`, when one is staged and not discarded.
    ///
    /// Upstream: `page_disk_worker.zig:124  pub fn readJob`.
    pub fn read_job(&self, name: Name) -> Option<Arc<Job>> {
        let inner = self.lock();
        inner.slots.iter().flatten().find(|j| {
            j.tag == Tag::Read && !j.is_discard() && j.name == name
        }).cloned()
    }

    /// Removes a job from the slots, returning its permit.
    ///
    /// Upstream: `page_disk_worker.zig:131  pub fn remove`.
    pub fn remove(&self, j: &Arc<Job>) {
        let mut inner = self.lock();
        for i in 0..inner.slots.len() {
            if inner.slots[i]
                .as_ref()
                .is_some_and(|s| Arc::ptr_eq(s, j))
            {
                inner.slots[i] = None;
                if j.tag == Tag::Write {
                    inner.used = inner
                        .used
                        .saturating_sub((j.payload.len() + j.meta.len()) as u64);
                } else {
                    inner.read_used = inner.read_used.saturating_sub(j.charge());
                }
                return;
            }
        }
    }

    /// Removes completed writes and counts their failures.
    ///
    /// Upstream: `page_disk_worker.zig:142  pub fn reap`.
    pub fn reap(&self) -> [u64; 5] {
        let mut failures = [0u64; 5];
        for i in 0..SLOTS {
            let j = {
                let inner = self.lock();
                inner.slots[i].clone()
            };
            if let Some(x) = j
                && x.tag == Tag::Write
                && x.is_done()
            {
                if let Some(why) = x.failure() {
                    failures[reason_index(why)] += 1;
                }
                self.remove(&x);
            }
        }
        failures
    }

    /// Marks dropped requests' reads discarded, releasing completed buffers now.
    ///
    /// Upstream: `page_disk_worker.zig:158  pub fn sweep`.
    pub fn sweep(&self, named: &dyn Fn(Name) -> bool) {
        let mut inner = self.lock();
        for i in 0..inner.slots.len() {
            let Some(j) = inner.slots[i].clone() else { continue };
            if j.tag != Tag::Read || (!j.is_discard() && named(j.name)) {
                continue;
            }
            j.mark_discard();
            if j.is_done() {
                inner.read_used = inner.read_used.saturating_sub(j.charge());
                if let Some(mut b) = j.bundle.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    b.deinit();
                }
                inner.slots[i] = None;
            }
        }
    }

    fn writing_locked(inner: &Inner, name: Name) -> bool {
        inner.slots.iter().flatten().any(|j| {
            j.tag == Tag::Write && !j.is_done() && j.name == name
        })
    }

    fn runnable_locked(inner: &Inner, j: &Job) -> bool {
        if j.tag == Tag::Read {
            if j.is_discard() {
                return true;
            }
            for c in &j.candidates {
                if Self::writing_locked(inner, c.name) {
                    return false;
                }
            }
        } else if j.kind == Kind::State {
            for r in refs_of(&j.meta) {
                if Self::writing_locked(inner, r.name) {
                    return false;
                }
            }
        }
        true
    }

    fn complete_cut(&self, j: &Job) -> bool {
        let inner = self.lock();
        refs_of(&j.meta).iter().all(|r| inner.known.contains(&r.name))
    }

    fn next(&self) -> Option<Arc<Job>> {
        let inner = self.lock();
        // Read-ahead is latency-sensitive; do not put it behind a long queue
        // of writes.
        for tag in [Tag::Read, Tag::Write] {
            for slot in inner.slots.iter().flatten() {
                if !slot.taken.load(Ordering::Acquire)
                    && slot.tag == tag
                    && Self::runnable_locked(&inner, slot)
                {
                    slot.taken.store(true, Ordering::Release);
                    return Some(slot.clone());
                }
            }
        }
        None
    }

    fn forget(&self, name: Name) {
        let mut inner = self.lock();
        inner.known.remove(&name);
    }

    fn read(&self, j: &Job) {
        let mut failure = fs::Reason::NoPage;
        for c in &j.candidates {
            let b = match self.load(*c) {
                Ok(b) => b,
                Err(err) => {
                    self.forget(c.name);
                    if failure == fs::Reason::NoPage {
                        failure = fs::reason(&err);
                    }
                    continue;
                }
            };
            j.at.store(c.at, Ordering::Release);
            let charge = b.state.bytes.len() as u64
                + b.state.meta.len() as u64
                + b.pages
                    .iter()
                    .map(|p| (p.bytes.len() + p.meta.len()) as u64)
                    .sum::<u64>();
            *j.bundle.lock().unwrap_or_else(|e| e.into_inner()) = Some(b);
            j.charge.store(charge, Ordering::Release);
            let mut inner = self.lock();
            inner.read_used += charge;
            return;
        }
        j.set_failure(failure);
    }

    fn load(&self, c: Candidate) -> Result<Bundle, fs::Error> {
        let available = {
            let inner = self.lock();
            self.limits.reads.saturating_sub(inner.read_used)
        };
        let state = match fs::read(&self.dir, c.name, Kind::State, self.page, available) {
            Ok(s) => s,
            Err(err) => {
                self.forget(c.name);
                return Err(err);
            }
        };
        if state.at != c.at
            || state.meta.len() % std::mem::size_of::<Ref>() != 0
            || state.meta.len() / std::mem::size_of::<Ref>() < c.pages
        {
            return Err(fs::Error::Corrupt);
        }
        let n = state.meta.len() / std::mem::size_of::<Ref>();
        let aligned_page = self.page_bytes.next_multiple_of(16384);
        let total = (state.bytes.len() + state.meta.len()) as u64
            + (n as u64).saturating_mul(aligned_page);
        if total > available {
            return Err(fs::Error::Budget);
        }
        let refs = refs_of(&state.meta);
        let mut pages = Vec::with_capacity(n);
        for r in refs {
            if r.bytes == 0 || r.bytes > self.page_bytes {
                return Err(fs::Error::Corrupt);
            }
            let p = match fs::read(&self.dir, r.name, Kind::Block, self.page, self.page_bytes) {
                Ok(p) => p,
                Err(err) => {
                    self.forget(r.name);
                    return Err(err);
                }
            };
            if p.len as u64 != r.bytes || !p.meta.is_empty() || p.at != 0 {
                self.forget(r.name);
                return Err(fs::Error::Corrupt);
            }
            {
                let mut inner = self.lock();
                inner.known.insert(r.name);
            }
            pages.push(p);
        }
        Ok(Bundle { state, pages })
    }

    /// Rejects a read's candidates and forgets their names.
    ///
    /// Upstream: `page_disk_worker.zig:281  pub fn reject`.
    pub fn reject(&self, j: &Job) {
        if let Some(b) = j.bundle.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            for r in refs_of(&b.state.meta) {
                self.forget(r.name);
            }
        }
        let at = j.at.load(Ordering::Acquire);
        for c in &j.candidates {
            if c.at == at {
                self.forget(c.name);
            }
        }
    }

    /// Whether every job is finished.
    ///
    /// Upstream: `page_disk_worker.zig:294  pub fn idle`.
    pub fn idle(&self) -> bool {
        let inner = self.lock();
        inner
            .slots
            .iter()
            .flatten()
            .all(|j| j.is_done())
    }

    /// Drains active reads/writes, stops the thread and joins (or detaches).
    ///
    /// Upstream: `page_disk_worker.zig:302  pub fn close`.
    pub fn close(&self) {
        let drain = clock::now_ns() + 5 * 1_000_000_000;
        while !self.idle() && clock::now_ns() < drain {
            clock::nap();
        }
        self.stopping.store(true, Ordering::Release);
        let until = clock::now_ns() + 5 * 1_000_000_000;
        while !self.exited.load(Ordering::Acquire) && clock::now_ns() < until {
            clock::nap();
        }
        let handle = self
            .thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(h) = handle {
            if self.exited.load(Ordering::Acquire) {
                let _ = h.join();
            } else {
                drop(h);
            }
        }
    }

    /// The number of completed page writes so far.
    pub fn writes(&self) -> u64 {
        self.writes.load(Ordering::Relaxed)
    }

    /// Its identity directory (upstream's public `dir`).
    pub fn dir(&self) -> &str {
        &self.dir
    }

    /// Its bounds (upstream's public `limits`).
    pub fn limits(&self) -> fs::Limits {
        self.limits
    }

    /// Bytes read-ahead results currently hold against the read bound
    /// (upstream's public `read_used`).
    pub fn read_used(&self) -> u64 {
        self.lock().read_used
    }

    /// The id of the worker thread, once it has started.
    pub fn io_thread(&self) -> Option<std::thread::ThreadId> {
        *self.io_thread.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Installs the test read gate (upstream's test-only `worker.read_gate`).
    #[cfg(test)]
    pub(crate) fn set_read_gate(&self, gate: Option<Arc<ReadGate>>) {
        *self.read_gate.lock().unwrap_or_else(|e| e.into_inner()) = gate;
    }

    /// Reads a job's `taken` flag under the worker's slot mutex (upstream
    /// locks `worker.mutex` around the probe check).
    #[cfg(test)]
    pub(crate) fn taken_locked(&self, j: &Job) -> bool {
        let _inner = self.lock();
        j.taken.load(Ordering::Acquire)
    }

    /// The number of occupied slots (upstream iterates `worker.slots`).
    #[cfg(test)]
    pub(crate) fn slot_count(&self) -> usize {
        self.lock().slots.iter().flatten().count()
    }
}

fn reason_index(r: fs::Reason) -> usize {
    match r {
        fs::Reason::NoPage => 0,
        fs::Reason::KeyMismatch => 1,
        fs::Reason::Budget => 2,
        fs::Reason::Corrupt => 3,
        fs::Reason::Io => 4,
    }
}

fn refs_of(meta: &[u8]) -> Vec<Ref> {
    meta.chunks_exact(std::mem::size_of::<Ref>())
        .map(|c| Ref {
            name: c[..32].try_into().expect("32 bytes"),
            bytes: u64::from_ne_bytes(c[32..40].try_into().expect("8 bytes")),
        })
        .collect()
}

fn run(w: Arc<Worker>) {
    *w.io_thread.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::thread::current().id());
    if let Err(err) = fs::mkdir(&w.dir) {
        *w.failure.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
        w.ready.store(true, Ordering::Release);
        w.exited.store(true, Ordering::Release);
        return;
    }
    w.ready.store(true, Ordering::Release);
    while !w.stopping.load(Ordering::Acquire) {
        let Some(j) = w.next() else {
            clock::nap();
            continue;
        };
        if j.tag == Tag::Write {
            w.writes.fetch_add(1, Ordering::Relaxed);
            if j.kind == Kind::State && !w.complete_cut(&j) {
                j.set_failure(fs::Reason::Budget);
            } else {
                let nonce = w.nonce.fetch_add(1, Ordering::Relaxed);
                if let Err(err) = fs::write(
                    &w.root,
                    &w.dir,
                    w.limits,
                    j.name,
                    j.kind,
                    w.page,
                    j.at.load(Ordering::Acquire),
                    &j.payload,
                    &j.meta,
                    nonce,
                ) {
                    j.set_failure(fs::reason(&err));
                }
            }
            if j.failure().is_none() {
                let mut inner = w.lock();
                inner.known.insert(j.name);
            }
        } else {
            let skip = j.is_discard();
            #[cfg(test)]
            {
                let gate = w
                    .read_gate
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                if let Some(g) = &gate {
                    g.entered.store(true, Ordering::Release);
                    while !g.proceed.load(Ordering::Acquire) {
                        clock::nap();
                    }
                }
            }
            if !skip {
                w.read(&j);
            }
        }
        {
            let mut inner = w.lock();
            if j.is_discard() {
                if let Some(mut b) = j
                    .bundle
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                {
                    b.deinit();
                }
                let charge = j.charge.swap(0, Ordering::AcqRel);
                inner.read_used = inner.read_used.saturating_sub(charge);
            }
            j.done.store(true, Ordering::Release);
        }
    }
    let mut inner = w.lock();
    for slot in &mut inner.slots {
        *slot = None;
    }
    inner.known.clear();
    w.exited.store(true, Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::page_disk_manifest::Ref;

    /// Mirrors `page_disk_worker.zig:324`: a post-spawn invalid root returns
    /// `PageDiskDirectory` and closes cleanly.
    #[test]
    fn an_invalid_root_is_refused_and_closed() {
        let root = std::env::temp_dir().join(format!("tf-page-bad-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("regular-file");
        std::fs::write(&file, b"keep").unwrap();
        let dir = file.join("identity");
        let err = Worker::open(
            file.to_str().unwrap(),
            dir.to_str().unwrap(),
            fs::Limits { cap: 1 << 20, daily: 1 << 20, floor: 0, ..fs::Limits::default() },
            4,
            16,
        )
        .err()
        .unwrap();
        assert_eq!(err, fs::Error::PageDiskDirectory);
        let _ = std::fs::remove_dir_all(&root);
    }

    fn threadless() -> Worker {
        Worker {
            root: "a".to_string(),
            dir: "b".to_string(),
            limits: fs::Limits::default(),
            page: 4,
            page_bytes: 16,
            slots: Mutex::new(Inner {
                slots: std::array::from_fn(|_| None),
                known: HashSet::new(),
                used: 0,
                read_used: 0,
            }),
            stopping: AtomicBool::new(false),
            exited: AtomicBool::new(false),
            ready: AtomicBool::new(true),
            writes: AtomicU64::new(0),
            failure: Mutex::new(None),
            nonce: AtomicU64::new(0),
            thread: Mutex::new(None),
            io_thread: Mutex::new(None),
            #[cfg(test)]
            read_gate: Mutex::new(None),
        }
    }

    /// Mirrors `page_disk_worker.zig:341`: worker publishes dependencies
    /// before the manifest and reads after pending publication.
    #[test]
    fn worker_publishes_dependencies_before_the_manifest_and_reads_after() {
        let w = threadless();
        let r = Ref { name: [1; 32], bytes: 16 };
        let mut meta = vec![0u8; std::mem::size_of::<Ref>()];
        meta[..32].copy_from_slice(&r.name);
        meta[32..40].copy_from_slice(&r.bytes.to_ne_bytes());
        let block = Arc::new(Job::new_write(r.name, Kind::Block, 0, Vec::new(), Vec::new()));
        let state = Arc::new(Job::new_write([2; 32], Kind::State, 0, Vec::new(), meta));
        let read = Arc::new(Job::new_read(
            [3; 32],
            vec![Candidate { name: state.name, at: 4, pages: 1 }],
        ));
        {
            let mut inner = w.lock();
            inner.slots[0] = Some(state.clone());
            inner.slots[1] = Some(read.clone());
            inner.slots[2] = Some(block.clone());
        }
        assert_eq!(w.next().unwrap().name, block.name);
        assert!(w.next().is_none());
        block.mark_done();
        {
            let mut inner = w.lock();
            inner.known.insert(block.name);
        }
        assert_eq!(w.next().unwrap().name, state.name);
        assert!(w.complete_cut(&state));
        assert!(w.next().is_none());
        state.mark_done();
        assert_eq!(w.next().unwrap().name, read.name);
        w.forget(block.name);
        assert!(!w.complete_cut(&state));
    }
}
