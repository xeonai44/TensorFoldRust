//! One disk worker owns staged images; it never sees a cache entry, family,
//! device buffer or store.
//!
//! Port of `zig/src/core/rows_io.zig` (591 lines): the file/promised records
//! and clocks stay in `tensorfold-core`; this module adds the **`Job`** and
//! **`Worker`** with the worker's thread made a safe `Arc`/`Mutex` owner
//! (upstream's raw pointers and spin lock).

use std::io::Read;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use tensorfold_core::rows_chain;
use tensorfold_core::rows_file::{self, Kind};
use tensorfold_core::rows_write_sync::Want;

pub use tensorfold_core::rows_io::{nap, now_ns, wall_ms, File, Promised};

use crate::cache_modes::Span;

/// The most jobs a worker holds at once.
///
/// Upstream: `rows_io.zig:9  pub const max_jobs`.
pub const MAX_JOBS: usize = 8;

/// Why a worker's write of one job stopped.
///
/// Upstream's `anyerror` values become these named refusals; `name` is the
/// string a failed job carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The generation moved or the worker stopped.
    Cancelled,
    /// The engine abandoned the job with this cause.
    Abandoned(String),
    /// The written file did not verify.
    VerifyFailed,
    /// A file IO failure, its Display carried.
    Io(String),
}

impl Error {
    /// The error's name as the failure ring records it.
    pub fn name(&self) -> String {
        match self {
            Error::Cancelled => "Cancelled".to_string(),
            Error::Abandoned(s) => s.clone(),
            Error::VerifyFailed => "VerifyFailed".to_string(),
            Error::Io(s) => s.clone(),
        }
    }

    /// Whether a real write, seal or verify error ended the job (not a
    /// cancel).
    pub fn is_io_failure(&self) -> bool {
        matches!(self, Error::VerifyFailed | Error::Io(_))
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.name())
    }
}

impl std::error::Error for Error {}

/// One staged job the worker writes: a state's blocks and its own file.
///
/// Upstream: `rows_io.zig:21  pub const Job` (the arena is the owned `Vec`s
/// here; the mutable flags are atomics/mutexes so the worker and the engine
/// share the job safely).
pub struct Job {
    pub id: u64,
    pub generation: u64,
    pub name: rows_chain::Name,
    pub at: u32,
    pub shared: bool,
    pub sliced: bool,
    pub eviction: bool,
    pub tokens: Vec<u32>,
    pub spans: Vec<Span>,
    pub starts: Vec<u32>,
    pub wants: Vec<Want>,
    /// The file records; every file but the last is a block, the last the
    /// state's own. Locked per job because the engine fills sliced payloads
    /// while the worker writes earlier files.
    pub files: Mutex<Vec<File>>,
    pub bytes: u64,
    pub staged: u64,
    pub verify: bool,
    pub began: i128,
    abandoned: AtomicBool,
    abandon_err: Mutex<Option<String>>,
    done: AtomicBool,
    taken: AtomicBool,
    failure: Mutex<Option<String>>,
    io_failure: AtomicBool,
}

impl Job {
    /// A job staging `files`, its flags off.
    #[allow(clippy::too_many_arguments)] // upstream's own record takes the same fields
    pub fn new(
        id: u64,
        generation: u64,
        name: rows_chain::Name,
        at: u32,
        shared: bool,
        tokens: Vec<u32>,
        spans: Vec<Span>,
        starts: Vec<u32>,
        wants: Vec<Want>,
        files: Vec<File>,
        bytes: u64,
        staged: u64,
    ) -> Job {
        Job {
            id,
            generation,
            name,
            at,
            shared,
            sliced: false,
            eviction: false,
            tokens,
            spans,
            starts,
            wants,
            files: Mutex::new(files),
            bytes,
            staged,
            verify: false,
            began: 0,
            abandoned: AtomicBool::new(false),
            abandon_err: Mutex::new(None),
            done: AtomicBool::new(false),
            taken: AtomicBool::new(false),
            failure: Mutex::new(None),
            io_failure: AtomicBool::new(false),
        }
    }

    /// Marks the engine's abandonment with `err`; visible to the worker
    /// after the store.
    pub fn abandon(&self, err: &str) {
        *self.abandon_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err.to_string());
        self.abandoned.store(true, Ordering::Release);
    }

    /// Whether the job was abandoned.
    pub fn is_abandoned(&self) -> bool {
        self.abandoned.load(Ordering::Acquire)
    }

    /// The abandon cause, when one was given.
    pub fn abandon_error(&self) -> Option<String> {
        self.abandon_err
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Marks the job finished; `failure` must be written before this store.
    pub fn mark_done(&self) {
        self.done.store(true, Ordering::Release);
    }

    /// Whether the worker finished the job.
    pub fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    /// Keeps the job's failure name (`failure` is written before `done`).
    pub fn set_failure(&self, name: String) {
        *self.failure.lock().unwrap_or_else(|e| e.into_inner()) = Some(name);
    }

    /// The job's failure name, when it failed.
    pub fn failure_name(&self) -> Option<String> {
        self.failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Whether a real write, seal or verify error ended the job.
    pub fn io_failed(&self) -> bool {
        self.io_failure.load(Ordering::Acquire)
    }

    /// Aborts every writer still open on the job and drops their temporary
    /// files (upstream `destroy`'s writer walk; the Vecs free themselves).
    pub fn destroy(&self) {
        let mut files = self.files.lock().unwrap_or_else(|e| e.into_inner());
        for f in files.iter_mut() {
            if let Some(w) = f.writer.as_mut() {
                w.abort();
                f.writer = None;
            }
        }
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.destroy();
    }
}

/// The slots and byte accounting a worker's mutex guards.
struct Slots {
    slots: [Option<Arc<Job>>; MAX_JOBS],
    used: u64,
    eviction_used: u64,
}

/// One disk worker: a thread takes jobs in stage order, writes and seals
/// their files, and the engine takes the finished jobs back.
///
/// Upstream: `rows_io.zig:72  pub const Worker` (the raw slots/thread become
/// `Arc<Worker>`, a `Mutex` slot table and a `JoinHandle`).
pub struct Worker {
    dir: String,
    io: Mutex<rows_file::IO>,
    limit: AtomicU64,
    eviction_allowance: u64,
    slots: Mutex<Slots>,
    generation: AtomicU64,
    stopped: AtomicBool,
    in_io: AtomicBool,
    exited: AtomicBool,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Worker {
    /// Opens a worker writing under `dir` and starts its thread.
    ///
    /// Upstream: `rows_io.zig:89  pub fn open`.
    pub fn open(
        dir: &str,
        limit: u64,
        eviction_allowance: u64,
        io: rows_file::IO,
    ) -> std::io::Result<Arc<Worker>> {
        let w = Arc::new(Worker {
            dir: dir.to_string(),
            io: Mutex::new(io),
            limit: AtomicU64::new(limit),
            eviction_allowance,
            slots: Mutex::new(Slots {
                slots: std::array::from_fn(|_| None),
                used: 0,
                eviction_used: 0,
            }),
            generation: AtomicU64::new(1),
            stopped: AtomicBool::new(false),
            in_io: AtomicBool::new(false),
            exited: AtomicBool::new(false),
            thread: Mutex::new(None),
        });
        let worker = w.clone();
        let handle = std::thread::Builder::new()
            .name("tf-rows-io".to_string())
            .spawn(move || run(worker))
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        *w.thread.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
        Ok(w)
    }

    fn lock_slots(&self) -> MutexGuard<'_, Slots> {
        self.slots.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The file IO calling this worker's writes (upstream tests write
    /// `w.io` directly).
    pub fn set_io(&self, io: rows_file::IO) {
        *self.io.lock().unwrap_or_else(|e| e.into_inner()) = io;
    }

    /// The staging permit's byte limit (upstream tests write `w.limit`
    /// directly).
    pub fn set_limit(&self, limit: u64) {
        self.limit.store(limit, Ordering::Relaxed);
    }

    pub fn limit(&self) -> u64 {
        self.limit.load(Ordering::Relaxed)
    }

    fn fits_sliced_locked(&self, s: &Slots, amount: u64) -> bool {
        let limit = self.limit();
        amount == 0
            || amount <= limit.saturating_sub(s.used)
            || (amount > limit && s.used == 0)
    }

    fn eviction_limit_locked(&self) -> u64 {
        std::cmp::max(self.limit(), self.eviction_allowance)
    }

    /// Whether a staging slot is free and the worker is not stopping.
    ///
    /// Upstream: `rows_io.zig:103  pub fn hasSlot`.
    pub fn has_slot(&self) -> bool {
        let s = self.lock_slots();
        if self.stopped.load(Ordering::Acquire) {
            return false;
        }
        s.slots.iter().any(|x| x.is_none())
    }

    /// Whether `amount` fits the sliced permit now (one file over the whole
    /// permit goes alone when empty).
    ///
    /// Upstream: `rows_io.zig:112  pub fn canCharge`.
    pub fn can_charge(&self, amount: u64) -> bool {
        let s = self.lock_slots();
        !self.stopped.load(Ordering::Acquire) && self.fits_sliced_locked(&s, amount)
    }

    /// Charges `amount` against the sliced permit, or refuses.
    ///
    /// Upstream: `rows_io.zig:122  pub fn chargeFile`.
    pub fn charge_file(&self, amount: u64) -> bool {
        let mut s = self.lock_slots();
        if self.stopped.load(Ordering::Acquire) || !self.fits_sliced_locked(&s, amount) {
            return false;
        }
        s.used += amount;
        true
    }

    /// Returns a file's charge.
    ///
    /// Upstream: `rows_io.zig:130  pub fn releaseCharge`.
    pub fn release_charge(&self, amount: u64) {
        if amount == 0 {
            return;
        }
        let mut s = self.lock_slots();
        s.used -= amount;
    }

    /// A sliced job takes a free slot (the caller checked `has_slot`).
    ///
    /// Upstream: `rows_io.zig:137  pub fn submitSliced`.
    pub fn submit_sliced(&self, j: Arc<Job>) {
        let mut s = self.lock_slots();
        for slot in &mut s.slots {
            if slot.is_none() {
                *slot = Some(j);
                return;
            }
        }
        unreachable!("a free slot was checked before submit_sliced");
    }

    /// Whether an eviction job of `amount` fits the eviction allowance and a
    /// slot is free.
    ///
    /// Upstream: `rows_io.zig:151  pub fn fitsEviction`.
    pub fn fits_eviction(&self, amount: u64) -> bool {
        let s = self.lock_slots();
        if self.stopped.load(Ordering::Acquire)
            || amount > self.eviction_limit_locked().saturating_sub(s.eviction_used)
        {
            return false;
        }
        s.slots.iter().any(|x| x.is_none())
    }

    /// Whether whole-image jobs in flight alone keep `amount` out of the
    /// eviction allowance.
    ///
    /// Upstream: `rows_io.zig:160  pub fn busyEviction`.
    pub fn busy_eviction(&self, amount: u64) -> bool {
        let s = self.lock_slots();
        if self.stopped.load(Ordering::Acquire) || amount > self.eviction_limit_locked() {
            return false;
        }
        s.slots.iter().any(|x| x.is_some())
    }

    /// A whole-image eviction job takes a free slot and its staged bytes.
    ///
    /// Upstream: `rows_io.zig:168  pub fn submitEviction`.
    pub fn submit_eviction(&self, j: Arc<Job>) {
        let mut s = self.lock_slots();
        debug_assert!(j.staged <= self.eviction_limit_locked().saturating_sub(s.eviction_used));
        for i in 0..s.slots.len() {
            if s.slots[i].is_none() {
                s.eviction_used += j.staged;
                s.slots[i] = Some(j);
                return;
            }
        }
        unreachable!("a free slot was checked before submit_eviction");
    }

    /// Whether a normal job of `amount` fits the sliced permit and a slot is
    /// free.
    ///
    /// Upstream: `rows_io.zig:180  pub fn fits`.
    pub fn fits(&self, amount: u64) -> bool {
        let s = self.lock_slots();
        let limit = self.limit();
        if self.stopped.load(Ordering::Acquire) || amount > limit.saturating_sub(s.used) {
            return false;
        }
        s.slots.iter().any(|x| x.is_none())
    }

    /// Whether the jobs in flight alone keep `amount` out.
    ///
    /// Upstream: `rows_io.zig:189  pub fn busy`.
    pub fn busy(&self, amount: u64) -> bool {
        let s = self.lock_slots();
        if self.stopped.load(Ordering::Acquire) || amount > self.limit() {
            return false;
        }
        s.slots.iter().any(|x| x.is_some())
    }

    /// A normal job takes a free slot and its staged bytes.
    ///
    /// Upstream: `rows_io.zig:197  pub fn submit`.
    pub fn submit(&self, j: Arc<Job>) {
        let mut s = self.lock_slots();
        debug_assert!(j.staged <= self.limit().saturating_sub(s.used));
        for i in 0..s.slots.len() {
            if s.slots[i].is_none() {
                s.used += j.staged;
                s.slots[i] = Some(j);
                return;
            }
        }
        unreachable!("a free slot was checked before submit");
    }

    /// Completed jobs stay owned here until the engine takes them, oldest
    /// first, retaining their permits meanwhile.
    ///
    /// Upstream: `rows_io.zig:210  pub fn take`.
    pub fn take(&self) -> Option<Arc<Job>> {
        let mut s = self.lock_slots();
        let i = Self::oldest(&s, |j| j.done.load(Ordering::Acquire))?;
        let j = s.slots[i].take()?;
        if j.sliced {
            let mut files = j.files.lock().unwrap_or_else(|e| e.into_inner());
            for f in files.iter_mut() {
                if f.charge > 0 {
                    s.used -= f.charge;
                    f.charge = 0;
                }
            }
        } else if j.eviction {
            s.eviction_used -= j.staged;
        } else {
            s.used -= j.staged;
        }
        Some(j)
    }

    /// The slot of the earliest staged job `ok` accepts: ids rise as jobs
    /// are staged, whichever slot each took.
    fn oldest<F: Fn(&Job) -> bool>(s: &Slots, ok: F) -> Option<usize> {
        let mut out: Option<usize> = None;
        let mut best: u64 = u64::MAX;
        for (i, slot) in s.slots.iter().enumerate() {
            if let Some(j) = slot
                && ok(j)
                && j.id < best
            {
                out = Some(i);
                best = j.id;
            }
        }
        out
    }

    /// Whether a current-generation job that can still publish `name` is in
    /// flight.
    ///
    /// Upstream: `rows_io.zig:247  pub fn names`.
    pub fn names(&self, name: rows_chain::Name) -> bool {
        let s = self.lock_slots();
        let generation = self.generation.load(Ordering::Acquire);
        s.slots.iter().any(|slot| {
            slot.as_ref().is_some_and(|j| {
                j.generation == generation && !lost(j) && j.name == name
            })
        })
    }

    /// Whether any job lists `stem`'s block.
    ///
    /// Upstream: `rows_io.zig:255  pub fn wanted`.
    pub fn wanted(&self, stem: rows_chain::Stem) -> bool {
        let s = self.lock_slots();
        s.slots
            .iter()
            .any(|slot| slot.as_ref().is_some_and(|j| lists(j, stem)))
    }

    /// Replaces `set` with the blocks jobs that can still publish write; a
    /// job that skipped a block writes none of it.
    ///
    /// Upstream: `rows_io.zig:263  pub fn promised`.
    pub fn promised(&self, set: &mut Promised) {
        self.promised_except(set, None);
    }

    /// As `promised`, without `skip`'s blocks: an eviction cannot trust a
    /// gather that abandons with its RAM entry.
    ///
    /// Upstream: `rows_io.zig:268  pub fn promisedExcept`.
    pub fn promised_except(&self, set: &mut Promised, skip: Option<&Job>) {
        set.clear();
        let s = self.lock_slots();
        let generation = self.generation.load(Ordering::Acquire);
        for slot in &s.slots {
            let Some(j) = slot else { continue };
            if skip.is_some_and(|skip| std::ptr::eq(&**j, skip)) {
                continue;
            }
            if j.generation != generation || lost(j) {
                continue;
            }
            let files = j.files.lock().unwrap_or_else(|e| e.into_inner());
            let blocks = files.len().saturating_sub(1);
            for f in &files[..blocks] {
                set.insert(rows_chain::stem(f.trailer.name), ());
            }
        }
    }

    /// Longest position among live current-generation jobs matching
    /// `match_fn`.
    ///
    /// Upstream: `rows_io.zig:284  pub fn longestMatching` (upstream's
    /// comptime callback is this closure).
    pub fn longest_matching<F>(&self, match_fn: F) -> Option<u32>
    where
        F: Fn(u32, &[u32], &[Span], &[u32]) -> bool,
    {
        let s = self.lock_slots();
        let generation = self.generation.load(Ordering::Acquire);
        let mut best: Option<u32> = None;
        for slot in &s.slots {
            let Some(j) = slot else { continue };
            if j.generation != generation || lost(j) {
                continue;
            }
            if best.is_some_and(|b| j.at <= b) {
                continue;
            }
            if match_fn(j.at, &j.tokens, &j.spans, &j.starts) {
                best = Some(j.at);
            }
        }
        best
    }

    /// Whether a finished job waits to be taken.
    ///
    /// Upstream: `rows_io.zig:301  pub fn ready`.
    pub fn ready(&self) -> bool {
        let s = self.lock_slots();
        s.slots
            .iter()
            .any(|slot| slot.as_ref().is_some_and(|j| j.done.load(Ordering::Acquire)))
    }

    /// The jobs the store's close must report on.
    ///
    /// Upstream: `rows_io.zig:308  pub fn cancellations`.
    pub fn cancellations(&self) -> [Option<Arc<Job>>; MAX_JOBS] {
        let s = self.lock_slots();
        std::array::from_fn(|i| s.slots[i].clone())
    }

    /// The number of occupied slots.
    ///
    /// Upstream: `rows_io.zig:314  pub fn pending`.
    pub fn pending(&self) -> usize {
        let s = self.lock_slots();
        s.slots.iter().filter(|x| x.is_some()).count()
    }

    /// The sliced and eviction bytes held.
    ///
    /// Upstream: `rows_io.zig:322  pub fn bytes`.
    pub fn bytes(&self) -> u64 {
        let s = self.lock_slots();
        s.used + s.eviction_used
    }

    /// The sliced permit's used bytes.
    ///
    /// Upstream: `rows_io.zig:328  pub fn slicedUsed`.
    pub fn sliced_used(&self) -> u64 {
        let s = self.lock_slots();
        s.used
    }

    /// The bytes reserved by jobs in flight.
    ///
    /// Upstream: `rows_io.zig:334  pub fn reserved`.
    pub fn reserved(&self) -> u64 {
        let s = self.lock_slots();
        s.slots
            .iter()
            .filter_map(|slot| slot.as_ref())
            .map(|j| j.bytes)
            .sum()
    }

    /// The current generation number a new job carries.
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// No old job can publish after this returns; publication belongs only to
    /// the engine.
    ///
    /// Upstream: `rows_io.zig:345  pub fn fence`.
    pub fn fence(&self) {
        let _ = self.generation.fetch_add(1, Ordering::AcqRel);
    }

    /// Whether `j` is still the current generation and the worker is
    /// running.
    ///
    /// Upstream: `rows_io.zig:349  pub fn valid`.
    pub fn valid(&self, j: &Job) -> bool {
        !self.stopped.load(Ordering::Acquire)
            && j.generation == self.generation.load(Ordering::Acquire)
    }

    /// The next untaken job, oldest first (the worker's own loop).
    ///
    /// Upstream: `rows_io.zig:353  fn next`.
    fn next(&self) -> Option<Arc<Job>> {
        let s = self.lock_slots();
        let i = Self::oldest(&s, |j| !j.taken.load(Ordering::Acquire))?;
        let j = s.slots[i].as_ref()?.clone();
        j.taken.store(true, Ordering::Release);
        Some(j)
    }

    fn free_file_charge(&self, charge: u64) {
        if charge > 0 {
            let mut s = self.lock_slots();
            s.used -= charge;
        }
    }

    /// Writes every file of `j`, waiting for sliced payloads as they are
    /// gathered.
    fn write(&self, j: &Job) -> Result<(), Error> {
        let file_count = {
            let files = j.files.lock().unwrap_or_else(|e| e.into_inner());
            files.len()
        };
        for i in 0..file_count {
            if j.sliced {
                // Blocks per check and holds no lock, so the engine's charges
                // and gathers keep running.
                loop {
                    if !self.valid(j) {
                        return Err(Error::Cancelled);
                    }
                    self.check_abandoned(j)?;
                    let ready = {
                        let files = j.files.lock().unwrap_or_else(|e| e.into_inner());
                        files[i].ready.load(Ordering::Acquire)
                    };
                    if ready {
                        break;
                    }
                    nap();
                }
            }
            if !self.valid(j) {
                return Err(Error::Cancelled);
            }
            self.check_abandoned(j)?;

            let mut freed: u64 = 0;
            self.in_io.store(true, Ordering::Release);
            let result = (|| -> Result<(), Error> {
                // Take the payload and copy the metadata under a short lock so
                // the worker holds no job lock across a filesystem call: the
                // engine's promises and gathers keep running while a hook is
                // blocked.
                let (trailer, payload, meta_data) = {
                    let mut files = j.files.lock().unwrap_or_else(|e| e.into_inner());
                    let f = &mut files[i];
                    (
                        f.trailer,
                        std::mem::take(&mut f.payload),
                        f.meta.clone(),
                    )
                };
                let kind = Kind::of(trailer.kind);
                let ext = if kind == Kind::State { ".st" } else { ".blk" };
                let hex = rows_chain::hex(&trailer.name);
                let stem = std::str::from_utf8(&hex)
                    .map_err(|_| Error::Io("BadName".to_string()))?;
                let mut writer = rows_file::Writer::open_unique(&self.dir, stem, ext, j.id)
                    .map_err(io_failure)?;
                writer.io = self
                    .io
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let written = (|| -> Result<u64, Error> {
                    let mut off: usize = 0;
                    while off < payload.len() {
                        if !self.valid(j) {
                            return Err(Error::Cancelled);
                        }
                        self.check_abandoned(j)?;
                        let end = std::cmp::min(payload.len(), off + (4 << 20));
                        writer
                            .append(&payload[off..end])
                            .map_err(io_failure)?;
                        off = end;
                    }
                    if !self.valid(j) {
                        return Err(Error::Cancelled);
                    }
                    self.check_abandoned(j)?;
                    let meta: Vec<&[u8]> =
                        meta_data.iter().map(|m| m.as_slice()).collect();
                    let bytes = writer
                        .seal(trailer, &meta, true)
                        .map_err(io_failure)?;
                    if j.verify {
                        verify_file(&writer, trailer, &payload, &meta_data)?;
                    }
                    Ok(bytes)
                })();
                let bytes = match written {
                    Ok(bytes) => bytes,
                    Err(e) => {
                        writer.abort();
                        return Err(e);
                    }
                };
                {
                    let mut files = j.files.lock().unwrap_or_else(|e| e.into_inner());
                    let f = &mut files[i];
                    f.writer = Some(writer);
                    f.bytes = bytes;
                    if j.sliced {
                        f.payload = Vec::new();
                        freed = f.charge;
                        f.charge = 0;
                    }
                }
                Ok(())
            })();
            self.in_io.store(false, Ordering::Release);
            if result.is_err() && j.sliced {
                let charge = {
                    let mut files = j.files.lock().unwrap_or_else(|e| e.into_inner());
                    let f = &mut files[i];
                    f.payload = Vec::new();
                    let c = f.charge;
                    f.charge = 0;
                    c
                };
                self.free_file_charge(charge);
            }
            result?;
            if j.sliced {
                self.free_file_charge(freed);
            }
        }
        if !self.valid(j) {
            return Err(Error::Cancelled);
        }
        self.check_abandoned(j)?;
        Ok(())
    }

    fn check_abandoned(&self, j: &Job) -> Result<(), Error> {
        if j.abandoned.load(Ordering::Acquire) {
            let err = j.abandon_error().unwrap_or_else(|| "Cancelled".to_string());
            return Err(Error::Abandoned(err));
        }
        Ok(())
    }

    /// Stops the worker. A blocked syscall may outlive the deadline; an idle
    /// or waiting worker joins briefly to unlink `.part` files.
    ///
    /// Upstream: `rows_io.zig:443  pub fn close`.
    pub fn close(&self, deadline: i128) {
        self.fence();
        self.stopped.store(true, Ordering::Release);
        let grace = std::cmp::max(deadline, now_ns() + 50 * 1_000_000);
        while !self.exited.load(Ordering::Acquire)
            && (now_ns() < deadline
                || (!self.in_io.load(Ordering::Acquire) && now_ns() < grace))
        {
            nap();
        }
        let handle = self
            .thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(handle) = handle {
            if self.exited.load(Ordering::Acquire) {
                let _ = handle.join();
            } else {
                // the blocked worker outlives the deadline: detach it
                drop(handle);
            }
        }
    }
}

/// Whether the job was abandoned or finished with an error (`failure` is
/// written before `done`).
fn lost(j: &Job) -> bool {
    j.abandoned.load(Ordering::Acquire)
        || (j.done.load(Ordering::Acquire) && j.failure_name().is_some())
}

/// Whether any of a job's wants names `stem`.
fn lists(j: &Job, stem: rows_chain::Stem) -> bool {
    j.wants
        .iter()
        .any(|want| rows_chain::stem(want.name) == stem)
}

/// A file IO error as a worker failure: injected hook names stay, a plain
/// filesystem error is `RowsWrite`.
fn io_failure(e: std::io::Error) -> Error {
    match e.to_string().as_str() {
        "NoSpaceLeft" => Error::Io("NoSpaceLeft".to_string()),
        "SyncFailed" => Error::Io("SyncFailed".to_string()),
        "Cancelled" => Error::Cancelled,
        _ => Error::Io("RowsWrite".to_string()),
    }
}

/// The worker's loop: take, write, finish, until stopped.
fn run(w: Arc<Worker>) {
    while !w.stopped.load(Ordering::Acquire) {
        let Some(j) = w.next() else {
            nap();
            continue;
        };
        let result = w.write(&j);
        if let Err(e) = result {
            if e.is_io_failure() {
                j.io_failure.store(true, Ordering::Release);
            }
            j.set_failure(e.name());
            abort_writers(&j);
        }
        j.done.store(true, Ordering::Release);
    }
    // the worker's own references go; jobs the engine still holds drop with it
    let mut s = w.lock_slots();
    for slot in &mut s.slots {
        *slot = None;
    }
    w.exited.store(true, Ordering::Release);
}

fn abort_writers(j: &Job) {
    let mut files = j.files.lock().unwrap_or_else(|e| e.into_inner());
    for f in files.iter_mut() {
        if let Some(w) = f.writer.as_mut() {
            w.abort();
            f.writer = None;
        }
    }
}

fn verify_file(
    w: &rows_file::Writer,
    trailer: rows_file::Trailer,
    payload: &[u8],
    meta: &[Vec<u8>],
) -> Result<(), Error> {
    let kind = Kind::of(trailer.kind);
    let o = rows_file::open(w.tmp_path(), kind, Some(trailer.name))
        .map_err(|_| Error::VerifyFailed)?;
    let mut expected = trailer;
    expected.payload = payload.len() as u64;
    let mut h = tensorfold_core::wyhash::Wyhash::init(0);
    h.update(payload);
    expected.payload_hash = h.final_();
    let mut mh = tensorfold_core::wyhash::Wyhash::init(1);
    let mut meta_len = 0u64;
    for m in meta {
        meta_len += m.len() as u64;
        mh.update(m);
    }
    expected.meta = meta_len;
    expected.meta_hash = mh.final_();
    if expected.to_bytes() != o.trailer.to_bytes() {
        return Err(Error::VerifyFailed);
    }
    let file = std::fs::File::open(w.tmp_path()).map_err(|_| Error::VerifyFailed)?;
    let mut reader = std::io::BufReader::new(file);
    compare(&mut reader, payload)?;
    for m in meta {
        compare(&mut reader, m)?;
    }
    Ok(())
}

fn compare(reader: &mut impl Read, bytes: &[u8]) -> Result<(), Error> {
    let mut buf = [0u8; 64 << 10];
    let mut done: usize = 0;
    while done < bytes.len() {
        let want = std::cmp::min(buf.len(), bytes.len() - done);
        let n = reader
            .read(&mut buf[..want])
            .map_err(|_| Error::VerifyFailed)?;
        if n == 0 {
            return Err(Error::VerifyFailed);
        }
        if buf[..n] != bytes[done..done + n] {
            return Err(Error::VerifyFailed);
        }
        done += n;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::rows_file::Trailer;

    fn named(b: u8) -> rows_chain::Name {
        [b; 32]
    }

    fn file_of(b: u8, kind: Kind) -> File {
        let mut f = File::new(Trailer::default());
        f.trailer.kind = kind.code();
        f.trailer.name = named(b);
        f
    }

    /// A job as the worker's slots see it: an id, the blocks its state names
    /// and the files it writes (the last is its own).
    fn job(
        id: u64,
        wants: Vec<Want>,
        files: Vec<File>,
    ) -> Arc<Job> {
        Arc::new(Job::new(
            id,
            1,
            [0; 32],
            0,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            wants,
            files,
            0,
            1,
        ))
    }

    fn threadless() -> Worker {
        Worker {
            dir: String::new(),
            io: Mutex::new(rows_file::IO::default()),
            limit: AtomicU64::new(1 << 20),
            eviction_allowance: 0,
            slots: Mutex::new(Slots {
                slots: std::array::from_fn(|_| None),
                used: 0,
                eviction_used: 0,
            }),
            generation: AtomicU64::new(1),
            stopped: AtomicBool::new(false),
            in_io: AtomicBool::new(false),
            exited: AtomicBool::new(false),
            thread: Mutex::new(None),
        }
    }

    /// Mirrors `rows_io.zig:533`: jobs are run and taken in the order they
    /// were staged, whatever slot each holds.
    #[test]
    fn jobs_run_and_are_taken_in_staged_order() {
        let w = threadless();
        let jobs: Vec<Arc<Job>> = (1..=4).map(|id| job(id, Vec::new(), Vec::new())).collect();
        for j in &jobs[0..3] {
            w.submit(j.clone());
        }
        assert_eq!(w.next().unwrap().id, jobs[0].id);
        jobs[0].mark_done();
        assert_eq!(w.take().unwrap().id, jobs[0].id);
        w.submit(jobs[3].clone());
        for j in &jobs[1..] {
            assert_eq!(w.next().unwrap().id, j.id);
        }
        assert!(w.next().is_none());
        for j in &jobs[1..] {
            j.mark_done();
        }
        for j in &jobs[1..] {
            assert_eq!(w.take().unwrap().id, j.id);
        }
        assert!(w.take().is_none());
    }

    /// Mirrors `rows_io.zig:548`: only the blocks a job that can still
    /// publish writes are promised.
    #[test]
    fn only_live_jobs_blocks_are_promised() {
        let w = threadless();
        let wants = vec![
            Want { name: named(1), window: 0, k: 0, bytes: 1 },
            Want { name: named(2), window: 0, k: 1, bytes: 1 },
        ];
        let writes = vec![
            file_of(1, Kind::Block),
            file_of(2, Kind::Block),
            file_of(8, Kind::State),
        ];
        let skips = vec![file_of(3, Kind::Block), file_of(9, Kind::State)];
        let jobs = vec![
            job(1, wants.clone(), writes),
            job(2, wants, skips),
        ];
        for j in &jobs {
            w.submit(j.clone());
        }
        let mut set = Promised::default();
        w.promised(&mut set);
        assert_eq!(set.len(), 3);
        for b in [1u8, 2, 3] {
            assert!(set.contains_key(&rows_chain::stem(named(b))));
        }
        jobs[0].set_failure("NoSpaceLeft".to_string());
        jobs[0].mark_done();
        w.promised(&mut set);
        assert_eq!(set.len(), 1);
        assert!(set.contains_key(&rows_chain::stem(named(3))));
        w.fence();
        w.promised(&mut set);
        assert!(set.is_empty());
    }

    /// Mirrors `rows_io.zig:570`: an eviction's promises leave out the job it
    /// cannot trust.
    #[test]
    fn eviction_promises_leave_out_the_untrusted_job() {
        let w = threadless();
        let wants = vec![
            Want { name: named(1), window: 0, k: 0, bytes: 1 },
            Want { name: named(2), window: 0, k: 1, bytes: 1 },
        ];
        let writes = vec![
            file_of(1, Kind::Block),
            file_of(2, Kind::Block),
            file_of(8, Kind::State),
        ];
        let skips = vec![file_of(3, Kind::Block), file_of(9, Kind::State)];
        let jobs = vec![
            job(1, wants.clone(), writes),
            job(2, wants, skips),
        ];
        for j in &jobs {
            w.submit(j.clone());
        }
        let mut set = Promised::default();
        w.promised_except(&mut set, Some(&jobs[0]));
        assert_eq!(set.len(), 1);
        assert!(set.contains_key(&rows_chain::stem(named(3))));
        w.promised_except(&mut set, None);
        assert_eq!(set.len(), 3);
    }

    /// The port-added walk drives the real worker thread: a job's payload
    /// and metadata land in the published file and verify against the
    /// trailer with the worker's own verification on.
    #[test]
    fn a_job_writes_and_verifies_its_file() {
        let dir = std::env::temp_dir().join(format!("tf-rows-io-{}-live", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let w = Worker::open(
            dir.to_str().unwrap(),
            1 << 20,
            0,
            rows_file::IO::default(),
        )
        .unwrap();
        let mut file = File::new(Trailer::default());
        file.trailer.kind = Kind::State.code();
        file.trailer.name = named(7);
        file.payload = vec![1, 2, 3];
        file.meta = vec![vec![9, 9]];
        let mut j = Job::new(
            1,
            1,
            named(7),
            8,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![file],
            0,
            1,
        );
        j.verify = true;
        let j = Arc::new(j);
        let deadline = now_ns() + 5_000_000_000; // 5 s
        w.submit(j.clone());
        let mut taken = None;
        while now_ns() < deadline {
            if let Some(done) = w.take() {
                taken = Some(done);
                break;
            }
            nap();
        }
        let done = taken.expect("the worker finishes the job");
        assert!(done.failure_name().is_none(), "write failed: {:?}", done.failure_name());
        assert!(!done.io_failed());
        w.close(now_ns() + 2_000_000_000);
        {
            // the engine publishes the sealed files when it takes the job
            let mut files = done.files.lock().unwrap();
            for f in files.iter_mut() {
                f.writer.as_mut().unwrap().publish().unwrap();
            }
        }
        let stem = rows_chain::hex(&named(7));
        let path = dir.join(format!("{}.st", std::str::from_utf8(&stem).unwrap()));
        let got = std::fs::read(&path).unwrap();
        assert_eq!(got.len(), 3 + 2 + 96);
        assert_eq!(&got[..5], &[1, 2, 3, 9, 9]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_io.zig:586`: the idle nap blocks instead of spinning a
    /// core.
    #[test]
    fn the_idle_nap_blocks() {
        let began = now_ns();
        for _ in 0..5 {
            nap();
        }
        assert!(now_ns() - began >= 2 * 1_000_000);
    }
}
