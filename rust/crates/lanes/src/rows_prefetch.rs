//! Disk states read ahead on an I/O thread while their request waits: files
//! checked into host memory, scattered later.
//!
//! Port of `zig/src/core/rows_prefetch.zig` (518 lines): the limits, the
//! read plan and piece records first; the thread and the I/O worker follow.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use tensorfold_core::rows_chain::Name;
use tensorfold_core::rows_file::{self, Kind};
use tensorfold_core::rows_image::{self, Range};

use crate::prompt_cache::Snapshots;
use crate::rows_store::{Error, Rows, State};

/// The reads held at once (`TENSORFOLD_RESTORE_PREFETCH`, 0: off), their
/// bytes, and a request's wait for its read.
///
/// Upstream: `rows_prefetch.zig:14  pub const Limits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub reads: usize,
    pub bytes: u64,
    pub wait_ns: i128,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            reads: 2,
            bytes: 16 << 30,
            wait_ns: 30 * 1_000_000_000,
        }
    }
}

impl Limits {
    /// Reads the bounds from the environment; a malformed value keeps its
    /// default.
    ///
    /// Upstream: `rows_prefetch.zig:20  pub fn fromEnv`.
    pub fn from_env() -> Limits {
        let env = |name: &str| std::env::var(name).unwrap_or_default();
        Limits::from_text(
            &env("TENSORFOLD_RESTORE_PREFETCH"),
            &env("TENSORFOLD_RESTORE_PREFETCH_GIB"),
            &env("TENSORFOLD_RESTORE_PREFETCH_MS"),
        )
    }

    /// Each bound from its text: whole numbers (reads, GiB, milliseconds);
    /// anything else keeps its default.
    ///
    /// Upstream: `rows_prefetch.zig:25  pub fn fromText`.
    pub fn from_text(reads: &str, gib: &str, ms: &str) -> Limits {
        let mut l = Limits::default();
        if let Some(n) = whole(reads) {
            l.reads = n.min(1 << 16) as usize;
        }
        if let Some(n) = whole(gib) {
            l.bytes = n.min(1 << 24) << 30;
        }
        if let Some(n) = whole(ms) {
            l.wait_ns = n.min(1 << 40) as i128 * 1_000_000;
        }
        l
    }
}

fn whole(text: &str) -> Option<u64> {
    let t = text.trim_matches([' ', '\t']);
    let first = t.bytes().next()?;
    if !first.is_ascii_digit() {
        return None;
    }
    t.parse::<u64>().ok()
}

/// One file a state's read takes: name, kind, position, payload, its image
/// ranges and its place in a read's buffer.
///
/// Upstream: `rows_prefetch.zig:47  pub const Piece`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Piece {
    pub name: Name,
    pub kind: Kind,
    pub at: u32,
    pub len: u64,
    pub first: usize,
    pub end: usize,
    pub off: u64,
}

/// Every file a disk state's read takes, in the order `read` scatters them,
/// with their ranges of its image.
///
/// Upstream: `rows_prefetch.zig:50  pub const Plan`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub pieces: Vec<Piece>,
    pub ranges: Vec<Range>,
    /// A read-ahead buffer's bytes: each payload at an aligned offset.
    pub bytes: u64,
}

fn align_up(len: u64) -> u64 {
    len.next_multiple_of(rows_file::ALIGNMENT as u64)
}

impl Plan {
    /// The files of state `s`: its blocks, then its own file.
    ///
    /// Upstream: `rows_prefetch.zig:57  pub fn of`.
    pub fn of<F: Snapshots>(
        r: &Rows,
        family: &mut F,
        s: &State,
    ) -> Result<Plan, Error> {
        let parts = r.parts(family, s.at)?;
        let mut wants = Vec::new();
        r.block_names(&parts, &s.tokens, &s.spans, &s.starts, s.at, &mut wants)?;
        let mut pieces = Vec::new();
        let mut ranges: Vec<Range> = Vec::new();
        let mut off: u64 = 0;
        for w in &wants {
            let first = ranges.len();
            rows_image::block_ranges(
                &parts,
                r.keying.block,
                w.window,
                w.k,
                &mut ranges,
            );
            let len = rows_image::total(&ranges[first..]);
            pieces.push(Piece {
                name: w.name,
                kind: Kind::Block,
                at: 0,
                len,
                first,
                end: ranges.len(),
                off,
            });
            off = off.saturating_add(align_up(len));
        }
        let first = ranges.len();
        rows_image::own_ranges(&parts, s.at, r.keying.block, &mut ranges);
        let len = rows_image::total(&ranges[first..]);
        pieces.push(Piece {
            name: s.name,
            kind: Kind::State,
            at: s.at,
            len,
            first,
            end: ranges.len(),
            off,
        });
        off = off.saturating_add(align_up(len));
        Ok(Plan {
            pieces,
            ranges,
            bytes: off,
        })
    }

    /// Releases the plan's slices.
    ///
    /// Upstream: `rows_prefetch.zig:86  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.pieces.clear();
        self.ranges.clear();
        self.bytes = 0;
    }

    pub fn ranges_of(&self, x: Piece) -> &[Range] {
        &self.ranges[x.first..x.end]
    }

    /// Whether `o` reads the same files, each of the same payload.
    ///
    /// Upstream: `rows_prefetch.zig:96  pub fn same`.
    pub fn same(&self, o: &Plan) -> bool {
        if self.pieces.len() != o.pieces.len() {
            return false;
        }
        self.pieces.iter().zip(&o.pieces).all(|(x, y)| {
            x.name == y.name
                && x.kind == y.kind
                && x.at == y.at
                && x.len == y.len
        })
    }
}

/// A file's extension in the store by its kind.
///
/// Upstream: `rows_prefetch.zig:104  pub fn ext`.
pub fn ext(kind: Kind) -> &'static str {
    if kind == Kind::Block { ".blk" } else { ".st" }
}

/// One read's phase.
///
/// Upstream: `rows_prefetch.zig:108  pub const Phase`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    #[default]
    Queued,
    Reading,
    Ready,
    Failed,
}


/// The reads' running counters.
///
/// Upstream: `rows_prefetch.zig:131  pub const Counts`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub made: u64,
    pub freed: u64,
    pub used: u64,
    pub failed: u64,
    pub cancelled: u64,
    pub timeouts: u64,
}

/// The prefetcher's status snapshot.
///
/// Upstream: `rows_prefetch.zig:164  pub fn snapshot`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub counts: Counts,
    pub held_reads: usize,
    pub held_bytes: u64,
    /// Bytes of buffers in settled (ready or failed) reads.
    pub allocated: u64,
    /// Settled (ready or failed) reads listed.
    pub settled: usize,
}

/// One state read ahead: its files, the buffer the I/O thread filled, and
/// what the read found.
///
/// Upstream: `rows_prefetch.zig:111  pub const Read` (the mutable fields sit
/// under one short mutex so the engine and I/O thread share it safely).
pub struct Read {
    pub name: Name,
    pub plan: Plan,
    pub since: i128,
    inner: std::sync::Mutex<ReadInner>,
    cancel: AtomicBool,
}

#[derive(Debug)]
struct ReadInner {
    buf: Vec<u8>,
    phase: Phase,
    borrowed: bool,
    late: bool,
    used: bool,
    disk: u64,
    ns: i128,
    err: Option<Error>,
}

impl Read {
    fn new(name: Name, plan: Plan, since: i128) -> Read {
        Read {
            name,
            plan,
            since,
            inner: std::sync::Mutex::new(ReadInner {
                buf: Vec::new(),
                phase: Phase::Queued,
                borrowed: false,
                late: false,
                used: false,
                disk: 0,
                ns: 0,
                err: None,
            }),
            cancel: AtomicBool::new(false),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ReadInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The read's phase.
    pub fn phase(&self) -> Phase {
        self.lock().phase
    }

    /// Its disk bytes read.
    pub fn disk(&self) -> u64 {
        self.lock().disk
    }

    /// Its read time in nanoseconds.
    pub fn ns(&self) -> i128 {
        self.lock().ns
    }

    /// Its failure, when the read failed.
    pub fn error_name(&self) -> Option<&'static str> {
        self.lock().err.as_ref().map(|e| e.name())
    }

    /// Calls `f` with `p`'s payload bytes from the read-ahead buffer.
    pub fn with_payload<R>(&self, p: Piece, f: impl FnOnce(&[u8]) -> R) -> R {
        let inner = self.lock();
        f(&inner.buf[p.off as usize..][..p.len as usize])
    }
}

/// A test's ear for a finished read, kept as a boxed callback.
///
/// Upstream: `rows_prefetch.zig:134  pub const Notify`.
pub type Notify = Arc<dyn Fn() + Send + Sync>;

struct PState {
    reads: Vec<Arc<Read>>,
    held_reads: usize,
    held_bytes: u64,
    stopping: bool,
    notifying: bool,
    notify: Option<Notify>,
    counts: Counts,
}

/// The prefetcher: bounded read-ahead on a thread, checked into host memory.
///
/// Upstream: `rows_prefetch.zig:137  pub const Prefetch`.
/// A test's reader in place of `read_files` (upstream's `f.reader` slot).
pub type TestReader = fn(&Prefetch, &Read) -> Result<(Vec<u8>, u64), Error>;

pub struct Prefetch {
    limits: std::sync::Mutex<Limits>,
    reader: std::sync::Mutex<Option<TestReader>>,
    dir: String,
    block: u32,
    state: std::sync::Mutex<PState>,
    cond: std::sync::Condvar,
    exited: AtomicBool,
    thread: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
    me: std::sync::Mutex<std::sync::Weak<Prefetch>>,
}

impl Prefetch {
    fn lock(&self) -> std::sync::MutexGuard<'_, PState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn current_limits(&self) -> Limits {
        *self.limits.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The test seam for upstream's `f.limits = ...` write.
    pub fn set_limits(&self, limits: Limits) {
        *self.limits.lock().unwrap_or_else(|e| e.into_inner()) = limits;
    }

    /// The test seam for upstream's `f.reader = ...` injection.
    pub fn set_reader(
        &self,
        reader: Option<TestReader>,
    ) {
        *self.reader.lock().unwrap_or_else(|e| e.into_inner()) = reader;
    }

    /// Whether the I/O thread is running (upstream's `f.thread != null`).
    pub fn has_thread(&self) -> bool {
        self.thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    /// Whether reads may start (reads above 0).
    ///
    /// Upstream: `rows_prefetch.zig:159  pub fn on`.
    pub fn on(&self) -> bool {
        self.current_limits().reads > 0
    }

    /// The current limits (upstream's direct `f.limits` read in
    /// `lane_host_fetch.zig:42`).
    pub fn limits(&self) -> Limits {
        self.current_limits()
    }

    /// Counters, held reads and their bytes.
    ///
    /// Upstream: `rows_prefetch.zig:164  pub fn snapshot`.
    pub fn snapshot(&self) -> Snapshot {
        let s = self.lock();
        let mut allocated: u64 = 0;
        let mut settled: usize = 0;
        for rd in &s.reads {
            let inner = rd.lock();
            if matches!(inner.phase, Phase::Ready | Phase::Failed) {
                allocated += inner.buf.len() as u64;
                settled += 1;
            }
        }
        Snapshot {
            counts: s.counts,
            held_reads: s.held_reads,
            held_bytes: s.held_bytes,
            allocated,
            settled,
        }
    }

    /// The test seam for upstream's `f.notify` write.
    pub fn set_notify(&self, notify: Notify) {
        self.lock().notify = Some(notify);
    }

    fn find(s: &PState, name: Name) -> Option<usize> {
        s.reads.iter().position(|r| r.name == name)
    }

    /// Disk state `i` read ahead, or joined if one reads it already; None
    /// past the bounds or off.
    ///
    /// Upstream: `rows_prefetch.zig:184  pub fn start`.
    pub fn start<F: Snapshots>(
        &self,
        r: &mut Rows,
        family: &mut F,
        i: usize,
    ) -> Option<Name> {
        if !self.on() {
            return None;
        }
        let sname = r.states[i].name;
        let mut st = self.lock();
        if st.stopping {
            return None;
        }
        if Self::find(&st, sname).is_some() {
            return Some(sname);
        }
        let limits = self.current_limits();
        if st.held_reads >= limits.reads {
            return None;
        }
        let plan = match Plan::of(r, family, &r.states[i]) {
            Ok(p) => p,
            Err(_) => return None,
        };
        let mut all_cached = true;
        for piece in &plan.pieces {
            if r.read_cache.get(piece.name, piece.kind).is_none() {
                all_cached = false;
                break;
            }
        }
        if all_cached {
            return None;
        }
        let now = crate::rows_io::now_ns();
        if plan.bytes > limits.bytes.saturating_sub(st.held_bytes) {
            return None;
        }
        if !self.spawn() {
            return None;
        }
        let rd = Arc::new(Read::new(sname, plan, now));
        st.held_reads += 1;
        st.held_bytes += rd.plan.bytes;
        st.counts.made += 1;
        st.reads.push(rd);
        self.cond.notify_one();
        Some(sname)
    }

    fn spawn(&self) -> bool {
        if self.thread.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
            return true;
        }
        if !self.exited.load(std::sync::atomic::Ordering::Acquire) {
            return false;
        }
        // `start` holds the state lock and already refused a stopping
        // prefetcher; spawning must not re-lock it.
        let Some(me) = self.me.lock().unwrap_or_else(|e| e.into_inner()).upgrade()
        else {
            return false;
        };
        self.exited.store(false, std::sync::atomic::Ordering::Release);
        match std::thread::Builder::new()
            .name("tf-rows-prefetch".to_string())
            .spawn(move || run(me))
        {
            Ok(h) => {
                *self.thread.lock().unwrap_or_else(|e| e.into_inner()) = Some(h);
                true
            }
            Err(_) => {
                self.exited.store(true, std::sync::atomic::Ordering::Release);
                false
            }
        }
    }

    /// `name`'s read phase, when the read is still listed (for the refusal
    /// walks' settled check).
    pub fn phase_of(&self, name: Name) -> Option<Phase> {
        let st = self.lock();
        let i = Self::find(&st, name)?;
        Some(st.reads[i].phase())
    }

    /// Whether a request still waits for `name`'s read: queued or reading,
    /// inside the bound (passing it counts once).
    ///
    /// Upstream: `rows_prefetch.zig:236  pub fn pending`.
    pub fn pending(&self, name: Name) -> bool {
        self.pending_since(name, None)
    }

    /// A preceding staged save shares the request's wait bound with its read.
    ///
    /// Upstream: `rows_prefetch.zig:241  pub fn pendingSince`.
    pub fn pending_since(&self, name: Name, since: Option<i128>) -> bool {
        let rd = {
            let st = self.lock();
            let Some(i) = Self::find(&st, name) else {
                return false;
            };
            st.reads[i].clone()
        };
        let mut inner = rd.lock();
        if inner.phase != Phase::Queued && inner.phase != Phase::Reading {
            return false;
        }
        let now = crate::rows_io::now_ns();
        if now - since.unwrap_or(rd.since) < self.current_limits().wait_ns {
            return true;
        }
        if !inner.late {
            inner.late = true;
            drop(inner);
            let mut st = self.lock();
            st.counts.timeouts += 1;
        }
        false
    }

    /// `name`'s finished read when it reads `plan`'s files; else None, and a
    /// read still going goes.
    ///
    /// Upstream: `rows_prefetch.zig:253  pub fn take`.
    pub fn take(&self, name: Name, plan: &Plan) -> Option<Arc<Read>> {
        let mut st = self.lock();
        let i = Self::find(&st, name)?;
        let rd = st.reads[i].clone();
        let ready = {
            let mut inner = rd.lock();
            if inner.phase == Phase::Ready && rd.plan.same(plan) {
                if !inner.used {
                    st.counts.used += 1;
                    inner.used = true;
                }
                true
            } else {
                false
            }
        };
        if ready {
            return Some(rd);
        }
        st.reads.remove(i);
        drop_locked(&mut st, &rd);
        None
    }

    /// Reads no queued request names any more go (engine thread).
    ///
    /// Upstream: `rows_prefetch.zig:268  pub fn sweep`.
    pub fn sweep(&self, named: &dyn Fn(Name) -> bool) {
        let mut st = self.lock();
        let mut i = 0;
        while i < st.reads.len() {
            if named(st.reads[i].name) {
                i += 1;
                continue;
            }
            let rd = st.reads.remove(i);
            drop_locked(&mut st, &rd);
        }
    }

    /// `name`'s read, if any, out of the list and freed (engine thread).
    ///
    /// Upstream: `rows_prefetch.zig:282  pub fn forget`.
    pub fn forget(&self, name: Name) {
        let mut st = self.lock();
        if let Some(i) = Self::find(&st, name) {
            let rd = st.reads.remove(i);
            drop_locked(&mut st, &rd);
        }
    }

    /// Cancels all reads and joins within the normal stop budget.
    ///
    /// Upstream: `rows_prefetch.zig:306  pub fn stop`.
    pub fn stop(&self) {
        self.stop_at(crate::rows_io::now_ns() + 5 * 1_000_000_000);
    }

    /// A blocked read retains only private memory after the owner's deadline.
    ///
    /// Upstream: `rows_prefetch.zig:311  pub fn stopAt`.
    pub fn stop_at(&self, deadline: i128) {
        {
            let mut st = self.lock();
            st.stopping = true;
            st.notify = None;
            let reads = std::mem::take(&mut st.reads);
            for rd in reads {
                drop_locked(&mut st, &rd);
            }
            self.cond.notify_all();
        }
        while !self.exited.load(std::sync::atomic::Ordering::Acquire)
            && crate::rows_io::now_ns() < deadline
        {
            crate::rows_io::nap();
        }
        while self.lock().notifying {
            crate::rows_io::nap();
        }
        let handle = self
            .thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(h) = handle {
            if self.exited.load(std::sync::atomic::Ordering::Acquire) {
                let _ = h.join();
            } else {
                drop(h);
            }
        }
    }

    /// Stops and releases the owner's prefetcher.
    ///
    /// Upstream: `rows_prefetch.zig:326  pub fn destroy`.
    pub fn destroy(&self) {
        self.stop_at(crate::rows_io::now_ns());
    }

    fn next_locked(st: &PState) -> Option<Arc<Read>> {
        st.reads
            .iter()
            .find(|r| r.lock().phase == Phase::Queued)
            .cloned()
    }

    fn borrow_block(&self, piece: Piece) -> Option<Block> {
        if piece.kind != Kind::Block {
            return None;
        }
        let st = self.lock();
        for rd in &st.reads {
            {
                let inner = rd.lock();
                if inner.phase != Phase::Ready {
                    continue;
                }
            }
            for p in &rd.plan.pieces {
                if p.kind != Kind::Block
                    || p.at != piece.at
                    || p.len != piece.len
                    || p.name != piece.name
                {
                    continue;
                }
                let mut inner = rd.lock();
                debug_assert!(!inner.borrowed);
                inner.borrowed = true;
                return Some(Block {
                    read: rd.clone(),
                    piece: *p,
                });
            }
        }
        None
    }

    fn return_block(&self, block: Block) {
        let mut st = self.lock();
        let mut inner = block.read.lock();
        inner.borrowed = false;
        if block.read.cancel.load(std::sync::atomic::Ordering::Acquire) {
            st.held_reads = st.held_reads.saturating_sub(1);
            st.held_bytes = st.held_bytes.saturating_sub(block.read.plan.bytes);
            st.counts.freed += 1;
        }
    }

    /// Every file of `rd`, checked as a synchronous read checks it, its
    /// payload into the buffer (the I/O thread).
    ///
    /// Upstream: `rows_prefetch.zig:464  pub fn readFiles`.
    pub fn read_files(&self, rd: &Read) -> Result<(Vec<u8>, u64), Error> {
        let mut buf = vec![0u8; rd.plan.bytes as usize];
        let mut disk: u64 = 0;
        for p in &rd.plan.pieces {
            if rd.cancel.load(std::sync::atomic::Ordering::Acquire) {
                return Err(Error::Cancelled);
            }
            if let Some(block) = self.borrow_block(*p) {
                block.read.with_payload(block.piece, |bytes| {
                    buf[p.off as usize..p.off as usize + p.len as usize]
                        .copy_from_slice(bytes);
                });
                self.return_block(block);
                continue;
            }
            let hex = tensorfold_core::rows_chain::hex(&p.name);
            let stem = std::str::from_utf8(&hex).map_err(|_| Error::RowsRead)?;
            let path = rows_file::path(&self.dir, stem, ext(p.kind), false);
            let o = rows_file::open(&path, p.kind, Some(p.name))
                .map_err(Error::from)?;
            if o.trailer.payload != p.len
                || o.trailer.block != self.block
                || o.trailer.at != p.at
            {
                return Err(Error::RowsRead);
            }
            let off = p.off as usize;
            o.payload(&mut buf[off..]).map_err(Error::from)?;
            disk += o.trailer.payload
                + o.trailer.meta
                + std::mem::size_of::<rows_file::Trailer>() as u64;
        }
        Ok((buf, disk))
    }
}

struct Block {
    read: Arc<Read>,
    piece: Piece,
}

fn drop_locked(st: &mut PState, rd: &Read) {
    if !rd.lock().used {
        st.counts.cancelled += 1;
    }
    {
        let inner = rd.lock();
        if inner.phase == Phase::Reading || inner.borrowed {
            rd.cancel.store(true, std::sync::atomic::Ordering::Release);
            return;
        }
    }
    release_locked(st, rd);
}

fn release_locked(st: &mut PState, rd: &Read) {
    st.held_reads = st.held_reads.saturating_sub(1);
    st.held_bytes = st.held_bytes.saturating_sub(rd.plan.bytes);
    st.counts.freed += 1;
}

fn run(f: Arc<Prefetch>) {
    let mut st = f.lock();
    while !st.stopping {
        let Some(rd) = Prefetch::next_locked(&st) else {
            st = f.cond.wait(st).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        rd.lock().phase = Phase::Reading;
        drop(st);
        let t0 = crate::rows_io::now_ns();
        let test_reader = *f.reader.lock().unwrap_or_else(|e| e.into_inner());
        let res = match test_reader {
            Some(read) => read(&f, &rd),
            None => f.read_files(&rd),
        };
        let ns = crate::rows_io::now_ns() - t0;
        st = f.lock();
        {
            let mut inner = rd.lock();
            if rd.cancel.load(std::sync::atomic::Ordering::Acquire) {
                drop(inner);
                release_locked(&mut st, &rd);
                continue;
            }
            inner.ns = ns;
            match res {
                Ok((buf, disk)) => {
                    inner.buf = buf;
                    inner.disk = disk;
                    inner.err = None;
                    inner.phase = Phase::Ready;
                }
                Err(err) => {
                    // upstream's fill allocates the read's staged buffer
                    // before the reader runs, so a failed read keeps its
                    // charge until it is freed
                    inner.buf = vec![0u8; rd.plan.bytes as usize];
                    inner.err = Some(err);
                    inner.phase = Phase::Failed;
                    st.counts.failed += 1;
                }
            }
        }
        if let Some(n) = st.notify.clone() {
            st.notifying = true;
            drop(st);
            n();
            let mut st2 = f.lock();
            st2.notifying = false;
            st = st2;
        }
    }
    drop(st);
    f.exited.store(true, std::sync::atomic::Ordering::Release);
}

/// A store's prefetcher, made at first use with the environment's limits;
/// `notify` is set if none is.
///
/// Upstream: `rows_prefetch.zig:415  pub fn ensure`.
pub fn ensure(
    r: &mut Rows,
    notify: Option<Notify>,
) -> Option<Arc<Prefetch>> {
    if r.fetch.is_none() {
        let f = make(r, Limits::from_env())?;
        r.fetch = Some(f);
    }
    let f = r.fetch.as_ref()?.clone();
    if let Some(n) = notify {
        let mut st = f.lock();
        if st.notify.is_none() {
            st.notify = Some(n);
        }
    }
    Some(f)
}

/// A prefetcher for `r` under `limits` (its thread starts with the first
/// read); `r` owns it from here.
///
/// Upstream: `rows_prefetch.zig:425  pub fn make`.
pub fn make(r: &mut Rows, limits: Limits) -> Option<Arc<Prefetch>> {
    let f = Arc::new(Prefetch {
        limits: std::sync::Mutex::new(limits),
        reader: std::sync::Mutex::new(None),
        dir: r.dir.clone(),
        block: r.keying.block,
        state: std::sync::Mutex::new(PState {
            reads: Vec::new(),
            held_reads: 0,
            held_bytes: 0,
            stopping: false,
            notifying: false,
            notify: None,
            counts: Counts::default(),
        }),
        cond: std::sync::Condvar::new(),
        exited: AtomicBool::new(true),
        thread: std::sync::Mutex::new(None),
        me: std::sync::Mutex::new(std::sync::Weak::new()),
    });
    *f.me.lock().unwrap_or_else(|e| e.into_inner()) =
        Arc::downgrade(&f);
    r.fetch = Some(f.clone());
    Some(f)
}

/// A compatible staged save is not readable until the engine publishes its
/// complete files and state index.
///
/// Upstream: `rows_prefetch.zig:436  pub fn writing`.
pub fn writing<F: Snapshots>(
    s: &mut crate::prompt_cache::Store<F>,
    prompt: &[u32],
    starts: &[u32],
    spans: &[crate::cache_modes::Span],
) -> Option<Name> {
    let have = s.find(prompt, starts, spans);
    let at0 = have
        .and_then(|id| s.entries.iter().find(|e| e.id == id))
        .map(|e| e.at)
        .unwrap_or(0);
    let StoreParts { r, family, budget, most } = {
        let crate::prompt_cache::Store { disk, family, budget, most, .. } = s;
        let r = disk.as_ref()?;
        StoreParts {
            r,
            family,
            budget: *budget,
            most: *most,
        }
    };
    let w = r.worker.clone()?;
    let jobs = w.cancellations();
    let mut at = at0;
    let mut name: Option<Name> = None;
    for job in jobs.into_iter().flatten() {
        if job.generation != w.generation() || job.at <= at {
            continue;
        }
        if most == 0 || r.blank_bytes(family, job.at) > budget {
            continue;
        }
        let state = crate::rows_store::State {
            name: job.name,
            at: job.at,
            tokens: job.tokens.clone(),
            spans: job.spans.clone(),
            starts: job.starts.clone(),
            own: 0,
            rows: 0,
            used: 0,
            shared: job.shared,
            written_s: None,
        };
        if !r.matches(&state, prompt, starts, spans) {
            continue;
        }
        name = Some(job.name);
        at = job.at;
    }
    name
}

struct StoreParts<'a, F: Snapshots> {
    r: &'a Rows,
    family: &'a mut F,
    budget: u64,
    most: usize,
}

/// The disk state a lookup of `prompt` would read back now (None: none, or
/// it would not fit), as `read.recall` chooses.
///
/// Upstream: `rows_prefetch.zig:456  pub fn choose`.
pub fn choose<F: Snapshots>(
    s: &mut crate::prompt_cache::Store<F>,
    prompt: &[u32],
    starts: &[u32],
    spans: &[crate::cache_modes::Span],
) -> Option<usize> {
    let have = s.find(prompt, starts, spans);
    let i = crate::rows_select::choose(s, prompt, starts, spans, have).restore?;
    let at = {
        let crate::prompt_cache::Store { disk, .. } = s;
        disk.as_ref()?.states[i].at
    };
    {
        let crate::prompt_cache::Store { disk, family, budget, most, .. } = s;
        let r = disk.as_ref()?;
        if *most == 0 || r.blank_bytes(family, at) > *budget {
            return None;
        }
    }
    Some(i)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port-added walk pins the limits' parsing and the plan alignment.
    #[test]
    fn limits_parse_and_align_the_plan() {
        let l = Limits::from_text("4", "2", "100");
        assert_eq!(l.reads, 4);
        assert_eq!(l.bytes, 2 << 30);
        assert_eq!(l.wait_ns, 100_000_000);
        let d = Limits::from_text("x", " -1", "3ms");
        assert_eq!(d, Limits::default());
        assert_eq!(align_up(0), 0);
        assert_eq!(align_up(1), 16384);
        assert_eq!(align_up(16384), 16384);
        assert_eq!(ext(Kind::Block), ".blk");
        assert_eq!(ext(Kind::State), ".st");
    }
}

#[cfg(test)]
mod thread_tests {
    use super::*;
    use std::sync::Arc;

    /// Mirrors `rows_prefetch.zig:483`: forgetting a borrowed block preserves
    /// its bytes and charge until the copy returns.
    #[test]
    fn forgetting_a_borrowed_block_preserves_it_until_return() {
        let piece = Piece {
            name: [7; 32],
            kind: Kind::Block,
            at: 0,
            len: 1,
            first: 0,
            end: 0,
            off: 0,
        };
        let f = Arc::new(Prefetch {
            limits: std::sync::Mutex::new(Limits::default()),
            reader: std::sync::Mutex::new(None),
            dir: String::new(),
            block: 512,
            state: std::sync::Mutex::new(PState {
                reads: Vec::new(),
                held_reads: 0,
                held_bytes: 0,
                stopping: false,
                notifying: false,
                notify: None,
                counts: Counts::default(),
            }),
            cond: std::sync::Condvar::new(),
            exited: AtomicBool::new(true),
            thread: std::sync::Mutex::new(None),
            me: std::sync::Mutex::new(std::sync::Weak::new()),
        });
        let plan = Plan {
            pieces: vec![piece],
            ranges: Vec::new(),
            bytes: rows_file::ALIGNMENT as u64,
        };
        let rd = Arc::new(Read::new([9; 32], plan, 0));
        {
            let mut inner = rd.lock();
            inner.buf = vec![0u8; rows_file::ALIGNMENT];
            inner.buf[0] = 53;
            inner.phase = Phase::Ready;
        }
        {
            let mut st = f.lock();
            st.reads.push(rd.clone());
            st.held_reads = 1;
            st.held_bytes = rows_file::ALIGNMENT as u64;
        }
        let block = f.borrow_block(piece).expect("borrowed");
        f.forget(rd.name);
        let held = f.snapshot().held_reads;
        let got = block.read.with_payload(block.piece, |b| b[0]);
        f.return_block(block);
        let released = f.snapshot();
        assert_eq!(held, 1);
        assert_eq!(got, 53);
        assert_eq!(released.held_reads, 0);
        assert_eq!(released.counts.freed, 1);
    }
}

