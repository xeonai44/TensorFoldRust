//! Borrowed views into mapped files read again past the page cache, by
//! threads, and pointed at the copies.
//!
//! Port of `zig/src/core/direct_gather.zig` (364 lines). The port drops the
//! explicit allocator, owns its aligned arenas, and represents upstream's
//! `*[]const u8` view targets with [`View`] handles over a shared pointer
//! slot so the read-ahead thread is a plain owned `std::thread` (no raw
//! `Pair` pointer crosses the boundary). `Hook` is a boxed `Send` closure
//! rather than upstream's untyped `{ctx, run}` pair.

use std::ffi::CString;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::direct_io;

/// The bytes of one reader's read. Upstream: `chunk` (direct_gather.zig:7).
pub const CHUNK: usize = 8 << 20;
/// Upstream: `max_readers` (direct_gather.zig:8).
pub const MAX_READERS: usize = 16;
/// Files one read may draw on (a loader's held shards). Upstream:
/// `max_sources` (direct_gather.zig:10).
pub const MAX_SOURCES: usize = 64;
/// Ranges closer than this in one file are read as one: the gap costs less
/// than another request (direct_gather.zig:12).
pub const JOIN_GAP: u64 = 1 << 20;

/// One mapped file: its path and the mapping its views point into.
/// Upstream: `Source` (direct_gather.zig:15). The path is a `CString`
/// because `direct_io::File::open` takes a C string, as upstream's
/// `[:0]const u8` path does; the mapping is borrowed for `'a`.
pub struct Source<'a> {
    pub path: CString,
    pub memory: &'a [u8],
}

impl<'a> Source<'a> {
    /// A source over `memory` backed by `path`; `None` when `path` holds a
    /// NUL byte.
    pub fn new(path: &std::path::Path, memory: &'a [u8]) -> Option<Source<'a>> {
        use std::os::unix::ffi::OsStrExt;
        let c = CString::new(path.as_os_str().as_bytes()).ok()?;
        Some(Source { path: c, memory })
    }
}

/// A piece: `len` bytes at file offset `lo` of `file`, read to `dst` within
/// the arena (direct_gather.zig:18).
#[derive(Clone, Copy, Debug)]
struct Piece {
    file: usize,
    lo: u64,
    len: usize,
    dst: usize,
}

/// Upstream: `Range` (direct_gather.zig:19).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Range {
    file: usize,
    lo: u64,
    hi: u64,
}

/// TF_LOAD_DIRECT=0 leaves loaders on their mappings; unset or any other
/// value, they read past the page cache (direct_gather.zig:22).
pub fn enabled() -> bool {
    enabled_value(std::env::var_os("TF_LOAD_DIRECT").as_deref())
}

/// The environment test behind [`enabled`]: only the exact value `"0"` turns
/// reads off.
fn enabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    match value {
        None => true,
        Some(v) => v != "0",
    }
}

/// The read's refusals: upstream's inferred `Error` set of `Gather.read`
/// (`TooManySources`, `UnmappedView`, and `direct_io`'s `File.open` /
/// `File.read` failures), with `OutOfMemory` absent because Rust's `Vec`
/// aborts on allocation failure instead of returning it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooManySources,
    UnmappedView,
    FileNotFound,
    BufferTooSmall,
    ReadFailed,
    EndOfFile,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::TooManySources => "TooManySources",
            Error::UnmappedView => "UnmappedView",
            Error::FileNotFound => "FileNotFound",
            Error::BufferTooSmall => "BufferTooSmall",
            Error::ReadFailed => "ReadFailed",
            Error::EndOfFile => "EndOfFile",
        })
    }
}

impl std::error::Error for Error {}

impl From<direct_io::ReadError> for Error {
    fn from(e: direct_io::ReadError) -> Error {
        match e {
            direct_io::ReadError::FileNotFound => Error::FileNotFound,
            direct_io::ReadError::BufferTooSmall => Error::BufferTooSmall,
            direct_io::ReadError::ReadFailed => Error::ReadFailed,
            direct_io::ReadError::EndOfFile => Error::EndOfFile,
        }
    }
}

/// The shared pointer and length behind a [`View`]. The pointer starts at
/// the caller's mapped bytes and is replaced (by the gathering thread) with
/// the arena copy's address.
struct ViewSlot {
    ptr: AtomicPtr<u8>,
    len: usize,
}

impl ViewSlot {
    fn set_ptr(&self, ptr: *const u8) {
        self.ptr.store(ptr as *mut u8, Ordering::Release);
    }
}

/// One view target: initially the `'a` mapped bytes, then the arena copy
/// after a read. Cloning is internal (the `Pair` job keeps the same slot
/// handle); a caller holds one [`View`] per slot, as upstream holds one
/// `*[]const u8`.
///
/// The bytes a [`View::bytes`] returns stay valid until the next read into
/// that view's arena (upstream's contract: "until the next read", with
/// `Pair`'s two arenas keeping the other read's views readable).
pub struct View<'a> {
    slot: Arc<ViewSlot>,
    _marker: std::marker::PhantomData<&'a [u8]>,
}

impl<'a> View<'a> {
    /// A view of mapped bytes (upstream's initial `[]const u8`).
    pub fn new(bytes: &'a [u8]) -> View<'a> {
        View {
            slot: Arc::new(ViewSlot {
                ptr: AtomicPtr::new(bytes.as_ptr() as *mut u8),
                len: bytes.len(),
            }),
            _marker: std::marker::PhantomData,
        }
    }

    /// The view's bytes (mapped before a read, the arena copy after).
    pub fn bytes(&self) -> &[u8] {
        if self.slot.len == 0 {
            return &[];
        }
        let ptr = self.slot.ptr.load(Ordering::Acquire) as *const u8;
        // SAFETY: the pointer names the mapped slice handed to `View::new`
        // (valid for 'a) or an arena span written by a finished read. The
        // read contract keeps that arena alive until the next read into it;
        // `Pair` fills the other arena while existing views stay readable.
        unsafe { std::slice::from_raw_parts(ptr, self.slot.len) }
    }

    pub fn len(&self) -> usize {
        self.slot.len
    }

    pub fn is_empty(&self) -> bool {
        self.slot.len == 0
    }
}

/// One aligned arena allocation for direct reads. Upstream allocates
/// `alignedAlloc` at `direct_io.alignment` (direct_gather.zig:84); Rust's
/// `Vec` cannot carry that alignment in its type, so the allocation is
/// managed here and is zeroed on allocation (so no uninitialized byte is
/// ever exposed to `pread`).
#[derive(Default)]
struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

impl AlignedBuf {
    #[cfg(test)]
    fn new(len: usize) -> AlignedBuf {
        let mut buf = AlignedBuf::default();
        buf.ensure(len);
        buf
    }

    fn layout(len: usize) -> std::alloc::Layout {
        std::alloc::Layout::from_size_align(len, direct_io::ALIGNMENT)
            .expect("an arena layout at the direct read alignment")
    }

    /// Grow to `len` (upstream: free and `alignedAlloc` when the arena is
    /// smaller than `at`, keeping a larger one; direct_gather.zig:81-85).
    fn ensure(&mut self, len: usize) {
        if self.len >= len {
            return;
        }
        let old = std::mem::take(self);
        drop(old);
        let layout = AlignedBuf::layout(len);
        // SAFETY: `layout` has a non-zero size? `len > self.len >= 0`, so
        // `len > 0`; alloc_zeroed returns an owned allocation with exactly
        // this layout, freed in `Drop`.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        self.ptr = ptr;
        self.len = len;
    }

    fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `ptr`/`len` are the live allocation made in `ensure`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: `ptr`/`len` are the live allocation made in `ensure`, and
        // `&mut self` gives unique access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.len != 0 {
            let layout = AlignedBuf::layout(self.len);
            // SAFETY: `ptr` came from `alloc_zeroed(layout)` in `ensure`
            // and is freed once here.
            unsafe { std::alloc::dealloc(self.ptr, layout) };
            self.ptr = std::ptr::null_mut();
            self.len = 0;
        }
    }
}

// SAFETY: `AlignedBuf` uniquely owns its heap allocation (like `Vec<u8>`),
// and moving it to another thread transfers that ownership; its raw pointer
// is not shared.
unsafe impl Send for AlignedBuf {}

/// The pieces a read will perform, reused by `Pair`'s thread.
struct Plan {
    pieces: Vec<Piece>,
    arena_len: usize,
    /// One placement per view, `None` for an empty view (direct_gather.zig:87-95).
    placements: Vec<Option<(usize, usize)>>,
    /// Owned copies of the source paths, so the read-ahead thread needs no
    /// borrow of the caller's `sources`.
    paths: Vec<CString>,
}

pub struct Gather {
    pub readers: usize,
    arena: AlignedBuf,
}

impl Gather {
    /// Upstream: `Gather.init` (direct_gather.zig:32), clamped to 1..=16.
    pub fn init(readers: usize) -> Gather {
        Gather {
            readers: readers.clamp(1, MAX_READERS),
            arena: AlignedBuf::default(),
        }
    }

    /// Upstream: `Gather.deinit` (direct_gather.zig:36); freeing also
    /// happens on drop.
    pub fn deinit(&mut self) {
        self.arena = AlignedBuf::default();
    }

    /// The arena's bytes (the test's pointer containment check).
    pub fn arena(&self) -> &[u8] {
        self.arena.as_slice()
    }

    /// Each non-empty view re-read from its source's file into the arena
    /// and pointed there, until the next read. Upstream: `Gather.read`
    /// (direct_gather.zig:42).
    pub fn read(
        &mut self,
        sources: &[Source<'_>],
        views: &mut [View<'_>],
    ) -> Result<(), Error> {
        let Some(plan) = self.plan(sources, views)? else {
            return Ok(());
        };
        self.execute(&plan)?;
        let base = self.arena.as_slice().as_ptr();
        apply_views(views, &plan, base);
        Ok(())
    }

    /// Locate, join, cut and place the views without reading
    /// (direct_gather.zig:43-80, 87-95).
    fn plan(
        &self,
        sources: &[Source<'_>],
        views: &[View<'_>],
    ) -> Result<Option<Plan>, Error> {
        if sources.len() > MAX_SOURCES {
            return Err(Error::TooManySources);
        }
        let mut ranges: Vec<Range> = Vec::new();
        for v in views {
            let bytes = v.bytes();
            if bytes.is_empty() {
                continue;
            }
            let file = locate(sources, bytes).ok_or(Error::UnmappedView)?;
            let lo = bytes.as_ptr() as usize - sources[file].memory.as_ptr() as usize;
            ranges.push(Range {
                file,
                lo: lo as u64,
                hi: (lo + bytes.len()) as u64,
            });
        }
        if ranges.is_empty() {
            return Ok(None);
        }
        ranges.sort_by(lower);
        // joined ranges, each laid out in the arena from its 4 KiB-aligned
        // start so a view keeps its offset in it (direct_gather.zig:54-66)
        let align_mask = !(direct_io::ALIGNMENT as u64 - 1);
        let mut joined: Vec<Range> = Vec::new();
        for r in ranges {
            if let Some(last) = joined.last_mut() {
                if last.file == r.file && r.lo <= last.hi.saturating_add(JOIN_GAP) {
                    last.hi = last.hi.max(r.hi);
                    continue;
                }
            }
            joined.push(Range {
                file: r.file,
                lo: r.lo & align_mask,
                hi: r.hi,
            });
        }
        let mut pieces: Vec<Piece> = Vec::new();
        let mut bases = vec![0usize; joined.len()];
        let mut at: usize = 0;
        for (k, j) in joined.iter().enumerate() {
            bases[k] = at;
            let mut lo = j.lo;
            while lo < j.hi {
                let next = lo.saturating_add(CHUNK as u64).min(j.hi);
                let len = (next - lo) as usize;
                pieces.push(Piece {
                    file: j.file,
                    lo,
                    len,
                    dst: at + (lo - j.lo) as usize,
                });
                lo = next;
            }
            at += direct_io::span(j.lo, (j.hi - j.lo) as usize);
        }
        let mut placements = Vec::with_capacity(views.len());
        for v in views {
            let bytes = v.bytes();
            if bytes.is_empty() {
                placements.push(None);
                continue;
            }
            let file = locate(sources, bytes).expect("located above");
            let lo = bytes.as_ptr() as usize - sources[file].memory.as_ptr() as usize;
            let k = find(&joined, file, lo as u64);
            let off = bases[k] + (lo as u64 - joined[k].lo) as usize;
            placements.push(Some((off, bytes.len())));
        }
        let paths = sources.iter().map(|s| s.path.clone()).collect();
        Ok(Some(Plan {
            pieces,
            arena_len: at,
            placements,
            paths,
        }))
    }

    /// Resize the arena and read every piece on up to `self.readers`
    /// threads (direct_gather.zig:81-86, 207-216).
    fn execute(&mut self, plan: &Plan) -> Result<(), Error> {
        self.arena.ensure(plan.arena_len);
        read_all(&mut self.arena, &plan.paths, &plan.pieces, self.readers)
    }
}

/// Repoint views in place (direct_gather.zig:87-95).
fn apply_views(views: &mut [View<'_>], plan: &Plan, base: *const u8) {
    for (v, placement) in views.iter().zip(plan.placements.iter()) {
        if let Some((off, len)) = placement {
            debug_assert_eq!(v.len(), *len);
            // SAFETY: the plan placed this view inside the arena at `off`;
            // `base` is that arena's start and lives through the assignment.
            let ptr = unsafe { base.add(*off) };
            v.slot.set_ptr(ptr);
        }
    }
}

/// Same repoint for `Pair`'s slot handles (the thread finishes before this
/// runs in `wait`).
fn apply_slots(slots: &[Arc<ViewSlot>], plan: &Plan, base: *const u8) {
    for (slot, placement) in slots.iter().zip(plan.placements.iter()) {
        if let Some((off, len)) = placement {
            debug_assert_eq!(slot.len, *len);
            // SAFETY: as `apply_views`; the plan's offset is inside the
            // arena whose start `base` names.
            let ptr = unsafe { base.add(*off) };
            slot.set_ptr(ptr);
        }
    }
}

/// A loader's hook, run on the reading thread just before a read
/// `Pair::start` began. Upstream: `Hook` (direct_gather.zig:102); the port
/// boxes a `Send` closure instead of an untyped context pointer and fn.
pub struct Hook(Box<dyn FnOnce() + Send>);

impl Hook {
    pub fn new(run: impl FnOnce() + Send + 'static) -> Hook {
        Hook(Box::new(run))
    }

    fn run(self) {
        (self.0)();
    }
}

/// The read-ahead job moved into its thread and returned by join.
struct Job {
    gather: Gather,
    plan: Result<Option<Plan>, Error>,
    hook: Option<Hook>,
}

struct JobDone {
    gather: Gather,
    plan: Option<Plan>,
    result: Result<(), Error>,
}

impl Job {
    fn run(self) -> JobDone {
        if let Some(h) = self.hook {
            h.run();
        }
        let Job { mut gather, plan, .. } = self;
        match plan {
            Ok(Some(plan)) => {
                let result = gather.execute(&plan);
                JobDone {
                    gather,
                    plan: Some(plan),
                    result,
                }
            }
            Ok(None) => JobDone {
                gather,
                plan: None,
                result: Ok(()),
            },
            Err(e) => JobDone {
                gather,
                plan: None,
                result: Err(e),
            },
        }
    }
}

/// Work one read-ahead thread is finishing; the slot it belongs to and the
/// view slots to repoint on success.
struct Pending {
    slot: usize,
    handle: std::thread::JoinHandle<JobDone>,
    targets: Vec<Arc<ViewSlot>>,
}

/// Two arenas: the views one read pointed at stay valid while the next
/// read fills the other, on its own thread. Upstream: `Pair`
/// (direct_gather.zig:105).
pub struct Pair {
    gathers: [Option<Gather>; 2],
    readers: usize,
    at: usize,
    pending: Option<Pending>,
    failed: Option<Error>,
}

impl Pair {
    /// Upstream: `Pair.init` (direct_gather.zig:114).
    pub fn init(readers: usize) -> Pair {
        Pair {
            gathers: [Some(Gather::init(readers)), Some(Gather::init(readers))],
            readers,
            at: 0,
            pending: None,
            failed: None,
        }
    }

    /// Joins any read in flight, then frees both arenas (direct_gather.zig:118).
    pub fn deinit(&mut self) {
        let _ = self.wait();
        self.gathers = [None, None];
    }

    /// `views` read now (after any read in flight), into the arena the read
    /// before last used (direct_gather.zig:124).
    pub fn read(
        &mut self,
        sources: &[Source<'_>],
        views: &mut [View<'_>],
    ) -> Result<(), Error> {
        self.wait()?;
        let slot = self.at;
        self.at = 1 - self.at;
        let gather = self.gathers[slot].as_mut().expect("no read in flight");
        gather.read(sources, views)
    }

    /// `views` read on a thread of its own (inline if none starts) until
    /// `wait` (direct_gather.zig:132). The port copies the source paths and
    /// holds view slots by `Arc`, so the caller's sources and views need not
    /// stay put until `wait`; the bool/hook still runs on the reading
    /// thread just before the read.
    pub fn start(
        &mut self,
        sources: &[Source<'_>],
        views: &mut [View<'_>],
        hook: Option<Hook>,
    ) -> Result<(), Error> {
        self.wait()?;
        let slot = self.at;
        self.at = 1 - self.at;
        let plan = self.gathers[slot]
            .as_ref()
            .expect("no read in flight")
            .plan(sources, views);
        let gather = self.gathers[slot].take().expect("no read in flight");
        let targets: Vec<Arc<ViewSlot>> = views.iter().map(|v| Arc::clone(&v.slot)).collect();
        let job = Job {
            gather,
            plan,
            hook,
        };
        // Keep the job recoverable if the OS refuses a thread: upstream runs
        // readAhead inline when spawn returns null.
        let cell = Arc::new(Mutex::new(Some(job)));
        let worker = Arc::clone(&cell);
        let spawned = std::thread::Builder::new().spawn(move || {
            let job = worker
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .expect("the job starts once");
            job.run()
        });
        match spawned {
            Ok(handle) => {
                self.pending = Some(Pending {
                    slot,
                    handle,
                    targets,
                });
                Ok(())
            }
            Err(_) => {
                let job = cell
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .expect("the job was not taken");
                let done = job.run();
                let base = done.gather.arena.as_slice().as_ptr();
                self.gathers[slot] = Some(done.gather);
                if done.result.is_ok() {
                    if let Some(plan) = &done.plan {
                        apply_slots(&targets, plan, base);
                    }
                } else if let Err(e) = done.result {
                    self.failed = Some(e);
                }
                Ok(())
            }
        }
    }

    /// The read `start` began joined (idempotent), then its error if it
    /// failed (direct_gather.zig:144).
    pub fn wait(&mut self) -> Result<(), Error> {
        if let Some(p) = self.pending.take() {
            match p.handle.join() {
                Ok(done) => {
                    let base = done.gather.arena.as_slice().as_ptr();
                    self.gathers[p.slot] = Some(done.gather);
                    if done.result.is_ok() {
                        if let Some(plan) = &done.plan {
                            apply_slots(&p.targets, plan, base);
                        }
                    } else if let Err(e) = done.result {
                        self.failed = Some(e);
                    }
                }
                Err(_) => {
                    // A panicking worker is reported as a read failure rather
                    // than propagating the panic from join (adaptation); its
                    // gather was dropped with the thread, so replace it.
                    if self.gathers[p.slot].is_none() {
                        self.gathers[p.slot] = Some(Gather::init(self.readers));
                    }
                    self.failed = Some(Error::ReadFailed);
                }
            }
        }
        match self.failed.take() {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

impl Drop for Pair {
    fn drop(&mut self) {
        self.deinit();
    }
}

/// Upstream: `lower` (direct_gather.zig:162).
fn lower(x: &Range, y: &Range) -> std::cmp::Ordering {
    if x.file != y.file {
        x.file.cmp(&y.file)
    } else {
        x.lo.cmp(&y.lo)
    }
}

/// Upstream: `locate` (direct_gather.zig:166): whether `v` lies inside a
/// source's mapped bytes.
fn locate(sources: &[Source<'_>], v: &[u8]) -> Option<usize> {
    let p = v.as_ptr() as usize;
    for (i, s) in sources.iter().enumerate() {
        let b = s.memory.as_ptr() as usize;
        let Some(end) = b.checked_add(s.memory.len()) else {
            continue;
        };
        if p >= b && p.checked_add(v.len()).is_some_and(|e| e <= end) {
            return Some(i);
        }
    }
    None
}

/// The joined range of `file` that holds offset `lo` (one exists: every
/// view's range was joined into one). Upstream: `find`
/// (direct_gather.zig:176).
fn find(joined: &[Range], file: usize, lo: u64) -> usize {
    let mut a: usize = 0;
    let mut b: usize = joined.len();
    while b - a > 1 {
        let m = (a + b) / 2;
        let j = joined[m];
        if j.file < file || (j.file == file && j.lo <= lo) {
            a = m;
        } else {
            b = m;
        }
    }
    a
}

/// Upstream: `readAll` (direct_gather.zig:207): up to `readers` threads
/// (main included) over pieces off a shared cursor; the first failure wins
/// and is returned after every reader joins.
fn read_all(
    arena: &mut AlignedBuf,
    paths: &[CString],
    pieces: &[Piece],
    readers: usize,
) -> Result<(), Error> {
    if pieces.is_empty() {
        return Ok(());
    }
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let first: Mutex<Option<Error>> = Mutex::new(None);
    let base = arena.as_mut_slice().as_mut_ptr() as usize;
    let n = readers.min(pieces.len()).clamp(1, MAX_READERS);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 1..n {
            let spawned = std::thread::Builder::new().spawn_scoped(scope, || {
                run_worker(&next, &failed, &first, paths, pieces, base);
            });
            if let Ok(h) = spawned {
                handles.push(h);
            }
        }
        run_worker(&next, &failed, &first, paths, pieces, base);
        for h in handles {
            if h.join().is_err() {
                record_failure(&failed, &first, Error::ReadFailed);
            }
        }
    });
    if failed.load(Ordering::Acquire) {
        let err = first
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .unwrap_or(Error::ReadFailed);
        return Err(err);
    }
    Ok(())
}

fn record_failure(failed: &AtomicBool, first: &Mutex<Option<Error>>, err: Error) {
    if failed
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        *first.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
    }
}

/// One reader: pieces off the shared cursor, each file opened once by this
/// reader (direct where it is allowed). Upstream: `run`
/// (direct_gather.zig:219).
fn run_worker(
    next: &AtomicUsize,
    failed: &AtomicBool,
    first: &Mutex<Option<Error>>,
    paths: &[CString],
    pieces: &[Piece],
    base: usize,
) {
    let mut files: Vec<Option<direct_io::File>> = (0..paths.len()).map(|_| None).collect();
    while !failed.load(Ordering::Relaxed) {
        let i = next.fetch_add(1, Ordering::Relaxed);
        let Some(p) = pieces.get(i).copied() else {
            return;
        };
        if files[p.file].is_none() {
            match direct_io::File::open(paths[p.file].as_c_str()) {
                Ok(f) => files[p.file] = Some(f),
                Err(e) => {
                    record_failure(failed, first, e.into());
                    return;
                }
            }
        }
        let span = direct_io::span(p.lo, p.len);
        // SAFETY: the plan lays each piece's span disjointly inside the
        // arena (aligned start, cut at CHUNK, laid out in joined order), the
        // arena was sized to cover it, the scoped scope keeps the arena
        // alive until every reader joins, and each piece index is claimed
        // once so no two readers write this span.
        let dst = unsafe { std::slice::from_raw_parts_mut((base + p.dst) as *mut u8, span) };
        let file = files[p.file].as_ref().expect("opened above");
        if let Err(e) = file.read(dst, p.lo, p.len) {
            record_failure(failed, first, e.into());
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicU64;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(name: &str) -> TempDir {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tf-direct-gather-{name}-{}-{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            TempDir { path }
        }

        fn file(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn pattern(len: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut out = vec![0u8; len];
        for b in &mut out {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (state >> 56) as u8;
        }
        out
    }

    fn source<'a>(
        path: &std::path::Path,
        memory: &'a [u8],
    ) -> (CString, Source<'a>) {
        use std::os::unix::ffi::OsStrExt;
        let c = CString::new(path.as_os_str().as_bytes()).unwrap();
        let s = Source {
            path: c.clone(),
            memory,
        };
        (c, s)
    }

    /// Upstream: `views read past the page cache hold their mapped bytes,
    /// joined, cut and in any order` (direct_gather.zig:232).
    #[test]
    fn views_read_past_the_page_cache_hold_their_mapped_bytes_joined_cut_and_in_any_order() {
        let tmp = TempDir::new("views");
        let n = 3 * CHUNK + 12345;
        let bytes = pattern(n, 7);
        let path = tmp.file("a.bin");
        fs::write(&path, &bytes).unwrap();
        let real = fs::canonicalize(&path).unwrap();
        let (_cpath, src) = source(&real, &bytes);
        let sources = [src];
        // spans across pieces, a 1-byte view, an unaligned tail, two views
        // far apart, and an empty one
        let mut views = [
            View::new(&bytes[5..2 * CHUNK + 9]),
            View::new(&bytes[n - 1..]),
            View::new(&bytes[CHUNK + 3..][..1]),
            View::new(&bytes[3 * CHUNK..][..77]),
            View::new(&[]),
        ];
        let mut g = Gather::init(4);
        g.read(&sources, &mut views).unwrap();
        assert_eq!(views[0].bytes(), &bytes[5..2 * CHUNK + 9]);
        assert_eq!(views[1].bytes(), &bytes[n - 1..]);
        assert_eq!(views[2].bytes(), &bytes[CHUNK + 3..][..1]);
        assert_eq!(views[3].bytes(), &bytes[3 * CHUNK..][..77]);
        assert_eq!(views[4].bytes().len(), 0);
        let arena = g.arena();
        let base = arena.as_ptr() as usize;
        let end = base + arena.len();
        for v in &views[..4] {
            let p = v.bytes().as_ptr() as usize;
            assert!(p >= base && p + v.bytes().len() <= end);
        }
    }

    /// Upstream: `a pair reads ahead into one arena while the other's views
    /// stay readable` (direct_gather.zig:266).
    #[test]
    fn a_pair_reads_ahead_into_one_arena_while_the_others_views_stay_readable() {
        let tmp = TempDir::new("pair");
        let n = 2 * CHUNK + 4096;
        let bytes = pattern(n, 11);
        let path = tmp.file("p.bin");
        fs::write(&path, &bytes).unwrap();
        let real = fs::canonicalize(&path).unwrap();
        let (_cpath, src) = source(&real, &bytes);
        let sources = [src];
        let mut p = Pair::init(2);
        let mut a = View::new(&bytes[3..][..CHUNK]);
        let mut b = View::new(&bytes[CHUNK + 5..][..CHUNK]);
        let mut c = View::new(&bytes[7..][..100]);
        p.read(&sources, std::slice::from_mut(&mut a)).unwrap();
        let count = Arc::new(AtomicUsize::new(0));
        let hook_count = Arc::clone(&count);
        let hook = Hook::new(move || {
            hook_count.fetch_add(1, Ordering::SeqCst);
        });
        p.start(&sources, std::slice::from_mut(&mut b), Some(hook))
            .unwrap();
        // a's arena is not the one being filled
        assert_eq!(a.bytes(), &bytes[3..][..CHUNK]);
        p.wait().unwrap();
        assert_eq!(b.bytes(), &bytes[CHUNK + 5..][..CHUNK]);
        assert_eq!(count.load(Ordering::SeqCst), 1);
        // the third read takes a's arena again: b's views stay where they were
        p.read(&sources, std::slice::from_mut(&mut c)).unwrap();
        assert_eq!(c.bytes(), &bytes[7..][..100]);
        assert_eq!(b.bytes(), &bytes[CHUNK + 5..][..CHUNK]);
        let arena0 = p.gathers[0].as_ref().unwrap().arena();
        let cp = c.bytes().as_ptr() as usize;
        let base = arena0.as_ptr() as usize;
        assert!(cp >= base);
        assert!(cp < base + arena0.len());
    }

    /// Upstream: `a reader's error reaches the caller by name: a file
    /// shortened after it was mapped, or gone` (direct_gather.zig:308).
    #[test]
    fn a_readers_error_reaches_the_caller_by_name_a_file_shortened_after_it_was_mapped_or_gone() {
        let tmp = TempDir::new("errors");
        let n = 3 * CHUNK + 12345;
        let bytes = pattern(n, 13);
        let path = tmp.file("s.bin");
        fs::write(&path, &bytes).unwrap();
        let real = fs::canonicalize(&path).unwrap();
        let (cpath, src) = source(&real, &bytes);
        let sources = [src];
        let mut buf = AlignedBuf::new(direct_io::span(3 * CHUNK as u64, n - 3 * CHUNK));
        let mut g = Gather::init(4);
        let mut p = Pair::init(4);
        // one view, four pieces on four readers; the file ends inside the
        // last piece, on and off a 4 KiB boundary
        for cut in [3 * CHUNK as u64 + 4096, 3 * CHUNK as u64 + 4096 + 77] {
            fs::write(&path, &bytes).unwrap();
            {
                let file = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&path)
                    .unwrap();
                file.set_len(cut).unwrap();
            }
            // direct_io's own answer for the last piece: EndOfFile, but
            // O_DIRECT off a boundary follows direct_io's rule
            let f = direct_io::File::open(&cpath).unwrap();
            let want = match f.read(buf.as_mut_slice(), 3 * CHUNK as u64, n - 3 * CHUNK) {
                Ok(_) => panic!("the shortened file must not read whole"),
                Err(e) => e,
            };
            if cut % direct_io::ALIGNMENT as u64 == 0 || !f.direct {
                assert!(matches!(want, direct_io::ReadError::EndOfFile));
            }
            let want = Error::from(want);
            let mut view = View::new(&bytes[5..]);
            assert_eq!(g.read(&sources, std::slice::from_mut(&mut view)), Err(want));
            // not pointed at a partial copy
            assert_eq!(bytes[5..].as_ptr(), view.bytes().as_ptr());
            p.start(&sources, std::slice::from_mut(&mut view), None)
                .unwrap();
            assert_eq!(p.wait(), Err(want));
        }
        fs::remove_file(&path).unwrap();
        let mut gone = View::new(&bytes[5..][..10]);
        assert_eq!(
            g.read(&sources, std::slice::from_mut(&mut gone)),
            Err(Error::FileNotFound)
        );
        assert_eq!(bytes[5..].as_ptr(), gone.bytes().as_ptr());
    }

    /// Upstream: `a view outside every mapping is refused`
    /// (direct_gather.zig:355).
    #[test]
    fn a_view_outside_every_mapping_is_refused() {
        let a = [1u8; 16];
        let b = [2u8; 16];
        let sources = [Source {
            path: CString::new("/nonexistent").unwrap(),
            memory: &a,
        }];
        let mut v = View::new(&b[..4]);
        let mut g = Gather::init(2);
        assert_eq!(
            g.read(&sources, std::slice::from_mut(&mut v)),
            Err(Error::UnmappedView)
        );
    }

    /// The `TF_LOAD_DIRECT` value grammar of `enabled` (direct_gather.zig:22),
    /// checked without mutating the process environment.
    #[test]
    fn tf_load_direct_is_off_only_at_exact_zero() {
        use std::ffi::OsStr;
        assert!(enabled_value(None));
        assert!(!enabled_value(Some(OsStr::new("0"))));
        assert!(enabled_value(Some(OsStr::new("1"))));
        assert!(enabled_value(Some(OsStr::new(""))));
        assert!(enabled_value(Some(OsStr::new("00"))));
    }
}
