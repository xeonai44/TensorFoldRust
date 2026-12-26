//! The paged pool's arena as one reserved range of 256 MiB physical pieces,
//! each mapped when a page in it is first used.
//!
//! Port of the host-mappable half of `zig/src/families/flashnext/cuda_kv_arena.zig`
//! (lines 1-190): the `Lazy` piece table and the `Ahead` background mapper
//! with its reach/ensure/settle state machine. The `Arena` wrapper over
//! `cuda.DeviceBuffer`/VMM hooks and its two device tests stay device gaps.

use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Bytes of one physical piece.
///
/// Upstream: `cuda_kv_arena.zig:5  pub const piece_bytes`.
pub const PIECE_BYTES: usize = 256 << 20;

/// The arena's refusals (upstream's `error.LaneMemory` and a zeroing
/// callback's own errors).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaError {
    LaneMemory,
    CudaFailed,
}

impl std::fmt::Display for ArenaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ArenaError::LaneMemory => "LaneMemory",
            ArenaError::CudaFailed => "CudaFailed",
        })
    }
}

impl std::error::Error for ArenaError {}

/// Maps pieces at chosen places through a backend whose next chunk lands where
/// `seek` put it (upstream's `cuda.arena.Vmm`/`Mapper`).
pub trait Mapper: Send + Sync {
    /// Sets where the next chunk lands. Upstream: `Mapper.seek`.
    fn seek(&self, at: u64);
    /// Requests `len` bytes at the sought address, or `None` when the map fails.
    /// Upstream: `Backend.chunk`.
    fn chunk(&self, len: usize) -> Option<u64>;
    /// Returns a mapped range. Upstream: `Backend.release`.
    fn release(&self, at: u64, len: usize);
}

/// A reserved range of `len` bytes whose pieces of `piece` bytes are mapped on
/// first use; `mapped` holds one flag per piece.
///
/// Upstream: `cuda_kv_arena.zig:23  pub const Lazy`.
pub struct Lazy {
    pub base: u64,
    pub len: usize,
    pub piece: usize,
    mapped: Mutex<Vec<bool>>,
}

impl Lazy {
    /// A fresh range with every piece unmapped.
    pub fn new(base: u64, len: usize, piece: usize, pieces: usize) -> Lazy {
        Lazy {
            base,
            len,
            piece,
            mapped: Mutex::new(vec![false; pieces]),
        }
    }

    /// Whether piece `k` is mapped. Upstream reads `mapped[k]`.
    pub fn is_mapped(&self, k: usize) -> bool {
        self.mapped.lock().unwrap()[k]
    }

    /// The number of piece flags.
    pub fn pieces(&self) -> usize {
        self.mapped.lock().unwrap().len()
    }

    /// The pieces over `[off, off + n)` not mapped yet, mapped now; `zero`
    /// clears each new one. Upstream: `Lazy.ensure` (`:28`).
    ///
    /// # Errors
    /// [`ArenaError::LaneMemory`] past the range or from the mapper, or the
    /// zero callback's error.
    pub fn ensure(
        &self,
        m: &dyn Mapper,
        off: u64,
        n: u64,
        zero: &dyn Fn(u64, usize) -> Result<(), ArenaError>,
    ) -> Result<(), ArenaError> {
        if n == 0 {
            return Ok(());
        }
        if off.checked_add(n).is_none_or(|end| end > self.len as u64) {
            return Err(ArenaError::LaneMemory);
        }
        let mut k = (off / self.piece as u64) as usize;
        while (k as u64) * (self.piece as u64) < off + n {
            if !self.is_mapped(k) {
                self.map_piece(m, k, zero)?;
                self.mapped.lock().unwrap()[k] = true;
            }
            k += 1;
        }
        Ok(())
    }

    /// Piece `k` mapped at its place and zeroed, not marked; whatever fails,
    /// it goes back. Upstream: `Lazy.mapPiece` (`:44`).
    fn map_piece(
        &self,
        m: &dyn Mapper,
        k: usize,
        zero: &dyn Fn(u64, usize) -> Result<(), ArenaError>,
    ) -> Result<(), ArenaError> {
        let at = self.base + (k as u64) * (self.piece as u64);
        let len = self.piece.min(self.len - k * self.piece);
        m.seek(at);
        let got = m.chunk(len).ok_or(ArenaError::LaneMemory)?;
        if got != at {
            // not at its place: the range would not hold the page
            m.release(got, len);
            return Err(ArenaError::LaneMemory);
        }
        if let Err(err) = zero(at, len) {
            // not zeroed: it goes back, unmarked, as a piece that would not map
            m.release(at, len);
            return Err(err);
        }
        Ok(())
    }

    /// Every mapped piece goes back. Upstream: `Lazy.unmapAll` (`:55`).
    pub fn unmap_all(&self, m: &dyn Mapper) {
        let mut mapped = self.mapped.lock().unwrap();
        for (k, f) in mapped.iter_mut().enumerate() {
            if *f {
                m.release(
                    self.base + (k as u64) * (self.piece as u64),
                    self.piece.min(self.len - k * self.piece),
                );
                *f = false;
            }
        }
    }
}

/// The thread's side: `enter` once on it (false: it maps nothing), `zero`
/// clears a new piece and waits, `leave`.
///
/// Upstream: `cuda_kv_arena.zig:83  Ahead.Hooks`.
pub trait Hooks: Send + Sync {
    fn enter(&self) -> bool;
    fn zero(&self, at: u64, len: usize) -> Result<(), ArenaError>;
    fn leave(&self);
}

/// What an open over a range meets. Upstream: `cuda_kv_arena.zig:121  Ahead.Reach`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reach {
    Mapped,
    Posted,
    Caller,
}

struct AheadState {
    queued: Vec<bool>,
    failed: Vec<bool>,
    busy: Option<usize>,
    stop: bool,
}

struct AheadInner {
    z: Arc<Lazy>,
    m: Arc<dyn Mapper>,
    hooks: Arc<dyn Hooks>,
    state: Mutex<AheadState>,
    changed: Condvar,
    maps: Mutex<()>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

/// One thread mapping the pieces `post` names off the caller's path; a piece
/// it fails to map goes back unmarked.
///
/// Upstream: `cuda_kv_arena.zig:64  pub const Ahead`.
pub struct Ahead {
    inner: Arc<AheadInner>,
}

impl Ahead {
    /// The thread starts on the first post/reach. Upstream: `Ahead.init`.
    pub fn init(z: Arc<Lazy>, m: Arc<dyn Mapper>, hooks: Arc<dyn Hooks>) -> Ahead {
        let pieces = z.pieces();
        Ahead {
            inner: Arc::new(AheadInner {
                z,
                m,
                hooks,
                state: Mutex::new(AheadState {
                    queued: vec![false; pieces],
                    failed: vec![false; pieces],
                    busy: None,
                    stop: false,
                }),
                changed: Condvar::new(),
                maps: Mutex::new(()),
                thread: Mutex::new(None),
            }),
        }
    }

    /// The pieces over `[off, off + n)` not mapped nor on their way, queued
    /// for the thread (started on the first post). Upstream: `Ahead.post`.
    pub fn post(&self, off: u64, n: u64) {
        let _ = self.reach(off, n);
    }

    /// An open's pieces: mapped; posted (the arena's thread maps them, the open
    /// waits); caller (it maps them itself).
    ///
    /// Upstream: `cuda_kv_arena.zig:125  pub fn reach`.
    pub fn reach(&self, off: u64, n: u64) -> Reach {
        if n == 0 {
            return Reach::Mapped;
        }
        if off
            .checked_add(n)
            .is_none_or(|end| end > self.inner.z.len as u64)
        {
            return Reach::Caller;
        }
        let inner = &self.inner;
        let mut st = inner.state.lock().unwrap();
        let mut any = false;
        let mut waits = false;
        let piece = inner.z.piece as u64;
        let mut k = (off / piece) as usize;
        while (k as u64) * piece < off + n {
            if inner.z.is_mapped(k) {
                k += 1;
                continue;
            }
            if st.failed[k] {
                return Reach::Caller;
            }
            waits = true;
            if st.queued[k] || st.busy == Some(k) {
                k += 1;
                continue;
            }
            st.queued[k] = true;
            any = true;
            k += 1;
        }
        if !waits {
            return Reach::Mapped;
        }
        {
            let mut thread = inner.thread.lock().unwrap();
            if thread.is_none() {
                let worker = Arc::clone(inner);
                match thread::Builder::new().spawn(move || run(worker)) {
                    Ok(handle) => *thread = Some(handle),
                    Err(_) => {
                        st.queued.fill(false);
                        return Reach::Caller;
                    }
                }
            }
        }
        if any {
            inner.changed.notify_all();
        }
        Reach::Posted
    }

    /// As `Lazy.ensure` on the caller's thread: a piece the thread has in hand
    /// waited for, one still queued taken back.
    ///
    /// Upstream: `cuda_kv_arena.zig:144  pub fn ensure`.
    ///
    /// # Errors
    /// [`ArenaError::LaneMemory`] past the range or from the mapper, or the
    /// zero callback's error.
    pub fn ensure(
        &self,
        off: u64,
        n: u64,
        zero: &dyn Fn(u64, usize) -> Result<(), ArenaError>,
    ) -> Result<(), ArenaError> {
        if n == 0 {
            return Ok(());
        }
        let inner = &self.inner;
        if off
            .checked_add(n)
            .is_none_or(|end| end > inner.z.len as u64)
        {
            return Err(ArenaError::LaneMemory);
        }
        let piece = inner.z.piece as u64;
        let mut k = (off / piece) as usize;
        while (k as u64) * piece < off + n {
            let mut st = inner.state.lock().unwrap();
            while st.busy == Some(k) {
                st = inner.changed.wait(st).unwrap();
            }
            if inner.z.is_mapped(k) {
                k += 1;
                continue;
            }
            st.queued[k] = false;
            let _maps = inner.maps.lock().unwrap();
            inner.z.map_piece(&*inner.m, k, zero)?;
            inner.z.mapped.lock().unwrap()[k] = true;
            st.failed[k] = false;
            k += 1;
        }
        Ok(())
    }

    /// Waits until the thread has nothing queued or in hand.
    /// Upstream: `cuda_kv_arena.zig:163  pub fn settle`.
    pub fn settle(&self) {
        let inner = &self.inner;
        let mut st = inner.state.lock().unwrap();
        while st.busy.is_some() || st.queued.iter().any(|&q| q) {
            st = inner.changed.wait(st).unwrap();
        }
    }
}

impl Drop for Ahead {
    /// The thread stopped and joined, what it had queued left unmapped.
    /// Upstream: `Ahead.deinit` (`:103`).
    fn drop(&mut self) {
        {
            let mut st = self.inner.state.lock().unwrap();
            st.stop = true;
            self.inner.changed.notify_all();
        }
        let handle = self.inner.thread.lock().unwrap().take();
        if let Some(handle) = handle {
            if handle.thread().id() != thread::current().id() {
                let _ = handle.join();
            }
        }
    }
}

fn run(inner: Arc<AheadInner>) {
    let bound = inner.hooks.enter();
    if bound {
        let mut st = inner.state.lock().unwrap();
        while !st.stop {
            let Some(k) = st.queued.iter().position(|&q| q) else {
                st = inner.changed.wait(st).unwrap();
                continue;
            };
            st.queued[k] = false;
            st.busy = Some(k);
            drop(st);
            let ok = {
                let _maps = inner.maps.lock().unwrap();
                inner
                    .z
                    .map_piece(&*inner.m, k, &|at, len| inner.hooks.zero(at, len))
                    .is_ok()
            };
            st = inner.state.lock().unwrap();
            if ok {
                inner.z.mapped.lock().unwrap()[k] = true;
            }
            st.failed[k] = !ok;
            st.busy = None;
            inner.changed.notify_all();
        }
        drop(st);
        inner.hooks.leave();
        return;
    }
    // no context on this thread: the caller maps it when it needs it
    let mut st = inner.state.lock().unwrap();
    while !st.stop {
        let Some(k) = st.queued.iter().position(|&q| q) else {
            st = inner.changed.wait(st).unwrap();
            continue;
        };
        st.queued[k] = false;
        st.failed[k] = true;
        inner.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
    use std::thread::ThreadId;
    use std::time::Duration;

    struct Fake {
        next: AtomicU64,
        chunks: AtomicU32,
        released: AtomicU64,
        fail_at: AtomicU32,
        gap_at: AtomicU32,
        zeroed: AtomicU64,
        fail_zero: AtomicBool,
        slow: AtomicBool,
        entered: AtomicU32,
        mapped_by: Mutex<Option<ThreadId>>,
    }

    impl Fake {
        fn new() -> Fake {
            Fake {
                next: AtomicU64::new(0),
                chunks: AtomicU32::new(0),
                released: AtomicU64::new(0),
                fail_at: AtomicU32::new(u32::MAX),
                gap_at: AtomicU32::new(u32::MAX),
                zeroed: AtomicU64::new(0),
                fail_zero: AtomicBool::new(false),
                slow: AtomicBool::new(false),
                entered: AtomicU32::new(0),
                mapped_by: Mutex::new(None),
            }
        }

        fn piece(&self, _at: u64, len: usize) -> Result<(), ArenaError> {
            if self.fail_zero.load(Ordering::SeqCst) {
                return Err(ArenaError::CudaFailed);
            }
            self.zeroed.fetch_add(len as u64, Ordering::SeqCst);
            Ok(())
        }
    }

    impl Mapper for Fake {
        fn seek(&self, at: u64) {
            self.next.store(at, Ordering::SeqCst);
        }

        fn chunk(&self, _len: usize) -> Option<u64> {
            self.entered.fetch_add(1, Ordering::Release);
            *self.mapped_by.lock().unwrap() = Some(thread::current().id());
            if self.slow.load(Ordering::SeqCst) {
                thread::sleep(Duration::from_millis(50));
            }
            let n = self.chunks.fetch_add(1, Ordering::SeqCst);
            if self.fail_at.load(Ordering::SeqCst) == n {
                return None;
            }
            if self.gap_at.load(Ordering::SeqCst) == n {
                self.next
                    .fetch_add(2 << 20, Ordering::SeqCst);
            }
            Some(self.next.load(Ordering::SeqCst))
        }

        fn release(&self, _at: u64, len: usize) {
            self.released.fetch_add(len as u64, Ordering::SeqCst);
        }
    }

    struct FakeHooks(Arc<Fake>);

    impl Hooks for FakeHooks {
        fn enter(&self) -> bool {
            true
        }

        fn zero(&self, at: u64, len: usize) -> Result<(), ArenaError> {
            self.0.piece(at, len)
        }

        fn leave(&self) {}
    }

    fn range(flags: usize) -> Arc<Lazy> {
        Arc::new(Lazy::new(1 << 40, 2 << 30, PIECE_BYTES, flags))
    }

    /// Mirrors `cuda_kv_arena.zig:405  test "a posted piece maps on the arena's thread, and ensure waits for the one it has in hand, never mapping it twice"`.
    #[test]
    fn a_posted_piece_maps_on_the_arenas_thread_and_ensure_waits_never_mapping_twice() {
        let f = Arc::new(Fake::new());
        f.slow.store(true, Ordering::SeqCst);
        let z = range(8);
        let hooks: Arc<dyn Hooks> = Arc::new(FakeHooks(Arc::clone(&f)));
        let mapper: Arc<dyn Mapper> = Arc::clone(&f) as Arc<dyn Mapper>;
        let a = Ahead::init(Arc::clone(&z), mapper, hooks);
        a.post(0, 1);
        while f.entered.load(Ordering::Acquire) == 0 {
            thread::yield_now();
        }
        a.ensure(0, 1, &|at, len| f.piece(at, len)).unwrap();
        assert!(z.is_mapped(0) && !z.is_mapped(1));
        assert_eq!(1, f.chunks.load(Ordering::SeqCst));
        assert_eq!(PIECE_BYTES as u64, f.zeroed.load(Ordering::SeqCst));
        assert_ne!(
            Some(thread::current().id()),
            *f.mapped_by.lock().unwrap()
        );
        a.post(0, PIECE_BYTES as u64 + 1);
        a.settle();
        assert!(z.is_mapped(1));
        assert_eq!(2, f.chunks.load(Ordering::SeqCst));
        assert_ne!(
            Some(thread::current().id()),
            *f.mapped_by.lock().unwrap()
        );
    }

    /// Mirrors `cuda_kv_arena.zig:423  test "a piece the arena's thread fails to map goes back unmarked, and ensure maps it on the caller's thread"`.
    #[test]
    fn a_piece_the_arenas_thread_fails_to_map_goes_back_unmarked_and_ensure_maps_it_on_the_callers_thread() {
        let f = Arc::new(Fake::new());
        f.fail_at.store(0, Ordering::SeqCst);
        let z = range(8);
        let hooks: Arc<dyn Hooks> = Arc::new(FakeHooks(Arc::clone(&f)));
        let mapper: Arc<dyn Mapper> = Arc::clone(&f) as Arc<dyn Mapper>;
        let a = Ahead::init(Arc::clone(&z), mapper, hooks);
        a.post(0, 1);
        a.settle();
        assert!(!z.is_mapped(0));
        assert_eq!(1, f.chunks.load(Ordering::SeqCst));
        assert_eq!(0, f.zeroed.load(Ordering::SeqCst));
        a.ensure(0, 1, &|at, len| f.piece(at, len)).unwrap();
        assert!(z.is_mapped(0));
        assert_eq!(2, f.chunks.load(Ordering::SeqCst));
        assert_eq!(PIECE_BYTES as u64, f.zeroed.load(Ordering::SeqCst));
        assert_eq!(
            Some(thread::current().id()),
            *f.mapped_by.lock().unwrap()
        );
    }

    /// Mirrors `cuda_kv_arena.zig:438  test "reach: unmapped pieces go to the arena's thread at once; mapped: mapped; a piece it failed: the caller's"`.
    #[test]
    fn reach_unmapped_pieces_go_to_the_arenas_thread_mapped_is_mapped_and_failed_is_the_callers() {
        let f = Arc::new(Fake::new());
        f.slow.store(true, Ordering::SeqCst);
        let z = range(8);
        let hooks: Arc<dyn Hooks> = Arc::new(FakeHooks(Arc::clone(&f)));
        let mapper: Arc<dyn Mapper> = Arc::clone(&f) as Arc<dyn Mapper>;
        let a = Ahead::init(Arc::clone(&z), mapper, hooks);
        assert_eq!(Reach::Posted, a.reach(0, PIECE_BYTES as u64 + 1));
        assert_eq!(0, f.chunks.load(Ordering::SeqCst));
        assert_eq!(Reach::Posted, a.reach(0, 1));
        a.settle();
        assert!(z.is_mapped(0) && z.is_mapped(1));
        assert_eq!(2, f.chunks.load(Ordering::SeqCst));
        assert_ne!(
            Some(thread::current().id()),
            *f.mapped_by.lock().unwrap()
        );
        assert_eq!(Reach::Mapped, a.reach(0, PIECE_BYTES as u64 + 1));
        f.fail_at.store(f.chunks.load(Ordering::SeqCst), Ordering::SeqCst);
        assert_eq!(Reach::Posted, a.reach(2 * PIECE_BYTES as u64, 1));
        a.settle();
        assert!(!z.is_mapped(2));
        assert_eq!(Reach::Caller, a.reach(2 * PIECE_BYTES as u64, 1));
        a.ensure(2 * PIECE_BYTES as u64, 1, &|at, len| f.piece(at, len))
            .unwrap();
        assert_eq!(Reach::Mapped, a.reach(2 * PIECE_BYTES as u64, 1));
    }

    /// Mirrors `cuda_kv_arena.zig:459  test "a 6 GiB range maps only the pieces its pages use, each once, zeroed, and every mapped piece goes back"`.
    #[test]
    fn a_6gib_range_maps_only_the_pieces_its_pages_use_each_once_zeroed_and_every_mapped_piece_goes_back() {
        let f = Fake::new();
        let z = Lazy::new(1 << 40, 6 << 30, PIECE_BYTES, 24);
        z.ensure(&f, 0, 7 << 20, &|at, len| f.piece(at, len))
            .unwrap();
        z.ensure(
            &f,
            (6u64 << 30) - (360 << 20),
            360 << 20,
            &|at, len| f.piece(at, len),
        )
        .unwrap();
        z.ensure(&f, 255 << 20, 2 << 20, &|at, len| f.piece(at, len))
            .unwrap();
        z.ensure(&f, 0, 7 << 20, &|at, len| f.piece(at, len))
            .unwrap();
        assert_eq!(4, f.chunks.load(Ordering::SeqCst));
        assert_eq!(4 * PIECE_BYTES as u64, f.zeroed.load(Ordering::SeqCst));
        assert!(z.is_mapped(0) && z.is_mapped(1) && z.is_mapped(22) && z.is_mapped(23));
        assert!(!z.is_mapped(2) && !z.is_mapped(21));
        z.unmap_all(&f);
        assert_eq!(4 * PIECE_BYTES as u64, f.released.load(Ordering::SeqCst));
        for k in 0..24 {
            assert!(!z.is_mapped(k));
        }
        assert_eq!(
            Err(ArenaError::LaneMemory),
            z.ensure(&f, 6 << 30, 1, &|at, len| f.piece(at, len))
        );
    }

    /// Mirrors `cuda_kv_arena.zig:476  test "a piece that fails or lands apart is not marked, and the pieces before it stay mapped"`.
    #[test]
    fn a_piece_that_fails_or_lands_apart_is_not_marked_and_pieces_before_stay_mapped() {
        let f = Fake::new();
        f.fail_at.store(1, Ordering::SeqCst);
        let z = Lazy::new(1 << 40, 2 << 30, PIECE_BYTES, 8);
        assert_eq!(
            Err(ArenaError::LaneMemory),
            z.ensure(
                &f,
                0,
                2 * PIECE_BYTES as u64,
                &|at, len| f.piece(at, len)
            )
        );
        assert!(z.is_mapped(0) && !z.is_mapped(1));
        let g = Fake::new();
        g.gap_at.store(0, Ordering::SeqCst);
        let y = Lazy::new(1 << 40, 2 << 30, PIECE_BYTES, 8);
        assert_eq!(
            Err(ArenaError::LaneMemory),
            y.ensure(&g, 0, 1, &|at, len| g.piece(at, len))
        );
        assert!(!y.is_mapped(0));
        assert_eq!(PIECE_BYTES as u64, g.released.load(Ordering::SeqCst));
    }

    /// Mirrors `cuda_kv_arena.zig:490  test "a piece whose zeroing fails goes back unmarked, so it is never read as zeroed nor kept mapped"`.
    #[test]
    fn a_piece_whose_zeroing_fails_goes_back_unmarked() {
        let f = Fake::new();
        f.fail_zero.store(true, Ordering::SeqCst);
        let z = Lazy::new(1 << 40, 2 << 30, PIECE_BYTES, 8);
        assert_eq!(
            Err(ArenaError::CudaFailed),
            z.ensure(&f, 0, 1, &|at, len| f.piece(at, len))
        );
        assert!(!z.is_mapped(0));
        assert_eq!(PIECE_BYTES as u64, f.released.load(Ordering::SeqCst));
    }
}
