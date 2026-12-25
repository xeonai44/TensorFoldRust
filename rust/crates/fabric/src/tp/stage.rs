//! The TCP Kind for device memory: a call's stream waits on a word while a
//! proxy thread copies and moves its bytes.
//!
//! Port of `zig/src/fabric/tp/stage.zig` (371 lines) with its
//! `stage_test.zig` and `stage_later_test.zig` witnesses.

use super::collective::{check_peer, Collective, DType, DevicePtr, Error, Kind, Op, Stream, VTable};
use super::sock;
use super::tcp;
use crate::tp::host::{BodyError, RunError};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

/// What staging asks of a GPU backend: the proxy's own copies, and 64-bit
/// words written and awaited on a stream.
///
/// Upstream: `stage.zig:12  pub const Device` (a callback table; the port's
/// safe trait).
pub trait Device: Send + Sync {
    /// host[0..n] <- dev[0..n], finished on return.
    fn download(&self, host: &mut [u8], dev: DevicePtr) -> Result<(), Error>;
    /// dev[0..n] <- host[0..n], finished on return.
    fn upload(&self, dev: DevicePtr, host: &[u8]) -> Result<(), Error>;
    /// The stream sets a slab word to `value` once its earlier work is done.
    fn write(&self, word: &AtomicU64, value: u64, stream: Stream) -> Result<(), Error>;
    /// The stream's later work waits until a slab word is at least `value`.
    fn wait(&self, word: &AtomicU64, value: u64, stream: Stream) -> Result<(), Error>;
    /// Whether the stream is capturing a graph.
    fn capturing(&self, stream: Stream) -> Result<bool, Error>;
    /// Pinned host memory the device copies to and from.
    fn alloc(&self, n: usize) -> Result<Slab, Error>;
    fn free(&self, slab: Slab);
}

/// A 64-byte aligned slab of zeroed words (the pinned host memory the device
/// copies to and from). Owned and sized in bytes.
pub struct Slab {
    storage: Vec<AtomicU64>,
    offset: usize,
    len: usize,
}

impl Slab {
    /// Allocates a zeroed slab of at least `bytes` bytes, 64-byte aligned.
    pub fn new(bytes: usize) -> Slab {
        let words = bytes.div_ceil(8) + 8;
        let storage: Vec<AtomicU64> = (0..words).map(|_| AtomicU64::new(0)).collect();
        let base = storage.as_ptr() as usize;
        let aligned = (base + 63) & !63;
        let offset = aligned - base;
        Slab {
            storage,
            offset,
            len: bytes,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The slab's first byte.
    pub fn as_ptr(&self) -> *const u8 {
        // SAFETY: `offset` was chosen so this lies inside the allocation.
        unsafe { (self.storage.as_ptr() as *const u8).add(self.offset) }
    }

    /// The slab's bytes as a read-only view. The caller holds custody: no
    /// concurrent writer (the proxy's copy window).
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the storage is live and at least offset + len bytes.
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.len) }
    }

    /// The slab's bytes as a mutable view during the proxy's copy window.
    ///
    /// # Safety
    /// No other reference may overlap the slab for the returned lifetime.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn bytes_mut(&self) -> &mut [u8] {
        // SAFETY: the caller upholds exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.as_ptr() as *mut u8, self.len) }
    }

    fn words(&self) -> &[Words] {
        // SAFETY: the slab starts 64-byte aligned and is sized for its words.
        unsafe { std::slice::from_raw_parts(self.as_ptr() as *const Words, RING) }
    }
}

/// Upstream: `stage.zig:31  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    /// Bytes the proxy stages each way at a time.
    pub part_bytes: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            part_bytes: 4 << 20,
        }
    }
}

/// Calls the host may queue ahead of the proxy, each with its own words.
const RING: usize = 256;
/// A done word past every call: a failed or stopped proxy frees every stream's wait with it.
const RELEASED: u64 = 1 << 62;
/// How long an idle proxy or host wait spins before it naps between looks.
const SPIN_NS: u64 = 20 * 1_000_000;
const NAP_NS: u64 = 50_000;

/// A call's words, one cache line: the stream writes ready and passed, the
/// proxy writes done.
#[repr(C)]
struct Words {
    ready: AtomicU64,
    done: AtomicU64,
    passed: AtomicU64,
    pad: [AtomicU64; 5],
}

/// Upstream: `stage.zig:48  const Call`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
enum Call {
    #[default]
    AllReduce,
    AllGather,
    Exchange,
    Send,
    Recv,
    Barrier,
}

/// A queued call as the proxy runs it.
///
/// Upstream: `stage.zig:51  const Job`.
#[derive(Clone, Copy, Debug)]
struct Job {
    call: Call,
    t: DType,
    op: Op,
    count: usize,
    peer: u32,
    s: DevicePtr,
    d: DevicePtr,
}

impl Default for Job {
    fn default() -> Job {
        Job {
            call: Call::AllReduce,
            t: DType::U8,
            op: Op::Sum,
            count: 0,
            peer: 0,
            s: 0,
            d: 0,
        }
    }
}

/// Own failures, beside the ones `tcp` keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Fail {
    None = 0,
    Backend = 1,
}

/// Waits that spin while work is recent, then nap, so an idle rank costs no core.
struct Idle {
    since: u64,
}

impl Idle {
    fn new() -> Idle {
        Idle { since: 0 }
    }

    fn pause(&mut self) {
        let now = sock::now_ns();
        if self.since == 0 {
            self.since = now;
        }
        if now.saturating_sub(self.since) < SPIN_NS {
            std::hint::spin_loop();
        } else {
            sock::sleep_ns(NAP_NS);
        }
    }
}

struct Inner {
    net: *mut tcp::Rank,
    dev: Arc<dyn Device>,
    opts: Options,
    slab: Slab,
    jobs: Mutex<Vec<Job>>,
    queued: AtomicU64,
    finished: AtomicU64,
    fail: AtomicU8,
    stop: AtomicBool,
}

// SAFETY: `net` points at the caller's tcp::Rank, which outlives this Inner
// and whose protocol is internally synchronised (atomics and send lock), as
// upstream's proxy thread shares it the same way. `dev` is Send+Sync, the
// slab is atomic words, and the rest are atomics or a Mutex.
unsafe impl Send for Inner {}
// SAFETY: as above.
unsafe impl Sync for Inner {}

impl Inner {
    #[allow(clippy::mut_from_ref)]
    fn net_mut(&self) -> &mut tcp::Rank {
        // SAFETY: the caller keeps the tcp::Rank live for the rank's life;
        // only the proxy thread uses it after `open` (upstream's contract).
        unsafe { &mut *self.net }
    }

    fn net_iface(&self) -> Collective {
        self.net_mut().iface()
    }

    fn world(&self) -> u32 {
        // SAFETY: as above; `world` is immutable after init.
        unsafe { (*self.net).world() }
    }

    fn words(&self) -> &[Words] {
        self.slab.words()
    }

    fn tx_ptr(&self) -> *mut u8 {
        // SAFETY: the slab holds `RING * 64 + 2 * part_bytes` bytes.
        unsafe {
            (self.slab.as_ptr() as *mut u8).add(RING * std::mem::size_of::<Words>())
        }
    }

    fn rx_ptr(&self) -> *mut u8 {
        // SAFETY: rx follows tx by part_bytes in the slab.
        unsafe { self.tx_ptr().add(self.opts.part_bytes) }
    }

    fn failed(&self) -> bool {
        if self.fail.load(Ordering::Acquire) != Fail::None as u8 {
            return true;
        }
        self.net_iface().check().is_err()
    }

    fn release(&self) {
        for w in self.words() {
            w.done.store(RELEASED, Ordering::Release);
        }
    }
}

/// Upstream: `stage.zig:78  pub const Rank`.
pub struct Rank {
    inner: Option<Arc<Inner>>,
    proxy: Option<std::thread::JoinHandle<()>>,
}

impl Rank {
    pub fn new() -> Rank {
        Rank {
            inner: None,
            proxy: None,
        }
    }

    /// Staging over `net`, used only by the proxy from here on; every rank
    /// opens alike and checks the part size.
    ///
    /// Upstream: `stage.zig:90  pub fn open`.
    pub fn open(
        &mut self,
        net: &mut tcp::Rank,
        dev: Arc<dyn Device>,
        opts: Options,
    ) -> Result<(), Error> {
        let world = net.world();
        let me = net.me();
        let mut mine = [opts.part_bytes as u64];
        let mut all = [0u64; tcp::MAX_RANKS];
        let iface = net.iface();
        iface.all_gather(
            mine.as_mut_ptr() as DevicePtr,
            all.as_mut_ptr() as DevicePtr,
            1,
            DType::I64,
            0,
        )?;
        for &p in &all[..world as usize] {
            if p != opts.part_bytes as u64
                || p % 64 != 0
                || p < 8 * u64::from(world)
            {
                return Err(Error::Invalid);
            }
        }
        let slab = dev.alloc(RING * std::mem::size_of::<Words>() + 2 * opts.part_bytes)?;
        let inner = Arc::new(Inner {
            net: net as *mut tcp::Rank,
            dev: Arc::clone(&dev),
            opts,
            slab,
            jobs: Mutex::new(vec![Job::default(); RING]),
            queued: AtomicU64::new(0),
            finished: AtomicU64::new(0),
            fail: AtomicU8::new(Fail::None as u8),
            stop: AtomicBool::new(false),
            });
        let _ = (me, &mine);
        let proxy_inner = Arc::clone(&inner);
        match std::thread::Builder::new()
            .name("tp-stage-proxy".to_string())
            .spawn(move || proxy_loop(proxy_inner))
        {
            Ok(handle) => {
                self.inner = Some(inner);
                self.proxy = Some(handle);
                Ok(())
            }
            Err(_) => {
                if let Ok(inner) = Arc::try_unwrap(inner) {
                    dev.free(inner.slab);
                }
                Err(Error::BackendFailed)
            }
        }
    }

    /// Stops the proxy and frees the slab once the streams are past their
    /// last calls (the caller synchronised them).
    ///
    /// Upstream: `stage.zig:103  pub fn deinit`.
    pub fn deinit(&mut self) {
        let Some(inner) = self.inner.take() else {
            return;
        };
        inner.stop.store(true, Ordering::Release);
        if let Some(t) = self.proxy.take() {
            let _ = t.join();
        }
        let deadline = sock::now_ns().saturating_add(inner.net_mut().timeout_ns());
        let last = inner.queued.load(Ordering::Acquire);
        let mut q = last.saturating_sub(RING as u64 - 1).max(1);
        while q <= last {
            let seen = {
                let jobs = inner.jobs.lock().expect("jobs");
                jobs[(q as usize) % RING].call == Call::Barrier
            };
            if seen
                || inner.words()[(q as usize) % RING]
                    .passed
                    .load(Ordering::Acquire)
                    >= q
            {
                q += 1;
            } else if sock::now_ns() > deadline {
                if cfg!(not(test)) {
                    eprintln!(
                        "[tensorfold] tp: a stream never passed its staged call {q}; the slab of {} bytes is kept",
                        inner.slab.len()
                    );
                }
                return;
            } else {
                std::thread::yield_now();
            }
        }
        if let Ok(inner) = Arc::try_unwrap(inner) {
            inner.dev.free(inner.slab);
        }
    }

    /// Upstream: `stage.zig:126  pub fn iface`.
    pub fn iface(&mut self) -> Collective {
        Collective {
            ptr: self as *mut Rank as *mut c_void,
            vtable: &VTABLE,
        }
    }

    fn self_<'a>(ptr: *mut c_void) -> &'a mut Rank {
        // SAFETY: the vtable pointer is a live `Rank` owned by the calling
        // rank's thread for the call's duration.
        unsafe { &mut *(ptr as *mut Rank) }
    }

    fn inner(&self) -> &Arc<Inner> {
        self.inner.as_ref().expect("open rank")
    }

    fn check(ptr: *mut c_void) -> Result<(), Error> {
        let this = Self::self_(ptr);
        let inner = this.inner();
        if inner.fail.load(Ordering::Acquire) == Fail::Backend as u8 {
            return Err(Error::BackendFailed);
        }
        inner.net_iface().check()
    }

    fn abort(ptr: *mut c_void) {
        let this = Self::self_(ptr);
        let inner = this.inner();
        inner.net_iface().abort();
    }

    fn rank_of(ptr: *mut c_void) -> u32 {
        let this = Self::self_(ptr);
        // SAFETY: net outlives the rank.
        unsafe { (*this.inner().net).me() }
    }

    fn world_of(ptr: *mut c_void) -> u32 {
        let this = Self::self_(ptr);
        this.inner().world()
    }

    /// A device call that failed: the communicator fails here and at the
    /// peers, and the streams are freed.
    fn device(inner: &Inner, res: Result<(), Error>) -> Result<(), Error> {
        if let Err(_e) = res {
            let _ = inner.fail.compare_exchange(
                Fail::None as u8,
                Fail::Backend as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            inner.net_iface().abort();
            inner.release();
            return Err(Error::BackendFailed);
        }
        Ok(())
    }

    fn all_reduce(
        ptr: *mut c_void,
        s: DevicePtr,
        d: DevicePtr,
        count: usize,
        t: DType,
        op: Op,
        stream: Stream,
    ) -> Result<(), Error> {
        Self::staged(
            Self::self_(ptr),
            Job {
                call: Call::AllReduce,
                t,
                op,
                count,
                s,
                d,
                ..Job::default()
            },
            stream,
        )
    }

    fn all_gather(
        ptr: *mut c_void,
        s: DevicePtr,
        d: DevicePtr,
        count: usize,
        t: DType,
        stream: Stream,
    ) -> Result<(), Error> {
        Self::staged(
            Self::self_(ptr),
            Job {
                call: Call::AllGather,
                t,
                count,
                s,
                d,
                ..Job::default()
            },
            stream,
        )
    }

    fn exchange(
        ptr: *mut c_void,
        s: DevicePtr,
        d: DevicePtr,
        count: usize,
        t: DType,
        peer: u32,
        stream: Stream,
    ) -> Result<(), Error> {
        let this = Self::self_(ptr);
        let inner = this.inner().clone();
        let me = unsafe { (*inner.net).me() };
        check_peer(me, inner.world(), peer)?;
        Self::staged(
            this,
            Job {
                call: Call::Exchange,
                t,
                count,
                peer,
                s,
                d,
                ..Job::default()
            },
            stream,
        )
    }

    fn send(
        ptr: *mut c_void,
        buf: DevicePtr,
        count: usize,
        t: DType,
        peer: u32,
        stream: Stream,
    ) -> Result<(), Error> {
        let this = Self::self_(ptr);
        let inner = this.inner().clone();
        let me = unsafe { (*inner.net).me() };
        check_peer(me, inner.world(), peer)?;
        Self::staged(
            this,
            Job {
                call: Call::Send,
                t,
                count,
                peer,
                s: buf,
                ..Job::default()
            },
            stream,
        )
    }

    fn recv(
        ptr: *mut c_void,
        buf: DevicePtr,
        count: usize,
        t: DType,
        peer: u32,
        stream: Stream,
    ) -> Result<(), Error> {
        let this = Self::self_(ptr);
        let inner = this.inner().clone();
        let me = unsafe { (*inner.net).me() };
        check_peer(me, inner.world(), peer)?;
        Self::staged(
            this,
            Job {
                call: Call::Recv,
                t,
                count,
                peer,
                d: buf,
                ..Job::default()
            },
            stream,
        )
    }

    /// Returns once every rank has called it and the proxy has moved this
    /// rank's earlier calls.
    fn barrier(ptr: *mut c_void) -> Result<(), Error> {
        let this = Self::self_(ptr);
        let inner = this.inner().clone();
        if inner.failed() {
            return Err(Error::Aborted);
        }
        let q = Self::hand(inner.clone(), Job { call: Call::Barrier, ..Job::default() }, None)?;
        let mut idle = Idle::new();
        while inner.finished.load(Ordering::Acquire) < q {
            idle.pause();
        }
        if inner.failed() {
            return Self::check(ptr);
        }
        Ok(())
    }

    /// Queues `j` for the proxy; with a stream (including the default stream,
    /// whose handle is 0), the stream marks it ready, waits for its done word
    /// and passes it. Barrier passes no stream, so it queues without words.
    fn hand(inner: Arc<Inner>, j: Job, stream: Option<Stream>) -> Result<u64, Error> {
        let q = inner.queued.load(Ordering::Relaxed) + 1;
        let mut idle = Idle::new();
        while (inner.finished.load(Ordering::Acquire) + RING as u64) < q {
            if inner.failed() {
                return Err(Error::Aborted);
            }
            idle.pause();
        }
        let w = &inner.words()[(q as usize) % RING];
        if let Some(s) = stream {
            Self::device(&inner, inner.dev.write(&w.ready, q, s))?;
        }
        {
            let mut jobs = inner.jobs.lock().expect("jobs");
            jobs[(q as usize) % RING] = j;
        }
        inner.queued.store(q, Ordering::Release);
        if let Some(s) = stream {
            Self::device(&inner, inner.dev.wait(&w.done, q, s))?;
            Self::device(&inner, inner.dev.write(&w.passed, q, s))?;
        }
        Ok(q)
    }

    fn staged(r: &mut Rank, j: Job, stream: Stream) -> Result<(), Error> {
        let inner = r.inner().clone();
        if inner.failed() {
            return Err(Error::Aborted);
        }
        match inner.dev.capturing(stream) {
            Ok(true) => return Err(Error::Unsupported),
            Ok(false) => {}
            Err(e) => return Err(e),
        }
        let _ = Self::hand(inner.clone(), j, Some(stream))?;
        if inner.failed() {
            let ptr = r as *mut Rank as *mut c_void;
            return Self::check(ptr);
        }
        Ok(())
    }
}

impl Default for Rank {
    fn default() -> Rank {
        Rank::new()
    }
}

static VTABLE: VTable = VTable {
    kind: Kind::Tcp,
    rank: Rank::rank_of,
    world: Rank::world_of,
    all_reduce: Rank::all_reduce,
    all_gather: Rank::all_gather,
    exchange: Rank::exchange,
    send: Rank::send,
    recv: Rank::recv,
    barrier: Rank::barrier,
    check: Rank::check,
    abort: Rank::abort,
    all_gather_v: None,
    var_fits: None,
    var_agreed: None,
};

fn proxy_loop(inner: Arc<Inner>) {
    let mut q: u64 = 1;
    let mut idle = Idle::new();
    loop {
        if inner.stop.load(Ordering::Acquire) {
            inner.release();
            return;
        }
        if inner.queued.load(Ordering::Acquire) < q {
            idle.pause();
            continue;
        }
        idle = Idle::new();
        let j = {
            let jobs = inner.jobs.lock().expect("jobs");
            jobs[(q as usize) % RING]
        };
        let moved =
            !inner.failed() && (j.call == Call::Barrier || ready(&inner, q));
        if moved {
            let _ = move_job(&inner, &j);
        }
        if !moved || inner.failed() {
            inner.release();
        } else if j.call != Call::Barrier {
            inner.words()[(q as usize) % RING]
                .done
                .store(q, Ordering::Release);
        }
        inner.finished.store(q, Ordering::Release);
        q += 1;
    }
}

/// Waits for the stream to reach call `q`; false on a failure or a stop.
fn ready(inner: &Inner, q: u64) -> bool {
    let mut idle = Idle::new();
    while inner.words()[(q as usize) % RING].ready.load(Ordering::Acquire) < q {
        if inner.stop.load(Ordering::Acquire) || inner.failed() {
            return false;
        }
        idle.pause();
    }
    true
}

/// One call in parts of at most `part_bytes`: each part copied out, moved
/// over `tcp`, and copied back.
fn move_job(inner: &Inner, j: &Job) -> Result<(), Error> {
    let c = inner.net_iface();
    inner.net_mut().part = 0;
    if j.call == Call::Barrier {
        return c.barrier();
    }
    let d = &inner.dev;
    let w = inner.world() as usize;
    let size = j.t.size();
    let n = j.count * size;
    let per = (if j.call == Call::AllGather {
        inner.opts.part_bytes / w
    } else {
        inner.opts.part_bytes
    }) / size;
    let s = inner.tx_ptr() as DevicePtr;
    let o = inner.rx_ptr() as DevicePtr;
    let mut a: usize = 0;
    let mut k: u32 = 0;
    loop {
        let m = per.min(j.count - a);
        let off = a * size;
        let b = m * size;
        inner.net_mut().part = k;
        if j.call != Call::Recv && b > 0 {
            let host = unsafe { std::slice::from_raw_parts_mut(inner.tx_ptr(), b) };
            Rank::device(inner, d.download(host, j.s + off as u64))?;
        }
        match j.call {
            Call::AllReduce => c.all_reduce(s, o, m, j.t, j.op, 0)?,
            Call::AllGather => c.all_gather(s, o, m, j.t, 0)?,
            Call::Exchange => c.exchange(s, o, m, j.t, j.peer, 0)?,
            Call::Send => c.send(s, m, j.t, j.peer, 0)?,
            Call::Recv => c.recv(o, m, j.t, j.peer, 0)?,
            Call::Barrier => unreachable!(),
        }
        if b > 0 {
            match j.call {
                Call::AllGather => {
                    for i in 0..w {
                        let host = unsafe {
                            std::slice::from_raw_parts(
                                inner.rx_ptr().add(i * b),
                                b,
                            )
                        };
                        Rank::device(
                            inner,
                            d.upload(j.d + i as u64 * n as u64 + off as u64, host),
                        )?;
                    }
                }
                Call::Send => {}
                _ => {
                    let host = unsafe { std::slice::from_raw_parts(inner.rx_ptr(), b) };
                    Rank::device(inner, d.upload(j.d + off as u64, host))?;
                }
            }
        }
        a += m;
        if a >= j.count {
            return Ok(());
        }
        k += 1;
    }
}

/// Runs `body` on `world` threads, rank i a staged rank on `devs[i]` over
/// loopback; the first error returns.
///
/// Upstream: `stage.zig:331  pub fn run`.
pub fn run<C, F>(
    net_opts: tcp::Options,
    devs: &[Arc<dyn Device>],
    opts: Options,
    ctx: C,
    body: F,
) -> Result<(), RunError>
where
    C: Send + Sync,
    F: Fn(Collective, u32, &C) -> Result<(), BodyError> + Send + Sync,
{
    let world = devs.len() as u32;
    let fds = tcp::loopback(world).map_err(|e| RunError::Body(Box::new(e)))?;
    let errs: Mutex<Vec<Option<BodyError>>> =
        Mutex::new((0..world).map(|_| None).collect());
    std::thread::scope(|scope| -> Result<(), RunError> {
        let mut handles = Vec::new();
        for i in 0..world {
            let mut row = [-1; tcp::MAX_RANKS];
            row[..world as usize].copy_from_slice(&fds[i as usize][..world as usize]);
            let dev = Arc::clone(&devs[i as usize]);
            let body_ref = &body;
            let ctx_ref = &ctx;
            let errs_ref = &errs;
            let h = std::thread::Builder::new()
                .name(format!("tp-stage-{i}"))
                .spawn_scoped(scope, move || {
                    let mut net = Box::new(tcp::Rank::init(i, world, &row[..world as usize], net_opts));
                    let mut rank = Rank::new();
                    if let Err(e) = rank.open(&mut net, dev, opts) {
                        let c: BodyError = Box::new(e);
                        errs_ref.lock().expect("errs")[i as usize] = Some(c);
                        let ci = net.iface();
                        ci.abort();
                        net.deinit();
                        return;
                    }
                    let c = rank.iface();
                    if let Err(e) = body_ref(c, i, ctx_ref) {
                        c.abort();
                        errs_ref.lock().expect("errs")[i as usize] = Some(e);
                    }
                    rank.deinit();
                    net.deinit();
                });
            match h {
                Ok(handle) => handles.push(handle),
                Err(e) => {
                    for h in handles {
                        if h.join().is_err() {
                            return Err(RunError::Panic);
                        }
                    }
                    return Err(RunError::Spawn(Box::new(e)));
                }
            }
        }
        for h in handles {
            if h.join().is_err() {
                return Err(RunError::Panic);
            }
        }
        Ok(())
    })?;
    let mut errs = errs.into_inner().expect("errs");
    for e in errs.iter_mut() {
        if let Some(e) = e.take() {
            return Err(RunError::Body(e));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::needless_range_loop)]
    use super::*;
    use crate::tp::host::tests as contract;
    use crate::tp::reference;
    use std::sync::atomic::AtomicUsize;

    const NET: tcp::Options = tcp::Options {
        timeout_ns: 5 * 1_000_000_000,
    };
    const TINY: Options = Options { part_bytes: 64 };

    fn addr(b: &mut [u8]) -> DevicePtr {
        b.as_mut_ptr() as DevicePtr
    }

    fn bytes(p: DevicePtr, n: usize) -> &'static mut [u8] {
        // SAFETY: tests hand host addresses with n bytes live across the call.
        unsafe { std::slice::from_raw_parts_mut(p as *mut u8, n) }
    }

    /// A device whose memory is host memory and whose stream is the caller:
    /// each operation is done when it returns.
    struct Now {
        capturing: bool,
    }

    impl Now {
        const FAILING: Stream = 0xbad0;
        const UNREADABLE: DevicePtr = 0xbad0;
    }

    impl Device for Now {
        fn download(&self, host: &mut [u8], dev: DevicePtr) -> Result<(), Error> {
            if dev == Now::UNREADABLE {
                return Err(Error::BackendFailed);
            }
            let src = bytes(dev, host.len());
            host.copy_from_slice(src);
            Ok(())
        }
        fn upload(&self, dev: DevicePtr, host: &[u8]) -> Result<(), Error> {
            let dst = bytes(dev, host.len());
            dst.copy_from_slice(host);
            Ok(())
        }
        fn write(&self, word: &AtomicU64, value: u64, stream: Stream) -> Result<(), Error> {
            if stream == Now::FAILING {
                return Err(Error::BackendFailed);
            }
            word.store(value, Ordering::Release);
            Ok(())
        }
        fn wait(&self, word: &AtomicU64, value: u64, _: Stream) -> Result<(), Error> {
            while word.load(Ordering::Acquire) < value {
                std::thread::yield_now();
            }
            Ok(())
        }
        fn capturing(&self, _: Stream) -> Result<bool, Error> {
            Ok(self.capturing)
        }
        fn alloc(&self, n: usize) -> Result<Slab, Error> {
            Ok(Slab::new(n))
        }
        fn free(&self, _: Slab) {}
    }

    fn all(world: usize, dev: Arc<Now>) -> Vec<Arc<dyn Device>> {
        (0..world).map(|_| dev.clone() as Arc<dyn Device>).collect()
    }

    /// Upstream: `stage_test.zig:70  test "every call on two, three and four staged ranks equals the reference, whole and in parts"`.
    #[test]
    fn every_call_on_staged_ranks_equals_reference_whole_and_in_parts() {
        let dev: Arc<Now> = Arc::new(Now { capturing: false });
        for w in [2usize, 3, 4] {
            run(NET, &all(w, dev.clone()), Options::default(), (), contract::calls_go)
                .expect("whole");
            run(NET, &all(w, dev.clone()), TINY, (), contract::calls_go).expect("parts");
        }
    }

    /// Upstream: `stage_test.zig:78  test "staged exchange, send and recv between two ranks, and in pairs of four"`.
    #[test]
    fn staged_exchange_send_recv_between_two_and_four() {
        let dev: Arc<Now> = Arc::new(Now { capturing: false });
        for w in [2usize, 4] {
            run(NET, &all(w, dev.clone()), Options::default(), (), contract::pairwise_go)
                .expect("whole");
            run(NET, &all(w, dev.clone()), TINY, (), contract::pairwise_go).expect("parts");
        }
    }

    /// Upstream: `stage_test.zig:86  test "a desynchronised staged call is refused on every rank, and abort frees a waiting peer"`.
    #[test]
    fn staged_desync_refused_and_abort_frees_waiting_peer() {
        let dev: Arc<Now> = Arc::new(Now { capturing: false });
        run(NET, &all(2, dev.clone()), Options::default(), (), contract::desync_go)
            .expect("desync");
        run(NET, &all(2, dev.clone()), Options::default(), (), contract::aborts_go)
            .expect("abort");
    }

    fn kind_ok_go(c: Collective, _: u32, _: &()) -> Result<(), BodyError> {
        assert_eq!(Kind::Tcp, c.kind());
        c.barrier()?;
        Ok(())
    }

    /// Upstream: `stage_test.zig:99  test "staging is the TCP Kind"`.
    #[test]
    fn staging_is_the_tcp_kind() {
        let dev: Arc<Now> = Arc::new(Now { capturing: false });
        run(NET, &all(2, dev), Options::default(), (), kind_ok_go).expect("kind");
    }

    fn parts_go(c: Collective, rank: u32, _: &()) -> Result<(), BodyError> {
        let mut a = [1u8; 128];
        let mut b = [0u8; 128];
        let r = if rank == 0 {
            c.all_reduce(addr(&mut a), addr(&mut b), 128, DType::U8, Op::Sum, 0)
        } else {
            match c.all_reduce(addr(&mut a[..64]), addr(&mut b[..64]), 64, DType::U8, Op::Sum, 0) {
                Err(e) => Err(e),
                Ok(()) => c.all_reduce(
                    addr(&mut a[64..]),
                    addr(&mut b[64..]),
                    64,
                    DType::U8,
                    Op::Sum,
                    0,
                ),
            }
        };
        match r {
            Ok(()) => Err(Box::new(std::io::Error::other("ShouldHaveFailed"))),
            Err(e) if e == Error::Invalid || e == Error::Aborted => Ok(()),
            Err(e) => Err(Box::new(e)),
        }
    }

    /// Upstream: `stage_test.zig:117  test "one call in two parts against two whole calls is refused, though every part's count agrees"`.
    #[test]
    fn one_call_in_two_parts_against_two_whole_calls_is_refused() {
        let dev: Arc<Now> = Arc::new(Now { capturing: false });
        run(NET, &all(2, dev), TINY, (), parts_go).expect("parts");
    }

    /// Upstream: `stage_test.zig:128  test "ranks that differ in their part size refuse to open"`.
    #[test]
    fn ranks_that_differ_in_part_size_refuse_to_open() {
        let dev: Arc<Now> = Arc::new(Now { capturing: false });
        let fds = tcp::loopback(2).expect("loopback");
        let mut nets = [
            Box::new(tcp::Rank::init(0, 2, &[-1, fds[0][1]], NET)),
            Box::new(tcp::Rank::init(1, 2, &[fds[1][0], -1], NET)),
        ];
        let errs: Mutex<[Option<Error>; 2]> = Mutex::new([None, None]);
        let (first, second) = nets.split_at_mut(1);
        let n0 = &mut first[0];
        let n1 = &mut second[0];
        std::thread::scope(|s| {
            let errs_ref = &errs;
            let dev1 = dev.clone();
            let h = s.spawn(move || {
                let mut r = Rank::new();
                let res = r.open(n1, dev1, Options { part_bytes: 128 });
                if let Err(e) = res {
                    errs_ref.lock().unwrap()[1] = Some(e);
                    return;
                }
                r.deinit();
            });
            let mut r = Rank::new();
            let res = r.open(n0, dev.clone(), Options { part_bytes: 64 });
            if let Err(e) = res {
                errs.lock().unwrap()[0] = Some(e);
            } else {
                r.deinit();
            }
            h.join().unwrap();
        });
        assert_eq!(Some(Error::Invalid), errs.lock().unwrap()[0]);
        assert_eq!(Some(Error::Invalid), errs.lock().unwrap()[1]);
        assert!(matches!(
            run(
                NET,
                &all(2, dev),
                Options { part_bytes: 8 },
                (),
                |_, _, _| Err(Box::new(std::io::Error::other("open failed"))),
            ),
            Err(RunError::Body(_))
        ));
        for n in nets.iter_mut() {
            n.deinit();
        }
    }

    fn capture_go(c: Collective, _: u32, _: &()) -> Result<(), BodyError> {
        let mut a = [0u8; 16];
        let mut b = [0u8; 32];
        assert_eq!(
            c.all_gather(addr(&mut a), addr(&mut b), 16, DType::U8, 0),
            Err(Error::Unsupported)
        );
        Ok(())
    }

    /// Upstream: `stage_test.zig:160  test "a capturing stream is refused before anything is queued"`.
    #[test]
    fn a_capturing_stream_is_refused_before_anything_is_queued() {
        let dev: Arc<Now> = Arc::new(Now { capturing: true });
        run(NET, &all(2, dev), Options::default(), (), capture_go).expect("capture");
    }

    fn whole_go(c: Collective, rank: u32, _: &()) -> Result<(), BodyError> {
        assert!(!c.var_fits(200));
        assert!(!c.var_agreed()?);
        let mut ins = [[0u8; 200]; 2];
        for r in 0..2 {
            reference::fill(&mut ins[r], DType::U8, r as u32, 11);
        }
        let mut out = [0xEEu8; 400];
        let lens = [17i32, 200];
        c.all_gather_v(
            addr(&mut ins[rank as usize]),
            addr(&mut out),
            200,
            lens.as_ptr() as DevicePtr,
            DType::U8,
            0,
        )?;
        assert_eq!(&ins[0], &out[0..200]);
        assert_eq!(&ins[1], &out[200..]);
        Ok(())
    }

    /// Upstream: `stage_test.zig:180  test "a staged variable-length all-gather moves whole strides"`.
    #[test]
    fn staged_variable_length_all_gather_moves_whole_strides() {
        let dev: Arc<Now> = Arc::new(Now { capturing: false });
        run(NET, &all(2, dev), TINY, (), whole_go).expect("whole");
    }

    fn broken_go(c: Collective, rank: u32, proxy: &bool) -> Result<(), BodyError> {
        let mut a = [0u8; 16];
        let mut b = [0u8; 32];
        if rank == 1 {
            let r = if *proxy {
                c.all_gather(Now::UNREADABLE, addr(&mut b), 16, DType::U8, 0)
            } else {
                c.all_gather(addr(&mut a), addr(&mut b), 16, DType::U8, Now::FAILING)
            };
            assert_eq!(r, Err(Error::BackendFailed));
            assert_eq!(c.check(), Err(Error::BackendFailed));
            return Ok(());
        }
        match c.all_gather(addr(&mut a), addr(&mut b), 16, DType::U8, 0) {
            Ok(()) => Err(Box::new(std::io::Error::other("ShouldHaveFailed"))),
            Err(e) if e == Error::Aborted || e == Error::PeerFailed => Ok(()),
            Err(e) => Err(Box::new(e)),
        }
    }

    /// Upstream: `stage_test.zig:200  test "a device call that fails, on the stream or in the proxy, is BackendFailed here and ends the peer's call"`.
    #[test]
    fn a_device_call_that_fails_is_backend_failed_and_ends_peers_call() {
        let dev: Arc<Now> = Arc::new(Now { capturing: false });
        run(NET, &all(2, dev.clone()), Options::default(), false, broken_go)
            .expect("host");
        run(NET, &all(2, dev), Options::default(), true, broken_go).expect("proxy");
    }

    // -- stage_later_test.zig --

    const LATER_ROUNDS: usize = 10;
    const LATER_COUNT: usize = 96;

    enum Item {
        Write(usize, u64),
        Wait(usize, u64),
    }

    struct Later {
        items: Mutex<Vec<Item>>,
        head: AtomicUsize,
        tail: AtomicUsize,
        held: AtomicBool,
        quit: AtomicBool,
    }

    impl Later {
        fn new() -> Arc<Later> {
            Arc::new(Later {
                items: Mutex::new(Vec::with_capacity(4096)),
                head: AtomicUsize::new(0),
                tail: AtomicUsize::new(0),
                held: AtomicBool::new(true),
                quit: AtomicBool::new(false),
            })
        }

        fn push(&self, it: Item) {
            loop {
                let t = self.tail.load(Ordering::Relaxed);
                let h = self.head.load(Ordering::Acquire);
                if t - h < 4096 {
                    self.items.lock().unwrap().push(it);
                    self.tail.store(t + 1, Ordering::Release);
                    return;
                }
                std::thread::yield_now();
            }
        }

        fn loop_run(self: Arc<Later>) {
            loop {
                let h = self.head.load(Ordering::Relaxed);
                if self.held.load(Ordering::Acquire)
                    || h == self.tail.load(Ordering::Acquire)
                {
                    if self.quit.load(Ordering::Acquire) {
                        return;
                    }
                    std::thread::yield_now();
                    continue;
                }
                let it = self.items.lock().unwrap().remove(0);
                match it {
                    Item::Write(w, v) => {
                        // SAFETY: the slab word is live until the stream drains.
                        unsafe { &*(w as *const AtomicU64) }.store(v, Ordering::Release);
                    }
                    Item::Wait(w, v) => loop {
                        // SAFETY: as above.
                        if unsafe { &*(w as *const AtomicU64) }.load(Ordering::Acquire) >= v {
                            break;
                        }
                        std::thread::yield_now();
                    },
                }
                self.head.store(h + 1, Ordering::Release);
            }
        }

        fn sync(&self) {
            while self.head.load(Ordering::Acquire) != self.tail.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
        }
    }

    struct LaterDev;
    // SAFETY: the test's Later outlives the device and stream use.
    unsafe impl Send for LaterDev {}
    // SAFETY: as above; writes go through atomics.
    unsafe impl Sync for LaterDev {}

    impl Device for LaterDev {
        fn download(&self, host: &mut [u8], dev: DevicePtr) -> Result<(), Error> {
            let src = bytes(dev, host.len());
            host.copy_from_slice(src);
            Ok(())
        }
        fn upload(&self, dev: DevicePtr, host: &[u8]) -> Result<(), Error> {
            let dst = bytes(dev, host.len());
            dst.copy_from_slice(host);
            Ok(())
        }
        fn write(&self, word: &AtomicU64, value: u64, stream: Stream) -> Result<(), Error> {
            let l = unsafe { &*(stream as *const Later) };
            l.push(Item::Write(word as *const AtomicU64 as usize, value));
            let _ = self;
            Ok(())
        }
        fn wait(&self, word: &AtomicU64, value: u64, stream: Stream) -> Result<(), Error> {
            let l = unsafe { &*(stream as *const Later) };
            l.push(Item::Wait(word as *const AtomicU64 as usize, value));
            let _ = self;
            Ok(())
        }
        fn capturing(&self, _: Stream) -> Result<bool, Error> {
            Ok(false)
        }
        fn alloc(&self, n: usize) -> Result<Slab, Error> {
            Ok(Slab::new(n))
        }
        fn free(&self, _: Slab) {}
    }

    fn queued_go(c: Collective, rank: u32, _: &()) -> Result<(), BodyError> {
        let l = Later::new();
        let stream = Arc::as_ptr(&l) as Stream;
        let thread = {
            let l2 = Arc::clone(&l);
            std::thread::spawn(move || Later::loop_run(l2))
        };
        let peer = rank ^ 1;
        let mut ins = [[0u8; LATER_COUNT * 4]; LATER_ROUNDS];
        let mut sums = [[0xEEu8; LATER_COUNT * 4]; LATER_ROUNDS];
        let mut all = [[0xEEu8; 2 * LATER_COUNT * 4]; LATER_ROUNDS];
        let mut trades = [[0xEEu8; LATER_COUNT * 4]; LATER_ROUNDS];
        for k in 0..LATER_ROUNDS {
            reference::fill(&mut ins[k], DType::F32, rank, k as u64);
            c.all_reduce(
                addr(&mut ins[k]),
                addr(&mut sums[k]),
                LATER_COUNT,
                DType::F32,
                Op::Sum,
                stream,
            )?;
            c.all_gather(
                addr(&mut ins[k]),
                addr(&mut all[k]),
                LATER_COUNT,
                DType::F32,
                stream,
            )?;
            c.exchange(
                addr(&mut ins[k]),
                addr(&mut trades[k]),
                LATER_COUNT,
                DType::F32,
                peer,
                stream,
            )?;
        }
        sock::sleep_ns(50 * 1_000_000);
        for k in 0..LATER_ROUNDS {
            assert!(sums[k].iter().all(|&x| x == 0xEE));
            assert!(all[k].iter().all(|&x| x == 0xEE));
            assert!(trades[k].iter().all(|&x| x == 0xEE));
        }
        l.held.store(false, Ordering::Release);
        l.sync();
        c.check()?;
        for k in 0..LATER_ROUNDS {
            let mut each = [[0u8; LATER_COUNT * 4]; 2];
            for r in 0..2 {
                reference::fill(&mut each[r], DType::F32, r as u32, k as u64);
            }
            let mut want = [0u8; LATER_COUNT * 4];
            reference::reduce(&mut want, &[&each[0], &each[1]], DType::F32, Op::Sum);
            assert_eq!(&want, &sums[k]);
            assert_eq!(&each[0], &all[k][..LATER_COUNT * 4]);
            assert_eq!(&each[1], &all[k][LATER_COUNT * 4..]);
            assert_eq!(&each[peer as usize], &trades[k]);
        }
        l.quit.store(true, Ordering::Release);
        thread.join().unwrap();
        Ok(())
    }

    /// Upstream: `stage_later_test.zig:144  test "staged calls return before their stream runs, and the stream then gives every one the reference's bytes"`.
    #[test]
    fn staged_calls_return_before_their_stream_runs() {
        let dev: Arc<dyn Device> = Arc::new(LaterDev);
        let devs = vec![dev.clone(), dev];
        run(NET, &devs, TINY, (), queued_go).expect("later");
    }

    fn freed_go(c: Collective, rank: u32, _: &()) -> Result<(), BodyError> {
        if rank == 1 {
            sock::sleep_ns(20 * 1_000_000);
            c.abort();
            return Ok(());
        }
        let l = Later::new();
        let stream = Arc::as_ptr(&l) as Stream;
        let thread = {
            let l2 = Arc::clone(&l);
            std::thread::spawn(move || Later::loop_run(l2))
        };
        let mut a = [1u8; LATER_COUNT * 4];
        let mut b = [[0u8; 2 * LATER_COUNT * 4]; LATER_ROUNDS];
        for k in 0..LATER_ROUNDS {
            if let Err(e) = c.all_gather(
                addr(&mut a),
                addr(&mut b[k]),
                LATER_COUNT,
                DType::F32,
                stream,
            ) {
                assert_eq!(Error::Aborted, e);
            }
        }
        sock::sleep_ns(50 * 1_000_000);
        l.held.store(false, Ordering::Release);
        l.sync();
        assert_eq!(c.check(), Err(Error::Aborted));
        l.quit.store(true, Ordering::Release);
        thread.join().unwrap();
        Ok(())
    }

    /// Upstream: `stage_later_test.zig:171  test "an abort while staged calls wait on a held stream lets the stream drain"`.
    #[test]
    fn an_abort_while_staged_calls_wait_on_a_held_stream_lets_it_drain() {
        let dev: Arc<dyn Device> = Arc::new(LaterDev);
        let devs = vec![dev.clone(), dev];
        run(NET, &devs, TINY, (), freed_go).expect("freed");
    }
}
