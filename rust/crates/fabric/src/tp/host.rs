//! In-process ranks over host memory: the `Collective` contract without a
//! GPU (desyncs refused, abort wakes waiters).
//!
//! Port of `zig/src/fabric/tp/host.zig` (312 lines), with its
//! `host_test.zig` witnesses.

use super::collective::{check_peer, Collective, DType, DevicePtr, Error, Kind, Op, Stream, VTable};
use super::reference;
use super::sock;
use std::ffi::c_void;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub const MAX_RANKS: usize = 8;

/// Upstream: `host.zig:12  pub const Call`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Call {
    #[default]
    None,
    AllReduce,
    AllGather,
    AllGatherV,
    Exchange,
    Barrier,
}

/// Upstream: `host.zig:14  pub const Post`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Post {
    pub call: Call,
    pub send: DevicePtr,
    pub recv: DevicePtr,
    pub count: usize,
    pub t: DType,
    pub op: Op,
    pub peer: u32,
    pub lens: DevicePtr,
}

/// One-way message slot from rank `src` to rank `dst` (send / recv).
struct Slot {
    buf: AtomicU64,
    bytes: AtomicUsize,
    taken: AtomicBool,
}

/// Upstream: `host.zig:19  pub const Group`.
pub struct Group {
    pub world: u32,
    /// A wait longer than this is `Error::Timeout` (a peer that never calls).
    pub timeout_ns: u64,
    posts: Mutex<Vec<Post>>,
    arrived: AtomicU32,
    generation: AtomicU32,
    aborted: AtomicBool,
    /// Ranks (a bit each) whose transport refuses device lengths: their
    /// `all_gather_v` moves whole strides (tests).
    pub var_refuse: u32,
    slots: Vec<Vec<Slot>>,
}

impl Group {
    /// Upstream: `host.zig:36  pub fn init`.
    pub fn init(world: u32) -> Arc<Group> {
        assert!(world >= 1 && world as usize <= MAX_RANKS);
        let mut slots = Vec::with_capacity(world as usize);
        for _ in 0..world {
            let mut row = Vec::with_capacity(world as usize);
            for _ in 0..world {
                row.push(Slot {
                    buf: AtomicU64::new(0),
                    bytes: AtomicUsize::new(0),
                    taken: AtomicBool::new(false),
                });
            }
            slots.push(row);
        }
        Arc::new(Group {
            world,
            timeout_ns: 10 * 1_000_000_000,
            posts: Mutex::new(vec![Post::default(); world as usize]),
            arrived: AtomicU32::new(0),
            generation: AtomicU32::new(0),
            aborted: AtomicBool::new(false),
            var_refuse: 0,
            slots,
        })
    }

    /// Upstream: `host.zig:41  pub fn rank`.
    pub fn rank(self: &Arc<Group>, r: u32) -> Rank {
        assert!(r < self.world);
        Rank {
            group: Arc::clone(self),
            me: r,
            var_agreed: AtomicU8::new(0),
        }
    }

    /// Posts rank `me`'s call, waits for all, and refuses calls that do not
    /// match rank 0's.
    ///
    /// Upstream: `host.zig:48  pub fn enter`.
    pub fn enter(&self, me: u32, p: Post) -> Result<(), Error> {
        if self.aborted.load(Ordering::Acquire) {
            return Err(Error::Aborted);
        }
        {
            let mut posts = self.posts.lock().expect("posts");
            posts[me as usize] = p;
        }
        self.meet()?;
        let r0 = {
            let posts = self.posts.lock().expect("posts");
            posts[0]
        };
        if r0.call != p.call || r0.count != p.count || r0.t != p.t || r0.op != p.op {
            self.aborted.store(true, Ordering::Release);
            return Err(Error::Invalid);
        }
        Ok(())
    }

    /// Sense-reversing barrier over every rank; `Error::Aborted` once any
    /// rank aborts.
    ///
    /// Upstream: `host.zig:61  pub fn meet`.
    pub fn meet(&self) -> Result<(), Error> {
        let generation = self.generation.load(Ordering::Acquire);
        if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == self.world {
            self.arrived.store(0, Ordering::Release);
            self.generation.fetch_add(1, Ordering::AcqRel);
            return if self.aborted.load(Ordering::Acquire) {
                Err(Error::Aborted)
            } else {
                Ok(())
            };
        }
        let t0 = now();
        while self.generation.load(Ordering::Acquire) == generation {
            if self.aborted.load(Ordering::Acquire) {
                return Err(Error::Aborted);
            }
            if now().saturating_sub(t0) > self.timeout_ns {
                return Err(Error::Timeout);
            }
            std::thread::yield_now();
        }
        if self.aborted.load(Ordering::Acquire) {
            return Err(Error::Aborted);
        }
        Ok(())
    }
}

/// Upstream: `host.zig:80  pub fn now`.
pub fn now() -> u64 {
    sock::now_ns()
}

/// A mutable byte view of a host address; an empty slice for length 0.
///
/// # Safety
/// `p` must point to at least `n` initialized bytes valid for the call.
unsafe fn bytes_at<'a>(p: DevicePtr, n: usize) -> &'a mut [u8] {
    if n == 0 {
        return &mut [];
    }
    // SAFETY: the caller upholds the pointer and length contract above.
    unsafe { std::slice::from_raw_parts_mut(p as *mut u8, n) }
}

/// Upstream: `host.zig:97  pub const Rank`.
pub struct Rank {
    group: Arc<Group>,
    me: u32,
    /// `var_agreed`'s answer, once this communicator agreed: 0 unknown, 1 false, 2 true.
    var_agreed: AtomicU8,
}

impl Rank {
    /// Upstream: `host.zig:104  pub fn iface`.
    pub fn iface(self: &Arc<Rank>) -> Collective {
        Collective {
            ptr: Arc::as_ptr(self) as *mut c_void,
            vtable: &VTABLE,
        }
    }

    fn self_<'a>(ptr: *mut c_void) -> &'a Rank {
        // SAFETY: every vtable pointer comes from a live `Arc<Rank>` kept by
        // the rank's thread (and `run` joins before dropping).
        unsafe { &*(ptr as *const Rank) }
    }

    fn enter(&self, p: Post) -> Result<(), Error> {
        self.group.enter(self.me, p)
    }

    fn posts(&self) -> Vec<Post> {
        self.group.posts.lock().expect("posts").clone()
    }

    fn all_reduce(
        ptr: *mut c_void,
        s: DevicePtr,
        r: DevicePtr,
        count: usize,
        t: DType,
        op: Op,
        _: Stream,
    ) -> Result<(), Error> {
        let this = Self::self_(ptr);
        let g = &this.group;
        this.enter(Post {
            call: Call::AllReduce,
            send: s,
            recv: r,
            count,
            t,
            op,
            ..Post::default()
        })?;
        let n = count * t.size();
        let posts = this.posts();
        let mut ins: Vec<&[u8]> = Vec::with_capacity(g.world as usize);
        for p in &posts[..g.world as usize] {
            // SAFETY: the caller keeps every rank's input live across the call.
            ins.push(unsafe { bytes_at(p.send, n) });
        }
        let mut scratch = [0u8; 1 << 16];
        if n > scratch.len() {
            return Err(Error::Unsupported);
        }
        if n > 0 {
            reference::reduce(&mut scratch[..n], &ins, t, op);
        }
        g.meet()?;
        // SAFETY: the recv buffer is the caller's; the barrier proves every
        // rank's input has been read.
        unsafe { bytes_at(r, n) }.copy_from_slice(&scratch[..n]);
        g.meet()
    }

    fn all_gather(
        ptr: *mut c_void,
        s: DevicePtr,
        r: DevicePtr,
        count: usize,
        t: DType,
        _: Stream,
    ) -> Result<(), Error> {
        let this = Self::self_(ptr);
        let g = &this.group;
        this.enter(Post {
            call: Call::AllGather,
            send: s,
            recv: r,
            count,
            t,
            ..Post::default()
        })?;
        let n = count * t.size();
        let posts = this.posts();
        // SAFETY: caller's out buffer is world * n bytes.
        let out = unsafe { bytes_at(r, n * g.world as usize) };
        for i in 0..g.world as usize {
            // SAFETY: every rank's send buffer is live across the call.
            let src = unsafe { bytes_at(posts[i].send, n) };
            out[i * n..(i + 1) * n].copy_from_slice(src);
        }
        g.meet()
    }

    fn lens_at(p: DevicePtr, world: u32) -> Vec<i32> {
        if world == 0 {
            return Vec::new();
        }
        // SAFETY: caller provides world i32 lens.
        let slice = unsafe { std::slice::from_raw_parts(p as *const i32, world as usize) };
        slice.to_vec()
    }

    fn all_gather_v(
        ptr: *mut c_void,
        s: DevicePtr,
        r: DevicePtr,
        stride: usize,
        lens: DevicePtr,
        t: DType,
        _: Stream,
    ) -> Result<(), Error> {
        let this = Self::self_(ptr);
        let g = &this.group;
        this.enter(Post {
            call: Call::AllGatherV,
            send: s,
            recv: r,
            count: stride,
            t,
            lens,
            ..Post::default()
        })?;
        let n = stride * t.size();
        let mine = Self::lens_at(lens, g.world);
        let posts = this.posts();
        for p in posts.iter().take(g.world as usize) {
            if mine != Self::lens_at(p.lens, g.world) {
                aborted(g);
                return Err(Error::Invalid);
            }
        }
        let whole = g.var_refuse & (1u32 << this.me) != 0;
        // SAFETY: caller's out buffer is world * n bytes.
        let out = unsafe { bytes_at(r, n * g.world as usize) };
        for i in 0..g.world as usize {
            if mine[i] < 0 || mine[i] as usize > n {
                aborted(g);
                return Err(Error::Invalid);
            }
            let len: usize = if whole { n } else { mine[i] as usize };
            // SAFETY: rank i's send buffer holds at least len bytes.
            let src = unsafe { bytes_at(posts[i].send, len) };
            out[i * n..i * n + len].copy_from_slice(src);
        }
        g.meet()
    }

    fn var_fits(ptr: *mut c_void, bytes: usize) -> bool {
        let this = Self::self_(ptr);
        bytes > 0 && this.group.var_refuse & (1u32 << this.me) == 0
    }

    fn var_agreed(ptr: *mut c_void) -> Result<bool, Error> {
        let this = Self::self_(ptr);
        let cached = this.var_agreed.load(Ordering::Acquire);
        if cached != 0 {
            return Ok(cached == 2);
        }
        let mine: i32 = i32::from(Rank::var_fits(ptr, 16));
        let mut all = [0i32; MAX_RANKS];
        let c = Collective { ptr, vtable: &VTABLE };
        c.all_gather(
            (&mine as *const i32) as DevicePtr,
            all.as_mut_ptr() as DevicePtr,
            1,
            DType::I32,
            0,
        )?;
        let ok = all[..this.group.world as usize].iter().min() == Some(&1);
        this.var_agreed
            .store(if ok { 2 } else { 1 }, Ordering::Release);
        Ok(ok)
    }

    fn exchange(
        ptr: *mut c_void,
        s: DevicePtr,
        r: DevicePtr,
        count: usize,
        t: DType,
        peer: u32,
        _: Stream,
    ) -> Result<(), Error> {
        let this = Self::self_(ptr);
        let g = &this.group;
        check_peer(this.me, g.world, peer)?;
        this.enter(Post {
            call: Call::Exchange,
            send: s,
            recv: r,
            count,
            t,
            peer,
            ..Post::default()
        })?;
        let posts = this.posts();
        if posts[peer as usize].peer != this.me {
            aborted(g);
            return Err(Error::Invalid);
        }
        let n = count * t.size();
        // SAFETY: both buffers are the caller's; the peer's post names its send.
        let src = unsafe { bytes_at(posts[peer as usize].send, n) };
        // SAFETY: caller's recv buffer.
        unsafe { bytes_at(r, n) }.copy_from_slice(src);
        g.meet()
    }

    fn send(
        ptr: *mut c_void,
        buf: DevicePtr,
        count: usize,
        t: DType,
        peer: u32,
        _: Stream,
    ) -> Result<(), Error> {
        let this = Self::self_(ptr);
        let g = &this.group;
        check_peer(this.me, g.world, peer)?;
        let slot = &g.slots[this.me as usize][peer as usize];
        slot.bytes.store(count * t.size(), Ordering::Release);
        slot.taken.store(false, Ordering::Release);
        slot.buf
            .store(if buf == 0 { 1 } else { buf }, Ordering::Release);
        Self::wait_for(g, &slot.taken, true)?;
        slot.buf.store(0, Ordering::Release);
        Ok(())
    }

    fn recv(
        ptr: *mut c_void,
        buf: DevicePtr,
        count: usize,
        t: DType,
        peer: u32,
        _: Stream,
    ) -> Result<(), Error> {
        let this = Self::self_(ptr);
        let g = &this.group;
        check_peer(this.me, g.world, peer)?;
        let slot = &g.slots[peer as usize][this.me as usize];
        let t0 = now();
        let mut src = slot.buf.load(Ordering::Acquire);
        while src == 0 {
            if g.aborted.load(Ordering::Acquire) {
                return Err(Error::Aborted);
            }
            if now().saturating_sub(t0) > g.timeout_ns {
                return Err(Error::Timeout);
            }
            std::thread::yield_now();
            src = slot.buf.load(Ordering::Acquire);
        }
        let n = count * t.size();
        if slot.bytes.load(Ordering::Acquire) != n {
            aborted(g);
            return Err(Error::Invalid);
        }
        // SAFETY: the sender keeps `src` live until `taken` is set.
        let src_bytes = unsafe { bytes_at(src, n) };
        // SAFETY: caller's recv buffer.
        unsafe { bytes_at(buf, n) }.copy_from_slice(src_bytes);
        slot.taken.store(true, Ordering::Release);
        Ok(())
    }

    fn wait_for(g: &Group, flag: &AtomicBool, want: bool) -> Result<(), Error> {
        let t0 = now();
        while flag.load(Ordering::Acquire) != want {
            if g.aborted.load(Ordering::Acquire) {
                return Err(Error::Aborted);
            }
            if now().saturating_sub(t0) > g.timeout_ns {
                return Err(Error::Timeout);
            }
            std::thread::yield_now();
        }
        Ok(())
    }

    fn barrier(ptr: *mut c_void) -> Result<(), Error> {
        let this = Self::self_(ptr);
        this.enter(Post {
            call: Call::Barrier,
            ..Post::default()
        })?;
        this.group.meet()
    }

    fn check(ptr: *mut c_void) -> Result<(), Error> {
        let this = Self::self_(ptr);
        if this.group.aborted.load(Ordering::Acquire) {
            return Err(Error::Aborted);
        }
        Ok(())
    }

    fn abort(ptr: *mut c_void) {
        aborted(&Self::self_(ptr).group);
    }

    fn rank_of(ptr: *mut c_void) -> u32 {
        Self::self_(ptr).me
    }

    fn world_of(ptr: *mut c_void) -> u32 {
        Self::self_(ptr).group.world
    }
}

fn aborted(g: &Group) {
    g.aborted.store(true, Ordering::Release);
}

static VTABLE: VTable = VTable {
    kind: Kind::Host,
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
    all_gather_v: Some(Rank::all_gather_v),
    var_fits: Some(Rank::var_fits),
    var_agreed: Some(Rank::var_agreed),
};

/// The body's error as the transport returns it (upstream's `anyerror`).
pub type BodyError = Box<dyn std::error::Error + Send + Sync>;

/// A run's failure: a rank body's error, or a failed thread spawn.
pub enum RunError {
    Body(BodyError),
    Spawn(BodyError),
    Panic,
}

impl fmt::Debug for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RunError::Body(e) => write!(f, "body error: {e}"),
            RunError::Spawn(e) => write!(f, "spawn error: {e}"),
            RunError::Panic => f.write_str("rank thread panicked"),
        }
    }
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RunError::Body(e) => write!(f, "{e}"),
            RunError::Spawn(e) => write!(f, "{e}"),
            RunError::Panic => f.write_str("rank thread panicked"),
        }
    }
}

impl std::error::Error for RunError {}

/// Upstream: `host.zig:250  pub const Options`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// `Group.var_refuse`: ranks whose transport takes no device lengths.
    pub var_refuse: u32,
}

/// Runs `body(rank_collective, rank, ctx)` on `world` threads at once and
/// returns the first error any rank hit.
///
/// Upstream: `host.zig:241  pub fn run`.
pub fn run<C, F>(world: u32, ctx: C, body: F) -> Result<(), RunError>
where
    C: Send + Sync,
    F: Fn(Collective, u32, &C) -> Result<(), BodyError> + Send + Sync,
{
    run_with(world, Options::default(), ctx, body)
}

/// Upstream: `host.zig:249  pub fn runWith`.
pub fn run_with<C, F>(world: u32, opts: Options, ctx: C, body: F) -> Result<(), RunError>
where
    C: Send + Sync,
    F: Fn(Collective, u32, &C) -> Result<(), BodyError> + Send + Sync,
{
    run_spawning(world, opts, ctx, body, |_| Ok(()))
}

/// `run_with` with each rank's thread admitted by `spawner(rank)`: tests
/// plant a failed spawn with it.
///
/// Upstream: `host.zig:266  pub fn runSpawning`.
pub fn run_spawning<C, F, S>(
    world: u32,
    opts: Options,
    ctx: C,
    body: F,
    spawner: S,
) -> Result<(), RunError>
where
    C: Send + Sync,
    F: Fn(Collective, u32, &C) -> Result<(), BodyError> + Send + Sync,
    S: Fn(u32) -> Result<(), BodyError>,
{
    let mut group = Group::init(world);
    Arc::get_mut(&mut group).expect("fresh group").var_refuse = opts.var_refuse;
    let errs: Mutex<Vec<Option<BodyError>>> = Mutex::new((0..world).map(|_| None).collect());
    let outcome = std::thread::scope(|scope| -> Result<(), RunError> {
        let mut handles: Vec<std::thread::ScopedJoinHandle<'_, ()>> = Vec::new();
        for i in 0..world {
            if let Err(e) = spawner(i) {
                group.aborted.store(true, Ordering::Release);
                for h in handles {
                    if h.join().is_err() {
                        return Err(RunError::Panic);
                    }
                }
                return Err(RunError::Spawn(e));
            }
            let rank = Arc::new(Rank {
                group: Arc::clone(&group),
                me: i,
                var_agreed: AtomicU8::new(0),
            });
            let body_ref = &body;
            let ctx_ref = &ctx;
            let errs_ref = &errs;
            let h = std::thread::Builder::new()
                .name(format!("tp-host-{i}"))
                .spawn_scoped(scope, move || {
                    let c = rank.iface();
                    if let Err(e) = body_ref(c, i, ctx_ref) {
                        rank.group.aborted.store(true, Ordering::Release);
                        errs_ref.lock().expect("errs")[i as usize] = Some(e);
                    }
                });
            match h {
                Ok(handle) => handles.push(handle),
                Err(e) => {
                    group.aborted.store(true, Ordering::Release);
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
    });
    outcome?;
    let mut errs = errs.into_inner().expect("errs");
    for e in errs.iter_mut() {
        if let Some(e) = e.take() {
            return Err(RunError::Body(e));
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    #![allow(clippy::needless_range_loop)]
    use super::*;

    fn addr(b: &mut [u8]) -> DevicePtr {
        b.as_mut_ptr() as DevicePtr
    }

    const N: usize = 96;

    /// Upstream: `host_test.zig:17  pub const Calls`.
    pub(crate) fn calls_go(c: Collective, rank: u32, _: &()) -> Result<(), BodyError> {
        let world = c.world() as usize;
        for t in [DType::F32, DType::Bf16, DType::I32, DType::F16] {
            let bytes = N * t.size();
            let mut mine = [0u8; N * 8];
            let mut out = [0u8; N * 8 * MAX_RANKS];
            reference::fill(&mut mine[..bytes], t, rank, 7);
            let mut ins = [[0u8; N * 8]; MAX_RANKS];
            let mut views: Vec<&[u8]> = Vec::new();
            for r in 0..world {
                reference::fill(&mut ins[r][..bytes], t, r as u32, 7);
            }
            for r in 0..world {
                views.push(&ins[r][..bytes]);
            }
            let mut want = [0u8; N * 8];
            reference::reduce(&mut want[..bytes], &views, t, Op::Sum);
            c.all_reduce(addr(&mut mine), addr(&mut out), N, t, Op::Sum, 0)?;
            assert_eq!(&want[..bytes], &out[..bytes]);
            c.all_reduce(addr(&mut mine), addr(&mut mine), N, t, Op::Sum, 0)?;
            assert_eq!(&want[..bytes], &mine[..bytes]);
            reference::fill(&mut mine[..bytes], t, rank, 7);
            c.all_gather(addr(&mut mine), addr(&mut out), N, t, 0)?;
            for r in 0..world {
                assert_eq!(views[r], &out[r * bytes..(r + 1) * bytes]);
            }
        }
        c.barrier()?;
        Ok(())
    }

    /// Upstream: `host_test.zig:46  test "every call on two, three and four in-process ranks equals the reference"`.
    #[test]
    fn every_call_on_two_three_four_in_process_ranks_equals_reference() {
        run(2, (), calls_go).expect("2 ranks");
        run(3, (), calls_go).expect("3 ranks");
        run(4, (), calls_go).expect("4 ranks");
    }

    /// Upstream: `host_test.zig:50  pub const Pairwise`.
    pub(crate) fn pairwise_go(c: Collective, rank: u32, _: &()) -> Result<(), BodyError> {
        let mut mine = [rank as u8 + 1; 64];
        let mut got = [0u8; 64];
        let peer = rank ^ 1;
        c.exchange(addr(&mut mine), addr(&mut got), 64, DType::U8, peer, 0)?;
        assert_eq!(&[peer as u8 + 1; 64], &got);
        if rank == 0 {
            c.send(addr(&mut mine), 16, DType::F32, 1, 0)?;
        } else if rank == 1 {
            let mut buf = [0u8; 64];
            c.recv(addr(&mut buf), 16, DType::F32, 0, 0)?;
            assert_eq!(&[1u8; 64], &buf);
        }
        assert_eq!(
            c.exchange(addr(&mut mine), addr(&mut got), 64, DType::U8, rank, 0),
            Err(Error::Invalid)
        );
        Ok(())
    }

    /// Upstream: `host_test.zig:72  test "exchange, send and recv between two ranks, and in pairs of four"`.
    #[test]
    fn exchange_send_recv_between_two_ranks_and_in_pairs_of_four() {
        run(2, (), pairwise_go).expect("2");
        run(4, (), pairwise_go).expect("4");
    }

    /// Upstream: `host_test.zig:76  pub const Desync`.
    pub(crate) fn desync_go(c: Collective, rank: u32, _: &()) -> Result<(), BodyError> {
        let mut a = [0u8; 64];
        let mut b = [0u8; 128];
        let r = c.all_gather(
            addr(&mut a),
            addr(&mut b),
            if rank == 0 { 16 } else { 32 },
            DType::U8,
            0,
        );
        match r {
            Ok(()) => Err(Box::new(std::io::Error::other("ShouldHaveFailed"))),
            Err(e) if e == Error::Invalid || e == Error::Aborted => Ok(()),
            Err(e) => Err(Box::new(e)),
        }
    }

    /// Upstream: `host_test.zig:87  test "a desynchronised call is refused on every rank"`.
    #[test]
    fn a_desynchronised_call_is_refused_on_every_rank() {
        run(2, (), desync_go).expect("desync");
    }

    /// Upstream: `host_test.zig:91  pub const Aborts`.
    pub(crate) fn aborts_go(c: Collective, rank: u32, _: &()) -> Result<(), BodyError> {
        let mut a = [0u8; 16];
        let mut b = [0u8; 32];
        if rank == 1 {
            sock::sleep_ns(50 * 1_000_000);
            c.abort();
            return Ok(());
        }
        assert_eq!(
            c.all_gather(addr(&mut a), addr(&mut b), 16, DType::U8, 0),
            Err(Error::Aborted)
        );
        assert_eq!(c.check(), Err(Error::Aborted));
        assert_eq!(c.barrier(), Err(Error::Aborted));
        Ok(())
    }

    /// Upstream: `host_test.zig:107  test "abort frees a rank waiting in a collective"`.
    #[test]
    fn abort_frees_a_rank_waiting_in_a_collective() {
        run(2, (), aborts_go).expect("aborts");
    }

    /// Upstream: `host_test.zig:111  pub const VarGather`.
    pub(crate) fn var_gather_go(c: Collective, rank: u32, refuse: &u32) -> Result<(), BodyError> {
        let world = c.world() as usize;
        let stride = 200usize;
        let whole = refuse & (1u32 << rank) != 0;
        assert_eq!(!whole, c.var_fits(stride));
        assert_eq!(*refuse == 0, c.var_agreed()?);
        assert_eq!(*refuse == 0, c.var_agreed()?);
        let mut ins = [[0u8; 200]; MAX_RANKS];
        for r in 0..world {
            reference::fill(&mut ins[r], DType::U8, r as u32, 11);
        }
        let cases: [[i32; 3]; 4] = [[0, 17, 200], [200, 0, 3], [16, 16, 16], [199, 200, 1]];
        for t in [DType::U8, DType::F32] {
            for lens in cases {
                let mut out = [0xEEu8; 200 * MAX_RANKS];
                c.all_gather_v(
                    addr(&mut ins[rank as usize]),
                    addr(&mut out),
                    stride / t.size(),
                    lens.as_ptr() as DevicePtr,
                    t,
                    0,
                )?;
                for r in 0..world {
                    let len = lens[r] as usize;
                    assert_eq!(
                        &ins[r][..len],
                        &out[r * stride..r * stride + len]
                    );
                    let past = &out[r * stride + len..(r + 1) * stride];
                    if whole {
                        assert_eq!(&ins[r][len..], past);
                    } else {
                        assert!(past.iter().all(|&x| x == 0xEE));
                    }
                }
            }
        }
        c.barrier()?;
        Ok(())
    }

    /// Upstream: `host_test.zig:138  test "a variable-length all-gather moves each rank's length, and the ranks agree on device lengths once"`.
    #[test]
    fn variable_length_all_gather_moves_each_ranks_length() {
        for w in [2u32, 3] {
            run_with(w, Options::default(), 0u32, var_gather_go).expect("world");
            run_with(w, Options { var_refuse: 2 }, 2u32, var_gather_go).expect("refuse");
        }
    }

    /// Upstream: `host_test.zig:143  pub const VarDesync`.
    pub(crate) fn var_desync_go(c: Collective, rank: u32, _: &()) -> Result<(), BodyError> {
        let mut a = [0u8; 64];
        let mut b = [0u8; 128];
        let lens = [8i32, if rank == 0 { 8 } else { 16 }];
        let r = c.all_gather_v(
            addr(&mut a),
            addr(&mut b),
            64,
            lens.as_ptr() as DevicePtr,
            DType::U8,
            0,
        );
        match r {
            Ok(()) => Err(Box::new(std::io::Error::other("ShouldHaveFailed"))),
            Err(e) if e == Error::Invalid || e == Error::Aborted => Ok(()),
            Err(e) => Err(Box::new(e)),
        }
    }

    /// Upstream: `host_test.zig:155  test "lengths that differ between ranks are refused on every rank"`.
    #[test]
    fn lengths_that_differ_between_ranks_are_refused() {
        run(2, (), var_desync_go).expect("var desync");
    }

    /// Upstream: `host_test.zig:166  const Freed`.
    fn freed_go(c: Collective, _: u32, freed: &AtomicU32) -> Result<(), BodyError> {
        if c.barrier() == Err(Error::Aborted) {
            freed.fetch_add(1, Ordering::AcqRel);
        }
        Ok(())
    }

    #[derive(Debug)]
    struct PlantedThreadFailure;

    impl fmt::Display for PlantedThreadFailure {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("PlantedThreadFailure")
        }
    }

    impl std::error::Error for PlantedThreadFailure {}

    /// Upstream: `host_test.zig:178  test "a failed spawn aborts and joins the ranks already running before it returns"`.
    #[test]
    fn a_failed_spawn_aborts_and_joins_ranks_already_running() {
        for at in [0u32, 1, 3] {
            let freed = AtomicU32::new(0);
            let made = AtomicU32::new(0);
            let res = run_spawning(4, Options::default(), &freed, |c, r, f| freed_go(c, r, f), |_| {
                let m = made.fetch_add(1, Ordering::AcqRel);
                if m == at {
                    Err(Box::new(PlantedThreadFailure))
                } else {
                    Ok(())
                }
            });
            match res {
                Err(RunError::Spawn(e)) => {
                    assert!(e.downcast_ref::<PlantedThreadFailure>().is_some());
                }
                Err(other) => panic!("wrong error: {other:?}"),
                Ok(()) => panic!("spawn should have failed"),
            }
            assert_eq!(at, freed.load(Ordering::Acquire));
        }
    }
}
