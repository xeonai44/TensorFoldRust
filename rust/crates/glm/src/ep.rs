//! Expert parallel over two Macs (MCDMA): half the routed experts each, a
//! MoE call's (row, slot) outputs swapped, all combined on both.
//!
//! Port of `zig/src/families/glm/ep.zig` (439 lines) — **its call surface
//! only** (the trait the forward layers bind, every method's signature
//! cited from upstream). The MCDMA-backed `Ep` itself — the windowed send
//! and receive slots, the flag and posted words, the `glm_ep` launches,
//! the service thread, and the `fabric` interconnect it rides — ports with
//! the two-Mac fabric tranche (`docs/PORTING-PLAN.md` places `fabric/`,
//! `cluster/` and the GLM two-Ultra setup in Phase 3's hard corners, along
//! with `ep_control.zig` and `tp_settings.zig`). The single-Mac path is
//! identical either way: the context's `ep` is `None`, and every method
//! here is behind a `tp > 1` or `ep` branch upstream too.
//!
//! The constants below are upstream's own (ep.zig:12-34), ported now
//! because `PROMPT_ROWS` is part of the scratch's contract (moe.zig's
//! `byRows` gate names it) and the trait's methods cite the rest.

use crate::ep_control::{self, Control, Identity};
use tensorfold_core::moe_route::{Outputs, Ref};
use tensorfold_fabric::mcdma;
use tensorfold_fabric::rdma::Rdma as _;
use tensorfold_metal::{Buffer, CompileOptions, Device, Encoder, Gpu, Library, Pipeline};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

/// A prompt chunk's rows at most: by rows, each row's fp32 routed sum (16
/// KB) goes in one exchange (64 MB at 4,096).
///
/// Upstream: `ep.zig:21  PROMPT_ROWS`.
pub const PROMPT_ROWS: u32 = 4096;

// The window's layout (upstream ep.zig:14-34; the constants first, then
// the region offsets — the same on both Macs).

/// The routed output's hidden width (upstream ep.zig:14 D).
pub const D: usize = 4096;
/// The routed experts a row picks (upstream ep.zig:15 TOPK).
pub const TOPK: usize = 8;
/// A window's rows at most (upstream ep.zig:16 MAXR).
pub const MAXR: usize = 16;
/// A window's picks at most, `row * TOPK + slot` (upstream ep.zig:17 MAXP).
pub const MAXP: usize = MAXR * TOPK;
/// One pick's routed output, bf16 (upstream ep.zig:18 ENTRY).
pub const ENTRY: usize = D * 2;
const PAGE: usize = 16384;
/// One exchange's entries at most (upstream ep.zig:22 SLOT — the larger
/// of the picks' outputs and a prompt chunk's fp32 routed sums).
pub const SLOT: usize = if MAXP * ENTRY > PROMPT_ROWS as usize * D * 4 {
    MAXP * ENTRY
} else {
    PROMPT_ROWS as usize * D * 4
};

/// The peer's entries and ours by parity (a page before each send) —
/// upstream ep.zig:25-34's regions, then the flags and the GPU's words,
/// and the control protocol's region last.
const RECV: usize = 0;
const SEND: usize = RECV + 2 * SLOT;
const FLAGS: usize = SEND + 2 * (PAGE + SLOT);
/// u64: the last exchange whose peer entries have landed
const FLAG: usize = FLAGS;
const SYNC: usize = FLAGS + PAGE;
/// u32: the last exchange the GPU has packed (its low 32 bits)
const POSTED: usize = SYNC;
/// u32 by parity: each exchange's packed entries
const COUNT: usize = SYNC + 64;
/// u32: GPU waits that gave up (nonzero: the run is invalid)
const GAVE_UP: usize = SYNC + 128;
/// the control protocol's region (ep_control.rs)
const CONTROL: usize = SYNC + PAGE;
/// The pair's window bytes (upstream ep.zig:34 WINDOW).
pub const WINDOW: usize = CONTROL + crate::ep_control::BYTES;

/// The receive slot's offset for exchange `x` (upstream ep.zig:36 recvAt
/// — the entries by parity, no page between them).
fn recv_at(x: u64) -> usize {
    RECV + (x % 2) as usize * SLOT
}

/// The send slot's offset for exchange `x` (upstream ep.zig:40 sendAt —
/// a page of room before the entries, the library's head's place).
fn send_at(x: u64) -> usize {
    SEND + (x % 2) as usize * (PAGE + SLOT) + PAGE
}

/// Whether the GPU's posted word (an exchange's low 32 bits) has reached
/// exchange `x`, across the 32-bit wrap (upstream ep.zig:45 reached).
fn reached(posted: u32, x: u64) -> bool {
    (posted.wrapping_sub(x as u32) as i32) >= 0
}

// The lists one exchange keeps (i32): this Mac's unique experts with
// local ids and their members, the picks each Mac computes (upstream
// ep.zig:49-56).
const L_IDS: usize = 0;
const L_MEM: usize = L_IDS + MAXP * 4;
const L_COUNT: usize = L_MEM + MAXP * MAXR * 4;
const MINE: usize = L_COUNT + 256;
const THEIRS: usize = MINE + MAXP * 4;
const COUNTS: usize = THEIRS + MAXP * 4; // [mine, theirs]
const LISTS: usize = COUNTS + 256;

/// The expert-parallel exchange surface: the methods `forward.zig`,
/// `moe.zig` and `mtp.zig` call, each cited at its upstream line. The
/// MCDMA implementation rides the fabric tranche; a single Mac never
/// constructs it.
pub trait Ep {
    // The exchange counter and the window's flags mutate inside the MCDMA
    // implementation (upstream mutates through `*Ep`; a context copy shares
    // it, so the port's methods take the shared self and the implementation
    // keeps its own mutation interior).
    /// The gate/up and down kernels' unique-expert group for this Mac's
    /// experts (local ids).
    ///
    /// Upstream: `ep.zig:160  group`.
    fn group(&self) -> [Ref<'_>; 3];

    /// The next exchange (both Macs count every MoE call the same).
    ///
    /// Upstream: `ep.zig:165  begin`.
    fn begin(&self);

    /// The Python family's route's lists localized (the core route's
    /// selection makes them itself).
    ///
    /// Upstream: `ep.zig:170  localize`.
    fn localize(
        &self,
        e: &Encoder,
        pick: Ref<'_>,
        uids: Ref<'_>,
        umem: Ref<'_>,
        ucount: Ref<'_>,
        rows: u32,
    );

    /// Where the route's selection puts this exchange's lists and this
    /// Mac's count (core/moe_route.zig) — the port's `Outputs` is that
    /// nine-ref record.
    ///
    /// Upstream: `ep.zig:180  outputs`.
    fn outputs<'a>(&'a self, pick: Ref<'a>, wts: Ref<'a>) -> Outputs<'a>;

    /// After this Mac's routed outputs are in `ye` [rows * TOPK, D]: pack
    /// them and post; the host sends them.
    ///
    /// Upstream: `ep.zig:185  send`.
    fn send(&self, e: &Encoder, ye: Ref<'_>, rows: u32, pack: bool, post: bool);

    /// By rows: this Mac's routed sums (`yp` partials weighted by `wts`)
    /// into the send slot, then the post (a window or a prompt chunk).
    ///
    /// Upstream: `ep.zig:204  sendRows`.
    fn send_rows(&self, e: &Encoder, yp: Ref<'_>, wts: Ref<'_>, rows: u32);

    /// By rows: once the peer's sums land, each row's branch: both sums in
    /// rank order, rounded, plus the shared `ys`.
    ///
    /// Upstream: `ep.zig:225  receiveRows`.
    fn receive_rows(&self, e: &Encoder, ys: Ref<'_>, out: Ref<'_>, rows: u32);

    /// TP: this Mac's fp32 partials `part` [rows, 4096] and the peer's,
    /// added in rank order and rounded into `out`.
    ///
    /// Upstream: `ep.zig:240  reduce`.
    fn reduce(&self, e: &Encoder, part: Ref<'_>, out: Ref<'_>, rows: u32);

    /// TP: each row's pick from this Mac's vocabulary rows [lo, lo + n)
    /// (local picks in `picks`) and the peer's.
    ///
    /// Upstream: `ep.zig:264  argmax`.
    fn argmax(
        &self,
        e: &Encoder,
        logits: Ref<'_>,
        picks: Ref<'_>,
        n: u32,
        lo: u32,
        rows: u32,
    );

    /// Wait for the peer's outputs of this exchange and put them in their
    /// picks' rows of `ye`.
    ///
    /// Upstream: `ep.zig:288  receive`.
    fn receive(&self, e: &Encoder, ye: Ref<'_>, rows: u32);
}

#[cfg(test)]
mod window_tests {
    use super::*;

    #[test]
    #[allow(clippy::assertions_on_constants)] // the region arithmetic is constant; the runtime assert is upstream's test shape (ep.zig:423)
    fn the_windows_regions_tile_without_overlap_slots_by_parity_a_page_of_room_before_each_send() {
        // upstream ep.zig:423's test
        assert_eq!(WINDOW % tensorfold_fabric::mcdma::ALIGNMENT, 0);
        assert!(recv_at(1) + SLOT <= SEND && recv_at(2) == RECV);
        assert!(send_at(1) - PAGE >= send_at(2) + SLOT && send_at(2) == SEND + PAGE);
        assert!(send_at(1) + SLOT <= FLAGS && FLAG + 8 <= SYNC);
        assert!(GAVE_UP + 4 <= CONTROL && COUNT + 8 <= GAVE_UP && CONTROL % PAGE == 0);
        assert_eq!(D, 4096);
        assert!(COUNTS + 8 <= LISTS);
    }

    #[test]
    fn the_posted_word_reaches_an_exchange_across_the_32_bit_wrap() {
        // upstream ep.zig:433's test
        assert!(reached(5, 5) && reached(6, 5) && !reached(4, 5));
        let top: u64 = 0xffff_fffe;
        assert!(reached(0xffff_fffe, top) && !reached(0xffff_fffd, top));
        assert!(reached(0, top + 2) && reached(1, top + 2) && !reached(0xffff_ffff, top + 2)); // 2^32 posts as 0
        assert!(reached(3, (1 << 33) + 3) && !reached(2, (1 << 33) + 3));
    }
}

/// The pair's settings and its reader, re-exported where upstream does
/// (upstream ep.zig:9-10).
pub use tensorfold_flashnext::tp_settings::{read as read_settings, Settings};

/// The connection's refusals and the walks beneath them (upstream's
/// `error.EpTwoRanksOneLink` set, plus the MCDMA and Metal failures').
#[derive(Debug)]
pub enum InitError {
    /// the settings name more than two ranks or not exactly one link
    TwoRanksOneLink,
    /// the MCDMA endpoint refused or failed to connect
    Mcdma(mcdma::McdmaError),
    /// the Metal object refused (a source compile, a pipeline, a buffer)
    Metal(String),
    /// the control protocol refused the peer
    Control(crate::ep_control::ControlError),
}

impl std::fmt::Display for InitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InitError::TwoRanksOneLink => f.write_str("EpTwoRanksOneLink"),
            InitError::Mcdma(e) => write!(f, "{e:?}"),
            InitError::Metal(e) => write!(f, "{e}"),
            InitError::Control(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for InitError {}

impl From<mcdma::McdmaError> for InitError {
    fn from(e: mcdma::McdmaError) -> Self {
        InitError::Mcdma(e)
    }
}

impl From<crate::ep_control::ControlError> for InitError {
    fn from(e: crate::ep_control::ControlError) -> Self {
        InitError::Control(e)
    }
}

/// Expert parallel over two Macs (MCDMA) (upstream ep.zig:60 Ep — the
/// port's struct shares the trait `Ep`'s name, as upstream's one type is
/// both the surface and the implementation).
pub struct McdmaEp {
    rank: u32,
    peer: u32,
    /// this Mac's half of the routed experts
    own: [u32; 2],
    /// the MCDMA endpoint (upstream's `link: *fabric.mcdma.Endpoint` —
    /// the pointer shape kept: the Control and the service thread alias
    /// it through raw pointers, `deinit` frees it)
    link: *mut mcdma::Endpoint,
    /// the window's bytes (upstream's `win: []u8`; ptr and length, the
    /// mapping alive through the link)
    win: *mut [u8],
    /// the window's GPU view (upstream's `wbuf`)
    wbuf: Buffer,
    /// the exchange lists (upstream's `lists`)
    lists: Buffer,
    localize_pipe: Pipeline,
    pack_pipe: Pipeline,
    post_pipe: Pipeline,
    unpack_pipe: Pipeline,
    rcombine_pipe: Pipeline,
    rfinal_pipe: Pipeline,
    rsend_pipe: Pipeline,
    rsum_pipe: Pipeline,
    amax_send_pipe: Pipeline,
    amax_merge_pipe: Pipeline,
    /// exchanges encoded so far, the same count on both Macs (the GPU
    /// sees the low 32 bits) — the trait's `&self` methods read it
    /// through the cell (upstream mutates through `*Ep`)
    x: Cell<u64>,
    /// identities, requests and stop decisions (upstream constructs it
    /// `undefined` then inits once the struct is on the heap — the
    /// port's Option is the same two-phase shape; it is set exactly
    /// once here and read through `deinit`)
    ctl: Option<Control>,
    thread: Option<std::thread::JoinHandle<()>>,
    stop: AtomicBool,
    /// the link's failure bit: every wait ends (the Control holds a
    /// pointer into this field)
    failed: AtomicBool,
    /// GLM_EP_TRACE: log every exchange the host sends
    trace: bool,
    /// GLM_EP_DELAY_US: hold every prompt-chunk send (over 1 MiB) this long
    delay_ns: u64,
    /// exchanges the host has sent (the service thread's counters)
    sent: u64,
    /// their time from the GPU's post to the send returning
    held_ticks: u64,
    /// prompt-chunk exchanges (over 1 MiB) sent, and their time likewise
    big_sent: u64,
    big_held_ticks: u64,
    /// when the peer's entries land against our post, and how the picks split
    st: Stats,
}

/// The service thread's body (upstream spawns it over `t: *Ep`; the
/// wrapper carries the pointer whole).
struct Service(*mut McdmaEp);
// Safety: the thread runs beside the owning Ep for its whole life; it
// touches only the fields upstream's service thread does (the counters,
// the window's words, the link's write), the walks' command buffers wait
// on this thread's sends.
unsafe impl Send for Service {}

impl Service {
    /// The thread's walk (the whole wrapper moves in — the port's
    /// disjoint capture would otherwise take the raw pointer field out
    /// of the Send contract, as the toy_cluster Follower's note cites).
    unsafe fn run(self) {
        let Service(ptr) = self;
        // SAFETY: the caller's Send contract keeps the owning Ep alive.
        unsafe { service(ptr) }
    }
}

/// The host's view of each exchange: when the GPU posted it and when the
/// peer's entries landed (64 in flight) (upstream ep.zig:370 Stats).
struct Stats {
    post_t: [u64; 64],
    flag_t: [u64; 64],
    flag_seen: u64,
    done: u64,
    late: u64,
    late_ticks: u64,
    early: u64,
    mine: u64,
    theirs: u64,
    imbalance: u64,
    /// a prompt chunk's exchange (over 1 MiB)
    big: [bool; 64],
    big_n: u64,
    /// their landing after our post (0 when the peer's came first)
    big_ticks: u64,
}

impl Default for Stats {
    fn default() -> Stats {
        Stats {
            post_t: [0; 64],
            flag_t: [0; 64],
            flag_seen: 0,
            done: 0,
            late: 0,
            late_ticks: 0,
            early: 0,
            mine: 0,
            theirs: 0,
            imbalance: 0,
            big: [false; 64],
            big_n: 0,
            big_ticks: 0,
        }
    }
}

const GLM_EP_SOURCE: &str = include_str!("../../../kernels/metal/glm_ep.metal");

impl McdmaEp {
    /// Connect to the peer in `s`, refuse it unless it runs the same
    /// model with the other half of the experts (`me`) (upstream
    /// ep.zig:93 init).
    pub fn init(
        device: &Device,
        s: &Settings,
        me: Identity,
    ) -> Result<Box<McdmaEp>, InitError> {
        if s.rank > 1 || s.links.len() != 1 {
            return Err(InitError::TwoRanksOneLink);
        }
        let link = mcdma::Link {
            peer: s.links[0].peer,
            device: s.links[0].device.clone(),
            via: s.links[0].via.clone(),
            port: s.links[0].port,
            peer_port: s.links[0].peer_port,
            name: s.links[0].name.clone(),
            gid: s.links[0].gid,
            ports: s.links[0].ports.clone(),
            peer_ports: s.links[0].peer_ports.clone(),
            mtu: 4096,
            kind: None,
        };
        let endpoint = mcdma::Endpoint::create(
            &s.library,
            mcdma::Config {
                rank: s.rank,
                ranks: 2,
                window_bytes: WINDOW,
                staging_bytes: 4 << 20,
                links: vec![link],
                timeout_ns: 60 * 1_000_000_000,
                connect_timeout_ns: 300 * 1_000_000_000,
            },
        )?;
        // the endpoint heap-owned: the Control and the service thread
        // alias it through raw pointers (upstream's *Endpoint)
        let mut link = Box::new(endpoint);
        // zeroed before the link connected: a fast peer's first words may
        // be here already
        let (win_ptr, win_len): (*mut u8, usize) = {
            let w = (*link).window();
            (w.as_ptr() as *mut u8, w.len())
        };
        // upstream's `shared | untracked` (the device.rs:98 helper)
        let opts = Gpu::shared_untracked();
        let wbuf = device
            .buffer_no_copy(win_ptr, win_len, opts)
            .map_err(|e| InitError::Metal(e.to_string()))?;
        let lists = device.buffer_with_options(LISTS, opts);
        let lib_m = Library::from_source(device, GLM_EP_SOURCE, CompileOptions::mlx())
            .map_err(InitError::Metal)?;
        // upstream ep.zig:112-118 — ten pipelines from the one library
        const PIPE_NAMES: [&str; 10] = [
            "ep_localize",
            "ep_pack",
            "ep_post",
            "ep_unpack",
            "ep_rcombine",
            "ep_rfinal",
            "ep_rsend",
            "ep_rsum",
            "ep_amax_send",
            "ep_amax_merge",
        ];
        let mut pipes: [Option<Pipeline>; 10] = std::array::from_fn(|_| None);
        for (i, name) in PIPE_NAMES.iter().enumerate() {
            pipes[i] =
                Some(lib_m.pipeline(device, name, false).map_err(InitError::Metal)?);
        }
        let [localize_pipe, pack_pipe, post_pipe, unpack_pipe, rcombine_pipe, rfinal_pipe, rsend_pipe, rsum_pipe, amax_send_pipe, amax_merge_pipe] =
            pipes.map(|p| p.unwrap());
        let mut t = Box::new(McdmaEp {
            rank: s.rank,
            peer: 1 - s.rank,
            own: [me.own_lo(), me.own_hi()],
            link: &mut *link as *mut mcdma::Endpoint,
            win: std::ptr::slice_from_raw_parts_mut(win_ptr, win_len),
            wbuf,
            lists,
            localize_pipe,
            pack_pipe,
            post_pipe,
            unpack_pipe,
            rcombine_pipe,
            rfinal_pipe,
            rsend_pipe,
            rsum_pipe,
            amax_send_pipe,
            amax_merge_pipe,
            x: Cell::new(0),
            ctl: None,
            thread: None,
            stop: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            trace: std::env::var_os("GLM_EP_TRACE").is_some(),
            delay_ns: 1000
                * std::env::var("GLM_EP_DELAY_US")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0),
            sent: 0,
            held_ticks: 0,
            big_sent: 0,
            big_held_ticks: 0,
            st: Stats::default(),
        });
        // the Control rides this Mac's endpoint and the failed bit above
        // (upstream ep.zig:120 — the undefined-then-init two-phase)
        let rd: *mut dyn tensorfold_fabric::rdma::Rdma = &mut *link;
        let failed: *const AtomicBool = &t.failed;
        t.ctl = Some(Control::init(rd, CONTROL, failed));
        // both Macs up, running the same thing, before the first exchange
        t.ctl.as_mut().unwrap().hello(me)?;
        let svc = Service(&mut *t);
        t.thread = Some(std::thread::spawn(move || unsafe { svc.run() }));
        eprintln!(
            "expert parallel: rank {} of 2 holds experts {}-{}, connected",
            t.rank,
            me.own_lo(),
            me.own_hi() - 1
        );
        std::mem::forget(link); // the Ep's deinit frees the endpoint
        Ok(t)
    }
}

impl McdmaEp {
    /// Say goodbye (rank 0), stop the sending thread and close the link
    /// (no GPU work may still use the window) (upstream ep.zig:131
    /// deinit). The Metal pieces ride their drops, where upstream calls
    /// the deinit calls — the port's metal handles are refcounted.
    pub fn deinit(&mut self) {
        self.ctl.as_mut().unwrap().bye();
        unsafe { (*self.link).flush().unwrap_or(()) };
        self.stop.store(true, Ordering::Release);
        if let Some(th) = self.thread.take() {
            th.join().unwrap();
        }
        if self.sent > 0 {
            let n = self.sent as f64;
            let late = self.st.late.max(1) as f64;
            if self.st.big_n > 0 {
                eprintln!(
                    "expert parallel rank {}: {} prompt-chunk exchanges, {:.0} us a send, the peer's sums landed {:.0} us after our post on average",
                    self.rank,
                    self.st.big_n,
                    self.big_held_ticks as f64 / self.big_sent.max(1) as f64 / 24.0,
                    self.st.big_ticks as f64 / self.st.big_n as f64 / 24.0
                );
            }
            eprintln!(
                "expert parallel rank {}: {} exchanges, {:.1} us a send; the peer's entries landed {:.1} us after our post on average ({} times, {} before it); entries a exchange: ours {:.2}, theirs {:.2}, |difference| {:.2}; {} GPU waits gave up",
                self.rank,
                self.sent,
                self.held_ticks as f64 / n / 24.0,
                self.st.late_ticks as f64 / late / 24.0,
                self.st.late,
                self.st.early,
                self.st.mine as f64 / n,
                self.st.theirs as f64 / n,
                self.st.imbalance as f64 / n,
                self.gave_up()
            );
        }
        self.ctl = None;
        // SAFETY: the last holder — the walks' command buffers stopped
        // before this call (the deinit contract), and the service thread
        // joined above.
        unsafe { Box::from_raw(self.link).deinit() };
        self.link = std::ptr::null_mut();
    }

    /// GPU waits that gave up (a peer that never answered); nonzero means
    /// the replies since are invalid (upstream ep.zig:151 gaveUp).
    pub fn gave_up(&self) -> u32 {
        self.word32(GAVE_UP).load(Ordering::Acquire)
    }

    /// This Mac's rank in the pair (upstream's `ep.rank` reads).
    pub fn rank(&self) -> u32 {
        self.rank
    }

    /// The link's failure bit (upstream's `ep.failed.load` reads).
    pub fn failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    /// A failed command buffer marks the pair's exchanges out of step
    /// with the peer's (upstream engine.zig:326's store through the
    /// pointer).
    pub fn set_failed(&self) {
        self.failed.store(true, Ordering::Release);
    }

    /// Rank 1's follower ends its wait for rank 0's next command
    /// (upstream engine.zig:286's stop store).
    pub fn stop_follow(&self) {
        self.stop.store(true, Ordering::Release);
    }

    /// This Mac's stop decision at a step (upstream's `ep.ctl.agree`).
    pub fn agree(&mut self, quit: bool) -> crate::ep_control::Result<bool> {
        self.ctl.as_mut().unwrap().agree(quit)
    }

    /// This Mac's u32 at `off` in the window (upstream ep.zig:300
    /// word32). SAFETY: the window's pages are the link's registered
    /// memory, alive through the Ep; every offset is 4-aligned.
    fn word32(&self, off: usize) -> &AtomicU32 {
        unsafe {
            let w: &mut [u8] = &mut *self.win;
            &*(w.as_ptr().add(off) as *const AtomicU32)
        }
    }

    fn word64(&self, off: usize) -> &AtomicU64 {
        unsafe {
            let w: &mut [u8] = &mut *self.win;
            &*(w.as_ptr().add(off) as *const AtomicU64)
        }
    }

    /// The send slot guard's operands (ep_slot_free) from buffer index
    /// `first`: the flag, this exchange, the give-up count (upstream
    /// ep.zig:218 slotGuard).
    fn slot_guard(&self, e: &Encoder, first: usize) {
        e.set_buffer(&self.wbuf, FLAG, first);
        e.set_value(&(self.x.get() as u32), first + 1);
        e.set_buffer(&self.wbuf, GAVE_UP, first + 2);
    }

    /// The host's failures land the flag so the GPU's wait returns and
    /// the run's invalidity surfaces (upstream ep.zig:417 fail).
    fn fail(&mut self, x: u64, err: &str) {
        eprintln!("expert parallel rank {}: exchange {} failed: {}", self.rank, x, err);
        self.failed.store(true, Ordering::Release);
    }

    /// The flag the GPU waits on, set here as if the peer's message had
    /// landed (its bytes stale) (upstream ep.zig:364 land).
    fn land(&mut self, x: u64) {
        let flag = self.word64(FLAG);
        if flag.load(Ordering::Acquire) < x {
            flag.store(x, Ordering::Release);
        }
    }
}

/// Each posted exchange's entries to the peer, then its flag; 10 s
/// without an answer fails the link and lands every flag (upstream
/// ep.zig:309 service).
///
/// Safety: `t` is the owning Ep's pointer, alive until its deinit joins
/// this thread; only the service-owned counters, the window's words and
/// the link's writes are touched, like upstream.
unsafe fn service(t: *mut McdmaEp) {
    let t = unsafe { &mut *t };
    // SAFETY: the window words are this link's, live until deinit joins.
    let posted = unsafe { &*(t.word32(POSTED) as *const AtomicU32) };
    // SAFETY: as above, the flag word.
    let flag = unsafe { &*(t.word64(FLAG) as *const AtomicU64) };
    let mut x: u64 = 1;
    // an exchange sent whose peer entries have not landed yet
    let mut waiting = false;
    let mut want: u64 = 0;
    let mut want_at: u64 = 0;
    loop {
        let mut spins: usize = 0;
        while !reached(posted.load(Ordering::Acquire), x) {
            t.st.watch(flag.load(Ordering::Acquire), x - 1);
            if t.stop.load(Ordering::Acquire) {
                return;
            }
            if waiting && flag.load(Ordering::Acquire) >= want {
                waiting = false;
            }
            if waiting
                && !t.failed.load(Ordering::Acquire)
                && ep_control::ticks().saturating_sub(want_at) > 240_000_000
            {
                t.fail(want, "PeerSilent");
                t.land(want);
                waiting = false;
            }
            spins += 1;
            if spins > 1_000_000 {
                // idle: back off
                std::thread::sleep(Duration::from_nanos(20_000));
            } else {
                std::hint::spin_loop();
            }
        }
        let seen = ep_control::ticks();
        let n = t.word32(COUNT + 4 * (x % 2) as usize).load(Ordering::Acquire);
        // the picks the peer computes for this Mac (the lists' second
        // count; a shared-storage host read, like upstream's
        // `lists.contents() + COUNTS`)
        let theirs: u32 = {
            let bytes = t.lists.host_bytes(COUNTS, 256);
            i32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes")) as u32
        };
        t.st.posted(x, seen, n, theirs);
        t.st.watch(flag.load(Ordering::Acquire), x);
        if t.trace {
            eprintln!("EP rank{} exchange {}: {} entries", t.rank, x, n);
        }
        if t.delay_ns > 0 && n as usize * ENTRY > 1 << 20 {
            std::thread::sleep(Duration::from_nanos(t.delay_ns));
        }
        if t.failed.load(Ordering::Acquire) || n as usize * ENTRY > SLOT {
            if n as usize * ENTRY > SLOT {
                t.fail(x, "BadCount");
            }
            t.land(x);
        } else {
            // SAFETY: the link outlives the service thread.
            let link = unsafe { &mut *t.link };
            if let Err(err) = link.write_signal_from(
                t.peer,
                send_at(x),
                recv_at(x),
                n as usize * ENTRY,
                FLAG,
                x,
            ) {
                t.fail(x, &err.to_string());
                t.land(x);
            }
        }
        want = x;
        want_at = ep_control::ticks();
        waiting = true;
        t.sent += 1;
        t.held_ticks += want_at - seen;
        if n as usize * ENTRY > 1 << 20 {
            t.big_sent += 1;
            t.big_held_ticks += want_at - seen;
        }
        x += 1;
    }
}

impl Stats {
    fn posted(&mut self, x: u64, at: u64, mine: u32, theirs: u32) {
        self.post_t[(x % 64) as usize] = at;
        self.big[(x % 64) as usize] = mine as usize * ENTRY > 1 << 20;
        self.mine += mine as u64;
        self.theirs += theirs as u64;
        self.imbalance += if mine > theirs {
            (mine - theirs) as u64
        } else {
            (theirs - mine) as u64
        };
    }

    /// The flag's new value seen now; every exchange up to `upto` whose
    /// post and landing are both known is counted (upstream ep.zig:394
    /// watch).
    fn watch(&mut self, flag: u64, upto: u64) {
        if flag > self.flag_seen {
            let now = ep_control::ticks();
            let mut v = self.flag_seen + 1;
            while v <= flag {
                self.flag_t[(v % 64) as usize] = now;
                v += 1;
            }
            self.flag_seen = flag;
        }
        while self.done < upto.min(self.flag_seen) {
            self.done += 1;
            let p = self.post_t[(self.done % 64) as usize];
            let f = self.flag_t[(self.done % 64) as usize];
            if f >= p {
                self.late += 1;
                self.late_ticks += f - p;
            } else {
                self.early += 1;
            }
            if self.big[(self.done % 64) as usize] {
                self.big_n += 1;
                self.big_ticks += f.saturating_sub(p);
            }
        }
    }
}

impl Ep for McdmaEp {
    /// The gate/up and down kernels' unique-expert group for this Mac's
    /// experts (local ids) (upstream ep.zig:160 group over ep.zig:155
    /// list).
    fn group(&self) -> [Ref<'_>; 3] {
        [
            Ref { buf: &self.lists, off: L_IDS },
            Ref { buf: &self.lists, off: L_MEM },
            Ref { buf: &self.lists, off: L_COUNT },
        ]
    }

    /// The next exchange (both Macs count every MoE call the same)
    /// (upstream ep.zig:165 begin).
    fn begin(&self) {
        self.x.set(self.x.get() + 1);
    }

    /// The Python family's route's lists localized (upstream ep.zig:170
    /// localize — the MAXP threads write the window's count word too).
    fn localize(
        &self,
        e: &Encoder,
        pick: Ref<'_>,
        uids: Ref<'_>,
        umem: Ref<'_>,
        ucount: Ref<'_>,
        rows: u32,
    ) {
        e.set_pipeline(&self.localize_pipe);
        for (i, r) in [pick, uids, umem, ucount].iter().enumerate() {
            e.set_buffer(r.buf, r.off, i);
        }
        e.set_value(
            &[rows as i32, self.own[0] as i32, self.own[1] as i32, 0],
            4,
        );
        for (i, off) in [L_IDS, L_MEM, L_COUNT, MINE, THEIRS, COUNTS]
            .iter()
            .enumerate()
        {
            e.set_buffer(&self.lists, *off, i + 5);
        }
        e.set_buffer(
            &self.wbuf,
            COUNT + 4 * (self.x.get() % 2) as usize,
            11,
        );
        e.dispatch((MAXP as u64, 1, 1), (MAXP as u64, 1, 1));
    }

    /// Where the route's selection puts this exchange's lists and this
    /// Mac's count (upstream ep.zig:180 outputs).
    fn outputs<'a>(&'a self, pick: Ref<'a>, wts: Ref<'a>) -> Outputs<'a> {
        Outputs {
            pick,
            wts,
            ids: Ref { buf: &self.lists, off: L_IDS },
            members: Ref { buf: &self.lists, off: L_MEM },
            count: Ref { buf: &self.lists, off: L_COUNT },
            mine: Ref { buf: &self.lists, off: MINE },
            theirs: Ref { buf: &self.lists, off: THEIRS },
            counts: Ref { buf: &self.lists, off: COUNTS },
            word: Ref {
                buf: &self.wbuf,
                off: COUNT + 4 * (self.x.get() % 2) as usize,
            },
        }
    }

    /// After this Mac's routed outputs are in `ye` [rows * TOPK, D]: pack
    /// them and post; the host sends them (upstream ep.zig:185 send).
    fn send(&self, e: &Encoder, ye: Ref<'_>, rows: u32, pack: bool, post: bool) {
        if pack {
            e.set_pipeline(&self.pack_pipe);
            e.set_buffer(ye.buf, ye.off, 0);
            e.set_buffer(&self.lists, MINE, 1);
            e.set_buffer(&self.lists, COUNTS, 2);
            e.set_buffer(&self.wbuf, send_at(self.x.get()), 3);
            self.slot_guard(e, 4);
            e.dispatch_groups((1, (rows * TOPK as u32) as u64, 1), (256, 1, 1));
        }
        if !post {
            return;
        }
        e.set_pipeline(&self.post_pipe);
        e.set_buffer(&self.wbuf, POSTED, 0);
        e.set_value(&(self.x.get() as u32), 1);
        // after a give-up nothing more is sent: the run is already invalid
        e.set_buffer(&self.wbuf, GAVE_UP, 2);
        e.dispatch((1, 1, 1), (1, 1, 1));
    }

    /// By rows: this Mac's routed sums (`yp` partials weighted by `wts`)
    /// into the send slot, then the post (upstream ep.zig:204 sendRows).
    fn send_rows(&self, e: &Encoder, yp: Ref<'_>, wts: Ref<'_>, rows: u32) {
        debug_assert!(rows <= PROMPT_ROWS);
        e.set_pipeline(&self.rcombine_pipe);
        e.set_buffer(yp.buf, yp.off, 0);
        e.set_buffer(wts.buf, wts.off, 1);
        e.set_value(&(rows as i32), 2);
        e.set_buffer(&self.wbuf, send_at(self.x.get()), 3);
        e.set_buffer(&self.wbuf, COUNT + 4 * (self.x.get() % 2) as usize, 4);
        self.slot_guard(e, 5);
        e.dispatch(((rows * 4096) as u64, 1, 1), (256, 1, 1));
        self.send(e, yp, rows, false, true);
    }

    /// By rows: once the peer's sums land, each row's branch: both sums
    /// in rank order, rounded, plus the shared `ys` (upstream ep.zig:225
    /// receiveRows).
    fn receive_rows(&self, e: &Encoder, ys: Ref<'_>, out: Ref<'_>, rows: u32) {
        e.set_pipeline(&self.rfinal_pipe);
        e.set_buffer(&self.wbuf, FLAG, 0);
        e.set_value(&(self.x.get() as u32), 1);
        e.set_buffer(&self.wbuf, GAVE_UP, 2);
        e.set_buffer(&self.wbuf, send_at(self.x.get()), 3);
        e.set_buffer(&self.wbuf, recv_at(self.x.get()), 4);
        e.set_value(&self.rank, 5);
        e.set_buffer(ys.buf, ys.off, 6);
        e.set_buffer(out.buf, out.off, 7);
        e.set_value(&(rows as i32), 8);
        e.dispatch_groups(((rows * 16) as u64, 1, 1), (256, 1, 1));
    }

    /// TP: this Mac's fp32 partials `part` [rows, 4096] and the peer's,
    /// added in rank order and rounded into `out` (upstream ep.zig:240
    /// reduce).
    fn reduce(&self, e: &Encoder, part: Ref<'_>, out: Ref<'_>, rows: u32) {
        debug_assert!(rows <= PROMPT_ROWS);
        self.begin();
        e.set_pipeline(&self.rsend_pipe);
        e.set_buffer(part.buf, part.off, 0);
        e.set_value(&(rows as i32), 1);
        e.set_buffer(&self.wbuf, send_at(self.x.get()), 2);
        e.set_buffer(&self.wbuf, COUNT + 4 * (self.x.get() % 2) as usize, 3);
        self.slot_guard(e, 4);
        e.dispatch(((rows * 4096) as u64, 1, 1), (256, 1, 1));
        self.send(e, part, rows, false, true);
        e.set_pipeline(&self.rsum_pipe);
        e.set_buffer(&self.wbuf, FLAG, 0);
        e.set_value(&(self.x.get() as u32), 1);
        e.set_buffer(&self.wbuf, GAVE_UP, 2);
        e.set_buffer(&self.wbuf, send_at(self.x.get()), 3);
        e.set_buffer(&self.wbuf, recv_at(self.x.get()), 4);
        e.set_value(&self.rank, 5);
        e.set_buffer(out.buf, out.off, 6);
        e.set_value(&(rows as i32), 7);
        e.dispatch_groups(((rows * 16) as u64, 1, 1), (256, 1, 1));
    }

    /// TP: each row's pick from this Mac's vocabulary rows [lo, lo + n)
    /// (local picks in `picks`) and the peer's (upstream ep.zig:264
    /// argmax).
    fn argmax(&self, e: &Encoder, logits: Ref<'_>, picks: Ref<'_>, n: u32, lo: u32, rows: u32) {
        debug_assert!(rows <= 64);
        self.begin();
        e.set_pipeline(&self.amax_send_pipe);
        e.set_buffer(logits.buf, logits.off, 0);
        e.set_buffer(picks.buf, picks.off, 1);
        e.set_value(&[rows, n, lo, 0], 2);
        e.set_buffer(&self.wbuf, send_at(self.x.get()), 3);
        e.set_buffer(&self.wbuf, COUNT + 4 * (self.x.get() % 2) as usize, 4);
        self.slot_guard(e, 5);
        e.dispatch((64, 1, 1), (64, 1, 1));
        self.send(e, picks, rows, false, true);
        e.set_pipeline(&self.amax_merge_pipe);
        e.set_buffer(&self.wbuf, FLAG, 0);
        e.set_value(&(self.x.get() as u32), 1);
        e.set_buffer(&self.wbuf, GAVE_UP, 2);
        e.set_buffer(&self.wbuf, send_at(self.x.get()), 3);
        e.set_buffer(&self.wbuf, recv_at(self.x.get()), 4);
        e.set_value(&rows, 5);
        e.set_buffer(picks.buf, picks.off, 6);
        e.dispatch((64, 1, 1), (64, 1, 1));
    }

    /// Wait for the peer's outputs of this exchange and put them in
    /// their picks' rows of `ye` (upstream ep.zig:288 receive).
    fn receive(&self, e: &Encoder, ye: Ref<'_>, rows: u32) {
        e.set_pipeline(&self.unpack_pipe);
        e.set_buffer(&self.wbuf, FLAG, 0);
        e.set_value(&(self.x.get() as u32), 1);
        e.set_buffer(&self.wbuf, GAVE_UP, 2);
        e.set_buffer(&self.wbuf, recv_at(self.x.get()), 3);
        e.set_buffer(&self.lists, THEIRS, 4);
        e.set_buffer(&self.lists, COUNTS, 5);
        e.set_buffer(ye.buf, ye.off, 6);
        e.dispatch_groups((1, (rows * TOPK as u32) as u64, 1), (256, 1, 1));
    }
}
