//! Two Macs' tensor-parallel exchanges in a command buffer over MCDMA, and
//! rank 0's commands to rank 1.
//!
//! Port of `zig/src/core/pair.zig` (422 lines) over the ported
//! `pair_rows_layout` (`Layout`, `Window`, `Ref`), the fabric's MCDMA
//! endpoint, `benchmark_group::metal`'s inventory handshake, the byte-
//! identical `pair.metal`, the settings reader/`tp_settings` validations in
//! `pair_rows`, and `peer_failure`'s quarantine/health walks. The
//! thread-local QoS raise is the ported `pair_rows::raise`. The allocator
//! and `std.Io` arguments collapse to owned values and `fs::read`; the
//! endpoint, window view and GPU handles are `Arc`/`Mutex`/safe wrappers.
//! macOS-gated.

#![cfg(target_os = "macos")]

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use tensorfold_core::benchmark_group::{self, MetalDevice, MetalError, MetalLink};
use tensorfold_core::pair_rows_layout::{
    BEAT, CMD_ACK, CMD_FLAG, FAILED, FLAG, HELLO, JOBS, READY, Layout, Window, pages,
};
pub use tensorfold_core::pair_rows_layout::COMMAND_WORDS;
use tensorfold_fabric::mcdma::{self, McdmaError};
use tensorfold_fabric::rdma::{Rdma, RdmaError};
use tensorfold_fabric::words;
use tensorfold_metal::{Buffer, CompileOptions, Device, Encoder, Gpu, Library, Pipeline};

use crate::pair_rows::read_settings;
pub use crate::pair_rows::Settings;
use crate::peer_failure::{
    self, FailureError, FailureState, Health, HealthSource, Probe,
};

pub use tensorfold_core::exlr8_projection::Ref;

/// The byte-identical kernel (upstream `kernel_sources.core_pair`).
pub const SOURCE: &str = include_str!("../../../kernels/metal/core/pair.metal");

/// Mach's clock: 24 MHz, so a millisecond is 24,000 ticks.
///
/// Upstream: `pair.zig:56  ticks_per_ms`.
const TICKS_PER_MS: u64 = 24_000;
/// How often each Mac's sending thread beats; a beat is one 8-byte signal.
///
/// Upstream: `pair.zig:58  beat_ms`.
const BEAT_MS: u64 = 1_000;
/// A peer that beat once and then stays silent this long is gone or wedged:
/// 60 missed beats, never a slow load.
///
/// Upstream: `pair.zig:60  peer_silent_ms`.
pub const PEER_SILENT_MS: u64 = 60_000;
/// Rank 0's wait for rank 1 to take the last command: the bound `send` has
/// always had.
///
/// Upstream: `pair.zig:62  cmd_ack_ms`.
const CMD_ACK_MS: u64 = 60_000;
/// The short handoffs' spin count (`tp_poll.zig:4  spin_polls`).
///
/// Upstream: `pair.zig:291  tp_poll.spin_polls`.
const SPIN_POLLS: usize = 4096;
/// Nanoseconds in a millisecond (`std.time.ns_per_ms`).
const NS_PER_MS: u64 = 1_000_000;

/// The long shared-window offset: the inventory wire sits 4096 bytes into
/// the flags page, its hello word at `HELLO`.
const INVENTORY_OFFSET: usize = 4096;

/// This thread at the user-interactive QoS once: busy CPUs must not delay
/// the pair's sends and commands.
///
/// Upstream: `pair.zig:67  raise`.
pub fn raise() {
    crate::pair_rows::raise();
}

/// Why a pair refused to open or failed a wait (upstream's error names and
/// the fabric/Metal/io failures beneath them).
#[derive(Debug)]
pub enum Error {
    BadTpSettings,
    SettingsTooLarge,
    PairTwoRanksOneLink,
    FollowsPeer,
    CommandTooLong,
    CommandOutOfStep,
    PairStopped,
    PairLinkFailed,
    PairPeerSilent,
    PairPeerDown,
    ClockUnavailable,
    ServiceThread,
    Io(std::io::Error),
    Mcdma(McdmaError),
    Rdma(RdmaError),
    Metal(String),
    Window(&'static str),
    Benchmark(MetalError<RdmaError>),
}

fn rdma_name(e: RdmaError) -> &'static str {
    match e {
        RdmaError::OutOfBounds => "OutOfBounds",
        RdmaError::AccessDenied => "AccessDenied",
        RdmaError::Unaligned => "Unaligned",
        RdmaError::PeerDown => "PeerDown",
        RdmaError::NoSuchRank => "NoSuchRank",
        RdmaError::Timeout => "Timeout",
        RdmaError::ClockUnavailable => "ClockUnavailable",
    }
}

fn mcdma_name(e: McdmaError) -> &'static str {
    match e {
        McdmaError::InvalidConfig => "InvalidConfig",
        McdmaError::LibraryUnavailable => "LibraryUnavailable",
        McdmaError::MissingSymbol => "MissingSymbol",
        McdmaError::WrongAbi => "WrongAbi",
        McdmaError::InvalidPath => "InvalidPath",
        McdmaError::OpenFailed => "OpenFailed",
        McdmaError::ConnectFailed => "ConnectFailed",
        McdmaError::UnsupportedLink => "UnsupportedLink",
        McdmaError::WindowMismatch => "WindowMismatch",
        McdmaError::ThreadFailed => "ThreadFailed",
        McdmaError::NeedNLinkLibrary => "NeedNLinkLibrary",
        McdmaError::NeedGidIndex => "NeedGidIndex",
    }
}

impl FailureError for Error {
    const FAILURE_DEFAULT: Error = Error::PairLinkFailed;
    const SILENT_ERROR: Error = Error::PairPeerSilent;
    const DOWN_ERROR: Error = Error::PairPeerDown;

    fn code(&self) -> u32 {
        match self {
            Error::PairLinkFailed => 1,
            Error::PairPeerSilent => 2,
            Error::PairPeerDown => 3,
            Error::ClockUnavailable => 4,
            Error::PairStopped => 5,
            Error::FollowsPeer => 6,
            Error::CommandTooLong => 7,
            Error::CommandOutOfStep => 8,
            Error::BadTpSettings => 9,
            Error::SettingsTooLarge => 10,
            Error::PairTwoRanksOneLink => 11,
            Error::ServiceThread => 12,
            Error::Io(_) => 13,
            Error::Mcdma(e) => match e {
                McdmaError::InvalidConfig => 20,
                McdmaError::LibraryUnavailable => 21,
                McdmaError::MissingSymbol => 22,
                McdmaError::WrongAbi => 23,
                McdmaError::InvalidPath => 24,
                McdmaError::OpenFailed => 25,
                McdmaError::ConnectFailed => 26,
                McdmaError::UnsupportedLink => 27,
                McdmaError::WindowMismatch => 28,
                McdmaError::ThreadFailed => 29,
                McdmaError::NeedNLinkLibrary => 30,
                McdmaError::NeedGidIndex => 31,
            },
            Error::Rdma(e) => match e {
                RdmaError::OutOfBounds => 40,
                RdmaError::AccessDenied => 41,
                RdmaError::Unaligned => 42,
                RdmaError::PeerDown => 43,
                RdmaError::NoSuchRank => 44,
                RdmaError::Timeout => 45,
                RdmaError::ClockUnavailable => 46,
            },
            Error::Metal(_) => 50,
            Error::Window(_) => 51,
            Error::Benchmark(_) => 52,
        }
    }

    fn from_code(code: u32) -> Error {
        match code {
            1 => Error::PairLinkFailed,
            2 => Error::PairPeerSilent,
            3 => Error::PairPeerDown,
            4 => Error::ClockUnavailable,
            5 => Error::PairStopped,
            6 => Error::FollowsPeer,
            7 => Error::CommandTooLong,
            8 => Error::CommandOutOfStep,
            9 => Error::BadTpSettings,
            10 => Error::SettingsTooLarge,
            11 => Error::PairTwoRanksOneLink,
            12 => Error::ServiceThread,
            20 => Error::Mcdma(McdmaError::InvalidConfig),
            21 => Error::Mcdma(McdmaError::LibraryUnavailable),
            22 => Error::Mcdma(McdmaError::MissingSymbol),
            23 => Error::Mcdma(McdmaError::WrongAbi),
            24 => Error::Mcdma(McdmaError::InvalidPath),
            25 => Error::Mcdma(McdmaError::OpenFailed),
            26 => Error::Mcdma(McdmaError::ConnectFailed),
            27 => Error::Mcdma(McdmaError::UnsupportedLink),
            28 => Error::Mcdma(McdmaError::WindowMismatch),
            29 => Error::Mcdma(McdmaError::ThreadFailed),
            30 => Error::Mcdma(McdmaError::NeedNLinkLibrary),
            31 => Error::Mcdma(McdmaError::NeedGidIndex),
            40 => Error::Rdma(RdmaError::OutOfBounds),
            41 => Error::Rdma(RdmaError::AccessDenied),
            42 => Error::Rdma(RdmaError::Unaligned),
            43 => Error::Rdma(RdmaError::PeerDown),
            44 => Error::Rdma(RdmaError::NoSuchRank),
            45 => Error::Rdma(RdmaError::Timeout),
            46 => Error::Rdma(RdmaError::ClockUnavailable),
            _ => Error::PairLinkFailed,
        }
    }

    fn error_name(&self) -> &'static str {
        match self {
            Error::BadTpSettings => "BadTpSettings",
            Error::SettingsTooLarge => "SettingsTooLarge",
            Error::PairTwoRanksOneLink => "PairTwoRanksOneLink",
            Error::FollowsPeer => "FollowsPeer",
            Error::CommandTooLong => "CommandTooLong",
            Error::CommandOutOfStep => "CommandOutOfStep",
            Error::PairStopped => "PairStopped",
            Error::PairLinkFailed => "PairLinkFailed",
            Error::PairPeerSilent => "PairPeerSilent",
            Error::PairPeerDown => "PairPeerDown",
            Error::ClockUnavailable => "ClockUnavailable",
            Error::ServiceThread => "PairServiceThread",
            Error::Io(_) => "Io",
            Error::Mcdma(e) => mcdma_name(*e),
            Error::Rdma(e) => rdma_name(*e),
            Error::Metal(_) => "Metal",
            Error::Window(_) => "Window",
            Error::Benchmark(_) => "BenchmarkGroup",
        }
    }

    fn is_peer_down(&self) -> bool {
        matches!(self, Error::Rdma(RdmaError::PeerDown) | Error::PairPeerDown)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadTpSettings => f.write_str("BadTpSettings"),
            Error::SettingsTooLarge => f.write_str("SettingsTooLarge"),
            Error::PairTwoRanksOneLink => f.write_str("PairTwoRanksOneLink"),
            Error::FollowsPeer => f.write_str("FollowsPeer"),
            Error::CommandTooLong => f.write_str("CommandTooLong"),
            Error::CommandOutOfStep => f.write_str("CommandOutOfStep"),
            Error::PairStopped => f.write_str("PairStopped"),
            Error::PairLinkFailed => f.write_str("PairLinkFailed"),
            Error::PairPeerSilent => f.write_str("PairPeerSilent"),
            Error::PairPeerDown => f.write_str("PairPeerDown"),
            Error::ClockUnavailable => f.write_str("ClockUnavailable"),
            Error::ServiceThread => f.write_str("PairServiceThread"),
            Error::Io(e) => write!(f, "io: {e}"),
            Error::Mcdma(e) => write!(f, "mcdma: {e:?}"),
            Error::Rdma(e) => write!(f, "rdma: {e}"),
            Error::Metal(e) => write!(f, "metal: {e}"),
            Error::Window(e) => write!(f, "window: {e}"),
            Error::Benchmark(e) => write!(f, "benchmark group: {e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e)
    }
}

impl From<McdmaError> for Error {
    fn from(e: McdmaError) -> Error {
        Error::Mcdma(e)
    }
}

impl From<RdmaError> for Error {
    fn from(e: RdmaError) -> Error {
        Error::Rdma(e)
    }
}

/// The kernel's argument block: four u32 then four f32, so its layout and
/// `pair.metal`'s `PairRows` stay one struct (upstream `pair.zig:78
/// PairRows`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PairRows {
    pub width: u32,
    pub stride: u32,
    pub rank: u32,
    pub x: u32,
    pub eps: f32,
    pub pad0: f32,
    pub pad1: f32,
    pub pad2: f32,
}

const _: () = {
    assert!(std::mem::size_of::<PairRows>() == 32);
    assert!(std::mem::offset_of!(PairRows, eps) == 16);
    assert!(std::mem::size_of::<PairRows>() == std::mem::size_of::<[u32; 8]>());
};

/// Whether 32-bit counter `a` has reached `b` across the wrap.
///
/// Upstream: `pair.zig:74  reached`.
fn reached(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) >= 0
}

/// Mach's absolute time, for the service thread's probe/beat cadence.
fn ticks_now() -> u64 {
    unsafe extern "C" {
        fn mach_absolute_time() -> u64;
    }
    // Safety: mach_absolute_time is thread-safe and takes no arguments.
    unsafe { mach_absolute_time() }
}

/// A short sleep, for host waits off the seam's critical path.
fn sleep_ns(ns: u64) {
    std::thread::sleep(Duration::from_nanos(ns));
}

/// The wait clock `reachWith` takes (upstream
/// `families/flashnext/tp_request_wait.zig:5  Clock`).
pub trait ReachClock {
    /// Monotonic nanoseconds; `ClockUnavailable` where the clock refuses.
    fn now() -> Result<u64, Error>;
    /// Sleep about `ns` nanoseconds.
    fn pause(ns: u64);
}

/// The production clock: `fabric.words.checkedNowNs` / `pause`'s port.
pub struct WallClock;

impl ReachClock for WallClock {
    fn now() -> Result<u64, Error> {
        Ok(words::now_ns())
    }

    fn pause(ns: u64) {
        words::pause(ns);
    }
}

/// Until this Mac's word at `off` reaches `value`: 60 s (`.deadline`), or
/// while a peer that beat still beats (`.peer_alive`).
///
/// Upstream: `pair.zig:263  Bound`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    Deadline,
    PeerAlive,
}

/// The shared side of a pair: the window, endpoint, failure word and the
/// atomics the service thread and the encoder thread hand off through.
struct PairShared {
    rank: u32,
    peer: u32,
    l: Layout,
    /// The MCDMA endpoint (none for a bare test window).
    ep: Option<Arc<Mutex<mcdma::Endpoint>>>,
    win: Window,
    /// Per-exchange bytes, published by `queue` and read by the service.
    bytes: Box<[AtomicU32]>,
    queued: AtomicU32,
    stop: AtomicBool,
    failed: AtomicBool,
    failure_code: AtomicU32,
    follower_done: AtomicBool,
    peer_probe: Option<Probe>,
    beats: AtomicU64,
    /// How long a beating peer may go silent (tests shorten it).
    silent_ms: u64,
}

impl FailureState for PairShared {
    type Error = Error;

    fn failure_code_cell(&self) -> &AtomicU32 {
        &self.failure_code
    }

    fn failed_cell(&self) -> &AtomicBool {
        &self.failed
    }

    fn follower_done_cell(&self) -> &AtomicBool {
        &self.follower_done
    }

    fn rank(&self) -> u32 {
        self.rank
    }

    fn down(&self) -> bool {
        self.peer_probe.as_ref().is_some_and(Probe::down)
    }
}

impl Drop for PairShared {
    fn drop(&mut self) {
        if let Some(ep) = self.ep.take() {
            let mut ep = ep.lock().unwrap_or_else(|p| p.into_inner());
            ep.deinit();
        }
    }
}

impl PairShared {
    fn gave_up(&self) -> u32 {
        self.win
            .word32(self.l.sync() + FAILED * 4)
            .load(Ordering::Acquire)
    }

    fn stop_following(&self) {
        self.stop.store(true, Ordering::Release);
    }

    fn signal(&self, peer: u32, offset: usize, value: u64) -> Result<(), Error> {
        let Some(ep) = &self.ep else {
            return Ok(());
        };
        let mut ep = ep.lock().unwrap_or_else(|p| p.into_inner());
        Rdma::signal(&mut *ep, peer, offset, value).map_err(Error::Rdma)
    }

    fn write_signal_from(
        &self,
        peer: u32,
        local: usize,
        offset: usize,
        len: usize,
        flag: usize,
        value: u64,
    ) -> Result<(), Error> {
        let Some(ep) = &self.ep else {
            return Err(Error::PairLinkFailed);
        };
        let mut ep = ep.lock().unwrap_or_else(|p| p.into_inner());
        ep.write_signal_from(peer, local, offset, len, flag, value)
            .map_err(Error::Rdma)
    }

    fn flush(&self) -> Result<(), Error> {
        let Some(ep) = &self.ep else {
            return Ok(());
        };
        let mut ep = ep.lock().unwrap_or_else(|p| p.into_inner());
        Rdma::flush(&mut *ep).map_err(Error::Rdma)
    }

    /// Upstream: `pair.zig:260  reach`.
    fn reach(&self, off: usize, value: u64, bound: Bound) -> Result<(), Error> {
        self.reach_with::<WallClock>(off, value, bound)
    }

    /// Spins the short handoff's poll count, then sleeps 20 us a poll; the
    /// transport is read once a waited millisecond.
    ///
    /// Upstream: `pair.zig:265  reachWith`.
    fn reach_with<C: ReachClock>(
        &self,
        off: usize,
        value: u64,
        bound: Bound,
    ) -> Result<(), Error> {
        let t0 = C::now()?;
        let mut beat = self.win.word64(self.l.flags() + BEAT).load(Ordering::Acquire);
        let mut heard = t0;
        let mut spins: usize = 0;
        let mut gate = peer_failure::Gate::default();
        peer_failure::check_failed(self)?;
        while self.win.word64(off).load(Ordering::Acquire) < value {
            peer_failure::check_failed(self)?;
            if self.stop.load(Ordering::Acquire) {
                return Err(Error::PairStopped);
            }
            let t = C::now()?;
            if gate.due(t.wrapping_sub(t0)) {
                peer_failure::check(self)?;
            }
            if bound == Bound::Deadline
                && t.wrapping_sub(t0) > CMD_ACK_MS.wrapping_mul(NS_PER_MS)
            {
                let silent = Error::PairPeerSilent;
                peer_failure::note(self, &silent);
                return Err(Error::PairPeerSilent);
            }
            let now_beat = self.win.word64(self.l.flags() + BEAT).load(Ordering::Acquire);
            if now_beat != beat {
                beat = now_beat;
                heard = t;
            } else if bound == Bound::PeerAlive
                && beat != 0
                && t.wrapping_sub(heard) > self.silent_ms.wrapping_mul(NS_PER_MS)
            {
                eprintln!(
                    "pair rank {}: the peer's beat stopped {} s ago (beat {}): it is gone or its link is wedged; restart both processes",
                    self.rank,
                    self.silent_ms / 1000,
                    beat
                );
                let silent = Error::PairPeerSilent;
                peer_failure::note(self, &silent);
                return Err(Error::PairPeerSilent);
            }
            spins += 1;
            if spins > SPIN_POLLS {
                C::pause(20_000);
            } else {
                std::hint::spin_loop();
            }
        }
        Ok(())
    }
}

/// The service thread: each exchange the GPU posts goes to the peer, then
/// its flag; a failed link lands its own flags (no GPU hang).
///
/// Upstream: `pair.zig:296  service`.
fn service(p: Arc<PairShared>) {
    raise();
    let l = p.l;
    let mut next_x: u32 = 1;
    let mut idle: usize = 0;
    let mut beat_at: u64 = 0;
    let mut probe_at: u64 = 0;
    while !p.stop.load(Ordering::Acquire) {
        let now = ticks_now();
        if now.wrapping_sub(probe_at) >= TICKS_PER_MS {
            probe_at = now;
            if let Some(err) =
                peer_failure::poll(&*p, p.win.word64(l.flags() + FLAG), next_x.wrapping_sub(1))
            {
                eprintln!("pair rank {}: peer lost: {}", p.rank, err.error_name());
            }
        }
        if !p.failed.load(Ordering::Acquire)
            && (beat_at == 0 || now.wrapping_sub(beat_at) > BEAT_MS.wrapping_mul(TICKS_PER_MS))
        {
            beat_at = now;
            let n = p.beats.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
            if let Err(err) = p.signal(p.peer, l.flags() + BEAT, n) {
                eprintln!("pair rank {}: beat {} failed: {}", p.rank, n, err.error_name());
                peer_failure::note(&*p, &err);
            }
        }
        let posted = p.win.word32(l.sync()).load(Ordering::Acquire);
        if !reached(posted, next_x) || !reached(p.queued.load(Ordering::Acquire), next_x) {
            idle += 1;
            if idle > 1_000_000 {
                sleep_ns(20_000);
            } else {
                std::hint::spin_loop();
            }
            continue;
        }
        idle = 0;
        if !p.failed.load(Ordering::Acquire) {
            let n = p.bytes[(next_x as usize) % JOBS].load(Ordering::Acquire) as usize;
            if let Err(err) = p.write_signal_from(
                p.peer,
                l.send(next_x),
                l.recv(next_x),
                n,
                l.flags() + FLAG,
                u64::from(next_x),
            ) {
                eprintln!(
                    "pair rank {}: exchange {} failed: {}",
                    p.rank,
                    next_x,
                    err.error_name()
                );
                peer_failure::note(&*p, &err);
            }
        }
        if p.failed.load(Ordering::Acquire) {
            p.win
                .word64(l.flags() + FLAG)
                .store(u64::from(next_x), Ordering::Release);
        }
        next_x = next_x.wrapping_add(1);
    }
}

/// The Metal device's name for `benchmark_group::metal` (upstream passes
/// `device` whose `name()` returns the name).
struct DeviceName<'a>(&'a str);

impl MetalDevice for DeviceName<'_> {
    fn name(&self) -> &str {
        self.0
    }
}

/// The MCDMA endpoint as `benchmark_group::metal`'s link: the same window,
/// combined write-and-signal, flush and acquire hello word as `rd`.
struct EndpointLink<'a> {
    ep: std::sync::MutexGuard<'a, mcdma::Endpoint>,
}

impl MetalLink for EndpointLink<'_> {
    type Error = RdmaError;

    fn size(&self) -> u32 {
        Rdma::size(&*self.ep)
    }

    fn rank(&self) -> u32 {
        Rdma::rank(&*self.ep)
    }

    fn window(&self) -> &[u8] {
        Rdma::window(&*self.ep)
    }

    fn write2_signal(
        &mut self,
        peer: u32,
        offset: usize,
        head: &[u8],
        body: &[u8],
        hello: usize,
        value: u64,
    ) -> Result<(), RdmaError> {
        Rdma::write2_signal(&mut *self.ep, peer, offset, head, body, hello, value)
    }

    fn flush(&mut self) -> Result<(), RdmaError> {
        Rdma::flush(&mut *self.ep)
    }

    fn hello_word(&self, hello: usize) -> u64 {
        Rdma::local(&*self.ep, hello)
    }
}

/// `peer_failure.probe` over the endpoint: MCDMA's `peerStatus` for the
/// peer (upstream `peer_failure.zig:7  probe`).
fn endpoint_probe(ep: &Arc<Mutex<mcdma::Endpoint>>, peer: u32) -> Probe {
    let ep = Arc::clone(ep);
    Probe::new(move || {
        let ep = ep.lock().unwrap_or_else(|p| p.into_inner());
        let mut byte = [0u8; 1];
        ep.peer_status(peer, &mut byte).is_some()
    })
}

/// A two-rank pair over MCDMA: command-buffer exchanges, rank 0's commands,
/// beats and sticky failure (upstream `pair.zig:80  Pair`).
pub struct Pair {
    /// The window's GPU view, dropped before the endpoint's memory.
    wbuf: Option<Buffer>,
    add_rms: Option<Pipeline>,
    argmax_pipe: Option<Pipeline>,
    pick_pipe: Option<Pipeline>,
    benchmark_group: Option<String>,
    thread: Option<JoinHandle<()>>,
    shared: Arc<PairShared>,
    /// Exchanges encoded so far: the same count on both Macs.
    x: u64,
    /// Commands sent (rank 0) or taken (rank 1) so far.
    cmd: u64,
}

impl Pair {
    /// Upstream's `Pair.failure_default`.
    pub const FAILURE_DEFAULT: Error = Error::PairLinkFailed;
    /// Upstream's `Pair.silent_error`.
    pub const SILENT_ERROR: Error = Error::PairPeerSilent;
    /// Upstream's `Pair.down_error`.
    pub const DOWN_ERROR: Error = Error::PairPeerDown;

    /// Connect to the peer named in `settings_path` (speed-up mode's file),
    /// exchanges up to `bytes`, and start sending.
    ///
    /// Upstream: `pair.zig:115  init` — the allocator/io arguments collapse
    /// to owned values and `fs::read`.
    pub fn init(
        device: &Device,
        settings_path: &Path,
        bytes: usize,
    ) -> Result<Box<Pair>, Error> {
        let l = Layout {
            slot: pages(bytes),
        };
        let text = fs::read(settings_path)?;
        if text.len() > 1 << 20 {
            return Err(Error::SettingsTooLarge);
        }
        let s = read_settings(&text).map_err(|_| Error::BadTpSettings)?;
        if s.rank > 1 || s.links.len() != 1 {
            return Err(Error::PairTwoRanksOneLink);
        }
        let endpoint = mcdma::Endpoint::create(
            &s.library,
            mcdma::Config {
                rank: s.rank,
                ranks: 2,
                window_bytes: l.window(),
                staging_bytes: 4 << 20,
                links: s.links,
                timeout_ns: 60 * 1_000_000_000,
                connect_timeout_ns: 300 * 1_000_000_000,
            },
        )?;
        let (win_ptr, win_len) = {
            let w = endpoint.window();
            (w.as_ptr() as *mut u8, w.len())
        };
        // Safety: the endpoint's registered window lives in `shared` beside
        // this view; the no-copy Metal buffer drops before `shared` (and
        // deinitializes the endpoint only after the service thread joins).
        let win = unsafe { Window::borrowed(win_ptr, win_len) };
        let lib = Library::from_source(device, SOURCE, CompileOptions::mlx())
            .map_err(Error::Metal)?;
        let add_rms = lib
            .pipeline(device, "pair_add_rms", false)
            .map_err(Error::Metal)?;
        let argmax_pipe = lib
            .pipeline(device, "pair_argmax", false)
            .map_err(Error::Metal)?;
        let pick_pipe = lib
            .pipeline(device, "pair_pick", false)
            .map_err(Error::Metal)?;
        let ep = Arc::new(Mutex::new(endpoint));
        let peer = 1 - s.rank;
        let peer_probe = endpoint_probe(&ep, peer);
        let shared = Arc::new(PairShared {
            rank: s.rank,
            peer,
            l,
            ep: Some(Arc::clone(&ep)),
            win,
            bytes: (0..JOBS)
                .map(|_| AtomicU32::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            queued: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            failure_code: AtomicU32::new(0),
            follower_done: AtomicBool::new(false),
            peer_probe: Some(peer_probe),
            beats: AtomicU64::new(0),
            silent_ms: PEER_SILENT_MS,
        });
        // both Macs up before the first exchange: a word each way
        let gpu_name = device.name();
        let group = {
            let guard = ep.lock().unwrap_or_else(|p| p.into_inner());
            let mut link = EndpointLink { ep: guard };
            benchmark_group::metal(
                &DeviceName(&gpu_name),
                &mut link,
                l.flags() + INVENTORY_OFFSET,
                l.flags() + HELLO,
                2,
            )
            .map_err(Error::Benchmark)?
        };
        let wbuf = device
            .buffer_no_copy(win_ptr, win_len, Gpu::shared_untracked())
            .map_err(|e| Error::Metal(e.to_string()))?;
        let service_shared = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("pair-service".into())
            .spawn(move || service(service_shared))
            .map_err(|_| Error::ServiceThread)?;
        Ok(Box::new(Pair {
            wbuf: Some(wbuf),
            add_rms: Some(add_rms),
            argmax_pipe: Some(argmax_pipe),
            pick_pipe: Some(pick_pipe),
            benchmark_group: group,
            thread: Some(thread),
            shared,
            x: 0,
            cmd: 0,
        }))
    }

    /// Rank 0 tells rank 1 it is done (its `next` returns none); then the
    /// sending thread and the link close.
    ///
    /// Upstream: `pair.zig:151  deinit`.
    pub fn deinit(self: Box<Pair>) {
        drop(self);
    }

    /// GPU waits that gave up (a peer that never answered): nonzero means
    /// the run is invalid.
    ///
    /// Upstream: `pair.zig:168  gaveUp`.
    pub fn gave_up(&self) -> u32 {
        self.shared.gave_up()
    }

    /// Where the next exchange's part goes (rows x width fp32, rows packed):
    /// the producer writes it here.
    ///
    /// Upstream: `pair.zig:173  part`.
    pub fn part(&self) -> Ref {
        Ref {
            buf: self
                .wbuf
                .as_ref()
                .expect("pair: part() needs the GPU window buffer")
                .clone(),
            off: self.shared.l.send((self.x + 1) as u32),
        }
    }

    /// Upstream: `pair.zig:177  queue`.
    fn queue(&mut self, bytes: usize) -> u32 {
        self.x += 1;
        let x = self.x as u32;
        let n = u32::try_from(bytes).expect("pair: exchange bytes fit u32");
        self.shared.bytes[(x as usize) % JOBS].store(n, Ordering::Relaxed);
        self.shared.queued.store(x, Ordering::Release);
        x
    }

    /// After `part()` was written: send it, wait for the peer's, h += rank
    /// 0's + rank 1's, y = rms(h) w.
    ///
    /// Upstream: `pair.zig:186  addRms`.
    #[allow(clippy::too_many_arguments)] // upstream's shape
    pub fn add_rms(
        &mut self,
        e: &Encoder<'_>,
        h: &Ref,
        w: &Ref,
        y: &Ref,
        rows: u32,
        width: u32,
        eps: f32,
    ) {
        let x = self.queue(rows as usize * width as usize * 4);
        let l = self.shared.l;
        let wbuf = self
            .wbuf
            .as_ref()
            .expect("pair: add_rms() needs the GPU window buffer");
        let pipe = self
            .add_rms
            .as_ref()
            .expect("pair: add_rms() needs the pair_add_rms pipeline");
        e.set_pipeline(pipe);
        e.set_buffer(wbuf, l.sync(), 0);
        e.set_buffer(wbuf, l.flags() + FLAG, 1);
        e.set_value(
            &PairRows {
                width,
                stride: width,
                rank: self.shared.rank,
                x,
                eps,
                ..PairRows::default()
            },
            2,
        );
        e.set_buffer(wbuf, l.send(x), 3);
        e.set_buffer(wbuf, l.recv(x), 4);
        e.set_buffer(&h.buf, h.off, 5);
        e.set_buffer(&w.buf, w.off, 6);
        e.set_buffer(&y.buf, y.off, 7);
        e.dispatch_groups((u64::from(rows), 1, 1), (256, 1, 1));
    }

    /// Each row's pick over both Macs' logits (this one's `n` columns from
    /// id `lo`, row stride `stride`) into picks.
    ///
    /// Upstream: `pair.zig:201  argmax`.
    #[allow(clippy::too_many_arguments)] // upstream's shape
    pub fn argmax(
        &mut self,
        e: &Encoder<'_>,
        logits: &Ref,
        stride: u32,
        lo: u32,
        n: u32,
        rows: u32,
        picks: &Ref,
    ) {
        let x = self.queue(rows as usize * 8);
        let l = self.shared.l;
        let wbuf = self
            .wbuf
            .as_ref()
            .expect("pair: argmax() needs the GPU window buffer");
        let argmax_pipe = self
            .argmax_pipe
            .as_ref()
            .expect("pair: argmax() needs the pair_argmax pipeline");
        e.set_pipeline(argmax_pipe);
        e.set_buffer(&logits.buf, logits.off, 0);
        e.set_value(&[stride, lo, n, 0], 1);
        e.set_buffer(wbuf, l.send(x), 2);
        e.dispatch_groups((u64::from(rows), 1, 1), (1024, 1, 1));
        e.barrier();
        let pick_pipe = self
            .pick_pipe
            .as_ref()
            .expect("pair: argmax() needs the pair_pick pipeline");
        e.set_pipeline(pick_pipe);
        e.set_buffer(wbuf, l.sync(), 0);
        e.set_buffer(wbuf, l.flags() + FLAG, 1);
        e.set_value(&[rows, x], 2);
        e.set_buffer(wbuf, l.send(x), 3);
        e.set_buffer(wbuf, l.recv(x), 4);
        e.set_buffer(&picks.buf, picks.off, 5);
        e.dispatch_groups((1, 1, 1), (32, 1, 1));
    }

    /// Rank 0: command `kind` (never 0, which ends rank 1's loop) and its
    /// words, once rank 1 took the one before.
    ///
    /// Upstream: `pair.zig:220  send`.
    pub fn send(&mut self, kind: u32, words: &[u32]) -> Result<(), Error> {
        if self.shared.rank != 0 {
            return Err(Error::FollowsPeer);
        }
        if words.len() > COMMAND_WORDS {
            return Err(Error::CommandTooLong);
        }
        raise();
        self.reach(
            self.shared.l.flags() + CMD_ACK,
            self.cmd,
            Bound::Deadline,
        )?;
        self.cmd += 1;
        let head = [kind, u32::try_from(words.len()).expect("pair: command fits u32")];
        let out = self.shared.l.cmd_out();
        self.shared.win.write_u32s(out, &head);
        self.shared.win.write_u32s(out + 8, words);
        let value = self.cmd;
        self.shared.write_signal_from(
            self.shared.peer,
            out,
            self.shared.l.cmd_in(),
            8 + 4 * words.len(),
            self.shared.l.flags() + CMD_FLAG,
            value,
        )
    }

    /// Rank 1: rank 0's next command's words into `out` and its kind; none
    /// once rank 0 is done or this Mac stops.
    ///
    /// Upstream: `pair.zig:234  next`.
    pub fn next(&mut self, out: &mut Vec<u32>) -> Result<Option<u32>, Error> {
        raise();
        match self.reach(
            self.shared.l.flags() + CMD_FLAG,
            self.cmd + 1,
            Bound::PeerAlive,
        ) {
            Ok(()) => {}
            Err(Error::PairStopped) => return Ok(None),
            Err(e) => return Err(e),
        }
        self.cmd += 1;
        let in_off = self.shared.l.cmd_in();
        let head1 = self.shared.win.read_u32(in_off + 4);
        if head1 as usize > COMMAND_WORDS {
            return Err(Error::CommandOutOfStep);
        }
        self.shared
            .win
            .read_u32s_into(in_off + 8, head1 as usize, out);
        let kind = self.shared.win.read_u32(in_off);
        let value = self.cmd;
        self.shared
            .signal(self.shared.peer, self.shared.l.flags() + CMD_ACK, value)?;
        Ok(if kind == 0 { None } else { Some(kind) })
    }

    /// Both Macs loaded before the first command: a word each way, waited
    /// for while the peer beats.
    ///
    /// Upstream: `pair.zig:249  ready`.
    pub fn ready(&self) -> Result<(), Error> {
        self.shared
            .signal(self.shared.peer, self.shared.l.flags() + READY, 1)?;
        self.reach(self.shared.l.flags() + READY, 1, Bound::PeerAlive)
    }

    /// This Mac's command wait ends (rank 1 at close).
    ///
    /// Upstream: `pair.zig:255  stopFollowing`.
    pub fn stop_following(&self) {
        self.shared.stop_following();
    }

    /// Upstream: `pair.zig:260  reach`.
    fn reach(&self, off: usize, value: u64, bound: Bound) -> Result<(), Error> {
        self.shared.reach(off, value, bound)
    }

    /// Upstream: `pair.zig:265  reachWith`.
    pub fn reach_with<C: ReachClock>(
        &self,
        off: usize,
        value: u64,
        bound: Bound,
    ) -> Result<(), Error> {
        self.shared.reach_with::<C>(off, value, bound)
    }

    /// Upstream's `Pair.rank`.
    pub fn rank(&self) -> u32 {
        self.shared.rank
    }

    /// Upstream's `Pair.peer`.
    pub fn peer(&self) -> u32 {
        self.shared.peer
    }

    /// Whether the pair is quarantined (upstream `failed.load(.acquire)`).
    pub fn failed(&self) -> bool {
        self.shared.failed.load(Ordering::Acquire)
    }

    /// This Mac's quits the command wait.
    pub fn is_stopped(&self) -> bool {
        self.shared.stop.load(Ordering::Acquire)
    }

    /// The first failure's name once quarantined, else none.
    pub fn failure_name(&self) -> Option<&'static str> {
        peer_failure::name(&*self.shared)
    }

    /// Upstream's `quarantine = failure.note`.
    pub fn quarantine(&self, err: &Error) {
        peer_failure::note(&*self.shared, err);
    }

    /// Upstream's `healthSource = failure.health`.
    pub fn health_source(&self) -> impl HealthSource + '_ {
        let health: Health<'_, PairShared> = peer_failure::health(&*self.shared);
        health
    }

    /// The startup benchmark group inventory, when both Macs attested one.
    pub fn benchmark_group(&self) -> Option<&str> {
        self.benchmark_group.as_deref()
    }

    /// The service thread sees this Mac's beats so far.
    pub fn beats(&self) -> u64 {
        self.shared.beats.load(Ordering::Relaxed)
    }
}

impl Drop for Pair {
    fn drop(&mut self) {
        if self.shared.rank == 0 && !self.shared.failed.load(Ordering::Acquire) {
            let _ = self.send(0, &[]);
        }
        let _ = self.shared.flush();
        self.shared.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::MutexGuard;
    use tensorfold_core::pair_rows_layout::{CMD_BYTES, PAGE};

    /// Upstream: `pair.zig:337  test "the window's regions do not overlap
    /// and its words sit on their pages"`.
    #[test]
    fn the_windows_regions_do_not_overlap_and_its_words_sit_on_their_pages() {
        let l = Layout {
            slot: pages(256 * 6144 * 4),
        };
        assert!(
            l.send(1) >= l.recv(1) + l.slot
                && l.send(0) >= 2 * l.slot + PAGE
                && l.send(0) + l.slot <= l.send(1)
        );
        assert!(l.cmd_in() >= l.send(1) + l.slot && l.cmd_out() >= l.cmd_in() + CMD_BYTES + 64);
        assert!(
            l.flags() >= l.cmd_out() + 8 + 4 * COMMAND_WORDS
                && BEAT + 8 <= PAGE
                && l.window().is_multiple_of(PAGE)
        );
        assert!(reached(1, 0xFFFF_FFFF) && !reached(5, 6));
    }

    /// The kernel source carries the three pair launches and PairRows is
    /// the 32-byte argument block `pair.metal` expects.
    #[test]
    fn the_pair_kernel_source_has_the_three_launches() {
        for name in ["pair_add_rms", "pair_argmax", "pair_pick"] {
            assert!(SOURCE.contains(name), "{name}");
        }
        assert_eq!(std::mem::size_of::<PairRows>(), 32);
    }

    /// A bare pair over a plain window: its wait paths only, with no link,
    /// device or sending thread (upstream `pair.zig:346  bare`).
    fn bare(l: Layout, silent_ms: u64) -> Pair {
        Pair {
            wbuf: None,
            add_rms: None,
            argmax_pipe: None,
            pick_pipe: None,
            benchmark_group: None,
            thread: None,
            shared: Arc::new(PairShared {
                rank: 1,
                peer: 0,
                l,
                ep: None,
                win: Window::zeroed(l.window()).expect("bare window"),
                bytes: (0..JOBS)
                    .map(|_| AtomicU32::new(0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
                queued: AtomicU32::new(0),
                stop: AtomicBool::new(false),
                failed: AtomicBool::new(false),
                failure_code: AtomicU32::new(0),
                follower_done: AtomicBool::new(false),
                peer_probe: None,
                beats: AtomicU64::new(0),
                silent_ms,
            }),
            x: 0,
            cmd: 0,
        }
    }

    struct Beater {
        p: Arc<PairShared>,
        beating: bool,
    }

    impl Beater {
        /// For `ms`, beat every 5 ms (or stays silent), then stop the wait
        /// as a close would.
        fn run(self, ms: u64) {
            let mut n: u64 = 1;
            while n * 5 < ms {
                if self.beating {
                    self.p
                        .win
                        .word64(self.p.l.flags() + BEAT)
                        .store(n, Ordering::Release);
                }
                std::thread::sleep(Duration::from_millis(5));
                n += 1;
            }
            self.p.stop_following();
        }
    }

    /// Upstream: `pair.zig:364  test "a peer whose beat stops ends the
    /// command and ready waits by name; a beating or older peer is waited
    /// for"`.
    #[test]
    fn a_peer_whose_beat_stops_ends_the_command_and_ready_waits_by_name_a_beating_or_older_peer_is_waited_for()
     {
        let l = Layout { slot: PAGE };
        let mut out: Vec<u32> = Vec::new();
        // the peer beat once and went quiet: rank 1's command wait and the
        // ready wait end, and the pair is failed
        let mut silent = bare(l, 200);
        silent
            .shared
            .win
            .word64(l.flags() + BEAT)
            .store(7, Ordering::Release);
        assert!(matches!(silent.next(&mut out), Err(Error::PairPeerSilent)));
        assert!(silent.failed());
        assert_eq!(silent.failure_name(), Some("PairPeerSilent"));
        let loading = bare(l, 200);
        loading
            .shared
            .win
            .word64(l.flags() + BEAT)
            .store(7, Ordering::Release);
        assert!(matches!(
            loading.reach(l.flags() + READY, 1, Bound::PeerAlive),
            Err(Error::PairPeerSilent)
        ));
        assert!(loading.failed());
        // a peer that beats through an idle stretch five times the bound is
        // never failed; the close ends the wait
        let mut idle = bare(l, 200);
        let beats = Arc::clone(&idle.shared);
        let t = std::thread::spawn(move || {
            Beater {
                p: beats,
                beating: true,
            }
            .run(1000);
        });
        assert_eq!(idle.next(&mut out).expect("idle wait"), None);
        t.join().expect("beater");
        assert!(!idle.failed());
        // a peer that never beat (a build without beats) keeps the old
        // unbounded wait: silent five times the bound
        let mut older = bare(l, 200);
        let silent_beats = Arc::clone(&older.shared);
        let s = std::thread::spawn(move || {
            Beater {
                p: silent_beats,
                beating: false,
            }
            .run(1000);
        });
        assert_eq!(older.next(&mut out).expect("older wait"), None);
        s.join().expect("beater");
        assert!(!older.failed());
    }

    use std::sync::atomic::AtomicUsize;

    static POLLS: AtomicUsize = AtomicUsize::new(0);
    static FIRST: AtomicUsize = AtomicUsize::new(0);
    static STOP_SHARED: Mutex<Option<Arc<PairShared>>> = Mutex::new(None);

    struct FrozenClock;

    impl ReachClock for FrozenClock {
        fn now() -> Result<u64, Error> {
            POLLS.fetch_add(1, Ordering::SeqCst);
            Ok(0)
        }

        fn pause(_: u64) {
            if FIRST.load(Ordering::SeqCst) == 0 {
                FIRST.store(POLLS.load(Ordering::SeqCst), Ordering::SeqCst);
            }
            let guard: MutexGuard<'_, Option<Arc<PairShared>>> =
                STOP_SHARED.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(shared) = guard.as_ref() {
                shared.stop.store(true, Ordering::Release);
            }
        }
    }

    /// Upstream: `pair.zig:409  test "pair failure: the GLM pair's waits
    /// spin the short handoffs' poll count, then sleep"`.
    #[test]
    fn pair_failure_the_glm_pairs_waits_spin_the_short_handoffs_poll_count_then_sleep() {
        let l = Layout { slot: PAGE };
        let p = bare(l, 200);
        POLLS.store(0, Ordering::SeqCst);
        FIRST.store(0, Ordering::SeqCst);
        *STOP_SHARED.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::clone(&p.shared));
        let result = p.reach_with::<FrozenClock>(l.flags() + READY, 1, Bound::PeerAlive);
        *STOP_SHARED.lock().unwrap_or_else(|p| p.into_inner()) = None;
        assert!(matches!(result, Err(Error::PairStopped)));
        let spin = SPIN_POLLS;
        let first = FIRST.load(Ordering::SeqCst);
        assert!(first > spin && first <= spin + 2, "first={first}");
        // the tp_poll constant the frozen clock beats is the upstream one
        assert_eq!(spin, 4096);
    }
}
