//! Two Macs' exchanges: GPU part, posted(x), host MCDMA relay, landed(x);
//! the event wait is a real scheduler hand-off.
//!
//! Port of `zig/src/core/pair_rows.zig` (521 lines) over the ported
//! `pair_rows_layout`, `pair_rows_loopback`, `exlr8_projection::Ref`, the
//! fabric's MCDMA endpoint and the byte-identical `pair_rows.metal`. The
//! settings reader ports the parts of `tp_settings.zig` the pair needs
//! (including the link's `mtu` and `kind`). macOS-gated.

#![cfg(target_os = "macos")]

use std::cell::Cell;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use serde_json::{Map, Value};
use tensorfold_fabric::mcdma::{self, McdmaError};
use tensorfold_fabric::rdma::{LinkKind, Rdma, RdmaError};
use tensorfold_fabric::words;
use tensorfold_metal::owned_pass::Pass;
use tensorfold_metal::sync::SharedEvent;
use tensorfold_metal::{Buffer, Device, Fence, Gpu};

use tensorfold_core::pair_rows_layout::{
    BEAT, CMD_ACK, CMD_FLAG, COMMAND_WORDS, FAILED, FLAG, HELLO, JOBS, Layout, OBSERVED, POSTED,
    PairRows, READY, Ref, SEAM_FAILED, Seam, Window, pages, pick_bytes, seam, stage_bytes,
};

pub use tensorfold_core::pair_rows_layout::{
    ELEMS_PER_WORD, frame_bytes, gather_bytes, seed_value, to_frame,
};
pub use tensorfold_core::pair_rows_loopback::Loopback;

use tensorfold_core::pair_rows_loopback::Pipes;

/// Mach's clock: 24 MHz, so a millisecond is 24,000 ticks -- the clock the
/// probes' seam numbers are in.
const TICKS_PER_MS: u64 = 24_000;

/// How long the host waits for the GPU to reach a published seam: a hung
/// GPU must fail the request, not wedge it.
const POST_TIMEOUT_MS: u64 = 5_000;
/// The peer's part wait: 250 ms, 300x the measured tail (p99 ~700 us), so a
/// dead peer fails fast.
const PEER_TIMEOUT_MS: u64 = 250;
/// The cold-link peer wait: the first request pays one-time Metal pipelines.
const COLD_PEER_TIMEOUT_MS: u64 = 5_000;
/// How long after the link's first relay the cold bound applies.
const COLD_WINDOW_MS: u64 = 8_000;
/// How long rank 1 waits for rank 0's acknowledgement of a replay.
const CMD_ACK_TIMEOUT_MS: u64 = 60_000;
/// How long either rank waits for the other's ready word.
const READY_TIMEOUT_MS: u64 = 300_000;
/// The service thread beats this often; a peer that beat and is then silent
/// 60 beats is gone or wedged.
const BEAT_MS: u64 = 1_000;
pub const PEER_SILENT_MS: u64 = 60_000;
/// The close's last flush: microseconds when the peer is there, never the
/// library's whole timeout when it is gone.
const LAST_FLUSH_NS: u64 = 2_000_000_000;

thread_local! {
    static RAISED: Cell<bool> = const { Cell::new(false) };
}

unsafe extern "C" {
    fn mach_absolute_time() -> u64;
    fn pthread_set_qos_class_self_np(class: u32, priority: std::ffi::c_int) -> std::ffi::c_int;
}

/// QOS_CLASS_USER_INTERACTIVE from `<pthread/qos.h>`.
const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

/// This thread at the user-interactive QoS once: busy CPUs must not delay
/// the pair's sends and commands.
///
/// Upstream: `pair_rows.zig:75  raise`.
pub fn raise() {
    RAISED.with(|raised| {
        if raised.get() {
            return;
        }
        // Safety: both are libSystem's thread-scoped calls with no
        // pointers; upstream calls the same symbols.
        unsafe {
            let _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        }
        raised.set(true);
    });
}

/// Whether 32-bit counter a has reached b across the wrap.
fn reached(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) >= 0
}

fn ticks_now() -> u64 {
    // Safety: mach_absolute_time is thread-safe and takes no arguments.
    unsafe { mach_absolute_time() }
}

/// A short sleep, for the host threads' waits that are not on the seam's
/// critical path.
fn sleep_us(us: u64) {
    std::thread::sleep(Duration::from_micros(us));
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
    ServiceThread,
    Io(std::io::Error),
    Mcdma(McdmaError),
    Rdma(RdmaError),
    Metal(String),
    Window(&'static str),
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
            Error::ServiceThread => f.write_str("PairServiceThread"),
            Error::Io(e) => write!(f, "io: {e}"),
            Error::Mcdma(e) => write!(f, "mcdma: {e:?}"),
            Error::Rdma(e) => write!(f, "rdma: {e}"),
            Error::Metal(e) => write!(f, "metal: {e}"),
            Error::Window(e) => write!(f, "window: {e}"),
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

// ---------------------------------------------------------------------------
// Speed-up settings (the parts of tp_settings.zig pair_rows.init reads).

/// The settings (upstream `tp_settings.zig:7  Settings`): this rank, the
/// MCDMA library and the one link to the peer.
#[derive(Clone, Debug)]
pub struct Settings {
    pub rank: u32,
    pub library: String,
    pub links: Vec<mcdma::Link>,
}

/// Settings file read through JSON values, including the link's `mtu` and
/// `kind` validations (upstream tp_settings `read`, ported where pair_rows
/// needs it).
pub fn read_settings(bytes: &[u8]) -> Result<Settings, Error> {
    let root: Value = serde_json::from_slice(bytes).map_err(|_| Error::BadTpSettings)?;
    let object = root.as_object().ok_or(Error::BadTpSettings)?;
    let list = object.get("links").ok_or(Error::BadTpSettings)?;
    let list = list.as_array().ok_or(Error::BadTpSettings)?;
    let mut links = Vec::with_capacity(list.len());
    for v in list {
        let o = v.as_object().ok_or(Error::BadTpSettings)?;
        let device = joined(o, "devices", "device")?;
        let parts =
            tensorfold_fabric::verbs::device_parts(&device).map_err(|_| Error::BadTpSettings)?;
        let via = joined(o, "vias", "via")?;
        let vias = via.matches('+').count() + 1;
        if vias != 1 && vias != parts.len() {
            return Err(Error::BadTpSettings);
        }
        if via.split('+').any(|one| one.is_empty()) {
            return Err(Error::BadTpSettings);
        }
        let ports = port_list(o, "ports", parts.len())?;
        let peer_ports = port_list(o, "peer_ports", parts.len())?;
        let port = if !ports.is_empty() {
            ports[0]
        } else {
            int::<u16>(o, "port", None)?
        };
        let peer_port = int::<u16>(o, "peer_port", Some(0))?;
        if port == 0
            || (ports.is_empty() && port as usize + parts.len() > 65536)
            || (peer_ports.is_empty() && peer_port > 0 && peer_port as usize + parts.len() > 65536)
        {
            return Err(Error::BadTpSettings);
        }
        let gid = int::<i64>(o, "gid", Some(if parts.len() > 2 { -1 } else { 1 }))?;
        if gid < -1 {
            return Err(Error::BadTpSettings);
        }
        // a ConnectX link through a switch may need path MTU 1024; absent,
        // 4096 and whichever kind connects
        let mtu = int::<i32>(o, "mtu", Some(4096))?;
        if !mcdma::PATH_MTUS.contains(&mtu) {
            return Err(Error::BadTpSettings);
        }
        let kind = link_kind(o)?;
        links.push(mcdma::Link {
            peer: int::<u32>(o, "peer", None)?,
            device,
            via,
            port,
            peer_port,
            name: text(o, "name")?,
            gid: gid as i32,
            ports,
            peer_ports,
            mtu,
            kind,
        });
    }
    Ok(Settings {
        rank: int::<u32>(object, "rank", None)?,
        library: text(object, "library")?,
        links,
    })
}

fn joined(o: &Map<String, Value>, plural: &str, singular: &str) -> Result<String, Error> {
    let Some(list) = o.get(plural) else {
        return text(o, singular);
    };
    if o.contains_key(singular) {
        return Err(Error::BadTpSettings);
    }
    let list = list.as_array().ok_or(Error::BadTpSettings)?;
    if list.is_empty() || list.len() > tensorfold_fabric::verbs::MAX_LINKS {
        return Err(Error::BadTpSettings);
    }
    let mut items = Vec::with_capacity(list.len());
    for v in list {
        let s = v.as_str().ok_or(Error::BadTpSettings)?;
        if s.is_empty() || s.contains('+') || s.contains('\0') {
            return Err(Error::BadTpSettings);
        }
        items.push(s);
    }
    Ok(items.join("+"))
}

fn port_list(o: &Map<String, Value>, key: &str, n: usize) -> Result<Vec<u16>, Error> {
    let Some(v) = o.get(key) else {
        return Ok(Vec::new());
    };
    let list = v.as_array().ok_or(Error::BadTpSettings)?;
    if list.len() != n {
        return Err(Error::BadTpSettings);
    }
    let mut ports = Vec::with_capacity(n);
    for item in list {
        let p = item.as_i64().ok_or(Error::BadTpSettings)?;
        let p = u16::try_from(p).map_err(|_| Error::BadTpSettings)?;
        if p == 0 || ports.contains(&p) {
            return Err(Error::BadTpSettings);
        }
        ports.push(p);
    }
    Ok(ports)
}

fn int<T>(o: &Map<String, Value>, key: &str, default: Option<T>) -> Result<T, Error>
where
    T: TryFrom<i64>,
{
    let Some(v) = o.get(key) else {
        return default.ok_or(Error::BadTpSettings);
    };
    let v = v.as_i64().ok_or(Error::BadTpSettings)?;
    T::try_from(v).map_err(|_| Error::BadTpSettings)
}

fn text(o: &Map<String, Value>, key: &str) -> Result<String, Error> {
    let v = o.get(key).ok_or(Error::BadTpSettings)?;
    let s = v.as_str().ok_or(Error::BadTpSettings)?;
    if s.contains('\0') {
        return Err(Error::BadTpSettings);
    }
    Ok(s.to_string())
}

/// The link kind MCDMA must report, "tb5" or "cx5"; absent takes whichever
/// connects.
fn link_kind(o: &Map<String, Value>) -> Result<Option<LinkKind>, Error> {
    let Some(v) = o.get("kind") else {
        return Ok(None);
    };
    let s = v.as_str().ok_or(Error::BadTpSettings)?;
    match s {
        "tb5" => Ok(Some(LinkKind::Tb5)),
        "cx5" => Ok(Some(LinkKind::Cx5)),
        _ => Err(Error::BadTpSettings),
    }
}

// ---------------------------------------------------------------------------
// The pair window, events and protocol.

/// The shared side of a pair: the window, endpoint, events' words and the
/// atomics the service thread and the encoder thread hand off through.
struct PairShared {
    rank: u32,
    peer: u32,
    l: Layout,
    /// The MCDMA endpoint (none for the command-wait test's bare window).
    ep: Option<Mutex<mcdma::Endpoint>>,
    win: Window,
    /// Per-exchange bytes, published by `queue` and read by the relay.
    bytes: Box<[AtomicU32]>,
    queued: AtomicU32,
    stop: AtomicBool,
    broken: AtomicBool,
    /// The exchange the service thread is on: the round number in a
    /// failure line.
    seam_x: AtomicU32,
    /// The request this pair is on, for failure lines; `begin_round` bumps
    /// it -- a label only, failures are permanent.
    round: AtomicU32,
    /// Beats this Mac's watchdog has signalled to the peer.
    beats: AtomicU64,
    /// How long a beating peer may go silent in rank 1's command wait.
    silent_ms: u64,
}

impl PairShared {
    fn window(&self) -> &Window {
        &self.win
    }

    fn failed(&self) -> bool {
        self.broken.load(Ordering::Acquire) || self.gave_up() != 0
    }

    fn gave_up(&self) -> u32 {
        self.win
            .word32(self.l.sync() + FAILED * 4)
            .load(Ordering::Acquire)
    }

    fn observed(&self) -> u32 {
        self.win
            .word32(self.l.sync() + OBSERVED * 4)
            .load(Ordering::Acquire)
    }

    fn failed_seam(&self) -> u32 {
        self.seam_x.load(Ordering::Acquire)
    }

    fn begin_round(&self) -> u32 {
        self.round.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
    }

    fn heartbeats(&self) -> u64 {
        self.win
            .word64(self.l.flags() + BEAT)
            .load(Ordering::Acquire)
    }

    fn signal(&self, peer: u32, offset: usize, value: u64) -> Result<(), Error> {
        let Some(ep) = &self.ep else {
            return Ok(());
        };
        let mut ep = ep.lock().unwrap_or_else(|p| p.into_inner());
        ep.signal(peer, offset, value).map_err(Error::Rdma)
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
        ep.flush().map_err(Error::Rdma)
    }

    fn set_deadline(&self, deadline_ns: u64) {
        if let Some(ep) = &self.ep {
            let mut ep = ep.lock().unwrap_or_else(|p| p.into_inner());
            ep.set_deadline(deadline_ns);
        }
    }

    /// Tell the peer this rank's watchdog is alive; a failed signal is the
    /// peer gone, not nothing to do.
    fn beat(&self) {
        let n = self.beats.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if self.ep.is_some() && self.signal(self.peer, self.l.flags() + BEAT, n).is_err() {
            self.broken.store(true, Ordering::Release);
        }
    }

    fn stop_following(&self) {
        self.stop.store(true, Ordering::Release);
    }

    /// Wait until this Mac's word at `off` is `value`: `limit_ms`, or (0)
    /// while a peer that beat still beats.
    ///
    /// Upstream: `pair_rows.zig:389  reach`.
    fn reach(&self, off: usize, value: u64, limit_ms: u64) -> Result<(), Error> {
        let t0 = ticks_now();
        let mut last_beat = self.heartbeats();
        let mut heard = t0;
        let mut spins: usize = 0;
        while self.win.word64(off).load(Ordering::Acquire) < value {
            if self.stop.load(Ordering::Acquire) {
                return Err(Error::PairStopped);
            }
            if self.failed() {
                return Err(Error::PairLinkFailed);
            }
            let t = ticks_now();
            if limit_ms != 0 && t.wrapping_sub(t0) > limit_ms.wrapping_mul(TICKS_PER_MS) {
                return Err(Error::PairPeerSilent);
            }
            let hb = self.heartbeats();
            if hb != last_beat {
                last_beat = hb;
                heard = t;
            } else if limit_ms == 0
                && last_beat != 0
                && t.wrapping_sub(heard) > self.silent_ms.wrapping_mul(TICKS_PER_MS)
            {
                eprintln!(
                    "pair rank {}: the peer's beat stopped {} s ago (beat {}): it is gone or its link is wedged; restart both processes",
                    self.rank,
                    self.silent_ms / 1000,
                    last_beat
                );
                self.broken.store(true, Ordering::Release);
                return Err(Error::PairPeerSilent);
            }
            spins += 1;
            if spins > 200_000 {
                sleep_us(20);
            } else {
                std::hint::spin_loop();
            }
        }
        Ok(())
    }

    /// Rank 1's command wait: false once this Mac stops, `PairStopped`'s
    /// non-error outcome.
    fn wait_command(&self, cmd: u64) -> Result<bool, Error> {
        match self.reach(self.l.flags() + CMD_FLAG, cmd + 1, 0) {
            Ok(()) => Ok(true),
            Err(Error::PairStopped) => Ok(false),
            Err(e) => Err(e),
        }
    }
}

impl Drop for PairShared {
    fn drop(&mut self) {
        if let Some(ep) = self.ep.take() {
            let mut ep = ep.into_inner().unwrap_or_else(|p| p.into_inner());
            ep.deinit();
        }
    }
}

/// The service thread's state: the shared window plus the two events it
/// signals and releases.
struct Service {
    shared: Arc<PairShared>,
    posted: SharedEvent,
    landed: SharedEvent,
}

impl Service {
    /// Give up on x: release every event wait with the sentinel, so the
    /// blocked GPU resumes and the request aborts.
    ///
    /// Upstream: `pair_rows.zig:413  fail`.
    fn fail(&self, x: u32, what: &str, peer_ms: u64) {
        let s = &self.shared;
        s.broken.store(true, Ordering::Release);
        s.win
            .word32(s.l.sync() + FAILED * 4)
            .fetch_add(1, Ordering::Relaxed);
        eprintln!(
            "pair rank {}: request {} seam {} failed: {}; the link is down and stays down (posted {}, flag {}, queued {}, GPU-observed {}; deadlines {} ms post, {} ms peer): restart both processes. The blocked GPU is released with the failure sentinel",
            s.rank,
            s.round.load(Ordering::Acquire),
            x,
            what,
            self.posted.value(),
            s.win.word64(s.l.flags() + FLAG).load(Ordering::Acquire),
            s.queued.load(Ordering::Acquire),
            s.observed(),
            POST_TIMEOUT_MS,
            peer_ms
        );
        self.landed.set(SEAM_FAILED);
    }

    /// One exchange at a time: part written, relay it, peer's lands, release
    /// the GPU; every wait has a deadline.
    ///
    /// Upstream: `pair_rows.zig:423  service`.
    fn run(self) {
        raise();
        let s = &self.shared;
        let mut x: u32 = 1;
        // Ticks after which this link is no longer cold: set at the first
        // relay, when both ranks have just loaded.
        let mut cold_until: u64 = 0;
        let mut beat_at: u64 = 0;
        while !s.stop.load(Ordering::Acquire) {
            s.seam_x.store(x, Ordering::Release);
            // 1. The GPU must reach the seam: sleep while idle, spin once
            // published, fail if it never arrives.
            let mut armed: u64 = 0;
            while self.posted.value() < u64::from(x) {
                if s.stop.load(Ordering::Acquire) {
                    return;
                }
                if !reached(s.queued.load(Ordering::Acquire), x) {
                    if !s.failed()
                        && (beat_at == 0
                            || ticks_now().wrapping_sub(beat_at) > BEAT_MS * TICKS_PER_MS)
                    {
                        beat_at = ticks_now();
                        s.beat();
                    }
                    sleep_us(20);
                    continue;
                }
                if armed == 0 {
                    armed = ticks_now();
                }
                if ticks_now().wrapping_sub(armed) > POST_TIMEOUT_MS * TICKS_PER_MS {
                    self.fail(x, "this Mac's GPU never reached the seam", PEER_TIMEOUT_MS);
                    return;
                }
                std::hint::spin_loop();
            }
            // 2. Relay: part to the peer's recv slot, arrival flag in the
            // same MCDMA write, data and count together.
            let at = x as usize % JOBS;
            let n = s.bytes[at].load(Ordering::Acquire) as usize;
            if let Err(err) = s.write_signal_from(
                s.peer,
                s.l.send(x),
                s.l.recv(x),
                n,
                s.l.flags() + FLAG,
                u64::from(x),
            ) {
                eprintln!(
                    "pair rank {}: seam {} relay write failed: {}",
                    s.rank, x, err
                );
                self.fail(x, "the relay write failed", PEER_TIMEOUT_MS);
                return;
            }
            // 3. The peer's relay puts its part in our slot; its flag is
            // proof; the cold bound, then the steady one.
            if x == 1 {
                cold_until = ticks_now().wrapping_add(COLD_WINDOW_MS * TICKS_PER_MS);
            }
            let cold = cold_until != 0 && ticks_now() < cold_until;
            let budget_ms = if cold {
                COLD_PEER_TIMEOUT_MS
            } else {
                PEER_TIMEOUT_MS
            };
            let t1 = ticks_now();
            while s.win.word64(s.l.flags() + FLAG).load(Ordering::Acquire) < u64::from(x) {
                if s.stop.load(Ordering::Acquire) {
                    return;
                }
                if ticks_now().wrapping_sub(t1) > budget_ms * TICKS_PER_MS {
                    self.fail(x, "the peer's part never landed", budget_ms);
                    return;
                }
                std::hint::spin_loop();
            }
            // 4. Release the GPU: both parts are in; the event's wait is the
            // acquire that makes them visible.
            s.win
                .word32(s.l.sync() + POSTED * 4)
                .store(x, Ordering::Release);
            self.landed.set(u64::from(x));
            x = x.wrapping_add(1);
        }
    }
}

/// A two-rank pair over MCDMA: rows transfer, commands, health words and
/// limits (upstream `pair_rows.zig:96  Pair`).
pub struct Pair {
    /// The window's GPU view, dropped before the endpoint's memory.
    wbuf: Buffer,
    pipes: Pipes,
    fence: Fence,
    /// GPU -> host: seam x's part is written, relay it. Host -> GPU: the
    /// peer's part for x is in place, add it.
    posted: SharedEvent,
    landed: SharedEvent,
    thread: Option<JoinHandle<()>>,
    shared: Arc<PairShared>,
    /// Exchanges encoded so far: the same count on both Macs.
    x: u64,
    /// Commands sent (rank 0) or taken (rank 1) so far.
    cmd: u64,
}

impl Pair {
    /// Connect to the peer named in `settings_path` (speed-up mode's file),
    /// exchanges up to `bytes`, and start sending.
    ///
    /// Upstream: `pair_rows.zig:138  init` — the allocator/io arguments
    /// collapse to `fs::read` and owned strings.
    pub fn init(device: &Device, settings_path: &Path, bytes: usize) -> Result<Box<Pair>, Error> {
        let l = Layout { slot: pages(bytes) };
        let text = fs::read(settings_path)?;
        if text.len() > 1 << 20 {
            return Err(Error::SettingsTooLarge);
        }
        let s = read_settings(&text)?;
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
        // Safety: the endpoint's registered window lives in `shared`
        // beside this view and is deinitialized only after the view and
        // the no-copy Metal buffer are dropped.
        let win = unsafe { Window::borrowed(win_ptr, win_len) };
        let pipes = Pipes::load(device).map_err(|e| Error::Metal(e.to_string()))?;
        let fence = Fence::init(device).map_err(|e| Error::Metal(e.to_string()))?;
        let posted = device
            .shared_event()
            .map_err(|e| Error::Metal(e.to_string()))?;
        let landed = device
            .shared_event()
            .map_err(|e| Error::Metal(e.to_string()))?;
        let bytes: Box<[AtomicU32]> = (0..JOBS)
            .map(|_| AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let shared = Arc::new(PairShared {
            rank: s.rank,
            peer: 1 - s.rank,
            l,
            ep: Some(Mutex::new(endpoint)),
            win,
            bytes,
            queued: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            broken: AtomicBool::new(false),
            seam_x: AtomicU32::new(0),
            round: AtomicU32::new(0),
            beats: AtomicU64::new(0),
            silent_ms: PEER_SILENT_MS,
        });
        // Dropped before `shared` on every error path and on close, so the
        // GPU view never outlives the endpoint's registered memory.
        let wbuf = device
            .buffer_no_copy(win_ptr, win_len, Gpu::shared_untracked())
            .map_err(|e| Error::Metal(e.to_string()))?;
        // both Macs up before the first exchange: a word each way
        shared.signal(shared.peer, l.flags() + HELLO, 1)?;
        while shared.win.word64(l.flags() + HELLO).load(Ordering::Acquire) < 1 {
            std::hint::spin_loop();
        }
        let service = Service {
            shared: Arc::clone(&shared),
            posted: posted.clone(),
            landed: landed.clone(),
        };
        let thread = std::thread::Builder::new()
            .name("pair-rows-service".into())
            .spawn(move || service.run())
            .map_err(|_| Error::ServiceThread)?;
        Ok(Box::new(Pair {
            wbuf,
            pipes,
            fence,
            posted,
            landed,
            thread: Some(thread),
            shared,
            x: 0,
            cmd: 0,
        }))
    }

    /// Hand the last seam over without the library's whole timeout: a peer
    /// that is gone leaves nothing to deliver.
    fn flush_last(&self) {
        let now = words::now_ns();
        self.shared.set_deadline(now.saturating_add(LAST_FLUSH_NS));
        let _ = self.shared.flush();
    }

    /// Seams the host gave up on: nonzero means the run is invalid.
    pub fn gave_up(&self) -> u32 {
        self.shared.gave_up()
    }

    /// Seams the GPU itself refused after seeing FAILED: this side's own
    /// record of a failed relay.
    pub fn observed(&self) -> u32 {
        self.shared.observed()
    }

    /// The exchange the service thread is on (or the one it gave up on, if
    /// it has).
    pub fn failed_seam(&self) -> u32 {
        self.shared.failed_seam()
    }

    /// Labels a request; never a reset: after a seam failure the pair is
    /// dead (a half-written ring corrupts).
    pub fn begin_round(&self) -> u32 {
        self.shared.begin_round()
    }

    /// Where this rank's part for exchange x goes, and where the peer's
    /// lands: the relay's two addresses.
    pub fn send_offset(&self, x: u32) -> usize {
        self.shared.l.send(x)
    }

    pub fn recv_offset(&self, x: u32) -> usize {
        self.shared.l.recv(x)
    }

    /// The link is down: failed relay, dead peer, GPU never at the seam;
    /// check after every seam and command buffer.
    pub fn failed(&self) -> bool {
        self.shared.failed()
    }

    /// The peer's watchdog is alive: its last beat, a word its watchdog
    /// wrote here; silence means the peer is gone.
    pub fn heartbeats(&self) -> u64 {
        self.shared.heartbeats()
    }

    /// Tell the peer this rank's watchdog is alive; a failed signal is the
    /// peer gone, not nothing to do.
    pub fn beat(&self) {
        self.shared.beat();
    }

    /// The next exchange: take it before the producer writes, then pass the
    /// same x to stage/gather/argmax/pick.
    pub fn next_x(&self) -> u32 {
        (self.x.wrapping_add(1)) as u32
    }

    /// The exchange slot for this seam's part.
    pub fn part(&self) -> Seam {
        let x = self.next_x();
        Seam {
            x,
            r#ref: Ref {
                buf: self.wbuf.clone(),
                off: self.shared.l.send(x),
            },
        }
    }

    /// Publish x and its bytes to the service thread; x must be `part`'s,
    /// so an out-of-order one panics in release too.
    ///
    /// Upstream: `pair_rows.zig:284  queue`.
    fn queue(&mut self, x: u32, bytes: usize) {
        if x != (self.x.wrapping_add(1)) as u32 {
            panic!("pair: an exchange was encoded out of order (part() not called first)");
        }
        if bytes > self.shared.l.slot {
            panic!(
                "pair: this exchange's part does not fit the window's slot (speed-up's rows too large)"
            );
        }
        self.x += 1;
        self.shared.bytes[x as usize % JOBS].store(bytes as u32, Ordering::Relaxed);
        self.shared.queued.store(x, Ordering::Release);
    }

    /// Before `seam`: this rank's `width` columns of `rows` rows from `src`
    /// into the slot, bf16 to bf16, no arithmetic.
    ///
    /// Upstream: `pair_rows.zig:293  stage`.
    #[allow(clippy::too_many_arguments)] // upstream's shape
    pub fn stage(&self, pass: &mut Pass, x: u32, src: &Ref, rows: u32, width: u32, stride: u32) {
        if rows == 0 || width == 0 || width > stride {
            panic!("pair: stage() wants rows > 0 and a width inside the source row");
        }
        let e = pass.encoder().expect("pair: the seam's encoder is open");
        e.set_pipeline(&self.pipes.stage);
        e.set_buffer(&self.wbuf, self.shared.l.sync(), 0);
        e.set_value(
            &PairRows {
                width,
                stride,
                rank: self.shared.rank,
                x,
            },
            1,
        );
        e.set_buffer(&src.buf, src.off, 2);
        e.set_buffer(&self.wbuf, self.shared.l.send(x), 3);
        e.dispatch_groups((u64::from(rows), 1, 1), (256, 1, 1));
    }

    /// After `stage` (or the producer): relay, then pack this rank's `width`
    /// at `rank * width` and the peer's after.
    ///
    /// Upstream: `pair_rows.zig:304  gather`.
    #[allow(clippy::too_many_arguments)] // upstream's shape
    pub fn gather(
        &mut self,
        pass: &mut Pass,
        x: u32,
        mine: &Ref,
        out: &Ref,
        rows: u32,
        width: u32,
        out_stride: u32,
    ) {
        if rows == 0 || width == 0 || width as usize % ELEMS_PER_WORD != 0 {
            panic!("pair: gather() wants rows > 0 and a width that fills whole window words");
        }
        if out_stride < 2 * width {
            panic!("pair: gather()'s frame row is narrower than both halves");
        }
        if mine.buf.id() != self.wbuf.id() || mine.off != self.shared.l.send(x) {
            panic!("pair: gather()'s part is not the region part() returned");
        }
        self.queue(x, stage_bytes(rows, width));
        seam(pass, &self.fence, &self.posted, &self.landed, x);
        let e = pass.encoder().expect("pair: the seam's encoder reopens");
        e.set_pipeline(&self.pipes.gather);
        e.set_buffer(&self.wbuf, self.shared.l.sync(), 0);
        e.set_value(
            &PairRows {
                width,
                stride: out_stride,
                rank: self.shared.rank,
                x,
            },
            1,
        );
        e.set_buffer(&mine.buf, mine.off, 2);
        e.set_buffer(&self.wbuf, self.shared.l.recv(x), 3);
        e.set_buffer(&out.buf, out.off, 4);
        e.dispatch_groups((u64::from(rows), 1, 1), (256, 1, 1));
    }

    /// Each row's argmax over this rank's n fp32 logits from id lo, row
    /// stride `stride`, then the pick over both Macs'.
    ///
    /// Upstream: `pair_rows.zig:320  argmax`.
    #[allow(clippy::too_many_arguments)] // upstream's shape
    pub fn argmax(
        &mut self,
        pass: &mut Pass,
        x: u32,
        logits: &Ref,
        stride: u32,
        lo: u32,
        n: u32,
        rows: u32,
        picks: &Ref,
    ) {
        self.argmax_width(pass, x, logits, stride, lo, n, rows, picks, 0);
    }

    /// The same seam over bf16 logits: one kernel, `dims.w` selects the
    /// load width.
    #[allow(clippy::too_many_arguments)] // upstream's shape
    pub fn argmax_bf16(
        &mut self,
        pass: &mut Pass,
        x: u32,
        logits: &Ref,
        stride: u32,
        lo: u32,
        n: u32,
        rows: u32,
        picks: &Ref,
    ) {
        self.argmax_width(pass, x, logits, stride, lo, n, rows, picks, 1);
    }

    /// `dtype` 0 is fp32 logits, 1 is bf16; the exchange is (fp32 value, id)
    /// either way, so pair_pick is one path.
    #[allow(clippy::too_many_arguments)] // upstream's shape
    fn argmax_width(
        &mut self,
        pass: &mut Pass,
        x: u32,
        logits: &Ref,
        stride: u32,
        lo: u32,
        n: u32,
        rows: u32,
        picks: &Ref,
        dtype: u32,
    ) {
        if rows == 0 || n == 0 {
            panic!("pair: argmax() wants rows > 0 and n > 0");
        }
        self.queue(x, pick_bytes(rows));
        {
            let e = pass.encoder().expect("pair: the seam's encoder is open");
            e.set_pipeline(&self.pipes.argmax);
            e.set_buffer(&logits.buf, logits.off, 0);
            e.set_value(&[stride, lo, n, dtype], 1);
            e.set_buffer(&self.wbuf, self.shared.l.send(x), 2);
            e.dispatch_groups((u64::from(rows), 1, 1), (1024, 1, 1));
        }
        // the encoder boundary orders the argmax before the part is relayed
        seam(pass, &self.fence, &self.posted, &self.landed, x);
        let e = pass.encoder().expect("pair: the seam's encoder reopens");
        e.set_pipeline(&self.pipes.pick);
        e.set_buffer(&self.wbuf, self.shared.l.sync(), 0);
        e.set_value(&[rows, x], 1);
        e.set_buffer(&self.wbuf, self.shared.l.send(x), 2);
        e.set_buffer(&self.wbuf, self.shared.l.recv(x), 3);
        e.set_buffer(&picks.buf, picks.off, 4);
        e.dispatch_groups((1, 1, 1), (32, 1, 1));
    }

    /// Rank 0: command `kind` (never 0, which ends rank 1's loop) and its
    /// words, once rank 1 took the one before.
    ///
    /// Upstream: `pair_rows.zig:349  send`.
    pub fn send(&mut self, kind: u32, words: &[u32]) -> Result<(), Error> {
        if self.shared.rank != 0 {
            return Err(Error::FollowsPeer);
        }
        if words.len() > COMMAND_WORDS {
            return Err(Error::CommandTooLong);
        }
        raise();
        self.shared.reach(
            self.shared.l.flags() + CMD_ACK,
            self.cmd,
            CMD_ACK_TIMEOUT_MS,
        )?;
        self.cmd += 1;
        let head = [kind, words.len() as u32];
        let out = self.shared.l.cmd_out();
        self.shared.win.write_u32s(out, &head);
        self.shared.win.write_u32s(out + 8, words);
        self.shared.write_signal_from(
            self.shared.peer,
            out,
            self.shared.l.cmd_in(),
            8 + 4 * words.len(),
            self.shared.l.flags() + CMD_FLAG,
            self.cmd,
        )
    }

    /// Rank 1: rank 0's next command's words into `out` and its kind; null
    /// once rank 0 is done or this Mac stops.
    ///
    /// Upstream: `pair_rows.zig:363  next`.
    pub fn next(&mut self, out: &mut Vec<u32>) -> Result<Option<u32>, Error> {
        raise();
        if !self.shared.wait_command(self.cmd)? {
            return Ok(None);
        }
        self.cmd += 1;
        let in_off = self.shared.l.cmd_in();
        let w = self.shared.window();
        let head1 = w.read_u32(in_off + 4);
        if head1 as usize > COMMAND_WORDS {
            return Err(Error::CommandOutOfStep);
        }
        w.read_u32s_into(in_off + 8, head1 as usize, out);
        let kind = w.read_u32(in_off);
        self.shared
            .signal(self.shared.peer, self.shared.l.flags() + CMD_ACK, self.cmd)?;
        if kind == 0 { Ok(None) } else { Ok(Some(kind)) }
    }

    /// Both Macs loaded before the first command: a word each way, each
    /// waited for with the load's bound.
    pub fn ready(&self) -> Result<(), Error> {
        self.shared
            .signal(self.shared.peer, self.shared.l.flags() + READY, 1)?;
        self.shared
            .reach(self.shared.l.flags() + READY, 1, READY_TIMEOUT_MS)
    }

    /// This Mac's command wait ends (rank 1 at close).
    pub fn stop_following(&self) {
        self.shared.stop_following();
    }

    /// Upstream's explicit close (the port's Drop sends the goodbye, joins
    /// the service thread, flushes and releases the window's handles).
    pub fn deinit(self: Box<Pair>) {
        drop(self);
    }
}

impl Drop for Pair {
    fn drop(&mut self) {
        if self.shared.rank == 0 && !self.shared.failed() {
            let _ = self.send(0, &[]);
        }
        self.shared.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        if !self.shared.failed() {
            self.flush_last();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::pair_rows_layout::{CMD_BYTES, PAGE, Slot, slot_of};

    /// Upstream: `pair_rows.zig:471  test "the window's regions do not
    /// overlap and its words sit on their pages"`.
    #[test]
    fn the_windows_regions_do_not_overlap_and_its_words_sit_on_their_pages() {
        let l = Layout {
            slot: pages(stage_bytes(256, 6144)),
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

    /// Upstream: `pair_rows.zig:479  test "the parity ring alternates and
    /// one sentinel releases every exchange"`.
    #[test]
    fn the_parity_ring_alternates_and_one_sentinel_releases_every_exchange() {
        assert_eq!(slot_of(1), Slot::B);
        assert_eq!(slot_of(2), Slot::A);
        assert_eq!(slot_of(3), Slot::B);
        let l = Layout {
            slot: pages(stage_bytes(16, 5120)),
        };
        assert_eq!(l.recv(1), l.slot);
        assert_eq!(l.recv(2), 0);
        assert_eq!(l.send(2), 2 * l.slot + PAGE);
        assert_eq!(pages(stage_bytes(16, 5120)), l.slot);
        assert!(SEAM_FAILED > u64::from(u32::MAX));
    }

    /// A bare pair over a plain window: its command wait only, with no
    /// link, device, events or service thread (upstream `pair_rows.zig:488
    /// bare`).
    fn bare(l: Layout, silent_ms: u64) -> Arc<PairShared> {
        Arc::new(PairShared {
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
            broken: AtomicBool::new(false),
            seam_x: AtomicU32::new(0),
            round: AtomicU32::new(0),
            beats: AtomicU64::new(0),
            silent_ms,
        })
    }

    /// Upstream: `pair_rows.zig:492  test "rank 1's command wait ends by
    /// name once a beating peer goes silent, and waits on while it beats"`.
    #[test]
    fn rank_ones_command_wait_ends_by_name_once_a_beating_peer_goes_silent_and_waits_on_while_it_beats()
     {
        let l = Layout { slot: PAGE };
        let silent = bare(l, 200);
        silent
            .win
            .word64(l.flags() + BEAT)
            .store(3, Ordering::Release);
        assert!(matches!(silent.wait_command(0), Err(Error::PairPeerSilent)));
        assert!(silent.failed());
        let idle = bare(l, 200);
        let beats = Arc::clone(&idle);
        let t = std::thread::spawn(move || {
            let mut n: u64 = 4;
            while n < 204 {
                beats
                    .win
                    .word64(l.flags() + BEAT)
                    .store(n, Ordering::Release);
                std::thread::sleep(Duration::from_millis(5));
                n += 1;
            }
            beats.stop_following();
        });
        assert!(!idle.wait_command(0).unwrap());
        t.join().unwrap();
        assert!(!idle.failed());
    }

    /// The settings parse carries the link's path MTU and kind, and refuses
    /// any other (the tp_settings walk pair_rows.init relies on).
    #[test]
    fn the_settings_carry_the_links_mtu_and_kind_and_refuse_other_values() {
        let s = read_settings(
            br#"{"rank":0,"library":"/opt/mcdma/libmcdma-fabric.dylib","links":[{"peer":1,"device":"rdma_mcrdma0","via":"en0/192.0.2.2","port":7490,"name":"pair","gid":0,"mtu":1024,"kind":"cx5"}]}"#,
        )
        .unwrap();
        assert_eq!(s.links[0].mtu, 1024);
        assert_eq!(s.links[0].kind, Some(LinkKind::Cx5));
        assert_eq!(s.links[0].gid, 0);
        for bad in [
            "\"mtu\":1500",
            "\"mtu\":\"1024\"",
            "\"kind\":\"x\"",
            "\"kind\":2",
            "\"kind\":\"nccl\"",
        ] {
            let json = format!(
                "{{\"rank\":0,\"library\":\"/opt/mcdma/libmcdma-fabric.dylib\",\"links\":[{{\"peer\":1,\"name\":\"pair\",\"device\":\"rdma_mcrdma0\",\"via\":\"en0/192.0.2.2\",\"port\":7490,{bad}}}]}}"
            );
            assert!(
                matches!(read_settings(json.as_bytes()), Err(Error::BadTpSettings)),
                "{bad}"
            );
        }
    }

    /// The four-device settings, N-device vias and defaults pin (the
    /// tp_settings walk that feeds pair_rows.init).
    #[test]
    fn the_settings_parse_four_devices_vias_ports_and_link_defaults() {
        let s = read_settings(
            br#"{"rank":0,"library":"/opt/mcdma/libmcdma-fabric.dylib","links":[{"peer":1,"devices":["rdma_en4","rdma_en3","rdma_en2","rdma_en13"],"via":"en4/192.0.2.2","ports":[7400,7410,7420,7430],"peer_ports":[7500,7510,7520,7530],"name":"pair"}]}"#,
        )
        .unwrap();
        assert_eq!("rdma_en4+rdma_en3+rdma_en2+rdma_en13", s.links[0].device);
        assert_eq!(-1, s.links[0].gid);
        assert_eq!(&[7400u16, 7410, 7420, 7430], &s.links[0].ports[..]);
        assert_eq!(&[7500u16, 7510, 7520, 7530], &s.links[0].peer_ports[..]);
        for bad in [
            "\"devices\":[\"a\",\"a\"],\"via\":\"en4/192.0.2.2\",\"port\":7400",
            "\"devices\":[\"a\",\"b\",\"c\"],\"vias\":[\"en3\",\"en4\"],\"port\":7400",
            "\"devices\":[\"a\",\"b\",\"c\"],\"via\":\"en4\",\"ports\":[7400,7410]",
            "\"devices\":[\"a\",\"b\"],\"via\":\"en4\",\"ports\":[7400,7400]",
            "\"device\":\"a+b\",\"via\":\"en4\",\"port\":65535",
        ] {
            let json = format!(
                "{{\"rank\":0,\"library\":\"/opt/mcdma/libmcdma-fabric.dylib\",\"links\":[{{\"peer\":1,\"name\":\"pair\",{bad}}}]}}"
            );
            assert!(
                matches!(read_settings(json.as_bytes()), Err(Error::BadTpSettings)),
                "{bad}"
            );
        }
        let s = read_settings(
            br#"{"rank":1,"library":"/opt/mcdma/libmcdma-fabric.dylib","links":[{"peer":0,"device":"rdma_en4+rdma_en3","via":"en4/192.0.2.2+en3/198.51.100.2","port":7490,"name":"tffntp"}]}"#,
        )
        .unwrap();
        assert_eq!(1, s.rank);
        assert_eq!(7490, s.links[0].port);
        assert_eq!(0, s.links[0].peer_port);
        assert_eq!(1, s.links[0].gid);
        assert_eq!(4096, s.links[0].mtu);
        assert_eq!(None, s.links[0].kind);
        assert!(matches!(
            read_settings(br#"{"rank":1.5,"library":"x","links":[]}"#),
            Err(Error::BadTpSettings)
        ));
    }

    /// The Metal seam source is present byte-for-byte in the core kernel
    /// directory (the pair's four kernel names).
    #[test]
    fn the_pair_kernel_source_has_the_four_launches() {
        let src = tensorfold_core::pair_rows_loopback::SOURCE;
        for name in ["pair_stage", "pair_gather", "pair_argmax", "pair_pick"] {
            assert!(src.contains(name), "{name}");
        }
    }
}
