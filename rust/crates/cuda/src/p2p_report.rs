//! Multi-rank P2P startup diagnostics: NVML and CUDA peer capability, NCCL's
//! transport, versions; never a failure.
//!
//! Port of `zig/src/cuda/p2p_report.zig` (346 lines): the report's facts,
//! formatting, warnings, NCCL log capture session and compact JSON. The
//! device probe's timed all-gather and dynamic library opening stay with the
//! recorded device walks.

use crate::p2p_cuda;
use crate::p2p_nccl_log as ncclog;
use crate::p2p_nvml;
use crate::p2p_probe;
use std::ffi::c_int;
use std::sync::Mutex;

/// TENSORFOLD_P2P_DIAGNOSTICS=0 turns the report (and its NCCL log capture)
/// off.
///
/// Upstream: `p2p_report.zig:10  pub const off_variable`.
pub const OFF_VARIABLE: &str = "TENSORFOLD_P2P_DIAGNOSTICS";

/// The settings that change how ranks on one host reach each other, reported
/// when set.
///
/// Upstream: `p2p_report.zig:13  pub const settings`.
pub const SETTINGS: [&str; 7] = [
    "NCCL_P2P_DISABLE",
    "NCCL_P2P_LEVEL",
    "NCCL_P2P_READ_ENABLE",
    "NCCL_SHM_DISABLE",
    "NCCL_ALGO",
    "NCCL_PROTO",
    "CUDA_VISIBLE_DEVICES",
];

/// Upstream: `p2p_report.zig:15  pub const Level`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Info,
    Warn,
}

/// Upstream: `p2p_report.zig:16  pub const Sink`.
pub type Sink = fn(Level, &str);

fn log_sink(level: Level, line: &str) {
    match level {
        Level::Info => eprintln!("info: {line}"),
        Level::Warn => eprintln!("warn: {line}"),
    }
}

/// What NCCL's log said about this rank's connections, or why it says
/// nothing.
///
/// Upstream: `p2p_report.zig:26  pub const Transport`.
#[derive(Clone, Debug, PartialEq)]
pub enum Transport {
    Later,
    NotReported,
    User,
    Unavailable,
    Links(ncclog::Summary),
}

/// Upstream: `p2p_report.zig:28  pub const ProbeOutcome`.
#[derive(Clone, Debug, PartialEq)]
pub enum ProbeOutcome {
    Done(p2p_probe::Result),
    Failed(String),
}

/// Upstream: `p2p_report.zig:30  pub const Facts`.
pub struct Facts<'a> {
    pub rank: u32,
    pub world: u32,
    pub env: &'a dyn ncclog::Env,
    pub nccl_version: Option<c_int>,
    pub host: Option<&'a p2p_nvml::Survey>,
    pub cuda: Option<&'a p2p_cuda::Survey>,
    pub transport: Transport,
    pub probe: Option<ProbeOutcome>,
}

/// One rank's diagnostics from just before its first NCCL call to the report
/// after init.
///
/// Upstream: `p2p_report.zig:42  pub const Session`.
pub struct Session<'a> {
    pub rank: u32,
    pub world: u32,
    pub active: bool,
    pub env: &'a dyn ncclog::Env,
    pub sink: Sink,
    pub capture: ncclog::Capture,
    pub early_reported: bool,
    pub transport_reported: bool,
}

impl Session<'_> {
    /// Defer it at the call site: a failed init still hands NCCL_DEBUG* back
    /// and removes the log; else a no-op.
    ///
    /// Upstream: `p2p_report.zig:54  pub fn end`.
    pub fn end(&mut self) {
        self.capture.restore(self.env);
        self.capture.remove();
        self.active = false;
    }
}

/// Call before this rank's first NCCL call: one rank, or
/// TENSORFOLD_P2P_DIAGNOSTICS=0, does nothing at all.
///
/// Upstream: `p2p_report.zig:60  pub fn begin`.
pub fn begin(rank: usize, world: usize) -> Session<'static> {
    begin_with(&ncclog::PROCESS, log_sink, rank, world)
}

/// Upstream: `p2p_report.zig:64  pub fn beginWith`.
pub fn begin_with<'a>(
    env: &'a dyn ncclog::Env,
    sink: Sink,
    rank: usize,
    world: usize,
) -> Session<'a> {
    let inactive = || Session {
        rank: 0,
        world: 1,
        active: false,
        env,
        sink,
        capture: ncclog::Capture::default(),
        early_reported: false,
        transport_reported: false,
    };
    if world < 2 {
        return inactive();
    }
    if let Some(v) = env.get(OFF_VARIABLE) {
        if v == "0" {
            return inactive();
        }
    }
    let capture = ncclog::Capture::begin(env);
    let session = Session {
        rank: rank as u32,
        world: world as u32,
        active: true,
        env,
        sink,
        capture,
        early_reported: false,
        transport_reported: false,
    };
    if session.capture.state() == ncclog::State::On {
        if let Some(p) = session.capture.path() {
            sink(
                Level::Info,
                &format!(
                    "p2p: rank {rank} of {world}: NCCL's init log is at {p} until startup diagnostics finish; if this rank stops before then, that file holds NCCL's last lines"
                ),
            );
        }
    }
    session
}

/// Upstream: `p2p_report.zig:77  pub const After`.
#[derive(Clone, Debug, Default)]
pub struct After {
    /// The NCCL version from `ncclGetVersion`, when readable.
    pub nccl_version: Option<c_int>,
    /// A later `ready` (tp_watch.ready or the group's close) reports the
    /// transport if init logged none.
    pub later: bool,
    /// The opt-in probe's already-run outcome (device execution is skipped;
    /// callers may supply one).
    pub probe: Option<ProbeOutcome>,
}

/// GLM reports capabilities before its first peer transfer; keep capture and
/// optional probe at their old lifetime.
///
/// Upstream: `p2p_report.zig:88  pub fn beforePeers`.
pub fn before_peers(
    s: &mut Session<'_>,
    a: After,
    nvml_api: Option<&p2p_nvml::Api>,
    cuda_api: Option<&p2p_cuda::Api>,
) {
    before_peers_with(s, a, nvml_api, cuda_api);
}

/// Upstream: `p2p_report.zig:96  pub fn beforePeersWith`.
pub fn before_peers_with(
    s: &mut Session<'_>,
    a: After,
    nvml_api: Option<&p2p_nvml::Api>,
    cuda_api: Option<&p2p_cuda::Api>,
) {
    if !s.active || s.early_reported {
        return;
    }
    s.early_reported = true;
    let transport = peek(&s.capture, s.rank, a.later);
    s.transport_reported = !matches!(transport, Transport::Later);
    describe(s, &a, nvml_api, cuda_api, transport, None);
}

/// After this rank's NCCL init: restores NCCL_DEBUG*, runs the opt-in probe,
/// then logs the report.
///
/// Upstream: `p2p_report.zig:104  pub fn afterInit`.
pub fn after_init(
    s: &mut Session<'_>,
    a: After,
    nvml_api: Option<&p2p_nvml::Api>,
    cuda_api: Option<&p2p_cuda::Api>,
) {
    after_init_with(s, a, nvml_api, cuda_api);
}

/// Upstream: `p2p_report.zig:112  pub fn afterInitWith`.
pub fn after_init_with(
    s: &mut Session<'_>,
    a: After,
    nvml_api: Option<&p2p_nvml::Api>,
    cuda_api: Option<&p2p_cuda::Api>,
) {
    if !s.active {
        return;
    }
    s.active = false;
    s.capture.restore(s.env);
    let transport = take(&mut s.capture, s.rank, s.world, s.sink, a.later);
    if !s.early_reported {
        return describe(s, &a, nvml_api, cuda_api, transport, a.probe.clone());
    }
    let mut text = String::new();
    if !s.transport_reported {
        transport_line(&mut text, &transport);
    }
    probe_info(&mut text, a.probe.as_ref());
    lines(s.sink, Level::Info, &text);
    text.clear();
    probe_warnings(&mut text, a.probe.as_ref());
    lines(s.sink, Level::Warn, &text);
}

fn describe(
    s: &Session<'_>,
    a: &After,
    nvml_api: Option<&p2p_nvml::Api>,
    cuda_api: Option<&p2p_cuda::Api>,
    transport: Transport,
    outcome: Option<ProbeOutcome>,
) {
    let mut cs = p2p_cuda::Survey::default();
    if let Some(api) = cuda_api {
        p2p_cuda::survey(api, &mut cs);
    }
    let mut ns = p2p_nvml::Survey::default();
    let mut none: [p2p_nvml::Pair; 0] = [];
    if let Some(api) = nvml_api {
        p2p_nvml::survey(
            api,
            cs.current().and_then(|d| d.key),
            &mut ns,
            &mut none,
        );
    }
    let f = Facts {
        rank: s.rank,
        world: s.world,
        env: s.env,
        nccl_version: a.nccl_version,
        host: nvml_api.map(|_| &ns),
        cuda: cuda_api.map(|_| &cs),
        transport,
        probe: outcome,
    };
    emit(s.sink, &f);
}

struct Pending {
    capture: ncclog::Capture,
    rank: u32,
    world: u32,
    sink: Sink,
}

static PENDING: Mutex<Option<Pending>> = Mutex::new(None);

fn peek(c: &ncclog::Capture, rank: u32, later: bool) -> Transport {
    match c.state() {
        ncclog::State::User => Transport::User,
        ncclog::State::Unavailable => Transport::Unavailable,
        ncclog::State::Off => Transport::NotReported,
        ncclog::State::On => {
            let mut buf = vec![0u8; 1 << 20];
            let found = ncclog::parse(c.read(&mut buf), rank);
            if found.count() > 0 {
                Transport::Links(found)
            } else if later {
                Transport::Later
            } else {
                Transport::NotReported
            }
        }
    }
}

fn take(
    c: &mut ncclog::Capture,
    rank: u32,
    world: u32,
    sink: Sink,
    later: bool,
) -> Transport {
    match c.state() {
        ncclog::State::User => return Transport::User,
        ncclog::State::Unavailable => return Transport::Unavailable,
        ncclog::State::Off => return Transport::NotReported,
        ncclog::State::On => {}
    }
    let mut buf = vec![0u8; 1 << 20];
    let found = ncclog::parse(c.read(&mut buf), rank);
    let pending_empty = PENDING.lock().map(|p| p.is_none()).unwrap_or(false);
    if found.count() == 0 && later && pending_empty {
        if let Ok(mut p) = PENDING.lock() {
            *p = Some(Pending {
                capture: c.clone(),
                rank,
                world,
                sink,
            });
        }
        c.state = Some(ncclog::State::Off);
        return Transport::Later;
    }
    c.remove();
    if found.count() > 0 {
        Transport::Links(found)
    } else {
        Transport::NotReported
    }
}

/// The deferred transport line once the ranks have exchanged
/// (tp_watch.ready, or the group's close at the latest).
///
/// Upstream: `p2p_report.zig:180  pub fn ready`.
pub fn ready() {
    let taken = PENDING.lock().ok().and_then(|mut p| p.take());
    let Some(mut p) = taken else {
        return;
    };
    let t = take(&mut p.capture, p.rank, p.world, p.sink, false);
    let mut text = String::new();
    transport_line(&mut text, &t);
    lines(p.sink, Level::Info, &text);
}

fn emit(sink: Sink, f: &Facts<'_>) {
    let text = info(f);
    lines(sink, Level::Info, &text);
    let text = warnings(f);
    lines(sink, Level::Warn, &text);
}

fn lines(sink: Sink, level: Level, text: &str) {
    for line in text.split('\n') {
        if !line.is_empty() {
            sink(level, line);
        }
    }
}

fn yes(v: Option<c_int>) -> &'static str {
    match v {
        Some(x) => {
            if x != 0 {
                "yes"
            } else {
                "no"
            }
        }
        None => "?",
    }
}

fn named(v: Option<c_int>, f: fn(c_int) -> &'static str) -> &'static str {
    match v {
        Some(x) => f(x),
        None => "?",
    }
}

/// The report's facts, one line each: this rank's GPU and versions, each
/// other GPU, peer access, settings, NCCL.
///
/// Upstream: `p2p_report.zig:238  pub fn info`.
pub fn info(f: &Facts<'_>) -> String {
    let mut out = String::new();
    let mine = f
        .host
        .and_then(|h| h.mine.map(|m| h.gpus[m]));
    let cur = f.cuda.and_then(|c| c.current());
    out.push_str(&format!("p2p: rank {} of {}", f.rank, f.world));
    if let Some(g) = mine {
        out.push_str(&format!(
            ": GPU {} {} ({})",
            g.index,
            g.name.as_str(),
            g.bus.as_str()
        ));
    } else if let Some(d) = cur {
        out.push_str(&format!(
            ": CUDA device {} {} ({})",
            d.ordinal,
            d.name.as_str(),
            d.bus.as_str()
        ));
    }
    out.push_str("; driver ");
    if let Some(host) = f.host {
        if !host.driver.slice().is_empty() {
            out.push_str(&host.driver.as_str());
        } else {
            out.push('?');
        }
    } else {
        out.push('?');
    }
    if let Some(c) = f.cuda {
        if let Some(v) = c.driver_api {
            out.push_str(&format!(
                ", CUDA driver API {}.{}",
                v / 1000,
                (v % 1000) / 10
            ));
        }
    }
    if let Some(v) = f.nccl_version {
        out.push_str(&format!(
            ", NCCL {}.{}.{}",
            v / 10000,
            (v / 100) % 100,
            v % 100
        ));
    }
    out.push('\n');
    if let Some(h) = f.host {
        if let Some(what) = h.failed {
            out.push_str(&format!(
                "p2p: NVML {what} failed ({}): P2P status and PCIe paths not checked\n",
                h.code
            ));
        }
        if h.failed.is_none() && h.mine.is_none() {
            out.push_str(
                "p2p: NVML lists no GPU on this rank's bus: P2P status not checked\n",
            );
        }
        if let Some(m) = h.mine {
            for (i, g) in h.list().iter().enumerate() {
                if i == m {
                    continue;
                }
                out.push_str(&format!(
                    "p2p: GPU {} {} ({}): P2P read {}, write {}, path {}",
                    g.index,
                    g.name.as_str(),
                    g.bus.as_str(),
                    named(g.read, p2p_nvml::status_name),
                    named(g.write, p2p_nvml::status_name),
                    named(g.path, p2p_nvml::level_name)
                ));
                if let Some(c) = f.cuda {
                    if let Some(d) = c.on_bus(g.key) {
                        cuda_peer(&mut out, d);
                    }
                }
                out.push('\n');
            }
        }
    } else {
        out.push_str("p2p: NVML (libnvidia-ml.so.1) not found: P2P status and PCIe paths not checked\n");
    }
    if f.host.is_none() || f.host.and_then(|h| h.mine).is_none() {
        if let Some(c) = f.cuda {
            if let Some(m) = c.mine {
                for (i, d) in c.list().iter().enumerate() {
                    if i == m {
                        continue;
                    }
                    out.push_str(&format!(
                        "p2p: CUDA device {} {} ({})",
                        d.ordinal,
                        d.name.as_str(),
                        d.bus.as_str()
                    ));
                    cuda_peer(&mut out, d);
                    out.push('\n');
                }
            }
        }
    }
    out.push_str("p2p: peer access: TensorFold enables none itself (no cuCtxEnablePeerAccess); NCCL sets up its own peers\n");
    let mut first = true;
    for s in SETTINGS {
        if let Some(v) = f.env.get(s) {
            out.push_str(&format!(
                "{}{s}={v}",
                if first { "p2p: set: " } else { ", " }
            ));
            first = false;
        }
    }
    if !first {
        out.push('\n');
    }
    transport_line(&mut out, &f.transport);
    probe_info(&mut out, f.probe.as_ref());
    out
}

fn probe_info(out: &mut String, outcome: Option<&ProbeOutcome>) {
    if let Some(ProbeOutcome::Done(r)) = outcome {
        out.push_str(&format!(
            "p2p: probe: all-gather of {} MiB a rank in {:.2} ms, bus bandwidth {:.1} GB/s\n",
            p2p_probe::BYTES_PER_RANK >> 20,
            r.ms,
            r.bus_gbps
        ));
    }
}

fn probe_warnings(out: &mut String, outcome: Option<&ProbeOutcome>) {
    if let Some(ProbeOutcome::Failed(err)) = outcome {
        out.push_str(&format!(
            "p2p: probe failed ({err}); startup continues without its figure\n"
        ));
    }
}

fn cuda_peer(out: &mut String, d: &p2p_cuda::Dev) {
    out.push_str(&format!(
        "; CUDA peer access {}, native atomics {}",
        yes(d.can_access),
        yes(d.atomics)
    ));
    if let Some(r) = d.performance_rank {
        out.push_str(&format!(", performance rank {r}"));
    }
}

fn transport_line(out: &mut String, t: &Transport) {
    match t {
        Transport::Later => {}
        Transport::Links(s) => {
            out.push_str("p2p: NCCL transport (this rank's connections): ");
            out.push_str(&ncclog::render(s));
            out.push('\n');
        }
        Transport::NotReported => out.push_str(
            "p2p: NCCL transport not reported: NCCL logged no connection by then (it connects on first use unless NCCL_RUNTIME_CONNECT=0)\n",
        ),
        Transport::User => out.push_str(
            "p2p: NCCL transport not captured: NCCL_DEBUG, NCCL_DEBUG_SUBSYS or NCCL_DEBUG_FILE is set, so NCCL logs as the user asked\n",
        ),
        Transport::Unavailable => out.push_str(
            "p2p: NCCL transport not captured: no private temporary directory for NCCL's log\n",
        ),
    }
}

/// What an NVML P2P status means (its NVML name) and where the user could
/// look; no setting is recommended.
///
/// Upstream: `p2p_report.zig:304  pub fn meaning`.
pub fn meaning(s: c_int) -> &'static str {
    match s {
        1 => "the chipset does not support P2P between these GPUs; check the platform's PCIe chipset and `nvidia-smi topo -p2p rw`",
        2 => "the GPU does not support P2P; check this GPU model's P2P support and `nvidia-smi topo -p2p rw`",
        3 => "the I/O hub (PCIe) topology between these GPUs does not support P2P; `nvidia-smi topo -m` shows their path",
        4 => "a driver registry setting disables P2P; check the NVIDIA driver's registry settings (RegistryDwords in /proc/driver/nvidia/params)",
        5 => "P2P is not supported between these GPUs; `nvidia-smi topo -p2p rw` shows the driver's view",
        6 => "NVML could not determine P2P support; `nvidia-smi topo -p2p rw` shows the driver's view",
        _ => "NVML returned a status this build does not know; `nvidia-smi topo -p2p rw` shows the driver's view",
    }
}

/// One line per problem, each naming what NVML or CUDA reported and what the
/// user could check.
///
/// Upstream: `p2p_report.zig:318  pub fn warnings`.
pub fn warnings(f: &Facts<'_>) -> String {
    let mut out = String::new();
    probe_warnings(&mut out, f.probe.as_ref());
    let Some(h) = f.host else {
        cuda_warnings(&mut out, f, None);
        return out;
    };
    let Some(m) = h.mine else {
        cuda_warnings(&mut out, f, None);
        return out;
    };
    let me = h.gpus[m].index;
    for (i, g) in h.list().iter().enumerate() {
        if i == m {
            continue;
        }
        if let Some(s) = g.read {
            if g.read == g.write && s != 0 {
                out.push_str(&format!(
                    "p2p: GPU {me} -> GPU {}: NVML P2P read and write {}: {}\n",
                    g.index,
                    p2p_nvml::status_name(s),
                    meaning(s)
                ));
                continue;
            }
        }
        for (name, value) in [("read", g.read), ("write", g.write)] {
            if let Some(s) = value {
                if s != 0 {
                    out.push_str(&format!(
                        "p2p: GPU {me} -> GPU {}: NVML P2P {name} {}: {}\n",
                        g.index,
                        p2p_nvml::status_name(s),
                        meaning(s)
                    ));
                }
            }
        }
    }
    cuda_warnings(&mut out, f, Some(h));
    out
}

fn cuda_warnings(out: &mut String, f: &Facts<'_>, h: Option<&p2p_nvml::Survey>) {
    let Some(c) = f.cuda else {
        return;
    };
    let Some(m) = c.mine else {
        return;
    };
    for (i, d) in c.list().iter().enumerate() {
        if i == m {
            continue;
        }
        if d.can_access == Some(0) {
            let why = if h.and_then(|h| h.mine).is_some() {
                "the NVML status above names NVML's reason"
            } else {
                "`nvidia-smi topo -p2p rw` shows the driver's view"
            };
            out.push_str(&format!(
                "p2p: CUDA device {} -> {}: cuDeviceCanAccessPeer reports no peer access; {why}\n",
                c.devs[m].ordinal, d.ordinal
            ));
        }
    }
}

/// `capabilities --json`'s "p2p": the driver, NVML's GPUs and every pair,
/// only on a host with two or more GPUs.
///
/// Upstream: `p2p_report.zig:332  pub fn compact` / `compactWith`.
pub fn compact_with(api: &p2p_nvml::Api) -> Option<String> {
    const ALL: usize = p2p_nvml::MAX_GPUS * (p2p_nvml::MAX_GPUS - 1) / 2;
    let mut s = p2p_nvml::Survey::default();
    let mut all = [p2p_nvml::Pair::default(); ALL];
    p2p_nvml::survey(api, None, &mut s, &mut all);
    if s.failed.is_some() || s.gpus.len() < 2 {
        return None;
    }
    let gpus: Vec<serde_json::Value> = s
        .list()
        .iter()
        .map(|g| {
            serde_json::json!({
                "index": g.index,
                "name": g.name.as_str(),
                "bus": g.bus.as_str(),
            })
        })
        .collect();
    let pairs: Vec<serde_json::Value> = all[..s.pair_count]
        .iter()
        .map(|p| {
            serde_json::json!({
                "gpus": [p.a, p.b],
                "read": p.read.map(p2p_nvml::status_name),
                "write": p.write.map(p2p_nvml::status_name),
                "path": p.path.map(p2p_nvml::level_name),
            })
        })
        .collect();
    let doc = serde_json::json!({
        "driver": s.driver.as_str(),
        "gpus": gpus,
        "pairs": pairs,
    });
    serde_json::to_string(&doc).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p2p_cuda::{self, ATTR_PERFORMANCE_RANK};
    use crate::p2p_nccl_log::Env;
    use crate::p2p_nvml::{CAPS_READ, Device, PciInfo};
    use std::cell::{Cell, RefCell};
    use std::ffi::c_uint;

    const NVML_BUSES: [&[u8]; 4] = [
        b"00000000:01:00.0",
        b"00000000:C1:00.0",
        b"00000000:41:00.0",
        b"00000000:81:00.0",
    ];
    const CUDA_BUSES: [&[u8]; 4] = [
        b"0000:01:00.0",
        b"0000:C1:00.0",
        b"0000:41:00.0",
        b"0000:81:00.0",
    ];

    fn fill(buf: *mut u8, len: c_uint, text: &[u8]) {
        let len = len as usize;
        if len == 0 {
            return;
        }
        let n = text.len().min(len - 1);
        // SAFETY: the test passes a valid buffer of `len` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(text.as_ptr(), buf, n);
            *buf.add(n) = 0;
        }
    }

    #[derive(Clone, Copy)]
    struct NvmlState {
        init_result: c_int,
        count: c_uint,
        read: c_int,
        write: c_int,
        path: c_int,
    }

    impl Default for NvmlState {
        fn default() -> NvmlState {
            NvmlState {
                init_result: 0,
                count: 2,
                read: 0,
                write: 0,
                path: 30,
            }
        }
    }

    thread_local! {
        static NVML_STATE: RefCell<NvmlState> = RefCell::new(NvmlState::default());
        static CUDA_STATE: RefCell<CudaState> = RefCell::new(CudaState::default());
        static LINES: RefCell<String> = const { RefCell::new(String::new()) };
        static WARNS: Cell<usize> = const { Cell::new(0) };
    }

    fn nvml_reset() {
        NVML_STATE.with(|s| *s.borrow_mut() = NvmlState::default());
    }

    fn nvml_set(f: impl FnOnce(&mut NvmlState)) {
        NVML_STATE.with(|s| f(&mut s.borrow_mut()));
    }

    unsafe extern "C" fn nvml_init() -> c_int {
        NVML_STATE.with(|s| s.borrow().init_result)
    }
    unsafe extern "C" fn nvml_shutdown() -> c_int {
        0
    }
    unsafe extern "C" fn nvml_driver(buf: *mut u8, len: c_uint) -> c_int {
        fill(buf, len, b"580.65.06");
        0
    }
    unsafe extern "C" fn nvml_get_count(n: *mut c_uint) -> c_int {
        let count = NVML_STATE.with(|s| s.borrow().count);
        // SAFETY: valid out-pointer from the caller.
        unsafe { *n = count };
        0
    }
    unsafe extern "C" fn nvml_by_index(i: c_uint, d: *mut Device) -> c_int {
        // SAFETY: valid out-pointer from the caller.
        unsafe { *d = (i + 1) as usize as Device };
        0
    }
    unsafe extern "C" fn nvml_name(_: Device, buf: *mut u8, len: c_uint) -> c_int {
        fill(buf, len, b"NVIDIA RTX PRO 6000");
        0
    }
    unsafe extern "C" fn nvml_pci(d: Device, p: *mut PciInfo) -> c_int {
        let idx = d as usize - 1;
        // SAFETY: valid out-struct from the caller.
        unsafe { fill((*p).bus_id.as_mut_ptr(), 32, NVML_BUSES[idx]) };
        0
    }
    unsafe extern "C" fn nvml_p2p(_: Device, _: Device, cap: c_int, s: *mut c_int) -> c_int {
        NVML_STATE.with(|st| {
            let st = st.borrow();
            // SAFETY: valid out-pointer from the caller.
            unsafe {
                *s = if cap == CAPS_READ { st.read } else { st.write };
            }
        });
        0
    }
    unsafe extern "C" fn nvml_topo(_: Device, _: Device, l: *mut c_int) -> c_int {
        let path = NVML_STATE.with(|s| s.borrow().path);
        // SAFETY: valid out-pointer from the caller.
        unsafe { *l = path };
        0
    }

    fn nvml_api() -> p2p_nvml::Api {
        p2p_nvml::Api {
            nvmlInit_v2: nvml_init,
            nvmlShutdown: nvml_shutdown,
            nvmlSystemGetDriverVersion: nvml_driver,
            nvmlDeviceGetCount_v2: nvml_get_count,
            nvmlDeviceGetHandleByIndex_v2: nvml_by_index,
            nvmlDeviceGetName: nvml_name,
            nvmlDeviceGetPciInfo_v3: nvml_pci,
            nvmlDeviceGetP2PStatus: nvml_p2p,
            nvmlDeviceGetTopologyCommonAncestor: nvml_topo,
        }
    }

    #[derive(Clone, Copy)]
    struct CudaState {
        count: c_int,
        current: c_int,
        access: c_int,
    }

    impl Default for CudaState {
        fn default() -> CudaState {
            CudaState {
                count: 2,
                current: 0,
                access: 1,
            }
        }
    }

    fn cuda_reset() {
        CUDA_STATE.with(|s| *s.borrow_mut() = CudaState::default());
    }

    fn cuda_set(f: impl FnOnce(&mut CudaState)) {
        CUDA_STATE.with(|s| f(&mut s.borrow_mut()));
    }

    unsafe extern "C" fn cuda_version(v: *mut c_int) -> c_int {
        // SAFETY: valid out-pointer from the caller.
        unsafe { *v = 13000 };
        0
    }
    unsafe extern "C" fn cuda_ctx_device(d: *mut c_int) -> c_int {
        let current = CUDA_STATE.with(|s| s.borrow().current);
        // SAFETY: valid out-pointer from the caller.
        unsafe { *d = current };
        0
    }
    unsafe extern "C" fn cuda_get_count(n: *mut c_int) -> c_int {
        let count = CUDA_STATE.with(|s| s.borrow().count);
        // SAFETY: valid out-pointer from the caller.
        unsafe { *n = count };
        0
    }
    unsafe extern "C" fn cuda_get(d: *mut c_int, ordinal: c_int) -> c_int {
        // SAFETY: valid out-pointer from the caller.
        unsafe { *d = ordinal };
        0
    }
    unsafe extern "C" fn cuda_name(buf: *mut u8, len: c_int, _: c_int) -> c_int {
        fill(buf, len as c_uint, b"NVIDIA RTX PRO 6000");
        0
    }
    unsafe extern "C" fn cuda_bus(buf: *mut u8, len: c_int, d: c_int) -> c_int {
        fill(buf, len as c_uint, CUDA_BUSES[d as usize]);
        0
    }
    unsafe extern "C" fn cuda_can_access(x: *mut c_int, _: c_int, _: c_int) -> c_int {
        let access = CUDA_STATE.with(|s| s.borrow().access);
        // SAFETY: valid out-pointer from the caller.
        unsafe { *x = access };
        0
    }
    unsafe extern "C" fn cuda_attribute(
        x: *mut c_int,
        a: c_int,
        _: c_int,
        _: c_int,
    ) -> c_int {
        let access = CUDA_STATE.with(|s| s.borrow().access);
        // SAFETY: valid out-pointer from the caller.
        unsafe { *x = if a == ATTR_PERFORMANCE_RANK { 0 } else { access } };
        0
    }

    fn cuda_api() -> p2p_cuda::Api {
        p2p_cuda::Api {
            cuDriverGetVersion: cuda_version,
            cuCtxGetDevice: cuda_ctx_device,
            cuDeviceGetCount: cuda_get_count,
            cuDeviceGet: cuda_get,
            cuDeviceGetName: cuda_name,
            cuDeviceGetPCIBusId: cuda_bus,
            cuDeviceCanAccessPeer: cuda_can_access,
            cuDeviceGetP2PAttribute: cuda_attribute,
        }
    }

    pub struct FakeEnv {
        slots: RefCell<Vec<(String, String)>>,
        pub sets: Cell<usize>,
        pub unsets: Cell<usize>,
    }

    impl FakeEnv {
        fn new() -> FakeEnv {
            FakeEnv {
                slots: RefCell::new(Vec::new()),
                sets: Cell::new(0),
                unsets: Cell::new(0),
            }
        }
        fn reset(&self) {
            self.slots.borrow_mut().clear();
            self.sets.set(0);
            self.unsets.set(0);
        }
        fn find(&self, name: &str) -> Option<usize> {
            self.slots
                .borrow()
                .iter()
                .position(|(k, _)| k == name)
        }
        fn put(&self, name: &str, value: &str) {
            if let Some(i) = self.find(name) {
                self.slots.borrow_mut()[i].1 = value.to_string();
                return;
            }
            self.slots
                .borrow_mut()
                .push((name.to_string(), value.to_string()));
        }
        fn get_text(&self, name: &str) -> Option<String> {
            self.slots
                .borrow()
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
        }
    }

    impl Env for FakeEnv {
        fn get(&self, name: &str) -> Option<String> {
            self.get_text(name)
        }
        fn set(&self, name: &str, value: &str) {
            self.sets.set(self.sets.get() + 1);
            self.put(name, value);
        }
        fn unset(&self, name: &str) {
            self.unsets.set(self.unsets.get() + 1);
            if let Some(i) = self.find(name) {
                self.slots.borrow_mut().remove(i);
            }
        }
    }

    fn write_log(env: &FakeEnv, text: &str) -> Result<(), ()> {
        use std::io::Write;
        let Some(path) = env.get_text("NCCL_DEBUG_FILE") else {
            return Err(());
        };
        let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        else {
            return Err(());
        };
        f.write_all(text.as_bytes()).map_err(|_| ())
    }

    fn lines_reset() {
        LINES.with(|l| l.borrow_mut().clear());
        WARNS.with(|w| w.set(0));
    }

    fn sink(level: Level, line: &str) {
        if level == Level::Warn {
            WARNS.with(|w| w.set(w.get() + 1));
        }
        LINES.with(|l| {
            l.borrow_mut().push_str(&format!(
                "{} {line}\n",
                if level == Level::Warn { "W" } else { "I" }
            ))
        });
    }

    fn lines_text() -> String {
        LINES.with(|l| l.borrow().clone())
    }

    fn lines_has(s: &str) -> bool {
        lines_text().contains(s)
    }

    fn lines_warns() -> usize {
        WARNS.with(|w| w.get())
    }

    fn lines_count(s: &str) -> usize {
        lines_text().matches(s).count()
    }

    fn reset_all(env: &FakeEnv) {
        env.reset();
        nvml_reset();
        cuda_reset();
        lines_reset();
        env.put("NCCL_DEBUG", "WARN");
    }

    /// One rank's whole report with the fakes: begin, then afterInit (no
    /// probe: no driver is given).
    fn run(env: &FakeEnv, rank: usize, world: usize, with_nvml: bool, with_cuda: bool) {
        lines_reset();
        let na = nvml_api();
        let ca = cuda_api();
        let mut s = begin_with(env, sink, rank, world);
        after_init_with(
            &mut s,
            After {
                nccl_version: Some(23007),
                later: false,
                probe: None,
            },
            if with_nvml { Some(&na) } else { None },
            if with_cuda { Some(&ca) } else { None },
        );
    }

    static REPORT_LOCK: Mutex<()> = Mutex::new(());

    /// Mirrors p2p_report_test.zig:143: a healthy pair names both GPUs, OK
    /// both ways, the path, CUDA peer access and the versions.
    #[test]
    fn p2p_report_a_healthy_pair_names_both_gpus_ok_both_ways_the_path_cuda_peer_access_and_the_versions() {
        let _g = REPORT_LOCK.lock().unwrap();
        let env = FakeEnv::new();
        reset_all(&env);
        run(&env, 0, 2, true, true);
        assert!(lines_has("I p2p: rank 0 of 2: GPU 0 NVIDIA RTX PRO 6000 (00000000:01:00.0); driver 580.65.06, CUDA driver API 13.0, NCCL 2.30.7\n"));
        assert!(lines_has("I p2p: GPU 1 NVIDIA RTX PRO 6000 (00000000:C1:00.0): P2P read OK, write OK, path PHB; CUDA peer access yes, native atomics yes, performance rank 0\n"));
        assert!(lines_has("I p2p: peer access: TensorFold enables none itself"));
        assert_eq!(lines_warns(), 0);
    }

    /// Mirrors p2p_report_test.zig:155: each unavailable NVML status is one
    /// warning naming it and what to check.
    #[test]
    fn p2p_report_each_unavailable_nvml_status_is_one_warning_naming_it_and_what_to_check() {
        let _g = REPORT_LOCK.lock().unwrap();
        let want = [
            "",
            "CHIPSET_NOT_SUPPORTED: the chipset",
            "GPU_NOT_SUPPORTED: the GPU",
            "IOH_TOPOLOGY_NOT_SUPPORTED: the I/O hub",
            "DISABLED_BY_REGKEY: a driver registry setting",
            "NOT_SUPPORTED: P2P is not supported",
            "UNKNOWN: NVML could not determine",
        ];
        for (idx, w) in want[1..].iter().enumerate() {
            let env = FakeEnv::new();
            reset_all(&env);
            let s = (idx + 1) as i32;
            nvml_set(|st| {
                st.read = s;
                st.write = s;
            });
            cuda_set(|st| st.access = 0);
            run(&env, 0, 2, true, true);
            assert_eq!(lines_warns(), 2); // NVML's reason, then CUDA's no access pointing at it
            assert!(lines_has(&format!(
                "W p2p: GPU 0 -> GPU 1: NVML P2P read and write {w}"
            )));
            assert!(lines_has(
                "W p2p: CUDA device 0 -> 1: cuDeviceCanAccessPeer reports no peer access; the NVML status above"
            ));
        }
    }

    /// Mirrors p2p_report_test.zig:174: read and write that differ get a line
    /// each, OK staying silent.
    #[test]
    fn p2p_report_read_and_write_that_differ_get_a_line_each_ok_staying_silent() {
        let _g = REPORT_LOCK.lock().unwrap();
        let env = FakeEnv::new();
        reset_all(&env);
        nvml_set(|st| st.read = 4);
        run(&env, 0, 2, true, true);
        assert_eq!(lines_warns(), 1);
        assert!(lines_has("W p2p: GPU 0 -> GPU 1: NVML P2P read DISABLED_BY_REGKEY: "));
    }

    /// Mirrors p2p_report_test.zig:183: NVML missing says so and still
    /// reports CUDA's peers.
    #[test]
    fn p2p_report_nvml_missing_says_so_and_still_reports_cudas_peers() {
        let _g = REPORT_LOCK.lock().unwrap();
        let env = FakeEnv::new();
        reset_all(&env);
        cuda_set(|st| st.access = 0);
        run(&env, 1, 2, false, true);
        assert!(lines_has("I p2p: rank 1 of 2: CUDA device 0 NVIDIA RTX PRO 6000 (0000:01:00.0); driver ?, CUDA driver API 13.0"));
        assert!(lines_has("I p2p: NVML (libnvidia-ml.so.1) not found: P2P status and PCIe paths not checked\n"));
        assert!(lines_has("I p2p: CUDA device 1 NVIDIA RTX PRO 6000 (0000:C1:00.0); CUDA peer access no"));
        assert!(lines_has("W p2p: CUDA device 0 -> 1: cuDeviceCanAccessPeer reports no peer access; `nvidia-smi topo -p2p rw`"));
    }

    /// Mirrors p2p_report_test.zig:196: NVML that fails to initialize is
    /// reported by call and code, never fatal.
    #[test]
    fn p2p_report_nvml_that_fails_to_initialize_is_reported_by_call_and_code_never_fatal() {
        let _g = REPORT_LOCK.lock().unwrap();
        let env = FakeEnv::new();
        reset_all(&env);
        nvml_set(|st| st.init_result = 9);
        run(&env, 0, 2, true, true);
        assert!(lines_has("I p2p: NVML nvmlInit_v2 failed (9): P2P status and PCIe paths not checked\n"));
        assert!(lines_has("I p2p: CUDA device 1 "));
    }

    /// Mirrors p2p_report_test.zig:205: more devices than one peer: NVML sees
    /// four GPUs where CUDA_VISIBLE_DEVICES shows one.
    #[test]
    fn p2p_report_more_devices_than_one_peer_nvml_sees_four_gpus_where_cuda_visible_devices_shows_one() {
        let _g = REPORT_LOCK.lock().unwrap();
        let env = FakeEnv::new();
        reset_all(&env);
        nvml_set(|st| st.count = 4);
        cuda_set(|st| st.count = 1);
        env.put("CUDA_VISIBLE_DEVICES", "0");
        run(&env, 0, 4, true, true);
        for g in ["GPU 1 ", "GPU 2 ", "GPU 3 "] {
            assert!(lines_has(&format!("I p2p: {g}NVIDIA")));
        }
        assert!(!lines_has("CUDA peer access"));
        assert!(lines_has("I p2p: set: CUDA_VISIBLE_DEVICES=0\n"));
    }

    /// Mirrors p2p_report_test.zig:221: one rank changes nothing and prints
    /// nothing.
    #[test]
    fn p2p_report_one_rank_changes_nothing_and_prints_nothing() {
        let _g = REPORT_LOCK.lock().unwrap();
        let env = FakeEnv::new();
        env.reset();
        lines_reset();
        let mut s = begin_with(&env, sink, 0, 1);
        assert!(!s.active);
        let na = nvml_api();
        let ca = cuda_api();
        after_init_with(
            &mut s,
            After::default(),
            Some(&na),
            Some(&ca),
        );
        assert_eq!(lines_text().len(), 0);
        assert_eq!(env.sets.get() + env.unsets.get(), 0);
    }

    /// Mirrors p2p_report_test.zig:234: TENSORFOLD_P2P_DIAGNOSTICS=0 turns it
    /// off on every rank count.
    #[test]
    fn p2p_report_tensorfold_p2p_diagnostics_0_turns_it_off_on_every_rank_count() {
        let _g = REPORT_LOCK.lock().unwrap();
        let env = FakeEnv::new();
        env.reset();
        env.put(OFF_VARIABLE, "0");
        lines_reset();
        let mut s = begin_with(&env, sink, 0, 8);
        let na = nvml_api();
        let ca = cuda_api();
        after_init_with(&mut s, After::default(), Some(&na), Some(&ca));
        assert_eq!(lines_text().len() + env.sets.get(), 0);
    }

    /// Mirrors p2p_report_test.zig:245: every library missing and NCCL's
    /// version unreadable still reports, never failing startup.
    #[test]
    fn p2p_report_every_library_missing_and_nccls_version_unreadable_still_reports_never_failing_startup() {
        let _g = REPORT_LOCK.lock().unwrap();
        let env = FakeEnv::new();
        reset_all(&env);
        lines_reset();
        let mut s = begin_with(&env, sink, 1, 2);
        after_init_with(
            &mut s,
            After {
                nccl_version: None,
                later: false,
                probe: None,
            },
            None,
            None,
        );
        assert!(lines_has("I p2p: rank 1 of 2; driver ?\n"));
        assert!(lines_has("NCCL transport not captured: NCCL_DEBUG, NCCL_DEBUG_SUBSYS or NCCL_DEBUG_FILE is set"));
        assert_eq!(lines_warns(), 0);
    }

    /// Mirrors p2p_report_test.zig:257: NCCL's log names the transport at
    /// init, its environment handed back.
    #[test]
    fn p2p_report_nccls_log_names_the_transport_at_init_its_environment_handed_back() {
        let _g = REPORT_LOCK.lock().unwrap();
        let env = FakeEnv::new();
        env.reset();
        lines_reset();
        let mut s = begin_with(&env, sink, 0, 2);
        write_log(
            &env,
            "gpu-a:1:2 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[1] via SHM/direct/direct\n",
        )
        .expect("write");
        after_init_with(
            &mut s,
            After {
                nccl_version: Some(23007),
                later: true,
                probe: None,
            },
            None,
            None,
        );
        assert!(lines_has("I p2p: NCCL transport (this rank's connections): rank 1 SHM (1 connection)\n"));
        assert!(env.get_text("NCCL_DEBUG").is_none());
        ready(); // nothing was deferred: no second line
        assert_eq!(lines_count("NCCL transport"), 1);
    }

    /// Mirrors p2p_report_test.zig:276: connections NCCL makes on first use
    /// are reported at ready; none at all says not reported.
    #[test]
    fn p2p_report_connections_nccl_makes_on_first_use_are_reported_at_ready_none_at_all_says_not_reported() {
        let _g = REPORT_LOCK.lock().unwrap();
        for connects in [true, false] {
            let env = FakeEnv::new();
            env.reset();
            lines_reset();
            let mut s = begin_with(&env, sink, 1, 2);
            write_log(&env, "gpu-a:1:2 [1] NCCL INFO NCCL version 2.30.7+cuda13.0\n")
                .expect("write");
            let file = env.get_text("NCCL_DEBUG_FILE").expect("file");
            after_init_with(
                &mut s,
                After {
                    nccl_version: Some(23007),
                    later: true,
                    probe: None,
                },
                None,
                None,
            );
            assert!(!lines_has("NCCL transport"));
            env.put("NCCL_DEBUG_FILE", &file); // where NCCL keeps writing after the environment is handed back
            if connects {
                write_log(
                    &env,
                    "gpu-a:1:2 [1] NCCL INFO Channel 00/0 : 1[1] -> 0[0] via P2P/CUMEM\n",
                )
                .expect("write");
            }
            ready();
            assert!(lines_has(if connects {
                "I p2p: NCCL transport (this rank's connections): rank 0 P2P write (1 connection)\n"
            } else {
                "I p2p: NCCL transport not reported: NCCL logged no connection"
            }));
            s.end();
        }
    }

    /// Mirrors p2p_report_test.zig:298: a failed probe is one warning naming
    /// its error, and no bandwidth line.
    #[test]
    fn p2p_report_a_failed_probe_is_one_warning_naming_its_error_and_no_bandwidth_line() {
        let _g = REPORT_LOCK.lock().unwrap();
        let env = FakeEnv::new();
        env.reset();
        let f = Facts {
            rank: 0,
            world: 2,
            env: &env,
            nccl_version: None,
            host: None,
            cuda: None,
            transport: Transport::NotReported,
            probe: Some(ProbeOutcome::Failed("ProbeTimedOut".into())),
        };
        assert_eq!(
            warnings(&f),
            "p2p: probe failed (ProbeTimedOut); startup continues without its figure\n"
        );
        assert!(!info(&f).contains("probe"));
    }

    /// Mirrors p2p_report_test.zig:311: two GPUs give the driver, both GPUs
    /// and their pair; one GPU gives nothing.
    #[test]
    fn p2p_compact_two_gpus_give_the_driver_both_gpus_and_their_pair_one_gpu_gives_nothing() {
        let _g = REPORT_LOCK.lock().unwrap();
        nvml_reset();
        nvml_set(|st| st.write = 4);
        let api = nvml_api();
        let doc = compact_with(&api).expect("compact");
        assert_eq!(
            doc,
            r#"{"driver":"580.65.06","gpus":[{"index":0,"name":"NVIDIA RTX PRO 6000","bus":"00000000:01:00.0"},{"index":1,"name":"NVIDIA RTX PRO 6000","bus":"00000000:C1:00.0"}],"pairs":[{"gpus":[0,1],"read":"OK","write":"DISABLED_BY_REGKEY","path":"PHB"}]}"#
        );
        nvml_set(|st| st.count = 1);
        assert!(compact_with(&api).is_none());
    }

    /// Mirrors p2p_report_test.zig:350: early report precedes transfers, keeps
    /// the named log, and leaves the opt-in probe after warm-up. The timed
    /// device probe's gather loop is skipped; the probe outcome is supplied
    /// directly.
    #[test]
    fn startup_log_early_report_precedes_transfers_keeps_the_named_log_and_leaves_the_opt_in_probe_after_warm_up() {
        let _g = REPORT_LOCK.lock().unwrap();
        let env = FakeEnv::new();
        env.reset();
        env.put("TMPDIR", &std::env::temp_dir().to_string_lossy());
        lines_reset();
        env.put("TENSORFOLD_P2P_PROBE", "1");
        let mut s = begin_with(&env, sink, 0, 2);
        let path = env.get_text("NCCL_DEBUG_FILE").expect("file");
        assert!(lines_has(&path));
        write_log(
            &env,
            "NCCL INFO Channel 00 : 0[0] -> 1[1] via P2P/IPC/read\n",
        )
        .expect("write");
        let na = nvml_api();
        let ca = cuda_api();
        let a = After {
            nccl_version: Some(23007),
            later: true,
            probe: None,
        };
        before_peers_with(&mut s, a.clone(), Some(&na), Some(&ca));
        assert!(lines_has("p2p: rank 0 of 2: GPU 0"));
        assert!(lines_has("rank 1 P2P read"));
        assert!(s.active && s.capture.state() == ncclog::State::On);
        assert_eq!(env.get_text("NCCL_DEBUG_FILE").as_deref(), Some(path.as_str()));
        let mut logbuf = [0u8; 256];
        assert!(!s.capture.read(&mut logbuf).is_empty());
        let early_len = lines_text().len();
        before_peers_with(&mut s, a.clone(), Some(&na), Some(&ca));
        assert_eq!(lines_text().len(), early_len);
        sink(Level::Info, "fake peer warm-up transfer");
        after_init_with(
            &mut s,
            After {
                nccl_version: Some(23007),
                later: true,
                probe: Some(ProbeOutcome::Done(p2p_probe::Result {
                    ms: 5.0,
                    bus_gbps: 100.0,
                })),
            },
            Some(&na),
            Some(&ca),
        );
        assert!(lines_has("p2p: probe: all-gather of 32 MiB"));
        assert_eq!(lines_count("p2p: peer access:"), 1);
        assert_eq!(lines_count("NCCL transport"), 1);
        let text = lines_text();
        let warm = text.find("fake peer warm-up transfer").expect("warm");
        let probe = text.find("p2p: probe: all-gather").expect("probe");
        assert!(early_len < warm && warm < probe);
        assert!(s.capture.state() == ncclog::State::Off && env.get_text("NCCL_DEBUG_FILE").is_none());
        s.end();
    }

    /// Mirrors p2p_report_test.zig:406: deferred connections print after
    /// warm-up without duplicating the early facts.
    #[test]
    fn startup_log_deferred_connections_print_after_warm_up_without_duplicating_the_early_facts() {
        let _g = REPORT_LOCK.lock().unwrap();
        for at_warm in [false, true] {
            let env = FakeEnv::new();
            env.reset();
            env.put("TMPDIR", &std::env::temp_dir().to_string_lossy());
            lines_reset();
            let mut s = begin_with(&env, sink, 0, 2);
            let a = After {
                nccl_version: Some(23007),
                later: true,
                probe: None,
            };
            let path = env.get_text("NCCL_DEBUG_FILE").expect("file");
            before_peers_with(&mut s, a.clone(), None, None);
            assert!(!lines_has("NCCL transport"));
            sink(Level::Info, "fake peer warm-up transfer");
            if at_warm {
                write_log(
                    &env,
                    "NCCL INFO Channel 00 : 0[0] -> 1[1] via SHM/direct/direct\n",
                )
                .expect("write");
            }
            after_init_with(&mut s, a, None, None);
            if !at_warm {
                assert!(!lines_has("NCCL transport"));
                env.put("NCCL_DEBUG_FILE", &path);
                write_log(
                    &env,
                    "NCCL INFO Channel 00 : 0[0] -> 1[1] via SHM/direct/direct\n",
                )
                .expect("write");
                ready();
            }
            assert!(lines_has("rank 1 SHM"));
            assert_eq!(lines_count("NCCL transport"), 1);
            assert_eq!(lines_count("p2p: peer access:"), 1);
            s.end();
        }
    }

    /// Mirrors p2p_report_test.zig:435: a disabled or single-rank report does
    /// not query any diagnostic library or transfer.
    #[test]
    fn startup_log_a_disabled_or_single_rank_report_does_not_query_any_diagnostic_library_or_transfer() {
        let _g = REPORT_LOCK.lock().unwrap();
        for world in [1usize, 2, 8] {
            let env = FakeEnv::new();
            env.reset();
            env.put("TMPDIR", &std::env::temp_dir().to_string_lossy());
            lines_reset();
            if world > 1 {
                env.put(OFF_VARIABLE, "0");
            }
            let mut s = begin_with(&env, sink, 0, world);
            let a = After::default();
            before_peers_with(&mut s, a.clone(), None, None);
            after_init_with(&mut s, a, None, None);
            assert_eq!(lines_text().len() + env.sets.get(), 0);
            s.end();
        }
    }
}
