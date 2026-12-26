//! `TF_DSV41_ENGRAM_GATE`: the GPU, not the host, waits for a decode window's
//! Engram rows (same bits as the old path).
//!
//! Port of the host-testable worker half of
//! `zig/src/families/deepseek_v41/engram_gate.zig` (485 lines): settings,
//! [`Gate::init`], `warm`, `arm`, `check`, `close`, the worker staging and
//! parity flag publishing, and the locked [`Source`]. The CUDA pinned mapped
//! buffers (`open`), the device sync callback and the GPU wait are device-only
//! and not ported; memory is owned host slices and `ctl`/`staging` are read
//! through [`Gate`]'s accessors, so the host test exercises the same worker.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::engram_host as eh;

/// Upstream: `engram_gate.zig:9  ctl_want`.
pub const CTL_WANT: usize = 0;
/// Upstream: `engram_gate.zig:10  ctl_ready`.
pub const CTL_READY: usize = 1;
/// Upstream: `engram_gate.zig:11  ctl_err`.
pub const CTL_ERR: usize = 7;
/// Upstream: `engram_gate.zig:12  ctl_n`.
pub const CTL_N: usize = 8;

/// The module's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadEngramGate,
    EngramGateTimeout,
    EngramGateStalled,
    EngramReadFailed,
    InvalidEnvironment,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadEngramGate => "BadEngramGate",
            Error::EngramGateTimeout => "EngramGateTimeout",
            Error::EngramGateStalled => "EngramGateStalled",
            Error::EngramReadFailed => "EngramReadFailed",
            Error::InvalidEnvironment => "InvalidEnvironment",
        })
    }
}

impl std::error::Error for Error {}

impl From<eh::Error> for Error {
    fn from(e: eh::Error) -> Self {
        match e {
            eh::Error::EngramReadFailed => Error::EngramReadFailed,
            _ => Error::BadEngramGate,
        }
    }
}

/// Upstream: `engram_gate.zig:14  pub const Settings`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    pub on: bool,
    pub rows: u32,
    pub timeout_ns: i64,
    pub wait_ns: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            on: false,
            rows: 128,
            timeout_ns: 30 * 1_000_000_000,
            wait_ns: 300 * 1_000_000_000,
        }
    }
}

/// Upstream: `engram_gate.zig:23  pub fn settings`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed switch.
pub fn settings() -> Result<Settings, Error> {
    use tensorfold_core::environment_read::{raw_text, value};
    let mut s = Settings::default();
    let Some(on) = value(
        "TF_DSV41_ENGRAM_GATE",
        raw_text("TF_DSV41_ENGRAM_GATE").as_deref(),
        None::<bool>,
    )
    .map_err(|_| Error::InvalidEnvironment)?
    else {
        return Ok(s);
    };
    s.on = on;
    s.rows = value(
        "TF_DSV41_ENGRAM_GATE_ROWS",
        raw_text("TF_DSV41_ENGRAM_GATE_ROWS").as_deref(),
        s.rows,
    )
    .map_err(|_| Error::InvalidEnvironment)?;
    let timeout: f64 = value(
        "TF_DSV41_ENGRAM_GATE_TIMEOUT_S",
        raw_text("TF_DSV41_ENGRAM_GATE_TIMEOUT_S").as_deref(),
        30.0,
    )
    .map_err(|_| Error::InvalidEnvironment)?;
    let wait: f64 = value(
        "TF_DSV41_ENGRAM_WAIT_S",
        raw_text("TF_DSV41_ENGRAM_WAIT_S").as_deref(),
        300.0,
    )
    .map_err(|_| Error::InvalidEnvironment)?;
    s.timeout_ns = (1e9 * timeout) as i64;
    s.wait_ns = (1e9 * wait) as u64;
    Ok(s)
}

/// `forward_types.zig`'s `Item` (`engram_gate.zig:35`).
#[derive(Clone, Copy, Debug)]
pub struct Item<'a> {
    pub ids: &'a [u32],
    pub tail: &'a [u32],
}

/// The gate's memory: control words and staging
/// `[2][layers][rows][cols]` u16 (`engram_gate.zig:68`).
#[derive(Clone, Debug)]
pub struct Memory {
    pub ctl: Vec<i64>,
    pub staging: Vec<u16>,
}

/// Upstream: `engram_gate.zig:76  pub const Gate`.
pub struct Gate {
    inner: Arc<Inner>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// the round the control word names (owned until the next arm)
    armed: Option<u64>,
    seq: u64,
    /// host-test figure mirrors (the worker updates the same state)
    pub stats: Stats,
}

/// Upstream: `engram_gate.zig:98  pub const Stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub rounds: u64,
    pub warm: u64,
    pub syncs: u64,
    pub failed: u64,
    pub prof: bool,
    pub sync_ns: u64,
    pub wait_ns: u64,
    pub push_ns: u64,
}

struct Job {
    seq: u64,
    n: u32,
    fill: u32,
    ids: Vec<u32>,
    tails: Vec<u32>,
    lens: Vec<u32>,
}

impl Job {
    fn items(&self) -> usize {
        self.lens.len() / 2
    }

    fn item(&self, i: usize, at: &mut [usize; 2]) -> (&[u32], &[u32]) {
        let ni = self.lens[2 * i] as usize;
        let nt = self.lens[2 * i + 1] as usize;
        let ids = &self.ids[at[0]..at[0] + ni];
        let tail = &self.tails[at[1]..at[1] + nt];
        at[0] += ni;
        at[1] += nt;
        (ids, tail)
    }
}

struct Inner {
    host: eh::Host,
    source: Arc<Mutex<Box<dyn eh::Source + Send>>>,
    layers: Vec<u32>,
    rank: u32,
    world: u32,
    dim: usize,
    cols: usize,
    rows: usize,
    wait_ns: u64,
    st: Mutex<State>,
    work: Condvar,
    done: Condvar,
    ctl: Mutex<Vec<i64>>,
    staging: Mutex<Vec<u16>>,
}

struct State {
    jobs: VecDeque<Job>,
    stop: bool,
    completed: HashSet<u64>,
    failed: HashMap<u64, Error>,
    failed_count: u64,
}

impl Inner {
    fn run(&self, j: &Job) -> Result<(), Error> {
        let mut src = self
            .source
            .lock()
            .map_err(|_| Error::EngramReadFailed)?;
        let mut at = [0usize; 2];
        for i in 0..j.items() {
            let (ids, tail) = j.item(i, &mut at);
            self.host.prefetch(&mut **src, ids, tail, self.rank, self.world);
        }
        if j.seq == 0 {
            return Ok(());
        }
        for (k, &layer) in self.layers.iter().enumerate() {
            let mut row: usize = 0;
            let mut at = [0usize; 2];
            let mut out_rows = vec![0u16; self.rows * self.cols];
            for i in 0..j.items() {
                let (ids, tail) = j.item(i, &mut at);
                let end = (row + ids.len()) * self.cols;
                self.host.window_rows(
                    Some(&mut **src),
                    ids,
                    tail,
                    layer,
                    self.rank,
                    self.world,
                    self.dim,
                    &mut out_rows[row * self.cols..end],
                )?;
                row += ids.len();
            }
            for t in j.n as usize..j.fill as usize {
                let last = out_rows
                    .get((j.n as usize - 1) * self.cols..)
                    .ok_or(Error::BadEngramGate)?
                    .get(..self.cols)
                    .ok_or(Error::BadEngramGate)?
                    .to_vec();
                out_rows[t * self.cols..][..self.cols].copy_from_slice(&last);
            }
            {
                let mut stg = self
                    .staging
                    .lock()
                    .map_err(|_| Error::EngramReadFailed)?;
                let per = self.rows * self.cols;
                let base = ((j.seq & 1) as usize * self.layers.len() + k) * per;
                stg[base..base + per].copy_from_slice(&out_rows);
            }
            self.publish(j, k);
        }
        Ok(())
    }

    /// Upstream: `engram_gate.zig:340  Gate.publish` (release store).
    fn publish(&self, j: &Job, k: usize) {
        if let Ok(mut ctl) = self.ctl.lock() {
            ctl[CTL_READY + k] = j.seq as i64;
        }
    }
}

impl Gate {
    fn job(seq: u64, items: &[Item<'_>], fill: u32) -> Result<Job, Error> {
        let ni: usize = items.iter().map(|it| it.ids.len()).sum();
        let nt: usize = items.iter().map(|it| it.tail.len()).sum();
        let n = u32::try_from(ni).map_err(|_| Error::BadEngramGate)?;
        let mut ids = Vec::with_capacity(ni);
        let mut tails = Vec::with_capacity(nt);
        let mut lens = Vec::with_capacity(2 * items.len());
        for it in items {
            ids.extend_from_slice(it.ids);
            tails.extend_from_slice(it.tail);
            lens.push(it.ids.len() as u32);
            lens.push(it.tail.len() as u32);
        }
        Ok(Job {
            seq,
            n,
            fill,
            ids,
            tails,
            lens,
        })
    }

    /// The gate over `src` with its own worker; memory sized by
    /// `2 * layers * rows * cols` (`engram_gate.zig:111  Gate.init`).
    ///
    /// # Errors
    /// [`Error::BadEngramGate`] for an empty/too-large layer list, a short
    /// control or staging buffer, or a thread spawn failure.
    #[allow(clippy::too_many_arguments)]
    pub fn init(
        host: eh::Host,
        src: Box<dyn eh::Source + Send>,
        layers: &[u32],
        rank: u32,
        world: u32,
        dim: usize,
        s: Settings,
        mut mem: Memory,
    ) -> Result<Gate, Error> {
        if layers.is_empty() || layers.len() > CTL_ERR - CTL_READY {
            return Err(Error::BadEngramGate);
        }
        let cols = host.head_shard(rank, world)[1] as usize * dim;
        let rows = s.rows as usize;
        if mem.ctl.len() < CTL_N || mem.staging.len() < 2 * layers.len() * rows * cols {
            return Err(Error::BadEngramGate);
        }
        mem.ctl.fill(0);
        let staging = mem.staging[..2 * layers.len() * rows * cols].to_vec();
        let inner = Arc::new(Inner {
            host,
            source: Arc::new(Mutex::new(src)),
            layers: layers.to_vec(),
            rank,
            world,
            dim,
            cols,
            rows,
            wait_ns: s.wait_ns,
            st: Mutex::new(State {
                jobs: VecDeque::new(),
                stop: false,
                completed: HashSet::new(),
                failed: HashMap::new(),
                failed_count: 0,
            }),
            work: Condvar::new(),
            done: Condvar::new(),
            ctl: Mutex::new(mem.ctl.clone()),
            staging: Mutex::new(staging),
        });
        let inner_worker = Arc::clone(&inner);
        let thread = std::thread::Builder::new()
            .stack_size(1 << 20)
            .spawn(move || worker_loop(inner_worker))
            .map_err(|_| Error::BadEngramGate)?;
        let _ = s.on;
        Ok(Gate {
            inner,
            thread: Some(thread),
            armed: None,
            seq: 0,
            stats: Stats::default(),
        })
    }

    /// Upstream: `engram_gate.zig:157  Gate.close`.
    pub fn close(&mut self) {
        if let Ok(mut st) = self.inner.st.lock() {
            st.stop = true;
            self.inner.work.notify_all();
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }

    /// Whether a window of `rows` rows goes through the gate
    /// (`engram_gate.zig:177  Gate.eligible`).
    #[must_use]
    pub fn eligible(&self, rows: usize) -> bool {
        rows > 0 && rows <= self.inner.rows
    }

    /// The staging of layer slot `k` in the parity buffer of round `seq`
    /// (host side) (`engram_gate.zig:182  Gate.stagingOf`).
    #[must_use]
    pub fn staging_of(&self, seq: u64, k: usize) -> Vec<u16> {
        let per = self.inner.rows * self.inner.cols;
        let stg = self.inner.staging.lock().expect("staging lock");
        let base = ((seq & 1) as usize * self.inner.layers.len() + k) * per;
        stg[base..base + per].to_vec()
    }

    /// The layer slot of Engram layer `L`
    /// (`engram_gate.zig:194  Gate.slotOf`).
    #[must_use]
    pub fn slot_of(&self, layer: u32) -> Option<usize> {
        self.inner.layers.iter().position(|&l| l == layer)
    }

    /// A control word's current value (host-side mirror of mapped memory).
    #[must_use]
    pub fn ctl(&self, at: usize) -> i64 {
        self.inner.ctl.lock().expect("ctl lock")[at]
    }

    /// Sets a control word; used by host fixtures to simulate the GPU's
    /// timeout flag (`gpu.side`).
    pub fn set_ctl(&self, at: usize, value: i64) {
        self.inner.ctl.lock().expect("ctl lock")[at] = value;
    }

    fn push(&self, j: Job) {
        if let Ok(mut st) = self.inner.st.lock() {
            st.jobs.push_back(j);
            self.inner.work.notify_one();
        }
    }

    /// Reads ahead of a window (a commit's bonus row, a pass's drafts): cache
    /// only, nothing published (`engram_gate.zig:250  Gate.warm`).
    pub fn warm(&mut self, items: &[Item<'_>]) {
        let Ok(j) = Self::job(0, items, 0) else {
            return;
        };
        self.stats.warm += 1;
        self.push(j);
    }

    /// Arms a window over `items`: rejects the previous round's failure, queues
    /// the round job, sets the control word (`engram_gate.zig:256  Gate.arm`).
    ///
    /// # Errors
    /// The previous round's read failure, [`Error::EngramGateTimeout`] when
    /// the GPU set the timeout flag, or [`Error::BadEngramGate`] for an empty
    /// window or a fill past the gate's rows.
    pub fn arm(&mut self, items: &[Item<'_>], fill: u32) -> Result<(), Error> {
        if let Some(prev) = self.armed.take() {
            self.wait(prev)?;
            if let Some(e) = self.inner.st.lock().ok().and_then(|st| st.failed.get(&prev).copied()) {
                return Err(e);
            }
            self.flagged()?;
        }
        self.seq += 1;
        let j = Self::job(self.seq, items, fill)?;
        if j.n == 0 || j.n > fill || fill > self.inner.rows as u32 {
            return Err(Error::BadEngramGate);
        }
        let seq = j.seq;
        self.armed = Some(seq);
        self.stats.rounds += 1;
        self.inner.ctl.lock().expect("ctl lock")[CTL_WANT] = seq as i64;
        self.push(j);
        Ok(())
    }

    /// After a window: its reads done (`TF_DSV41_ENGRAM_WAIT_S` bound); a
    /// failed read or timed-out GPU wait is raised
    /// (`engram_gate.zig:285  Gate.check`).
    ///
    /// # Errors
    /// The round's read failure, [`Error::EngramGateTimeout`], or
    /// [`Error::EngramGateStalled`] when the worker misses the wait bound.
    pub fn check(&mut self) -> Result<(), Error> {
        let Some(seq) = self.armed else {
            return Ok(());
        };
        self.wait(seq)?;
        if let Some(e) = self.inner.st.lock().ok().and_then(|st| st.failed.get(&seq).copied()) {
            return Err(e);
        }
        self.flagged()
    }

    fn flagged(&self) -> Result<(), Error> {
        let mut ctl = self.inner.ctl.lock().map_err(|_| Error::EngramGateStalled)?;
        let slot = ctl[CTL_ERR];
        if slot == 0 {
            return Ok(());
        }
        ctl[CTL_ERR] = 0;
        Err(Error::EngramGateTimeout)
    }

    fn wait(&self, seq: u64) -> Result<(), Error> {
        let mut st = self.inner.st.lock().map_err(|_| Error::EngramGateStalled)?;
        let deadline = Instant::now() + Duration::from_nanos(self.inner.wait_ns);
        while !st.completed.contains(&seq) {
            let now = Instant::now();
            if now >= deadline {
                return Err(Error::EngramGateStalled);
            }
            let (guard, _) = self
                .inner
                .done
                .wait_timeout(st, deadline - now)
                .map_err(|_| Error::EngramGateStalled)?;
            st = guard;
        }
        Ok(())
    }
}

impl Drop for Gate {
    fn drop(&mut self) {
        self.close();
    }
}

fn worker_loop(inner: Arc<Inner>) {
    loop {
        let job = {
            let mut st = inner.st.lock().expect("state lock");
            while st.jobs.is_empty() && !st.stop {
                st = inner.work.wait(st).expect("work wait");
            }
            if st.jobs.is_empty() {
                return;
            }
            st.jobs.pop_front().expect("queued job")
        };
        let result = inner.run(&job);
        if job.seq != 0 {
            if let Err(e) = result {
                if let Ok(mut ctl) = inner.ctl.lock() {
                    for k in 0..inner.layers.len() {
                        ctl[CTL_READY + k] = job.seq as i64;
                    }
                }
                if let Ok(mut st) = inner.st.lock() {
                    st.failed.insert(job.seq, e);
                    st.failed_count += 1;
                }
            }
        }
        if let Ok(mut st) = inner.st.lock() {
            if job.seq != 0 {
                st.completed.insert(job.seq);
            }
            inner.done.notify_all();
        }
    }
}

/// Upstream: `engram_gate.zig:350  Gate.source`: the table under the gate's
/// lock. The returned [`SharedSource`] locks the same mutex for every other
/// Engram read of the forward while the gate lives.
#[must_use]
pub fn shared_source(gate: &Gate) -> SharedSource {
    SharedSource {
        source: Arc::clone(&gate.inner.source),
    }
}

/// A [`eh::Source`] handle sharing the gate's lock.
pub struct SharedSource {
    source: Arc<Mutex<Box<dyn eh::Source + Send>>>,
}

impl eh::Source for SharedSource {
    fn issue(&mut self, li: usize, idx: &[i64]) -> Result<(), eh::Error> {
        let mut s = self.source.lock().map_err(|_| eh::Error::EngramReadFailed)?;
        s.issue(li, idx)
    }
    fn rows(
        &mut self,
        li: usize,
        idx: &[i64],
        dim: usize,
        out: &mut [u16],
    ) -> Result<(), eh::Error> {
        let mut s = self.source.lock().map_err(|_| eh::Error::EngramReadFailed)?;
        s.rows(li, idx, dim, out)
    }
}

impl Settings {
    /// Upstream's derived fields used by tests.
    #[must_use]
    pub fn effective_rows(self) -> u32 {
        self.rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// A table whose row `r` holds `(r * 31 + j) & 0xffff` at column `j`;
    /// `fail`: every read fails (`engram_gate.zig:361`).
    struct FakeRows {
        fail: Arc<AtomicBool>,
        reads: Arc<AtomicU32>,
    }

    impl eh::Source for FakeRows {
        fn issue(&mut self, _: usize, _: &[i64]) -> Result<(), eh::Error> {
            Ok(())
        }
        fn rows(
            &mut self,
            li: usize,
            idx: &[i64],
            dim: usize,
            out: &mut [u16],
        ) -> Result<(), eh::Error> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            if self.fail.load(Ordering::Relaxed) {
                return Err(eh::Error::EngramReadFailed);
            }
            for (i, &r) in idx.iter().enumerate() {
                for j in 0..dim {
                    let v = (r as u64)
                        .wrapping_mul(31)
                        .wrapping_add(j as u64)
                        .wrapping_add(li as u64 * 7);
                    out[i * dim + j] = v as u16;
                }
            }
            Ok(())
        }
    }

    fn fixture_host(layer_buf: &mut [u32; eh::MAX_LAYERS]) -> eh::Host {
        let fx = include_bytes!("../fixtures/engram-hash-ref.bin");
        let read_u32 =
            |at: usize| u32::from_le_bytes([fx[at], fx[at + 1], fx[at + 2], fx[at + 3]]);
        let l = read_u32(8) as usize;
        let m = read_u32(12) as usize;
        let v = read_u32(16) as usize;
        let head = 24 + 4 * l + 8 * l * m;
        let mut bytes = vec![0u8; head + 4 * v];
        bytes[..head].copy_from_slice(&fx[..head]);
        eh::Host::load_legacy_fixture(&bytes, 8, 2, 16_000_000, layer_buf).unwrap()
    }

    /// Upstream: engram_gate.zig:434 "engram gate: the worker stages the old
    /// path's rows (row mode padding included), publishes in order, and a
    /// failed read still raises every flag". Memory is owned host slices and
    /// control words are read/written through the gate's safe accessors.
    #[test]
    fn engram_gate_worker_stages_rows_publishes_in_order_and_flags_failures() {
        let mut ids_buf = [0u32; eh::MAX_LAYERS];
        let h = fixture_host(&mut ids_buf);
        let layers = h.layer_ids.clone();
        let dim = 32usize;
        let s = Settings {
            on: true,
            rows: 16,
            ..Settings::default()
        };
        let cols = h.head_shard(0, 2)[1] as usize * dim;
        let fake_fail = Arc::new(AtomicBool::new(false));
        let fake_reads = Arc::new(AtomicU32::new(0));
        let fake = FakeRows {
            fail: Arc::clone(&fake_fail),
            reads: Arc::clone(&fake_reads),
        };
        let mem = Memory {
            ctl: vec![0i64; CTL_N],
            staging: vec![0u16; 2 * layers.len() * s.rows as usize * cols],
        };
        let mut g = Gate::init(h.clone(), Box::new(fake), &layers, 0, 2, dim, s, mem).unwrap();
        let ids_a = [5u32, 9, 13];
        let tail_a = [1u32, 2];
        let ids_b = [7u32, 7];
        let tail_b = [3u32];
        let items = [
            Item {
                ids: &ids_a,
                tail: &tail_a,
            },
            Item {
                ids: &ids_b,
                tail: &tail_b,
            },
        ];
        for round in 0..3i64 {
            g.arm(&items, 8).unwrap();
            g.check().unwrap();
            assert_eq!(g.ctl(CTL_WANT), round + 1);
            for (k, &layer) in layers.iter().enumerate() {
                assert_eq!(g.ctl(CTL_WANT), g.ctl(CTL_READY + k));
                let got = g.staging_of(g.seq, k);
                let mut want = vec![0u16; 8 * cols];
                // Compare through the host's own window_rows on a clean source.
                let mut src = FakeRows {
                    fail: Arc::new(AtomicBool::new(false)),
                    reads: Arc::new(AtomicU32::new(0)),
                };
                let mut w1 = vec![0u16; 3 * cols];
                h.window_rows(Some(&mut src), &ids_a, &tail_a, layer, 0, 2, dim, &mut w1)
                    .unwrap();
                let mut w2 = vec![0u16; 2 * cols];
                h.window_rows(Some(&mut src), &ids_b, &tail_b, layer, 0, 2, dim, &mut w2)
                    .unwrap();
                want[..3 * cols].copy_from_slice(&w1);
                want[3 * cols..5 * cols].copy_from_slice(&w2);
                for t in 5..8 {
                    let last = want[4 * cols..5 * cols].to_vec();
                    want[t * cols..(t + 1) * cols].copy_from_slice(&last);
                }
                assert_eq!(want, got[..8 * cols]);
            }
        }
        g.warm(&items);
        fake_fail.store(true, Ordering::Relaxed);
        g.arm(&items, 8).unwrap();
        assert_eq!(g.check(), Err(Error::EngramReadFailed));
        for k in 0..layers.len() {
            assert_eq!(g.ctl(CTL_READY + k), 4);
        }
        fake_fail.store(false, Ordering::Relaxed);
        assert_eq!(g.arm(&items, 8), Err(Error::EngramReadFailed));
        g.set_ctl(CTL_ERR, CTL_READY as i64);
        g.arm(&items, 8).unwrap();
        assert_eq!(g.check(), Err(Error::EngramGateTimeout));
        assert_eq!(g.check(), Ok(()));
        assert!(!g.eligible(17) && g.eligible(16));
        assert_eq!(g.slot_of(layers[0]), Some(0));
        assert_eq!(g.slot_of(999), None);
    }
}
