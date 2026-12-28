//! Thread-safe Myelin telemetry, roofline table, Hall of Fame, event ring,
//! speed curve, and disk cache.
//!
//! Host subset of `zig/src/core/myelin/state.zig` (584 lines): all record,
//! event-ring, speed-curve, cache save/load, reset, elite/lineage and live
//! activity logic over host collections/atomics (single-process, no Io.Mutex
//! argument or Allocator); `json.zig` status/source/SSE renderers and device
//! runtime wiring stay runtime gaps.

use super::block_graph::BlockGraph;
use super::explore::{self, VisitedSet};
use super::genome::{
    self, CacheEntry, Genome, Phase, PolicyCache, ShapeKey,
};
use super::open_kernels::ModelProfile;
use super::policy::{self, copy_trunc, HallOfFame, JobOrigin};
use super::receipts::Ledger;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// `state.zig:12  pub const max_shapes`.
pub const MAX_SHAPES: usize = 48;
/// `state.zig:13  pub const max_events`.
pub const MAX_EVENTS: usize = 128;
/// `state.zig:14  pub const max_speed_points`.
pub const MAX_SPEED_POINTS: usize = 120;
/// `state.zig:15  pub const max_prefill_points`.
pub const MAX_PREFILL_POINTS: usize = 48;

/// `state.zig:17  pub const Mode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    #[default]
    Myelin = 0,
    Baseline = 1,
}

/// `state.zig:18  pub const ShapeState`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ShapeState {
    #[default]
    Discovered = 0,
    Compiling = 1,
    Benchmarking = 2,
    Evolved = 3,
    Optimal = 4,
    Foraging = 5,
    Proven = 6,
}

/// `state.zig:19  pub const EventKind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum EventKind {
    #[default]
    Discovered = 0,
    Compiled = 1,
    Promoted = 2,
    Rejected = 3,
    Cached = 4,
    Policy = 5,
    ModeChange = 6,
    Reset = 7,
    Transfer = 8,
    Breed = 9,
    Forage = 10,
}

/// `state.zig:33  pub const EliteEntry`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EliteEntry {
    pub genome: Genome,
    pub us: f64,
    pub valid: bool,
}

impl Default for EliteEntry {
    fn default() -> EliteEntry {
        EliteEntry {
            genome: Genome::default(),
            us: 1e18,
            valid: false,
        }
    }
}

/// `state.zig:39  pub const LineageStep`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineageStep {
    pub generation: u16,
    pub origin: JobOrigin,
    pub genome: Genome,
    pub us: f64,
    pub gain_pct: f64,
    pub donor_id: u32,
}

impl Default for LineageStep {
    fn default() -> LineageStep {
        LineageStep {
            generation: 1,
            origin: JobOrigin::Stage1,
            genome: Genome::default(),
            us: 0.0,
            gain_pct: 0.0,
            donor_id: 0,
        }
    }
}

/// `state.zig:48  pub const ShapeRecord`.
#[derive(Clone, Debug)]
pub struct ShapeRecord {
    pub id: u32,
    pub key: ShapeKey,
    pub role_buf: [u8; 24],
    pub role_len: u8,
    pub calls: u64,
    pub total_rows: u64,
    pub last_rows: u32,
    pub bench_rows: u32,
    pub checked_rows: u32,
    pub served_blocks: u8,
    pub peak_rows: u32,
    pub weight_bytes: u64,
    pub baseline_genome: Genome,
    pub active_genome: Genome,
    pub elites: [EliteEntry; 4],
    pub lineage: [LineageStep; 8],
    pub lineage_len: u8,
    pub baseline_us: f64,
    pub active_us: f64,
    pub roofline_us: f64,
    pub gain_pct: f64,
    pub base_max_threads: u32,
    pub base_tgem_bytes: u32,
    pub active_max_threads: u32,
    pub active_tgem_bytes: u32,
    pub bit_exact: bool,
    pub state: ShapeState,
    pub stage: u8,
    pub generation: u16,
    pub space_size: u16,
    pub visited: VisitedSet,
    pub rng_state: u64,
    pub cand_cursor: u16,
    pub transfer_cursor: u8,
    pub candidates_tested: u32,
    pub promotions: u32,
    pub compile_ms_last: f64,
    pub active_source: Option<String>,
    pub code_sha256: [u8; 64],
    pub tx_id: u64,
    pub witness_calls: u64,
    pub journal_depth: u32,
    pub custom: bool,
    pub custom_label_buf: [u8; 48],
    pub custom_label_len: u8,
}

impl Default for ShapeRecord {
    fn default() -> ShapeRecord {
        ShapeRecord {
            id: 0,
            key: ShapeKey::default(),
            role_buf: [0; 24],
            role_len: 0,
            calls: 0,
            total_rows: 0,
            last_rows: 1,
            bench_rows: 0,
            checked_rows: 0,
            served_blocks: 0,
            peak_rows: 0,
            weight_bytes: 0,
            baseline_genome: Genome::default(),
            active_genome: Genome::default(),
            elites: [EliteEntry::default(); 4],
            lineage: [LineageStep::default(); 8],
            lineage_len: 0,
            baseline_us: 0.0,
            active_us: 0.0,
            roofline_us: 0.0,
            gain_pct: 0.0,
            base_max_threads: 0,
            base_tgem_bytes: 0,
            active_max_threads: 0,
            active_tgem_bytes: 0,
            bit_exact: true,
            state: ShapeState::Discovered,
            stage: 0,
            generation: 1,
            space_size: 0,
            visited: VisitedSet::default(),
            rng_state: 0,
            cand_cursor: 0,
            transfer_cursor: 0,
            candidates_tested: 0,
            promotions: 0,
            compile_ms_last: 0.0,
            active_source: None,
            code_sha256: [b'0'; 64],
            tx_id: 0,
            witness_calls: 0,
            journal_depth: 0,
            custom: false,
            custom_label_buf: [0; 48],
            custom_label_len: 0,
        }
    }
}

impl ShapeRecord {
    /// `state.zig:96  pub fn customLabel`.
    #[must_use]
    pub fn custom_label(&self) -> &[u8] {
        &self.custom_label_buf[..usize::from(self.custom_label_len).min(self.custom_label_buf.len())]
    }

    /// `state.zig:100  pub fn role`.
    #[must_use]
    pub fn role(&self) -> &[u8] {
        &self.role_buf[..usize::from(self.role_len).min(self.role_buf.len())]
    }

    /// `state.zig:104  pub fn setRole`.
    pub fn set_role(&mut self, name: &str) {
        copy_trunc(&mut self.role_buf, &mut self.role_len, name.as_bytes());
    }

    /// `state.zig:108  pub fn recordElite`.
    pub fn record_elite(&mut self, g: Genome, us: f64) {
        if us <= 0.0 {
            return;
        }
        for e in &mut self.elites {
            if e.valid && e.genome == g {
                if us < e.us {
                    e.us = us;
                }
                self.sort_elites();
                return;
            }
        }
        let mut worst = 0usize;
        for i in 0..self.elites.len() {
            if !self.elites[i].valid {
                self.elites[i] = EliteEntry {
                    genome: g,
                    us,
                    valid: true,
                };
                self.sort_elites();
                return;
            }
            if self.elites[i].us > self.elites[worst].us {
                worst = i;
            }
        }
        if us < self.elites[worst].us {
            self.elites[worst] = EliteEntry {
                genome: g,
                us,
                valid: true,
            };
            self.sort_elites();
        }
    }

    fn sort_elites(&mut self) {
        for i in 0..self.elites.len() {
            for j in (i + 1)..self.elites.len() {
                if self.elites[j].valid
                    && (!self.elites[i].valid || self.elites[j].us < self.elites[i].us)
                {
                    self.elites.swap(i, j);
                }
            }
        }
    }

    /// `state.zig:145  pub fn runnerUp`.
    #[must_use]
    pub fn runner_up(&self) -> Option<Genome> {
        for e in &self.elites {
            if e.valid && e.genome != self.active_genome {
                return Some(e.genome);
            }
        }
        None
    }

    /// `state.zig:150  pub fn recordLineage`.
    pub fn record_lineage(&mut self, step: LineageStep) {
        let len = usize::from(self.lineage_len);
        if len < self.lineage.len() {
            self.lineage[len] = step;
            self.lineage_len += 1;
        } else {
            self.lineage[self.lineage.len() - 1] = step;
        }
    }

    /// `state.zig:159  pub fn heat`.
    #[must_use]
    pub fn heat(&self) -> f64 {
        let calls_f = self.calls.max(1) as f64;
        let bytes_f = self.weight_bytes.max(1) as f64;
        let phase_w = if self.key.phase == Phase::Prefill {
            1.5
        } else {
            1.0
        };
        calls_f * (bytes_f / 1e6) * phase_w
    }
}

/// `state.zig:167  pub const Event`.
#[derive(Clone, Copy, Debug)]
pub struct Event {
    pub seq: u64,
    pub ts_ms: i64,
    pub kind: EventKind,
    pub shape_id: u32,
    pub donor_id: u32,
    pub label_buf: [u8; 64],
    pub label_len: u8,
    pub dna_buf: [u8; 48],
    pub dna_len: u8,
    pub compile_ms: f64,
    pub baseline_us: f64,
    pub candidate_us: f64,
    pub gain_pct: f64,
    pub bit_exact: bool,
    pub msg_buf: [u8; 160],
    pub msg_len: u8,
}

impl Default for Event {
    fn default() -> Event {
        Event {
            seq: 0,
            ts_ms: 0,
            kind: EventKind::Discovered,
            shape_id: 0,
            donor_id: 0,
            label_buf: [0; 64],
            label_len: 0,
            dna_buf: [0; 48],
            dna_len: 0,
            compile_ms: 0.0,
            baseline_us: 0.0,
            candidate_us: 0.0,
            gain_pct: 0.0,
            bit_exact: true,
            msg_buf: [0; 160],
            msg_len: 0,
        }
    }
}

impl Event {
    /// `state.zig:185  pub fn label`.
    #[must_use]
    pub fn label(&self) -> &[u8] {
        &self.label_buf[..usize::from(self.label_len).min(self.label_buf.len())]
    }
    /// `state.zig:188  pub fn dna`.
    #[must_use]
    pub fn dna(&self) -> &[u8] {
        &self.dna_buf[..usize::from(self.dna_len).min(self.dna_buf.len())]
    }
    /// `state.zig:191  pub fn msg`.
    #[must_use]
    pub fn msg(&self) -> &[u8] {
        &self.msg_buf[..usize::from(self.msg_len).min(self.msg_buf.len())]
    }
}

/// `state.zig:196  pub const SpeedPoint`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpeedPoint {
    pub ts_ms: i64,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub evolved_shapes: u32,
    pub mode: Mode,
}

impl SpeedPoint {
    fn new(decode_tps: f64, prefill_tps: f64, evolved_shapes: u32, mode: Mode) -> SpeedPoint {
        SpeedPoint {
            ts_ms: now_ms(),
            decode_tps,
            prefill_tps,
            evolved_shapes,
            mode,
        }
    }
}

/// `state.zig:204  pub const PolicyState`.
#[derive(Clone, Debug)]
pub struct PolicyState {
    pub commit_every: u32,
    pub commit_baseline: u32,
    pub commit_gain_pct: f64,
    pub commit_tested: u32,
    pub allow_sk: bool,
    pub chip_gbs: f64,
    pub chip_tflops: f64,
    pub chip_buf: [u8; 64],
    pub chip_len: u8,
    pub model_buf: [u8; 96],
    pub model_len: u8,
    pub cache_hits: u32,
}

impl Default for PolicyState {
    fn default() -> PolicyState {
        PolicyState {
            commit_every: 4,
            commit_baseline: 4,
            commit_gain_pct: 0.0,
            commit_tested: 0,
            allow_sk: false,
            chip_gbs: 614.0,
            chip_tflops: 48.0,
            chip_buf: [0; 64],
            chip_len: 0,
            model_buf: [0; 96],
            model_len: 0,
            cache_hits: 0,
        }
    }
}

impl PolicyState {
    /// `state.zig:218  pub fn chip`.
    #[must_use]
    pub fn chip(&self) -> &[u8] {
        &self.chip_buf[..usize::from(self.chip_len).min(self.chip_buf.len())]
    }
    /// `state.zig:221  pub fn model`.
    #[must_use]
    pub fn model(&self) -> &[u8] {
        &self.model_buf[..usize::from(self.model_len).min(self.model_buf.len())]
    }
}

/// `state.zig:226  pub const State` host state (no Io.Mutex/Allocator fields;
/// methods that mutated under the lock take `&mut self`).
#[derive(Debug)]
pub struct State {
    pub started_ms: i64,
    pub mode: AtomicU8,
    pub continuous: AtomicBool,
    pub paused: AtomicBool,
    pub shapes: [ShapeRecord; MAX_SHAPES],
    pub shape_count: usize,
    pub hall: HallOfFame,
    pub events: [Event; MAX_EVENTS],
    pub event_head: usize,
    pub event_count: usize,
    pub next_seq: u64,
    pub speed: [SpeedPoint; MAX_SPEED_POINTS],
    pub speed_head: usize,
    pub speed_count: usize,
    pub prefill_speed: [SpeedPoint; MAX_PREFILL_POINTS],
    pub prefill_head: usize,
    pub prefill_count: usize,
    pub policy: PolicyState,
    pub total_compiled: u64,
    pub total_promoted: u64,
    pub total_rejected: u64,
    pub total_transfers: u64,
    pub total_breeds: u64,
    pub total_forage_wins: u64,
    pub max_generation: u16,
    pub total_exact_checks: u64,
    pub total_exact_passes: u64,
    pub baseline_decode_tps: f64,
    pub latest_decode_tps: f64,
    pub peak_decode_tps: f64,
    pub baseline_prefill_tps: f64,
    pub latest_prefill_tps: f64,
    pub peak_prefill_tps: f64,
    pub activity_buf: [u8; 140],
    pub activity_len: u8,
    pub live_shape_id: u32,
    pub live_dna_buf: [u8; 48],
    pub live_dna_len: u8,
    pub live_origin: JobOrigin,
    pub cache_path: Option<String>,
    pub ledger: Ledger,
    pub model_profile: ModelProfile,
    pub block_graph: BlockGraph,
    pub profile_requested: AtomicBool,
}

impl State {
    /// `state.zig:275  pub fn init` (cache path owned String; timeout-free).
    pub fn new(
        chip_name: &str,
        model_name: &str,
        allow_sk: bool,
        cache_path: Option<String>,
    ) -> State {
        let mut st = State {
            started_ms: now_ms(),
            mode: AtomicU8::new(Mode::Myelin as u8),
            continuous: AtomicBool::new(true),
            paused: AtomicBool::new(false),
            shapes: std::array::from_fn(|_| ShapeRecord::default()),
            shape_count: 0,
            hall: HallOfFame::default(),
            events: [Event::default(); MAX_EVENTS],
            event_head: 0,
            event_count: 0,
            next_seq: 1,
            speed: [SpeedPoint::default(); MAX_SPEED_POINTS],
            speed_head: 0,
            speed_count: 0,
            prefill_speed: [SpeedPoint::default(); MAX_PREFILL_POINTS],
            prefill_head: 0,
            prefill_count: 0,
            policy: PolicyState::default(),
            total_compiled: 0,
            total_promoted: 0,
            total_rejected: 0,
            total_transfers: 0,
            total_breeds: 0,
            total_forage_wins: 0,
            max_generation: 1,
            total_exact_checks: 0,
            total_exact_passes: 0,
            baseline_decode_tps: 0.0,
            latest_decode_tps: 0.0,
            peak_decode_tps: 0.0,
            baseline_prefill_tps: 0.0,
            latest_prefill_tps: 0.0,
            peak_prefill_tps: 0.0,
            activity_buf: [0; 140],
            activity_len: 0,
            live_shape_id: 0,
            live_dna_buf: [0; 48],
            live_dna_len: 0,
            live_origin: JobOrigin::Stage1,
            cache_path,
            ledger: Ledger::default(),
            model_profile: ModelProfile::default(),
            block_graph: BlockGraph::default(),
            profile_requested: AtomicBool::new(false),
        };
        st.ledger.set_path_from_cache(st.cache_path.as_deref());
        st.policy.allow_sk = allow_sk;
        st.policy.chip_gbs = policy::estimate_bandwidth_gbs(chip_name);
        st.policy.chip_tflops = policy::estimate_compute_tflops(chip_name);
        copy_trunc(&mut st.policy.chip_buf, &mut st.policy.chip_len, chip_name.as_bytes());
        copy_trunc(&mut st.policy.model_buf, &mut st.policy.model_len, model_name.as_bytes());
        copy_trunc(
            &mut st.activity_buf,
            &mut st.activity_len,
            b"Listening for live GPU weight reads...",
        );
        st
    }

    /// `state.zig:287  pub fn deinit`.
    pub fn deinit(&mut self) {
        for i in 0..self.shape_count {
            self.shapes[i].active_source = None;
        }
        self.ledger.deinit();
        self.cache_path = None;
    }

    /// `state.zig:299  pub fn currentMode`.
    #[must_use]
    pub fn current_mode(&self) -> Mode {
        match self.mode.load(Ordering::Acquire) {
            1 => Mode::Baseline,
            _ => Mode::Myelin,
        }
    }

    /// `state.zig:303  pub fn setActivity`.
    pub fn set_activity(&mut self, msg: &str) {
        self.set_activity_locked(msg);
    }

    /// `state.zig:309  pub fn setActivityLocked`.
    pub fn set_activity_locked(&mut self, msg: &str) {
        copy_trunc(&mut self.activity_buf, &mut self.activity_len, msg.as_bytes());
    }

    /// `state.zig:313  pub fn setLiveTarget`.
    pub fn set_live_target(&mut self, shape_id: u32, dna: &str, origin: JobOrigin) {
        self.live_shape_id = shape_id;
        copy_trunc(&mut self.live_dna_buf, &mut self.live_dna_len, dna.as_bytes());
        self.live_origin = origin;
    }

    /// `state.zig:321  pub fn clearLiveTargetLocked`.
    pub fn clear_live_target_locked(&mut self) {
        self.live_shape_id = 0;
        self.live_dna_len = 0;
    }

    /// `state.zig:326  pub fn setMode`.
    pub fn set_mode(&mut self, m: Mode) {
        self.mode.store(m as u8, Ordering::Release);
        let msg = if m == Mode::Myelin {
            "Switched live dispatch to myelinated Metal 4 kernels"
        } else {
            "Switched live dispatch to static Baseline kernels for A/B"
        };
        let dna = if m == Mode::Myelin { "MYELIN" } else { "BASELINE" };
        self.set_activity_locked(msg);
        self.push_event_locked(
            EventKind::ModeChange,
            0,
            b"runtime",
            dna.as_bytes(),
            0.0,
            0.0,
            0.0,
            0.0,
            true,
            msg.as_bytes(),
        );
    }

    /// `state.zig:335  pub fn setContinuous`.
    pub fn set_continuous(&mut self, enabled: bool) {
        self.continuous.store(enabled, Ordering::Release);
        let msg = if enabled {
            "Continuous multi-generation evolution enabled (foraging while idle)"
        } else {
            "Continuous foraging paused after fast convergence"
        };
        let dna = if enabled { "CONTINUOUS" } else { "CONVERGED" };
        self.set_activity_locked(msg);
        self.push_event_locked(
            EventKind::ModeChange,
            0,
            b"runtime",
            dna.as_bytes(),
            0.0,
            0.0,
            0.0,
            0.0,
            true,
            msg.as_bytes(),
        );
    }

    /// `state.zig:344  pub fn findOrAddLocked` (returns `(idx, is_new)`).
    pub fn find_or_add_locked(
        &mut self,
        key: ShapeKey,
        rows: u32,
        long_prompt: bool,
    ) -> Option<(usize, bool)> {
        let existing = self.shapes[..self.shape_count]
            .iter()
            .position(|s| s.key == key);
        if let Some(i) = existing {
            let s = &mut self.shapes[i];
            s.calls += 1;
            s.total_rows += u64::from(rows);
            s.last_rows = rows;
            return Some((i, false));
        }
        if self.shape_count >= MAX_SHAPES {
            return None;
        }
        let idx = self.shape_count;
        self.shape_count += 1;
        let wb = key.weight_bytes();
        let roof_us = wb as f64 / (self.policy.chip_gbs * 1e3);
        let base_g = Genome::baseline(long_prompt && key.phase == Phase::Prefill);
        let id: u32 = (idx + 1) as u32;
        let space_size = explore::count_reachable(key, rows, self.policy.allow_sk);
        let mut rec = ShapeRecord {
            id,
            key,
            calls: 1,
            total_rows: u64::from(rows),
            last_rows: rows,
            weight_bytes: wb,
            baseline_genome: base_g,
            active_genome: base_g,
            roofline_us: roof_us,
            state: ShapeState::Discovered,
            space_size,
            rng_state: (u64::from(id).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0x517c_c1b7_2722_0a95,
            ..ShapeRecord::default()
        };
        rec.visited.insert(base_g);
        rec.set_role(policy::infer_role(key));
        let role = String::from_utf8_lossy(rec.role()).into_owned();
        let label = key.format_label();
        let dna = base_g.format_dna();
        let msg = format!(
            "Discovered hot {} weight read ({}x{}, {:.1} MB, roofline {:.1} us)",
            role,
            key.n,
            key.k,
            wb as f64 / 1e6,
            roof_us
        );
        self.shapes[idx] = rec;
        self.push_event_locked(
            EventKind::Discovered,
            id,
            label.as_bytes(),
            dna.as_bytes(),
            0.0,
            0.0,
            0.0,
            0.0,
            true,
            msg.as_bytes(),
        );
        Some((idx, true))
    }

    /// `state.zig:390  pub fn pushEventLocked`.
    #[allow(clippy::too_many_arguments, reason = "mirrors upstream pushEventLocked")]
    pub fn push_event_locked(
        &mut self,
        kind: EventKind,
        shape_id: u32,
        lbl: &[u8],
        dna: &[u8],
        compile_ms: f64,
        base_us: f64,
        cand_us: f64,
        gain_pct: f64,
        bit_exact: bool,
        msg: &[u8],
    ) {
        self.push_event_donor_locked(
            kind, shape_id, 0, lbl, dna, compile_ms, base_us, cand_us, gain_pct, bit_exact, msg,
        );
    }

    /// `state.zig:394  pub fn pushEventDonorLocked`.
    #[allow(clippy::too_many_arguments, reason = "mirrors upstream pushEventDonorLocked")]
    pub fn push_event_donor_locked(
        &mut self,
        kind: EventKind,
        shape_id: u32,
        donor_id: u32,
        lbl: &[u8],
        dna: &[u8],
        compile_ms: f64,
        base_us: f64,
        cand_us: f64,
        gain_pct: f64,
        bit_exact: bool,
        msg: &[u8],
    ) {
        let mut ev = Event {
            seq: self.next_seq,
            ts_ms: now_ms(),
            kind,
            shape_id,
            donor_id,
            compile_ms,
            baseline_us: base_us,
            candidate_us: cand_us,
            gain_pct,
            bit_exact,
            ..Event::default()
        };
        self.next_seq += 1;
        copy_trunc(&mut ev.label_buf, &mut ev.label_len, lbl);
        copy_trunc(&mut ev.dna_buf, &mut ev.dna_len, dna);
        copy_trunc(&mut ev.msg_buf, &mut ev.msg_len, msg);
        self.events[self.event_head] = ev;
        self.event_head = (self.event_head + 1) % MAX_EVENTS;
        if self.event_count < MAX_EVENTS {
            self.event_count += 1;
        }
    }

    /// `state.zig:416  pub fn recordSpeed`.
    pub fn record_speed(&mut self, decode_tps: f64, prefill_tps: f64) {
        if decode_tps > 0.0 {
            if self.baseline_decode_tps == 0.0 {
                self.baseline_decode_tps = decode_tps;
            }
            self.latest_decode_tps = decode_tps;
            if decode_tps > self.peak_decode_tps {
                self.peak_decode_tps = decode_tps;
            }
        }
        if prefill_tps > 0.0 {
            if self.baseline_prefill_tps == 0.0 {
                self.baseline_prefill_tps = prefill_tps;
            }
            self.latest_prefill_tps = prefill_tps;
            if prefill_tps > self.peak_prefill_tps {
                self.peak_prefill_tps = prefill_tps;
            }
        }
        let evolved = self.shapes[..self.shape_count]
            .iter()
            .filter(|s| s.promotions > 0)
            .count() as u32;
        let pt = SpeedPoint::new(decode_tps, prefill_tps, evolved, self.current_mode());
        if prefill_tps > 0.0 {
            self.prefill_speed[self.prefill_head] = pt;
            self.prefill_head = (self.prefill_head + 1) % MAX_PREFILL_POINTS;
            if self.prefill_count < MAX_PREFILL_POINTS {
                self.prefill_count += 1;
            }
        }
        if decode_tps > 0.0 {
            self.speed[self.speed_head] = pt;
            self.speed_head = (self.speed_head + 1) % MAX_SPEED_POINTS;
            if self.speed_count < MAX_SPEED_POINTS {
                self.speed_count += 1;
            }
        }
    }

    /// `state.zig:452  pub fn saveCacheLocked`.
    pub fn save_cache_locked(&self) {
        let Some(path) = self.cache_path.as_deref() else {
            return;
        };
        if let Some(dir) = std::path::Path::new(path).parent() {
            if !dir.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(dir);
            }
        }
        let mut out = String::new();
        if self.policy.commit_every != self.policy.commit_baseline {
            let _ = genome::write_policy_line(
                &mut out,
                &PolicyCache {
                    commit_every: self.policy.commit_every,
                    gain_pct: self.policy.commit_gain_pct,
                },
            );
        }
        for s in &self.shapes[..self.shape_count] {
            if s.promotions == 0 && s.active_genome == s.baseline_genome {
                continue;
            }
            let _ = genome::write_cache_line(
                &mut out,
                &CacheEntry {
                    key: s.key,
                    genome: s.active_genome,
                    baseline_us: s.baseline_us,
                    evolved_us: s.active_us,
                    gain_pct: s.gain_pct,
                    bit_exact: s.bit_exact,
                },
            );
        }
        let _ = std::fs::write(path, out.as_bytes());
    }

    /// `state.zig:476  pub fn loadCache` (returns count and optional policy
    /// record in place of the out-parameter).
    pub fn load_cache(&mut self, out: &mut [CacheEntry]) -> (usize, Option<PolicyCache>) {
        let mut policy_out = None;
        let Some(path) = self.cache_path.as_deref() else {
            return (0, policy_out);
        };
        let Ok(data) = std::fs::read(path) else {
            return (0, policy_out);
        };
        if data.len() > (2 << 20) {
            return (0, policy_out);
        }
        let text = String::from_utf8_lossy(&data);
        let mut count = 0usize;
        for line in text.split('\n') {
            if let Some(p) = genome::parse_policy_line(line) {
                policy_out = Some(p);
                continue;
            }
            if count >= out.len() {
                continue;
            }
            if let Some(entry) = genome::parse_cache_line(line) {
                if entry.genome.is_valid(&entry.key, self.policy.allow_sk) {
                    out[count] = entry;
                    count += 1;
                }
            }
        }
        (count, policy_out)
    }

    /// `state.zig:499  pub fn deleteCacheFile`.
    pub fn delete_cache_file(&self) {
        if let Some(path) = self.cache_path.as_deref() {
            let _ = std::fs::remove_file(path);
        }
    }

    /// `state.zig:513  pub fn resetLocked`.
    pub fn reset_locked(&mut self, clear_disk: bool) {
        for i in 0..self.shape_count {
            let allow_sk = self.policy.allow_sk;
            let s = &mut self.shapes[i];
            s.active_source = None;
            s.active_genome = s.baseline_genome;
            s.elites = [EliteEntry::default(); 4];
            s.lineage_len = 0;
            s.active_us = s.baseline_us;
            s.active_max_threads = s.base_max_threads;
            s.active_tgem_bytes = s.base_tgem_bytes;
            s.gain_pct = 0.0;
            s.bit_exact = true;
            s.state = ShapeState::Discovered;
            s.stage = 0;
            s.generation = 1;
            s.visited.reset();
            s.visited.insert(s.baseline_genome);
            s.space_size = explore::count_reachable(s.key, s.last_rows, allow_sk);
            s.cand_cursor = 0;
            s.transfer_cursor = 0;
            s.candidates_tested = 0;
            s.promotions = 0;
            s.code_sha256 = [b'0'; 64];
            s.tx_id = 0;
            s.witness_calls = 0;
            s.journal_depth = 0;
            s.custom = false;
            s.custom_label_len = 0;
        }
        self.hall.reset();
        self.policy.commit_every = self.policy.commit_baseline;
        self.policy.commit_gain_pct = 0.0;
        self.policy.commit_tested = 0;
        self.policy.cache_hits = 0;
        self.total_compiled = 0;
        self.total_promoted = 0;
        self.total_rejected = 0;
        self.total_transfers = 0;
        self.total_breeds = 0;
        self.total_forage_wins = 0;
        self.max_generation = 1;
        self.total_exact_checks = 0;
        self.total_exact_passes = 0;
        if clear_disk {
            self.delete_cache_file();
        }
        let msg = if clear_disk {
            "Reset all myelinated kernels and cleared disk cache"
        } else {
            "Reset all myelinated kernels back to baseline"
        };
        self.set_activity_locked(msg);
        self.push_event_locked(
            EventKind::Reset,
            0,
            b"runtime",
            b"BASELINE",
            0.0,
            0.0,
            0.0,
            0.0,
            true,
            msg.as_bytes(),
        );
    }

    /// `state.zig:562  pub fn eventsSince`.
    pub fn events_since(&self, after_seq: u64, out: &mut [Event]) -> usize {
        let mut n = 0usize;
        let ev_start = if self.event_count < MAX_EVENTS {
            0
        } else {
            self.event_head
        };
        for k in 0..self.event_count {
            let ev = self.events[(ev_start + k) % MAX_EVENTS];
            if ev.seq > after_seq && n < out.len() {
                out[n] = ev;
                n += 1;
            }
        }
        n
    }
}

/// `state.zig:582  pub fn nowMs`.
#[must_use]
pub fn now_ms() -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_millis() as i64,
        Err(_) => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u32, k: u32) -> ShapeKey {
        ShapeKey {
            n,
            k,
            bits: 4,
            group: 64,
            ..ShapeKey::default()
        }
    }

    /// Port-added: init policy/chip/model/activity/ledger path, shape
    /// discovery/roofline/role/event, mode/continuous/live changes, speed
    /// curves and event ring filtering.
    #[test]
    fn state_discovery_events_modes_and_speed() {
        let mut st = State::new(
            "Apple M5 Max",
            "toy-model",
            true,
            Some("/tmp/tf-state-cache/cache.v3".to_owned()),
        );
        assert_eq!(614.0, st.policy.chip_gbs);
        assert_eq!(48.0, st.policy.chip_tflops);
        assert!(st.policy.allow_sk);
        assert_eq!(b"Apple M5 Max", st.policy.chip());
        assert_eq!(b"toy-model", st.policy.model());
        assert_eq!(
            b"Listening for live GPU weight reads...",
            &st.activity_buf[..usize::from(st.activity_len)]
        );
        assert_eq!(Some("/tmp/tf-state-cache/receipts.jsonl".to_owned()), st.ledger.jsonl_path);
        assert_eq!(Mode::Myelin, st.current_mode());
        assert!(st.continuous.load(Ordering::Acquire));
        assert!(!st.paused.load(Ordering::Acquire));

        let k = key(100_000, 4096);
        let (idx, is_new) = st.find_or_add_locked(k, 4, false).unwrap();
        assert_eq!(0, idx);
        assert!(is_new);
        let s = &st.shapes[0];
        assert_eq!(1, s.id);
        assert_eq!(1, s.calls);
        assert_eq!(4, s.total_rows);
        assert_eq!(4, s.last_rows);
        assert_eq!(b"lm_head", s.role());
        assert_eq!(Some(2), st.find_or_add_locked(k, 8, true).map(|(i, n)| {
            assert_eq!(0, i);
            assert!(!n);
            st.shapes[0].calls
        }));
        assert_eq!(8, st.shapes[0].last_rows);
        assert_eq!(12, st.shapes[0].total_rows);
        assert!(st.shapes[0].weight_bytes > 0);
        assert!(st.shapes[0].roofline_us > 0.0);
        assert!(st.shapes[0].space_size > 0);
        assert_eq!(st.shapes[0].baseline_genome, st.shapes[0].active_genome);
        assert!(st.shapes[0].visited.contains(st.shapes[0].baseline_genome));
        assert!(st.shapes[0].heat() > 0.0);
        assert_eq!(
            st.shapes[0].baseline_genome,
            Genome::baseline(false)
        );

        // prefill long-prompt baseline selection and second shape
        let pk = ShapeKey {
            phase: Phase::Prefill,
            ..key(8192, 4096)
        };
        let (pidx, pnew) = st.find_or_add_locked(pk, 128, true).unwrap();
        assert_eq!(1, pidx);
        assert!(pnew);
        assert_eq!(Genome::baseline(true), st.shapes[1].baseline_genome);
        assert_eq!(2, st.shape_count);

        // discovered events
        let mut evs = [Event::default(); 4];
        assert_eq!(2, st.events_since(0, &mut evs));
        assert_eq!(1, evs[0].seq);
        assert_eq!(EventKind::Discovered, evs[0].kind);
        assert_eq!(1, evs[0].shape_id);
        assert_eq!(b"decode 100000x4096 q4g64 sk1", evs[0].label());
        assert!(String::from_utf8_lossy(evs[0].msg()).contains("Discovered hot lm_head"));
        assert_eq!(2, evs[1].seq);
        assert_eq!(1, st.events_since(1, &mut evs));

        st.set_mode(Mode::Baseline);
        assert_eq!(Mode::Baseline, st.current_mode());
        assert!(String::from_utf8_lossy(&st.activity_buf[..usize::from(st.activity_len)])
            .contains("static Baseline"));
        st.set_mode(Mode::Myelin);
        st.set_continuous(false);
        assert!(!st.continuous.load(Ordering::Acquire));
        st.set_live_target(1, "DNA123", JobOrigin::Transfer);
        assert_eq!(1, st.live_shape_id);
        assert_eq!(b"DNA123", &st.live_dna_buf[..usize::from(st.live_dna_len)]);
        assert_eq!(JobOrigin::Transfer, st.live_origin);
        st.clear_live_target_locked();
        assert_eq!(0, st.live_shape_id);
        assert_eq!(0, st.live_dna_len);
        st.set_activity("custom activity");
        assert_eq!(b"custom activity", &st.activity_buf[..usize::from(st.activity_len)]);

        st.shapes[0].promotions = 1;
        st.record_speed(10.0, 100.0);
        st.record_speed(12.0, 0.0);
        assert_eq!(10.0, st.baseline_decode_tps);
        assert_eq!(12.0, st.latest_decode_tps);
        assert_eq!(12.0, st.peak_decode_tps);
        assert_eq!(100.0, st.baseline_prefill_tps);
        assert_eq!(100.0, st.latest_prefill_tps);
        assert_eq!(100.0, st.peak_prefill_tps);
        assert_eq!(2, st.speed_count);
        assert_eq!(1, st.prefill_count);
        assert_eq!(1, st.speed[0].evolved_shapes);
        assert_eq!(Mode::Myelin, st.speed[0].mode);
        st.record_speed(8.0, 50.0);
        assert_eq!(12.0, st.peak_decode_tps);
        assert_eq!(8.0, st.latest_decode_tps);
        assert_eq!(3, st.speed_count);
        assert_eq!(2, st.prefill_count);

        // event ring wraps and events_since returns oldest-first
        for i in 0..MAX_EVENTS + 5 {
            st.push_event_locked(
                EventKind::Forage,
                i as u32,
                b"l",
                b"d",
                0.0,
                0.0,
                0.0,
                0.0,
                true,
                b"m",
            );
        }
        assert_eq!(MAX_EVENTS, st.event_count);
        let mut all = vec![Event::default(); MAX_EVENTS + 8];
        assert_eq!(MAX_EVENTS, st.events_since(0, &mut all));
        let first_seq = all[0].seq;
        assert_eq!(first_seq + 1, all[1].seq);
        let mut later = [Event::default(); 3];
        assert_eq!(3, st.events_since(all[MAX_EVENTS - 4].seq, &mut later));
    }

    /// Port-added: elite sorting/update/eviction/runner-up, lineage ring,
    /// reset, cache save/load round trip and deletion.
    #[test]
    fn state_elites_lineage_reset_and_cache_roundtrip() {
        let mut rec = ShapeRecord {
            active_genome: Genome {
                tn: 9,
                ..Genome::default()
            },
            ..ShapeRecord::default()
        };
        rec.record_elite(Genome { tn: 1, ..Genome::default() }, 0.0);
        assert!(!rec.elites[0].valid);
        let g1 = Genome { tn: 1, ..Genome::default() };
        let g2 = Genome { tn: 2, ..Genome::default() };
        let g3 = Genome { tn: 3, ..Genome::default() };
        let g4 = Genome { tn: 4, ..Genome::default() };
        rec.record_elite(g1, 5.0);
        rec.record_elite(g2, 3.0);
        rec.record_elite(g1, 2.0);
        assert_eq!(g1, rec.elites[0].genome);
        assert_eq!(2.0, rec.elites[0].us);
        assert_eq!(g2, rec.elites[1].genome);
        rec.record_elite(g3, 4.0);
        rec.record_elite(g4, 1.0);
        // order g4(1.0), g1(2.0), g2(3.0), g3(4.0)
        assert_eq!(g4, rec.elites[0].genome);
        assert_eq!(g1, rec.elites[1].genome);
        assert_eq!(g2, rec.elites[2].genome);
        assert_eq!(g3, rec.elites[3].genome);
        let g5 = Genome { tn: 5, ..Genome::default() };
        rec.record_elite(g5, 10.0); // slower than worst (g3=4.0), rejected
        assert_eq!(g3, rec.elites[3].genome);
        assert_eq!(Some(g4), rec.runner_up());
        rec.active_genome = g4;
        assert_eq!(Some(g1), rec.runner_up());

        for i in 0..10u16 {
            rec.record_lineage(LineageStep {
                generation: i + 1,
                ..LineageStep::default()
            });
        }
        assert_eq!(8, rec.lineage_len);
        assert_eq!(1, rec.lineage[0].generation);
        assert_eq!(10, rec.lineage[7].generation);

        let root = std::env::temp_dir().join(format!("tf-state-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let cache = root.join("cache.v3");
        let cache_text = cache.to_string_lossy().into_owned();
        let mut st = State::new("chip", "model", false, Some(cache_text.clone()));
        let k = key(64, 64);
        st.find_or_add_locked(k, 4, false).unwrap();
        let baseline = st.shapes[0].baseline_genome;
        // unchanged shape is not written
        st.policy.commit_every = 16;
        st.policy.commit_gain_pct = 3.5;
        st.save_cache_locked();
        let text0 = std::fs::read_to_string(&cache).unwrap();
        assert!(text0.starts_with("p1 16 3.50\n"));
        assert_eq!(1, text0.lines().count());

        // evolve shape: active genome differs + stats recorded
        let mut active = baseline;
        active.tn = 2;
        active.max_tg = true;
        st.shapes[0].active_genome = active;
        st.shapes[0].baseline_us = 10.0;
        st.shapes[0].active_us = 8.0;
        st.shapes[0].gain_pct = 20.0;
        st.shapes[0].bit_exact = true;
        st.shapes[0].baseline_us = 10.0;
        st.shapes[0].promotions = 1;
        st.shapes[0].elites[0] = EliteEntry {
            genome: g1,
            us: 1.0,
            valid: true,
        };
        st.shapes[0].lineage_len = 3;
        st.hall.record(policy::Regime::DecodeBatch, g1, 5.0, 1);
        st.policy.cache_hits = 7;
        st.total_compiled = 9;
        st.total_promoted = 4;
        st.total_rejected = 2;
        st.total_transfers = 3;
        st.total_breeds = 5;
        st.total_forage_wins = 6;
        st.max_generation = 12;
        st.total_exact_checks = 8;
        st.total_exact_passes = 7;
        st.save_cache_locked();
        let text1 = std::fs::read_to_string(&cache).unwrap();
        assert_eq!(1, text1.lines().filter(|l| l.starts_with("v3 ")).count());
        assert_eq!(1, text1.lines().filter(|l| l.starts_with("p1 ")).count());

        let mut out = [CacheEntry {
            key: ShapeKey::default(),
            genome: Genome::default(),
            baseline_us: 0.0,
            evolved_us: 0.0,
            gain_pct: 0.0,
            bit_exact: false,
        }; 4];
        let (n, pol) = st.load_cache(&mut out);
        assert_eq!(1, n);
        assert_eq!(Some(PolicyCache { commit_every: 16, gain_pct: 3.5 }), pol);
        assert_eq!(active, out[0].genome);
        assert_eq!(k, out[0].key);
        assert_eq!(20.0, out[0].gain_pct);

        st.reset_locked(false);
        assert_eq!(0.0, st.policy.commit_gain_pct);
        assert_eq!(4, st.policy.commit_every);
        assert_eq!(0, st.policy.commit_tested);
        assert_eq!(0, st.policy.cache_hits);
        assert_eq!(0, st.total_compiled);
        assert_eq!(0, st.total_promoted);
        assert_eq!(1, st.max_generation);
        assert!(st.hall.slice(policy::Regime::DecodeBatch).is_empty());
        let s = &st.shapes[0];
        assert_eq!(baseline, s.active_genome);
        assert_eq!(0, s.promotions);
        assert_eq!(0, s.lineage_len);
        assert!(!s.elites[0].valid);
        assert_eq!(ShapeState::Discovered, s.state);
        assert!(s.visited.contains(baseline));
        assert!(std::fs::metadata(&cache).is_ok());
        st.reset_locked(true);
        assert!(std::fs::metadata(&cache).is_err());
        let last = &st.events[(st.event_head + MAX_EVENTS - 1) % MAX_EVENTS];
        assert_eq!(EventKind::Reset, last.kind);
        assert!(String::from_utf8_lossy(last.msg()).contains("cleared disk cache"));
        st.deinit();
        let _ = std::fs::remove_dir_all(&root);
    }
}
