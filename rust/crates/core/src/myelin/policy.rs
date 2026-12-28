//! Myelin scratch input buffers, resident weight pools, Hall of Fame DNA
//! transfer, and online commit_every tuner.
//!
//! Host subset of `zig/src/core/myelin/policy.zig` (368 lines): constants,
//! `Regime`/`JobOrigin` verbs and compile prefixes, `regime_for`, Hall of Fame
//! entries, `CommitTuner` mirrored sweep, `RowPlan`/`compute_rows`, JSON string
//! escaping, truncating copy, chip bandwidth/compute estimates and role
//! inference, plus the upstream tuner/Hall test. Metal `Scratch` buffers and
//! `WeightPools`/`bench.WeightSet` registration stay device/bench gaps.

use super::genome::{Genome, Phase, ShapeKey};

/// `policy.zig:8  pub const max_weights_per_key`.
pub const MAX_WEIGHTS_PER_KEY: usize = 6;
/// `policy.zig:9  pub const max_weight_pools`.
pub const MAX_WEIGHT_POOLS: usize = 32;
/// `policy.zig:10  pub const max_scratch_out_bytes`.
pub const MAX_SCRATCH_OUT_BYTES: usize = 64 << 20;
/// `policy.zig:11  pub const commit_candidates`.
pub const COMMIT_CANDIDATES: [u32; 5] = [4, 8, 16, 32, 0];
/// `policy.zig:12  pub const commit_order`.
pub const COMMIT_ORDER: [usize; 10] = [0, 1, 2, 3, 4, 4, 3, 2, 1, 0];
/// `policy.zig:13  pub const commit_samples_per_slot`.
pub const COMMIT_SAMPLES_PER_SLOT: usize = 3;
/// `policy.zig:14  pub const commit_warmup_rounds`.
pub const COMMIT_WARMUP_ROUNDS: u32 = 8;

/// `policy.zig:16  pub const Regime`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Regime {
    DecodeM1 = 0,
    DecodeBatch = 1,
    Prefill = 2,
}

impl Regime {
    const COUNT: usize = 3;

    const fn index(self) -> usize {
        self as usize
    }
}

/// Why a Myelin job is running (`policy.zig:18  pub const JobOrigin`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum JobOrigin {
    #[default]
    Stage1 = 0,
    Stage2 = 1,
    Breed = 2,
    Transfer = 3,
    Cache = 4,
    Forage = 5,
    Custom = 6,
}

impl JobOrigin {
    /// `policy.zig:27  pub fn verb`.
    #[must_use]
    pub fn verb(self) -> &'static str {
        match self {
            JobOrigin::Cache => "Cache hot-swap",
            JobOrigin::Transfer => "Cross-layer transfer",
            JobOrigin::Breed => "Evolutionary breed",
            JobOrigin::Forage => "Deep forage breakthrough",
            JobOrigin::Custom => "Live custom hot-inject",
            JobOrigin::Stage1 | JobOrigin::Stage2 => "Hot-swapped",
        }
    }

    /// `policy.zig:38  pub fn compilePrefix`.
    #[must_use]
    pub fn compile_prefix(self) -> &'static str {
        match self {
            JobOrigin::Transfer => "Transferring sibling DNA",
            JobOrigin::Breed => "Breeding crossover kernel",
            JobOrigin::Cache => "Reloading cached DNA",
            JobOrigin::Forage => "Foraging novel multi-gene DNA",
            JobOrigin::Custom => "Compiling custom Metal 4",
            JobOrigin::Stage1 | JobOrigin::Stage2 => "Synthesizing Metal 4",
        }
    }
}

/// `policy.zig:51  pub fn regimeFor`.
#[must_use]
pub fn regime_for(key: ShapeKey, last_rows: u32) -> Regime {
    if key.phase == Phase::Prefill {
        return Regime::Prefill;
    }
    if last_rows <= 1 {
        Regime::DecodeM1
    } else {
        Regime::DecodeBatch
    }
}

/// `policy.zig:56  pub const HallEntry`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HallEntry {
    pub genome: Genome,
    pub gain_pct: f64,
    pub source_id: u32,
}

impl Default for HallEntry {
    fn default() -> HallEntry {
        HallEntry {
            genome: Genome::default(),
            gain_pct: 0.0,
            source_id: 0,
        }
    }
}

const HALL_PER_REGIME: usize = 6;

/// Cross-pathway memory of winning schedules per workload regime for instant
/// sibling DNA transfer (`policy.zig:63  pub const HallOfFame`).
#[derive(Clone, Debug)]
pub struct HallOfFame {
    pub entries: [[HallEntry; HALL_PER_REGIME]; Regime::COUNT],
    pub counts: [usize; Regime::COUNT],
}

impl Default for HallOfFame {
    fn default() -> HallOfFame {
        HallOfFame {
            entries: [[HallEntry::default(); HALL_PER_REGIME]; Regime::COUNT],
            counts: [0; Regime::COUNT],
        }
    }
}

impl HallOfFame {
    /// `policy.zig:67  pub fn reset`.
    pub fn reset(&mut self) {
        *self = HallOfFame::default();
    }

    /// `policy.zig:71  pub fn record`.
    pub fn record(&mut self, r: Regime, g: Genome, gain_pct: f64, source_id: u32) {
        let ri = r.index();
        let cnt = self.counts[ri];
        for e in &mut self.entries[ri][..cnt] {
            if e.genome == g {
                if gain_pct > e.gain_pct {
                    e.gain_pct = gain_pct;
                    e.source_id = source_id;
                }
                return;
            }
        }
        if cnt < HALL_PER_REGIME {
            self.entries[ri][cnt] = HallEntry {
                genome: g,
                gain_pct,
                source_id,
            };
            self.counts[ri] = cnt + 1;
            return;
        }
        let mut worst = 0usize;
        for i in 1..cnt {
            if self.entries[ri][i].gain_pct < self.entries[ri][worst].gain_pct {
                worst = i;
            }
        }
        if gain_pct > self.entries[ri][worst].gain_pct {
            self.entries[ri][worst] = HallEntry {
                genome: g,
                gain_pct,
                source_id,
            };
        }
    }

    /// `policy.zig:100  pub fn slice`.
    #[must_use]
    pub fn slice(&self, r: Regime) -> &[HallEntry] {
        let ri = r.index();
        &self.entries[ri][..self.counts[ri]]
    }
}

/// `policy.zig:106  pub const WeightKey`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WeightKey {
    pub n: u32,
    pub k: u32,
    pub bits: u8,
    pub group: u16,
}

/// `policy.zig:193  pub const CommitTuner`.
#[derive(Clone, Debug)]
pub struct CommitTuner {
    pub active_every: u32,
    pub warmup_left: u32,
    pub slot_idx: usize,
    pub slot_warmed: bool,
    pub slot_count: usize,
    pub samples: [[f64; COMMIT_SAMPLES_PER_SLOT * 2]; 5],
    pub counts: [usize; 5],
    pub medians: [f64; 5],
    pub done: bool,
}

impl Default for CommitTuner {
    fn default() -> CommitTuner {
        CommitTuner {
            active_every: 4,
            warmup_left: COMMIT_WARMUP_ROUNDS,
            slot_idx: 0,
            slot_warmed: false,
            slot_count: 0,
            samples: [[0.0; COMMIT_SAMPLES_PER_SLOT * 2]; 5],
            counts: [0; 5],
            medians: [0.0; 5],
            done: false,
        }
    }
}

impl CommitTuner {
    /// `policy.zig:209  pub fn reset`.
    pub fn reset(&mut self) {
        *self = CommitTuner::default();
    }

    /// `policy.zig:213  pub fn current`.
    #[must_use]
    pub fn current(&self) -> u32 {
        if self.done || self.warmup_left > 0 {
            return self.active_every;
        }
        COMMIT_CANDIDATES[COMMIT_ORDER[self.slot_idx]]
    }

    /// Feeds one decode round's wall time (ns); symmetric mirrored sweep
    /// cancels thermal/clock drift (`policy.zig:220  pub fn record`).
    pub fn record(&mut self, wall_ns: f64, gain_out: &mut f64) -> bool {
        if self.done || wall_ns <= 0.0 {
            return false;
        }
        if self.warmup_left > 0 {
            self.warmup_left -= 1;
            return false;
        }
        if !self.slot_warmed {
            self.slot_warmed = true;
            return false;
        }
        let ci = COMMIT_ORDER[self.slot_idx];
        let idx = self.counts[ci];
        if idx < self.samples[ci].len() {
            self.samples[ci][idx] = wall_ns;
            self.counts[ci] = idx + 1;
        }
        self.slot_count += 1;
        if self.slot_count < COMMIT_SAMPLES_PER_SLOT {
            return false;
        }
        self.slot_idx += 1;
        self.slot_warmed = false;
        self.slot_count = 0;
        if self.slot_idx < COMMIT_ORDER.len() {
            return false;
        }
        self.done = true;
        for i in 0..COMMIT_CANDIDATES.len() {
            let mut s = self.samples[i];
            s.sort_by(|a, b| a.total_cmp(b));
            self.medians[i] = 0.5 * (s[2] + s[3]);
        }
        let base = self.medians[0];
        let mut best_i = 0usize;
        for i in 1..COMMIT_CANDIDATES.len() {
            if self.medians[i] > 0.0
                && (self.medians[best_i] <= 0.0 || self.medians[i] < self.medians[best_i])
            {
                best_i = i;
            }
        }
        let gain = if base > 0.0 {
            (base - self.medians[best_i]) / base * 100.0
        } else {
            0.0
        };
        if best_i != 0 && gain >= 1.5 {
            self.active_every = COMMIT_CANDIDATES[best_i];
            *gain_out = gain;
        } else {
            self.active_every = 4;
            *gain_out = 0.0;
        }
        true
    }
}

/// `policy.zig:260  pub const RowPlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowPlan {
    pub test_rows: u32,
    pub bench_rows: u32,
}

/// `policy.zig:262  pub fn computeRows`.
#[must_use]
pub fn compute_rows(key: ShapeKey, last_rows: u32, max_dispatch_rows: u32) -> RowPlan {
    let elem_bytes: usize = if key.output_f32 { 4 } else { 2 };
    let row_bytes = (key.n as usize * elem_bytes).max(1);
    let max_safe_u = (MAX_SCRATCH_OUT_BYTES / row_bytes).max(1);
    let max_safe: u32 = if max_safe_u > u32::MAX as usize {
        u32::MAX
    } else {
        max_safe_u as u32
    };
    if key.phase == Phase::Decode {
        let b = last_rows.max(1).min(16.min(max_safe));
        let t = 16.min(max_safe);
        return RowPlan {
            test_rows: t,
            bench_rows: b,
        };
    }
    let dispatch_cap: u32 = if max_dispatch_rows >= 16 {
        max_dispatch_rows.min(2048)
    } else {
        128
    };
    let b = last_rows.min(dispatch_cap.min(max_safe)).max(1);
    let t = b.min(64.min(max_safe));
    RowPlan {
        test_rows: t,
        bench_rows: b,
    }
}

/// `policy.zig:294  pub fn writeJsonString`.
pub fn write_json_string(o: &mut String, text: &[u8]) {
    super::receipts::write_json_string(o, text);
}

/// `policy.zig:307  pub fn copyTrunc`.
pub fn copy_trunc<const N: usize>(dst: &mut [u8; N], len: &mut u8, src: &[u8]) {
    let n = src.len().min(N);
    dst[..n].copy_from_slice(&src[..n]);
    *len = n as u8;
}

/// `policy.zig:313  pub fn estimateBandwidthGbs`.
#[must_use]
pub fn estimate_bandwidth_gbs(chip_name: &str) -> f64 {
    if chip_name.contains("M5 Ultra") {
        return 1024.0;
    }
    if chip_name.contains("M5 Max") {
        return 614.0;
    }
    if chip_name.contains("Ultra") {
        return 800.0;
    }
    if chip_name.contains("M4 Max") {
        return 546.0;
    }
    if chip_name.contains("Max") {
        return 400.0;
    }
    if chip_name.contains("Pro") {
        return 273.0;
    }
    150.0
}

/// `policy.zig:323  pub fn estimateComputeTflops`.
#[must_use]
pub fn estimate_compute_tflops(chip_name: &str) -> f64 {
    if chip_name.contains("M5 Ultra") {
        return 96.0;
    }
    if chip_name.contains("M5 Max") {
        return 48.0;
    }
    if chip_name.contains("Ultra") {
        return 64.0;
    }
    if chip_name.contains("M4 Max") {
        return 36.0;
    }
    if chip_name.contains("Max") {
        return 28.0;
    }
    if chip_name.contains("Pro") {
        return 16.0;
    }
    8.0
}

/// `policy.zig:334  pub fn inferRole`.
#[must_use]
pub fn infer_role(k: ShapeKey) -> &'static str {
    if k.n >= 100_000 {
        return "lm_head";
    }
    if k.n >= 3 * k.k && k.n >= 8192 {
        return "mlp_gate_up";
    }
    if k.k >= 2 * k.n && k.k >= 8192 {
        return "mlp_down";
    }
    if !k.external_sums && k.k > k.n {
        return "gdn_out";
    }
    if !k.external_sums && k.k == k.n {
        return "attn_out";
    }
    if k.n == 2 * k.k {
        return "gdn_qkv";
    }
    if k.n > 2 * k.k {
        return "attn_q";
    }
    if k.n > k.k && k.n < 2 * k.k {
        return "gdn_zba";
    }
    if k.n < k.k {
        return "attn_kv";
    }
    "linear"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u32, k: u32) -> ShapeKey {
        ShapeKey {
            n,
            k,
            ..ShapeKey::default()
        }
    }

    /// Mirrors `policy.zig:346` test "commit tuner and hall of fame track
    /// winners cleanly".
    #[test]
    fn commit_tuner_and_hall_of_fame_track_winners_cleanly() {
        let mut t = CommitTuner::default();
        let mut gain: f64 = 0.0;
        let times = [40_000_000.0, 38_000_000.0, 34_000_000.0, 35_000_000.0, 36_000_000.0];
        for _ in 0..COMMIT_WARMUP_ROUNDS {
            assert!(!t.record(40_000_000.0, &mut gain));
        }
        let mut finished = false;
        for (si, &ci) in COMMIT_ORDER.iter().enumerate() {
            let ns = times[ci];
            assert!(!t.record(ns, &mut gain));
            for _ in 0..COMMIT_SAMPLES_PER_SLOT - 1 {
                assert!(!t.record(ns, &mut gain));
            }
            let done = t.record(ns, &mut gain);
            if si + 1 == COMMIT_ORDER.len() {
                finished = done;
            } else {
                assert!(!done);
            }
        }
        assert!(finished);
        assert_eq!(16, t.active_every);
        assert!(gain > 14.0);

        let mut hall = HallOfFame::default();
        let g = Genome {
            tn: 2,
            compact_m1: true,
            ..Genome::default()
        };
        hall.record(Regime::DecodeM1, g, 6.4, 3);
        hall.record(Regime::DecodeM1, g, 8.1, 5);
        assert_eq!(1, hall.slice(Regime::DecodeM1).len());
        assert_eq!(5, hall.slice(Regime::DecodeM1)[0].source_id);
    }

    /// Port-added: job origin wording, regime/row planning, Hall eviction,
    /// JSON/truncation helpers, chip estimates and role inference.
    #[test]
    fn policy_host_edges() {
        assert_eq!("Cache hot-swap", JobOrigin::Cache.verb());
        assert_eq!("Hot-swapped", JobOrigin::Stage1.verb());
        assert_eq!("Hot-swapped", JobOrigin::Stage2.verb());
        assert_eq!(
            "Compiling custom Metal 4",
            JobOrigin::Custom.compile_prefix()
        );
        assert_eq!("Synthesizing Metal 4", JobOrigin::Stage1.compile_prefix());
        assert_eq!(
            Regime::Prefill,
            regime_for(
                ShapeKey {
                    phase: Phase::Prefill,
                    ..ShapeKey::default()
                },
                1
            )
        );
        assert_eq!(Regime::DecodeM1, regime_for(key(64, 64), 1));
        assert_eq!(Regime::DecodeBatch, regime_for(key(64, 64), 2));
        let dec = compute_rows(key(64, 64), 99, 0);
        assert_eq!((16, 16), (dec.test_rows, dec.bench_rows));
        let prefill = compute_rows(
            ShapeKey {
                phase: Phase::Prefill,
                ..key(64, 64)
            },
            4096,
            32,
        );
        assert_eq!((32, 32), (prefill.test_rows, prefill.bench_rows));
        let capped = compute_rows(
            ShapeKey {
                phase: Phase::Prefill,
                output_f32: true,
                ..key(1, 1)
            },
            4096,
            4096,
        );
        assert_eq!((64, 2048), (capped.test_rows, capped.bench_rows));

        let mut hall = HallOfFame::default();
        for i in 0..6u8 {
            let g = Genome {
                tn: i + 1,
                ..Genome::default()
            };
            hall.record(Regime::Prefill, g, f64::from(i) + 1.0, u32::from(i));
        }
        // full list rejects lower gains and replaces the worst slot on higher
        hall.record(
            Regime::Prefill,
            Genome {
                tn: 9,
                ..Genome::default()
            },
            0.5,
            9,
        );
        assert_eq!(6, hall.slice(Regime::Prefill).len());
        let (wi, worst) = hall
            .slice(Regime::Prefill)
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.gain_pct.total_cmp(&b.1.gain_pct))
            .unwrap();
        let replaced = hall.slice(Regime::Prefill)[wi];
        assert_eq!(1, replaced.genome.tn);
        assert_eq!(worst.gain_pct, 1.0);
        let high = Genome {
            tn: 9,
            ..Genome::default()
        };
        hall.record(Regime::Prefill, high, 99.0, 7);
        assert!(hall.slice(Regime::Prefill).iter().any(|e| e.genome == high));
        hall.reset();
        assert_eq!(0, hall.slice(Regime::Prefill).len());

        let mut out = String::new();
        write_json_string(&mut out, b"a\"b\\c\n\t\x01");
        assert_eq!("\"a\\\"b\\\\c\\n\\t\\u0001\"", out);
        let mut buf = [0u8; 4];
        let mut len = 0u8;
        copy_trunc(&mut buf, &mut len, b"abcdef");
        assert_eq!(&b"abcd"[..], &buf);
        assert_eq!(4, len);
        assert_eq!(1024.0, estimate_bandwidth_gbs("Apple M5 Ultra"));
        assert_eq!(546.0, estimate_bandwidth_gbs("M4 Max"));
        assert_eq!(150.0, estimate_bandwidth_gbs("unknown"));
        assert_eq!(96.0, estimate_compute_tflops("Apple M5 Ultra"));
        assert_eq!(36.0, estimate_compute_tflops("M4 Max"));
        assert_eq!(8.0, estimate_compute_tflops("unknown"));

        assert_eq!("lm_head", infer_role(key(100_000, 4096)));
        assert_eq!("mlp_gate_up", infer_role(key(16_384, 4096)));
        assert_eq!("mlp_down", infer_role(key(4096, 16_384)));
        let mut k = key(64, 128);
        k.external_sums = false;
        assert_eq!("gdn_out", infer_role(k));
        k.n = 128;
        assert_eq!("attn_out", infer_role(k));
        assert_eq!("gdn_qkv", infer_role(key(128, 64)));
        assert_eq!("attn_q", infer_role(key(200, 64)));
        assert_eq!("gdn_zba", infer_role(key(96, 64)));
        assert_eq!("attn_kv", infer_role(key(32, 64)));
        assert_eq!("linear", infer_role(key(64, 64)));
    }
}
