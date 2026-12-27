//! TF_DSV41_ROUND_PROF: a decode round's host phases, GPU time and the
//! drafter's passes, summed by launch shape.
//!
//! Host port of `zig/src/families/deepseek_v41/metal/round_prof.zig` (412
//! lines) and its seven host tests, plus one labelled port-added test for
//! `seconds_ns`. Device command-buffer timing callers stay gaps.

use std::sync::OnceLock;
use std::time::Instant;

/// The host phases of one round, in ns; `other` is what the named ones leave
/// of the round's wall time (`round_prof.zig:5  pub const Phase`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Phase {
    Prepare = 0,
    Encode = 1,
    Wait = 2,
    Choose = 3,
    Other = 4,
    Round = 5,
    CommitDone = 6,
    Gpu = 7,
    Gap = 8,
    Seam = 9,
}

pub const NPHASE: usize = 10;
/// The phase names in backing order (`@tagName`).
pub const PHASE_NAMES: [&str; NPHASE] = [
    "prepare",
    "encode",
    "wait",
    "choose",
    "other",
    "round",
    "commit_done",
    "gpu",
    "gap",
    "seam",
];

/// The drafter's passes: host wall time of each command buffer, its GPU span,
/// and a launch's `finish` (`round_prof.zig:9  pub const Event`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Event {
    IngestWall = 0,
    IngestGpu = 1,
    ProposeWall = 2,
    ProposeGpu = 3,
    Finish = 4,
    ChainWall = 5,
    ChainGpu = 6,
}

pub const NEVENT: usize = 7;
/// The event names in backing order (`@tagName`).
pub const EVENT_NAMES: [&str; NEVENT] = [
    "ingest_wall",
    "ingest_gpu",
    "propose_wall",
    "propose_gpu",
    "finish",
    "chain_wall",
    "chain_gpu",
];

/// Command buffers a round can hold (`round_prof.zig:14  pub const max_cbs`).
pub const MAX_CBS: usize = 16;
/// Samples kept per series within one summary window
/// (`round_prof.zig:16  const max_samples`).
const MAX_SAMPLES: usize = 1 << 15;
/// Rounds between summaries in the log (`round_prof.zig:18  pub const report_every`).
pub const REPORT_EVERY: u64 = 4096;
/// Row bucket labels (`round_prof.zig:19  const row_buckets`).
pub const ROW_BUCKETS: [&str; 5] = ["1", "2", "3-4", "5-8", "9-16"];

/// A GPU span in seconds as ns; zero for a negative or non-finite span, and
/// capped so the cast cannot trap (`round_prof.zig:22  pub fn secondsNs`).
#[must_use]
pub fn seconds_ns(s: f64) -> u64 {
    if s > 0.0 && s < 1e9 {
        (s * 1e9) as u64
    } else {
        0
    }
}

/// Monotonic host clock in ns (`round_prof.zig:27  fn realNow`).
fn real_now() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// A run of durations: count, sum, and the first `MAX_SAMPLES` for the
/// percentiles (`round_prof.zig:35  const Series`).
#[derive(Clone, Debug, Default)]
struct Series {
    n: u64,
    sum: u64,
    at: Vec<u32>,
}

impl Series {
    fn add(&mut self, ns: u64) {
        self.n += 1;
        self.sum += ns;
        if self.at.len() < MAX_SAMPLES {
            self.at.push(u32::try_from(ns).unwrap_or(u32::MAX));
        }
    }

    fn clear(&mut self) {
        self.n = 0;
        self.sum = 0;
        self.at.clear();
    }

    fn mean(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum as f64 / self.n as f64
        }
    }

    /// The nearest-rank percentile `q` (0 to 100) of the kept samples, in ns
    /// (`round_prof.zig:60  fn pct`).
    fn pct(&self, q: usize) -> f64 {
        let n = self.at.len();
        if n == 0 {
            return 0.0;
        }
        let mut tmp = self.at.clone();
        tmp.sort_unstable();
        let rank = (q * n).div_ceil(100).saturating_sub(1).min(n - 1);
        f64::from(tmp[rank])
    }
}

/// Rounds of one launch shape (`round_prof.zig:76  const Group`).
#[derive(Clone, Debug)]
struct Group {
    n: u64,
    phase: [Series; NPHASE],
}

impl Default for Group {
    fn default() -> Group {
        Group {
            n: 0,
            phase: std::array::from_fn(|_| Series::default()),
        }
    }
}

/// The summary's clock: replaceable by tests
/// (`round_prof.zig:124  clock`).
type Clock = Box<dyn Fn() -> u64>;

/// The round profiler (`round_prof.zig:119  pub const RoundProf`).
pub struct RoundProf {
    clock: Clock,
    pub last_end: u64,
    pub rounds: u64,
    /// rounds before the current summary window
    pub since: u64,
    /// rounds between summaries; each one starts a new window
    pub every: u64,
    groups: [[[Option<Group>; 2]; 5]; 17],
    cb_gpu: [Series; MAX_CBS],
    cb_wall: [Series; MAX_CBS],
    ev: [Series; NEVENT],
    /// Port-added test seam standing in for upstream's FailingAllocator walk
    /// on a new shape's group: consumes one failure on the next new group.
    #[cfg(test)]
    fail_next_group: bool,
}

impl Default for RoundProf {
    fn default() -> RoundProf {
        RoundProf::new()
    }
}

impl RoundProf {
    /// Upstream: `round_prof.zig:145  pub fn init`.
    #[must_use]
    pub fn new() -> RoundProf {
        RoundProf {
            clock: Box::new(real_now),
            last_end: 0,
            rounds: 0,
            since: 0,
            every: REPORT_EVERY,
            groups: std::array::from_fn(|_| std::array::from_fn(|_| [None, None])),
            cb_gpu: std::array::from_fn(|_| Series::default()),
            cb_wall: std::array::from_fn(|_| Series::default()),
            ev: std::array::from_fn(|_| Series::default()),
            #[cfg(test)]
            fail_next_group: false,
        }
    }

    /// Replace the clock (`p.clock = fakeClock` in upstream's tests).
    pub fn set_clock(&mut self, clock: impl Fn() -> u64 + 'static) {
        self.clock = Box::new(clock);
    }

    /// A round of `slots` slots over `rows` rows starts; its `seam` is the
    /// time since the last one ended (`round_prof.zig:164  pub fn begin`).
    pub fn begin(&mut self, slots: u32, rows: u32) -> Round<'_> {
        let t = (self.clock)();
        let mut ns = [0u64; NPHASE];
        if self.last_end != 0 {
            ns[Phase::Seam as usize] = t.saturating_sub(self.last_end);
        }
        Round {
            p: self,
            slots,
            rows,
            drafted: rows > slots,
            began: t,
            last: t,
            ns,
            cbs: 0,
            cb_gpu: [0; MAX_CBS],
            cb_wall: [0; MAX_CBS],
        }
    }

    /// A drafter event of `ns` (`round_prof.zig:175  pub fn event`).
    pub fn event(&mut self, e: Event, ns: u64) {
        self.ev[e as usize].add(ns);
    }

    /// Upstream: `round_prof.zig:179  pub fn rowBucket`.
    #[must_use]
    pub fn row_bucket(rows: u32) -> usize {
        if rows <= 2 {
            rows.saturating_sub(1) as usize
        } else if rows <= 4 {
            2
        } else if rows <= 8 {
            3
        } else {
            4
        }
    }

    #[allow(clippy::too_many_arguments, reason = "mirrors upstream Round's fields")]
    fn record(
        &mut self,
        slots: u32,
        rows: u32,
        drafted: bool,
        ns: [u64; NPHASE],
        cbs: u32,
        cb_gpu: [u64; MAX_CBS],
        cb_wall: [u64; MAX_CBS],
    ) {
        let slot_idx = slots.min(16) as usize;
        let bucket = Self::row_bucket(rows);
        let d = usize::from(drafted);
        if self.groups[slot_idx][bucket][d].is_none() {
            #[cfg(test)]
            if self.fail_next_group {
                self.fail_next_group = false;
                return;
            }
            self.groups[slot_idx][bucket][d] = Some(Group::default());
        }
        let last_end = self.last_end;
        let g = self.groups[slot_idx][bucket][d].as_mut().expect("group made");
        g.n += 1;
        self.rounds += 1;
        for (i, &value) in ns.iter().enumerate() {
            if i == Phase::Seam as usize && last_end == 0 {
                continue;
            }
            g.phase[i].add(value);
        }
        for i in 0..cbs as usize {
            self.cb_gpu[i].add(cb_gpu[i]);
            self.cb_wall[i].add(cb_wall[i]);
        }
        if self.rounds - self.since >= self.every {
            self.log();
            self.reset();
        }
    }

    /// A new summary window (`round_prof.zig:202  fn reset`).
    fn reset(&mut self) {
        self.since = self.rounds;
        for group in self.groups.iter_mut().flatten().flatten().flatten() {
            group.n = 0;
            for s in &mut group.phase {
                s.clear();
            }
        }
        for s in &mut self.cb_gpu {
            s.clear();
        }
        for s in &mut self.cb_wall {
            s.clear();
        }
        for s in &mut self.ev {
            s.clear();
        }
    }

    /// The summary: one line a launch shape (slots, rows, drafted or plain),
    /// the command buffers, the drafter's passes (`round_prof.zig:216  pub fn write`).
    #[must_use]
    pub fn write(&self) -> String {
        let mut out = String::new();
        if self.rounds == self.since {
            if !self.ev.iter().any(|s| s.n > 0) {
                return out;
            }
        } else {
            out.push_str(&format!(
                "dsv41 round profile: rounds {} to {} ({} rounds; mean and percentiles cover these rounds); ms mean/p50/p95\n",
                self.since + 1,
                self.rounds,
                self.rounds - self.since
            ));
        }
        for (slots, buckets) in self.groups.iter().enumerate() {
            for (b, ds) in buckets.iter().enumerate() {
                for (drafted, group) in ds.iter().enumerate() {
                    let Some(g) = group else { continue };
                    if g.n == 0 {
                        continue;
                    }
                    out.push_str(&format!(
                        "slots {slots} rows {} {} n {}:",
                        ROW_BUCKETS[b],
                        if drafted == 1 { "drafted" } else { "plain" },
                        g.n
                    ));
                    for (i, s) in g.phase.iter().enumerate() {
                        if s.n > 0 {
                            self.cell(&mut out, PHASE_NAMES[i], s);
                        }
                    }
                    out.push('\n');
                }
            }
        }
        for i in 0..MAX_CBS {
            if self.cb_gpu[i].n > 0 {
                out.push_str(&format!("command buffer {i} n {}:", self.cb_gpu[i].n));
                self.cell(&mut out, "gpu", &self.cb_gpu[i]);
                self.cell(&mut out, "wall", &self.cb_wall[i]);
                out.push('\n');
            }
        }
        for (i, s) in self.ev.iter().enumerate() {
            if s.n > 0 {
                out.push_str(&format!("drafter n {}:", s.n));
                self.cell(&mut out, EVENT_NAMES[i], s);
                out.push('\n');
            }
        }
        out
    }

    fn cell(&self, out: &mut String, name: &str, s: &Series) {
        out.push_str(&format!(
            " {name} {:.3}/{:.3}/{:.3}",
            s.mean() / 1e6,
            s.pct(50) / 1e6,
            s.pct(95) / 1e6
        ));
    }

    /// The summary to the log, a line each (`round_prof.zig:235  pub fn log`).
    pub fn log(&self) {
        for line in self.write().lines() {
            if !line.is_empty() {
                eprintln!("dsv41: {line}");
            }
        }
    }
}

/// One round being timed: the phases book their time as the round passes
/// through them (`round_prof.zig:81  pub const Round`).
pub struct Round<'a> {
    p: &'a mut RoundProf,
    pub slots: u32,
    pub rows: u32,
    pub drafted: bool,
    began: u64,
    last: u64,
    ns: [u64; NPHASE],
    cbs: u32,
    cb_gpu: [u64; MAX_CBS],
    cb_wall: [u64; MAX_CBS],
}

impl Round<'_> {
    /// Upstream: `round_prof.zig:93  pub fn now`.
    #[must_use]
    pub fn now(&self) -> u64 {
        (self.p.clock)()
    }

    /// The time since the last lap (or the start) booked to `ph`
    /// (`round_prof.zig:98  pub fn lap`).
    pub fn lap(&mut self, ph: Phase) {
        let t = (self.p.clock)();
        self.ns[ph as usize] += t.saturating_sub(self.last);
        self.last = t;
    }

    /// The time since the last lap is left to `other` (`round_prof.zig:105  pub fn skip`).
    pub fn skip(&mut self) {
        self.last = (self.p.clock)();
    }

    /// Time that passed outside the host's laps (the GPU's own clock) booked
    /// to `ph`, without moving the lap (`round_prof.zig:110  pub fn book`).
    pub fn book(&mut self, ph: Phase, ns: u64) {
        self.ns[ph as usize] += ns;
    }

    /// One command buffer of the round done: its host wall time from commit
    /// and its GPU span, in ns (`round_prof.zig:115  pub fn buffer`).
    pub fn buffer(&mut self, wall: u64, gpu: u64) {
        if self.cbs as usize >= MAX_CBS {
            return;
        }
        self.cb_wall[self.cbs as usize] = wall;
        self.cb_gpu[self.cbs as usize] = gpu;
        self.cbs += 1;
    }

    /// The round over: its wall time, the residue, and every phase into the
    /// shape's series (`round_prof.zig:123  pub fn end`).
    pub fn end(mut self) {
        let t = (self.p.clock)();
        let named = self.ns[Phase::Prepare as usize]
            + self.ns[Phase::Encode as usize]
            + self.ns[Phase::Wait as usize]
            + self.ns[Phase::Choose as usize];
        self.ns[Phase::Round as usize] = t.saturating_sub(self.began);
        self.ns[Phase::Other as usize] =
            self.ns[Phase::Round as usize].saturating_sub(named);
        let slots = self.slots;
        let rows = self.rows;
        let drafted = self.drafted;
        let ns = self.ns;
        let cbs = self.cbs;
        let cb_gpu = self.cb_gpu;
        let cb_wall = self.cb_wall;
        self.p.record(slots, rows, drafted, ns, cbs, cb_gpu, cb_wall);
        self.p.last_end = t;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    fn fake_prof(now: &Rc<Cell<u64>>) -> RoundProf {
        let mut p = RoundProf::new();
        let now = Rc::clone(now);
        p.set_clock(move || now.get());
        p
    }

    /// Mirrors `round_prof.zig:262` test "phase sums are the round's wall time with a fake clock".
    #[test]
    fn round_prof_phase_sums_are_wall_time_with_fake_clock() {
        let now = Rc::new(Cell::new(1000u64));
        let mut p = fake_prof(&now);
        let mut r = p.begin(2, 5);
        now.set(now.get() + 300);
        r.lap(Phase::Prepare);
        now.set(now.get() + 500);
        r.lap(Phase::Encode);
        now.set(now.get() + 1200);
        r.lap(Phase::Wait);
        r.buffer(1700, 1100);
        now.set(now.get() + 40);
        r.lap(Phase::Choose);
        now.set(now.get() + 60);
        r.end();
        let g = p.groups[2][3][1].as_ref().unwrap();
        assert_eq!(1, g.n);
        assert_eq!(2100, g.phase[Phase::Round as usize].sum);
        let mut sum = 0u64;
        for ph in [Phase::Prepare, Phase::Encode, Phase::Wait, Phase::Choose, Phase::Other] {
            sum += g.phase[ph as usize].sum;
        }
        assert_eq!(2100, sum);
        assert_eq!(60, g.phase[Phase::Other as usize].sum);
        assert_eq!(0, g.phase[Phase::Seam as usize].n);
        // the next round's seam is the time since this one ended
        now.set(now.get() + 250);
        let r2 = p.begin(2, 5);
        r2.end();
        assert_eq!(250, p.groups[2][3][1].as_ref().unwrap().phase[Phase::Seam as usize].sum);
    }

    /// Mirrors `round_prof.zig:295` test "the summary names every launch shape and the drafter's passes, with percentiles".
    #[test]
    fn round_prof_summary_names_shapes_and_drafter_passes() {
        let now = Rc::new(Cell::new(5u64));
        let mut p = fake_prof(&now);
        for ns in [1_000_000u64, 2_000_000, 9_000_000] {
            let mut r = p.begin(1, 1);
            now.set(now.get() + ns);
            r.lap(Phase::Wait);
            r.end();
        }
        p.event(Event::IngestWall, 4_000_000);
        let text = p.write();
        assert!(text.contains("slots 1 rows 1 plain n 3:"));
        assert!(text.contains(" wait 4.000/2.000/9.000"));
        assert!(text.contains("drafter n 1: ingest_wall 4.000/4.000/4.000"));
    }

    /// Mirrors `round_prof.zig:317` test "row buckets".
    #[test]
    fn round_prof_row_buckets() {
        assert_eq!(0, RoundProf::row_bucket(1));
        assert_eq!(1, RoundProf::row_bucket(2));
        assert_eq!(2, RoundProf::row_bucket(4));
        assert_eq!(3, RoundProf::row_bucket(8));
        assert_eq!(4, RoundProf::row_bucket(16));
    }

    /// Mirrors `round_prof.zig:325` test "a failed allocation for a new shape leaves the round unbooked and the profiler usable".
    /// Port-adapted: a test seam consumes the new-shape allocation failure.
    #[test]
    fn round_prof_failed_group_leaves_round_unbooked_and_usable() {
        let now = Rc::new(Cell::new(10u64));
        let mut p = fake_prof(&now);
        p.fail_next_group = true;
        let r = p.begin(1, 1);
        now.set(now.get() + 5);
        r.end();
        assert_eq!(0, p.rounds);
        assert!(p.groups[1][0][0].is_none());
        let r2 = p.begin(1, 1);
        now.set(now.get() + 7);
        r2.end();
        assert_eq!(1, p.rounds);
        assert_eq!(1, p.groups[1][0][0].as_ref().unwrap().n);
    }

    /// Mirrors `round_prof.zig:346` test "each periodic summary covers only the rounds since the last, and says so".
    #[test]
    fn round_prof_periodic_summary_covers_only_window() {
        let now = Rc::new(Cell::new(1u64));
        let mut p = fake_prof(&now);
        p.every = 2;
        for ns in [1_000_000u64, 1_000_000, 9_000_000] {
            let mut r = p.begin(1, 1);
            now.set(now.get() + ns);
            r.lap(Phase::Wait);
            r.end();
        }
        // the first two rounds were summarised and dropped: the third stands alone
        assert_eq!(3, p.rounds);
        assert_eq!(2, p.since);
        let g = p.groups[1][0][0].as_ref().unwrap();
        assert_eq!(1, g.n);
        assert_eq!(1, g.phase[Phase::Wait as usize].at.len());
        let text = p.write();
        assert!(text.contains("rounds 3 to 3 (1 rounds; mean and percentiles cover these rounds)"));
        assert!(text.contains(" wait 9.000/9.000/9.000"));
    }

    /// Mirrors `round_prof.zig:372` test "a summary with no round since the last one writes nothing".
    #[test]
    fn round_prof_summary_with_no_round_writes_nothing() {
        let now = Rc::new(Cell::new(1u64));
        let mut p = fake_prof(&now);
        assert_eq!("", p.write());
        let mut r = p.begin(1, 1);
        now.set(now.get() + 1_000_000);
        r.lap(Phase::Wait);
        r.end();
        assert!(p.write().contains("rounds 1 to 1 (1 rounds;"));
    }

    /// Mirrors `round_prof.zig:390` test "drafter timings drained after an exact periodic boundary reach the final summary".
    #[test]
    fn round_prof_drafter_timings_after_periodic_boundary() {
        let now = Rc::new(Cell::new(1u64));
        let mut p = fake_prof(&now);
        for _ in 0..REPORT_EVERY {
            let mut r = p.begin(1, 1);
            now.set(now.get() + 1000);
            r.lap(Phase::Wait);
            r.end();
        }
        assert_eq!(REPORT_EVERY, p.since);
        p.event(Event::ChainGpu, 7_000_000);
        p.event(Event::Finish, 2_000_000);
        let text = p.write();
        assert!(text.contains("drafter n 1: chain_gpu 7.000/7.000/7.000"));
        assert!(text.contains("drafter n 1: finish 2.000/2.000/2.000"));
        assert!(!text.contains("0 rounds"));
    }

    /// Port-added: GPU-span seconds convert to capped nanoseconds.
    #[test]
    fn round_prof_seconds_to_ns() {
        assert_eq!(1_500_000, seconds_ns(0.0015));
        assert_eq!(0, seconds_ns(0.0));
        assert_eq!(0, seconds_ns(-1.0));
        assert_eq!(0, seconds_ns(f64::NAN));
        assert_eq!(0, seconds_ns(1e9));
    }
}
