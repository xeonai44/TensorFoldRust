//! TF_DSV41_ROUND_PROF: a decode round's host phases, GPU time and the
//! drafter's passes, summed by launch shape.
//!
//! Port of `zig/src/families/deepseek_v41/metal/round_prof.zig` (412 lines).
//! The test allocator's injected allocation failure has no Rust equivalent,
//! so that one upstream walk is not reproduced (recorded in the map).

use std::rc::Rc;

/// The host phases of one round, in ns; `Other` is what the named ones leave
/// of the round's wall time (round_prof.zig:5 Phase).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Prepare,
    Encode,
    Wait,
    Choose,
    Other,
    Round,
    CommitDone,
    Gpu,
    Gap,
    Seam,
}

impl Phase {
    pub const ALL: [Phase; 10] = [
        Phase::Prepare,
        Phase::Encode,
        Phase::Wait,
        Phase::Choose,
        Phase::Other,
        Phase::Round,
        Phase::CommitDone,
        Phase::Gpu,
        Phase::Gap,
        Phase::Seam,
    ];

    fn index(self) -> usize {
        self as usize
    }

    /// The upstream name of the phase.
    pub fn tag(self) -> &'static str {
        match self {
            Phase::Prepare => "prepare",
            Phase::Encode => "encode",
            Phase::Wait => "wait",
            Phase::Choose => "choose",
            Phase::Other => "other",
            Phase::Round => "round",
            Phase::CommitDone => "commit_done",
            Phase::Gpu => "gpu",
            Phase::Gap => "gap",
            Phase::Seam => "seam",
        }
    }
}

/// The drafter's passes: host wall time of each command buffer, its GPU span,
/// and a launch's `finish` (round_prof.zig:8 Event).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    IngestWall,
    IngestGpu,
    ProposeWall,
    ProposeGpu,
    Finish,
    ChainWall,
    ChainGpu,
}

impl Event {
    pub const ALL: [Event; 7] = [
        Event::IngestWall,
        Event::IngestGpu,
        Event::ProposeWall,
        Event::ProposeGpu,
        Event::Finish,
        Event::ChainWall,
        Event::ChainGpu,
    ];

    fn index(self) -> usize {
        self as usize
    }

    pub fn tag(self) -> &'static str {
        match self {
            Event::IngestWall => "ingest_wall",
            Event::IngestGpu => "ingest_gpu",
            Event::ProposeWall => "propose_wall",
            Event::ProposeGpu => "propose_gpu",
            Event::Finish => "finish",
            Event::ChainWall => "chain_wall",
            Event::ChainGpu => "chain_gpu",
        }
    }
}

/// Command buffers a round can hold (round_prof.zig:12).
pub const MAX_CBS: usize = 16;
/// Samples kept per series within one summary window (round_prof.zig:14).
const MAX_SAMPLES: usize = 1 << 15;
/// Rounds between summaries in the log (round_prof.zig:16).
pub const REPORT_EVERY: u64 = 4096;
const ROW_BUCKETS: [&str; 5] = ["1", "2", "3-4", "5-8", "9-16"];
/// The planes' fixed capacity (round_prof.zig:75).
pub const MAX_PLANES: usize = 256;

/// A GPU span in seconds as ns; zero for a negative or non-finite span
/// (round_prof.zig:20 secondsNs).
pub fn seconds_ns(s: f64) -> u64 {
    if s > 0.0 && s < 1e9 {
        (s * 1e9) as u64
    } else {
        0
    }
}

/// The process clock in ns.
pub fn real_now() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let start = START.get_or_init(std::time::Instant::now);
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// A run of durations: count, sum and the first samples for the percentiles
/// (round_prof.zig:31 Series).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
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
            self.at.push(ns.min(u64::from(u32::MAX)) as u32);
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
    /// (round_prof.zig:57 pct).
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

/// Rounds of one launch shape (round_prof.zig:68 Group).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Group {
    n: u64,
    phase: [Series; Phase::ALL.len()],
}

impl Group {
    fn new() -> Group {
        Group {
            n: 0,
            phase: std::array::from_fn(|_| Series::default()),
        }
    }
}

/// One round being timed (round_prof.zig:71 Round).
pub struct Round<'a> {
    p: &'a mut RoundProf,
    slots: u32,
    rows: u32,
    drafted: bool,
    began: u64,
    last: u64,
    ns: [u64; Phase::ALL.len()],
    cbs: u32,
    cb_gpu: [u64; MAX_CBS],
    cb_wall: [u64; MAX_CBS],
}

impl Round<'_> {
    /// The profiler's clock.
    pub fn now(&self) -> u64 {
        (self.p.clock)()
    }

    /// The time since the last lap (or the start) booked to `ph`
    /// (round_prof.zig:88 lap).
    pub fn lap(&mut self, ph: Phase) {
        let t = (self.p.clock)();
        self.ns[ph.index()] += t.saturating_sub(self.last);
        self.last = t;
    }

    /// The time since the last lap is left to `other` (round_prof.zig:95
    /// skip).
    pub fn skip(&mut self) {
        self.last = (self.p.clock)();
    }

    /// Time that passed outside the host's laps booked to `ph`
    /// (round_prof.zig:100 book).
    pub fn book(&mut self, ph: Phase, ns: u64) {
        self.ns[ph.index()] += ns;
    }

    /// One command buffer done: its host wall time and GPU span, in ns
    /// (round_prof.zig:105 buffer).
    pub fn buffer(&mut self, wall: u64, gpu: u64) {
        if self.cbs as usize >= MAX_CBS {
            return;
        }
        self.cb_wall[self.cbs as usize] = wall;
        self.cb_gpu[self.cbs as usize] = gpu;
        self.cbs += 1;
    }

    /// The round over: its wall time, the residue, and every phase into the
    /// shape's series (round_prof.zig:113 end).
    pub fn end(&mut self) {
        let t = (self.p.clock)();
        let named = self.ns[Phase::Prepare.index()]
            + self.ns[Phase::Encode.index()]
            + self.ns[Phase::Wait.index()]
            + self.ns[Phase::Choose.index()];
        self.ns[Phase::Round.index()] = t.saturating_sub(self.began);
        self.ns[Phase::Other.index()] = self.ns[Phase::Round.index()].saturating_sub(named);
        let booked = Booked {
            slots: self.slots,
            rows: self.rows,
            drafted: self.drafted,
            ns: self.ns,
            cbs: self.cbs,
            cb_gpu: self.cb_gpu,
            cb_wall: self.cb_wall,
        };
        self.p.add(&booked);
        self.p.last_end = t;
    }
}

/// The finished round's fields the bookkeeping reads.
struct Booked {
    slots: u32,
    rows: u32,
    drafted: bool,
    ns: [u64; Phase::ALL.len()],
    cbs: u32,
    cb_gpu: [u64; MAX_CBS],
    cb_wall: [u64; MAX_CBS],
}

/// The clock a profiler reads.
pub type Clock = Rc<dyn Fn() -> u64>;

/// The round profiler (round_prof.zig:123 RoundProf).
pub struct RoundProf {
    pub clock: Clock,
    pub last_end: u64,
    pub rounds: u64,
    /// Rounds before the current summary window.
    pub since: u64,
    /// Rounds between summaries; each one starts a new window.
    pub every: u64,
    groups: [[[Option<Box<Group>>; 2]; ROW_BUCKETS.len()]; 17],
    cb_gpu: [Series; MAX_CBS],
    cb_wall: [Series; MAX_CBS],
    ev: [Series; Event::ALL.len()],
}

impl RoundProf {
    /// A profiler over `clock`.
    pub fn new(clock: Clock) -> RoundProf {
        RoundProf {
            clock,
            last_end: 0,
            rounds: 0,
            since: 0,
            every: REPORT_EVERY,
            groups: std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| None))),
            cb_gpu: std::array::from_fn(|_| Series::default()),
            cb_wall: std::array::from_fn(|_| Series::default()),
            ev: std::array::from_fn(|_| Series::default()),
        }
    }

    /// A round of `slots` slots over `rows` rows starts; its seam is the time
    /// since the last one ended (round_prof.zig:156 begin).
    pub fn begin(&mut self, slots: u32, rows: u32) -> Round<'_> {
        let t = (self.clock)();
        let mut ns = [0u64; Phase::ALL.len()];
        if self.last_end != 0 {
            ns[Phase::Seam.index()] = t.saturating_sub(self.last_end);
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

    /// A drafter event of `ns` (round_prof.zig:164 event).
    pub fn event(&mut self, e: Event, ns: u64) {
        self.ev[e.index()].add(ns);
    }

    /// The row bucket of a row count (round_prof.zig:168 rowBucket).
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

    fn add(&mut self, r: &Booked) {
        let slots = (r.slots as usize).min(16);
        let bucket = Self::row_bucket(r.rows);
        let drafted = usize::from(r.drafted);
        if self.groups[slots][bucket][drafted].is_none() {
            self.groups[slots][bucket][drafted] = Some(Box::new(Group::new()));
        }
        let g = self.groups[slots][bucket][drafted]
            .as_mut()
            .expect("just made");
        g.n += 1;
        self.rounds += 1;
        for (i, ns) in r.ns.iter().enumerate() {
            let ph = Phase::ALL[i];
            if ph == Phase::Seam && self.last_end == 0 {
                continue;
            }
            g.phase[i].add(*ns);
        }
        for i in 0..r.cbs as usize {
            self.cb_gpu[i].add(r.cb_gpu[i]);
            self.cb_wall[i].add(r.cb_wall[i]);
        }
        if self.rounds - self.since >= self.every {
            self.log();
            self.reset();
        }
    }

    /// A new summary window: every series and count starts again
    /// (round_prof.zig:203 reset).
    fn reset(&mut self) {
        self.since = self.rounds;
        for bs in &mut self.groups {
            for ds in bs {
                for gg in ds.iter_mut().flatten() {
                    gg.n = 0;
                    for s in &mut gg.phase {
                        s.clear();
                    }
                }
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

    /// The summary: one line a launch shape, the command buffers, the
    /// drafter's passes (round_prof.zig:215 write).
    pub fn write(&self, w: &mut impl std::fmt::Write) -> std::fmt::Result {
        if self.rounds == self.since {
            let pending = self.ev.iter().any(|s| s.n > 0);
            if !pending {
                return Ok(());
            }
        } else {
            writeln!(
                w,
                "dsv41 round profile: rounds {} to {} ({} rounds; mean and percentiles cover these rounds); ms mean/p50/p95",
                self.since + 1,
                self.rounds,
                self.rounds - self.since
            )?;
        }
        for (slots, bs) in self.groups.iter().enumerate() {
            for (b, ds) in bs.iter().enumerate() {
                for (drafted, g) in ds.iter().enumerate() {
                    let Some(gg) = g else { continue };
                    if gg.n == 0 {
                        continue;
                    }
                    write!(
                        w,
                        "slots {slots} rows {} {} n {}:",
                        ROW_BUCKETS[b],
                        if drafted == 1 { "drafted" } else { "plain" },
                        gg.n
                    )?;
                    for (i, s) in gg.phase.iter().enumerate() {
                        if s.n > 0 {
                            self.cell(w, Phase::ALL[i].tag(), s)?;
                        }
                    }
                    writeln!(w)?;
                }
            }
        }
        for (i, (g, wl)) in self.cb_gpu.iter().zip(&self.cb_wall).enumerate() {
            if g.n > 0 {
                write!(w, "command buffer {i} n {}:", g.n)?;
                self.cell(w, "gpu", g)?;
                self.cell(w, "wall", wl)?;
                writeln!(w)?;
            }
        }
        for (i, s) in self.ev.iter().enumerate() {
            if s.n > 0 {
                write!(w, "drafter n {}:", s.n)?;
                self.cell(w, Event::ALL[i].tag(), s)?;
                writeln!(w)?;
            }
        }
        Ok(())
    }

    fn cell(&self, w: &mut impl std::fmt::Write, name: &str, s: &Series) -> std::fmt::Result {
        write!(
            w,
            " {} {:.3}/{:.3}/{:.3}",
            name,
            s.mean() / 1e6,
            s.pct(50) / 1e6,
            s.pct(95) / 1e6
        )
    }

    /// The summary as text.
    pub fn summary(&self) -> String {
        let mut out = String::new();
        let _ = self.write(&mut out);
        out
    }

    /// The summary to stderr, a line each (round_prof.zig:247 log).
    pub fn log(&self) {
        for line in self.summary().lines() {
            eprintln!("dsv41: {line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn fake() -> (Rc<Cell<u64>>, Clock) {
        let now = Rc::new(Cell::new(0u64));
        let c = now.clone();
        (now, Rc::new(move || c.get()))
    }

    /// Upstream's first walk (round_prof.zig:262): phase sums are the round's
    /// wall time.
    #[test]
    fn phase_sums_are_the_rounds_wall_time() {
        let (now, clock) = fake();
        let mut p = RoundProf::new(clock);
        now.set(1000);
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
        assert_eq!(g.n, 1);
        assert_eq!(g.phase[Phase::Round.index()].sum, 2100);
        let mut sum = 0;
        for ph in [
            Phase::Prepare,
            Phase::Encode,
            Phase::Wait,
            Phase::Choose,
            Phase::Other,
        ] {
            sum += g.phase[ph.index()].sum;
        }
        assert_eq!(sum, 2100);
        assert_eq!(g.phase[Phase::Other.index()].sum, 60);
        assert_eq!(g.phase[Phase::Seam.index()].n, 0);
        // the next round's seam is the time since this one ended
        now.set(now.get() + 250);
        let mut r2 = p.begin(2, 5);
        r2.end();
        assert_eq!(
            p.groups[2][3][1].as_ref().unwrap().phase[Phase::Seam.index()].sum,
            250
        );
    }

    /// Upstream's second walk (round_prof.zig:295): the summary names every
    /// launch shape and the drafter's passes, with percentiles.
    #[test]
    fn the_summary_names_shapes_and_passes() {
        let (now, clock) = fake();
        let mut p = RoundProf::new(clock);
        now.set(5);
        for ns in [1_000_000u64, 2_000_000, 9_000_000] {
            let mut r = p.begin(1, 1);
            now.set(now.get() + ns);
            r.lap(Phase::Wait);
            r.end();
        }
        p.event(Event::IngestWall, 4_000_000);
        let text = p.summary();
        assert!(text.contains("slots 1 rows 1 plain n 3:"));
        assert!(text.contains(" wait 4.000/2.000/9.000"));
        assert!(text.contains("drafter n 1: ingest_wall 4.000/4.000/4.000"));
    }

    /// Upstream's third walk (round_prof.zig:317): row buckets.
    #[test]
    fn row_buckets() {
        assert_eq!(RoundProf::row_bucket(1), 0);
        assert_eq!(RoundProf::row_bucket(2), 1);
        assert_eq!(RoundProf::row_bucket(4), 2);
        assert_eq!(RoundProf::row_bucket(8), 3);
        assert_eq!(RoundProf::row_bucket(16), 4);
    }

    /// Upstream's fifth walk (round_prof.zig:346): each periodic summary
    /// covers only the rounds since the last.
    #[test]
    fn each_periodic_summary_covers_only_new_rounds() {
        let (now, clock) = fake();
        let mut p = RoundProf::new(clock);
        p.every = 2;
        now.set(1);
        for ns in [1_000_000u64, 2_000_000, 9_000_000] {
            let mut r = p.begin(1, 1);
            now.set(now.get() + ns);
            r.lap(Phase::Wait);
            r.end();
        }
        assert_eq!(p.rounds, 3);
        assert_eq!(p.since, 2);
        let g = p.groups[1][0][0].as_ref().unwrap();
        assert_eq!(g.n, 1);
        assert_eq!(g.phase[Phase::Wait.index()].at.len(), 1);
        let text = p.summary();
        assert!(text.contains("rounds 3 to 3 (1 rounds; mean and percentiles cover these rounds)"));
        assert!(text.contains(" wait 9.000/9.000/9.000"));
    }

    /// Upstream's sixth walk (round_prof.zig:372): a summary with no round
    /// since the last writes nothing.
    #[test]
    fn an_empty_summary_writes_nothing() {
        let (now, clock) = fake();
        let mut p = RoundProf::new(clock);
        now.set(1);
        assert_eq!(p.summary(), "");
        let mut r = p.begin(1, 1);
        now.set(now.get() + 1_000_000);
        r.lap(Phase::Wait);
        r.end();
        assert!(p.summary().contains("rounds 1 to 1 (1 rounds;"));
    }

    /// Upstream's seventh walk (round_prof.zig:390): drafter timings drained
    /// after an exact periodic boundary reach the final summary.
    #[test]
    fn drafter_timings_after_a_boundary_reach_the_summary() {
        let (now, clock) = fake();
        let mut p = RoundProf::new(clock);
        now.set(1);
        for _ in 0..REPORT_EVERY {
            let mut r = p.begin(1, 1);
            now.set(now.get() + 1000);
            r.lap(Phase::Wait);
            r.end();
        }
        assert_eq!(p.since, REPORT_EVERY);
        p.event(Event::ChainGpu, 7_000_000);
        p.event(Event::Finish, 2_000_000);
        let text = p.summary();
        assert!(text.contains("drafter n 1: chain_gpu 7.000/7.000/7.000"));
        assert!(text.contains("drafter n 1: finish 2.000/2.000/2.000"));
        assert!(!text.contains("0 rounds"));
    }
}
