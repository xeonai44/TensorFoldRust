//! GLM Metal verify windows: GPU time, idle gaps and host phases by window
//! shape, summarized when streams end.
//!
//! Port of `zig/src/families/glm/round_prof.zig` (270 lines). The upstream
//! `mach_absolute_time` hooks become caller-supplied tick readings so the
//! host record is deterministic and safe; the environment row is the existing
//! core registry's `GLM_ROUND_PROF`.

use tensorfold_core::environment;
use tensorfold_core::environment_read::{self, ReadEnvironment};

const TICKS_PER_MS: f64 = 24e3;
const BIN_MS: f64 = 0.05;
const N_BINS: usize = 400;

/// What a round measures: the window's own times, then the host phases
/// between one window and the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    Gpu,
    Gap,
    Ahead,
    Encode,
    Wait,
    Picks,
    Lane,
    Keeps,
    Drafts,
}

pub const N_METRICS: usize = 9;

const METRICS: [Metric; N_METRICS] = [
    Metric::Gpu,
    Metric::Gap,
    Metric::Ahead,
    Metric::Encode,
    Metric::Wait,
    Metric::Picks,
    Metric::Lane,
    Metric::Keeps,
    Metric::Drafts,
];

impl Metric {
    #[must_use]
    pub fn index(self) -> usize {
        match self {
            Metric::Gpu => 0,
            Metric::Gap => 1,
            Metric::Ahead => 2,
            Metric::Encode => 3,
            Metric::Wait => 4,
            Metric::Picks => 5,
            Metric::Lane => 6,
            Metric::Keeps => 7,
            Metric::Drafts => 8,
        }
    }

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Metric::Gpu => "gpu",
            Metric::Gap => "gap",
            Metric::Ahead => "ahead",
            Metric::Encode => "encode",
            Metric::Wait => "wait",
            Metric::Picks => "picks",
            Metric::Lane => "lane",
            Metric::Keeps => "keeps",
            Metric::Drafts => "drafts",
        }
    }
}

const ROW_BUCKETS: [&str; 5] = ["1", "2", "3-4", "5-8", "9-16"];
pub const N_GROUPS: usize = ROW_BUCKETS.len() * 3 * 2;

/// A window's shape and the clock readings its times come from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Window {
    pub rows: u32,
    pub streams: u32,
    pub drafted: u32,
    pub t_in: u64,
    pub committed: u64,
    pub ret: u64,
    pub gpu: [f64; 2],
    pub ahead: [f64; 2],
    pub last_end: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stat {
    pub sum: f64,
    pub max: f64,
    pub bins: [u32; N_BINS + 1],
}

impl Default for Stat {
    fn default() -> Stat {
        Stat {
            sum: 0.0,
            max: 0.0,
            bins: [0; N_BINS + 1],
        }
    }
}

impl Stat {
    fn add(&mut self, ms: f64) {
        self.sum += ms;
        self.max = self.max.max(ms);
        let at = (ms.max(0.0) / BIN_MS).min(N_BINS as f64) as usize;
        self.bins[at] += 1;
    }

    /// The bin edge at or above fraction `q` of `n` values; the overflow bin
    /// answers with the largest value.
    ///
    /// Upstream: `round_prof.zig:37  fn quantile`.
    #[must_use]
    pub fn quantile(&self, n: u64, q: f64) -> f64 {
        let want: u64 = ((q * n as f64).ceil() as u64).max(1);
        let mut seen: u64 = 0;
        for (i, &c) in self.bins.iter().enumerate() {
            seen += u64::from(c);
            if seen >= want {
                return if i == N_BINS {
                    self.max
                } else {
                    (((i + 1) as f64) * BIN_MS).min(self.max)
                };
            }
        }
        self.max
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Group {
    pub n: u64,
    pub stats: [Stat; N_METRICS],
}

/// Every field is valid all zero: `create` clears the whole record.
#[derive(Debug, PartialEq)]
pub struct Prof {
    pub groups: [Group; N_GROUPS],
    pub pend: [f64; N_METRICS],
    pub pend_group: usize,
    pub pend_live: bool,
    pub verify_end: u64,
    pub lane_open: bool,
    pub windows: u64,
    pub reported: u64,
    pub queued: u64,
    pub keeps: u64,
    pub partial: u64,
    pub kept_rows: u64,
    pub window_rows: u64,
    pub drafted_rows: u64,
}

impl Default for Prof {
    fn default() -> Prof {
        Prof {
            groups: [Group::default(); N_GROUPS],
            pend: [0.0; N_METRICS],
            pend_group: 0,
            pend_live: false,
            verify_end: 0,
            lane_open: false,
            windows: 0,
            reported: 0,
            queued: 0,
            keeps: 0,
            partial: 0,
            kept_rows: 0,
            window_rows: 0,
            drafted_rows: 0,
        }
    }
}

impl Prof {
    /// The round in progress joins its group's histograms.
    ///
    /// Upstream: `round_prof.zig:92  fn finish`.
    pub fn finish(&mut self) {
        if !self.pend_live {
            return;
        }
        let g = &mut self.groups[self.pend_group];
        g.n += 1;
        for (s, ms) in g.stats.iter_mut().zip(self.pend) {
            s.add(ms);
        }
        self.pend_live = false;
    }
}

fn row_bucket(rows: u32) -> usize {
    if rows <= 2 {
        if rows == 0 { 0 } else { (rows - 1) as usize }
    } else if rows <= 4 {
        2
    } else if rows <= 8 {
        3
    } else {
        4
    }
}

/// The group of a window's rows, streams and whether any draft rows rode in
/// it.
///
/// Upstream: `round_prof.zig:108  pub fn group`.
#[must_use]
pub fn group(rows: u32, streams: u32, drafted: bool) -> usize {
    (row_bucket(rows) * 3 + streams.clamp(1, 3) as usize - 1) * 2 + usize::from(drafted)
}

/// GLM_ROUND_PROF on: the record, else null (every hook then costs one
/// branch and no clock read).
///
/// Upstream: `round_prof.zig:115  pub fn create`.
///
/// # Errors
/// The core registry's refusal for a malformed text.
pub fn create(raw: Option<&str>) -> Result<Option<Box<Prof>>, environment::Error> {
    if !environment_read::value::<bool>("GLM_ROUND_PROF", raw, false)? {
        return Ok(None);
    }
    Ok(Some(Box::new(Prof::default())))
}

/// `create` over an injected environment; the process environment's wrapper
/// is [`from_environment`].
///
/// # Errors
/// The core registry's refusal for a malformed text.
pub fn create_with<E: ReadEnvironment>(
    env: &E,
    default: bool,
) -> Result<Option<Box<Prof>>, environment::Error> {
    let raw = env.get("GLM_ROUND_PROF");
    let enabled = match environment_read::parse("GLM_ROUND_PROF", raw.as_deref())? {
        Some(n) => n != 0,
        None => default,
    };
    Ok(if enabled { Some(Box::new(Prof::default())) } else { None })
}

/// The process environment's row (upstream `round_prof.zig:123  fromEnvironment`).
///
/// # Errors
/// The core registry's refusal for a malformed text.
pub fn from_environment() -> Result<Option<Box<Prof>>, environment::Error> {
    Ok(if environment_read::read::<bool>("GLM_ROUND_PROF", false)? {
        Some(Box::new(Prof::default()))
    } else {
        None
    })
}

/// A clock reading for `since`, or 0 with the profile off.
///
/// Upstream: `round_prof.zig:129  pub fn tick`; `now` is the host tick
/// reading (mach_absolute_time upstream).
#[must_use]
pub fn tick(p: Option<&Prof>, now: u64) -> u64 {
    if p.is_some() { now } else { 0 }
}

/// The host time from `t0` to `now` added to this round's `which` phase.
///
/// Upstream: `round_prof.zig:134  pub fn since`.
pub fn since(p: Option<&mut Prof>, which: Metric, t0: u64, now: u64) {
    let Some(q) = p else { return };
    q.pend[which.index()] += millis(now.saturating_sub(t0));
}

fn millis(ticks: u64) -> f64 {
    ticks as f64 / TICKS_PER_MS
}

/// A window ran: the previous round is complete, this one's times are taken.
///
/// Upstream: `round_prof.zig:143  pub fn window`.
pub fn window(p: &mut Prof, w: Window) {
    p.finish();
    let first = if w.ahead[1] > 0.0 { w.ahead[0] } else { w.gpu[0] };
    p.pend = [0.0; N_METRICS];
    p.pend[Metric::Gpu.index()] = (w.gpu[1] - w.gpu[0]) * 1e3;
    p.pend[Metric::Gap.index()] = if w.last_end > 0.0 {
        (first - w.last_end).max(0.0) * 1e3
    } else {
        0.0
    };
    p.pend[Metric::Ahead.index()] = (w.ahead[1] - w.ahead[0]) * 1e3;
    p.pend[Metric::Encode.index()] = millis(w.committed.saturating_sub(w.t_in));
    p.pend[Metric::Wait.index()] = millis(w.ret.saturating_sub(w.committed));
    p.pend_group = group(w.rows, w.streams, w.drafted > 0);
    p.pend_live = true;
    p.windows += 1;
    p.window_rows += u64::from(w.rows);
    p.drafted_rows += u64::from(w.drafted);
}

/// The window's picks are on the host: the lane core's accept time starts.
///
/// Upstream: `round_prof.zig:163  pub fn verified`.
pub fn verified(p: Option<&mut Prof>, now: u64) {
    let Some(q) = p else { return };
    q.verify_end = now;
    q.lane_open = true;
}

/// The lane core finished accepting: its time since `verified`, once a round.
///
/// Upstream: `round_prof.zig:171  pub fn laneEnd`.
pub fn lane_end(p: Option<&mut Prof>, now: u64) {
    let Some(q) = p else { return };
    if !q.lane_open {
        return;
    }
    q.lane_open = false;
    q.pend[Metric::Lane.index()] += millis(now.saturating_sub(q.verify_end));
}

/// One stream's keep: `kept` of the window's `rows` stay.
///
/// Upstream: `round_prof.zig:180  pub fn kept`.
pub fn kept(p: &mut Prof, n: u32, rows: u32) {
    p.keeps += 1;
    p.partial += u64::from(n < rows);
    p.kept_rows += u64::from(n);
}

/// The summary, once there is a window since the last one. The port returns
/// the log lines instead of writing them, so tests and hosts can inspect them.
///
/// Upstream: `round_prof.zig:187  pub fn report`.
#[must_use]
pub fn report(p: Option<&mut Prof>) -> Vec<String> {
    let Some(q) = p else {
        return Vec::new();
    };
    q.finish();
    if q.windows == q.reported {
        return Vec::new();
    }
    q.reported = q.windows;
    let mut lines = vec![format!(
        "glm round prof: {} windows, {} queued one-row rounds, {} keeps ({} partial), {} rows kept of {} ({} drafted)",
        q.windows, q.queued, q.keeps, q.partial, q.kept_rows, q.window_rows, q.drafted_rows
    )];
    for (i, g) in q.groups.iter().enumerate() {
        if g.n == 0 {
            continue;
        }
        lines.push(format!(
            "glm round prof: rows {}, streams {}{}, {}: {} windows (ms: mean p50 p90 max)",
            ROW_BUCKETS[i / 6],
            (i / 2) % 3 + 1,
            if (i / 2) % 3 == 2 { "+" } else { "" },
            if i % 2 == 1 { "drafted" } else { "plain" },
            g.n
        ));
        for (m, s) in g.stats.iter().enumerate() {
            lines.push(line(METRICS[m].name(), s, g.n));
        }
    }
    lines
}

/// Upstream: `round_prof.zig:201  fn line`.
#[must_use]
pub fn line(name: &str, s: &Stat, n: u64) -> String {
    let nf = n as f64;
    format!(
        "  {name:<7} {:8.2} {:8.2} {:8.2} {:8.2}",
        s.sum / nf,
        s.quantile(n, 0.5),
        s.quantile(n, 0.9),
        s.max
    )
}

/// Draft rows (held and host drafts) in `wins`.
///
/// Upstream: `round_prof.zig:205  pub fn draftedRows`.
#[must_use]
pub fn drafted_rows(wins: &[Window]) -> u32 {
    let mut n: u32 = 0;
    for w in wins {
        n += w.drafted;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct Map(HashMap<String, String>);

    impl ReadEnvironment for Map {
        fn get(&self, name: &str) -> Option<String> {
            self.0.get(name).cloned()
        }
    }

    /// Mirrors round_prof.zig:208.
    #[test]
    fn round_profile_rows_and_streams_bucket_into_thirty_distinct_groups() {
        let mut seen = [false; N_GROUPS];
        for rows in [1u32, 2, 3, 4, 5, 8, 9, 16] {
            for streams in [1u32, 2, 3, 7] {
                for d in [false, true] {
                    let g = group(rows, streams, d);
                    assert!(g < N_GROUPS);
                    seen[g] = true;
                }
            }
        }
        for s in seen {
            assert!(s);
        }
        assert_eq!(group(3, 1, false), group(4, 1, false));
        assert!(group(8, 2, true) != group(9, 2, true));
        assert_eq!(group(1, 3, false), group(1, 9, false));
    }

    /// Mirrors round_prof.zig:223; env mutation is replaced by an injected
    /// reader so the test stays safe in parallel test binaries.
    #[test]
    fn round_profile_glm_round_prof_unset_blank_or_0_is_off_and_1_on_text_is_refused_by_name() {
        for raw in [None, Some(""), Some("  "), Some("0")] {
            assert!(create(raw).unwrap().is_none());
        }
        let mut p = create(Some("1")).unwrap().unwrap();
        assert!(!p.pend_live && p.windows == 0 && p.groups[0].n == 0);
        assert!(create(Some("yes")).is_err());
        assert!(create(Some("2")).is_err());
        let why = environment_read::describe("GLM_ROUND_PROF", "yes");
        assert!(why.starts_with("GLM_ROUND_PROF=\"yes\":"));
        let unset = Map(HashMap::new());
        assert!(create_with(&unset, false).unwrap().is_none());
        let blank = Map(HashMap::from([("GLM_ROUND_PROF".to_owned(), "   ".to_owned())]));
        assert!(create_with(&blank, false).unwrap().is_none());
        let one = Map(HashMap::from([("GLM_ROUND_PROF".to_owned(), "1".to_owned())]));
        assert!(create_with(&one, false).unwrap().is_some());
        let yes = Map(HashMap::from([("GLM_ROUND_PROF".to_owned(), "yes".to_owned())]));
        assert!(create_with(&yes, false).is_err());
        // upstream's fromEnvironment agrees when the variable is unset
        if std::env::var_os("GLM_ROUND_PROF").is_none() {
            assert!(from_environment().unwrap().is_none());
        }
        let _ = &mut p;
    }

    /// Mirrors round_prof.zig:245.
    #[test]
    fn round_profile_off_hooks_read_no_clock_and_change_nothing() {
        assert_eq!(tick(None, 123), 0);
        since(None, Metric::Picks, 5, 100);
        verified(None, 100);
        lane_end(None, 100);
        assert!(report(None).is_empty());
    }

    /// Mirrors round_prof.zig:255.
    #[test]
    fn round_profile_histograms_give_mean_p50_p90_and_max_per_group() {
        let mut p = create(Some("1")).unwrap().unwrap();
        for k in 1..11 {
            let x = k as f64;
            window(
                &mut p,
                Window {
                    rows: 4,
                    streams: 2,
                    drafted: 2,
                    t_in: 0,
                    committed: 24000,
                    ret: 72000,
                    gpu: [1.0, 1.0 + x * 1e-3],
                    ahead: [0.0, 0.0],
                    last_end: 0.0,
                },
            );
        }
        p.finish();
        let g = &p.groups[group(4, 2, true)];
        assert_eq!(10, g.n);
        let gpu = &g.stats[Metric::Gpu.index()];
        assert!((gpu.sum / 10.0 - 5.5).abs() < 1e-9);
        assert!((gpu.quantile(10, 0.5) - 5.0).abs() <= BIN_MS);
        assert!((gpu.quantile(10, 0.9) - 9.0).abs() <= BIN_MS);
        assert!((gpu.max - 10.0).abs() < 1e-9);
        assert!((g.stats[Metric::Encode.index()].max - 1.0).abs() < 1e-9);
        assert!((g.stats[Metric::Wait.index()].max - 2.0).abs() < 1e-9);
        assert_eq!(10, p.windows);
        assert_eq!(20, p.drafted_rows);
        assert!(line("gpu", gpu, g.n).starts_with("  gpu         5.50 "));
    }

    /// Mirrors round_prof.zig:282.
    #[test]
    fn round_profile_keeps_count_partial_accepts_and_the_overflow_bin_reports_the_largest_value() {
        let mut p = create(Some("1")).unwrap().unwrap();
        kept(&mut p, 3, 5);
        kept(&mut p, 5, 5);
        assert_eq!(2, p.keeps);
        assert_eq!(1, p.partial);
        assert_eq!(8, p.kept_rows);
        let mut s = Stat::default();
        s.add(500.0);
        assert_eq!(500.0, s.quantile(1, 0.9));
    }
}
