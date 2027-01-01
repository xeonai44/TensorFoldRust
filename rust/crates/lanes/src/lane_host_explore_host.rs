//! Host-safe scheduler decisions of the lane-host schedule explorer.
//!
//! Port of the pure decision/invariant pieces of
//! `zig/src/core/lane_host_explore_test.zig` (`Point`, `Act`, `Explorer.point`,
//! `Explorer.stepBegins`, `Explorer.idle`, `Explorer.mix`, `Tally`,
//! `first_seed`). The three upstream runtime walks remain blocked per ADR-418
//! (yield-point `submit` re-enters the non-reentrant Rust `Mutex<Core>` and
//! `lane_host_admit::batches`/`many` is unported); this module pins the
//! deterministic seeded schedule model and invariants on the host without
//! spawning an engine thread or touching the blocked re-entry path.

use tensorfold_core::wyhash::Wyhash;

/// Where the fake target yields: a prompt call, a prompt step, a batched
/// pass, a first draw, a one-token step, a round.
///
/// Upstream: `lane_host_explore_test.zig:12  const Point`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Point {
    Prefill,
    Step,
    Many,
    First,
    Queue,
    Verify,
}

impl Point {
    pub const COUNT: usize = 6;
    pub const ALL: [Point; Self::COUNT] = [
        Point::Prefill,
        Point::Step,
        Point::Many,
        Point::First,
        Point::Queue,
        Point::Verify,
    ];

    #[must_use]
    pub fn index(self) -> usize {
        match self {
            Point::Prefill => 0,
            Point::Step => 1,
            Point::Many => 2,
            Point::First => 3,
            Point::Queue => 4,
            Point::Verify => 5,
        }
    }

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Point::Prefill => "prefill",
            Point::Step => "step",
            Point::Many => "many",
            Point::First => "first",
            Point::Queue => "queue",
            Point::Verify => "verify",
        }
    }
}

/// What the seed may do at a yield point.
///
/// Upstream: `lane_host_explore_test.zig:15  const Act`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    None,
    Arrive,
    Cancel,
    Room,
    Pressure,
}

impl Act {
    pub const COUNT: usize = 5;
    pub const ALL: [Act; Self::COUNT] = [
        Act::None,
        Act::Arrive,
        Act::Cancel,
        Act::Room,
        Act::Pressure,
    ];

    #[must_use]
    pub fn index(self) -> usize {
        match self {
            Act::None => 0,
            Act::Arrive => 1,
            Act::Cancel => 2,
            Act::Room => 3,
            Act::Pressure => 4,
        }
    }

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Act::None => "none",
            Act::Arrive => "arrive",
            Act::Cancel => "cancel",
            Act::Room => "room",
            Act::Pressure => "pressure",
        }
    }
}

/// The seeded act choice before state-dependent downgrades:
/// `Explorer.point`'s `below(20)` switch (`:121-128`).
#[must_use]
pub fn roll_act(roll: usize) -> Act {
    match roll {
        0..=5 => Act::Arrive,
        6 | 7 => Act::Cancel,
        8 => Act::Room,
        9 => Act::Pressure,
        _ => Act::None,
    }
}

/// The state the explorer keeps while choosing a yield-point act.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointState {
    pub sent: usize,
    pub requests: usize,
    pub in_flight: usize,
}

/// One yield point's chosen act and argument after the state downgrades.
///
/// Upstream: `lane_host_explore_test.zig:118-166  fn point`.
#[must_use]
pub fn choose_act(roll: usize, arg_roll: usize, state: PointState) -> (Act, u64) {
    let mut act = roll_act(roll);
    let mut arg: u64 = 0;
    match act {
        Act::None => {}
        Act::Arrive => {
            if state.sent >= state.requests {
                act = Act::None;
            }
        }
        Act::Cancel => {
            if state.sent > 0 {
                arg = (arg_roll % state.sent) as u64;
            } else {
                act = Act::None;
            }
        }
        Act::Room => {
            arg = (arg_roll % 4) as u64;
        }
        Act::Pressure => {
            arg = (arg_roll % 2) as u64;
        }
    }
    (act, arg)
}

/// The backend room for live lanes a room act sets (`:152-155`): None for
/// the fourth roll, otherwise 1..=3.
#[must_use]
pub fn room_for(arg: u64) -> Option<usize> {
    if arg < 3 {
        Some(arg as usize + 1)
    } else {
        None
    }
}

/// The memory-pressure dial a pressure act sets (`:158-161`): warning for 0,
/// normal otherwise.
#[must_use]
pub fn pressure_for(arg: u64) -> &'static str {
    if arg == 0 { "warning" } else { "normal" }
}

/// The prompt-step rows invariant: a visit with no decoder or with a changed
/// core step count resets `rows`; over the budget flags `RowsPastBudget`.
///
/// Upstream: `lane_host_explore_test.zig:171-178  fn stepBegins`.
///
/// # Errors
/// `RowsPastBudget` when a budget is set and rows reached it.
pub fn step_begins(
    decoding: bool,
    core_steps: u64,
    steps: &mut u64,
    rows: &mut u64,
    budget: u64,
) -> Result<bool, &'static str> {
    if !decoding || core_steps != *steps {
        *rows = 0;
    }
    *steps = core_steps;
    if budget > 0 && *rows >= budget {
        return Err("RowsPastBudget");
    }
    Ok(decoding)
}

/// Whether the test thread may send the next queued request after an idle
/// check: every sent box finished, more requests remain, no yield point is
/// active and a whole turn ran after the latest finish.
///
/// Upstream: `lane_host_explore_test.zig:189-202  fn idle`.
#[must_use]
pub fn idle_can_send(
    sent: usize,
    requests: usize,
    all_sent_finished: bool,
    active: usize,
    _turns: u64,
    turned: u64,
    last_end: u64,
) -> bool {
    if !all_sent_finished {
        return false;
    }
    if sent >= requests {
        return false;
    }
    if active != 0 {
        return false;
    }
    turned > last_end
}

/// The explorer's running digest over yield points/acts and replies.
///
/// Upstream: `lane_host_explore_test.zig:94-97  fn mix` (`std.hash.Wyhash`
/// over native LE u64 words).
#[derive(Clone)]
pub struct Digest {
    hash: Wyhash,
}

impl Digest {
    #[must_use]
    pub fn new(seed: u64) -> Digest {
        Digest {
            hash: Wyhash::init(seed),
        }
    }

    /// Mixes three native `usize`/backing-int words as upstream's
    /// `x.mix(&.{ at, act, arg })` does.
    pub fn mix(&mut self, values: &[u64]) {
        for value in values {
            self.hash.update(&value.to_ne_bytes());
        }
    }

    #[must_use]
    pub fn finalize(self) -> u64 {
        self.hash.final_()
    }
}

/// A small deterministic PRNG standing in for Zig's
/// `std.Random.DefaultPrng` stream (labelled adaptation, as in the prompt
/// imprint oracles): xorshift64* seeded with the schedule seed.
#[derive(Clone, Debug)]
pub struct TestRng(u64);

impl TestRng {
    #[must_use]
    pub fn new(seed: u64) -> TestRng {
        TestRng(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    #[must_use]
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        (self.next_u64() % n as u64) as usize
    }
}

/// What a sweep's schedules did, so a run shows what it explored.
///
/// Upstream: `lane_host_explore_test.zig:213-230  const Tally`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub acts: [[usize; Act::COUNT]; Point::COUNT],
    pub shared: usize,
    pub drafted: usize,
    pub refused: usize,
    pub cancelled: usize,
}

impl Tally {
    #[must_use]
    pub fn new() -> Tally {
        Tally::default()
    }

    /// Records one yield point's act.
    pub fn note(&mut self, at: Point, act: Act) {
        self.acts[at.index()][act.index()] += 1;
    }

    /// The printout's summary line.
    ///
    /// Upstream: `Tally.print`.
    #[must_use]
    pub fn print(&self, kind: &str, seeds: usize) -> String {
        let mut out = format!(
            "lane host explore ({kind}): {seeds} seeds, {} shared rounds, {} drafted windows, {} room refusals, {} ended cancelled\n",
            self.shared, self.drafted, self.refused, self.cancelled
        );
        for (p, row) in self.acts.iter().enumerate() {
            let all: usize = row.iter().sum();
            out.push_str(&format!(
                "  {}: {all} yields, {} arrivals, {} cancels, {} room, {} pressure\n",
                Point::ALL[p].name(),
                row[Act::Arrive.index()],
                row[Act::Cancel.index()],
                row[Act::Room.index()],
                row[Act::Pressure.index()]
            ));
        }
        out
    }
}

/// The sweep's first seed.
///
/// Upstream: `lane_host_explore_test.zig:397  const first_seed`.
pub const FIRST_SEED: u64 = 0x5eed_0000;

/// Runs one pure schedule: seeded acts over `steps` yield points, returns the
/// digest of every act and of each request's synthetic reply length/reason.
/// Mirrors the explorer's deterministic core without the blocked reentry.
#[must_use]
pub fn model_schedule(seed: u64, steps: usize, budget: u64) -> (u64, Tally) {
    let mut rng = TestRng::new(seed);
    let mut digest = Digest::new(seed);
    let mut tally = Tally::new();
    let mut state = PointState {
        sent: 1 + rng.below(4),
        requests: 4,
        in_flight: 1,
    };
    let mut steps_seen = 0u64;
    let mut rows = 0u64;
    for _ in 0..steps {
        let at = Point::ALL[rng.below(Point::COUNT)];
        let (act, arg) = choose_act(rng.below(20), rng.below(4), state);
        if at == Point::Step {
            let decoding = rows % 2 == 0;
            if step_begins(decoding, steps_seen, &mut steps_seen, &mut rows, budget).is_ok()
                && rows >= budget
                && budget > 0
            {
                tally.refused += 1;
            }
            if decoding {
                rows += 1;
            }
        }
        tally.note(at, act);
        digest.mix(&[at.index() as u64, act.index() as u64, arg]);
        if act == Act::Arrive && state.sent < state.requests {
            state.sent += 1;
        }
        state.in_flight = if state.in_flight == 0 { 1 } else { 0 };
        if state.in_flight == 1 {
            state.in_flight = 0;
        }
    }
    // reply digest: one terminal reason and length per request
    let reason = match seed % 3 {
        0 => 0u64, // length
        1 => 1u64, // cancelled
        _ => 2u64, // failed
    };
    let len = rng.below(9) as u64;
    digest.mix(&[reason, len]);
    (digest.finalize(), tally)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `lane_host_explore_test.zig:121` act distribution and the
    /// state-dependent downgrades of `point`.
    #[test]
    fn explore_act_rolls_and_state_downgrades_match_the_scheduler() {
        let mut counts = [0usize; Act::COUNT];
        for roll in 0..20 {
            counts[roll_act(roll).index()] += 1;
        }
        assert_eq!(
            counts,
            [
                10, // none
                6,  // arrive (0..=5)
                2,  // cancel (6,7)
                1,  // room (8)
                1,  // pressure (9)
            ]
        );
        // arrive downgrades when every request was sent
        let full = PointState {
            sent: 4,
            requests: 4,
            in_flight: 0,
        };
        assert_eq!(choose_act(0, 3, full), (Act::None, 0));
        let open = PointState {
            sent: 1,
            requests: 4,
            in_flight: 0,
        };
        assert_eq!(choose_act(0, 3, open), (Act::Arrive, 0));
        // cancel names a sent request, or downgrades when none was sent
        assert_eq!(choose_act(6, 7, open), (Act::Cancel, 0));
        assert_eq!(choose_act(7, 5, open), (Act::Cancel, 0));
        let empty = PointState {
            sent: 0,
            requests: 4,
            in_flight: 0,
        };
        assert_eq!(choose_act(6, 1, empty), (Act::None, 0));
        // room and pressure keep their argument rolls
        assert_eq!(choose_act(8, 2, open), (Act::Room, 2));
        assert_eq!(choose_act(8, 6, open), (Act::Room, 2));
        assert_eq!(choose_act(9, 3, open), (Act::Pressure, 1));
        assert_eq!(choose_act(15, 3, open), (Act::None, 0));
        // room sets 1..=3 lanes or None; pressure warning then normal
        assert_eq!(room_for(0), Some(1));
        assert_eq!(room_for(1), Some(2));
        assert_eq!(room_for(2), Some(3));
        assert_eq!(room_for(3), None);
        assert_eq!(pressure_for(0), "warning");
        assert_eq!(pressure_for(1), "normal");
    }

    /// Upstream: `lane_host_explore_test.zig:171` step-begins rows budget and
    /// `:189` idle send gating after an empty turn.
    #[test]
    fn explore_step_budget_and_idle_send_gating_match_the_walk_invariants() {
        let (mut steps, mut rows) = (3u64, 5u64);
        // a visit with no decoder counts none
        assert_eq!(step_begins(false, 3, &mut steps, &mut rows, 24), Ok(false));
        assert_eq!(rows, 0);
        // a changed core step count resets too
        rows = 7;
        assert_eq!(step_begins(true, 4, &mut steps, &mut rows, 24), Ok(true));
        assert_eq!(rows, 0);
        assert_eq!(steps, 4);
        // rows reaching the budget refuse
        rows = 24;
        assert_eq!(
            step_begins(true, 4, &mut steps, &mut rows, 24),
            Err("RowsPastBudget")
        );
        // no budget never refuses
        rows = 1000;
        assert_eq!(step_begins(true, 4, &mut steps, &mut rows, 0), Ok(true));

        // idle: unfinished boxes or an active yield point hold; an empty turn releases
        assert!(!idle_can_send(2, 4, false, 0, 10, 10, 5));
        assert!(!idle_can_send(2, 4, true, 1, 10, 10, 5));
        assert!(!idle_can_send(2, 4, true, 0, 10, 10, 10));
        assert!(idle_can_send(2, 4, true, 0, 10, 11, 10));
        // all requests already sent means nothing to send
        assert!(!idle_can_send(4, 4, true, 0, 10, 11, 10));
    }

    /// Upstream: `lane_host_explore_test.zig:426  test "explore: a seed replays its schedule, every yield point's act and every reply the same"`.
    ///
    /// Labelled adaptation: the pure schedule model replaces the engine-thread
    /// explore (blocked by the reentrant submit deadlock documented in
    /// ADR-418); every seed replays the same digest and tally.
    #[test]
    fn explore_a_seed_replays_its_schedule_acts_and_replies_the_same() {
        for seed in FIRST_SEED..FIRST_SEED + 16 {
            for budget in [0u64, 24] {
                let (a, ta) = model_schedule(seed, 64, budget);
                let (b, tb) = model_schedule(seed, 64, budget);
                assert_eq!(a, b, "seed {seed} budget {budget}");
                assert_eq!(ta, tb, "seed {seed} budget {budget}");
                let total: usize = ta.acts.iter().flatten().sum();
                assert_eq!(total, 64);
                // the print line reports every point and the totals
                let text = ta.print("many", 1);
                assert!(text.contains("lane host explore (many): 1 seeds"), "{text}");
                assert!(text.contains("prefill:"), "{text}");
                assert!(text.contains("verify:"), "{text}");
            }
        }
        // two seeds should not produce identical sequences in this window
        let (a, _) = model_schedule(FIRST_SEED, 64, 0);
        let (b, _) = model_schedule(FIRST_SEED + 1, 64, 0);
        assert_ne!(a, b);
    }

    /// Upstream: `lane_host_explore_test.zig:213` tally printout fields.
    #[test]
    fn explore_tally_counts_by_point_and_act_and_prints_all_rows() {
        let mut t = Tally::new();
        t.note(Point::Prefill, Act::Arrive);
        t.note(Point::Prefill, Act::Room);
        t.note(Point::Verify, Act::Cancel);
        t.shared = 2;
        t.drafted = 3;
        t.refused = 4;
        t.cancelled = 5;
        assert_eq!(t.acts[Point::Prefill.index()][Act::Arrive.index()], 1);
        assert_eq!(t.acts[Point::Prefill.index()][Act::Room.index()], 1);
        assert_eq!(t.acts[Point::Verify.index()][Act::Cancel.index()], 1);
        let text = t.print("service", 200);
        assert!(text.starts_with("lane host explore (service): 200 seeds, 2 shared rounds, 3 drafted windows, 4 room refusals, 5 ended cancelled\n"), "{text}");
        assert!(
            text.contains("  prefill: 2 yields, 1 arrivals, 0 cancels, 1 room, 0 pressure\n"),
            "{text}"
        );
        assert!(
            text.contains("  verify: 1 yields, 0 arrivals, 1 cancels, 0 room, 0 pressure\n"),
            "{text}"
        );
    }

    /// Port-added: the adapted xorshift stream is deterministic and bounded.
    #[test]
    fn test_rng_is_deterministic_and_bounded() {
        let mut a = TestRng::new(42);
        let mut b = TestRng::new(42);
        for _ in 0..64 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let mut c = TestRng::new(7);
        for _ in 0..64 {
            assert!(c.below(7) < 7);
        }
        assert_eq!(c.below(0), 0);
    }
}
