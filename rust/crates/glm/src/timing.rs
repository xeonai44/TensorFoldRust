//! The pair's window and head-step ms, timed at load with both Macs running
//! the same windows, kept per build.
//!
//! Port of the host-testable scheduling in `zig/src/families/glm/timing.zig`
//! (401 lines) with all six upstream tests mirrored, plus the host rule
//! pieces `lanes::cost_rule` does not yet carry in the port
//! (`serialWindowsSynced`, `again`, `repairAt`/`repairGrid`, and
//! `metal_cost_heal`'s `select`/`admit`/`prepared`). `measure` itself reads
//! the device name, runs the engine's scratch windows and the pair's
//! `agree` transport; it rides the Metal/engine tape, while `schedule`,
//! `fromTimed` and the warm-price planner are pure host code.

#[cfg(test)]
use std::cell::RefCell;
#[cfg(test)]
use std::rc::Rc;

use tensorfold_lanes::allocate::Cost;
use tensorfold_lanes::cost_rule::{self, DIP, REPS};

/// Upstream: `timing.zig:11  pub const Costs`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Costs {
    pub window: [Cost; 16],
    pub head_ms: f64,
}

/// What one timing gives: each width's fastest window and the head's
/// fastest 1- and 8-level chains.
///
/// Upstream: `timing.zig:14  pub const Timed`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Timed {
    pub window: [f64; 16],
    pub head: [f64; 2],
}

/// The scratch stream's prompt; it starts again before passing 112 tokens.
pub const PROMPT_LEN: usize = 64;
/// Upstream: `timing.zig:24  const room`.
pub const ROOM: u32 = 112;
/// Windows of the widest width first: the GPU's clocks ramp up under load.
pub const WARM: usize = 6;
/// Head chains of 1 and 8 levels: their difference over 7 is a level's ms.
pub const LEVELS: [u32; 2] = [1, 8];
/// The lane core's widest shared pass (`state.max_rows`).
pub const MAX_ROWS: usize = 16;

/// Why a timing refused (`error.InvalidWindowCost`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimingError {
    InvalidWindowCost,
}

impl std::fmt::Display for TimingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidWindowCost")
    }
}

impl std::error::Error for TimingError {}

/// A windows/head timer (upstream's `anytype` timer with `time(i)`).
pub trait Timer {
    fn time(&mut self, i: usize) -> Result<f64, TimingError>;
}

/// The pair's decision seam (upstream's `anytype agree` with `decide`).
pub trait Agree {
    fn decide(&mut self, mine: bool) -> Result<bool, TimingError>;
}

/// The fastest of `reps` runs after one untimed (`cost_rule.zig:12`).
fn fastest(ctx: &mut impl Timer, i: usize) -> Result<f64, TimingError> {
    ctx.time(i)?;
    let mut best = f64::INFINITY;
    for _ in 0..REPS {
        best = best.min(ctx.time(i)?);
    }
    Ok(best)
}

/// Both ranks repair the leader's dips in serial order, regardless of their
/// own clocks (`cost_rule.zig:29  smoothSerialSynced`).
fn smooth_serial_synced(
    ctx: &mut impl Timer,
    ms: &mut [f64],
    agree: &mut impl Agree,
    lead: bool,
) -> Result<(), TimingError> {
    for _ in 0..2 {
        let mut dipped = false;
        for i in 1..ms.len() {
            let is_dip = !matches!(
                ms[i].partial_cmp(&(ms[i - 1] * (1.0 - DIP))),
                Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
            );
            if !agree.decide(lead && is_dip)? {
                continue;
            }
            let left = fastest(ctx, i - 1)?;
            let right = fastest(ctx, i)?;
            ms[i - 1] = ms[i - 1].min(left);
            ms[i] = ms[i].min(right);
            dipped = true;
        }
        if !dipped {
            return Ok(());
        }
    }
    Ok(())
}

/// Paired serial timing: both ranks complete each width and take only the
/// leader's dip repairs (`cost_rule.zig:75  serialWindowsSynced`).
pub fn serial_windows_synced(
    windows: &mut impl Timer,
    ms: &mut [f64],
    agree: &mut impl Agree,
    lead: bool,
) -> Result<(), TimingError> {
    for (i, m) in ms.iter_mut().enumerate() {
        *m = fastest(windows, i)?;
    }
    smooth_serial_synced(windows, ms, agree, lead)
}

/// A second full pass, each entry keeping its faster value
/// (`cost_rule.zig:121  again`).
pub fn again(ctx: &mut impl Timer, ms: &mut [f64]) -> Result<(), TimingError> {
    for (i, m) in ms.iter_mut().enumerate() {
        let v = fastest(ctx, i)?;
        *m = m.min(v);
    }
    Ok(())
}

fn coordinate(widths: Option<&[u32]>, i: usize) -> f64 {
    match widths {
        Some(w) => f64::from(w[i]),
        None => (i + 1) as f64,
    }
}

/// Retime a high local outlier or both sides of a dip, never changing a
/// real step to an interpolated value (`cost_rule.zig:82  repairGrid`).
#[must_use]
pub fn repair_grid(ms: &[f64], widths: Option<&[u32]>, i: usize) -> bool {
    let value = ms[i];
    if !(value > 0.0 && value.is_finite()) {
        return true;
    }
    if i > 0 && value < ms[i - 1] * (1.0 - DIP) {
        return true;
    }
    if i + 1 < ms.len() && ms[i + 1] < value * (1.0 - DIP) {
        return true;
    }
    if ms.len() < 3 {
        return false;
    }
    let left = if i == 0 {
        1
    } else if i + 1 == ms.len() {
        i - 2
    } else {
        i - 1
    };
    let right = if i == 0 {
        2
    } else if i + 1 == ms.len() {
        i - 1
    } else {
        i + 1
    };
    let ratio = (coordinate(widths, i) - coordinate(widths, left))
        / (coordinate(widths, right) - coordinate(widths, left));
    let predicted = ms[left] + (ms[right] - ms[left]) * ratio;
    predicted > 0.0 && value > predicted * (1.0 + DIP)
}

/// Retime a high local outlier or both sides of a dip (`cost_rule.zig:82  repairAt`).
#[must_use]
pub fn repair_at(ms: &[f64], i: usize) -> bool {
    repair_grid(ms, None, i)
}

/// Both ranks follow the leader's selected repair reads and drift retries,
/// regardless of their own clocks.
///
/// Upstream: `timing.zig:81  pub fn schedule`.
///
/// # Errors
/// [`TimingError::InvalidWindowCost`] when the leader's measured windows
/// are non-positive or non-finite.
pub fn schedule(
    windows: &mut impl Timer,
    heads: &mut impl Timer,
    agree: &mut impl Agree,
    lead: bool,
    head: bool,
    reference: Option<&Timed>,
) -> Result<Timed, TimingError> {
    for _ in 0..WARM {
        windows.time(MAX_ROWS - 1)?;
    }
    let mut t = Timed {
        window: [0.0; MAX_ROWS],
        head: [0.0; 2],
    };
    measure_windows(windows, &mut t.window, false, agree, lead)?;
    if head {
        for (i, h) in t.head.iter_mut().enumerate() {
            *h = fastest(heads, i)?;
        }
    }
    let drifted = reference.is_some_and(|r| cost_rule::drifted(&t.window, &r.window));
    if agree.decide(lead && drifted)? {
        measure_windows(windows, &mut t.window, true, agree, lead)?;
        if head {
            for (i, h) in t.head.iter_mut().enumerate() {
                let v = fastest(heads, i)?;
                *h = h.min(v);
            }
        }
    }
    Ok(t)
}

fn measure_windows(
    windows: &mut impl Timer,
    ms: &mut [f64],
    keep: bool,
    agree: &mut impl Agree,
    lead: bool,
) -> Result<(), TimingError> {
    if keep {
        again(windows, ms)?;
    } else {
        serial_windows_synced(windows, ms, agree, lead)?;
    }
    let invalid = ms.iter().any(|m| !(*m > 0.0 && m.is_finite()));
    if agree.decide(lead && invalid)? {
        return Err(TimingError::InvalidWindowCost);
    }
    Ok(())
}

/// The depth rule's table: window ms by width, and a head level's ms from
/// the two chains.
///
/// Upstream: `timing.zig:105  pub fn fromTimed`.
#[must_use]
pub fn from_timed(t: &Timed) -> Costs {
    let level_ms = (t.head[1] - t.head[0]) / f64::from(LEVELS[1] - LEVELS[0]);
    Costs {
        window: std::array::from_fn(|i| Cost {
            width: i as u32 + 1,
            ms: t.window[i],
        }),
        head_ms: level_ms.max(0.0),
    }
}

// ---- warm prices (core/lanes/metal_cost_heal.zig) ----

/// The warm probe time budget, ms.
pub const BUDGET_MS: f64 = 200.0;
/// The cooldown flag in the cursor's top bit.
pub const COOLDOWN: u64 = 1 << 63;

/// What one prepared warm pass did (`metal_cost_heal.zig:5  Stats`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WarmStats {
    pub reads: u32,
    pub ms: f64,
    pub lowered: u32,
}

/// Warm probe plan: at most three entries (`metal_cost_heal.zig:38  Plan`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub at: [usize; 3],
    pub n: usize,
}

impl Plan {
    fn add(&mut self, i: usize) {
        for &old in &self.at[..self.n] {
            if old == i {
                return;
            }
        }
        if self.n < self.at.len() {
            self.at[self.n] = i;
            self.n += 1;
        }
    }

    /// The widest planned width (`metal_cost_heal.zig:48`).
    #[must_use]
    pub fn widest(&self, widths: &[u32]) -> u32 {
        let mut rows: u32 = 0;
        for &i in &self.at[..self.n] {
            rows = rows.max(widths[i]);
        }
        rows
    }
}

/// Whether a window table is usable for warm probes (`metal_cost_heal.zig:27  valid`).
#[must_use]
pub fn warm_valid(ms: &[f64], widths: &[u32]) -> bool {
    if ms.is_empty() || ms.len() != widths.len() {
        return false;
    }
    for (i, (&m, &w)) in ms.iter().zip(widths).enumerate() {
        if !(m > 0.0 && m.is_finite()) || w == 0 {
            return false;
        }
        if i > 0 && w <= widths[i - 1] {
            return false;
        }
    }
    true
}

/// Empty means no scratch setup; the rotating entry comes first, followed
/// by the narrower and wider edges (`metal_cost_heal.zig:54  select`).
#[must_use]
pub fn warm_select(ms: &[f64], widths: &[u32], cursor: u64) -> Plan {
    let mut p = Plan::default();
    if !warm_valid(ms, widths) || ms[ms.len() - 1] >= BUDGET_MS {
        return p;
    }
    let raw = cursor & !COOLDOWN;
    let position = raw % widths.len() as u64;
    let mut rotating = position as usize;
    while ms[rotating] >= BUDGET_MS {
        rotating = (rotating + 1) % widths.len();
    }
    p.add(rotating);
    let tile = 16 * (1 + ((position % 3 + (raw / widths.len() as u64) % 3) % 3));
    let mut below: usize = 0;
    let mut above = widths.len() - 1;
    for (i, &w) in widths.iter().enumerate() {
        if u64::from(w) <= tile {
            below = i;
        }
        if u64::from(w) > tile {
            above = i;
            break;
        }
    }
    p.add(below);
    p.add(above);
    let mut fits = Plan::default();
    let mut estimate: f64 = 0.0;
    for &i in &p.at[..p.n] {
        if estimate + ms[i] <= BUDGET_MS {
            fits.add(i);
            estimate += ms[i];
        }
    }
    fits
}

/// Skip one warm turn after setup leaves too little time for the rotating
/// read (`metal_cost_heal.zig:80  admit`).
pub fn warm_admit(ms: &[f64], widths: &[u32], cursor: &mut u64) -> bool {
    if *cursor & COOLDOWN != 0 {
        *cursor &= !COOLDOWN;
        return false;
    }
    warm_select(ms, widths, *cursor).n != 0
}

/// A timer for the warm-price planner (upstream's comptime
/// `start`/`prepare`/`elapsedMs`/`time` declarations).
pub trait WarmTimer: Timer {
    fn start(&mut self) {}
    fn prepare(&mut self, _plan: Plan, _widths: &[u32]) {}
    fn elapsed_ms(&self) -> Option<f64> {
        None
    }
}

fn charge(timer: &impl WarmTimer, stats: &mut WarmStats, measured: f64) {
    if let Some(ms) = timer.elapsed_ms() {
        stats.ms = ms;
        if !(stats.ms >= 0.0 && stats.ms.is_finite()) {
            stats.ms = BUDGET_MS;
        }
    } else {
        stats.ms += if measured > 0.0 && measured.is_finite() {
            measured
        } else {
            BUDGET_MS
        };
    }
}

/// Three bit-encoded indices replace one collective per table entry per
/// slot (`metal_cost_heal.zig:111  broadcast`).
fn broadcast(
    p: Plan,
    len: usize,
    agree: &mut impl Agree,
    lead: bool,
) -> Result<Plan, TimingError> {
    let mut selected = Plan::default();
    for slot in 0..3 {
        let mine = if lead && slot < p.n {
            p.at[slot] + 1
        } else {
            0
        };
        let mut value: usize = 0;
        let mut bit: usize = 1;
        while bit <= len {
            if agree.decide(lead && (mine & bit != 0))? {
                value |= bit;
            }
            bit *= 2;
        }
        if value > 0 && value <= len {
            selected.add(value - 1);
        }
    }
    Ok(selected)
}

/// Setup and each complete read count against elapsed wall time; one
/// unexpected slow operation can overrun it (`metal_cost_heal.zig:127  prepared`).
///
/// # Errors
/// Any timer or agreement refusal.
#[allow(clippy::too_many_arguments)]
pub fn warm_prepared(
    timer: &mut impl WarmTimer,
    ms: &mut [f64],
    widths: &[u32],
    cursor: &mut u64,
    floor: f64,
    agree: &mut impl Agree,
    lead: bool,
) -> Result<WarmStats, TimingError> {
    let mut stats = WarmStats::default();
    timer.start();
    let mine = if lead && warm_admit(ms, widths, cursor) {
        warm_select(ms, widths, *cursor)
    } else {
        Plan::default()
    };
    if !agree.decide(lead && mine.n > 0)? {
        return Ok(stats);
    }
    let selected = broadcast(mine, ms.len(), agree, lead)?;
    timer.prepare(selected, widths);
    if timer.elapsed_ms().is_some() {
        charge(timer, &mut stats, 0.0);
    }
    for &i in selected.at.iter().take(selected.n) {
        if timer.elapsed_ms().is_some() {
            charge(timer, &mut stats, 0.0);
        }
        if !agree.decide(lead && stats.ms + ms[i] <= BUDGET_MS)? {
            break;
        }
        let measured = timer.time(i)?;
        stats.reads += 1;
        charge(timer, &mut stats, measured);
        if !lead || !(measured > 0.0 && measured.is_finite()) || measured >= ms[i] {
            continue;
        }
        let mut predecessor = floor;
        for &m in &ms[..i] {
            predecessor = predecessor.max(m);
        }
        if measured < predecessor {
            continue;
        }
        ms[i] = measured;
        stats.lowered += 1;
    }
    if lead {
        *cursor = cursor.wrapping_add(1) & !COOLDOWN;
        if stats.reads == 0 {
            *cursor |= COOLDOWN;
        }
    }
    Ok(stats)
}

/// Unflagged warm prices (`metal_cost_heal.zig:159  local`).
///
/// # Errors
/// Any timer or agreement refusal.
pub fn warm_local(
    timer: &mut impl WarmTimer,
    ms: &mut [f64],
    widths: &[u32],
    cursor: &mut u64,
) -> Result<WarmStats, TimingError> {
    struct Local;
    impl Agree for Local {
        fn decide(&mut self, mine: bool) -> Result<bool, TimingError> {
            Ok(mine)
        }
    }
    warm_prepared(timer, ms, widths, cursor, 0.0, &mut Local, true)
}

// ---- scripted test timers ----

/// Scripted clocks: width i reads 10 + i ms, or 10 + i - 3 at `dip`
/// (`timing.zig:190  Script`).
#[cfg(test)]
struct Script {
    calls: Rc<RefCell<Vec<usize>>>,
    dip: Option<usize>,
    invalid: bool,
}

#[cfg(test)]
impl Timer for Script {
    fn time(&mut self, i: usize) -> Result<f64, TimingError> {
        self.calls.borrow_mut().push(i);
        if self.invalid {
            return Ok(0.0);
        }
        Ok(10.0 + i as f64 - if self.dip == Some(i) { 3.0 } else { 0.0 })
    }
}

/// Recorded follower decisions (`timing.zig:204  Decisions`).
#[cfg(test)]
struct Decisions {
    bits: Vec<bool>,
    at: usize,
    lead: bool,
}

#[cfg(test)]
impl Agree for Decisions {
    fn decide(&mut self, mine: bool) -> Result<bool, TimingError> {
        if self.lead {
            self.bits.push(mine);
            return Ok(mine);
        }
        let result = self.bits[self.at];
        self.at += 1;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn script(calls: &Rc<RefCell<Vec<usize>>>, dip: Option<usize>, invalid: bool) -> Script {
        Script {
            calls: calls.clone(),
            dip,
            invalid,
        }
    }

    #[test]
    fn both_macs_make_the_same_timing_calls_and_only_rank_0s_word_starts_a_second_pass() {
        // upstream timing.zig:224
        let runs: [Rc<RefCell<Vec<usize>>>; 2] =
            [Rc::new(RefCell::new(Vec::new())), Rc::new(RefCell::new(Vec::new()))];
        let mut decisions = Decisions {
            bits: Vec::new(),
            at: 0,
            lead: true,
        };
        let reference = Timed {
            window: [100.0; MAX_ROWS],
            head: [100.0; 2],
        };
        for (idx, lead) in [true, false].into_iter().enumerate() {
            decisions.lead = lead;
            let mut w = script(&runs[idx], if lead { Some(3) } else { None }, false);
            let mut h = script(&runs[idx], if lead { Some(3) } else { None }, false);
            let timed = schedule(
                &mut w,
                &mut h,
                &mut decisions,
                lead,
                true,
                if lead { Some(&reference) } else { None },
            )
            .unwrap();
            assert!(timed.window[0] == 10.0 && timed.head[1] > timed.head[0]);
        }
        assert_eq!(runs[0].borrow().as_slice(), runs[1].borrow().as_slice());
        let full = WARM + 2 * (MAX_ROWS + 2) * (1 + REPS);
        assert_eq!(full + 4 * (1 + REPS), runs[0].borrow().len());
        assert_eq!(decisions.bits.len(), decisions.at);
    }

    #[test]
    fn glm_cold_timing_stateful_windows_match_the_serial_oracle_on_both_ranks_including_drift_retry() {
        // upstream timing.zig:243
        struct Stateful {
            calls: Rc<RefCell<Vec<usize>>>,
            lead: bool,
            head: bool,
        }
        impl Timer for Stateful {
            fn time(&mut self, i: usize) -> Result<f64, TimingError> {
                let at;
                {
                    let mut c = self.calls.borrow_mut();
                    at = c.len();
                    c.push(i + if self.head { MAX_ROWS } else { 0 });
                }
                let width = i as f64;
                Ok((if self.lead { 10.0 + width } else { 600.0 - 32.0 * width }) + at as f64)
            }
        }
        for retry in [false, true] {
            for head in [false, true] {
                let runs: [Rc<RefCell<Vec<usize>>>; 2] = [
                    Rc::new(RefCell::new(Vec::new())),
                    Rc::new(RefCell::new(Vec::new())),
                ];
                let mut decisions = Decisions {
                    bits: Vec::new(),
                    at: 0,
                    lead: true,
                };
                let reference = Timed {
                    window: [1.0; MAX_ROWS],
                    head: [1.0; 2],
                };
                for (idx, lead) in [true, false].into_iter().enumerate() {
                    decisions.lead = lead;
                    let mut windows = Stateful {
                        calls: runs[idx].clone(),
                        lead,
                        head: false,
                    };
                    let mut heads = Stateful {
                        calls: runs[idx].clone(),
                        lead,
                        head: true,
                    };
                    let timed = schedule(
                        &mut windows,
                        &mut heads,
                        &mut decisions,
                        lead,
                        head,
                        if lead && retry { Some(&reference) } else { None },
                    )
                    .unwrap();
                    if lead {
                        for (i, &ms) in timed.window.iter().enumerate() {
                            let expected = 10.0 + (i + WARM + 8 * i + 1) as f64;
                            assert_eq!(expected, ms, "i={i}");
                        }
                    }
                }
                assert_eq!(runs[0].borrow().as_slice(), runs[1].borrow().as_slice());
                assert_eq!(decisions.bits.len(), decisions.at);
                let calls = runs[0].borrow();
                let mut at: usize = 0;
                for _ in 0..WARM {
                    assert_eq!(MAX_ROWS - 1, calls[at]);
                    at += 1;
                }
                for _ in 0..(if retry { 2 } else { 1 }) {
                    for i in 0..MAX_ROWS {
                        for _ in 0..8 {
                            assert_eq!(i, calls[at]);
                            at += 1;
                        }
                    }
                    if head {
                        for i in 0..2 {
                            for _ in 0..8 {
                                assert_eq!(MAX_ROWS + i, calls[at]);
                                at += 1;
                            }
                        }
                    }
                }
                assert_eq!(at, calls.len());
            }
        }
    }

    fn invalid_clocks(bad_leader: bool) {
        let runs: [Rc<RefCell<Vec<usize>>>; 2] = [
            Rc::new(RefCell::new(Vec::new())),
            Rc::new(RefCell::new(Vec::new())),
        ];
        let mut decisions = Decisions {
            bits: Vec::new(),
            at: 0,
            lead: true,
        };
        for (idx, lead) in [true, false].into_iter().enumerate() {
            decisions.lead = lead;
            let mut w = script(&runs[idx], None, lead == bad_leader);
            let mut h = script(&runs[idx], None, lead == bad_leader);
            if bad_leader {
                assert_eq!(
                    schedule(&mut w, &mut h, &mut decisions, lead, false, None),
                    Err(TimingError::InvalidWindowCost)
                );
            } else {
                let timed = schedule(&mut w, &mut h, &mut decisions, lead, false, None).unwrap();
                if lead {
                    assert_eq!(timed.window[0], 10.0);
                }
            }
            if lead {
                assert!(!decisions.bits.is_empty());
            }
        }
        assert_eq!(runs[0].borrow().as_slice(), runs[1].borrow().as_slice());
        assert_eq!(decisions.bits.len(), decisions.at);
    }

    #[test]
    fn paired_timing_an_invalid_leader_clock_stops_both_ranks_after_the_same_measured_sweep() {
        // upstream timing.zig:315
        invalid_clocks(true);
    }

    #[test]
    fn paired_timing_an_invalid_follower_clock_cannot_stop_a_valid_leaders_schedule() {
        // upstream timing.zig:319
        invalid_clocks(false);
    }

    #[test]
    fn the_table_holds_every_width_and_a_head_levels_ms_from_the_two_chains() {
        // upstream timing.zig:323
        let mut t = Timed {
            window: [0.0; MAX_ROWS],
            head: [1.5, 5.0],
        };
        for (i, m) in t.window.iter_mut().enumerate() {
            *m = 10.0 + 3.0 * i as f64;
        }
        let c = from_timed(&t);
        assert_eq!(1, c.window[0].width);
        assert_eq!(16, c.window[15].width);
        assert_eq!(55.0, c.window[15].ms);
        assert_eq!(0.5, c.head_ms);
        assert!(repair_at(&[10.0, 13.0, 12.5, 16.0], 2));
        assert!(!repair_at(&[10.0, 13.0, 12.7, 16.0], 2));
    }

    #[test]
    fn paired_warm_timing_setup_overrun_cooldown_then_next_rotating_read() {
        // upstream timing.zig:335
        struct TimerT {
            script: Script,
            setup_ms: f64,
            elapsed: f64,
            plans: usize,
            first: Option<usize>,
        }
        impl Timer for TimerT {
            fn time(&mut self, i: usize) -> Result<f64, TimingError> {
                let ms = self.script.time(i)?;
                self.elapsed += ms;
                Ok(ms)
            }
        }
        impl WarmTimer for TimerT {
            fn prepare(&mut self, plan: Plan, _widths: &[u32]) {
                self.plans += 1;
                self.first = Some(plan.at[0]);
                self.elapsed = self.setup_ms;
            }
            fn elapsed_ms(&self) -> Option<f64> {
                Some(self.elapsed)
            }
        }
        let runs: [Rc<RefCell<Vec<usize>>>; 2] = [
            Rc::new(RefCell::new(Vec::new())),
            Rc::new(RefCell::new(Vec::new())),
        ];
        let mut cursors: [u64; 2] = [0, 0];
        let mut values = [[10.0f64, 11.0, 12.0], [0.0, 0.0, 0.0]];
        let mut decisions = Decisions {
            bits: Vec::new(),
            at: 0,
            lead: true,
        };
        let widths = [1u32, 16, 17];
        for turn in 0..3 {
            decisions.bits.clear();
            decisions.at = 0;
            for (rank, lead) in [true, false].into_iter().enumerate() {
                decisions.lead = lead;
                runs[rank].borrow_mut().clear();
                let mut timer = TimerT {
                    script: script(&runs[rank], None, false),
                    setup_ms: if lead && turn == 0 { 195.0 } else { 1.0 },
                    elapsed: 0.0,
                    plans: 0,
                    first: None,
                };
                let stats = warm_prepared(
                    &mut timer,
                    &mut values[rank],
                    &widths,
                    &mut cursors[rank],
                    0.0,
                    &mut decisions,
                    lead,
                )
                .unwrap();
                assert_eq!(if turn == 1 { 0 } else { 1 }, timer.plans, "turn {turn}");
                let first: Option<usize> = match turn {
                    0 => Some(0),
                    1 => None,
                    _ => Some(1),
                };
                assert_eq!(first, timer.first, "turn {turn}");
                assert_eq!(if turn == 2 { 2 } else { 0 }, stats.reads, "turn {turn}");
                if lead && turn == 0 {
                    assert_eq!(195.0, stats.ms);
                }
            }
            assert_eq!(decisions.bits.len(), decisions.at);
            assert_eq!(runs[0].borrow().as_slice(), runs[1].borrow().as_slice());
            if turn == 2 {
                assert_eq!(runs[0].borrow().as_slice(), &[1, 2]);
            }
        }
        assert_eq!(cursors, [2, 0]);
    }

    #[test]
    fn warm_price_selection_matches_the_heal_plan_on_host() {
        // port-added: pins warm_select/admit/valid against metal_cost_heal.zig's
        // own test shape ("cooldown leaves the rotating entry and tile edges
        // unchanged").
        let ms = [10.0f64; 7];
        let widths = [1u32, 16, 17, 32, 33, 48, 49];
        for raw in 0..3 * widths.len() {
            let plain = warm_select(&ms, &widths, raw as u64);
            let flagged = warm_select(&ms, &widths, raw as u64 | COOLDOWN);
            assert_eq!(plain, flagged);
        }
        let mut cursor = 0u64;
        assert!(warm_admit(&ms, &widths, &mut cursor));
        assert!(!warm_valid(&[10.0, 0.0], &[1, 16]));
        assert!(!warm_valid(&[10.0, 11.0], &[16, 16]));
        assert_eq!(warm_select(&ms, &widths, 0).widest(&widths), 17);
    }
}
