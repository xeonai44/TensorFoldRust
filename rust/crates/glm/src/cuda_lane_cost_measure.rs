//! The load-time expert race is shared; only MTP consumes measured window and step prices.
//!
//! Port of `zig/src/families/glm/cuda_lane_cost_measure.zig` (99 lines),
//! over `tensorfold_lanes::cost_rule` (upstream `lanes.cost_rule`). Upstream
//! has no inline test; the relevant walks of `cuda_lane_costs.zig` (`:223`,
//! `:263`) are mirrored for the `Kept`/`every`/`rows`/`reusable` surface, and
//! port-added walks exercise the timing orchestration with a safe scripted
//! timer.

use tensorfold_lanes::Error as RuleError;
use tensorfold_lanes::cost_rule;

pub const WIDTHS: [u32; 10] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32];
const MARGIN: f64 = 0.01;
/// Untimed sweeps of every width before one is timed (both forms when racing): a TP=4 load's first 4 s ran 60% slow.
pub const SWEEPS: usize = 5;
const LEVELS: [usize; 2] = [1, 8];
/// Every width on the factored form.
pub const ALL: u64 = (1 << WIDTHS.len()) - 1;

/// `Kept.fact` holds a bit a width, set where that width's windows run on the factored form.
///
/// Upstream: `cuda_lane_cost_measure.zig:10  pub const Kept` (`extern struct`
/// layout: 10 f64, one f64, one u64; `#[repr(C)]` keeps the raw cache bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kept {
    pub ms: [f64; WIDTHS.len()],
    pub step_ms: f64,
    pub fact: u64,
}

/// Every width on one form.
///
/// Upstream: `cuda_lane_cost_measure.zig:15  pub fn every`.
pub const fn every(factored: bool) -> u64 {
    if factored { ALL } else { 0 }
}

/// The timer shape upstream takes as `anytype`: `window(i)`, `draft(depth)`
/// and `form(bits)`.
pub trait Timer {
    fn window(&mut self, width: usize) -> Result<f64, RuleError>;
    fn draft(&mut self, depth: usize) -> Result<f64, RuleError>;
    fn form(&mut self, bits: u64) -> Result<(), RuleError>;
}

struct Window<'a, T: Timer>(&'a mut T);

impl<T: Timer> cost_rule::Timer for Window<'_, T> {
    fn time(&mut self, i: usize) -> Result<f64, RuleError> {
        self.0.window(i)
    }
}

struct Draft<'a, T: Timer>(&'a mut T);

impl<T: Timer> cost_rule::Timer for Draft<'_, T> {
    fn time(&mut self, depth: usize) -> Result<f64, RuleError> {
        self.0.draft(depth)
    }
}

/// Warm the target, race its expert forms by width unless `pin` names one, then time the prices this drafter consumes.
///
/// Upstream: `cuda_lane_cost_measure.zig:20  pub fn measure`.
pub fn measure<T: Timer>(timer: &mut T, block: bool, pin: Option<bool>) -> Result<Kept, RuleError> {
    let mut k = Kept {
        ms: [0.0; WIDTHS.len()],
        step_ms: 0.0,
        fact: every(pin.unwrap_or(false)),
    };
    if let Some(f) = pin {
        timer.form(every(f))?;
        if block {
            return Ok(k);
        }
        for _ in 0..2 * SWEEPS {
            for i in 0..WIDTHS.len() {
                timer.window(i)?;
            }
        }
        for (i, m) in k.ms.iter_mut().enumerate() {
            *m = cost_rule::fastest(&mut Window(timer), i)?;
        }
    } else {
        // a width runs factored only where its windows beat classic's by the margin; its time is its price
        let forms = race(timer)?;
        for i in 0..WIDTHS.len() {
            let classic = forms[0][i];
            let factored = forms[1][i];
            if factored < classic * (1.0 - MARGIN) {
                k.fact |= 1u64 << i;
            }
        }
        timer.form(k.fact)?;
        if block {
            return Ok(k);
        }
        for i in 0..WIDTHS.len() {
            k.ms[i] = if on(k.fact, i) {
                forms[1][i]
            } else {
                forms[0][i]
            };
        }
    }
    cost_rule::smooth(&mut Window(timer), &mut k.ms)?;
    let chain = [
        cost_rule::fastest(&mut Draft(timer), LEVELS[0])?,
        cost_rule::fastest(&mut Draft(timer), LEVELS[1])?,
    ];
    k.step_ms = ((chain[1] - chain[0]) / (LEVELS[1] - LEVELS[0]) as f64).max(0.0);
    Ok(k)
}

/// Each form's fastest window by width: sweeps, then turns both ways, so no load's start, drift or switch picks one.
///
/// Upstream: `cuda_lane_cost_measure.zig:60  fn race`.
#[allow(clippy::needless_range_loop)] // upstream's i-then-r-then-k timing order is observable
fn race<T: Timer>(timer: &mut T) -> Result<[[f64; WIDTHS.len()]; 2], RuleError> {
    let both = [0u64, ALL];
    for _ in 0..SWEEPS {
        for i in 0..WIDTHS.len() {
            for &f in &both {
                timer.form(f)?;
                timer.window(i)?;
            }
        }
    }
    let mut ms = [[f64::INFINITY; WIDTHS.len()]; 2];
    for i in 0..WIDTHS.len() {
        for r in 0..cost_rule::REPS {
            for k in 0..2usize {
                // classic first on even rounds, factored on odd ones: a switch weighs on both alike
                let p = k ^ (r & 1);
                timer.form(both[p])?;
                ms[p][i] = ms[p][i].min(timer.window(i)?);
            }
        }
    }
    Ok(ms)
}

fn on(fact: u64, i: usize) -> bool {
    (fact >> i) & 1 != 0
}

/// A bit a row count from 1: a window takes the form of the narrowest timed width that holds it, past 32 the widest's.
///
/// Upstream: `cuda_lane_cost_measure.zig:80  pub fn rows`.
pub fn rows(fact: u64) -> u64 {
    let mut out: u64 = 0;
    let mut i: usize = 0;
    for r in 1..=64usize {
        while i + 1 < WIDTHS.len() && (WIDTHS[i] as usize) < r {
            i += 1;
        }
        if on(fact, i) {
            out |= 1u64 << (r - 1);
        }
    }
    out
}

/// A form-only entry cannot masquerade as a window table, or the other way around.
///
/// Upstream: `cuda_lane_cost_measure.zig:91  pub fn reusable`.
pub fn reusable(k: Kept, block: bool) -> bool {
    if k.fact & !ALL != 0 {
        return false;
    }
    if block {
        for &m in &k.ms {
            if m != 0.0 {
                return false;
            }
        }
        return k.step_ms == 0.0;
    }
    for &m in &k.ms {
        if m <= 0.0 || !m.is_finite() {
            return false;
        }
    }
    k.step_ms >= 0.0 && k.step_ms.is_finite()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Adapted from `cuda_lane_costs.zig:223` (the cache-dependent parts are
    /// replaced by direct `every`/`reusable` assertions on the same values).
    #[test]
    fn a_record_kept_at_one_named_form_is_not_reused_at_the_other() {
        let mut ms = [0.0; WIDTHS.len()];
        for (m, w) in ms.iter_mut().zip(WIDTHS) {
            *m = 20.0 + f64::from(w);
        }
        let classic = Kept {
            ms,
            step_ms: 1.5,
            fact: 0,
        };
        assert!(reusable(classic, false));
        assert!(!reusable(classic, true));
        let mut factored = classic;
        factored.fact = every(true);
        assert!(reusable(factored, false));
        let mut mixed = classic;
        mixed.fact = 1;
        assert!(reusable(mixed, false));
        let mut bad = classic;
        bad.fact = ALL + 1;
        assert!(!reusable(bad, false));
        bad = classic;
        bad.step_ms = f64::NAN;
        assert!(!reusable(bad, false));
        bad = classic;
        bad.ms[0] = 0.0;
        assert!(!reusable(bad, false));
        let blocked = Kept {
            ms: [0.0; WIDTHS.len()],
            step_ms: 0.0,
            fact: every(true),
        };
        assert!(reusable(blocked, true));
        assert!(!reusable(blocked, false));
        let mut blocked_bad = blocked;
        blocked_bad.step_ms = 1.0;
        assert!(!reusable(blocked_bad, true));
    }

    /// Adapted from `cuda_lane_costs.zig:263`'s `measurements.rows`/
    /// `measurements.every`/`measurements.all` walk.
    #[test]
    fn rows_maps_each_row_count_to_the_narrowest_timed_width_that_holds_it() {
        assert_eq!(every(false), 0);
        assert_eq!(every(true), ALL);
        assert_eq!(rows(0), 0);
        assert_eq!(rows(ALL), u64::MAX);
        // width index 3 is 4 rows; 1..3 take widths 1..3 (off), row 4 takes width 4, row 5 takes width 6 (off)
        assert_eq!(rows(1 << 3), 1 << 3);
        // every row from 25 (the first past width 24) through 64 stays on the widest width (index 9)
        assert_eq!(rows(1 << 9), !0u64 << 24);
    }

    struct Scripted {
        forms: Vec<u64>,
        window_calls: usize,
        draft_calls: usize,
        form_bits: u64,
        factored_fast: bool,
    }

    impl Timer for Scripted {
        fn window(&mut self, width: usize) -> Result<f64, RuleError> {
            self.window_calls += 1;
            let base = 10.0 + width as f64;
            if self.factored_fast && self.form_bits == ALL {
                Ok(base * 0.5)
            } else {
                Ok(base)
            }
        }

        fn draft(&mut self, depth: usize) -> Result<f64, RuleError> {
            self.draft_calls += 1;
            Ok(2.0 * depth as f64)
        }

        fn form(&mut self, bits: u64) -> Result<(), RuleError> {
            self.forms.push(bits);
            self.form_bits = bits;
            Ok(())
        }
    }

    /// Port-added: pinned block and pinned measurement paths.
    #[test]
    fn measure_pinned_sets_the_named_form_and_times_windows_and_step() {
        let mut blocked = Scripted {
            forms: Vec::new(),
            window_calls: 0,
            draft_calls: 0,
            form_bits: 0,
            factored_fast: false,
        };
        let k = measure(&mut blocked, true, Some(true)).unwrap();
        assert_eq!(blocked.forms, vec![ALL]);
        assert_eq!(blocked.window_calls, 0);
        assert_eq!(blocked.draft_calls, 0);
        assert_eq!(k.ms, [0.0; WIDTHS.len()]);
        assert_eq!(k.step_ms, 0.0);
        assert_eq!(k.fact, ALL);

        let mut timed = Scripted {
            forms: Vec::new(),
            window_calls: 0,
            draft_calls: 0,
            form_bits: 0,
            factored_fast: false,
        };
        let k = measure(&mut timed, false, Some(false)).unwrap();
        assert_eq!(timed.forms, vec![0]);
        // 2 * sweeps * widths warm windows + (1 untimed + REPS) per width
        assert_eq!(
            timed.window_calls,
            2 * SWEEPS * WIDTHS.len() + WIDTHS.len() * (1 + cost_rule::REPS)
        );
        assert_eq!(timed.draft_calls, 2 * (1 + cost_rule::REPS));
        assert_eq!(k.fact, 0);
        for (i, m) in k.ms.iter().enumerate() {
            assert_eq!(*m, 10.0 + i as f64);
        }
        assert_eq!(k.step_ms, (16.0 - 2.0) / 7.0);
    }

    /// Port-added: the raced path chooses the factored form per width by the
    /// margin, sends the chosen mask, and takes the chosen form's prices.
    #[test]
    fn measure_race_sets_fact_by_the_margin_and_uses_that_forms_prices() {
        let mut timer = Scripted {
            forms: Vec::new(),
            window_calls: 0,
            draft_calls: 0,
            form_bits: 0,
            factored_fast: true,
        };
        let k = measure(&mut timer, false, None).unwrap();
        assert_eq!(k.fact, ALL);
        // the last form sent is the chosen mask after the race
        assert_eq!(*timer.forms.last().unwrap(), ALL);
        for (i, m) in k.ms.iter().enumerate() {
            assert_eq!(*m, (10.0 + i as f64) * 0.5);
        }
        assert_eq!(k.step_ms, (16.0 - 2.0) / 7.0);
        assert!(reusable(k, false));

        // A blocked race returns after the chosen form with zero prices.
        let mut blocked = Scripted {
            forms: Vec::new(),
            window_calls: 0,
            draft_calls: 0,
            form_bits: 0,
            factored_fast: true,
        };
        let k = measure(&mut blocked, true, None).unwrap();
        assert_eq!(k.fact, ALL);
        assert_eq!(blocked.forms.last().copied(), Some(ALL));
        assert_eq!(k.ms, [0.0; WIDTHS.len()]);
        assert_eq!(k.step_ms, 0.0);
        assert!(reusable(k, true));
        // Kept's extern layout stays 96 bytes.
        assert_eq!(std::mem::size_of::<Kept>(), 96);
    }
}
