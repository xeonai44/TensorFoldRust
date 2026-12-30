//! Timings steer windows, never bits; retain each entry's fastest run
//! and retime outliers.
//!
//! Port of `zig/src/core/lanes/cost_rule.zig` (137 lines) — upstream's
//! anytype timers as the port's `Timer` trait.

use crate::Error;

/// Timed runs an entry keeps the fastest of, after one untimed
/// (upstream cost_rule.zig:5 reps).
pub const REPS: usize = 7;

/// An entry timed more than this fraction under the one before it is
/// noise (upstream cost_rule.zig:7 dip).
pub const DIP: f64 = 0.03;

/// A table this far from the reference at any entry is timed a second
/// time (upstream cost_rule.zig:9 drift).
pub const DRIFT: f64 = 0.15;

/// The timers' shape (upstream's anytype `ctx`: `time(i)`).
pub trait Timer {
    fn time(&mut self, i: usize) -> Result<f64, Error>;
}

/// The widths observer's shape (upstream's `afterWidth`).
pub trait AfterWidth {
    fn after_width(&mut self, i: usize) -> Result<(), Error>;
}

/// The fastest of `reps` runs after one untimed; `ctx.time(i)` times
/// entry `i` once, in ms (upstream cost_rule.zig:12 fastest).
pub fn fastest(ctx: &mut impl Timer, i: usize) -> Result<f64, Error> {
    ctx.time(i)?;
    let mut best = f64::INFINITY;
    for _ in 0..REPS {
        best = best.min(ctx.time(i)?);
    }
    Ok(best)
}

/// Retime both entries around a dip up to twice, retaining their
/// faster values (upstream cost_rule.zig:20 smooth).
pub fn smooth(ctx: &mut impl Timer, ms: &mut [f64]) -> Result<(), Error> {
    for _ in 0..2 {
        let mut dipped = false;
        for i in 1..ms.len() {
            if ms[i] >= ms[i - 1] * (1.0 - DIP) {
                continue;
            }
            ms[i - 1] = ms[i - 1].min(fastest(ctx, i - 1)?);
            ms[i] = ms[i].min(fastest(ctx, i)?);
            dipped = true;
        }
        if !dipped {
            return Ok(());
        }
    }
    Ok(())
}

/// True when any entry is more than `drift` from the reference's, or
/// the reference has another shape (upstream cost_rule.zig:34
/// drifted).
pub fn drifted(ms: &[f64], reference: &[f64]) -> bool {
    if ms.len() != reference.len() {
        return true;
    }
    for (&m, &r) in ms.iter().zip(reference.iter()) {
        // upstream's exact form: a non-positive or NaN reference is
        // always drifted (the negated comparison catches both)
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(r > 0.0) || changed(m, r) {
            return true;
        }
    }
    false
}

/// Compare a measured cost with its reference without imposing a
/// positive-reference policy (upstream cost_rule.zig:41 changed).
pub fn changed(ms: f64, reference: f64) -> bool {
    (ms - reference).abs() > DRIFT * reference
}

/// A window table's entry from its timed runs: the fastest, so one slow run
/// cannot set the table (upstream cost_rule.zig:155 keepFastest).
#[must_use]
pub fn keep_fastest(runs: &[f64]) -> f64 {
    runs.iter().fold(f64::INFINITY, |best, v| best.min(*v))
}

/// A kept table's spot check: one width's quick reading against the stored
/// entry (upstream cost_rule.zig:163 entryHolds).
#[must_use]
pub fn entry_holds(stored: f64, probed: f64) -> bool {
    if stored <= 0.0 || !stored.is_finite() {
        return false;
    }
    !changed(probed, stored)
}

/// A second full pass, each entry keeping its faster value (upstream
/// cost_rule.zig:46 again).
pub fn again(ctx: &mut impl Timer, ms: &mut [f64]) -> Result<(), Error> {
    for (i, m) in ms.iter_mut().enumerate() {
        *m = m.min(fastest(ctx, i)?);
    }
    Ok(())
}

/// Sample each width, then the observer; retries retain each width's
/// faster value (upstream cost_rule.zig:51 measureWidths).
pub fn measure_widths(
    windows: &mut impl Timer,
    observer: &mut impl AfterWidth,
    ms: &mut [f64],
    keep: bool,
) -> Result<(), Error> {
    for (i, m) in ms.iter_mut().enumerate() {
        let value = fastest(windows, i)?;
        *m = if keep { m.min(value) } else { value };
        observer.after_width(i)?;
    }
    Ok(())
}

/// Sample the widths in alternating passes, keeping each entry's fastest
/// finite positive time; the observer hears each width once (upstream
/// cost_rule.zig:31 interleaveWidths).
///
/// # Errors
/// The timer's own error, and [`Error::InvalidWindowCost`] when a width ends
/// with no positive finite time.
pub fn interleave_widths(
    windows: &mut impl Timer,
    observer: &mut impl AfterWidth,
    ms: &mut [f64],
    keep: bool,
) -> Result<(), Error> {
    for i in 0..ms.len() {
        windows.time(i)?;
    }
    if !keep {
        ms.fill(f64::INFINITY);
    }
    for pass in 0..REPS {
        for slot in 0..ms.len() {
            let i = if pass % 2 == 0 {
                ms.len() - 1 - slot
            } else {
                slot
            };
            let measured = windows.time(i)?;
            if measured > 0.0 && measured.is_finite() {
                ms[i] = ms[i].min(measured);
            }
            if i % REPS == pass {
                observer.after_width(i)?;
            }
        }
    }
    if ms.iter().any(|m| !(m.is_finite() && *m > 0.0)) {
        return Err(Error::InvalidWindowCost);
    }
    Ok(())
}

/// Sample the head between widths, keeping its whole-pass minimum;
/// retries retain each entry's faster value (upstream cost_rule.zig:60
/// measure).
pub fn measure(
    windows: &mut impl Timer,
    heads: &mut impl Timer,
    ms: &mut [f64],
    head_ms: Option<&mut f64>,
    keep: bool,
) -> Result<(), Error> {
    struct Observer<'a, T: Timer> {
        heads: &'a mut T,
        enabled: bool,
        best: f64,
    }
    impl<T: Timer> AfterWidth for Observer<'_, T> {
        fn after_width(&mut self, _: usize) -> Result<(), Error> {
            if self.enabled {
                self.best = self.best.min(self.heads.time(0)?);
            }
            Ok(())
        }
    }
    let mut observer = Observer {
        heads,
        enabled: head_ms.is_some(),
        best: f64::INFINITY,
    };
    interleave_widths(windows, &mut observer, ms, keep)?;
    if let Some(h) = head_ms {
        *h = if keep {
            h.min(observer.best)
        } else {
            observer.best
        };
    }
    Ok(())
}

/// Keep independent minima for one- and eight-level chains sampled
/// between widths (upstream cost_rule.zig:76 ChainLevel).
pub struct ChainLevel<T: Timer> {
    pub timer: T,
    pub best: [f64; 2],
}

impl<T: Timer> ChainLevel<T> {
    pub fn new(timer: T) -> ChainLevel<T> {
        ChainLevel {
            timer,
            best: [f64::INFINITY; 2],
        }
    }

    /// (upstream's afterWidth)
    pub fn after_width(&mut self, _: usize) -> Result<(), Error> {
        for (&levels, best) in [1usize, 8].iter().zip(self.best.iter_mut()) {
            *best = best.min(self.timer.time(levels)?);
        }
        Ok(())
    }

    /// (upstream's level)
    pub fn level(&self) -> f64 {
        (self.best[1] - self.best[0]) / 7.0
    }
}

/// Scripted runs per entry, consumed in order, for the tests (upstream
/// cost_rule.zig:92 Script).
#[cfg(test)]
struct Script<'a> {
    runs: &'a [&'a [f64]],
    next: &'a mut [usize],
}

#[cfg(test)]
impl Timer for Script<'_> {
    fn time(&mut self, i: usize) -> Result<f64, Error> {
        let at = self.next[i];
        self.next[i] += 1;
        Ok(self.runs[i][at])
    }
}

#[cfg(test)]
mod tests {
    use super::{drifted, fastest, smooth, Script};

    /// An entry keeps its fastest timed run, never the untimed one
    /// (upstream cost_rule.zig:102 — mirrored).
    #[test]
    fn the_fastest_run_wins() {
        let mut next = vec![0usize];
        {
            let runs: &[&[f64]] = &[&[1.0, 9.0, 5.0, 6.0, 4.5, 7.0, 8.0, 5.0]];
            let mut s = Script {
                runs,
                next: &mut next,
            };
            assert_eq!(fastest(&mut s, 0).unwrap(), 4.5);
        }
        assert_eq!(next[0], 8);
    }

    /// A dip times both entries again and keeps the faster values; a
    /// real dip stays (upstream cost_rule.zig:109 — mirrored).
    #[test]
    fn a_dip_retimes_both_entries() {
        let first = [4.0f64; 8];
        let second = [6.0f64; 8];
        let mut next = vec![0usize; 2];
        {
            let runs: &[&[f64]] = &[&first, &second];
            let mut s = Script {
                runs,
                next: &mut next,
            };
            let mut ms = [6.5, 6.0];
            smooth(&mut s, &mut ms).unwrap();
            assert_eq!(&ms, &[4.0, 6.0]);
        }
        let slow = [6.5f64; 16];
        let fast = [6.0f64; 16];
        let mut real_next = vec![0usize; 2];
        {
            let runs: &[&[f64]] = &[&slow, &fast];
            let mut real = Script {
                runs,
                next: &mut real_next,
            };
            let mut kept = [6.5, 6.0];
            smooth(&mut real, &mut kept).unwrap();
            assert_eq!(&kept, &[6.5, 6.0]);
        }
        assert_eq!(real_next[0], 16);
    }

    /// Drift is any entry more than 15 percent from the reference, or
    /// another shape (upstream cost_rule.zig:127 — mirrored).
    #[test]
    fn the_drift_rule() {
        assert!(!drifted(&[10.0, 20.0], &[11.0, 18.0]));
        assert!(drifted(&[10.0, 20.0], &[10.0, 24.0]));
        assert!(drifted(&[10.0], &[10.0, 20.0]));
        assert!(drifted(&[10.0], &[0.0]));
    }
    /// Port-added: keepFastest and entryHolds mirror cost_rule.zig:155/:163.
    #[test]
    fn the_kept_entry_spot_check() {
        use super::{entry_holds, keep_fastest};
        assert_eq!(keep_fastest(&[5.0, 2.0, 9.0]), 2.0);
        assert_eq!(keep_fastest(&[]), f64::INFINITY);
        assert!(entry_holds(10.0, 11.0));
        assert!(!entry_holds(10.0, 12.0));
        assert!(!entry_holds(0.0, 1.0));
        assert!(!entry_holds(f64::NAN, 1.0));
        // upstream cost_rule.zig:163: a NaN probe makes `changed` false, so the entry holds
        assert!(entry_holds(10.0, f64::NAN));
    }

}
