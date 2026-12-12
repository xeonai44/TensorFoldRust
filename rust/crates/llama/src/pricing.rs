//! What a drafted round is worth: rounds' times by their rows, and the depth
//! landing the most tokens a millisecond.
//!
//! Port of `zig/src/families/llama/pricing.zig` (132 lines).

/// The newest sample's weight in the running times.
const RATE: f64 = 0.1;

/// The running average with the newest sample.
pub fn ema(kept: Option<f64>, sample: f64) -> f64 {
    match kept {
        Some(k) => k + RATE * (sample - k),
        None => sample,
    }
}

/// A round's milliseconds by its window's rows, a line fitted to the recent
/// rounds (a window costs more with rows).
///
/// Upstream: `pricing.zig:13  pub const Fit`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fit {
    pub samples: u32,
    pub x: f64,
    pub y: f64,
    pub xx: f64,
    pub xy: f64,
}

impl Fit {
    /// Adds one round.
    ///
    /// Upstream: `pricing.zig:20  pub fn add`.
    pub fn add(&mut self, rows: f64, ms: f64) {
        if self.samples == 0 {
            *self = Fit {
                samples: 1,
                x: rows,
                y: ms,
                xx: rows * rows,
                xy: rows * ms,
            };
            return;
        }
        self.samples += 1;
        self.x = ema(Some(self.x), rows);
        self.y = ema(Some(self.y), ms);
        self.xx = ema(Some(self.xx), rows * rows);
        self.xy = ema(Some(self.xy), rows * ms);
    }

    /// Milliseconds a window of `rows` takes: the fitted line, or the mean
    /// while the rows seen hardly vary.
    ///
    /// Upstream: `pricing.zig:35  pub fn at`.
    pub fn at(&self, rows: f64) -> f64 {
        let spread = self.xx - self.x * self.x;
        if spread < 0.25 {
            return self.y;
        }
        let slope = ((self.xy - self.x * self.y) / spread).max(0.0);
        (self.y + slope * (rows - self.x)).max(0.5 * self.y)
    }
}

/// The drafting depth with the most tokens a millisecond: `1 + p + ... + p^k`
/// tokens for `k + 1` rows and `k` steps.
///
/// Upstream: `pricing.zig:47  pub fn depthDrafting`.
pub fn depth_drafting(p: f64, rounds: Fit, step_ms: f64, most: usize) -> usize {
    let mut best: usize = 1;
    let mut best_rate: f64 = 0.0;
    let mut expect: f64 = 1.0;
    let mut pk: f64 = 1.0;
    for k in 1..most + 1 {
        pk *= p;
        expect += pk;
        let kf = k as f64;
        let r = expect / (rounds.at(kf + 1.0) + kf * step_ms);
        if r > best_rate {
            best_rate = r;
            best = k;
        }
    }
    best
}

/// The depth with the most tokens a millisecond, 0 when a plain round (one
/// row, no drafts) lands more.
///
/// Upstream: `pricing.zig:64  pub fn depth`.
pub fn depth(p: f64, rounds: Fit, step_ms: f64, most: usize) -> usize {
    if most == 0 {
        return 0;
    }
    let k = depth_drafting(p, rounds, step_ms, most);
    let mut expect: f64 = 1.0;
    let mut pk: f64 = 1.0;
    for _ in 0..k {
        pk *= p;
        expect += pk;
    }
    let kf = k as f64;
    if expect / (rounds.at(kf + 1.0) + kf * step_ms) > 1.0 / rounds.at(1.0) {
        k
    } else {
        0
    }
}

/// A shared round's depth for each of `streams` streams: most tokens a
/// millisecond for the round, 0 if drafting costs.
///
/// Upstream: `pricing.zig:82  pub fn depthShared`.
pub fn depth_shared(p: f64, rounds: Fit, step_ms: f64, most: usize, streams: usize) -> usize {
    let s = streams as f64;
    let mut best: usize = 0;
    let mut best_rate = s / rounds.at(s);
    let mut expect: f64 = 1.0;
    let mut pk: f64 = 1.0;
    for k in 1..most + 1 {
        pk *= p;
        expect += pk;
        let kf = k as f64;
        let r = s * expect / (rounds.at(s * (kf + 1.0)) + s * kf * step_ms);
        if r > best_rate {
            best_rate = r;
            best = k;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors pricing.zig:94: the depth pays for its steps and rows, more at a
    /// higher acceptance, none past the ask or where a plain step lands more.
    #[test]
    fn the_depth_pays_for_its_steps_and_rows() {
        let mut flat = Fit::default();
        flat.add(4.0, 60.0);
        assert!((4..=7).contains(&depth(0.7, flat, 3.0, 15)));
        assert_eq!(depth(0.95, flat, 3.0, 15), 15);
        assert_eq!(depth(0.1, flat, 3.0, 15), 1);
        // a drafter that lands little and steps dearly stands aside
        assert_eq!(depth(0.1, flat, 30.0, 15), 0);
        assert_eq!(depth_drafting(0.1, flat, 30.0, 15), 1);
        assert_eq!(depth(0.95, flat, 3.0, 3), 3);
        assert!(depth(0.7, flat, 30.0, 15) <= 2);
        // rounds that grow 5 ms a row pull it down too
        let mut sloped = Fit::default();
        for i in 0..40 {
            let rows = (2 + i % 8) as f64;
            sloped.add(rows, 50.0 + 5.0 * rows);
        }
        assert!((sloped.at(10.0) - 100.0).abs() < 3.0);
        assert!(depth(0.7, sloped, 3.0, 15) < depth(0.7, flat, 3.0, 15));
        assert!(depth(0.95, sloped, 3.0, 15) >= 8);
        assert_eq!(depth(0.2, sloped, 8.0, 15), 0);
        assert!(depth(0.9, sloped, 3.0, 15) >= 4);
        // one row count seen: the mean stands in for the line
        let mut one = Fit::default();
        one.add(4.0, 60.0);
        one.add(4.0, 70.0);
        assert!((one.y - one.at(12.0)).abs() < 1e-9);
    }

    /// Mirrors pricing.zig:126: a shared round drafts where it pays for every
    /// stream, and not where it costs more.
    #[test]
    fn a_shared_round_drafts_only_where_it_pays() {
        let mut sloped = Fit::default();
        for i in 0..40 {
            let rows = (2 + i % 8) as f64;
            sloped.add(rows, 50.0 + 5.0 * rows);
        }
        assert!(depth_shared(0.9, sloped, 3.0, 15, 2) >= 2);
        assert_eq!(depth_shared(0.2, sloped, 3.0, 15, 2), 0);
        assert!(depth_shared(0.7, sloped, 3.0, 15, 4) <= depth_shared(0.7, sloped, 3.0, 15, 2));
        assert!(depth_shared(0.99, sloped, 3.0, 3, 2) <= 3);
        assert_eq!(ema(None, 5.0), 5.0);
        assert_eq!(ema(Some(5.0), 5.0), 5.0);
        assert!((ema(Some(0.0), 10.0) - 1.0).abs() < 1e-12);
    }
}
