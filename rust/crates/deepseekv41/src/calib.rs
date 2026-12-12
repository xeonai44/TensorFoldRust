//! The confidence head's correction per draft position, the siblings' per
//! rank, and the acceptance report.
//!
//! Port of `zig/src/families/deepseek_v41/draft/calib.zig` (105 lines).

/// Evidence at a position fades by this each round that reaches it.
pub const DECAY: f64 = 0.97;
/// The factor's prior weight, in units of summed probability.
pub const PRIOR: f64 = 2.0;
pub const F_MIN: f64 = 0.2;
pub const F_MAX: f64 = 3.0;
/// A calibrated chance never reaches 1.
pub const Q_MAX: f64 = 0.995;

/// Per draft position: decayed kept drafts and summed confidences.
///
/// Upstream: `calib.zig:12  pub const Calibration`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Calibration {
    pub kept: Vec<f64>,
    pub prob: Vec<f64>,
}

impl Calibration {
    /// Zeroed tables for `positions`.
    ///
    /// Upstream: `calib.zig:16  pub fn init`.
    pub fn new(positions: usize) -> Calibration {
        Calibration {
            kept: vec![0.0; positions],
            prob: vec![0.0; positions],
        }
    }

    /// The correction at position `j` (past the table, the last).
    ///
    /// Upstream: `calib.zig:30  pub fn factor`.
    pub fn factor(&self, j: usize) -> f64 {
        let at = j.min(self.kept.len() - 1);
        ((self.kept[at] + PRIOR) / (self.prob[at] + PRIOR)).clamp(F_MIN, F_MAX)
    }

    /// Draft j's chance to be kept given the ones before it were, from the
    /// head's confidence `p`.
    ///
    /// Upstream: `calib.zig:36  pub fn q`.
    pub fn q(&self, j: usize, p: f64) -> f64 {
        (p.max(0.0) * self.factor(j)).min(Q_MAX)
    }

    /// A verified window: its drafts' confidences, `keep` the rows committed
    /// (1 + drafts kept).
    ///
    /// Upstream: `calib.zig:41  pub fn record`.
    pub fn record(&mut self, probs: &[f64], keep: usize) {
        for (j, &p) in probs.iter().take(self.kept.len()).enumerate() {
            if j >= keep {
                break;
            }
            self.kept[j] = self.kept[j] * DECAY + if j + 1 < keep { 1.0 } else { 0.0 };
            self.prob[j] = self.prob[j] * DECAY + p.max(0.0);
        }
    }
}

/// Per sibling rank (2nd, 3rd... first token): decayed kept and summed draft
/// probabilities.
///
/// Upstream: `calib.zig:51  pub const SibCal`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SibCal {
    pub kept: [f64; 3],
    pub prob: [f64; 3],
}

impl SibCal {
    pub const S_PRIOR: f64 = 2.0;
    pub const S_MIN: f64 = 0.05;
    pub const S_MAX: f64 = 4.0;
    pub const S_Q_MAX: f64 = 0.95;

    /// Upstream: `calib.zig:59  pub fn factor`.
    pub fn factor(&self, j: usize) -> f64 {
        ((self.kept[j] + Self::S_PRIOR) / (self.prob[j] + Self::S_PRIOR))
            .clamp(Self::S_MIN, Self::S_MAX)
    }

    /// Upstream: `calib.zig:63  pub fn q`.
    pub fn q(&self, j: usize, p: f64) -> f64 {
        (p.max(0.0) * self.factor(j)).min(Self::S_Q_MAX)
    }

    /// Upstream: `calib.zig:67  pub fn record`.
    pub fn record(&mut self, j: usize, p: f64, kept: bool) {
        self.kept[j] = self.kept[j] * DECAY + if kept { 1.0 } else { 0.0 };
        self.prob[j] = self.prob[j] * DECAY + p.max(0.0);
    }
}

/// Acceptance evidence for reports: per position the verified / kept drafts,
/// first drafts kept by calibrated q bin.
///
/// Upstream: `calib.zig:74  pub const Stats`.
#[derive(Clone, Debug, PartialEq)]
pub struct Stats {
    pub reached: [u64; 16],
    pub kept: [u64; 16],
    pub positions: usize,
    pub q1: [[u64; 2]; Stats::BINS],
    pub rounds: u64,
    pub zero: u64,
    /// Joint rounds, their rows, their drafts verified, zero-depth slots.
    pub joint: [u64; 4],
}

impl Stats {
    pub const BINS: usize = 10;

    /// A round's counts: the drafts reached and kept per position, and the
    /// first draft's calibrated bin.
    ///
    /// Upstream: `calib.zig:84  pub fn add`.
    pub fn add(&mut self, q1: Option<f64>, verified: usize, keep: usize, first_kept: Option<bool>) {
        for j in 0..verified.min(keep).min(self.positions) {
            self.reached[j] += 1;
            self.kept[j] += u64::from(j + 1 < keep);
        }
        if let (Some(q), Some(k)) = (q1, first_kept) {
            let b = ((q * Self::BINS as f64) as usize).min(Self::BINS - 1);
            self.q1[b][0] += 1;
            self.q1[b][1] += u64::from(k);
        }
    }
}

impl Default for Stats {
    fn default() -> Self {
        Stats {
            reached: [0; 16],
            kept: [0; 16],
            positions: 0,
            q1: [[0; 2]; Stats::BINS],
            rounds: 0,
            zero: 0,
            joint: [0; 4],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors calib.zig:97: the factor moves toward kept over summed
    /// confidence.
    #[test]
    fn the_factor_moves_toward_kept_over_summed_confidence() {
        let mut c = Calibration::new(5);
        assert_eq!(c.factor(0), 1.0);
        for _ in 0..50 {
            c.record(&[0.5, 0.5], 3); // both drafts kept every time at confidence 0.5
        }
        assert!(c.factor(0) > 1.5 && c.factor(9) == c.factor(4));
        assert_eq!(c.q(0, 0.9), Q_MAX);
    }

    /// Upstream has no walk for the siblings or the report; this one pins their
    /// first counts.
    #[test]
    fn the_siblings_and_the_report_count() {
        let mut sib = SibCal::default();
        assert_eq!(sib.factor(0), 1.0);
        sib.record(1, 0.5, true);
        assert!(sib.factor(1) > 1.0);
        assert_eq!(sib.q(1, 0.9), SibCal::S_Q_MAX);
        let mut stats = Stats {
            positions: 4,
            ..Stats::default()
        };
        stats.add(Some(0.55), 3, 2, Some(true));
        assert_eq!(stats.reached[..3], [1, 1, 0]);
        assert_eq!(stats.kept[..3], [1, 0, 0]);
        assert_eq!(stats.q1[5], [1, 1]);
        stats.add(None, 1, 1, None);
        assert_eq!(stats.reached[0], 2);
    }
}
