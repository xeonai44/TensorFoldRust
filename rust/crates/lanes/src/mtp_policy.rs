//! Explicit MTP controls share one cap and confidence convention across
//! drivers and common lane rounds.
//!
//! Port of `zig/src/core/lanes/mtp_policy.zig` (49 lines).

/// The explicit MTP controls (upstream mtp_policy.zig:3 Controls).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Controls {
    pub cap: Option<u32>,
    pub floor: Option<f64>,
}

/// The round's tunables the controls configure (upstream's `anytype`
/// rule with its `most` and `floor`).
pub trait Rule {
    fn most(&mut self) -> &mut usize;
    fn set_floor(&mut self, floor: Option<f64>);
}

/// The draft refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftError {
    BadDraftCount,
    BadDraftProbability,
}

impl std::fmt::Display for DraftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            DraftError::BadDraftCount => "BadDraftCount",
            DraftError::BadDraftProbability => "BadDraftProbability",
        })
    }
}

impl std::error::Error for DraftError {}

impl Controls {
    /// The cap over a maximum.
    pub fn limit(&self, maximum: usize) -> usize {
        match self.cap {
            Some(n) => (n as usize).min(maximum),
            None => maximum,
        }
    }

    /// The cap and floor applied to a round's rule (upstream mtp_policy.zig:8
    /// configure).
    pub fn configure(&self, rule: &mut impl Rule) {
        let limited = self.limit(*rule.most());
        *rule.most() = limited;
        rule.set_floor(self.floor);
    }

    /// A chain always verifies its first offered draft; subsequent
    /// cumulative chances must reach the floor (upstream mtp_policy.zig:13
    /// prefix).
    pub fn prefix(&self, chances: &[f64]) -> usize {
        let n = self.limit(chances.len());
        let Some(floor) = self.floor else {
            return n;
        };
        if n == 0 {
            return 0;
        }
        let mut kept: usize = 1;
        for chance in &chances[1..n] {
            if chance.is_nan() || *chance < floor {
                break;
            }
            kept += 1;
        }
        kept
    }
}

/// The backend reports per-level probabilities; the common allocator
/// consumes cumulative chain chances (upstream mtp_policy.zig:26
/// cumulative).
pub fn cumulative(raw: &[f32], out: &mut [f64]) -> Result<(), DraftError> {
    if raw.len() != out.len() {
        return Err(DraftError::BadDraftCount);
    }
    let mut chance: f64 = 1.0;
    for (p, v) in raw.iter().zip(out.iter_mut()) {
        if !(0.0..=1.0).contains(p) {
            return Err(DraftError::BadDraftProbability);
        }
        chance *= *p as f64;
        *v = chance;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_and_cumulative_confidence_retain_the_first_draft_and_both_endpoints() {
        // upstream mtp_policy.zig:36's test
        let chances = [0.8f64, 0.64, 0.512, 0.4096];
        for (floor, want) in [(0.0f64, 4usize), (0.5, 3), (1.0, 1)] {
            assert_eq!(Controls { floor: Some(floor), ..Controls::default() }.prefix(&chances), want);
        }
        assert_eq!(Controls { floor: Some(0.0), cap: Some(2) }.prefix(&chances), 2);
        assert_eq!(Controls { cap: Some(0), ..Controls::default() }.prefix(&chances), 0);
        let mut out = [0f64; 3];
        cumulative(&[0.5, 0.5, 0.5], &mut out).unwrap();
        assert_eq!(out, [0.5, 0.25, 0.125]);
        assert_eq!(
            cumulative(&[f32::NAN], &mut out[..1]),
            Err(DraftError::BadDraftProbability)
        );
    }
}
