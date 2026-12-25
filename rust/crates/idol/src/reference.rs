//! Comparing a velocity with idol-sdk's: cosine, largest difference and worst
//! row, and the gate against fp32.
//!
//! Port of `zig/src/families/idol/reference.zig` (73 lines).

/// Upstream: `reference.zig:4  pub const Match`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Match {
    pub max_abs: f64,
    pub cosine: f64,
    pub worst_row: f64,
}

/// Largest absolute difference, cosine, and the largest relative L2 error of
/// one row of `width`.
///
/// Upstream: `reference.zig:7  pub fn match`.
#[must_use]
pub fn matching(ours: &[f32], theirs: &[f32], width: usize) -> Match {
    assert!(ours.len() == theirs.len() && ours.len() % width == 0);
    let mut dot: f64 = 0.0;
    let mut aa: f64 = 0.0;
    let mut bb: f64 = 0.0;
    let mut most: f64 = 0.0;
    let mut worst: f64 = 0.0;
    let mut row = 0usize;
    while row < ours.len() {
        let mut rd: f64 = 0.0;
        let mut rb: f64 = 0.0;
        for (&a, &b) in ours[row..][..width].iter().zip(&theirs[row..][..width]) {
            let a = f64::from(a);
            let b = f64::from(b);
            let d = a - b;
            dot += a * b;
            aa += a * a;
            bb += b * b;
            rd += d * d;
            rb += b * b;
            most = most.max(d.abs());
        }
        worst = worst.max((rd / rb.max(1e-30)).sqrt());
        row += width;
    }
    Match {
        max_abs: most,
        cosine: dot / (aa * bb).max(1e-300).sqrt(),
        worst_row: worst,
    }
}

/// How far ours may sit from the fp32 ruler: this many times the torch fp16
/// reference's own distance.
pub const FACTOR: f64 = 2.0;

/// Against the fp32 ruler: worst row and 1 - cosine within `factor` times the
/// fp16 reference's own; non-finite fails.
///
/// Upstream: `reference.zig:35  pub fn within`.
#[must_use]
pub fn within(ours: Match, reference: Match) -> bool {
    if !ours.cosine.is_finite() || !ours.worst_row.is_finite() {
        return false;
    }
    ours.worst_row <= FACTOR * reference.worst_row
        && (1.0 - ours.cosine) <= FACTOR * (1.0 - reference.cosine)
}

/// The cosine half of `within`: for a velocity, whose worst row the gate takes
/// over the whole run instead.
///
/// Upstream: `reference.zig:42  pub fn withinCosine`.
#[must_use]
pub fn within_cosine(ours: Match, reference: Match) -> bool {
    ours.cosine.is_finite() && (1.0 - ours.cosine) <= FACTOR * (1.0 - reference.cosine)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors reference.zig:49: a velocity matches itself exactly.
    #[test]
    fn a_velocity_matches_itself_exactly() {
        let v = [1.0f32, -2.0, 3.0, 0.5, 0.25, -1.0];
        let m = matching(&v, &v, 3);
        assert_eq!(0.0, m.max_abs);
        assert_eq!(0.0, m.worst_row);
        assert!((1.0 - m.cosine).abs() < 1e-15);
    }

    /// Mirrors reference.zig:57: a planted 5% error in one row fails the gate
    /// though everything else repeats exactly.
    #[test]
    fn a_planted_5_percent_error_in_one_row_fails_the_gate() {
        let n = 64 * 16;
        let mut ruler = vec![0.0f32; n];
        let mut fp16 = vec![0.0f32; n];
        let mut ours = vec![0.0f32; n];
        let mut state: u64 = 7;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5
        };
        for i in 0..n {
            ruler[i] = 1.0 + next();
            fp16[i] = ruler[i] * (1.0 + 1e-3 * next());
            ours[i] = ruler[i] * (1.0 + 1e-3 * next());
        }
        let reference = matching(&fp16, &ruler, 16);
        assert!(within(matching(&ours, &ruler, 16), reference));
        for o in &mut ours[5 * 16..][..16] {
            *o *= 1.05;
        }
        assert!(!within(matching(&ours, &ruler, 16), reference));
    }

    /// Mirrors reference.zig:68: non-finite values fail the gate.
    #[test]
    fn non_finite_values_fail_the_gate() {
        let ruler = [1.0f32, 2.0, 3.0, 4.0];
        let bad = [1.0f32, f32::NAN, 3.0, 4.0];
        assert!(!within(
            matching(&bad, &ruler, 2),
            matching(&ruler, &ruler, 2)
        ));
    }
}
