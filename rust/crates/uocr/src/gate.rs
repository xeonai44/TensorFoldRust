//! A run's rows against float32 ones, gated by the reference's bf16 distance (twice it, at most); a reply's ties.
//!
//! Port of `zig/src/families/uocr/gate.zig` (125 lines).

use crate::resize::{bf16, widen};

/// The cosine over all values and the largest relative L2 error of one row.
/// Upstream: `gate.zig:5  pub const Match`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Match {
    pub cosine: f64,
    pub worst_row: f64,
    pub worst_at: usize,
}

/// Upstream: `gate.zig:8  pub fn match`.
#[must_use]
pub fn match_rows(ours: &[f32], exact: &[f32], width: usize) -> Match {
    assert!(width > 0, "row width must be positive");
    let mut dot = 0.0f64;
    let mut aa = 0.0f64;
    let mut bb = 0.0f64;
    let mut m = Match {
        cosine: 0.0,
        worst_row: 0.0,
        worst_at: 0,
    };
    let mut row = 0usize;
    while row < ours.len() {
        let mut rd = 0.0f64;
        let mut rb = 0.0f64;
        for (&a32, &b32) in ours[row..row + width].iter().zip(&exact[row..row + width]) {
            let a = f64::from(a32);
            let b = f64::from(b32);
            dot += a * b;
            aa += a * a;
            bb += b * b;
            rd += (a - b) * (a - b);
            rb += b * b;
        }
        let rel = (rd / rb.max(1e-30)).sqrt();
        if rel > m.worst_row {
            m.worst_row = rel;
            m.worst_at = row / width;
        }
        row += width;
    }
    m.cosine = dot / (aa * bb).max(1e-300).sqrt();
    m
}

/// The float32 rows rounded to bf16, against themselves: the closest any bf16 result can be.
/// Upstream: `gate.zig:37  pub fn rounding`.
#[must_use]
pub fn rounding(exact: &[f32], width: usize) -> Match {
    let r: Vec<f32> = exact.iter().map(|&x| widen(bf16(x))).collect();
    match_rows(&r, exact, width)
}

/// Upstream: `gate.zig:44  pub const factor`.
pub const FACTOR: f64 = 2.0;

/// Upstream: `gate.zig:46  pub const Verdict`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Verdict {
    pub pass: bool,
    pub cosine_err: f64,
    pub cosine_limit: f64,
    pub row: f64,
    pub row_at: usize,
    pub row_limit: f64,
}

/// Ours within `factor` of the larger of the reference's bf16 error and bf16 rounding's, in cosine and worst row.
/// Upstream: `gate.zig:49  pub fn verdict`.
#[must_use]
pub fn verdict(ours: Match, reference: Match, rounded: Match) -> Verdict {
    let cosine_limit = FACTOR * (1.0 - reference.cosine.min(rounded.cosine));
    let row_limit = FACTOR * reference.worst_row.max(rounded.worst_row);
    let cosine_err = 1.0 - ours.cosine;
    Verdict {
        pass: cosine_err <= cosine_limit && ours.worst_row <= row_limit,
        cosine_err,
        cosine_limit,
        row: ours.worst_row,
        row_at: ours.worst_at,
        row_limit,
    }
}

/// How many bf16 steps apart two logits are, a step being bf16's spacing at the larger one's size.
/// Upstream: `gate.zig:67  pub fn bf16Steps`.
#[must_use]
pub fn bf16_steps(x: f32, y: f32) -> f32 {
    let size = x.abs().max(y.abs());
    if size == 0.0 {
        return 0.0;
    }
    // Zig std.math.frexp gives size = m * 2^e, m in [0.5, 1); subnormals
    // are scaled up until normal so the same exponent is recovered.
    let bits = size.to_bits();
    let exp_bits = ((bits >> 23) & 0xff) as i32;
    let e = if exp_bits == 0 {
        // Subnormal: at most 23 doublings.
        let mut v = size;
        let mut e = -126i32;
        while v < 0.5 {
            v *= 2.0;
            e -= 1;
        }
        e
    } else {
        exp_bits - 126
    };
    let ulp = 2.0f32.powi(e - 1 - 7);
    (x - y).abs() / ulp
}

/// A reference step's two highest logits: id, logit, id, logit.
/// Upstream: `gate.zig:83  pub const Top2`.
pub type Top2 = [f64; 4];

/// Upstream: `gate.zig:86  pub const Departure`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Departure {
    pub same_two: bool,
    pub ours: f32,
    pub theirs: f32,
}

impl Departure {
    /// Upstream: `gate.zig:90  pub fn tie`.
    #[must_use]
    pub fn tie(self) -> bool {
        self.same_two && self.ours <= 1.0 && self.theirs <= 1.0
    }
}

/// Our bf16 logits `lg` picked `ours` where the reference picked `want`, with the reference's `top2`.
/// Upstream: `gate.zig:96  pub fn departure`.
#[must_use]
pub fn departure(lg: &[u16], ours: u32, want: u32, top2: Top2) -> Departure {
    let t0 = top2[0] as u32;
    let t1 = top2[2] as u32;
    Departure {
        same_two: (t0 == ours && t1 == want) || (t0 == want && t1 == ours),
        ours: bf16_steps(widen(lg[ours as usize]), widen(lg[want as usize])),
        theirs: bf16_steps(top2[1] as f32, top2[3] as f32),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `gate.zig:56` (`port-added`: owning slices instead of allocator arguments).
    #[test]
    fn a_run_equal_to_float32_passes_and_one_twice_as_far_as_the_reference_fails() {
        let exact = [1f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let near = [1.01f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let far = [1.5f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let reference = match_rows(&near, &exact, 4);
        let rounded = rounding(&exact, 4);
        assert!(verdict(match_rows(&exact, &exact, 4), reference, rounded).pass);
        assert!(!verdict(match_rows(&far, &exact, 4), reference, rounded).pass);
    }

    /// Mirrors `gate.zig:74`.
    #[test]
    fn bf16_steps_between_two_logits_follow_bf16s_spacing_at_their_size() {
        assert_eq!(0.0f32, bf16_steps(24.5, 24.5));
        assert_eq!(1.0f32, bf16_steps(24.0, 24.125));
        assert_eq!(2.0f32, bf16_steps(40.0, 40.5));
        assert_eq!(4.0f32, bf16_steps(-30.0, -29.5));
        assert_eq!(0.5f32, bf16_steps(1.0, 257.0 / 256.0));
    }

    /// Mirrors `gate.zig:106`.
    #[test]
    fn a_departure_is_a_tie_only_with_the_same_two_contenders_and_both_margins_within_one_bf16_step() {
        let mut lg = [0u16; 8];
        lg[3] = bf16(24.125);
        lg[5] = bf16(24.0);
        let t = departure(&lg, 3, 5, [5.0, 24.0625, 3.0, 24.0]);
        assert!(t.tie() && t.same_two && t.ours == 1.0 && t.theirs == 0.5);
        assert!(!departure(&lg, 3, 5, [5.0, 24.0625, 7.0, 24.0]).tie());
        assert!(!departure(&lg, 3, 5, [5.0, 24.5, 3.0, 24.0]).tie());
        lg[3] = bf16(24.5);
        assert!(!departure(&lg, 3, 5, [5.0, 24.0625, 3.0, 24.0]).tie());
    }
}
