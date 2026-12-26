//! The DINOv3 encoder's gate: ours against the float32 ruler within twice torch
//! bf16's distance, cosine and worst row.
//!
//! Port of `zig/src/families/idol/dino_reference.zig` (68 lines).

use crate::dino_config as cfg;
use crate::reference as refs;

pub use crate::reference::Match;
/// Upstream's `pub const match = ref.match`; Rust cannot name a function
/// `match`, so the root `reference::matching` function is used under its
/// existing Rust name.
pub use crate::reference::matching;

/// Ours and torch's against the ruler, and whether ours passes.
///
/// Upstream: `dino_reference.zig:10  pub const Gate`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gate {
    pub ours: Match,
    pub torch: Match,
    pub pass: bool,
}

/// Ours and torch's rows [n, 1280] each against the ruler's: worst row and
/// 1 - cosine within 2x torch's.
///
/// Upstream: `dino_reference.zig:13  pub fn gate`.
#[must_use]
pub fn gate(ours: &[f32], torch: &[f32], ruler: &[f32]) -> Gate {
    let o = refs::matching(ours, ruler, cfg::WIDTH);
    let t = refs::matching(torch, ruler, cfg::WIDTH);
    Gate {
        ours: o,
        torch: t,
        pass: refs::within(o, t),
    }
}

/// The row holding the largest relative L2 error against `theirs`, and that
/// error.
///
/// Upstream: `dino_reference.zig:20  pub fn worstRow`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorstRow {
    pub row: usize,
    pub err: f64,
}

/// Upstream: `dino_reference.zig:20  pub fn worstRow` (port result struct).
#[must_use]
pub fn worst_row(ours: &[f32], theirs: &[f32]) -> WorstRow {
    assert!(ours.len() == theirs.len() && ours.len() % cfg::WIDTH == 0);
    let mut worst: f64 = 0.0;
    let mut at: usize = 0;
    let mut row: usize = 0;
    while row * cfg::WIDTH < ours.len() {
        let mut rd: f64 = 0.0;
        let mut rb: f64 = 0.0;
        for (&a, &b) in ours[row * cfg::WIDTH..][..cfg::WIDTH]
            .iter()
            .zip(&theirs[row * cfg::WIDTH..][..cfg::WIDTH])
        {
            let a = f64::from(a);
            let b = f64::from(b);
            rd += (a - b) * (a - b);
            rb += b * b;
        }
        let e = (rd / rb.max(1e-30)).sqrt();
        if e > worst {
            worst = e;
            at = row;
        }
        row += 1;
    }
    WorstRow {
        row: at,
        err: worst,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic normal draw for the upstream-style planted-error test.
    struct Normal(u64);

    impl Normal {
        fn next_f32(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32) / ((1u32 << 24) as f32)
        }

        fn normal(&mut self) -> f32 {
            let u1 = self.next_f32().max(1e-7);
            let u2 = self.next_f32();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        }
    }

    /// Mirrors dino_reference.zig:40: a planted 2% error in one of 64 feature
    /// rows fails the gate, though its cosine alone would pass.
    #[test]
    fn a_planted_2_percent_error_in_one_of_64_feature_rows_fails_the_gate_though_its_cosine_alone_would_pass()
     {
        let n = 64 * cfg::WIDTH;
        let mut rng = Normal(11);
        let mut ruler = vec![0.0f32; n];
        let mut torch = vec![0.0f32; n];
        let mut ours = vec![0.0f32; n];
        for i in 0..n {
            ruler[i] = rng.normal();
            torch[i] = ruler[i] * (1.0 + 4e-3 * rng.normal());
            ours[i] = ruler[i] * (1.0 + 3e-3 * rng.normal());
        }
        assert!(gate(&ours, &torch, &ruler).pass);
        let base = 37 * cfg::WIDTH;
        for i in 0..cfg::WIDTH {
            ours[base + i] += 0.02 * ruler[base + i];
        }
        let g = gate(&ours, &torch, &ruler);
        assert!(!g.pass);
        assert!(refs::within_cosine(g.ours, g.torch));
        assert_eq!(37, worst_row(&ours, &ruler).row);
    }

    /// Mirrors dino_reference.zig:63: a NaN anywhere in ours fails the gate.
    #[test]
    fn a_nan_anywhere_in_ours_fails_the_gate() {
        let ruler = vec![1.0f32; 2 * cfg::WIDTH];
        let mut ours = ruler.clone();
        ours[cfg::WIDTH + 3] = f32::NAN;
        assert!(!gate(&ours, &ruler, &ruler).pass);
    }
}
