//! tf-idol-birefnet's gates against the float64 ruler, each within twice
//! torch's own distance from it.
//!
//! Port of `zig/src/families/idol/birefnet_reference.zig` (102 lines).

use crate::reference as refs;

pub use crate::reference::Match;

/// Ours and torch's against the ruler in rows of `width`: worst row and
/// 1 - cosine within twice torch's.
///
/// Upstream: `birefnet_reference.zig:8  pub const Verdict`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Verdict {
    pub ours: Match,
    pub torch: Match,
    pub pass: bool,
}

/// Upstream: `birefnet_reference.zig:10  pub fn gate`.
#[must_use]
pub fn gate(ours: &[f32], torch: &[f32], ruler: &[f32], width: usize) -> Verdict {
    let o = matching(ours, ruler, width);
    let t = matching(torch, ruler, width);
    Verdict {
        ours: o,
        torch: t,
        pass: refs::within(o, t),
    }
}

/// `reference.match`, 1 - cos as `|a/|a| - b/|b||^2 / 2`: a dot product cannot
/// resolve 1e-12 and turns negative.
///
/// Upstream: `birefnet_reference.zig:17  pub fn match`.
#[must_use]
pub fn matching(ours: &[f32], theirs: &[f32], width: usize) -> Match {
    let mut m = refs::matching(ours, theirs, width);
    let mut aa: f64 = 0.0;
    let mut bb: f64 = 0.0;
    for (&x, &y) in ours.iter().zip(theirs.iter()) {
        let x = f64::from(x);
        let y = f64::from(y);
        aa += x * x;
        bb += y * y;
    }
    let na = aa.max(1e-300).sqrt();
    let nb = bb.max(1e-300).sqrt();
    let mut d: f64 = 0.0;
    for (&x, &y) in ours.iter().zip(theirs.iter()) {
        let e = f64::from(x) / na - f64::from(y) / nb;
        d += e * e;
    }
    m.cosine = 1.0 - d / 2.0;
    m
}

/// Pixels (of `channels` bytes) where two 8-bit pictures differ, and the
/// largest difference.
///
/// Upstream: `birefnet_reference.zig:37  pub const Diff`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Diff {
    pub pixels: usize,
    pub max: u8,
}

/// Upstream: `birefnet_reference.zig:39  pub fn diff`.
#[must_use]
pub fn diff(a: &[u8], b: &[u8], channels: usize) -> Diff {
    assert!(a.len() == b.len() && a.len() % channels == 0);
    let mut d = Diff::default();
    let mut i = 0usize;
    while i < a.len() {
        let mut most: u8 = 0;
        for (&x, &y) in a[i..][..channels].iter().zip(&b[i..][..channels]) {
            most = most.max(x.abs_diff(y));
        }
        if most > 0 {
            d.pixels += 1;
        }
        d.max = d.max.max(most);
        i += channels;
    }
    d
}

/// 8-bit against the ruler: differing pixels within twice torch's, largest
/// difference within torch's (or one).
///
/// Upstream: `birefnet_reference.zig:53  pub fn withinDiff`.
#[must_use]
pub fn within_diff(ours: Diff, torch: Diff) -> bool {
    ours.pixels <= 2 * torch.pixels && ours.max <= torch.max.max(1)
}

/// The picture: pixels and largest difference within twice torch's (one alpha
/// level moves a pixel up to two).
///
/// Upstream: `birefnet_reference.zig:58  pub fn withinPicture`.
#[must_use]
pub fn within_picture(ours: Diff, torch: Diff) -> bool {
    ours.pixels <= 2 * torch.pixels && ours.max <= 2 * torch.max.max(1)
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

    /// Mirrors birefnet_reference.zig:62: a planted 2% error in one logits row
    /// fails the gate.
    #[test]
    fn a_planted_2_percent_error_in_one_logits_row_fails_the_gate() {
        let n = 64 * 1024;
        let mut rng = Normal(3);
        let mut ruler = vec![0.0f32; n];
        let mut torch = vec![0.0f32; n];
        let mut ours = vec![0.0f32; n];
        for i in 0..n {
            ruler[i] = 8.0 * rng.normal();
            torch[i] = ruler[i] * (1.0 + 1e-5 * rng.normal());
            ours[i] = ruler[i] * (1.0 + 1e-6 * rng.normal());
        }
        assert!(gate(&ours, &torch, &ruler, 1024).pass);
        for o in &mut ours[17 * 1024..][..1024] {
            *o *= 1.02;
        }
        assert!(!gate(&ours, &torch, &ruler, 1024).pass);
    }

    /// Mirrors birefnet_reference.zig:82: a planted mismatch in the alpha or
    /// the picture fails its gate.
    #[test]
    fn a_planted_mismatch_in_the_alpha_or_the_picture_fails_its_gate() {
        let base = [0u8, 10, 200, 254, 128, 3];
        let mut ruler = [0u8; 24];
        for (i, r) in ruler.iter_mut().enumerate() {
            *r = base[i % 6];
        }
        let mut torch = ruler;
        torch[1] += 1;
        torch[7] += 1;
        let mut ours = ruler;
        ours[2] += 1;
        assert!(within_diff(diff(&ours, &ruler, 1), diff(&torch, &ruler, 1)));
        ours[5] += 2;
        assert!(!within_diff(
            diff(&ours, &ruler, 1),
            diff(&torch, &ruler, 1)
        ));
        ours[5] -= 2;
        for i in [8usize, 9, 10, 11] {
            ours[i] = ours[i].wrapping_add(1);
        }
        assert!(!within_diff(
            diff(&ours, &ruler, 1),
            diff(&torch, &ruler, 1)
        ));
        assert!(within_picture(
            Diff { pixels: 27, max: 2 },
            Diff { pixels: 26, max: 1 }
        ));
        assert!(!within_picture(
            Diff { pixels: 27, max: 3 },
            Diff { pixels: 26, max: 1 }
        ));
        assert!(!within_picture(
            Diff { pixels: 53, max: 1 },
            Diff { pixels: 26, max: 1 }
        ));
        // three channels a pixel: one pixel, however many of its channels differ
        assert_eq!(1, diff(&[1u8, 2, 3], &[2u8, 3, 4], 3).pixels);
    }
}
