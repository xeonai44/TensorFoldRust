//! QK norm and RoPE of one head in float64, the reference for every
//! backend's attention inputs.
//!
//! Port of `zig/src/core/qk_ref.zig` (143 lines).

use crate::bf16_round::round32;

/// One head: RMS-normed by `w` (None: as is), then rotate-half RoPE on its
/// first `rot` dims (no cos/sin: none) (upstream qk_ref.zig:6 head).
pub fn head(
    x: &[f64],
    w: Option<&[f64]>,
    eps: f64,
    cos: Option<&[f64]>,
    sin: Option<&[f64]>,
    rot: usize,
    y: &mut [f64],
) {
    let n = x.len();
    let ss = squares(x);
    let inv = if w.is_some() {
        1.0 / (ss / n as f64 + eps).sqrt()
    } else {
        1.0
    };
    let mut z = [0f64; 512];
    for (i, v) in x.iter().enumerate() {
        z[i] = v * inv * w.map_or(1.0, |ww| ww[i]);
    }
    let half = rot / 2;
    for (i, o) in y.iter_mut().enumerate() {
        let (Some(cos), Some(sin)) = (cos, sin) else {
            *o = z[i];
            continue;
        };
        if i >= rot {
            *o = z[i];
            continue;
        }
        let p = if i < half { i + half } else { i - half };
        let rotated = if i < half { -z[p] } else { z[p] };
        *o = z[i] * cos[i] + rotated * sin[i];
    }
}

/// The options of a head beyond `head`: MLX's bf16 rows (bf16(x inv) before
/// the weight, w bf16(x inv) before RoPE) (upstream qk_ref.zig:26 Points).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Points {
    pub row: bool,
    pub out: bool,
}

/// An fp32 run's stray: the inverse RMS by `spread`, each product or sum by
/// `u`, cos and sin by `trig` (0: float64) (upstream qk_ref.zig:29 Stray).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stray {
    pub spread: f64,
    pub u: f64,
    pub trig: f64,
}

/// a and b in order; NaN in either gives NaN for both (upstream
/// qk_ref.zig:32 order).
fn order(a: f64, b: f64) -> [f64; 2] {
    if a.is_nan() || b.is_nan() {
        return [f64::NAN; 2];
    }
    [a.min(b), a.max(b)]
}

/// The least and largest of the products of two intervals, widened by `u` of
/// the largest magnitude (upstream qk_ref.zig:38 mul).
fn mul(a: [f64; 2], b: [f64; 2], u: f64) -> [f64; 2] {
    let mut r = [f64::INFINITY, f64::NEG_INFINITY];
    for x in a {
        for y in b {
            let p = x * y;
            if p.is_nan() {
                return [f64::NAN; 2];
            }
            r = [r[0].min(p), r[1].max(p)];
        }
    }
    widen(r, u)
}

fn widen(r: [f64; 2], u: f64) -> [f64; 2] {
    let m = r[0].abs().max(r[1].abs()) * u;
    [r[0] - m, r[1] + m]
}

/// A normed value's ends over the inverse's spread: (x inv) w in fp32, or
/// w bf16(x inv) (`row`); bf16 with `out` (upstream qk_ref.zig:54 normed).
fn normed(x: f64, inv: f64, w: f64, p: Points, st: Stray) -> [f64; 2] {
    let mut r = [f64::INFINITY, f64::NEG_INFINITY];
    let a = st.spread + st.u + st.spread * st.u;
    for f in [1.0 - a, 1.0 + a] {
        for f2 in [1.0 - st.u, 1.0 + st.u] {
            let v = x * inv * f;
            let mut y = if p.row { w * round32(v as f32) as f64 } else { v * w * f2 };
            if p.out {
                y = round32(y as f32) as f64;
            }
            if y.is_nan() {
                return [f64::NAN; 2];
            }
            r = [r[0].min(y), r[1].max(y)];
        }
    }
    r
}

/// One head's bf16 outputs as ranges (upstream qk_ref.zig:68 headRange).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn head_range(
    x: &[f64],
    w: Option<&[f64]>,
    ss: f64,
    eps: f64,
    cos: Option<&[f64]>,
    sin: Option<&[f64]>,
    rot: usize,
    p: Points,
    st: Stray,
    lo: &mut [f64],
    hi: &mut [f64],
) {
    let inv = 1.0 / (ss / x.len() as f64 + eps).sqrt();
    let mut z = [[0f64; 2]; 512];
    for (i, v) in x.iter().enumerate() {
        z[i] = match w {
            Some(ww) => normed(*v, inv, ww[i], p, st),
            None => [*v, *v],
        };
    }
    let half = rot / 2;
    for (i, (l, h)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
        let mut t = z[i];
        if let (Some(cos), Some(sin)) = (cos, sin) {
            if i < rot {
                let pi = if i < half { i + half } else { i - half };
                let zp = if i < half {
                    [-z[pi][1], -z[pi][0]]
                } else {
                    z[pi]
                };
                let c = cos[i];
                let sn = sin[i];
                let a = mul(t, order(c - st.trig * c.abs(), c + st.trig * c.abs()), st.u);
                let b = mul(zp, order(sn - st.trig * sn.abs(), sn + st.trig * sn.abs()), st.u);
                t = widen([a[0] + b[0], a[1] + b[1]], st.u);
            }
        }
        let o = order(round32(t[0] as f32) as f64, round32(t[1] as f32) as f64);
        *l = o[0];
        *h = o[1];
    }
}

/// A v head by a unit RMS norm from its sum of squares: bf16(x inv), as ranges
/// over the inverse's spread (upstream qk_ref.zig:89 unitRange).
pub fn unit_range(x: &[f64], ss: f64, eps: f64, st: Stray, lo: &mut [f64], hi: &mut [f64]) {
    let inv = 1.0 / (ss / x.len() as f64 + eps).sqrt();
    for ((v, l), h) in x.iter().zip(lo.iter_mut()).zip(hi.iter_mut()) {
        let r = normed(*v, inv, 1.0, Points { out: true, ..Points::default() }, Stray { spread: st.spread, u: st.u, trig: 0.0 });
        *l = r[0];
        *h = r[1];
    }
}

/// A head's sum of squares in float64 (upstream qk_ref.zig:95 squares).
pub fn squares(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotate_half_pairs_and_leave_the_rest() {
        // upstream qk_ref.zig:101's test
        let mut y = [0f64; 4];
        // angle 90 degrees on the first pair
        head(&[1.0, 2.0, 3.0, 4.0], None, 0.0, Some(&[0.0, 0.0]), Some(&[1.0, 1.0]), 2, &mut y);
        assert_eq!(y, [-2.0, 1.0, 3.0, 4.0]);
        head(&[2.0; 4], Some(&[1.0, 1.0, 1.0, 3.0]), 0.0, None, None, 0, &mut y);
        assert_eq!(y, [1.0, 1.0, 1.0, 3.0]);
    }

    #[test]
    fn rounding_points_no_options_is_heads_value_mlxs_rows_round_before_the_weight_and_before_rope() {
        // upstream qk_ref.zig:109's test (the port's generator replays the
        // random draws; floatNorm becomes a uniform, the properties are
        // distribution-free)
        let mut rng = crate::test_rng::Rng::new(7);
        let mut x = [0f64; 64];
        let mut w = [0f64; 64];
        let mut cs = [0f64; 64];
        let mut sn = [0f64; 64];
        for (i, (((a, b), c), s)) in x
            .iter_mut()
            .zip(w.iter_mut())
            .zip(cs.iter_mut())
            .zip(sn.iter_mut())
            .enumerate()
        {
            *a = round32(rng.float() as f32) as f64;
            *b = round32((0.9 + 0.2 * rng.float()) as f32) as f64;
            let ang = 0.37 * ((i % 16 + 1) as f64);
            *c = ang.cos();
            *s = ang.sin();
        }
        let mut want = [0f64; 64];
        let mut lo = [0f64; 64];
        let mut hi = [0f64; 64];
        head(&x, Some(&w), 1e-6, Some(&cs), Some(&sn), 32, &mut want);
        head_range(
            &x, Some(&w), squares(&x), 1e-6, Some(&cs), Some(&sn), 32,
            Points::default(), Stray::default(), &mut lo, &mut hi,
        );
        for i in 0..64 {
            assert_eq!(lo[i], hi[i]);
            assert_eq!(round32(want[i] as f32) as f64, lo[i]);
        }
        head_range(
            &x, Some(&w), squares(&x), 1e-6, None, None, 0,
            Points { row: true, out: true }, Stray::default(), &mut lo, &mut hi,
        );
        let inv = 1.0 / (squares(&x) / 64.0 + 1e-6).sqrt();
        for i in 0..64 {
            assert_eq!(round32((w[i] * (round32((x[i] * inv) as f32) as f64)) as f32) as f64, lo[i]);
        }
        head_range(
            &x, Some(&w), squares(&x), 1e-6, Some(&cs), Some(&sn), 64,
            Points { row: true, out: true }, Stray { spread: 2f64.powi(-20), u: 2f64.powi(-24), trig: 2f64.powi(-22) },
            &mut lo, &mut hi,
        );
        let mut wide: usize = 0;
        for i in 0..64 {
            assert!(lo[i] <= hi[i]);
            if lo[i] != hi[i] {
                wide += 1;
            }
        }
        assert!(wide < 16); // most outputs stay decided
        unit_range(&x, squares(&x), 1e-6, Stray::default(), &mut lo, &mut hi);
        for (v, l) in x.iter().zip(&lo) {
            assert_eq!(round32((v * inv) as f32) as f64, *l);
        }
    }
}
