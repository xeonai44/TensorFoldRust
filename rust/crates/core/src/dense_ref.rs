//! bf16 rows times weight rows in float64, the reference for every
//! backend's dense row kernels.
//!
//! Port of `zig/src/core/dense_ref.zig` (24 lines).

/// out\[n\] = x . w\[n\] for one row; tol: fp32 error of k / 32 sequential
/// terms and a 5-step tree, plus the result's ulp (upstream dense_ref.zig:5
/// row).
pub fn row(x: &[f64], w: &[f64], k: usize, out: &mut [f64], tol: &mut [f64]) {
    for (j, (o, t)) in out.iter_mut().zip(tol.iter_mut()).enumerate() {
        let mut s: f64 = 0.0;
        let mut mag: f64 = 0.0;
        for (a, b) in x[..k].iter().zip(&w[j * k..][..k]) {
            s += a * b;
            mag += (a * b).abs();
        }
        *o = s;
        *t = (((k / 32 + 6) as f64) * mag + s.abs()) * 2f64.powi(-24) + 1e-30;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_against_hand_values() {
        // upstream dense_ref.zig:16's test
        let mut out = [0f64; 2];
        let mut tol = [0f64; 2];
        row(&[1.0, 2.0], &[3.0, 4.0, -1.0, 0.5], 2, &mut out, &mut tol);
        assert_eq!(out, [11.0, 0.0]);
        assert!(tol[0] > 0.0 && tol[1] > 0.0);
    }
}
