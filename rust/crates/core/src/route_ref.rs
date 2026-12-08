//! Softmax top-k routing in float64, the reference every backend's
//! routing kernels are checked against.
//!
//! Port of `zig/src/core/route_ref.zig` (42 lines).

/// x . w for one router row (upstream route_ref.zig:4 dot).
pub fn dot(x: &[f64], w: &[f64]) -> f64 {
    x.iter().zip(w).map(|(a, b)| a * b).sum()
}

/// An fp32 dot's tolerance: every product exact, at most one rounding a
/// term of 2^-24 of the running |sum| (upstream route_ref.zig:11
/// dotTolerance).
pub fn dot_tolerance(x: &[f64], w: &[f64]) -> f64 {
    let t: f64 = x.iter().zip(w).map(|(a, b)| (a * b).abs()).sum();
    t * x.len() as f64 * 2f64.powi(-24) + 1e-30
}

/// The `ids.len` largest logits (the lower id among equal ones), largest
/// first, and weights e^(l_k - l_0) / their sum (upstream route_ref.zig:17
/// topk).
pub fn topk(logits: &[f64], ids: &mut [usize], weights: &mut [f64]) {
    for k in 0..ids.len() {
        let mut best: Option<usize> = None;
        for (i, v) in logits.iter().enumerate() {
            if ids[..k].contains(&i) {
                continue;
            }
            if best.is_none() || *v > logits[best.expect("set")] {
                best = Some(i);
            }
        }
        ids[k] = best.expect("a logit");
    }
    let mut total: f64 = 0.0;
    for id in ids.iter() {
        total += (logits[*id] - logits[ids[0]]).exp();
    }
    for (k, id) in ids.iter().enumerate() {
        weights[k] = (logits[*id] - logits[ids[0]]).exp() / total;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_top_picks_are_the_largest_ties_to_the_lower_id_weights_summing_to_one() {
        // upstream route_ref.zig:29's test
        let l = [1f64, 3.0, 3.0, -1.0, 2.0];
        let mut ids = [0usize; 3];
        let mut w = [0f64; 3];
        topk(&l, &mut ids, &mut w);
        assert_eq!(ids, [1, 2, 4]);
        assert!((w[0] + w[1] + w[2] - 1.0).abs() <= 1e-12);
        assert_eq!(w[0], w[1]);
        assert!(dot_tolerance(&[1.0, 2.0], &[3.0, -4.0]) > 0.0);
    }
}
