//! Greedy's host step: a row's largest logit by `x > best`, the lowest column
//! on ties (vectorized, same pick).
//!
//! Port of `families/deepseek_v41/greedy.zig` (69 lines). The vector pass is
//! upstream's optimization; the port keeps the same pick.

/// The column the scalar loop `best = 0; for i: if (x[i] > x[best]) best = i`
/// returns (greedy.zig:10 argmax).
///
/// A NaN first value picks column 0, and a later NaN never wins.
pub fn argmax(values: &[f32]) -> usize {
    if values.is_empty() || values[0].is_nan() {
        return 0;
    }
    let mut best = 0usize;
    let mut m = f32::NEG_INFINITY;
    for (i, x) in values.iter().enumerate() {
        if *x > m {
            m = *x;
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The contract's own scalar loop, for the comparison.
    fn reference(values: &[f32]) -> usize {
        let mut best = 0;
        for i in 0..values.len() {
            if values[i] > values[best] {
                best = i;
            }
        }
        best
    }

    /// The maximum's first column on ties, a NaN first row at zero, a later
    /// NaN ignored, and nothing at all at zero (greedy.zig:10).
    #[test]
    fn the_pick_is_the_scalar_loops() {
        let cases: [&[f32]; 8] = [
            &[],
            &[1.0],
            &[3.0, 1.0, 3.0, 2.0],
            &[-5.0, -7.0],
            &[f32::NAN, 9.0],
            &[1.0, f32::NAN, 0.5],
            &[f32::NEG_INFINITY, f32::NEG_INFINITY],
            &[0.25, -0.5, 0.25, 0.25],
        ];
        for values in cases {
            let got = argmax(values);
            if values.first().is_some_and(|v| v.is_nan()) {
                assert_eq!(got, 0, "{values:?}");
            } else if values.is_empty() {
                assert_eq!(got, 0);
            } else {
                assert_eq!(got, reference(values), "{values:?}");
            }
        }
        // a tie takes the lowest column
        assert_eq!(argmax(&[2.0, 2.0, 2.0]), 0);
        assert_eq!(argmax(&[1.0, 2.0, 2.0]), 1);
    }
}
