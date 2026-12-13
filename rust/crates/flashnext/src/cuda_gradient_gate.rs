//! Apply the existing 0.15 gradient tolerance to both paths, both steps
//! and every worst-case sample.
//!
//! Port of `zig/src/families/flashnext/cuda_gradient_gate.zig` (20 lines).

/// `[path]``[step]``[sample]`'s error.
pub type Stats = [[[f64; 2]; 2]; 2];

/// The 0.15 tolerance: every sample finite and below it
/// (upstream cuda_gradient_gate.zig:4 accepts).
pub fn accepts(stats: Stats) -> bool {
    stats.iter().flatten().flatten().all(|e| e.is_finite() && *e >= 0.0 && *e < 0.15)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gate_refuses_cross_row_worst_boundary_step_and_nonfinite_errors() {
        // upstream cuda_gradient_gate.zig:9's test
        let valid: Stats = [[[0.05, 0.1], [0.05, 0.1]], [[0.05, 0.1], [0.05, 0.1]]];
        assert!(accepts(valid));
        for path in 0..2 {
            for step in 0..2 {
                for kind in 0..2 {
                    let mut invalid = valid;
                    invalid[path][step][kind] = 0.15;
                    assert!(!accepts(invalid));
                    let mut invalid = valid;
                    invalid[path][step][kind] = f64::NAN;
                    assert!(!accepts(invalid));
                }
            }
        }
    }
}
