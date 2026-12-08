//! Classify the checkpoint-wide centered or direct RMSNorm convention,
//! rejecting ambiguous mixtures.
//!
//! Port of `zig/src/families/flashnext/cuda_norms.zig` (27 lines).

/// The offset (1: centered, 0: direct) every layer's norm means agree on
/// (upstream cuda_norms.zig:4 offset).
pub fn offset<const N: usize>(input: [f64; N]) -> Result<f32, InvalidNormConvention> {
    const { assert!(N >= 2 && N % 2 == 0, "an even pair of layers at least") };
    let mut means = input;
    let mut above: usize = 0;
    for mean in means {
        if !mean.is_finite() {
            return Err(InvalidNormConvention);
        }
        if mean > 0.5 {
            above += 1;
        }
    }
    means.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let median = (means[N / 2 - 1] + means[N / 2]) / 2.0;
    if above * 10 >= N * 9 && (0.75..=1.5).contains(&median) {
        return Ok(0.0);
    }
    if above * 10 <= N && (-0.5..=0.25).contains(&median) {
        return Ok(1.0);
    }
    Err(InvalidNormConvention)
}

/// The ambiguous or non-finite convention (upstream's `error.InvalidNormConvention`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidNormConvention;

impl std::fmt::Display for InvalidNormConvention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidNormConvention")
    }
}

impl std::error::Error for InvalidNormConvention {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centered_and_direct_norms_have_distinct_offsets_mixed_and_nonfinite_conventions_fail() {
        // upstream cuda_norms.zig:15's test
        assert_eq!(offset([-0.1f64; 48]), Ok(1.0));
        assert_eq!(offset([1.05f64; 48]), Ok(0.0));
        let mut mixed = [1.0f64; 48];
        mixed[..24].fill(0.0);
        assert_eq!(offset(mixed), Err(InvalidNormConvention));
        mixed[0] = f64::NAN;
        assert_eq!(offset(mixed), Err(InvalidNormConvention));
    }
}
