//! TF_LORA_ZERO_SKIP: the learned change's output kernel that skips zero xa
//! ranks, opt-in; off keeps main's dense loop.
//!
//! Port of `zig/src/families/nemotron/lora_zero_skip.zig` (11 lines). The
//! environment's boolean read is factored into [`parse`] so it is testable.

/// main's kernel: every rank's xa * b is added, so a NaN or infinite learned
/// b reaches y even where xa is 0 (lora_zero_skip.zig:3).
pub const DENSE: &str = "tf_train_lora_out";
/// Skips +-0 xa ranks: a NaN/Inf b there no longer reaches y; finite b keeps
/// dense bytes but the FMA -0.0 sign corner (lora_zero_skip.zig:5).
pub const SPARSE: &str = "tf_train_lora_out_skip";

/// The switch's name.
pub const SWITCH: &str = "TF_LORA_ZERO_SKIP";

/// A value that is neither 0 nor 1 (nor unset).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadEnvironmentValue;

impl std::fmt::Display for BadEnvironmentValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadEnvironmentValue")
    }
}

impl std::error::Error for BadEnvironmentValue {}

/// The switch's value: exactly 0 or 1, default off when unset; any other
/// value refuses the load.
///
/// # Errors
/// [`BadEnvironmentValue`] for anything but 0, 1 or unset.
pub fn parse(value: Option<&str>) -> Result<bool, BadEnvironmentValue> {
    match value {
        None => Ok(false),
        Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(_) => Err(BadEnvironmentValue),
    }
}

/// The switch, read once as a model's kernels load
/// (lora_zero_skip.zig:9 on).
///
/// # Errors
/// [`BadEnvironmentValue`].
pub fn on() -> Result<bool, BadEnvironmentValue> {
    parse(std::env::var(SWITCH).ok().as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only exact 0 and 1 are values; unset is off and anything else refuses
    /// (lora_zero_skip.zig:9).
    #[test]
    fn only_exact_zero_and_one_are_values() {
        assert_eq!(parse(None), Ok(false));
        assert_eq!(parse(Some("0")), Ok(false));
        assert_eq!(parse(Some("1")), Ok(true));
        assert_eq!(parse(Some("")), Err(BadEnvironmentValue));
        assert_eq!(parse(Some("2")), Err(BadEnvironmentValue));
        assert_eq!(parse(Some("true")), Err(BadEnvironmentValue));
        // the two kernels the switch picks between
        assert_ne!(DENSE, SPARSE);
    }

    /// One output of `tf_train_lora_out` (dense) or `tf_train_lora_out_skip`,
    /// in f32: the kernels' sum, then `y + scale * s`.
    ///
    /// Mirrors `lora_zero_skip_test.zig:67  fn mirror`.
    fn mirror(skip: bool, xa: &[f32], b: &[f32], y: f32, scale: f32) -> f32 {
        let mut s: f32 = 0.0;
        for (&x, &w) in xa.iter().zip(b) {
            if skip && x.to_bits() & 0x7fff_ffff == 0 {
                continue;
            }
            s += x * w;
        }
        y + scale * s
    }

    /// Mirrors `lora_zero_skip_test.zig:76` test "lora zero skip: the scalar
    /// witness, xa 0 against a NaN or infinite b, is NaN dense and 1 skipped".
    #[test]
    fn the_scalar_witness_xa_zero_against_a_nan_or_infinite_b_is_nan_dense_and_one_skipped() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for zero in [0.0f32, -0.0] {
                assert!(mirror(false, &[zero], &[bad], 1.0, 1.0).is_nan()); // main: 0 * b is added
                assert_eq!(1.0, mirror(true, &[zero], &[bad], 1.0, 1.0)); // the opt-in drops it
            }
        }
        let xa = [0.0f32, -0.0, 0.5, 0.0];
        let b = [3.0f32, -7.0, 0.25, -1.5e30];
        for y in [1.0f32, -0.0, 0.0, 1e-30] {
            let want = mirror(false, &xa, &b, y, 0.75).to_bits();
            assert_eq!(want, mirror(true, &xa, &b, y, 0.75).to_bits()); // finite b: the same bits
        }
    }

    /// Mirrors `lora_zero_skip_test.zig:91` test "lora zero skip: under a
    /// fused multiply-add a -0.0 sum survives a skipped rank, so a -0.0 y can
    /// flip sign".
    #[test]
    fn under_a_fused_multiply_add_a_negative_zero_sum_survives_a_skipped_rank() {
        // 2^-100: its square, 2^-200, rounds to -0.0 in f32.
        let tiny = f32::from_bits(0x0d80_0000);
        let xa = [tiny, 0.0];
        let b = [-tiny, 1.0];
        let mut dense: f32 = 0.0;
        for (&x, &w) in xa.iter().zip(&b) {
            dense = x.mul_add(w, dense);
        }
        let skipped: f32 = xa[0].mul_add(b[0], 0.0);
        assert_eq!(0, dense.to_bits());
        assert_eq!(0x8000_0000, skipped.to_bits());
        let y: f32 = -0.0;
        assert_eq!(0, (y + dense).to_bits());
        assert_eq!(0x8000_0000, (y + skipped).to_bits());
    }
}
