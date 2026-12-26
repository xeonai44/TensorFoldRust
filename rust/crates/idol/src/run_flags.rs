//! tf-idol-generate's numeric flags, checked as parsed: a value that is not
//! finite or out of range is refused.
//!
//! Port of `zig/src/families/idol/run_flags.zig` (52 lines).

use crate::{decoder_config, preprocess};

/// The most sampler steps a run takes (the SDK's default is 50).
///
/// Upstream: `run_flags.zig:7  pub const max_steps`.
pub const MAX_STEPS: usize = 1000;

/// The flag parser's refusal.
///
/// Upstream: `run_flags.zig:9  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Usage,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Usage")
    }
}

impl std::error::Error for Error {}

/// The sampler steps, 1 to [`MAX_STEPS`].
///
/// Upstream: `run_flags.zig:11  pub fn steps`.
///
/// # Errors
/// [`Error::Usage`] for a non-number, zero or too many steps.
pub fn steps(v: &str) -> Result<usize, Error> {
    let n: usize = v.parse().map_err(|_| Error::Usage)?;
    if n == 0 || n > MAX_STEPS {
        return Err(Error::Usage);
    }
    Ok(n)
}

/// Classifier-free guidance: finite (the SDK's default is 3).
///
/// Upstream: `run_flags.zig:18  pub fn guidance`.
///
/// # Errors
/// [`Error::Usage`] for a non-number or non-finite value.
pub fn guidance(v: &str) -> Result<f32, Error> {
    let g: f32 = v.parse().map_err(|_| Error::Usage)?;
    if !g.is_finite() {
        return Err(Error::Usage);
    }
    Ok(g)
}

/// Gaussians within the decoders' range (`decoder_config::anchors`).
///
/// Upstream: `run_flags.zig:25  pub fn gaussians`.
///
/// # Errors
/// [`Error::Usage`] for a non-number or one the decoders refuse.
pub fn gaussians(v: &str) -> Result<usize, Error> {
    let n: usize = v.parse().map_err(|_| Error::Usage)?;
    decoder_config::anchors(n).map_err(|_| Error::Usage)?;
    Ok(n)
}

/// The crop margin: above 0 and at most `preprocess::MAX_CROP_SIDE`, refused
/// before anything loads.
///
/// Upstream: `run_flags.zig:32  pub fn cropMargin`.
///
/// # Errors
/// [`Error::Usage`] for a non-number or an out-of-range margin.
pub fn crop_margin(v: &str) -> Result<f64, Error> {
    let m: f64 = v.parse().map_err(|_| Error::Usage)?;
    preprocess::check_margin(m).map_err(|_| Error::Usage)
}

/// The starting noise's seed, any 64-bit unsigned integer.
///
/// Upstream: `run_flags.zig:37  pub fn seed`.
///
/// # Errors
/// [`Error::Usage`] for a non-number or one past `u64::MAX`.
pub fn seed(v: &str) -> Result<u64, Error> {
    v.parse().map_err(|_| Error::Usage)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors run_flags.zig:41: numeric flags refuse values that are not
    /// finite, overflow or leave their range.
    #[test]
    fn numeric_flags_refuse_values_that_are_not_finite_overflow_or_leave_their_range() {
        for v in ["1e300", "16385", "inf", "-inf", "nan", "0", "-1", "x"] {
            assert_eq!(Err(Error::Usage), crop_margin(v));
        }
        assert_eq!(Ok(1.7), crop_margin("1.7"));
        for v in ["inf", "nan", "-inf", "1e40"] {
            assert_eq!(Err(Error::Usage), guidance(v));
        }
        assert_eq!(Ok(3.0), guidance("3"));
        for v in [
            "0",
            "1001",
            "18446744073709551615",
            "18446744073709551616",
            "-3",
        ] {
            assert_eq!(Err(Error::Usage), steps(v));
        }
        assert_eq!(Ok(50), steps("50"));
        for v in ["1", "18446744073709551615", "99999999999999999999"] {
            assert_eq!(Err(Error::Usage), gaussians(v));
        }
        assert_eq!(Ok(262144), gaussians("262144"));
        assert_eq!(Err(Error::Usage), seed("18446744073709551616"));
        assert_eq!(Ok(42), seed("42"));
    }
}
