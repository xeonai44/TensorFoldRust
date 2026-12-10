//! Directional-check diagnostics. Richardson is reported separately from the
//! acceptance test.
//!
//! Port of `zig/src/cli/qwen35_slope.zig` (90 lines).

/// A least-squares slope's running sums.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fit {
    pub numerator: f64,
    pub denominator: f64,
}

impl Fit {
    pub fn add(&mut self, x: f64, loss: f64) {
        self.numerator += x * loss;
        self.denominator += x * x;
    }

    pub fn slope(&self) -> f64 {
        self.numerator / self.denominator
    }
}

/// Richardson's extrapolation of two step slopes (the cubic term removed).
pub fn richardson(fine: f64, coarse: f64) -> f64 {
    (4.0 * fine - coarse) / 3.0
}

/// The perturbation's reported and accepted scales.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Residual {
    pub norm: f64,
    pub largest: f64,
    pub trimmed_rms: f64,
    pub width: usize,
}

impl Residual {
    pub fn norm_step(&self, fraction: f64) -> f64 {
        fraction * self.norm
    }

    pub fn step(&self, fraction: f64) -> f64 {
        fraction * self.trimmed_rms * (self.width as f64).sqrt()
    }
}

/// Why a residual is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadResidual;

impl std::fmt::Display for BadResidual {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadResidual")
    }
}

impl std::error::Error for BadResidual {}

/// Remove the largest `ceil(width/100)` magnitudes for the reported and
/// accepted trimmed perturbation scale (qwen35_slope.zig:37 residual).
///
/// # Errors
/// Fewer than two values, a short scratch, a non-finite value or a zero RMS.
pub fn residual(values: &[u16], scratch: &mut [f64]) -> Result<Residual, BadResidual> {
    if values.len() < 2 || scratch.len() < values.len() {
        return Err(BadResidual);
    }
    let mut sum = 0.0;
    for (bits, out) in values.iter().zip(scratch.iter_mut()) {
        // the bf16 bit pattern is the high half of an f32
        let v = f64::from(f32::from_bits(u32::from(*bits) << 16));
        if !v.is_finite() {
            return Err(BadResidual);
        }
        *out = v.abs();
        sum += v * v;
    }
    let width = values.len();
    let magnitudes = &mut scratch[..width];
    magnitudes.sort_by(|a, b| a.partial_cmp(b).expect("the values are finite"));
    let kept = width - width.div_ceil(100);
    let mut trimmed = 0.0;
    for v in &magnitudes[..kept] {
        trimmed += v * v;
    }
    let rms = (trimmed / kept as f64).sqrt();
    if rms <= 0.0 || !rms.is_finite() {
        return Err(BadResidual);
    }
    Ok(Residual {
        norm: sum.sqrt(),
        largest: magnitudes[width - 1],
        trimmed_rms: rms,
        width,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }

    /// Upstream's first walk: a cubic bias is 25 h squared and Richardson
    /// removes it (qwen35_slope.zig:60).
    #[test]
    fn the_cubic_bias_is_25_h_squared_and_richardson_removes_it() {
        let a = 1.75;
        let c = -0.3;
        let mut slopes = [0f64; 2];
        for (h, s) in [0.125f64, 0.25].into_iter().zip(slopes.iter_mut()) {
            let mut fit = Fit::default();
            for m in 1..7 {
                for sign in [-1.0f64, 1.0] {
                    let x = sign * m as f64 * h;
                    fit.add(x, 9.0 + a * x + c * x * x * x);
                }
            }
            *s = fit.slope();
            // sum(m^4)/sum(m^2) = 2275/91 = 25 for m=1..6
            close(a + 25.0 * c * h * h, *s);
        }
        close(a, richardson(slopes[0], slopes[1]));
    }

    /// Upstream's second walk: a sink changes the reported norm but not the
    /// trimmed step, and a non-finite or all-zero row refuses
    /// (qwen35_slope.zig:79).
    #[test]
    fn a_sink_changes_the_norm_but_not_the_trimmed_step() {
        let mut row = [0x3f80u16; 200];
        let mut scratch = [0f64; 200];
        let plain = residual(&row, &mut scratch).unwrap();
        row[0] = 0x4780;
        row[1] = 0xc600;
        let sink = residual(&row, &mut scratch).unwrap();
        assert_eq!(plain.step(0.002), sink.step(0.002));
        assert!(sink.norm > 1000.0 * plain.norm);
        assert!(sink.norm_step(0.002) > 1000.0 * plain.norm_step(0.002));
        close(0.002 * sink.norm, sink.norm_step(0.002));
        assert_eq!(sink.largest, 65536.0);
        // a NaN refuses, and an all-zero row has no RMS
        row[10] = 0x7fc0;
        assert_eq!(residual(&row, &mut scratch), Err(BadResidual));
        row.fill(0);
        assert_eq!(residual(&row, &mut scratch), Err(BadResidual));
    }
}
