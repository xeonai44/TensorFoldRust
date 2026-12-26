//! Signed pointwise BF16 endpoints from measured scalar extrema and the exact
//! measured normalized pair.
//!
//! Port of `zig/src/families/flashnext/rotary_interval.zig` (90 lines), with
//! the subset of `rotary_accuracy`'s `Maximum`/`Row`/`Norm` records it reads.
//! Upstream carries no test in this module; a port-added host check exercises
//! the rotation interval and pooling path.

use crate::rotary_domain::{self, Mode, Role};
use crate::rotary_fixture;

/// One pointwise BF16 interval (upstream `rotary_interval.zig:5  Interval`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    pub low: f64,
    pub high: f64,
}

/// The measured scalar extrema (upstream `rotary_accuracy.zig:29  Maximum`,
/// fields read by `rotary_interval`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Maximum {
    pub absolute: f64,
    pub ulps: f64,
}

/// A recorded normalization (upstream `rotary_accuracy.zig:57  Norm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Norm {
    pub width: usize,
    pub weight: u32,
    pub epsilon: u32,
    pub input: [u16; 256],
    pub output: [u16; 256],
}

/// A recorded row (upstream `rotary_accuracy.zig:66  Row` fields read here).
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub role: Role,
    pub mode: Mode,
    pub frequency_bits: [u32; 32],
    pub cosine: MaximumBits,
    pub sine: MaximumBits,
    pub normalization: Vec<Norm>,
}

/// Bit-exact storage for a `Maximum` inside an `Eq` row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaximumBits {
    pub absolute: f64,
    pub ulps: f64,
}

impl MaximumBits {
    #[must_use]
    pub fn get(self) -> Maximum {
        Maximum {
            absolute: self.absolute,
            ulps: self.ulps,
        }
    }
}

/// Why the interval builder refused (upstream error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntervalError {
    InvalidRotaryReceipt,
    UnrecordedRotaryFixture,
    UnrecordedRotaryTable,
    UnrecordedRotaryPosition,
}

impl std::fmt::Display for IntervalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            IntervalError::InvalidRotaryReceipt => "InvalidRotaryReceipt",
            IntervalError::UnrecordedRotaryFixture => "UnrecordedRotaryFixture",
            IntervalError::UnrecordedRotaryTable => "UnrecordedRotaryTable",
            IntervalError::UnrecordedRotaryPosition => "UnrecordedRotaryPosition",
        })
    }
}

impl std::error::Error for IntervalError {}

fn r32(x: f64) -> f32 {
    x as f32
}

fn bf(x: f32) -> f64 {
    f64::from(rotary_fixture::from(rotary_fixture::bf(x)))
}

/// Upstream `rotary_accuracy.zig:49  ulp`.
#[must_use]
pub fn ulp(value: f64) -> f64 {
    let magnitude = value.abs();
    if magnitude < f64::from_bits(0x3810_0000_0000_0000) {
        // 0x1p-126
        return f64::from_bits(0x0000_0000_0000_0001);
    }
    let bits = magnitude.to_bits();
    let exponent = (bits >> 52) & 2047;
    f64::from_bits((exponent - 23) << 52)
}


/// `nextAfter(x, +inf)` for f64 without the 1.86 `next_up` API.
fn next_up_f64(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x == f64::NEG_INFINITY {
        return -f64::MAX;
    }
    if x == 0.0 {
        return f64::from_bits(1);
    }
    let bits = x.to_bits();
    f64::from_bits(if x > 0.0 { bits + 1 } else { bits - 1 })
}

/// `nextAfter(x, -inf)` for f64.
fn next_down_f64(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return x;
    }
    if x == f64::INFINITY {
        return f64::MAX;
    }
    if x == 0.0 {
        return f64::from_bits(0x8000_0000_0000_0001);
    }
    let bits = x.to_bits();
    f64::from_bits(if x > 0.0 { bits - 1 } else { bits + 1 })
}

/// `nextAfter(x, +inf)` for f32.
fn next_up_f32(x: f32) -> f32 {
    if x.is_nan() || x == f32::INFINITY {
        return x;
    }
    if x == f32::NEG_INFINITY {
        return -f32::MAX;
    }
    if x == 0.0 {
        return f32::from_bits(1);
    }
    let bits = x.to_bits();
    f32::from_bits(if x > 0.0 { bits + 1 } else { bits - 1 })
}

/// `nextAfter(x, -inf)` for f32.
fn next_down_f32(x: f32) -> f32 {
    if x.is_nan() || x == f32::NEG_INFINITY {
        return x;
    }
    if x == f32::INFINITY {
        return f32::MAX;
    }
    if x == 0.0 {
        return f32::from_bits(0x8000_0001);
    }
    let bits = x.to_bits();
    f32::from_bits(if x > 0.0 { bits - 1 } else { bits + 1 })
}

fn radius(m: Maximum, reference: f64) -> f64 {
    next_up_f64(m.absolute.min(m.ulps * ulp(reference)))
}

fn ceil32(x: f64) -> f32 {
    let y = r32(x);
    if f64::from(y) < x {
        next_up_f32(y)
    } else {
        y
    }
}

fn floor32(x: f64) -> f32 {
    let y = r32(x);
    if f64::from(y) > x {
        next_down_f32(y)
    } else {
        y
    }
}

fn coefficients(m: Maximum, reference: f64, scale: f32) -> Result<[f32; 2], IntervalError> {
    let error_ = radius(m, reference);
    let low = ceil32(next_down_f64(reference - error_));
    let high = floor32(next_up_f64(reference + error_));
    if low > high {
        return Err(IntervalError::InvalidRotaryReceipt);
    }
    Ok([low * scale, high * scale])
}

/// Upstream: `rotary_interval.zig:30  pub fn rotation`.
#[must_use]
pub fn rotation(a: f32, b: f32, cosines: [f32; 2], sines: [f32; 2], upper: bool) -> Interval {
    let mut out = Interval {
        low: f64::INFINITY,
        high: f64::NEG_INFINITY,
    };
    let sign: f32 = if upper { 1.0 } else { -1.0 };
    for co in cosines {
        for si in sines {
            let ac = a * co;
            let bs = sign * b * si;
            for value in [
                ac + bs,
                a.mul_add(co, bs),
                (sign * b).mul_add(si, ac),
            ] {
                out.low = out.low.min(bf(value));
                out.high = out.high.max(bf(value));
            }
        }
    }
    out
}

fn norm<'a>(
    row: &'a Row,
    input: &[u16],
    weights: &[f32],
    eps: f32,
) -> Result<&'a Norm, IntervalError> {
    if input.len() != weights.len() || input.is_empty() {
        return Err(IntervalError::UnrecordedRotaryFixture);
    }
    for &w in weights {
        if w.to_bits() != weights[0].to_bits() {
            return Err(IntervalError::UnrecordedRotaryFixture);
        }
    }
    for n in &row.normalization {
        if n.width == input.len()
            && n.weight == weights[0].to_bits()
            && n.epsilon == eps.to_bits()
            && n.input[..n.width] == *input
        {
            return Ok(n);
        }
    }
    Err(IntervalError::UnrecordedRotaryFixture)
}

/// Upstream: `rotary_interval.zig:52  pub fn normalized`.
///
/// # Errors
/// [`IntervalError`] for a mismatched table, fixture or position.
pub fn normalized(
    row: &Row,
    input: &[u16],
    pos: [i32; 3],
    weights: &[f32],
    eps: f32,
    rotary: &[f32],
    intervals: &mut [Interval],
) -> Result<(), IntervalError> {
    if input.len() != intervals.len() {
        return Err(IntervalError::UnrecordedRotaryTable);
    }
    let mode = rotary_domain::mode_of(rotary)
        .map_err(|_| IntervalError::UnrecordedRotaryTable)?;
    if mode != row.mode {
        return Err(IntervalError::UnrecordedRotaryTable);
    }
    let n = norm(row, input, weights, eps)?;
    for (d, out) in intervals.iter_mut().enumerate() {
        let a = f64::from(rotary_fixture::from(n.output[d]));
        if d >= 64 {
            *out = Interval { low: a, high: a };
            continue;
        }
        let i = d % 32;
        let axis = rotary_domain::point(row.role, i as u64).axis;
        let position = pos[axis as usize];
        let stride = rotary_domain::stride(row.role) as i32;
        if position < 0
            || position as usize >= rotary_domain::MAXIMUM
            || position.rem_euclid(stride) != 0
        {
            return Err(IntervalError::UnrecordedRotaryPosition);
        }
        let frequency = f32::from_bits(row.frequency_bits[i]);
        let angle = position as f32 * frequency;
        let scale: f32 = if row.mode == Mode::Yarn { rotary[2] } else { 1.0 };
        let co = coefficients(row.cosine.get(), f64::from(angle).cos(), scale)?;
        let si = coefficients(row.sine.get(), f64::from(angle).sin(), scale)?;
        let other = if d < 32 { d + 32 } else { d - 32 };
        let b = f64::from(rotary_fixture::from(n.output[other]));
        *out = rotation(a as f32, b as f32, co, si, d >= 32);
    }
    Ok(())
}

/// Upstream: `rotary_interval.zig:76  pub fn pooled`.
///
/// # Errors
/// [`IntervalError`] from [`pooled_at`].
pub fn pooled(
    row: &Row,
    raw: &[u16],
    position: i32,
    weights: &[f32],
    eps: f32,
    rotary: &[f32],
    intervals: &mut [Interval],
) -> Result<(), IntervalError> {
    pooled_at(row, raw, [position; 3], weights, eps, rotary, intervals)
}

/// pooled at a block's three positions (`fz_idx_pool_pos`: its first row's t,
/// h and w).
///
/// Upstream: `rotary_interval.zig:81  pub fn pooledAt`.
///
/// # Errors
/// [`IntervalError`] from [`normalized`].
pub fn pooled_at(
    row: &Row,
    raw: &[u16],
    pos: [i32; 3],
    weights: &[f32],
    eps: f32,
    rotary: &[f32],
    intervals: &mut [Interval],
) -> Result<(), IntervalError> {
    if raw.len() != 512 {
        return Err(IntervalError::UnrecordedRotaryFixture);
    }
    let mut mean = [0u16; 128];
    for (d, h) in mean.iter_mut().enumerate() {
        let mut total = f64::from(rotary_fixture::from(raw[d]));
        for k in 1..4 {
            total += f64::from(rotary_fixture::from(raw[k * 128 + d]));
        }
        *h = rotary_fixture::bf((total * 0.25) as f32);
    }
    normalized(row, &mean, pos, weights, eps, rotary, intervals)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added (upstream has no test in rotary_interval.zig): a unit
    /// rotation holds its endpoints, and pooled_at averages four rows.
    #[test]
    fn rotation_intervals_hold_exact_endpoints_and_pooled_averages_four_rows() {
        let r = rotation(1.0, 0.0, [1.0, 1.0], [0.0, 0.0], true);
        assert_eq!(1.0, r.low);
        assert_eq!(1.0, r.high);
        let neg = rotation(1.0, 0.0, [1.0, 1.0], [0.0, 0.0], false);
        assert_eq!(1.0, neg.low);
        let co = coefficients(
            Maximum {
                absolute: 0.01,
                ulps: 1.0,
            },
            1.0,
            1.0,
        )
        .unwrap();
        assert!(co[0] <= 1.0 && 1.0 <= co[1]);
        assert!(ulp(1.0) > 0.0);
        // a pooled fixture of constant 2.0 averages to bf16 2.0
        let raw = [0x4000u16; 512];
        let row = Row {
            role: Role::Pooled,
            mode: Mode::Normal,
            frequency_bits: [0; 32],
            cosine: MaximumBits {
                absolute: 0.01,
                ulps: 1.0,
            },
            sine: MaximumBits {
                absolute: 0.01,
                ulps: 1.0,
            },
            normalization: Vec::new(),
        };
        let rotary = rotary_domain::table(Mode::Normal);
        let mut out = [Interval { low: 0.0, high: 0.0 }; 128];
        let err = pooled(&row, &raw, 0, &[1.0; 128], 1e-5, &rotary, &mut out).unwrap_err();
        assert_eq!(IntervalError::UnrecordedRotaryFixture, err);
        let mut mean = [0u16; 128];
        for d in 0..128 {
            let mut total = f64::from(rotary_fixture::from(raw[d]));
            for k in 1..4 {
                total += f64::from(rotary_fixture::from(raw[k * 128 + d]));
            }
            mean[d] = rotary_fixture::bf((total * 0.25) as f32);
        }
        let mut norm_row = row;
        norm_row.normalization.push(Norm {
            width: 128,
            weight: 1.0f32.to_bits(),
            epsilon: 1e-5f32.to_bits(),
            input: {
                let mut input = [0u16; 256];
                input[..128].copy_from_slice(&mean);
                input
            },
            output: [0x4000; 256],
        });
        pooled(&norm_row, &raw, 0, &[1.0; 128], 1e-5, &rotary, &mut out).unwrap();
        assert_eq!(128, out.len());
    }
}
