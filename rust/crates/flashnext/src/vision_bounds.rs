//! Conditional absolute allowances from normalization, FP32 phases and BF16
//! endpoint rounding.
//!
//! Port of `zig/src/families/flashnext/vision_bounds.zig` (137 lines): the
//! `normalized`/`pooled`/`pooledAt` error bounds with the intrinsic accuracy
//! policy, unnormalized-precision constants and BF16 endpoint rounding. The
//! module carries no upstream tests; the tests below are port-added property
//! and edge walks.

use crate::vision_contract::{axis, TABLE_WORDS};
use crate::window_config;

const U: f64 = f64::from_bits(0x3e70_0000_0000_0000); // 2^-24
const FLOOR: f64 = f64::from_bits(0x3810_0000_0000_0000); // 2^-126

/// Intrinsic accuracy assumptions awaiting the compiler's numerical table; no
/// device guarantee follows.
/// Upstream: `vision_bounds.zig:7  pub const policy`.
pub mod policy {
    use super::U;
    pub const RSQRT_RELATIVE: f64 = 4.0 * U;
    pub const EXP2_RELATIVE: f64 = 8.0 * U;
    pub const TRIG_ABSOLUTE: f64 = 8.0 * U;
}

/// The bound errors `vision_bounds.zig` returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidVisionBoundInput,
    UnsupportedVisionBoundFixture,
    InexactPoolBoundFixture,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidVisionBoundInput => f.write_str("InvalidVisionBoundInput"),
            Error::UnsupportedVisionBoundFixture => f.write_str("UnsupportedVisionBoundFixture"),
            Error::InexactPoolBoundFixture => f.write_str("InexactPoolBoundFixture"),
        }
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy)]
struct Value {
    reference: f64,
    err: f64,
}

fn gamma(n: f64) -> f64 {
    n * U / (1.0 - n * U)
}

fn guard(x: f64) -> f64 {
    64.0 * (1.0 / 9_007_199_254_740_992.0) * x.abs() + FLOOR
}

fn bf(v: f64) -> f64 {
    let x = v as f32;
    let bits = x.to_bits();
    let h = (bits
        .wrapping_add(0x7fff)
        .wrapping_add((bits >> 16) & 1)
        >> 16) as u16;
    f64::from(f32::from_bits(u32::from(h) << 16))
}

fn input(h: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(h) << 16))
}

fn finite(x: f64) -> Result<(), Error> {
    if !x.is_finite() {
        return Err(Error::InvalidVisionBoundInput);
    }
    Ok(())
}

fn normalize(
    p: &[u16],
    weights: &[f32],
    eps: f32,
    out: &mut [Value],
) -> Result<(), Error> {
    let mut total = 0.0f64;
    for &h in p {
        let x = input(h);
        finite(x)?;
        if x.abs() > 1.0 || (x * 32.0).trunc() != x * 32.0 {
            return Err(Error::UnsupportedVisionBoundFixture);
        }
        total += x * x;
    }
    if eps.is_nan() || eps < f32::MIN_POSITIVE {
        return Err(Error::InvalidVisionBoundInput);
    }
    let width = p.len() as f64;
    let q = total / width + f64::from(eps);
    let delta = U * q.abs() + guard(q);
    if q.is_nan() || q <= delta {
        return Err(Error::InvalidVisionBoundInput);
    }
    let inv = 1.0 / q.sqrt();
    let low = (1.0 / (q + delta).sqrt()) * (1.0 - policy::RSQRT_RELATIVE);
    let high = (1.0 / (q - delta).sqrt()) * (1.0 + policy::RSQRT_RELATIVE);
    for ((&h, &w), v) in p.iter().zip(weights).zip(out) {
        let w = f64::from(w);
        finite(w)?;
        if w.abs() < 0.5 || w.abs() > 2.0 {
            return Err(Error::UnsupportedVisionBoundFixture);
        }
        let x = input(h) * w;
        let a = x * low;
        let b = x * high;
        let lo = a.min(b);
        let hi = a.max(b);
        let le = gamma(2.0) * lo.abs() + guard(lo);
        let he = gamma(2.0) * hi.abs() + guard(hi);
        v.reference = bf(input(h) * inv * w);
        v.err = (bf(lo - le) - v.reference)
            .abs()
            .max((bf(hi + he) - v.reference).abs());
        finite(v.reference)?;
        finite(v.err)?;
    }
    Ok(())
}

struct Coefficients {
    co: f64,
    si: f64,
    ec: f64,
    es: f64,
}

fn coefficients(i: usize, position: i32, rotary: &[f32]) -> Result<Coefficients, Error> {
    if position < 0 || position as usize >= window_config::MAXIMUM {
        return Err(Error::InvalidVisionBoundInput);
    }
    let scaled = rotary[1] != 0.0;
    let exponent = -(i as f64 / 32.0) * f64::from(rotary[0]);
    let exponent32 = exponent as f32;
    let freq = if scaled {
        f64::from(rotary[3 + i])
    } else {
        exponent.exp2()
    };
    let at32 = if scaled {
        freq
    } else {
        f64::from(exponent32).exp2()
    };
    let fe = if scaled {
        0.0
    } else {
        policy::EXP2_RELATIVE * at32 + guard(at32)
    };
    if freq.is_nan() || freq <= 0.0 || at32.is_nan() || at32 <= fe {
        return Err(Error::InvalidVisionBoundInput);
    }
    let p = f64::from(position);
    let angle = p * freq;
    let lo = (p * (at32 - fe)) as f32;
    let hi = (p * (at32 + fe)) as f32;
    let phase = (f64::from(lo) - angle)
        .abs()
        .max((f64::from(hi) - angle).abs())
        + guard(angle);
    let scale = if scaled {
        f64::from(rotary[2])
    } else {
        1.0
    };
    if !(0.5..=2.0).contains(&scale) {
        return Err(Error::InvalidVisionBoundInput);
    }
    finite(scale)?;
    let co = angle.cos();
    let si = angle.sin();
    let cos_phase = phase.min(2.0).min(si.abs() * phase + phase * phase / 2.0);
    let sin_phase = phase.min(2.0).min(co.abs() * phase + phase * phase / 2.0);
    let ce = scale * (cos_phase + policy::TRIG_ABSOLUTE);
    let se = scale * (sin_phase + policy::TRIG_ABSOLUTE);
    Ok(Coefficients {
        co: co * scale,
        si: si * scale,
        ec: ce + U * ((co * scale).abs() + ce) + guard(ce),
        es: se + U * ((si * scale).abs() + se) + guard(se),
    })
}

/// The absolute error against the already BF16-rounded FP64 reference, with no
/// fitted multiplier.
/// Upstream: `vision_bounds.zig:84  pub fn normalized`.
///
/// # Errors
/// [`Error::InvalidVisionBoundInput`] or
/// [`Error::UnsupportedVisionBoundFixture`] for inputs outside the fixtures.
#[allow(clippy::too_many_arguments)]
pub fn normalized(
    p: &[u16],
    pos: [i32; 3],
    weights: &[f32],
    eps: f32,
    rotary: &[f32],
    allow: &mut [f64],
) -> Result<(), Error> {
    if (p.len() != 128 && p.len() != 256)
        || p.len() != weights.len()
        || p.len() != allow.len()
        || rotary.len() != TABLE_WORDS
    {
        return Err(Error::InvalidVisionBoundInput);
    }
    let mut values = [Value {
        reference: 0.0,
        err: 0.0,
    }; 256];
    normalize(p, weights, eps, &mut values[..p.len()])?;
    for (d, limit) in allow.iter_mut().enumerate() {
        let a = values[d];
        if d >= 64 {
            *limit = a.err;
            continue;
        }
        let b = values[if d < 32 { d + 32 } else { d - 32 }];
        let cs = coefficients(d % 32, pos[axis(d % 32)], rotary)?;
        let ca = cs.co.abs();
        let sa = cs.si.abs();
        let magnitude = (a.reference.abs() + a.err) * (ca + cs.ec)
            + (b.reference.abs() + b.err) * (sa + cs.es);
        let before = ca * a.err
            + sa * b.err
            + (a.reference.abs() + a.err) * cs.ec
            + (b.reference.abs() + b.err) * cs.es
            + gamma(2.0) * magnitude
            + guard(magnitude);
        let raw = if d < 32 {
            a.reference * cs.co - b.reference * cs.si
        } else {
            b.reference * cs.si + a.reference * cs.co
        };
        *limit = before
            + (1.0 / 256.0) * (raw.abs() + before)
            + (raw - bf(raw)).abs()
            + guard(raw);
        finite(*limit)?;
    }
    Ok(())
}

/// Pool fixtures are an exact FP32 four-row mean; reject inputs that would need
/// an additional pooling interval.
/// Upstream: `vision_bounds.zig:113  pub fn pooled`.
///
/// # Errors
/// As [`normalized`], or [`Error::InexactPoolBoundFixture`].
pub fn pooled(
    raw: &[u16],
    position: i32,
    weights: &[f32],
    eps: f32,
    rotary: &[f32],
    allow: &mut [f64],
) -> Result<(), Error> {
    pooled_at(raw, [position; 3], weights, eps, rotary, allow)
}

/// pooled at a block's three positions (fz_idx_pool_pos: its first row's t, h
/// and w).
/// Upstream: `vision_bounds.zig:118  pub fn pooledAt`.
///
/// # Errors
/// As [`normalized`], or [`Error::InexactPoolBoundFixture`].
pub fn pooled_at(
    raw: &[u16],
    pos: [i32; 3],
    weights: &[f32],
    eps: f32,
    rotary: &[f32],
    allow: &mut [f64],
) -> Result<(), Error> {
    if raw.len() != 4 * 128 {
        return Err(Error::InvalidVisionBoundInput);
    }
    let mut mean = [0u16; 128];
    for (d, slot) in mean.iter_mut().enumerate() {
        let mut total = input(raw[d]);
        for k in 1..4 {
            let exact = total + input(raw[k * 128 + d]);
            if f64::from(exact as f32) != exact {
                return Err(Error::InexactPoolBoundFixture);
            }
            total = exact;
        }
        let m = (total * 0.25) as f32;
        if f64::from(m) != total * 0.25 {
            return Err(Error::InexactPoolBoundFixture);
        }
        let bits = (bf(f64::from(m)) as f32).to_bits();
        *slot = (bits >> 16) as u16;
    }
    normalized(&mean, pos, weights, eps, rotary, allow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision_contract;

    const ONE: u16 = 0x3f80; // bf16 1.0

    fn rotary() -> [f32; TABLE_WORDS] {
        vision_contract::table(3.0, 0.0)
    }

    /// Port-added: valid normalization fixtures produce finite, non-negative
    /// absolute allowances for both 128- and 256-wide rows, and the scaled
    /// rotary policy path stays finite too.
    #[test]
    fn port_added_normalized_bounds_are_finite_for_valid_fixtures() {
        assert_eq!(U, 2f64.powi(-24));
        assert_eq!(FLOOR, 2f64.powi(-126));
        assert_eq!(policy::RSQRT_RELATIVE, 4.0 * U);
        assert_eq!(policy::EXP2_RELATIVE, 8.0 * U);
        assert_eq!(policy::TRIG_ABSOLUTE, 8.0 * U);
        assert_eq!(gamma(2.0), 2.0 * U / (1.0 - 2.0 * U));
        assert_eq!(guard(0.0), FLOOR);
        assert_eq!(bf(1.0), 1.0);
        assert_eq!(input(ONE), 1.0);
        for width in [128usize, 256] {
            let p = vec![ONE; width];
            let w = vec![1.0f32; width];
            let mut allow = vec![0.0f64; width];
            let rotary = rotary();
            normalized(&p, [0, 0, 0], &w, 1e-5, &rotary, &mut allow).unwrap();
            assert!(allow.iter().all(|v| v.is_finite() && *v >= 0.0));
            assert!(allow[..64].iter().all(|v| *v > 0.0));
            // the doubled width changes the mean normalization, not finiteness
            let mut shrunk = vec![0.0f64; width];
            normalized(&p, [3, 5, 7], &w, 1e-5, &rotary, &mut shrunk).unwrap();
            assert!(shrunk.iter().all(|v| v.is_finite()));
        }
        // scaled YaRN table takes the stored-frequency branch
        let scaled = vision_contract::table(3.0, 4.0);
        assert_ne!(scaled[1], 0.0);
        let p = vec![ONE; 128];
        let w = vec![1.0f32; 128];
        let mut allow = vec![0.0f64; 128];
        normalized(&p, [0, 1, 2], &w, 1e-5, &scaled, &mut allow).unwrap();
        assert!(allow.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    /// Port-added: non-finite and out-of-fixture inputs fail with the upstream
    /// error names instead of producing non-finite bounds.
    #[test]
    fn port_added_non_finite_and_bad_fixtures_are_refused() {
        let rotary = rotary();
        let w = vec![1.0f32; 128];
        let mut allow = vec![0.0f64; 128];
        // NaN and infinity in the BF16 input
        for bad in [0x7fc0u16, 0x7f80, 0xff80] {
            let mut p = vec![ONE; 128];
            p[0] = bad;
            assert_eq!(
                Err(Error::InvalidVisionBoundInput),
                normalized(&p, [0, 0, 0], &w, 1e-5, &rotary, &mut allow)
            );
        }
        // non-finite weight
        let p = vec![ONE; 128];
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut w = vec![1.0f32; 128];
            w[3] = bad;
            assert_eq!(
                Err(Error::InvalidVisionBoundInput),
                normalized(&p, [0, 0, 0], &w, 1e-5, &rotary, &mut allow)
            );
        }
        // unsupported magnitudes / grids
        let mut big = vec![ONE; 128];
        big[0] = 0x4000; // 2.0 > 1
        assert_eq!(
            Err(Error::UnsupportedVisionBoundFixture),
            normalized(&big, [0, 0, 0], &w, 1e-5, &rotary, &mut allow)
        );
        let mut not_grid = vec![ONE; 128];
        not_grid[0] = 0x3f00; // 0.5, 0.5*32 = 16 is on grid; 0x3e80 = 0.25 also on grid
        not_grid[0] = 0x3f01; // just off the 1/32 grid
        assert_eq!(
            Err(Error::UnsupportedVisionBoundFixture),
            normalized(&not_grid, [0, 0, 0], &w, 1e-5, &rotary, &mut allow)
        );
        let mut bad_w = w.clone();
        bad_w[0] = 0.25;
        assert_eq!(
            Err(Error::UnsupportedVisionBoundFixture),
            normalized(&p, [0, 0, 0], &bad_w, 1e-5, &rotary, &mut allow)
        );
        // eps floor, shape and position checks
        assert_eq!(
            Err(Error::InvalidVisionBoundInput),
            normalized(&p, [0, 0, 0], &w, 0.0, &rotary, &mut allow)
        );
        assert_eq!(
            Err(Error::InvalidVisionBoundInput),
            normalized(&p[..127], [0, 0, 0], &w[..127], 1e-5, &rotary, &mut allow[..127])
        );
        let mut short = vec![0.0f64; 127];
        assert_eq!(
            Err(Error::InvalidVisionBoundInput),
            normalized(&p, [0, 0, 0], &w, 1e-5, &rotary, &mut short)
        );
        assert_eq!(
            Err(Error::InvalidVisionBoundInput),
            normalized(&p, [-1, 0, 0], &w, 1e-5, &rotary, &mut allow)
        );
        assert_eq!(
            Err(Error::InvalidVisionBoundInput),
            normalized(&p, [0, 0, 0], &w, 1e-5, &rotary[..34], &mut allow)
        );
        // a non-finite rotary base is rejected (its exponent2 is NaN)
        let mut bad_rotary = rotary;
        bad_rotary[0] = f32::NAN;
        assert_eq!(
            Err(Error::InvalidVisionBoundInput),
            normalized(&p, [0, 0, 0], &w, 1e-5, &bad_rotary, &mut allow)
        );
        // a non-finite scaled table scale is rejected too
        let mut nan_scale = vision_contract::table(3.0, 4.0);
        nan_scale[2] = f32::NAN;
        assert_eq!(
            Err(Error::InvalidVisionBoundInput),
            normalized(&p, [0, 0, 0], &w, 1e-5, &nan_scale, &mut allow)
        );
        let mut zero_rotary = rotary;
        zero_rotary[0] = 0.0;
        let mut zero_allow = vec![0.0f64; 128];
        // base 1.0 has freq 1.0 at every i: still valid
        normalized(&p, [0, 0, 0], &w, 1e-5, &zero_rotary, &mut zero_allow).unwrap();
        // scaled flag with a bad stored scale fails
        let mut bad_scaled = vision_contract::table(3.0, 4.0);
        bad_scaled[2] = 4.0;
        assert_eq!(
            Err(Error::InvalidVisionBoundInput),
            normalized(&p, [0, 0, 0], &w, 1e-5, &bad_scaled, &mut allow)
        );
    }

    /// Port-added: pooled accepts an exact four-row BF16 mean, handles the
    /// three pooled positions, rejects wrong lengths and inexact sums.
    #[test]
    fn port_added_pooled_edges_and_inexact_fixtures() {
        let rotary = rotary();
        let w = vec![1.0f32; 128];
        let raw = vec![ONE; 4 * 128];
        let mut allow = vec![0.0f64; 128];
        pooled(&raw, 0, &w, 1e-5, &rotary, &mut allow).unwrap();
        assert!(allow.iter().all(|v| v.is_finite() && *v >= 0.0));
        let mut allow_at = vec![0.0f64; 128];
        pooled_at(&raw, [0, 2, 4], &w, 1e-5, &rotary, &mut allow_at).unwrap();
        assert!(allow_at.iter().all(|v| v.is_finite() && *v >= 0.0));
        // wrong raw length
        assert_eq!(
            Err(Error::InvalidVisionBoundInput),
            pooled(&raw[..4 * 128 - 1], 0, &w, 1e-5, &rotary, &mut allow)
        );
        // an exact mean is computed before normalization; 1 + 2^-30 stays
        // exact in FP64 but not in FP32, so the fixture is refused as inexact
        let mut inexact = vec![ONE; 4 * 128];
        inexact[0] = 0x3080; // bf16 2^-30
        assert_eq!(
            Err(Error::InexactPoolBoundFixture),
            pooled(&inexact, 0, &w, 1e-5, &rotary, &mut allow)
        );
        // NaN pool input is inexact before normalization
        let mut nan = vec![ONE; 4 * 128];
        nan[5] = 0x7fc0;
        assert_eq!(
            Err(Error::InexactPoolBoundFixture),
            pooled(&nan, 0, &w, 1e-5, &rotary, &mut allow)
        );
        // exact pool of tiny values: total = 4 * 2^-133, mean = 2^-133, exact
        let tiny = vec![0x0001u16; 4 * 128];
        let mut tiny_allow = vec![0.0f64; 128];
        // q = 2^-266 + eps is dominated by eps; eps at the f32 floor keeps
        // q > delta and q - delta positive
        let result = pooled(&tiny, 0, &w, 1e-5, &rotary, &mut tiny_allow);
        assert_eq!(Err(Error::UnsupportedVisionBoundFixture), result);
        // positions past the window are invalid
        assert_eq!(
            Err(Error::InvalidVisionBoundInput),
            pooled(
                &raw,
                window_config::MAXIMUM as i32,
                &w,
                1e-5,
                &rotary,
                &mut allow
            )
        );
    }
}
