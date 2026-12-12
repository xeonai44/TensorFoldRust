//! idol_birefnet.metal's br_erf on the host, the same fp32 steps: its error
//! against float64's erf.
//!
//! Port of `zig/src/families/idol/birefnet_erf.zig` (72 lines).

/// The Maclaurin series' terms past x for |x| < 1: 2 / sqrt(pi) - 1, then
/// 2 / sqrt(pi) (-1)^n / (n! (2n + 1)).
pub const SERIES: [f32; 11] = [
    0.12837917,
    -0.37612638,
    0.11283792,
    -0.026866172,
    0.005223978,
    -0.0008548327,
    0.000120553326,
    -1.492565e-05,
    1.6462114e-06,
    -1.6365844e-07,
    1.4807193e-08,
];

/// R(1 / x) ~ erfc(x) exp(x^2) on 1 <= x < 4: a degree-10 least-squares fit
/// (relative error 2.3e-9 in float64).
pub const TAIL: [f32; 11] = [
    3.0888463e-05,
    0.5636186,
    0.0039144526,
    -0.2898161,
    -0.054044567,
    0.8660649,
    -1.4744029,
    1.374662,
    -0.77917403,
    0.25306103,
    -0.036330737,
];

fn horner(c: &[f32], z: f32) -> f32 {
    let mut p = c[c.len() - 1];
    let mut i = c.len() - 1;
    while i > 0 {
        i -= 1;
        p = p.mul_add(z, c[i]);
    }
    p
}

/// The kernel's fp32 erf approximation.
///
/// Upstream: `birefnet_erf.zig:43  pub fn erf`.
pub fn erf(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let ax = x.abs();
    if ax < 1.0 {
        return x.mul_add(horner(&SERIES, x * x), x);
    }
    if ax >= 4.0 {
        return 1.0f32.copysign(x);
    }
    let hi = ax * ax;
    let lo = ax.mul_add(ax, -hi);
    let e = (-hi).exp() * (1.0 - lo);
    (1.0 - e * horner(&TAIL, 1.0 / ax)).copysign(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" {
        // the platform's float64 erf, the test's reference
        #[link_name = "erf"]
        fn libm_erf(x: f64) -> f64;
    }

    /// The next f32 toward +inf (std's `next_up` is past the workspace MSRV).
    fn next_up(x: f32) -> f32 {
        if x.is_nan() || x == f32::INFINITY {
            x
        } else if x == 0.0 {
            f32::from_bits(1)
        } else if x > 0.0 {
            f32::from_bits(x.to_bits() + 1)
        } else {
            f32::from_bits(x.to_bits() - 1)
        }
    }

    /// Mirrors birefnet_erf.zig:56: br_erf's steps stay within 1.6 ulp of
    /// float64's erf, odd, and saturate.
    #[test]
    fn the_steps_stay_within_ulp_and_are_odd() {
        // every 97th positive fp32 from 1e-30 to 6 (the whole range gives 1.516
        // ulp at 1.0072)
        let mut worst: f64 = 0.0;
        let mut b = 1e-30f32.to_bits();
        while b <= 6.0f32.to_bits() {
            let x = f32::from_bits(b);
            // SAFETY: the platform's erf is a pure math function over one f64.
            let w = unsafe { libm_erf(f64::from(x)) };
            let wf = w as f32;
            let ulp = f64::from(next_up(wf)) - f64::from(wf);
            worst = worst.max((f64::from(erf(x)) - w).abs() / ulp);
            assert_eq!(-erf(x), erf(-x));
            b += 97;
        }
        assert!(worst < 1.6, "worst {worst}");
        assert_eq!(erf(f32::INFINITY), 1.0);
        assert_eq!(erf(f32::NEG_INFINITY), -1.0);
        assert!(erf(f32::NAN).is_nan());
    }
}
