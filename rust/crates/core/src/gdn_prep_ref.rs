//! Gated DeltaNet inputs in float64, the reference every backend's GDN
//! prep kernels are checked against.
//!
//! Port of `zig/src/core/gdn_prep_ref.zig` (45 lines).

/// A head's conv over `taps` rows (x \[taps\]\[dk\], w \[dk\]\[taps\]), then SiLU
/// into `c`; `err` is a channel's fp32 bound (upstream gdn_prep_ref.zig:5
/// conv).
pub fn conv(x: &[&[f64]], w: &[f64], taps: usize, c: &mut [f64], err: &mut [f64]) {
    for (i, (o, e)) in c.iter_mut().zip(err.iter_mut()).enumerate() {
        let mut acc: f64 = 0.0;
        let mut mag: f64 = 0.0;
        for t in 0..taps {
            acc += x[t][i] * w[i * taps + t];
            mag += (x[t][i] * w[i * taps + t]).abs();
        }
        *o = acc / (1.0 + (-acc).exp());
        // silu' is at most 1.1
        *e = 1.1 * taps as f64 * 2f64.powi(-24) * mag;
    }
}

/// q (is_q) or k from a head's c: c / sqrt(mean(c^2) + eps) * (1 / dk for
/// q, 1 / sqrt(dk) for k) (upstream gdn_prep_ref.zig:17 norm).
pub fn norm(c: &[f64], is_q: bool, eps: f64, out: &mut [f64]) -> f64 {
    let mut ss: f64 = 0.0;
    for v in c {
        ss += v * v;
    }
    let dk = c.len() as f64;
    let f = 1.0 / (ss / dk + eps).sqrt() * if is_q { 1.0 / dk } else { 1.0 / dk.sqrt() };
    for (o, v) in out.iter_mut().zip(c) {
        *o = v * f;
    }
    f
}

/// g = exp(-exp(a_log) * softplus(a + dt_bias)) (upstream gdn_prep_ref.zig:25
/// gate).
pub fn gate(a: f64, dt_bias: f64, a_log: f64) -> f64 {
    let x = a + dt_bias;
    let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
    (-a_log.exp() * sp).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv_norms_and_the_gate_against_hand_values() {
        // upstream gdn_prep_ref.zig:30's test
        let mut c = [0f64; 2];
        let mut e = [0f64; 2];
        conv(&[&[1.0, 2.0], &[3.0, 4.0]], &[1.0, 0.0, 0.0, 1.0], 2, &mut c, &mut e);
        let want0 = 1.0 / (1.0 + (-1.0f64).exp());
        assert!((c[0] - want0).abs() <= 1e-15 * want0.abs());
        let want1 = 4.0 / (1.0 + (-4.0f64).exp());
        assert!((c[1] - want1).abs() <= 1e-15 * want1.abs());
        let mut o = [0f64; 2];
        norm(&[3.0, 4.0], false, 0.0, &mut o);
        assert!((o[0] - 0.6).abs() <= 1e-15 * 0.6);
        let g = gate(25.0, 0.0, 0.5);
        assert!((g - (-0.5f64.exp() * 25.0).exp()).abs() <= 1e-15 * g.abs());
    }
}
