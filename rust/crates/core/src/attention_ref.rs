//! Attention of one query head in float64, the reference for every
//! backend's attention kernels.
//!
//! Port of `zig/src/core/attention_ref.zig` (38 lines).

/// softmax(scale q . k_j) v over `keys`; tol 2^-7 of sum p_j |v_j| / sum p_j
/// (bf16 weights) + a bf16 half-ulp (upstream attention_ref.zig:5 head).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn head(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    keys: &[usize],
    d: usize,
    scale: f64,
    out: &mut [f64],
    tol: &mut [f64],
) {
    let mut m: f64 = f64::NEG_INFINITY;
    for j in keys {
        let mut s: f64 = 0.0;
        for e in 0..d {
            s += q[e] * k[j * d + e];
        }
        m = m.max(s * scale);
    }
    let mut l: f64 = 0.0;
    out.fill(0.0);
    tol.fill(0.0);
    for j in keys {
        let mut s: f64 = 0.0;
        for e in 0..d {
            s += q[e] * k[j * d + e];
        }
        let p = (s * scale - m).exp();
        l += p;
        for e in 0..d {
            out[e] += p * v[j * d + e];
            tol[e] += p * (v[j * d + e]).abs();
        }
    }
    for (o, t) in out.iter_mut().zip(tol.iter_mut()) {
        *o /= l;
        *t = *t / l * 2f64.powi(-7) + o.abs() * 2f64.powi(-8) + 1e-6;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_key_returns_its_value_equal_scores_average() {
        // upstream attention_ref.zig:31's test
        let mut out = [0f64; 2];
        let mut tol = [0f64; 2];
        head(&[1.0, 0.0], &[1.0, 0.0, 1.0, 0.0], &[2.0, 4.0, 6.0, 8.0], &[1], 2, 1.0, &mut out, &mut tol);
        assert_eq!(out, [6.0, 8.0]);
        head(&[0.0, 0.0], &[1.0, 0.0, 1.0, 0.0], &[2.0, 4.0, 6.0, 8.0], &[0, 1], 2, 1.0, &mut out, &mut tol);
        assert_eq!(out, [4.0, 6.0]);
    }
}
