//! Cost-derived DSpark depth: verify the `k` drafts maximizing
//! `E(k) - lambda verify[k]`; clock-free, so ranks agree.
//!
//! Port of the host half of `zig/src/families/deepseek_v41/draft/depth.zig`:
//! `expectedTokens`, `Best`, `bestK` (lines 1-60), plus the rate ring.

pub const RATE_WINDOW: usize = 16;
pub const SLOT_ROWS: usize = 16;

/// `[E(0) .. E(len)]`: tokens a round verifying `k` drafts commits on
/// average, into `out` (len + 1).
///
/// Upstream: `depth.zig:16  pub fn expectedTokens`.
pub fn expected_tokens(qs: &[f64], out: &mut [f64]) {
    let mut run = 1.0;
    let mut e = 1.0;
    if out.is_empty() {
        return;
    }
    out[0] = 1.0;
    for (i, &q) in qs.iter().enumerate() {
        if i + 1 >= out.len() {
            break;
        }
        run *= q;
        e += run;
        out[i + 1] = e;
    }
}

/// The best depth and its surplus.
///
/// Upstream: `depth.zig:28  pub const Best`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Best {
    pub k: usize,
    pub surplus: f64,
}

/// The `k` from `least` to `len(qs)` (bounded by the table) maximizing
/// `E(k) - rate verify[k]`; ties to the smaller `k`.
///
/// Upstream: `depth.zig:31  pub fn bestK`.
#[must_use]
pub fn best_k(qs: &[f64], verify: &[f64], rate: f64, least: usize) -> Best {
    let mut es = [0.0f64; SLOT_ROWS + 1];
    let n = qs.len().min(SLOT_ROWS);
    expected_tokens(&qs[..n], &mut es[..=n]);
    if verify.is_empty() {
        return Best { k: 0, surplus: f64::NEG_INFINITY };
    }
    let top = n.min(verify.len() - 1);
    let mut best = Best { k: 0, surplus: f64::NEG_INFINITY };
    let mut k = least;
    while k <= top {
        let s = es[k] - rate * verify[k];
        if s > best.surplus + 1e-12 {
            best = Best { k, surplus: s };
        }
        k += 1;
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: pins the expected-token chain and the surplus tie rule.
    #[test]
    fn expected_tokens_chain_and_best_k_tie_to_the_smaller_k() {
        let mut out = [0.0; 5];
        expected_tokens(&[0.5, 0.5, 0.5, 0.5], &mut out);
        assert_eq!(out, [1.0, 1.5, 1.75, 1.875, 1.9375]);
        // flat verify costs: equal surplus keeps the smaller k
        let verify = [0.0, 1.0, 2.0, 3.0, 4.0];
        let qs = [1.0, 1.0, 1.0, 1.0];
        let b = best_k(&qs, &verify, 1.0, 1);
        assert_eq!(b.k, 1);
        assert_eq!(best_k(&qs, &verify, 1.0, 2).k, 2);
    }
}
