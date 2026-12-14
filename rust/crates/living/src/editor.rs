//! A fact written at its subject: rank-one changes to a few shared-expert
//! down projections, other keys' outputs kept.
//!
//! Partial port of `zig/src/living/editor.zig` (433 lines): the preconditioned
//! solves the editor's rank-one change uses. The `Editor` state machine and
//! its trainer/host seams follow with them.

use crate::subspace;

/// The kept keys' mean second moment against a fact's own key, when a change
/// is solved.
///
/// Upstream: `editor.zig:16  const hold`.
const HOLD: f32 = 1e2;

/// An earlier fact's key against one kept row: it must keep its output
/// exactly.
///
/// Upstream: `editor.zig:17  const history_weight`.
const HISTORY_WEIGHT: f32 = 1e3;

/// h = hold X^T X / rows + history_weight H^T H; returns the fold's diagonal
/// add: a hundredth of the kept part's mean.
///
/// Upstream: `editor.zig:306  fn secondMoment`. The column workers are run in
/// order; each column's sum is over the rows in order either way.
pub fn second_moment(x: &[f32], hist: &[f32], w: usize, h: &mut [f32]) -> f32 {
    let rows = x.len() / w;
    let scale = HOLD / rows.max(1) as f32;
    h[..w * w].fill(0.0);
    for r in 0..rows {
        let v = &x[r * w..][..w];
        for i in 0..w {
            let f = scale * v[i];
            if f != 0.0 {
                subspace::axpy(&mut h[i * w..][..w], f, v);
            }
        }
    }
    let mut mean: f32 = 0.0;
    for i in 0..w {
        mean += h[i * w + i];
    }
    let hist_rows = hist.len() / w;
    for r in 0..hist_rows {
        let v = &hist[r * w..][..w];
        for i in 0..w {
            let f = HISTORY_WEIGHT * v[i];
            if f != 0.0 {
                subspace::axpy(&mut h[i * w..][..w], f, v);
            }
        }
    }
    if mean == 0.0 {
        // nothing kept: the facts' keys set it after all
        for i in 0..w {
            mean += h[i * w + i];
        }
    }
    1e-2 * mean / w as f32 + 1e-12
}

/// u = C^-1 k, C = hold X^T X / rows + history_weight H^T H + mu I (X kept
/// keys, H facts'), by preconditioned CG.
///
/// Upstream: `editor.zig:336  fn solve`.
pub fn solve(x: &[f32], h: &[f32], w: usize, k: &[f32], u: &mut [f32]) {
    let rows = x.len() / w;
    let hist = h.len() / w;
    let mut diag = vec![0f32; w];
    let mut r = vec![0f32; w];
    let mut z = vec![0f32; w];
    let mut p = vec![0f32; w];
    let mut ap = vec![0f32; w];
    let scale = HOLD / rows.max(1) as f32;
    for i in 0..rows {
        for (dg, v) in diag.iter_mut().zip(&x[i * w..][..w]) {
            *dg += scale * v * v;
        }
    }
    for i in 0..hist {
        for (dg, v) in diag.iter_mut().zip(&h[i * w..][..w]) {
            *dg += HISTORY_WEIGHT * v * v;
        }
    }
    let mut mean: f32 = 0.0;
    for dg in &diag {
        mean += dg;
    }
    let mu = 1e-2 * mean / w as f32 + 1e-12;
    for dg in diag.iter_mut() {
        *dg += mu;
    }
    u.fill(0.0);
    r.copy_from_slice(k);
    for i in 0..w {
        z[i] = r[i] / diag[i];
    }
    p.copy_from_slice(&z);
    let mut rz = subspace::dot(&r, &z);
    let stop = 1e-4 * subspace::dot(k, k).sqrt();
    for _ in 0..400 {
        apply(x, scale, h, w, mu, &p, &mut ap);
        let pap = subspace::dot(&p, &ap);
        if pap.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            break;
        }
        let alpha = rz / pap;
        if !alpha.is_finite() {
            break;
        }
        subspace::axpy(u, alpha, &p);
        subspace::axpy(&mut r, -alpha, &ap);
        if subspace::dot(&r, &r).sqrt() < stop {
            break;
        }
        for i in 0..w {
            z[i] = r[i] / diag[i];
        }
        let rz2 = subspace::dot(&r, &z);
        for i in 0..w {
            p[i] = z[i] + rz2 / rz * p[i];
        }
        rz = rz2;
    }
    for v in u.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
}

/// ap = C p, with C as [`solve`] holds it.
///
/// Upstream: `editor.zig:384  fn apply`. The worker parts are summed in
/// worker order.
pub fn apply(x: &[f32], scale: f32, h: &[f32], w: usize, mu: f32, p: &[f32], ap: &mut [f32]) {
    let n = x.len() / w;
    let hn = h.len() / w;
    let mut total = vec![0f32; w];
    for i in 0..n + hn {
        let (v, coef) = if i < n {
            (&x[i * w..][..w], scale)
        } else {
            (&h[(i - n) * w..][..w], HISTORY_WEIGHT)
        };
        let cf = coef * subspace::dot(v, p);
        subspace::axpy(&mut total, cf, v);
    }
    for i in 0..w {
        ap[i] = mu * p[i] + total[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic stand-in for Zig's seeded PRNG.
    struct Rng(u64);

    impl Rng {
        fn float(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / (1u64 << 24) as f32
        }
    }

    /// Upstream: `editor.zig:409  test "the solve inverts the kept rows' held
    /// second moment, earlier facts' keys among them"`.
    #[test]
    fn the_solve_inverts_the_held_second_moment() {
        let w = 16;
        let mut rng = Rng(3);
        let mut x = vec![0f32; 40 * w];
        let mut h = vec![0f32; 3 * w];
        for v in x.iter_mut() {
            *v = rng.float() - 0.5;
        }
        for v in h.iter_mut() {
            *v = rng.float() - 0.5;
        }
        let k: Vec<f32> = (0..w).map(|i| (i % 3) as f32).collect();
        let mut u = vec![0f32; w];
        solve(&x, &h, w, &k, &mut u);
        let mut diag_mean: f32 = 0.0;
        for i in 0..w {
            for r in 0..40 {
                diag_mean += HOLD / 40.0 * x[r * w + i] * x[r * w + i];
            }
            for r in 0..3 {
                diag_mean += HISTORY_WEIGHT * h[r * w + i] * h[r * w + i];
            }
        }
        let mu = 1e-2 * diag_mean / w as f32 + 1e-12;
        for i in 0..w {
            let mut s = mu * u[i];
            for r in 0..40 {
                s += HOLD / 40.0 * x[r * w + i] * subspace::dot(&x[r * w..][..w], &u);
            }
            for r in 0..3 {
                s += HISTORY_WEIGHT * h[r * w + i] * subspace::dot(&h[r * w..][..w], &u);
            }
            assert!(
                (k[i] - s).abs() <= 2e-2 * (1.0 + k[i].abs()),
                "row {i}: {} vs {s}",
                k[i]
            );
        }
    }
}
