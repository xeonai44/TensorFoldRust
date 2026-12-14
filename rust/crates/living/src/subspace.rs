//! Small dense linear algebra for a lesson's directions: orthonormal rows,
//! and where one set of rows outweighs another.
//!
//! Port of `zig/src/living/subspace.zig` (216 lines). The 8-lane vector
//! accumulation is written lane by lane so the summation order is the same.

use std::fmt;

/// Why the linear algebra refused.
///
/// Upstream: `subspace.zig`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubspaceError {
    /// A matrix handed to the Cholesky factor is not positive definite.
    NotPositiveDefinite,
}

impl fmt::Display for SubspaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("not positive definite")
    }
}

impl std::error::Error for SubspaceError {}

/// The dot product, summed in eight lanes then in order (as Zig's vector
/// reduce does).
///
/// Upstream: `subspace.zig:6  pub fn dot`.
pub fn dot(x: &[f32], y: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut acc = [0f32; 8];
    let mut i = 0;
    while i + 8 <= x.len() {
        for (lane, a) in acc.iter_mut().enumerate() {
            *a += x[i + lane] * y[i + lane];
        }
        i += 8;
    }
    let mut s: f32 = 0.0;
    for a in acc {
        s += a;
    }
    while i < x.len() {
        s += x[i] * y[i];
        i += 1;
    }
    s
}

/// y += c x.
///
/// Upstream: `subspace.zig:16  pub fn axpy`.
pub fn axpy(y: &mut [f32], c: f32, x: &[f32]) {
    let mut i = 0;
    while i + 8 <= y.len() {
        for lane in 0..8 {
            y[i + lane] += c * x[i + lane];
        }
        i += 8;
    }
    while i < y.len() {
        y[i] += c * x[i];
        i += 1;
    }
}

/// Rows of `m` made orthonormal in place, each against those before it
/// twice over; a row that vanishes becomes zero.
///
/// Upstream: `subspace.zig:24  pub fn orthonormal`.
pub fn orthonormal(m: &mut [f32], rows: usize, len: usize) {
    for j in 0..rows {
        let (head, tail) = m.split_at_mut(j * len);
        let row = &mut tail[..len];
        let size = dot(row, row).sqrt();
        for _ in 0..2 {
            for i in 0..j {
                let prev = &head[i * len..][..len];
                let d = dot(row, prev);
                axpy(row, -d, prev);
            }
        }
        let left = dot(row, row).sqrt();
        if left.partial_cmp(&(1e-4 * size)) != Some(std::cmp::Ordering::Greater) {
            row.fill(0.0);
            continue;
        }
        for v in row.iter_mut() {
            *v /= left;
        }
    }
}

/// Each row of `m` (rows x len) with its parts along the orthonormal rows of
/// `basis` taken out, twice over.
///
/// Upstream: `subspace.zig:42  pub fn remove`.
pub fn remove(m: &mut [f32], rows: usize, basis: &[f32], count: usize, len: usize) {
    for q in 0..rows {
        let row = &mut m[q * len..][..len];
        for _ in 0..2 {
            for u in 0..count {
                let dir = &basis[u * len..][..len];
                let d = dot(row, dir);
                axpy(row, -d, dir);
            }
        }
    }
}

/// The k orthonormal directions (rows of `out`) where `more` (n x n)
/// outweighs `less`: more v = mu (less + lambda) v.
///
/// Upstream: `subspace.zig:53  pub fn outweigh`.
///
/// # Errors
/// A `less` that is not positive definite.
pub fn outweigh(
    more: &[f64],
    less: &[f64],
    n: usize,
    k: usize,
    out: &mut [f32],
) -> Result<(), SubspaceError> {
    let mut l = less.to_vec();
    let mut trace: f64 = 0.0;
    for i in 0..n {
        trace += l[i * n + i];
    }
    let lambda = 1e-3 * trace / n as f64 + 1e-12;
    for i in 0..n {
        l[i * n + i] += lambda;
    }
    cholesky(&mut l, n)?;
    let mut s = vec![0.0; n * n];
    let mut t = more.to_vec();
    for col in 0..n {
        lower(&l, n, &mut t, col);
    }
    for i in 0..n {
        for j in 0..n {
            s[i * n + j] = t[j * n + i];
        }
    }
    for col in 0..n {
        lower(&l, n, &mut s, col);
    }
    let mut vecs = vec![0.0; n * n];
    jacobi(&mut s, n, &mut vecs);
    let vals: Vec<f64> = (0..n).map(|i| s[i * n + i]).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| vals[*b].partial_cmp(&vals[*a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut w = vec![0.0; n];
    for q in 0..k {
        for (i, x) in w.iter_mut().enumerate() {
            *x = vecs[i * n + order[q]];
        }
        upper(&l, n, &mut w);
        for (o, x) in out[q * n..][..n].iter_mut().zip(&w) {
            *o = *x as f32;
        }
    }
    orthonormal(out, k, n);
    Ok(())
}

/// x = a^-1 b for a symmetric positive definite a (n x n, overwritten by its
/// Cholesky factor).
///
/// Upstream: `subspace.zig:96  pub fn solve`.
///
/// # Errors
/// An `a` that is not positive definite.
pub fn solve(a: &mut [f64], n: usize, b: &mut [f64]) -> Result<(), SubspaceError> {
    cholesky(a, n)?;
    solve_factored(a, n, b);
    Ok(())
}

/// x = a^-1 b given a's Cholesky factor (as [`factor`] leaves it).
///
/// Upstream: `subspace.zig:102  pub fn solveFactored`.
pub fn solve_factored(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let mut v = b[i];
        for k in 0..i {
            v -= l[i * n + k] * b[k];
        }
        b[i] = v / l[i * n + i];
    }
    upper(l, n, b);
}

/// a = L L^T in place, for [`solve_factored`].
///
/// Upstream: `subspace.zig:112  pub fn factor`.
///
/// # Errors
/// An `a` that is not positive definite.
pub fn factor(a: &mut [f64], n: usize) -> Result<(), SubspaceError> {
    cholesky(a, n)
}

/// a = L L^T in place (L in the lower triangle, the upper zeroed); a must be
/// symmetric positive definite.
fn cholesky(a: &mut [f64], n: usize) -> Result<(), SubspaceError> {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if d.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(SubspaceError::NotPositiveDefinite);
        }
        let root = d.sqrt();
        a[j * n + j] = root;
        for i in j + 1..n {
            let mut v = a[i * n + j];
            for k in 0..j {
                v -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = v / root;
        }
        for k in j + 1..n {
            a[j * n + k] = 0.0;
        }
    }
    Ok(())
}

/// Column `col` of m (n x n) replaced by L^-1 times it.
fn lower(l: &[f64], n: usize, m: &mut [f64], col: usize) {
    for i in 0..n {
        let mut v = m[i * n + col];
        for k in 0..i {
            v -= l[i * n + k] * m[k * n + col];
        }
        m[i * n + col] = v / l[i * n + i];
    }
}

/// w replaced by L^-T w.
fn upper(l: &[f64], n: usize, w: &mut [f64]) {
    let mut i = n;
    while i > 0 {
        i -= 1;
        let mut v = w[i];
        for k in i + 1..n {
            v -= l[k * n + i] * w[k];
        }
        w[i] = v / l[i * n + i];
    }
}

/// A symmetric a (n x n) brought to its eigenvalues on the diagonal by Jacobi
/// rotations; vecs' columns are the eigenvectors.
fn jacobi(a: &mut [f64], n: usize, vecs: &mut [f64]) {
    vecs.fill(0.0);
    for i in 0..n {
        vecs[i * n + i] = 1.0;
    }
    for _ in 0..60 {
        let mut off: f64 = 0.0;
        let mut all: f64 = 0.0;
        for i in 0..n {
            for j in 0..n {
                all += a[i * n + j] * a[i * n + j];
                if i != j {
                    off += a[i * n + j] * a[i * n + j];
                }
            }
        }
        if off <= 1e-24 * all {
            return;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let sign = if theta > 0.0 {
                    1.0
                } else if theta < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let t = sign / (theta.abs() + (theta * theta + 1.0).sqrt())
                    + if theta == 0.0 { 1.0 } else { 0.0 };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = vecs[k * n + p];
                    let vkq = vecs[k * n + q];
                    vecs[k * n + p] = c * vkp - s * vkq;
                    vecs[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic stand-in for Zig's seeded PRNG: the walk only needs
    /// varied inputs.
    struct Lcg(u64);

    impl Lcg {
        fn float(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        }
    }

    /// Upstream: `subspace.zig:194  test "orthonormal rows, and the direction
    /// one set of rows outweighs another along"`.
    #[test]
    fn orthonormal_rows_and_the_outweighing_direction() {
        let len = 64;
        let mut rng = Lcg(7);
        let mut avoid = vec![0f32; 3 * len];
        let mut seek = vec![0f32; 2 * len];
        for v in avoid.iter_mut() {
            *v = rng.float();
        }
        for v in seek.iter_mut() {
            *v = rng.float();
        }
        orthonormal(&mut avoid, 3, len);
        remove(&mut seek, 2, &avoid, 3, len);
        orthonormal(&mut seek, 2, len);
        for q in 0..2 {
            let row = &seek[q * len..][..len];
            assert!((dot(row, row) - 1.0).abs() < 1e-4);
            for u in 0..3 {
                assert!(dot(row, &avoid[u * len..][..len]).abs() < 1e-4);
            }
        }
        // more is large on axes 0 and 1, less on axis 1: the best single direction is axis 0
        let more = [4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0];
        let less = [1.0, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 1.0];
        let mut out = [0f32; 3];
        outweigh(&more, &less, 3, 1, &mut out).expect("a direction");
        assert!((out[0].abs() - 1.0).abs() < 1e-4);
        assert!(out[1].abs() < 1e-4);
    }
}
