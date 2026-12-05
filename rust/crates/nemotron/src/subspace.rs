//! Small dense linear algebra for a lesson's directions: orthonormal
//! rows, and where one set of rows outweighs another.
//!
//! Port of `zig/src/families/nemotron/subspace.zig` (206 lines). The
//! vector forms' per-lane arithmetic is kept (a `dot`'s 8-lane
//! accumulation, the ordered reduce); the parity bar here is the
//! upstream tests' own 1e-4 tolerances.

/// The loader's one failure (upstream's `error.NotPositiveDefinite`).
#[derive(Debug)]
pub enum SubspaceError {
    NotPositiveDefinite,
}

/// (upstream subspace.zig:6 dot — 8 lanes accumulated separately, then
/// the ordered reduce, then the tail)
pub fn dot(x: &[f32], y: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let mut i = 0;
    while i + 8 <= x.len() {
        for l in 0..8 {
            acc[l] += x[i + l] * y[i + l];
        }
        i += 8;
    }
    let mut s = acc[0];
    for &x in acc[1..].iter() {
        s += x;
    }
    while i < x.len() {
        s += x[i] * y[i];
        i += 1;
    }
    s
}

/// y += c x (upstream subspace.zig:16 axpy).
pub fn axpy(y: &mut [f32], c: f32, x: &[f32]) {
    for (yv, xv) in y.iter_mut().zip(x.iter()) {
        *yv += c * *xv;
    }
}

/// Rows of `m` made orthonormal in place, each against those before it
/// twice over; a row that vanishes becomes zero (upstream
/// subspace.zig:24 orthonormal).
pub fn orthonormal(m: &mut [f32], rows: usize, len: usize) {
    for j in 0..rows {
        let (before, cur) = m.split_at_mut(j * len);
        let row = &mut cur[..len];
        let size = dot(row, row).sqrt();
        for _ in 0..2 {
            for i in 0..j {
                let prev = &before[i * len..(i + 1) * len];
                let d = dot(row, prev);
                axpy(row, -d, prev);
            }
        }
        let left = dot(row, row).sqrt();
        // upstream's exact form: a NaN `left` takes the zeroing branch
        // (the negated comparison catches the incomparable case)
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(left > 1e-4 * size) {
            row.fill(0.0);
            continue;
        }
        for v in row.iter_mut() {
            *v /= left;
        }
    }
}

/// Each row of `m` (rows x len) with its parts along the orthonormal
/// rows of `basis` taken out, twice over (upstream subspace.zig:42
/// remove).
pub fn remove(m: &mut [f32], rows: usize, basis: &[f32], count: usize, len: usize) {
    for q in 0..rows {
        let row = &mut m[q * len..(q + 1) * len];
        for _ in 0..2 {
            for u in 0..count {
                let dir = &basis[u * len..(u + 1) * len];
                let d = dot(row, dir);
                axpy(row, -d, dir);
            }
        }
    }
}

/// The k orthonormal directions (rows of out) where `more` (n x n)
/// outweighs `less`: more v = mu (less + lambda) v (upstream
/// subspace.zig:53 outweigh — the port allocates through Vec).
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
    let mut s = vec![0.0f64; n * n];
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
    let mut vecs = vec![0.0f64; n * n];
    jacobi(&mut s, n, &mut vecs);
    let vals: Vec<f64> = (0..n).map(|i| s[i * n + i]).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[b].total_cmp(&vals[a]));
    let mut w = vec![0.0f64; n];
    for q in 0..k {
        for (i, x) in w.iter_mut().enumerate() {
            *x = vecs[i * n + order[q]];
        }
        upper(&l, n, &mut w);
        for (o, &x) in out[q * n..(q + 1) * n].iter_mut().zip(w.iter()) {
            *o = x as f32;
        }
    }
    orthonormal(out, k, n);
    Ok(())
}

/// x = a^-1 b for a symmetric positive definite a (n x n, overwritten
/// by its Cholesky factor) (upstream subspace.zig:96 solve).
pub fn solve(a: &mut [f64], n: usize, b: &mut [f64]) -> Result<(), SubspaceError> {
    cholesky(a, n)?;
    for i in 0..n {
        let mut v = b[i];
        for kk in 0..i {
            v -= a[i * n + kk] * b[kk];
        }
        b[i] = v / a[i * n + i];
    }
    upper(a, n, b);
    Ok(())
}

/// a = L L^T in place (L in the lower triangle, the upper zeroed); a
/// must be symmetric positive definite (upstream subspace.zig:107
/// cholesky).
fn cholesky(a: &mut [f64], n: usize) -> Result<(), SubspaceError> {
    for j in 0..n {
        let mut d = a[j * n + j];
        for kk in 0..j {
            d -= a[j * n + kk] * a[j * n + kk];
        }
        // upstream's exact form: a NaN `d` is not positive definite
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(d > 0.0) {
            return Err(SubspaceError::NotPositiveDefinite);
        }
        let root = d.sqrt();
        a[j * n + j] = root;
        for i in j + 1..n {
            let mut v = a[i * n + j];
            for kk in 0..j {
                v -= a[i * n + kk] * a[j * n + kk];
            }
            a[i * n + j] = v / root;
        }
        for kk in j + 1..n {
            a[j * n + kk] = 0.0;
        }
    }
    Ok(())
}

/// Column `col` of m (n x n) replaced by L^-1 times it (upstream
/// subspace.zig:124 lower).
fn lower(l: &[f64], n: usize, m: &mut [f64], col: usize) {
    for i in 0..n {
        let mut v = m[i * n + col];
        for kk in 0..i {
            v -= l[i * n + kk] * m[kk * n + col];
        }
        m[i * n + col] = v / l[i * n + i];
    }
}

/// w replaced by L^-T w (upstream subspace.zig:133 upper).
fn upper(l: &[f64], n: usize, w: &mut [f64]) {
    let mut i = n;
    while i > 0 {
        i -= 1;
        let mut v = w[i];
        for kk in i + 1..n {
            v -= l[kk * n + i] * w[kk];
        }
        w[i] = v / l[i * n + i];
    }
}

/// A symmetric a (n x n) brought to its eigenvalues on the diagonal by
/// Jacobi rotations; vecs' columns: eigenvectors (upstream
/// subspace.zig:144 jacobi).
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
                // upstream's std.math.sign is 0 at zero (Rust's signum is
                // 1), and the added 1 shows up exactly there
                let sgn = if theta == 0.0 { 0.0 } else { theta.signum() };
                let t = sgn / (theta.abs() + (theta * theta + 1.0).sqrt())
                    + if theta == 0.0 { 1.0 } else { 0.0 };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for kk in 0..n {
                    let akp = a[kk * n + p];
                    let akq = a[kk * n + q];
                    a[kk * n + p] = c * akp - s * akq;
                    a[kk * n + q] = s * akp + c * akq;
                }
                for kk in 0..n {
                    let apk = a[p * n + kk];
                    let aqk = a[q * n + kk];
                    a[p * n + kk] = c * apk - s * aqk;
                    a[q * n + kk] = s * apk + c * aqk;
                }
                for kk in 0..n {
                    let vkp = vecs[kk * n + p];
                    let vkq = vecs[kk * n + q];
                    vecs[kk * n + p] = c * vkp - s * vkq;
                    vecs[kk * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{dot, orthonormal, outweigh, remove};

    /// The port's deterministic fill for the tests' rows — upstream
    /// seeds `std.Random.DefaultPrng`; the exact stream is not a fixture
    /// (the checks hold for every fill).
    struct Rnd(u64);

    impl Rnd {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn float(&mut self) -> f32 {
            ((self.next() >> 40) as f32) / (1u64 << 24) as f32
        }
    }

    /// Orthonormal rows, and the direction one set of rows outweighs
    /// another along (upstream subspace.zig:184 — mirrored).
    #[test]
    fn orthonormal_rows_and_the_outweighing_direction() {
        const LEN: usize = 64;
        let len = LEN;
        let mut avoid = [0.0f32; 3 * LEN];
        let mut seek = [0.0f32; 2 * LEN];
        let mut prng = Rnd(7);
        for v in avoid.iter_mut() {
            *v = prng.float() - 0.5;
        }
        for v in seek.iter_mut() {
            *v = prng.float() - 0.5;
        }
        orthonormal(&mut avoid, 3, len);
        remove(&mut seek, 2, &avoid, 3, len);
        orthonormal(&mut seek, 2, len);
        for q in 0..2 {
            let row = &seek[q * len..(q + 1) * len];
            assert!((dot(row, row) - 1.0).abs() < 1e-4);
            for u in 0..3 {
                let dir = &avoid[u * len..(u + 1) * len];
                assert!(dot(row, dir).abs() < 1e-4);
            }
        }
        // more is large on axis 0 and 1, less is large on axis 1: the
        // best single direction is axis 0
        let more = [4.0f64, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0];
        let less = [1.0f64, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 1.0];
        let mut out = [0.0f32; 3];
        outweigh(&more, &less, 3, 1, &mut out).expect("the 3x3 outweighs");
        assert!((out[0].abs() - 1.0).abs() < 1e-4);
        assert!(out[1].abs() < 1e-4);
    }
}
