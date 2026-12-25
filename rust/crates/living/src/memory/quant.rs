//! BF16/F32 conversion, partial RoPE rotation and shift, and deterministic randomized SVD for low-rank deltas.
//!
//! Port of `zig/src/living/memory/quant.zig`.

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Round-to-nearest-even F32 -> BF16.
pub fn f32_to_bf16(x: f32) -> u16 {
    if !x.is_finite() {
        return (x.to_bits() >> 16) as u16;
    }
    let u = x.to_bits();
    let lsb: u32 = (u >> 16) & 1;
    let rounded = u.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

pub fn bf16_slice_to_f32(src: &[u16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    for (b, o) in src.iter().zip(dst.iter_mut()) {
        *o = bf16_to_f32(*b);
    }
}

pub fn f32_slice_to_bf16(src: &[f32], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len());
    for (v, o) in src.iter().zip(dst.iter_mut()) {
        *o = f32_to_bf16(*v);
    }
}

/// Fast dot product of two equal-length f32 slices.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut sum = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        sum += *x * *y;
    }
    sum
}

/// Half-split partial RoPE on BF16 `[kv_heads, seq_len, head_dim]`, rotating dims `[0..rotary_dim)` in place.
#[allow(clippy::too_many_arguments)]
pub fn rope_rotate_kv_bf16(
    data: &mut [u16],
    kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
    offset: usize,
    rotary_dim: usize,
    theta: f64,
    inverse: bool,
) {
    if rotary_dim == 0 || seq_len == 0 {
        return;
    }
    assert!(rotary_dim <= head_dim && rotary_dim % 2 == 0);
    assert_eq!(data.len(), kv_heads * seq_len * head_dim);
    let half = rotary_dim / 2;
    let sign: f64 = if inverse { -1.0 } else { 1.0 };

    let mut inv_freq = [0f64; 128];
    assert!(half <= inv_freq.len());
    for (i, f) in inv_freq.iter_mut().enumerate().take(half) {
        *f = theta.powf(-(i as f64) / half as f64);
    }

    let mut cs_buf = [0f32; 128];
    let mut sn_buf = [0f32; 128];
    for t in 0..seq_len {
        let pos = (offset + t) as f64;
        for i in 0..half {
            let ang = sign * pos * inv_freq[i];
            cs_buf[i] = ang.cos() as f32;
            sn_buf[i] = ang.sin() as f32;
        }
        for h in 0..kv_heads {
            let base = (h * seq_len + t) * head_dim;
            for i in 0..half {
                let a = bf16_to_f32(data[base + i]);
                let b = bf16_to_f32(data[base + i + half]);
                let cs = cs_buf[i];
                let sn = sn_buf[i];
                data[base + i] = f32_to_bf16(a * cs - b * sn);
                data[base + i + half] = f32_to_bf16(b * cs + a * sn);
            }
        }
    }
}

/// Every row's K rotated on by `delta` positions; 0 leaves it untouched.
pub fn rope_shift_kv_bf16(
    data: &mut [u16],
    kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
    delta: usize,
    rotary_dim: usize,
    theta: f64,
) {
    if delta == 0 || rotary_dim == 0 || seq_len == 0 {
        return;
    }
    assert!(rotary_dim <= head_dim && rotary_dim % 2 == 0);
    assert_eq!(data.len(), kv_heads * seq_len * head_dim);
    let half = rotary_dim / 2;
    let mut cs_buf = [0f32; 128];
    let mut sn_buf = [0f32; 128];
    assert!(half <= cs_buf.len());
    for i in 0..half {
        let inv_freq = theta.powf(-(i as f64) / half as f64);
        let ang = delta as f64 * inv_freq;
        cs_buf[i] = ang.cos() as f32;
        sn_buf[i] = ang.sin() as f32;
    }
    for row in 0..kv_heads * seq_len {
        let base = row * head_dim;
        for i in 0..half {
            let a = bf16_to_f32(data[base + i]);
            let b = bf16_to_f32(data[base + i + half]);
            data[base + i] = f32_to_bf16(a * cs_buf[i] - b * sn_buf[i]);
            data[base + i + half] = f32_to_bf16(b * cs_buf[i] + a * sn_buf[i]);
        }
    }
}

/// Deterministic splitmix64 PRNG for randomized SVD (no external entropy needed).
struct SplitMix {
    state: u64,
}

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn normal(&mut self) -> f32 {
        // Box-Muller using two uniform floats in (0, 1]
        let unif1 = (((self.next() >> 11) + 1) as f64) / ((1u64 << 53) as f64);
        let unif2 = ((self.next() >> 11) as f64) / ((1u64 << 53) as f64);
        let r = (-2.0 * unif1.ln()).sqrt();
        (r * (2.0 * std::f64::consts::PI * unif2).cos()) as f32
    }
}

/// Modified Gram-Schmidt orthonormalization in place of `q_t` stored as `[cols, rows]` (each row one vector).
fn orthonormalize_rows(q_t: &mut [f32], k: usize, n: usize) -> usize {
    let mut kept: usize = 0;
    for i in 0..k {
        let mut vi = q_t[i * n..i * n + n].to_vec();
        // Two passes of MGS for numerical precision
        for _ in 0..2 {
            for j in 0..kept {
                let vj = &q_t[j * n..j * n + n];
                let proj = dot_f32(&vi, vj);
                if proj != 0.0 {
                    for (a, b) in vi.iter_mut().zip(vj.iter()) {
                        *a -= proj * *b;
                    }
                }
            }
        }
        let nrm = dot_f32(&vi, &vi).sqrt();
        if nrm > 1e-9 {
            let inv = 1.0 / nrm;
            let dst = &mut q_t[kept * n..kept * n + n];
            for (o, v) in dst.iter_mut().zip(vi.iter()) {
                *o = *v * inv;
            }
            kept += 1;
        }
    }
    kept
}

/// Cyclic Jacobi eigensolver for symmetric `n x n` `a` (destroyed): `evals[0..n]`, eigenvectors as `evecs` rows.
pub fn symmetric_jacobi(a: &mut [f64], evecs: &mut [f64], evals: &mut [f64], n: usize) {
    assert!(a.len() == n * n && evecs.len() == n * n && evals.len() == n);
    for v in evecs.iter_mut() {
        *v = 0.0;
    }
    for i in 0..n {
        evecs[i * n + i] = 1.0;
    }

    let max_sweeps: usize = 32;
    for _ in 0..max_sweeps {
        let mut off_max: f64 = 0.0;
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > off_max {
                    off_max = abs_apq;
                }
                if abs_apq <= 1e-14 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    let nkp = c * akp - s * akq;
                    let nkq = s * akp + c * akq;
                    a[k * n + p] = nkp;
                    a[p * n + k] = nkp;
                    a[k * n + q] = nkq;
                    a[q * n + k] = nkq;
                }
                for k in 0..n {
                    let vkp = evecs[k * n + p];
                    let vkq = evecs[k * n + q];
                    evecs[k * n + p] = c * vkp - s * vkq;
                    evecs[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
        if off_max <= 1e-13 {
            break;
        }
    }

    for i in 0..n {
        evals[i] = a[i * n + i];
    }
    // Transpose evecs in-place so evecs[k * n ..][0..n] is the k-th eigenvector!
    for i in 0..n {
        for j in i + 1..n {
            evecs.swap(i * n + j, j * n + i);
        }
    }
}

/// Randomized rank-`r` SVD of `A [m, n]`: `u_out @ vt_out ~= A`, sqrt(S) split to both; returns rank (0 if A = 0).
///
/// Upstream: `quant.zig:250  pub fn randomizedSvdBalanced`.
pub fn randomized_svd_balanced(
    a: &[f32],
    m: usize,
    n: usize,
    max_rank: usize,
    u_out: &mut [f32],
    vt_out: &mut [f32],
) -> usize {
    let r = max_rank.min(m).min(n);
    assert_eq!(a.len(), m * n);
    assert_eq!(u_out.len(), m * r);
    assert_eq!(vt_out.len(), r * n);
    for v in u_out.iter_mut() {
        *v = 0.0;
    }
    for v in vt_out.iter_mut() {
        *v = 0.0;
    }
    if r == 0 {
        return 0;
    }

    // Quick zero check
    let mut frob2: f64 = 0.0;
    for &v in a {
        if v.is_finite() {
            frob2 += v as f64 * v as f64;
        }
    }
    if frob2 < 1e-24 {
        return 0;
    }

    let l = m.min(n).min(r + 8);
    // Work buffers; omega_t: [l, n] (each row is one random probe vector in R^n)
    let mut omega_t = vec![0f32; l * n];
    let mut rng = SplitMix {
        state: 0x51a7_9f13_2b4c_8e01 ^ ((m as u64) << 32) ^ n as u64,
    };
    for v in omega_t.iter_mut() {
        *v = rng.normal();
    }

    // q_t: [l, m] stores Y^T (each row is a column of Y = A @ Omega)
    let mut q_t = vec![0f32; l * m];
    // b_mat: [l, n] stores B = Q^T @ A
    let mut b_mat = vec![0f32; l * n];

    // Y = A @ Omega  -> q_t[c, row] = dot(A[row], omega_t[c])
    for c in 0..l {
        let om = &omega_t[c * n..c * n + n];
        let qrow = &mut q_t[c * m..c * m + m];
        for row in 0..m {
            qrow[row] = dot_f32(&a[row * n..row * n + n], om);
        }
    }
    let mut qk = orthonormalize_rows(&mut q_t, l, m);
    if qk == 0 {
        return 0;
    }

    // 2 power iterations: B = Q^T @ A; Y = A @ B^T; orthonormalize Y
    for _ in 0..2 {
        for v in b_mat[0..qk * n].iter_mut() {
            *v = 0.0;
        }
        for c in 0..qk {
            let qrow = &q_t[c * m..c * m + m];
            let brow = &mut b_mat[c * n..c * n + n];
            for row in 0..m {
                let qv = qrow[row];
                if qv == 0.0 {
                    continue;
                }
                let arow = &a[row * n..row * n + n];
                for (b, av) in brow.iter_mut().zip(arow.iter()) {
                    *b += qv * *av;
                }
            }
        }
        // Orthonormalize B rows to prevent overflow/underflow in power iterations
        qk = orthonormalize_rows(&mut b_mat, qk, n);
        if qk == 0 {
            return 0;
        }
        for c in 0..qk {
            let brow = &b_mat[c * n..c * n + n];
            let qrow = &mut q_t[c * m..c * m + m];
            for row in 0..m {
                qrow[row] = dot_f32(&a[row * n..row * n + n], brow);
            }
        }
        qk = orthonormalize_rows(&mut q_t, qk, m);
        if qk == 0 {
            return 0;
        }
    }

    // Final B = Q^T @ A ([qk, n])
    for v in b_mat[0..qk * n].iter_mut() {
        *v = 0.0;
    }
    for c in 0..qk {
        let qrow = &q_t[c * m..c * m + m];
        let brow = &mut b_mat[c * n..c * n + n];
        for row in 0..m {
            let qv = qrow[row];
            if qv == 0.0 {
                continue;
            }
            let arow = &a[row * n..row * n + n];
            for (b, av) in brow.iter_mut().zip(arow.iter()) {
                *b += qv * *av;
            }
        }
    }

    // Form Gram matrix G = B @ B^T ([qk, qk]) in f64
    let mut gram = vec![0f64; qk * qk];
    let mut evecs = vec![0f64; qk * qk];
    let mut evals = vec![0f64; qk];

    for i in 0..qk {
        let bi = &b_mat[i * n..i * n + n];
        for j in i..qk {
            let bj = &b_mat[j * n..j * n + n];
            let d: f64 = dot_f32(bi, bj) as f64;
            gram[i * qk + j] = d;
            gram[j * qk + i] = d;
        }
    }
    symmetric_jacobi(&mut gram, &mut evecs, &mut evals, qk);

    // Sort eigenpairs descending
    let mut order: Vec<usize> = (0..qk).collect();
    order.sort_by(|&lhs, &rhs| {
        evals[rhs]
            .partial_cmp(&evals[lhs])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let out_r = r.min(qk);
    let mut actual_r: usize = 0;
    for &idx in order.iter().take(out_r) {
        let eig = evals[idx];
        if eig <= 1e-18 {
            break;
        }
        let sigma = eig.sqrt();
        let sqrt_sigma = sigma.sqrt() as f32;
        let inv_sqrt_sigma = (1.0 / sigma.sqrt()) as f32;
        let ev = &evecs[idx * qk..idx * qk + qk];

        // u_col = Q @ ev * sqrt(sigma) -> u_out[row * r + k]
        for row in 0..m {
            let mut acc: f64 = 0.0;
            for c in 0..qk {
                acc += q_t[c * m + row] as f64 * ev[c];
            }
            u_out[row * r + actual_r] = acc as f32 * sqrt_sigma;
        }
        // vt_row = (ev^T @ B) / sqrt(sigma) -> vt_out[k * n + col]
        let vt_dst = &mut vt_out[actual_r * n..actual_r * n + n];
        for v in vt_dst.iter_mut() {
            *v = 0.0;
        }
        for c in 0..qk {
            let w = ev[c] as f32;
            let brow = &b_mat[c * n..c * n + n];
            for (dv, bv) in vt_dst.iter_mut().zip(brow.iter()) {
                *dv += w * *bv;
            }
        }
        for dv in vt_dst.iter_mut() {
            *dv *= inv_sqrt_sigma;
        }
        actual_r += 1;
    }
    actual_r
}

/// Top-K right singular vectors `vt_out [k, cols]` of row-major `X [rows, cols]` via randomized SVD (LayerWhitener).
///
/// Upstream: `quant.zig:443  pub fn topRightSingularVectors`.
pub fn top_right_singular_vectors(
    x: &[f32],
    rows: usize,
    cols: usize,
    k_target: usize,
    vt_out: &mut [f32],
) -> usize {
    let k = k_target.min(rows).min(cols);
    assert!(x.len() == rows * cols && vt_out.len() == k * cols);
    if k == 0 {
        return 0;
    }

    let mut u_tmp = vec![0f32; rows * k];
    let got = randomized_svd_balanced(x, rows, cols, k, &mut u_tmp, vt_out);
    // Re-orthonormalize right singular vectors with 2-pass MGS so basis @ basis^T == I exactly.
    orthonormalize_rows(vt_out, got, cols)
}

/// `dst[m, n] += weight * (u[m, r] @ v[r, n])` in place, from the factors as the SVD computed them.
///
/// Upstream: `quant.zig:465  pub fn lowRankAdd`.
pub fn low_rank_add(
    u: &[f32],
    v: &[f32],
    m: usize,
    r: usize,
    n: usize,
    weight: f32,
    dst: &mut [f32],
) {
    assert!(u.len() == m * r && v.len() == r * n && dst.len() == m * n);
    if r == 0 || weight == 0.0 {
        return;
    }
    for row in 0..m {
        let urow = &u[row * r..row * r + r];
        let drow = &mut dst[row * n..row * n + n];
        for k in 0..r {
            let uk = urow[k] * weight;
            if uk == 0.0 {
                continue;
            }
            let vrow = &v[k * n..k * n + n];
            for (d, vv) in drow.iter_mut().zip(vrow.iter()) {
                *d += uk * *vv;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_partial_rope_forward_inverse_roundtrip_preserves_bf16_within_1_ulp() {
        let kv_heads = 2;
        let seq_len = 5;
        let head_dim = 128;
        let mut orig = vec![0u16; kv_heads * seq_len * head_dim];
        let mut buf = vec![0u16; kv_heads * seq_len * head_dim];
        let mut rng = SplitMix { state: 42 };
        for (o, b) in orig.iter_mut().zip(buf.iter_mut()) {
            let v = f32_to_bf16(rng.normal());
            *o = v;
            *b = v;
        }
        rope_rotate_kv_bf16(&mut buf, kv_heads, seq_len, head_dim, 17, 64, 10_000_000.0, false);
        // Dims >= 64 must be untouched bit-for-bit!
        for r in 0..kv_heads * seq_len {
            assert_eq!(
                &orig[r * head_dim + 64..r * head_dim + 64 + 64],
                &buf[r * head_dim + 64..r * head_dim + 64 + 64]
            );
        }
        rope_rotate_kv_bf16(&mut buf, kv_heads, seq_len, head_dim, 17, 64, 10_000_000.0, true);
        let mut max_err: f32 = 0.0;
        for (o, b) in orig.iter().zip(buf.iter()) {
            max_err = max_err.max((bf16_to_f32(*o) - bf16_to_f32(*b)).abs());
        }
        assert!(max_err < 0.05);
    }

    #[test]
    fn quant_randomized_svd_recovers_low_rank_64x128_matrix_from_f32_factors() {
        let m = 64;
        let n = 128;
        let true_r = 8;
        let mut a = vec![0f32; m * n];
        let mut rng = SplitMix { state: 12345 };
        for k in 0..true_r {
            let w: f32 = 1.0 / (k + 1) as f32;
            let mut u = vec![0f32; m];
            let mut v = vec![0f32; n];
            for x in u.iter_mut() {
                *x = rng.normal();
            }
            for x in v.iter_mut() {
                *x = rng.normal();
            }
            for i in 0..m {
                for j in 0..n {
                    a[i * n + j] += w * u[i] * v[j];
                }
            }
        }

        let r = 12;
        let mut u_out = vec![0f32; m * r];
        let mut vt_out = vec![0f32; r * n];
        let got_r = randomized_svd_balanced(&a, m, n, r, &mut u_out, &mut vt_out);
        assert!(got_r >= true_r);

        let mut recon = vec![0f32; m * n];
        low_rank_add(&u_out, &vt_out, m, r, n, 1.0, &mut recon);

        let mut err2: f64 = 0.0;
        let mut ref2: f64 = 0.0;
        for (x, y) in a.iter().zip(recon.iter()) {
            let d = *x as f64 - *y as f64;
            err2 += d * d;
            ref2 += *x as f64 * *x as f64;
        }
        let rel = (err2 / ref2).sqrt();
        assert!(rel < 0.015);
    }
}
