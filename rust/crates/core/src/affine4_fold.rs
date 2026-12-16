//! A change folded into MLX 4-bit codes on each group's own grid, each
//! column's rounding error carried on as in GPTQ.
//!
//! Port of `zig/src/core/affine4_fold.zig` (306 lines). Upstream's `parallel`
//! spawns `std.Thread`s over index ranges; the port keeps the same range
//! decomposition with `std::thread::scope` over disjoint row chunks, so each
//! element is computed by the same expression as one serial pass. Upstream's
//! `@Vector` blocks in `dot` are kept as four f64 lanes (the reduction is a
//! tree, as LLVM lowers `@reduce(.Add)`); `axpy` and `roundRow`'s 8-lane block
//! are per-element arithmetic, so they stay one scalar loop.

use crate::affine4_host;

/// Why a fold refused: the damped second moment is not positive definite.
///
/// Upstream: `affine4_fold.zig:21  error.NotPositiveDefinite`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotPositiveDefinite,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the damped second moment is not positive definite")
    }
}

impl std::error::Error for Error {}

/// `h` [n, n] (PSD) becomes upper U, U^T U = (h + add I)^-1, via h = Z Z^T,
/// U = Z^-1 in f64 for ill-conditioned h.
///
/// Upstream: `affine4_fold.zig:10  pub fn inverseFactor`.
pub fn inverse_factor(h: &mut [f32], n: usize, add: f32) -> Result<(), Error> {
    let mut z = vec![0f64; n * n];
    for (o, x) in z.iter_mut().zip(h[..n * n].iter().copied()) {
        *o = f64::from(x);
    }
    for i in 0..n {
        z[i * n + i] += f64::from(add);
    }
    // Z, upper, column by column from the last:
    // H[i][j] = Z[i][j] Z[j][j] + sum over k > j of Z[i][k] Z[j][k]
    let mut j = n;
    while j > 0 {
        j -= 1;
        // the row jj the update reads, copied out so the chunks below are the
        // only mutable borrows
        let zjj: Vec<f64> = z[j * n + j + 1..(j + 1) * n].to_vec();
        let d = z[j * n + j] - dot(&zjj, &zjj);
        // upstream's `!(d > 0)`: NaN is not positive either
        if d.is_nan() || d <= 0.0 {
            return Err(Error::NotPositiveDefinite);
        }
        let zz = d.sqrt();
        z[j * n + j] = zz;
        let update = |chunk: &mut [f64]| {
            for row in chunk.chunks_mut(n) {
                row[j] = (row[j] - dot(&row[j + 1..], &zjj)) / zz;
            }
        };
        let k = workers(j);
        if k <= 1 {
            update(&mut z[..j * n]);
        } else {
            std::thread::scope(|scope| {
                let mut rest: &mut [f64] = &mut z[..j * n];
                let mut first = 0usize;
                for t in 0..k {
                    let end = j * (t + 1) / k;
                    let (chunk, tail) = rest.split_at_mut((end - first) * n);
                    rest = tail;
                    let update = &update;
                    scope.spawn(move || update(chunk));
                    first = end;
                }
            });
        }
    }
    for r in 0..n {
        z[r * n..r * n + r].fill(0.0);
    }
    // U = Z^-1, upper, row by row from the last: row i reads its own Z row
    // and the rows below, already U
    let mut row = vec![0f64; n];
    let mut i = n;
    while i > 0 {
        i -= 1;
        let inv = 1.0 / z[i * n + i];
        row.fill(0.0);
        row[i] = inv;
        for k in i + 1..n {
            let zik = z[i * n + k];
            if zik == 0.0 {
                continue;
            }
            let (y, x) = (&mut row[k..], &z[k * n + k..(k + 1) * n]);
            axpy(y, -zik, x);
        }
        for v in &mut row[i + 1..n] {
            *v *= inv;
        }
        z[i * n + i..(i + 1) * n].copy_from_slice(&row[i..]);
    }
    for (o, x) in h[..n * n].iter_mut().zip(z.iter().copied()) {
        *o = x as f32;
    }
    Ok(())
}

/// `delta` added to `words`, rounded onto their grid, errors carried along
/// `h` (both scratch); how many codes changed.
///
/// Upstream: `affine4_fold.zig:54  pub fn addRounded`.
#[allow(clippy::too_many_arguments)]
pub fn add_rounded(
    words: &mut [u32],
    scales: &[u16],
    biases: &[u16],
    rows: usize,
    cols: usize,
    delta: &mut [f32],
    h: &mut [f32],
    add: f32,
) -> Result<usize, Error> {
    let mut now = vec![0f32; rows * cols];
    affine4_host::dequantize(&words[..rows * cols / 8], scales, biases, &mut now);
    for (t, w) in delta[..rows * cols].iter_mut().zip(now.iter().copied()) {
        *t += w;
    }
    inverse_factor(h, cols, add)?;
    let mut fresh = vec![0u32; rows * cols / 8];
    round(delta, rows, cols, scales, biases, h, &mut fresh);
    let mut changed = 0usize;
    for (o, x) in words[..rows * cols / 8]
        .iter_mut()
        .zip(fresh.iter().copied())
    {
        let mut diff = *o ^ x;
        while diff != 0 {
            changed += usize::from(diff & 15 != 0);
            diff >>= 4;
        }
        *o = x;
    }
    Ok(changed)
}

/// New codes for `target` ([rows, cols] f32, used as scratch) on each group's
/// grid, with `u` from [`inverse_factor`].
///
/// Upstream: `affine4_fold.zig:73  pub fn round`.
pub fn round(
    target: &mut [f32],
    rows: usize,
    cols: usize,
    scales: &[u16],
    biases: &[u16],
    u: &[f32],
    words: &mut [u32],
) {
    words.fill(0);
    let groups = cols / affine4_host::GROUP;
    let k = workers(rows);
    if k <= 1 {
        for r in 0..rows {
            round_row(
                &mut target[r * cols..(r + 1) * cols],
                cols,
                &scales[r * groups..(r + 1) * groups],
                &biases[r * groups..(r + 1) * groups],
                u,
                &mut words[r * cols / 8..(r + 1) * cols / 8],
            );
        }
        return;
    }
    std::thread::scope(|scope| {
        let mut target_rest: &mut [f32] = target;
        let mut words_rest: &mut [u32] = words;
        let mut first = 0usize;
        for t in 0..k {
            let end = rows * (t + 1) / k;
            let count = end - first;
            let (t_head, t_tail) = target_rest.split_at_mut(count * cols);
            let (w_head, w_tail) = words_rest.split_at_mut(count * cols / 8);
            target_rest = t_tail;
            words_rest = w_tail;
            let s_head = &scales[first * groups..end * groups];
            let b_head = &biases[first * groups..end * groups];
            scope.spawn(move || {
                for r in 0..count {
                    round_row(
                        &mut t_head[r * cols..(r + 1) * cols],
                        cols,
                        &s_head[r * groups..(r + 1) * groups],
                        &b_head[r * groups..(r + 1) * groups],
                        u,
                        &mut w_head[r * cols / 8..(r + 1) * cols / 8],
                    );
                }
            });
            first = end;
        }
    });
}

/// One row: each column rounded in turn, its error carried into the columns
/// after it along u's row.
///
/// Upstream: `affine4_fold.zig:83  fn roundRow`.
fn round_row(
    w: &mut [f32],
    cols: usize,
    scales: &[u16],
    biases: &[u16],
    u: &[f32],
    words: &mut [u32],
) {
    for j in 0..cols {
        let s = affine4_host::f32_of(scales[j / affine4_host::GROUP]);
        let b = affine4_host::f32_of(biases[j / affine4_host::GROUP]);
        let q: u32 = if s == 0.0 {
            0
        } else {
            ((w[j] - b) / s).round().clamp(0.0, 15.0) as u32
        };
        words[j / 8] |= q << (4 * (j % 8));
        let e = (w[j] - (s * q as f32 + b)) / u[j * cols + j];
        if e == 0.0 {
            continue;
        }
        let uj = &u[j * cols..(j + 1) * cols];
        for k in j + 1..cols {
            w[k] -= e * uj[k];
        }
    }
}

/// `a . b` in four f64 lanes, then the lanes' tree and the tail.
///
/// Upstream: `affine4_fold.zig:104  fn dot`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0f64; 4];
    let mut i = 0usize;
    while i + 4 <= a.len() {
        for (lane, sum) in acc.iter_mut().enumerate() {
            *sum += a[i + lane] * b[i + lane];
        }
        i += 4;
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    while i < a.len() {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

/// `y += alpha x`.
///
/// Upstream: `affine4_fold.zig:114  fn axpy`.
fn axpy(y: &mut [f64], alpha: f64, x: &[f64]) {
    for (v, &u) in y.iter_mut().zip(x.iter()) {
        *v += alpha * u;
    }
}

/// How many threads `n` units of work take: the machine's count, at most 32,
/// and at most one thread a 16 units.
///
/// Upstream: `affine4_fold.zig:124  fn parallel`'s `k`.
fn workers(n: usize) -> usize {
    let cpus = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1);
    cpus.clamp(1, 32).min((n / 16).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A splitmix64 stand-in for `std.Random.DefaultPrng`, as the
    /// workspace's other random walks use.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }

        /// Upstream's `floatNorm(f32)`.
        fn normal(&mut self) -> f32 {
            let u1 = self.unit().max(f64::MIN_POSITIVE);
            let u2 = self.unit();
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
        }
    }

    /// Upstream: `affine4_fold.zig:138  test "the factor's square is the
    /// damped second moment's inverse"`.
    #[test]
    fn the_factors_square_is_the_damped_second_moments_inverse() {
        let n = 48;
        let mut rng = Rng(3);
        let mut x = vec![0f32; 200 * n];
        for v in x.iter_mut() {
            *v = rng.normal();
        }
        let mut h = vec![0f32; n * n];
        let second = |x: &[f32]| {
            let mut m = vec![0f32; n * n];
            for a in 0..n {
                for b in 0..n {
                    let mut s = 0f32;
                    for t in 0..200 {
                        s += x[t * n + a] * x[t * n + b];
                    }
                    m[a * n + b] = s;
                }
            }
            m
        };
        h.copy_from_slice(&second(&x));
        inverse_factor(&mut h, n, 0.0).expect("a second moment is PSD");
        let keep = second(&x);
        // H (U^T U) = I
        for a in 0..n {
            for b in 0..n {
                let mut s = 0f64;
                for m in 0..n {
                    let mut hinv = 0f64;
                    for q in 0..n {
                        hinv += f64::from(h[q * n + m]) * f64::from(h[q * n + b]);
                    }
                    s += f64::from(keep[a * n + m]) * hinv;
                }
                let want = if a == b { 1.0 } else { 0.0 };
                assert!((s - want).abs() <= 1e-3, "({a}, {b}) = {s}");
            }
        }
    }

    /// Upstream: `affine4_fold.zig:173  test "rounding with carried errors
    /// moves outputs on the inputs it saw less than rounding each weight
    /// alone"`.
    #[test]
    fn rounding_with_carried_errors_moves_outputs_less_than_rounding_each_weight_alone() {
        let rows = 8;
        let cols = 2 * affine4_host::GROUP;
        let mut rng = Rng(5);
        // a grid from random weights, then a small change on top
        let mut base = vec![0f32; rows * cols];
        for v in base.iter_mut() {
            *v = rng.normal() * 0.05;
        }
        let mut words = vec![0u32; rows * cols / 8];
        let mut scales = vec![0u16; rows * cols / affine4_host::GROUP];
        let mut biases = vec![0u16; rows * cols / affine4_host::GROUP];
        affine4_host::quantize(&base, &mut words, &mut scales, &mut biases);
        affine4_host::dequantize(&words, &scales, &biases, &mut base);
        let mut target = vec![0f32; rows * cols];
        for (t, b) in target.iter_mut().zip(base.iter().copied()) {
            *t = b + rng.normal() * 0.004;
        }
        // inputs that mostly lie in a few directions, as activations do
        let n_in = 300;
        let mut x = vec![0f32; n_in * cols];
        for t in 0..n_in {
            let c0 = rng.normal();
            let c1 = rng.normal();
            for c in 0..cols {
                let cf = c as f32;
                x[t * cols + c] =
                    c0 * (cf * 0.1).sin() + c1 * (cf * 0.05).cos() + 0.05 * rng.normal();
            }
        }
        let mut h = vec![0f32; cols * cols];
        for a in 0..cols {
            for b in 0..cols {
                let mut s = 0f32;
                for t in 0..n_in {
                    s += x[t * cols + a] * x[t * cols + b];
                }
                h[a * cols + b] = s;
            }
        }
        let mut mean = 0f32;
        for i in 0..cols {
            mean += h[i * cols + i];
        }
        inverse_factor(&mut h, cols, 0.01 * mean / cols as f32).expect("a damped moment is PSD");
        let mut scratch = target.clone();
        let mut carried = vec![0u32; rows * cols / 8];
        round(&mut scratch, rows, cols, &scales, &biases, &h, &mut carried);
        let mut alone = vec![0u32; rows * cols / 8];
        for i in 0..rows * cols {
            let s = affine4_host::f32_of(scales[i / affine4_host::GROUP]);
            let b = affine4_host::f32_of(biases[i / affine4_host::GROUP]);
            let q: u32 = ((target[i] - b) / s).round().clamp(0.0, 15.0) as u32;
            alone[i / 8] |= q << (4 * (i % 8));
        }
        let mut got = vec![0f32; rows * cols];
        let mut err = [0f64; 2];
        for (codes, e) in [&carried, &alone].into_iter().zip(err.iter_mut()) {
            affine4_host::dequantize(codes, &scales, &biases, &mut got);
            for t in 0..n_in {
                for o in 0..rows {
                    let mut s = 0f64;
                    for c in 0..cols {
                        s += f64::from(got[o * cols + c] - target[o * cols + c])
                            * f64::from(x[t * cols + c]);
                    }
                    *e += s * s;
                }
            }
        }
        assert!(err[0] < err[1], "carried {} alone {}", err[0], err[1]);
    }

    /// Upstream: `affine4_fold.zig:242  test "a rank-one change rounded into
    /// the codes comes out at its key, where rounding each weight alone
    /// loses it"`.
    #[test]
    fn a_rank_one_change_rounded_into_the_codes_comes_out_at_its_key() {
        let rows = 16;
        let cols = 4 * affine4_host::GROUP;
        let mut rng = Rng(11);
        let mut base = vec![0f32; rows * cols];
        for v in base.iter_mut() {
            *v = rng.normal() * 0.02;
        }
        let mut words = vec![0u32; rows * cols / 8];
        let mut scales = vec![0u16; rows * cols / affine4_host::GROUP];
        let mut biases = vec![0u16; rows * cols / affine4_host::GROUP];
        affine4_host::quantize(&base, &mut words, &mut scales, &mut biases);
        let before = words.clone();
        // a key, and kept inputs that share none of its own direction
        let mut key = vec![0f32; cols];
        for v in key.iter_mut() {
            *v = rng.normal().max(0.0);
        }
        let n_in = 400;
        let mut x = vec![0f32; n_in * cols];
        for v in x.iter_mut() {
            *v = rng.normal().max(0.0);
        }
        // the change: outputs b at the key, a = key / |key|^2, each weight far
        // below a grid step
        let mut out = vec![0f32; rows];
        for v in out.iter_mut() {
            *v = rng.normal() * 0.01;
        }
        let mut kk = 0f32;
        for v in key.iter().copied() {
            kk += v * v;
        }
        let mut delta = vec![0f32; rows * cols];
        for o in 0..rows {
            for i in 0..cols {
                delta[o * cols + i] = out[o] * key[i] / kk;
            }
        }
        let mut h = vec![0f32; cols * cols];
        for a in 0..cols {
            for b in 0..cols {
                let mut s = 0f32;
                for t in 0..n_in {
                    s += x[t * cols + a] * x[t * cols + b];
                }
                h[a * cols + b] = s / n_in as f32 + 1e3 * key[a] * key[b];
            }
        }
        let mut mean = 0f32;
        for i in 0..cols {
            mean += h[i * cols + i];
        }
        let changed = add_rounded(
            &mut words,
            &scales,
            &biases,
            rows,
            cols,
            &mut delta,
            &mut h,
            1e-3 * mean / cols as f32,
        )
        .expect("a damped moment is PSD");
        assert!(changed > 0);
        let mut was = vec![0f32; rows * cols];
        let mut now = vec![0f32; rows * cols];
        affine4_host::dequantize(&before, &scales, &biases, &mut was);
        affine4_host::dequantize(&words, &scales, &biases, &mut now);
        // at the key: the change the codes make against the one asked;
        // rounding alone moves no code at all here
        let mut miss = 0f64;
        let mut want = 0f64;
        for o in 0..rows {
            let mut got = 0f64;
            for i in 0..cols {
                got += f64::from(now[o * cols + i] - was[o * cols + i]) * f64::from(key[i]);
            }
            miss += (got - f64::from(out[o])) * (got - f64::from(out[o]));
            want += f64::from(out[o]) * f64::from(out[o]);
        }
        assert!(miss < 0.05 * want, "miss {miss} want {want}");
    }
}
