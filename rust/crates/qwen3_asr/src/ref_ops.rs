//! The tower reference's float64 operators: torch's Linear, LayerNorm, exact
//! GELU, attention, each row-parallel.
//!
//! Port of `zig/src/families/qwen3_asr/ref_ops.zig` (186 lines).

/// A stored bf16 value widened.
pub fn widen(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

/// x rounded to fp32, then to bf16 (nearest, ties to even), as a torch bf16 op
/// stores its result.
pub fn bf16(x: f64) -> f64 {
    let f = x as f32;
    let u = f.to_bits();
    if f.is_nan() {
        return f64::from(f);
    }
    let r = u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1);
    f64::from(f32::from_bits(r & 0xffff_0000))
}

/// Rounding points: `Exact` keeps every value in float64; `Torch` rounds where
/// a torch bf16 forward stores a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Points {
    Exact,
    Torch,
}

/// One value at `p`.
pub fn round(p: Points, x: f64) -> f64 {
    if p == Points::Torch { bf16(x) } else { x }
}

/// Every value at `p`.
pub fn round_all(p: Points, xs: &mut [f64]) {
    if p == Points::Torch {
        for x in xs {
            *x = bf16(*x);
        }
    }
}

/// A bf16 tensor's values, widened.
pub fn values(bytes: &[u8]) -> Vec<f64> {
    (0..bytes.len() / 2)
        .map(|i| {
            widen(u16::from_le_bytes(
                bytes[2 * i..][..2].try_into().expect("two"),
            ))
        })
        .collect()
}

fn threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16)
}

/// `job(lo, hi)` over [0, n) in contiguous slices, one a thread.
pub fn parallel(n: usize, job: impl Fn(usize, usize) + Sync) {
    let t = threads().min((n / 4).max(1));
    if t <= 1 {
        job(0, n);
        return;
    }
    std::thread::scope(|scope| {
        let step = n.div_ceil(t);
        let job = &job;
        for i in 0..t {
            let lo = i * step;
            let hi = n.min(lo + step);
            if lo >= hi {
                break;
            }
            scope.spawn(move || job(lo, hi));
        }
    });
}

fn linear_rows(
    out: &mut [f64],
    x: &[f64],
    w: &[f64],
    b: Option<&[f64]>,
    row0: usize,
    n: usize,
    k: usize,
) {
    for (r, orow) in out.chunks_mut(n).enumerate() {
        let xr = &x[(row0 + r) * k..][..k];
        for (o, y) in orow.iter_mut().enumerate() {
            let wr = &w[o * k..][..k];
            let mut s: f64 = match b {
                Some(b) => b[o],
                None => 0.0,
            };
            for (&a, &c) in xr.iter().zip(wr) {
                s += a * c;
            }
            *y = s;
        }
    }
}

/// `y [rows, n] = x [rows, k] . w [n, k]^T + b`.
///
/// Upstream: `ref_ops.zig:75  pub fn linear`.
pub fn linear(
    y: &mut [f64],
    x: &[f64],
    w: &[f64],
    b: Option<&[f64]>,
    rows: usize,
    n: usize,
    k: usize,
) {
    let t = threads().min((rows / 4).max(1));
    if t <= 1 {
        linear_rows(y, x, w, b, 0, n, k);
        return;
    }
    let step = rows.div_ceil(t);
    std::thread::scope(|scope| {
        for (i, out) in y.chunks_mut(step * n).enumerate() {
            scope.spawn(move || linear_rows(out, x, w, b, i * step, n, k));
        }
    });
}

/// torch's LayerNorm over rows of `width`, eps 1e-5, in place.
///
/// Upstream: `ref_ops.zig:81  pub fn layerNorm`.
pub fn layer_norm(x: &mut [f64], w: &[f64], b: &[f64], width: usize) {
    let mut r: usize = 0;
    while r < x.len() {
        let row = &mut x[r..][..width];
        let mut mean: f64 = 0.0;
        for &v in row.iter() {
            mean += v;
        }
        mean /= width as f64;
        let mut vr: f64 = 0.0;
        for &v in row.iter() {
            vr += (v - mean) * (v - mean);
        }
        vr /= width as f64;
        let inv = 1.0 / (vr + 1e-5).sqrt();
        for ((v, &g), &c) in row.iter_mut().zip(w.iter()).zip(b.iter()) {
            *v = (*v - mean) * inv * g + c;
        }
        r += width;
    }
}

/// torch's exact GELU: `x Phi(x)`.
///
/// Upstream: `ref_ops.zig:97  pub fn gelu`.
pub fn gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

/// erf by its Taylor series near 0 and its continued fraction from 2 (float64
/// to a few ulps).
///
/// Upstream: `ref_ops.zig:102  pub fn erf`.
pub fn erf(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 2.0 {
        let mut term = ax;
        let mut sum = ax;
        let mut n: f64 = 0.0;
        while n < 200.0 {
            term *= -ax * ax / (n + 1.0);
            let add = term / (2.0 * n + 3.0);
            sum += add;
            if add.abs() < 1e-17 * sum.abs() {
                break;
            }
            n += 1.0;
        }
        let r = 2.0 / std::f64::consts::PI.sqrt() * sum;
        return if x < 0.0 { -r } else { r };
    }
    // erfc(x) = exp(-x^2) / (x sqrt(pi)) / (1 + 1/(2x^2) / (1 + 2/(2x^2) / ...)),
    // Lentz's evaluation
    let mut f = ax;
    let mut n = 200.0;
    while n >= 1.0 {
        f = ax + (n / 2.0) / f;
        n -= 1.0;
    }
    let erfc = (-ax * ax).exp() / std::f64::consts::PI.sqrt() / f;
    if x < 0.0 { erfc - 1.0 } else { 1.0 - erfc }
}

#[allow(clippy::too_many_arguments)] // mirrors upstream's index facts
fn attn_rows(
    out: &mut [f64],
    qkv: &[f64],
    start: usize,
    q_lo: usize,
    len: usize,
    heads: usize,
    dim: usize,
    scale: f64,
) {
    let d = heads * dim;
    let mut p = [0f64; 2048];
    for (l, orow) in out.chunks_mut(d).enumerate() {
        let r = start + q_lo + l;
        for h in 0..heads {
            let q = &qkv[r * 3 * d + h * dim..][..dim];
            let mut top = f64::NEG_INFINITY;
            for t in 0..len {
                let k = &qkv[(start + t) * 3 * d + d + h * dim..][..dim];
                let mut s: f64 = 0.0;
                for (&a, &b) in q.iter().zip(k) {
                    s += a * b;
                }
                p[t] = s * scale;
                top = top.max(p[t]);
            }
            let mut den: f64 = 0.0;
            for v in &mut p[..len] {
                *v = (*v - top).exp();
                den += *v;
            }
            let o = &mut orow[h * dim..][..dim];
            o.fill(0.0);
            for t in 0..len {
                let v = &qkv[(start + t) * 3 * d + 2 * d + h * dim..][..dim];
                let wt = p[t] / den;
                for (a, &b) in o.iter_mut().zip(v) {
                    *a += wt * b;
                }
            }
        }
    }
}

/// The attention's refusal (upstream's `error.AttentionWindow`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionWindow;

impl std::fmt::Display for AttentionWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AttentionWindow")
    }
}

impl std::error::Error for AttentionWindow {}

/// Bidirectional attention of rows `[start, start + len)` over themselves;
/// qkv rows are `[q | k | v]`, heads by head.
///
/// Upstream: `ref_ops.zig:159  pub fn attention`.
///
/// # Errors
/// [`AttentionWindow`] past 2048 rows.
pub fn attention(
    out: &mut [f64],
    qkv: &[f64],
    start: usize,
    len: usize,
    heads: usize,
    dim: usize,
) -> Result<(), AttentionWindow> {
    if len > 2048 {
        return Err(AttentionWindow);
    }
    let scale = 1.0 / (dim as f64).sqrt();
    let d = heads * dim;
    let t = threads().min((len / 4).max(1));
    let out = &mut out[start * d..][..len * d];
    if t <= 1 {
        attn_rows(out, qkv, start, 0, len, heads, dim, scale);
        return Ok(());
    }
    let step = len.div_ceil(t);
    std::thread::scope(|scope| {
        for (i, rows) in out.chunks_mut(step * d).enumerate() {
            scope.spawn(move || attn_rows(rows, qkv, start, i * step, len, heads, dim, scale));
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors ref_ops.zig:165: bf16 ties to even and keeps values.
    #[test]
    fn bf16_ties_to_even_and_keeps_values() {
        assert_eq!(bf16(1.0 + 1.0 / 256.0), 1.0);
        assert_eq!(bf16(1.0 + 3.0 / 256.0), 1.0 + 1.0 / 64.0);
        assert_eq!(bf16(-2.5), -2.5);
        assert!(bf16(f64::NAN).is_nan());
        assert_eq!(widen(0x3f80), 1.0);
        assert_eq!(values(&[0x80, 0x3f, 0x00, 0x40]), [1.0, 2.0]);
        assert_eq!(round(Points::Exact, 0.1), 0.1);
        let mut xs = [1.0 + 1.0 / 256.0];
        round_all(Points::Torch, &mut xs);
        assert_eq!(xs, [1.0]);
    }

    /// Mirrors ref_ops.zig:171: erf against known values, odd.
    #[test]
    fn erf_matches_known_values_and_is_odd() {
        let cases = [
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (2.5, 0.999_593_047_982_555),
            (3.5, 0.999_999_256_901_627_6),
        ];
        for (x, want) in cases {
            assert!((erf(x) - want).abs() < 1e-13, "{x}");
            assert!((erf(-x) + want).abs() < 1e-13, "{x}");
        }
        assert!((gelu(1.0) - 0.841_344_746_068_542_9).abs() < 1e-12);
    }

    /// Mirrors ref_ops.zig:179: linear and layerNorm on a hand-sized case.
    #[test]
    fn linear_and_layer_norm() {
        let mut y = [0f64; 2];
        linear(
            &mut y,
            &[1.0, 2.0],
            &[3.0, 4.0, 5.0, 6.0],
            Some(&[0.5, -1.0]),
            1,
            2,
            2,
        );
        assert_eq!(y, [11.5, 16.0]);
        let mut x = [1.0f64, 3.0];
        layer_norm(&mut x, &[1.0, 1.0], &[0.0, 0.0], 2);
        assert!((x[0] + 1.0).abs() < 1e-5);
        // no bias
        let mut y = [0f64; 2];
        linear(&mut y, &[1.0, 2.0], &[3.0, 4.0, 5.0, 6.0], None, 1, 2, 2);
        assert_eq!(y, [11.0, 17.0]);
    }

    /// Upstream has no walk for attention; this one pins a two-row causal-free
    /// case and the window refusal.
    #[test]
    fn attention_attends_over_the_rows() {
        let heads = 1;
        let dim = 2;
        let len = 2;
        // rows: [q | k | v] each, d = 2
        // row 0: q = [1, 0], k = [1, 0], v = [1, 2]
        // row 1: q = [0, 1], k = [0, 1], v = [3, 4]
        let qkv = [
            1.0, 0.0, 1.0, 0.0, 1.0, 2.0, //
            0.0, 1.0, 0.0, 1.0, 3.0, 4.0,
        ];
        let mut out = [0f64; 4];
        attention(&mut out, &qkv, 0, len, heads, dim).expect("attention");
        // row 0: scores [1, 0] * scale(1/sqrt2) -> softmax over the two keys
        let sc = 1.0 / 2f64.sqrt();
        let e0 = sc.exp();
        let e1 = 0f64.exp();
        let den = e0 + e1;
        let w0 = e0 / den;
        let w1 = e1 / den;
        assert!((out[0] - (w0 * 1.0 + w1 * 3.0)).abs() < 1e-15);
        assert!((out[1] - (w0 * 2.0 + w1 * 4.0)).abs() < 1e-15);
        // row 1: scores [0, 1] * scale
        let e0 = 0f64.exp();
        let e1 = sc.exp();
        let den = e0 + e1;
        let w0 = e0 / den;
        let w1 = e1 / den;
        assert!((out[2] - (w0 * 1.0 + w1 * 3.0)).abs() < 1e-15);
        assert!((out[3] - (w0 * 2.0 + w1 * 4.0)).abs() < 1e-15);
        let mut big = vec![0f64; 2049 * 2];
        let qkv = vec![0f64; 2049 * 6];
        assert_eq!(
            attention(&mut big, &qkv, 0, 2049, 1, 2),
            Err(AttentionWindow)
        );
    }
}
