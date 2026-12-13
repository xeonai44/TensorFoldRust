//! ERNIE 5.5's indexer keys (vLLM-ERNIE's Ernie5_5Indexer): k's LayerNorm, then
//! NeoX RoPE on its first 64 dims.
//!
//! Port of `zig/src/families/ernie5_5/key.zig` (55 lines).

/// index_head_dim, the roped dims (mla_qk_rope_head_dim) and k_norm's epsilon
/// (LayerNorm(128, eps=1e-6) in its code).
pub const HEAD_DIM: usize = 128;
pub const ROPE: usize = 64;
pub const EPS: f32 = 1e-6;

/// A key row's shape: rows keys, k rows `ks` apart in and out rows `os` apart.
///
/// Upstream: `key.zig:10  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub ks: usize,
    pub os: usize,
}

impl Default for Shape {
    fn default() -> Self {
        Shape {
            rows: 0,
            ks: HEAD_DIM,
            os: HEAD_DIM,
        }
    }
}

/// The shape's refusal (upstream's `error.KeyShape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyShape;

impl std::fmt::Display for KeyShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("KeyShape")
    }
}

impl std::error::Error for KeyShape {}

/// Rows that fit the grid, at least a key wide, and strides whose
/// `(rows - 1) * stride + 127` fits the kernel's i64.
///
/// Upstream: `key.zig:13  pub fn check`.
///
/// # Errors
/// [`KeyShape`] for a short stride or too many rows.
pub fn check(sh: Shape) -> Result<(), KeyShape> {
    let room =
        ((i64::MAX - (HEAD_DIM as i64 - 1)) / sh.rows.saturating_sub(1).max(1) as i64) as usize;
    if sh.ks < HEAD_DIM
        || sh.os < HEAD_DIM
        || sh.ks > room
        || sh.os > room
        || sh.rows > i32::MAX as usize
    {
        return Err(KeyShape);
    }
    Ok(())
}

/// Pair i's angle as the kernel and vLLM form it: the f32 product of inv`[i]`
/// and the f32 position.
///
/// Upstream: `key.zig:19  pub fn angle`.
pub fn angle(inv: f32, pos: i64) -> f64 {
    f64::from(inv * pos as f32)
}

/// LayerNorm's mean and reciprocal standard deviation.
///
/// Upstream: `key.zig:24  pub const Norm`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Norm {
    pub mean: f64,
    pub rstd: f64,
}

/// A float64 sum, as `sum.of` gives it.
pub trait Sum {
    fn of(&self, t: &[f64]) -> f64;
}

/// Float64 sums in order.
///
/// Upstream: `key.zig:34  pub const exact`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Exact;

impl Sum for Exact {
    fn of(&self, t: &[f64]) -> f64 {
        let mut s: f64 = 0.0;
        for &v in t {
            s += v;
        }
        s
    }
}

/// LayerNorm's mean and `1 / sqrt(var + eps)`, each sum as `sum.of` gives it.
///
/// Upstream: `key.zig:26  pub fn norm`.
pub fn norm(x: &[f64; HEAD_DIM], sum: &impl Sum) -> Norm {
    let mean = sum.of(x) / HEAD_DIM as f64;
    let mut sq = [0f64; HEAD_DIM];
    for (t, &v) in sq.iter_mut().zip(x.iter()) {
        *t = (v - mean) * (v - mean);
    }
    Norm {
        mean,
        rstd: 1.0 / (sum.of(&sq) / HEAD_DIM as f64 + f64::from(EPS)).sqrt(),
    }
}

/// One key: `y = (x - mean) rstd w + b`, then for `i < 32`,
/// `(y[i], y[i + 32])` turned by `angle(inv[i], pos)`.
///
/// Upstream: `key.zig:43  pub fn key`.
#[allow(clippy::too_many_arguments)] // mirrors upstream's index facts
pub fn key(
    x: &[f64; HEAD_DIM],
    w: &[f64; HEAD_DIM],
    b: &[f64; HEAD_DIM],
    inv: &[f32; ROPE / 2],
    pos: i64,
    sum: &impl Sum,
    out: &mut [f64; HEAD_DIM],
) {
    let n = norm(x, sum);
    for i in 0..HEAD_DIM {
        out[i] = (x[i] - n.mean) * n.rstd * w[i] + b[i];
    }
    for (i, &f) in inv.iter().enumerate() {
        let a = angle(f, pos);
        let c = a.cos();
        let s = a.sin();
        let lo = out[i];
        let hi = out[i + ROPE / 2];
        out[i] = lo * c - hi * s;
        out[i + ROPE / 2] = hi * c + lo * s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for this file; this one pins the shape checks, the
    /// angle and the norm/rope steps.
    #[test]
    fn the_shape_angle_and_key_steps() {
        check(Shape::default()).expect("the default shape");
        check(Shape {
            rows: 4,
            ..Shape::default()
        })
        .expect("four rows");
        assert!(
            check(Shape {
                ks: HEAD_DIM - 1,
                ..Shape::default()
            })
            .is_err()
        );
        assert!(
            check(Shape {
                rows: i32::MAX as usize + 1,
                ..Shape::default()
            })
            .is_err()
        );
        assert_eq!(angle(1.0, 3), 3.0);
        assert_eq!(angle(0.5, 4), 2.0);

        let x = [1.0f64; HEAD_DIM];
        let w = [1.0f64; HEAD_DIM];
        let b = [1.0f64; HEAD_DIM];
        let inv = [0.0f32; ROPE / 2];
        let mut out = [0.0f64; HEAD_DIM];
        key(&x, &w, &b, &inv, 5, &Exact, &mut out);
        // the mean is one, so each normalized value is zero and the bias one
        assert!(out.iter().all(|&v| v == 1.0));
        let b = [0.0f64; HEAD_DIM];
        key(&x, &w, &b, &inv, 5, &Exact, &mut out);
        assert!(out.iter().all(|&v| v == 0.0));
        // a nonzero angle rotates the pair
        let mut inv = [0.0f32; ROPE / 2];
        inv[0] = 1.0;
        let mut out = [0.0f64; HEAD_DIM];
        key(&x, &w, &[1.0f64; HEAD_DIM], &inv, 1, &Exact, &mut out);
        let (c, s) = (1.0f64.cos(), 1.0f64.sin());
        assert!((out[0] - (c - s)).abs() < 1e-15);
        assert!((out[ROPE / 2] - (s + c)).abs() < 1e-15);
    }
}
