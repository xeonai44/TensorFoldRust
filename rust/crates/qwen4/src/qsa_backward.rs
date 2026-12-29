//! Host QSA adjoints with fixed selection and token-major GQA caches; no
//! production inference fallback.
//!
//! Port of `zig/src/families/qwen4/qsa_backward.zig` (143 lines).

/// The scalars the adjoint runs at: f32 or f64 (upstream's `scalar(T)`).
pub trait Scalar:
    Copy
    + PartialOrd
    + std::ops::AddAssign
    + std::ops::SubAssign
    + std::ops::MulAssign
    + std::ops::DivAssign
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
{
    fn zero() -> Self;
    fn exp(self) -> Self;
    fn is_finite(self) -> bool;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn max(self, other: Self) -> Self;
    fn neg_inf() -> Self;
}

impl Scalar for f32 {
    fn zero() -> Self {
        0.0
    }
    fn exp(self) -> Self {
        self.exp()
    }
    fn is_finite(self) -> bool {
        self.is_finite()
    }
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn max(self, other: Self) -> Self {
        f32::max(self, other)
    }
    fn neg_inf() -> Self {
        f32::NEG_INFINITY
    }
}

impl Scalar for f64 {
    fn zero() -> Self {
        0.0
    }
    fn exp(self) -> Self {
        self.exp()
    }
    fn is_finite(self) -> bool {
        self.is_finite()
    }
    fn from_f64(v: f64) -> Self {
        v
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn max(self, other: Self) -> Self {
        f64::max(self, other)
    }
    fn neg_inf() -> Self {
        f64::NEG_INFINITY
    }
}

/// The QSA geometry (qsa_backward.zig:4 Shape).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub rows: usize,
    pub heads: usize,
    pub kv: usize,
    pub width: usize,
    pub capacity: usize,
    pub scale: f64,
}

impl Default for Shape {
    fn default() -> Self {
        Shape {
            rows: 0,
            heads: 0,
            kv: 0,
            width: 0,
            capacity: 0,
            scale: 0.0625,
        }
    }
}

/// One row's keys: dense rows read `0..end`; sparse rows read exactly these
/// unique causal token ids, including the incomplete tail
/// (qsa_backward.zig:6 Row).
#[derive(Clone, Copy, Debug)]
pub struct Row<'a> {
    pub end: usize,
    pub ids: Option<&'a [u32]>,
}

impl Row<'_> {
    /// A dense row reading `0..end`.
    pub fn dense(end: usize) -> Row<'static> {
        Row { end, ids: None }
    }
}

impl<'a> Row<'a> {
    /// A sparse row reading exactly `ids`.
    pub fn sparse(end: usize, ids: &'a [u32]) -> Row<'a> {
        Row {
            end,
            ids: Some(ids),
        }
    }
}

/// The adjoint's refusals (qsa_backward.zig's own set plus the width overflow).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    QsaGradientShape,
    QsaGradientAlias,
    QsaGradientNonfinite,
    QsaGradientSelection,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::QsaGradientShape => "QsaGradientShape",
            Error::QsaGradientAlias => "QsaGradientAlias",
            Error::QsaGradientNonfinite => "QsaGradientNonfinite",
            Error::QsaGradientSelection => "QsaGradientSelection",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

fn times(a: usize, b: usize, c: usize) -> Result<usize, Error> {
    a.checked_mul(b)
        .and_then(|ab| ab.checked_mul(c))
        .ok_or(Error::Overflow)
}

fn key_at(row: &Row<'_>, j: usize) -> usize {
    match row.ids {
        Some(ids) => ids[j] as usize,
        None => j,
    }
}

fn key_count(row: &Row<'_>) -> usize {
    match row.ids {
        Some(ids) => ids.len(),
        None => row.end,
    }
}

fn disjoint<T>(output: &[T], other: &[T]) -> Result<(), Error> {
    let a = output.as_ptr() as usize;
    let b = other.as_ptr() as usize;
    let size = std::mem::size_of::<T>();
    let n = output.len().checked_mul(size).ok_or(Error::Overflow)?;
    let m = other.len().checked_mul(size).ok_or(Error::Overflow)?;
    let overlaps = if a <= b { b - a < n } else { a - b < m };
    if n != 0 && m != 0 && overlaps {
        return Err(Error::QsaGradientAlias);
    }
    Ok(())
}

fn finite<T: Scalar>(values: &[T]) -> Result<(), Error> {
    for v in values {
        if !v.is_finite() {
            return Err(Error::QsaGradientNonfinite);
        }
    }
    Ok(())
}

/// q/dout/dq [rows, heads, width], k/v/dk/dv [capacity, kv, width]; overwrites
/// the adjoints, accumulates shared keys (qsa_backward.zig:32 backward).
///
/// # Errors
/// The geometry or lengths, an aliased output, a malformed selection, or a
/// non-finite value.
#[allow(clippy::too_many_arguments)]
pub fn backward<T: Scalar>(
    g: Shape,
    rows: &[Row<'_>],
    q: &[T],
    k: &[T],
    v: &[T],
    dout: &[T],
    dq: &mut [T],
    dk: &mut [T],
    dv: &mut [T],
) -> Result<(), Error> {
    let scale = T::from_f64(g.scale);
    if g.rows == 0
        || g.heads == 0
        || g.kv == 0
        || g.width == 0
        || g.capacity == 0
        || g.heads % g.kv != 0
        || !g.scale.is_finite()
        || g.scale <= 0.0
        || rows.len() != g.rows
        || !scale.is_finite()
        || scale <= T::zero()
    {
        return Err(Error::QsaGradientShape);
    }
    let nq = times(g.rows, g.heads, g.width)?;
    let nk = times(g.capacity, g.kv, g.width)?;
    if q.len() != nq
        || dout.len() != nq
        || dq.len() != nq
        || k.len() != nk
        || v.len() != nk
        || dk.len() != nk
        || dv.len() != nk
    {
        return Err(Error::QsaGradientShape);
    }
    {
        let inputs: [&[T]; 4] = [q, k, v, dout];
        for out in [&*dq, &*dk, &*dv] {
            for input in inputs {
                disjoint(out, input)?;
            }
        }
        disjoint(dq, dk)?;
        disjoint(dq, dv)?;
        disjoint(dk, dv)?;
    }
    let mut largest: usize = 0;
    for row in rows {
        if row.end == 0 || row.end > g.capacity || key_count(row) == 0 || key_count(row) > row.end {
            return Err(Error::QsaGradientSelection);
        }
        if let Some(ids) = row.ids {
            for (i, id) in ids.iter().enumerate() {
                if *id as usize >= row.end || ids[..i].contains(id) {
                    return Err(Error::QsaGradientSelection);
                }
            }
        }
        largest = largest.max(key_count(row));
    }
    finite(q)?;
    finite(dout)?;
    for row in rows {
        for j in 0..key_count(row) {
            let base = key_at(row, j) * g.kv * g.width;
            finite(&k[base..][..g.kv * g.width])?;
            finite(&v[base..][..g.kv * g.width])?;
        }
    }
    let mut probabilities = vec![T::zero(); largest];
    let mut dp = vec![T::zero(); largest];
    dq.fill(T::zero());
    dk.fill(T::zero());
    dv.fill(T::zero());
    let head_group = g.heads / g.kv;
    for (r, row) in rows.iter().enumerate() {
        for h in 0..g.heads {
            let head = h / head_group;
            let at = (r * g.heads + h) * g.width;
            let count = key_count(row);
            let mut top = T::neg_inf();
            for (j, probability) in probabilities.iter_mut().take(count).enumerate() {
                let base = (key_at(row, j) * g.kv + head) * g.width;
                let mut score = T::zero();
                for d in 0..g.width {
                    score += q[at + d] * k[base + d];
                }
                score *= scale;
                if !score.is_finite() {
                    return Err(Error::QsaGradientNonfinite);
                }
                *probability = score;
                top = top.max(score);
            }
            let mut total = T::zero();
            for p in probabilities[..count].iter_mut() {
                *p = (*p - top).exp();
                total += *p;
            }
            let mut center = T::zero();
            for (j, p) in probabilities.iter_mut().take(count).enumerate() {
                *p /= total;
                let base = (key_at(row, j) * g.kv + head) * g.width;
                let mut derivative = T::zero();
                for d in 0..g.width {
                    derivative += dout[at + d] * v[base + d];
                }
                dp[j] = derivative;
                center += *p * derivative;
            }
            for (j, (p, derivative)) in probabilities
                .iter()
                .take(count)
                .zip(dp.iter().take(count))
                .enumerate()
            {
                let p = *p;
                let derivative = *derivative;
                let ds = p * (derivative - center) * scale;
                let base = (key_at(row, j) * g.kv + head) * g.width;
                for d in 0..g.width {
                    dq[at + d] += ds * k[base + d];
                    dk[base + d] += ds * q[at + d];
                    dv[base + d] += p * dout[at + d];
                }
            }
        }
    }
    finite(dq)?;
    finite(dk)?;
    finite(dv)?;
    Ok(())
}

fn sigmoid<T: Scalar>(x: T) -> T {
    let xf = x.to_f64();
    let one = T::from_f64(1.0);
    let e = T::from_f64((-xf.abs()).exp());
    if xf >= 0.0 {
        one / (one + e)
    } else {
        e / (one + e)
    }
}

/// Stored context/sigmoid retain forward cuts; cast adjoints are
/// straight-through, not rounding derivatives (qsa_backward.zig:114
/// gateBackward).
///
/// # Errors
/// Mismatched lengths, an aliased output, a non-finite input, a stored
/// sigmoid outside [0, 1], or a non-finite adjoint (both outputs cleared).
pub fn gate_backward<T: Scalar>(
    context: &[T],
    logits: &[T],
    stored_sigmoid: &[T],
    dout: &[T],
    dx: &mut [T],
    dg: &mut [T],
) -> Result<(), Error> {
    let n = context.len();
    if n == 0
        || logits.len() != n
        || stored_sigmoid.len() != n
        || dout.len() != n
        || dx.len() != n
        || dg.len() != n
    {
        return Err(Error::QsaGradientShape);
    }
    for out in [&*dx, &*dg] {
        for input in [context, logits, stored_sigmoid, dout] {
            disjoint(out, input)?;
        }
    }
    disjoint(dx, dg)?;
    for input in [context, logits, stored_sigmoid, dout] {
        finite(input)?;
    }
    for s in stored_sigmoid {
        let s = s.to_f64();
        if !(0.0..=1.0).contains(&s) {
            return Err(Error::QsaGradientShape);
        }
    }
    for i in 0..n {
        let gate = logits[i];
        let s = sigmoid(gate);
        dx[i] = dout[i] * stored_sigmoid[i];
        dg[i] = dout[i] * context[i] * s * (T::from_f64(1.0) - s);
    }
    if let Err(err) = finite(dx).and_then(|()| finite(dg)) {
        dx.fill(T::zero());
        dg.fill(T::zero());
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qsa_backward_reference::{self as reference, Point};

    fn all_zero(values: &[f64]) -> bool {
        values.iter().all(|v| *v == 0.0)
    }

    fn any_nonzero(values: &[f64]) -> bool {
        values.iter().any(|v| *v != 0.0)
    }

    fn gradients<T: Scalar>(
        p: &Point<'_>,
        q: &[T],
        k: &[T],
        v: &[T],
        dy: &[T],
    ) -> (Vec<T>, Vec<T>, Vec<T>) {
        let mut dq = vec![T::zero(); q.len()];
        let mut dk = vec![T::zero(); k.len()];
        let mut dv = vec![T::zero(); v.len()];
        backward(p.shape, p.rows, q, k, v, dy, &mut dq, &mut dk, &mut dv).unwrap();
        (dq, dk, dv)
    }

    fn directional_dot<T: Scalar>(dq: &[T], dk: &[T], dv: &[T], dirs: &[Vec<f64>]) -> f64 {
        let mut dot = 0.0;
        for (gradient, values) in [(dq, &dirs[0]), (dk, &dirs[1]), (dv, &dirs[2])] {
            for (v, d) in gradient.iter().zip(values.iter()) {
                dot += v.to_f64() * d;
            }
        }
        dot
    }

    /// Mirrors `qsa_backward_test.zig:102` `directional`: one random direction
    /// over q, k and v checked against the independent float64 central slopes.
    fn directional<T: Scalar + reference::FromF64 + Into<f64>>(p: &mut Point<'_>) {
        let q: Vec<T> = reference::cast(&p.q);
        let k: Vec<T> = reference::cast(&p.k);
        let v: Vec<T> = reference::cast(&p.v);
        let dy: Vec<T> = reference::cast(&p.dy);
        let (dq, dk, dv) = gradients::<T>(p, &q, &k, &v, &dy);
        let saved = [p.q.clone(), p.k.clone(), p.v.clone()];
        let mut dirs = [
            vec![0.0; saved[0].len()],
            vec![0.0; saved[1].len()],
            vec![0.0; saved[2].len()],
        ];
        let mut norm = 0.0;
        for (part, dir) in dirs.iter_mut().enumerate() {
            for (i, x) in dir.iter_mut().enumerate() {
                *x = ((((i * 17 + part * 13) % 31) as i64) - 15) as f64 / 16.0;
                norm += *x * *x;
            }
        }
        for dir in &mut dirs {
            for x in dir.iter_mut() {
                *x /= norm.sqrt();
            }
        }
        let analytic = directional_dot(&dq, &dk, &dv, &dirs);
        let mut errors = reference::Error::default();
        for step in [1.0 / 256.0, 1.0 / 1024.0, 1.0 / 4096.0] {
            for (i, x) in p.q.iter_mut().enumerate() {
                *x = saved[0][i] + step * dirs[0][i];
            }
            for (i, x) in p.k.iter_mut().enumerate() {
                *x = saved[1][i] + step * dirs[1][i];
            }
            for (i, x) in p.v.iter_mut().enumerate() {
                *x = saved[2][i] + step * dirs[2][i];
            }
            let plus = p.loss(false);
            for (i, x) in p.q.iter_mut().enumerate() {
                *x = saved[0][i] - step * dirs[0][i];
            }
            for (i, x) in p.k.iter_mut().enumerate() {
                *x = saved[1][i] - step * dirs[1][i];
            }
            for (i, x) in p.v.iter_mut().enumerate() {
                *x = saved[2][i] - step * dirs[2][i];
            }
            let central = (plus - p.loss(false)) / (2.0 * step);
            errors
                .check(central, <T as Scalar>::from_f64(analytic))
                .unwrap();
        }
        p.q = saved[0].clone();
        p.k = saved[1].clone();
        p.v = saved[2].clone();
    }

    /// Mirrors `qsa_backward_test.zig:144` test "Qwen4 QSA backward: served 24
    /// by 4 heads width 256 crosses dense 128 and sparse 2048 plus tail".
    #[test]
    fn served_24_by_4_heads_width_256_crosses_dense_128_and_sparse_2048_plus_tail() {
        let dense_shape = Shape {
            rows: 1,
            heads: 24,
            kv: 4,
            width: 256,
            capacity: 131,
            ..Shape::default()
        };
        let dense_rows = [Row::dense(129)];
        let mut dense = Point::init(dense_shape, &dense_rows);
        directional::<f64>(&mut dense);
        directional::<f32>(&mut dense);
        let mut ids = [0u32; 2051];
        for block in 0..512 {
            for j in 0..4 {
                ids[4 * block + j] = (4 * (514 - block) + j) as u32;
            }
        }
        for j in 0..3 {
            ids[2048 + j] = (2060 + j) as u32;
        }
        let sparse_shape = Shape {
            rows: 1,
            heads: 24,
            kv: 4,
            width: 256,
            capacity: 2065,
            ..Shape::default()
        };
        let sparse_rows = [Row::sparse(2063, &ids)];
        let mut sparse = Point::init(sparse_shape, &sparse_rows);
        directional::<f64>(&mut sparse);
        directional::<f32>(&mut sparse);
    }

    /// Mirrors `qsa_backward_test.zig:160` test "Qwen4 QSA backward: unused and
    /// future NaNs are never read and their adjoints stay zero".
    #[test]
    fn unused_and_future_nans_are_never_read_and_their_adjoints_stay_zero() {
        let ids0 = [2u32, 0];
        let ids1 = [0u32, 2, 3];
        let rows = [Row::sparse(3, &ids0), Row::sparse(4, &ids1)];
        let shape = Shape {
            rows: 2,
            heads: 4,
            kv: 2,
            width: 4,
            capacity: 6,
            ..Shape::default()
        };
        let mut p = Point::init(shape, &rows);
        for key in [1usize, 4, 5] {
            p.k[key * 8..][..8].fill(f64::NAN);
            p.v[key * 8..][..8].fill(f64::NAN);
        }
        let q: Vec<f64> = reference::cast(&p.q);
        let k: Vec<f64> = reference::cast(&p.k);
        let v: Vec<f64> = reference::cast(&p.v);
        let dy: Vec<f64> = reference::cast(&p.dy);
        let (dq, dk, dv) = gradients::<f64>(&p, &q, &k, &v, &dy);
        let _ = dq;
        for key in [1usize, 4, 5] {
            for (dkv, dvv) in dk[key * 8..][..8].iter().zip(dv[key * 8..][..8].iter()) {
                assert_eq!(*dkv, 0.0);
                assert_eq!(*dvv, 0.0);
            }
        }
        assert!(any_nonzero(&dk[0..8]));
        assert!(any_nonzero(&dv[0..8]));
    }

    /// Mirrors `qsa_backward_test.zig:178` test "Qwen4 QSA backward: one
    /// selected key has zero score adjoint and every GQA use accumulates".
    #[test]
    fn one_selected_key_has_zero_score_adjoint_and_every_gqa_use_accumulates() {
        let shape = Shape {
            rows: 2,
            heads: 4,
            kv: 2,
            width: 4,
            capacity: 3,
            ..Shape::default()
        };
        let ids0 = [1u32];
        let ids1 = [1u32];
        let rows = [Row::sparse(2, &ids0), Row::sparse(3, &ids1)];
        let p = Point::init(shape, &rows);
        let q: Vec<f64> = reference::cast(&p.q);
        let k: Vec<f64> = reference::cast(&p.k);
        let v: Vec<f64> = reference::cast(&p.v);
        let dy: Vec<f64> = reference::cast(&p.dy);
        let (dq, dk, dv) = gradients::<f64>(&p, &q, &k, &v, &dy);
        assert!(all_zero(&dq));
        assert!(all_zero(&dk));
        for head in 0..shape.kv {
            for d in 0..shape.width {
                let mut sum = 0.0;
                for r in 0..shape.rows {
                    for h in 0..2 {
                        sum += p.dy[(r * shape.heads + 2 * head + h) * shape.width + d];
                    }
                }
                assert_eq!(sum, dv[(shape.kv + head) * shape.width + d]);
            }
        }
        assert!(all_zero(&dv[0..8]));
        assert!(all_zero(&dv[16..]));
    }

    /// Mirrors `qsa_backward_test.zig:198` test "Qwen4 QSA backward: repeated
    /// calls overwrite adjoints and never mutate the forward tape".
    #[test]
    fn repeated_calls_overwrite_adjoints_and_never_mutate_the_forward_tape() {
        let shape = Shape {
            rows: 3,
            heads: 4,
            kv: 2,
            width: 4,
            capacity: 8,
            ..Shape::default()
        };
        let sparse0 = [2u32, 3];
        let sparse1 = [4u32, 5, 6];
        let rows = [
            Row::dense(2),
            Row::sparse(6, &sparse0),
            Row::sparse(7, &sparse1),
        ];
        let p = Point::init(shape, &rows);
        let q: Vec<f32> = reference::cast(&p.q);
        let k: Vec<f32> = reference::cast(&p.k);
        let v: Vec<f32> = reference::cast(&p.v);
        let dy: Vec<f32> = reference::cast(&p.dy);
        let before = q.clone();
        let mut dq = vec![0f32; q.len()];
        let mut dk = vec![0f32; k.len()];
        let mut dv = vec![0f32; v.len()];
        backward(shape, p.rows, &q, &k, &v, &dy, &mut dq, &mut dk, &mut dv).unwrap();
        let kept = [dq.clone(), dk.clone(), dv.clone()];
        for _ in 0..5 {
            dq.fill(f32::NAN);
            dk.fill(f32::NAN);
            dv.fill(f32::NAN);
            backward(shape, p.rows, &q, &k, &v, &dy, &mut dq, &mut dk, &mut dv).unwrap();
            for (kept_values, values) in kept.iter().zip([&dq, &dk, &dv]) {
                for (a, b) in kept_values.iter().zip(values.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
        assert_eq!(before, q);
        for (a, b) in k.iter().zip(p.k.iter()) {
            assert_eq!(*a, *b as f32);
        }
        for (a, b) in v.iter().zip(p.v.iter()) {
            assert_eq!(*a, *b as f32);
        }
        for (a, b) in dy.iter().zip(p.dy.iter()) {
            assert_eq!(*a, *b as f32);
        }
    }

    /// A tiny dense case: the adjoints match central slopes of the forward
    /// attention value (upstream qsa_backward_test.zig:84's slope check).
    #[test]
    fn the_adjoints_match_central_slopes() {
        let g = Shape {
            rows: 1,
            heads: 2,
            kv: 1,
            width: 2,
            capacity: 3,
            scale: 0.5,
        };
        let rows = [Row::dense(3)];
        // one row, two heads, width 2; one KV head of width 2 over three keys
        let q = [0.3f64, -0.2, 0.7, 0.1];
        let k = [0.2f64, 0.4, -0.5, 0.3, 0.1, -0.2];
        let v = [1.0f64, -0.5, 0.3, 0.2, -0.7, 0.4];
        let dout = [0.6f64, -0.1, 0.2, 0.5];
        let mut dq = [0f64; 4];
        let mut dk = [0f64; 6];
        let mut dv = [0f64; 6];
        backward(g, &rows, &q, &k, &v, &dout, &mut dq, &mut dk, &mut dv).unwrap();

        let loss = |q: &[f64], k: &[f64], v: &[f64]| -> f64 {
            let mut total = 0.0;
            for h in 0..g.heads {
                let at = h * g.width;
                let mut scores = [0.0; 3];
                for (j, score) in scores.iter_mut().enumerate() {
                    for d in 0..g.width {
                        *score += q[at + d] * k[j * g.width + d];
                    }
                    *score *= g.scale;
                }
                let top = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let mut p = [0.0; 3];
                let mut z = 0.0;
                for (j, s) in scores.iter().enumerate() {
                    p[j] = (s - top).exp();
                    z += p[j];
                }
                for j in 0..3 {
                    p[j] /= z;
                    let mut dot = 0.0;
                    for d in 0..g.width {
                        dot += dout[at + d] * v[j * g.width + d];
                    }
                    total += p[j] * dot;
                }
            }
            total
        };
        let step = 1e-6;
        for i in 0..q.len() {
            let mut plus = q;
            plus[i] += step;
            let mut minus = q;
            minus[i] -= step;
            let slope = (loss(&plus, &k, &v) - loss(&minus, &k, &v)) / (2.0 * step);
            assert!((dq[i] - slope).abs() < 1e-4, "dq[{i}] {} vs {slope}", dq[i]);
        }
    }

    /// The gate's straight-through adjoints and the stored-sigmoid check
    /// (qsa_backward.zig:114).
    #[test]
    fn the_gate_adjoints_are_straight_through_and_bounded() {
        let context = [2.0f64, -1.0];
        let logits = [0.0f64, 1.0];
        let stored = [0.5f64, 0.25];
        let dout = [1.0f64, -2.0];
        let mut dx = [0.0; 2];
        let mut dg = [0.0; 2];
        gate_backward(&context, &logits, &stored, &dout, &mut dx, &mut dg).unwrap();
        assert_eq!(dx, [0.5, -0.5]);
        let s = 1.0 / (1.0 + (-1.0f64).exp());
        assert_eq!(dg[1], -2.0 * -1.0 * s * (1.0 - s));
        // a stored sigmoid outside [0, 1] refuses
        let mut dx = [0.0; 2];
        let mut dg = [0.0; 2];
        assert_eq!(
            gate_backward(&context, &logits, &[0.5, 1.5], &dout, &mut dx, &mut dg),
            Err(Error::QsaGradientShape)
        );
    }

    /// The shape, selection and alias refusals before any write
    /// (qsa_backward_test.zig:221).
    #[test]
    fn malformed_geometry_selection_and_aliases_refuse() {
        let g = Shape {
            rows: 1,
            heads: 2,
            kv: 1,
            width: 2,
            capacity: 2,
            scale: 0.5,
        };
        let q = [0.0f64; 4];
        let k = [0.0f64; 4];
        let v = [0.0f64; 4];
        let dout = [0.0f64; 4];
        let mut dq = [0.0f64; 4];
        let mut dk = [0.0f64; 4];
        let mut dv = [0.0f64; 4];
        // a dense row past the capacity
        assert_eq!(
            backward(
                g,
                &[Row::dense(3)],
                &q,
                &k,
                &v,
                &dout,
                &mut dq,
                &mut dk,
                &mut dv
            ),
            Err(Error::QsaGradientSelection)
        );
        // a repeated id
        assert_eq!(
            backward(
                g,
                &[Row::sparse(2, &[1, 1])],
                &q,
                &k,
                &v,
                &dout,
                &mut dq,
                &mut dk,
                &mut dv
            ),
            Err(Error::QsaGradientSelection)
        );
        // (an aliased output cannot be built in safe Rust; upstream tests it
        // through raw pointers)
    }
}
