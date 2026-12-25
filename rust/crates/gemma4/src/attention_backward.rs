//! Host Gemma attention adjoints over captured windows and one cache generation; never a serving fallback.
//!
//! Port of `zig/src/families/gemma4/attention_backward.zig` (118 lines).
//! Upstream's alias and allocator-failure tests are skipped: the safe Rust
//! API receives distinct mutable slices, and the scratch vectors are owned
//! (`Vec`) rather than caller-allocated, so output-writing happens only after
//! every allocation has succeeded.

/// The captured window shape (attention_backward.zig:4 Shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub heads: usize,
    pub kv: usize,
    pub width: usize,
    pub capacity: usize,
    /// A ring snapshot owns logical tokens [first, first + capacity); linear storage requires first = 0.
    pub first: usize,
    pub ring: bool,
}

/// The captured half-open logical mask, including a sliding image block's possibly noncausal upper bound.
/// (attention_backward.zig:13 Row).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Row {
    pub begin: usize,
    pub end: usize,
}

/// The adjoint's refusals (attention_backward.zig's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    GemmaGradientShape,
    GemmaGradientWindow,
    GemmaGradientNonfinite,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::GemmaGradientShape => "GemmaGradientShape",
            Error::GemmaGradientWindow => "GemmaGradientWindow",
            Error::GemmaGradientNonfinite => "GemmaGradientNonfinite",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

fn key_at(g: Shape, row: Row, j: usize) -> usize {
    let token = row.begin + j;
    if g.ring { token % g.capacity } else { token }
}

fn key_count(row: Row) -> usize {
    row.end - row.begin
}

/// The scalar widths the host backward supports: f32 or f64 (attention_backward.zig:24 scalar).
pub trait Scalar:
    Copy
    + PartialOrd
    + std::ops::AddAssign
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::fmt::Debug
{
    const ZERO: Self;
    const ONE: Self;
    const NEG_INFINITY: Self;
    fn exp(self) -> Self;
    fn is_finite(self) -> bool;
}

impl Scalar for f32 {
    const ZERO: f32 = 0.0;
    const ONE: f32 = 1.0;
    const NEG_INFINITY: f32 = f32::NEG_INFINITY;
    fn exp(self) -> f32 {
        f32::exp(self)
    }
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
}

impl Scalar for f64 {
    const ZERO: f64 = 0.0;
    const ONE: f64 = 1.0;
    const NEG_INFINITY: f64 = f64::NEG_INFINITY;
    fn exp(self) -> f64 {
        f64::exp(self)
    }
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
}

fn times(a: usize, b: usize, c: usize) -> Result<usize, Error> {
    a.checked_mul(b)
        .and_then(|x| x.checked_mul(c))
        .ok_or(Error::Overflow)
}

fn finite<T: Scalar>(values: &[T]) -> Result<(), Error> {
    for v in values {
        if !v.is_finite() {
            return Err(Error::GemmaGradientNonfinite);
        }
    }
    Ok(())
}

/// q/dout/dq [rows,heads,width], k/v/dk/dv [capacity,kv,width]; overwrites adjoints, accumulates shared keys.
///
/// Upstream: `attention_backward.zig:32  pub fn backward`.
///
/// # Errors
/// Shape, window bounds, non-finite inputs/scores and byte-count overflow are refused before outputs change.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn backward<T: Scalar>(
    g: Shape,
    rows: &[Row],
    q: &[T],
    k: &[T],
    v: &[T],
    dout: &[T],
    dq: &mut [T],
    dk: &mut [T],
    dv: &mut [T],
) -> Result<(), Error> {
    if g.rows == 0
        || g.heads == 0
        || g.kv == 0
        || g.width == 0
        || g.capacity == 0
        || g.heads % g.kv != 0
        || (!g.ring && g.first != 0)
        || rows.len() != g.rows
    {
        return Err(Error::GemmaGradientShape);
    }
    let scale: T = T::ONE;
    let live_end = g.first.checked_add(g.capacity).ok_or(Error::Overflow)?;
    let nq = times(g.rows, g.heads, g.width)?;
    let nk = times(g.capacity, g.kv, g.width)?;
    nq.checked_mul(std::mem::size_of::<T>())
        .ok_or(Error::Overflow)?;
    nk.checked_mul(std::mem::size_of::<T>())
        .ok_or(Error::Overflow)?;
    rows.len()
        .checked_mul(std::mem::size_of::<Row>())
        .ok_or(Error::Overflow)?;
    if q.len() != nq
        || dout.len() != nq
        || dq.len() != nq
        || k.len() != nk
        || v.len() != nk
        || dk.len() != nk
        || dv.len() != nk
    {
        return Err(Error::GemmaGradientShape);
    }
    let mut largest: usize = 0;
    for row in rows {
        if row.begin < g.first || row.end > live_end || row.begin >= row.end {
            return Err(Error::GemmaGradientWindow);
        }
        largest = largest.max(key_count(*row));
    }
    finite(q)?;
    finite(dout)?;
    for row in rows {
        for j in 0..key_count(*row) {
            let base = key_at(g, *row, j) * g.kv * g.width;
            finite(&k[base..base + g.kv * g.width])?;
            finite(&v[base..base + g.kv * g.width])?;
        }
    }
    let mut probabilities = vec![T::ZERO; largest];
    let mut dp = vec![T::ZERO; largest];
    dq.fill(T::ZERO);
    dk.fill(T::ZERO);
    dv.fill(T::ZERO);
    for (r, row) in rows.iter().enumerate() {
        for h in 0..g.heads {
            let head = h / (g.heads / g.kv);
            let at = (r * g.heads + h) * g.width;
            let count = key_count(*row);
            let mut top = T::NEG_INFINITY;
            for (j, p) in probabilities.iter_mut().take(count).enumerate() {
                let base = (key_at(g, *row, j) * g.kv + head) * g.width;
                let mut score = T::ZERO;
                for d in 0..g.width {
                    score += q[at + d] * k[base + d];
                }
                score = score * scale;
                if !score.is_finite() {
                    dq.fill(T::ZERO);
                    dk.fill(T::ZERO);
                    dv.fill(T::ZERO);
                    return Err(Error::GemmaGradientNonfinite);
                }
                *p = score;
                if score > top {
                    top = score;
                }
            }
            let mut total = T::ZERO;
            for p in probabilities.iter_mut().take(count) {
                *p = (*p - top).exp();
                total += *p;
            }
            let mut center = T::ZERO;
            for p in probabilities.iter_mut().take(count) {
                *p = *p / total;
            }
            for (j, (p, dp_slot)) in probabilities
                .iter()
                .take(count)
                .zip(dp.iter_mut().take(count))
                .enumerate()
            {
                let base = (key_at(g, *row, j) * g.kv + head) * g.width;
                let mut derivative = T::ZERO;
                for d in 0..g.width {
                    derivative += dout[at + d] * v[base + d];
                }
                *dp_slot = derivative;
                center += *p * derivative;
            }
            for (j, (p, derivative)) in probabilities
                .iter()
                .take(count)
                .zip(dp.iter().take(count))
                .enumerate()
            {
                let p = *p;
                let ds = p * (*derivative - center) * scale;
                let base = (key_at(g, *row, j) * g.kv + head) * g.width;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention_backward_reference::{self as r, Cast};

    const SMALL: Shape = Shape {
        rows: 3,
        heads: 4,
        kv: 2,
        width: 4,
        capacity: 8,
        first: 0,
        ring: false,
    };
    const LINEAR_ROWS: [Row; 3] = [
        Row { begin: 0, end: 2 },
        Row { begin: 2, end: 6 },
        Row { begin: 4, end: 7 },
    ];
    const RING_ROWS: [Row; 3] = [
        Row { begin: 6, end: 9 },
        Row { begin: 7, end: 10 },
        Row { begin: 10, end: 14 },
    ];

    struct Grad<T> {
        shape: Shape,
        rows: Vec<Row>,
        q: Vec<T>,
        k: Vec<T>,
        v: Vec<T>,
        dy: Vec<T>,
        dq: Vec<T>,
        dk: Vec<T>,
        dv: Vec<T>,
    }

    impl<T: Scalar + Cast> Grad<T> {
        fn new(p: &r::Point) -> Grad<T> {
            Grad {
                shape: p.shape,
                rows: p.rows.clone(),
                q: p.q.iter().map(|&x| T::from_f64(x)).collect(),
                k: p.k.iter().map(|&x| T::from_f64(x)).collect(),
                v: p.v.iter().map(|&x| T::from_f64(x)).collect(),
                dy: p.dy.iter().map(|&x| T::from_f64(x)).collect(),
                dq: vec![T::ZERO; p.q.len()],
                dk: vec![T::ZERO; p.k.len()],
                dv: vec![T::ZERO; p.v.len()],
            }
        }

        fn run(&mut self) -> Result<(), Error> {
            backward(
                self.shape,
                &self.rows,
                &self.q,
                &self.k,
                &self.v,
                &self.dy,
                &mut self.dq,
                &mut self.dk,
                &mut self.dv,
            )
        }

        fn run_bad(&mut self, shape: Shape, rows: &[Row]) -> Result<(), Error> {
            backward(
                shape,
                rows,
                &self.q,
                &self.k,
                &self.v,
                &self.dy,
                &mut self.dq,
                &mut self.dk,
                &mut self.dv,
            )
        }
    }

    fn coordinates<T: Scalar + Cast>(ring: bool) {
        let mut shape = SMALL;
        shape.ring = ring;
        shape.first = if ring { 6 } else { 0 };
        let rows: &[Row] = if ring { &RING_ROWS } else { &LINEAR_ROWS };
        let mut p = r::Point::init(shape, rows).unwrap();
        let mut g = Grad::<T>::new(&p);
        g.run().unwrap();
        let mut errors = r::Check::default();
        let grads: [Vec<T>; 3] = [g.dq.clone(), g.dk.clone(), g.dv.clone()];
        for (part, derivative) in grads.iter().enumerate() {
            for (i, got) in derivative.iter().enumerate() {
                for step in [1.0 / 4096.0, 1.0 / 32768.0, 1.0 / 262144.0] {
                    let slope = r::coordinate(&mut p, part, i, step);
                    errors.check::<T>(slope, *got).unwrap();
                }
            }
        }
    }

    #[test]
    fn tiny_scale_one_global_sliding_and_wrapped_image_windows_match_every_float64_slope() {
        // upstream attention_backward_test.zig:38
        for ring in [false, true] {
            coordinates::<f64>(ring);
            coordinates::<f32>(ring);
        }
    }

    fn directional<T: Scalar + Cast>(p: &mut r::Point) {
        let mut g = Grad::<T>::new(p);
        g.run().unwrap();
        let inputs: [Vec<f64>; 3] = [p.q.clone(), p.k.clone(), p.v.clone()];
        let mut dirs: Vec<Vec<f64>> = Vec::new();
        let mut norm: f64 = 0.0;
        for (part, input) in inputs.iter().enumerate() {
            let dir: Vec<f64> = (0..input.len())
                .map(|i| (((i * 17 + part * 13) % 31) as i64 - 15) as f64 / 16.0)
                .collect();
            for x in &dir {
                norm += x * x;
            }
            dirs.push(dir);
        }
        let root = norm.sqrt();
        for d in &mut dirs {
            for x in d.iter_mut() {
                *x /= root;
            }
        }
        let mut analytic: f64 = 0.0;
        let gradients: [&[T]; 3] = [&g.dq, &g.dk, &g.dv];
        for (dir, gradient) in dirs.iter().zip(gradients) {
            for (d, v) in dir.iter().zip(gradient) {
                analytic += d * T::to_f64(*v);
            }
        }
        let mut errors = r::Check::default();
        for step in [1.0 / 256.0, 1.0 / 1024.0, 1.0 / 4096.0] {
            apply_dir(p, &inputs, &dirs, step);
            let plus = p.loss().unwrap();
            apply_dir(p, &inputs, &dirs, -step);
            let slope = (plus - p.loss().unwrap()) / (2.0 * step);
            errors.check::<T>(slope, T::from_f64(analytic)).unwrap();
        }
        p.q.clone_from(&inputs[0]);
        p.k.clone_from(&inputs[1]);
        p.v.clone_from(&inputs[2]);
    }

    fn apply_dir(p: &mut r::Point, inputs: &[Vec<f64>; 3], dirs: &[Vec<f64>], step: f64) {
        for ((input, dir), values) in inputs.iter().zip(dirs).zip([&mut p.q, &mut p.k, &mut p.v]) {
            for ((&x, &d), v) in input.iter().zip(dir).zip(values.iter_mut()) {
                *v = x + step * d;
            }
        }
    }

    #[test]
    fn head_widths_cross_window_and_image_edges() {
        // upstream attention_backward_test.zig:119
        let cases: [(Shape, Row); 4] = [
            (
                Shape { rows: 1, heads: 32, kv: 16, width: 256, capacity: 1031, first: 1027, ring: true },
                Row { begin: 1034, end: 2058 },
            ),
            (
                Shape { rows: 1, heads: 32, kv: 4, width: 512, capacity: 131, first: 0, ring: false },
                Row { begin: 0, end: 129 },
            ),
            (
                Shape { rows: 1, heads: 16, kv: 8, width: 256, capacity: 1031, first: 0, ring: false },
                Row { begin: 5, end: 1030 },
            ),
            (
                Shape { rows: 1, heads: 16, kv: 1, width: 512, capacity: 131, first: 0, ring: false },
                Row { begin: 0, end: 129 },
            ),
        ];
        for (shape, row) in cases {
            let mut p = r::Point::init(shape, &[row]).unwrap();
            directional::<f64>(&mut p);
            let mut p = r::Point::init(shape, &[row]).unwrap();
            directional::<f32>(&mut p);
        }
    }

    #[test]
    fn masked_cache_nans_are_not_read_and_their_adjoints_stay_zero() {
        // upstream attention_backward_test.zig:135
        let shape = Shape {
            rows: 2,
            heads: 4,
            kv: 2,
            width: 4,
            capacity: 8,
            first: 6,
            ring: true,
        };
        let rows = [Row { begin: 7, end: 10 }, Row { begin: 8, end: 11 }];
        let mut p = r::Point::init(shape, &rows).unwrap();
        for slot in [3usize, 4, 5, 6] {
            p.k[slot * 8..slot * 8 + 8].fill(f64::NAN);
            p.v[slot * 8..slot * 8 + 8].fill(f64::NAN);
        }
        let mut g = Grad::<f64>::new(&p);
        g.run().unwrap();
        for slot in [3usize, 4, 5, 6] {
            assert!(g.dk[slot * 8..slot * 8 + 8].iter().all(|&x| x == 0.0));
            assert!(g.dv[slot * 8..slot * 8 + 8].iter().all(|&x| x == 0.0));
        }
    }

    #[test]
    fn one_key_has_zero_score_gradient_and_all_gqa_rows_add_to_the_shared_value() {
        // upstream attention_backward_test.zig:154
        let shape = Shape {
            rows: 2,
            heads: 4,
            kv: 2,
            width: 4,
            capacity: 3,
            first: 0,
            ring: false,
        };
        let rows = [Row { begin: 1, end: 2 }, Row { begin: 1, end: 2 }];
        let p = r::Point::init(shape, &rows).unwrap();
        let mut g = Grad::<f64>::new(&p);
        g.run().unwrap();
        assert!(g.dq.iter().all(|&x| x == 0.0));
        assert!(g.dk.iter().all(|&x| x == 0.0));
        for h in 0..2 {
            for d in 0..4 {
                let mut want = 0.0;
                for r in 0..2 {
                    for q in 0..2 {
                        want += p.dy[(r * 4 + h * 2 + q) * 4 + d];
                    }
                }
                assert_eq!(want, g.dv[(2 + h) * 4 + d]);
            }
        }
    }

    #[test]
    fn repeats_overwrite_gradients_without_changing_inputs_or_mask_metadata() {
        // upstream attention_backward_test.zig:175
        let p = r::Point::init(SMALL, &LINEAR_ROWS).unwrap();
        let mut g = Grad::<f32>::new(&p);
        g.run().unwrap();
        let copies = [g.dq.clone(), g.dk.clone(), g.dv.clone()];
        for _ in 0..5 {
            g.dq.fill(f32::NAN);
            g.dk.fill(f32::NAN);
            g.dv.fill(f32::NAN);
            g.run().unwrap();
            assert_eq!(copies[0], g.dq);
            assert_eq!(copies[1], g.dk);
            assert_eq!(copies[2], g.dv);
        }
        for (input, original) in [(&g.q, &p.q), (&g.k, &p.k), (&g.v, &p.v), (&g.dy, &p.dy)] {
            for (x, y) in input.iter().zip(original) {
                assert_eq!(*x, *y as f32);
            }
        }
        assert_eq!(LINEAR_ROWS.as_slice(), p.rows.as_slice());
    }

    #[test]
    fn malformed_windows_shapes_and_nonfinite_refuse_before_writes() {
        // upstream attention_backward_test.zig:196 (alias checks skipped: safe Rust slices cannot alias)
        let p = r::Point::init(SMALL, &LINEAR_ROWS).unwrap();
        let mut g = Grad::<f64>::new(&p);
        g.dq.fill(91.0);
        g.dk.fill(92.0);
        g.dv.fill(93.0);
        let mut bad = SMALL;
        bad.heads = 3;
        assert_eq!(g.run_bad(bad, &g.rows.clone()), Err(Error::GemmaGradientShape));
        for row in [
            Row { begin: 0, end: 0 },
            Row { begin: 5, end: 4 },
            Row { begin: 0, end: 9 },
        ] {
            let rows = [row, LINEAR_ROWS[1], LINEAR_ROWS[2]];
            assert_eq!(g.run_bad(SMALL, &rows), Err(Error::GemmaGradientWindow));
        }
        g.q[0] = f64::NAN;
        assert_eq!(g.run(), Err(Error::GemmaGradientNonfinite));
        assert!(g.dq.iter().all(|&x| x == 91.0));
        assert!(g.dk.iter().all(|&x| x == 92.0));
        assert!(g.dv.iter().all(|&x| x == 93.0));
        g.q[0] = f64::MAX;
        g.k[0] = f64::MAX;
        assert_eq!(g.run(), Err(Error::GemmaGradientNonfinite));
        assert!(g.dq.iter().all(|&x| x == 0.0));
        assert!(g.dk.iter().all(|&x| x == 0.0));
        assert!(g.dv.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn mask_bounds_and_byte_count_overflow_refuse_without_mutation() {
        // upstream attention_backward_test.zig:232 (mask-alias check skipped: safe Rust)
        let p = r::Point::init(SMALL, &LINEAR_ROWS).unwrap();
        let mut g = Grad::<f64>::new(&p);
        g.dq.fill(91.0);
        g.dk.fill(92.0);
        g.dv.fill(93.0);
        let mut bad = SMALL;
        bad.first = 1;
        assert_eq!(g.run_bad(bad, &g.rows.clone()), Err(Error::GemmaGradientShape));
        bad.ring = true;
        bad.first = 6;
        assert_eq!(g.run_bad(bad, &g.rows.clone()), Err(Error::GemmaGradientWindow));
        bad.first = usize::MAX;
        assert_eq!(g.run_bad(bad, &g.rows.clone()), Err(Error::Overflow));
        let bad = Shape {
            rows: 1,
            heads: 1,
            kv: 1,
            width: 1,
            capacity: usize::MAX / 2,
            first: 0,
            ring: false,
        };
        assert_eq!(
            backward(
                bad,
                &[Row { begin: 0, end: 1 }],
                &g.q,
                &g.k,
                &g.v,
                &g.dy,
                &mut g.dq,
                &mut g.dk,
                &mut g.dv
            ),
            Err(Error::Overflow)
        );
        assert!(g.dq.iter().all(|&x| x == 91.0));
        assert!(g.dk.iter().all(|&x| x == 92.0));
        assert!(g.dv.iter().all(|&x| x == 93.0));
    }
}
