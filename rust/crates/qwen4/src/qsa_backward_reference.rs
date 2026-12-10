//! Independent binary64 loss and fixed-rounding-offset probes for the host
//! adjoint check.
//!
//! Port of `zig/src/families/qwen4/qsa_backward_reference.zig` (140 lines).
//! The fixture's random values use the port's deterministic SplitMix64, not
//! Zig's `DefaultPrng` stream (no Zig toolchain is installed to read it from);
//! the walks compare slopes and rounding offsets, never stored oracle bytes.

use crate::qsa_backward::{Row, Shape};

/// A deterministic random source for the fixture (Zig's `DefaultPrng` is not
/// reproduced).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    /// An integer in `-31 ..= 31`, then / 32 (upstream's range and scale).
    fn signed(&mut self) -> f64 {
        ((self.next() % 63) as i64 - 31) as f64 / 32.0
    }
}

/// The probe's tensors over one shape and selection
/// (qsa_backward_reference.zig:5 Point).
pub struct Point<'a> {
    pub shape: Shape,
    pub rows: &'a [Row<'a>],
    pub q: Vec<f64>,
    pub k: Vec<f64>,
    pub v: Vec<f64>,
    pub dy: Vec<f64>,
    pub gate: Vec<f64>,
    pub context_offset: Vec<f64>,
    pub sigmoid_offset: Vec<f64>,
}

impl<'a> Point<'a> {
    /// The deterministic tensors for `shape` and `rows`
    /// (qsa_backward_reference.zig:17 init).
    pub fn init(shape: Shape, rows: &'a [Row<'a>]) -> Point<'a> {
        let nq = shape.rows * shape.heads * shape.width;
        let nk = shape.capacity * shape.kv * shape.width;
        let mut rng = SplitMix64(1804);
        let mut fill = |n: usize| -> Vec<f64> { (0..n).map(|_| rng.signed()).collect() };
        let q = fill(nq);
        let k = fill(nk);
        let v = fill(nk);
        let dy = fill(nq);
        let gate = fill(nq);
        Point {
            shape,
            rows,
            q,
            k,
            v,
            dy,
            gate,
            context_offset: vec![0.0; nq],
            sigmoid_offset: vec![0.0; nq],
        }
    }

    fn allowed(row: &Row<'_>, key: usize) -> bool {
        if key >= row.end {
            return false;
        }
        match row.ids {
            None => true,
            Some(ids) => ids.iter().any(|id| *id as usize == key),
        }
    }

    /// The forward attention value into `out` `[rows, heads, width]`
    /// (qsa_backward_reference.zig:48 context).
    ///
    /// # Panics
    /// When `out` is not one value a query slot.
    pub fn context(&self, out: &mut [f64]) {
        self.context_with(&self.q, out);
    }

    /// The forward value over the query tensor `q` (upstream mutates its own
    /// slice; the port passes it).
    fn context_with(&self, q: &[f64], out: &mut [f64]) {
        let g = self.shape;
        assert_eq!(out.len(), g.rows * g.heads * g.width);
        let mut scores = vec![0f64; g.capacity];
        let mut mask = vec![false; g.capacity];
        for r in 0..g.rows {
            for (token, yes) in mask.iter_mut().enumerate() {
                *yes = Self::allowed(&self.rows[r], token);
            }
            for h in 0..g.heads {
                let at = (r * g.heads + h) * g.width;
                let mut maximum = f64::NEG_INFINITY;
                for (token, s) in scores.iter_mut().enumerate() {
                    *s = f64::NEG_INFINITY;
                    if !mask[token] {
                        continue;
                    }
                    let head = h * g.kv / g.heads;
                    let base = (token * g.kv + head) * g.width;
                    let mut product = 0.0;
                    for d in 0..g.width {
                        product += q[at + d] * self.k[base + d];
                    }
                    *s = g.scale * product;
                    maximum = maximum.max(*s);
                }
                let mut denominator = 0.0;
                for s in scores.iter_mut() {
                    *s = (*s - maximum).exp();
                    denominator += *s;
                }
                out[at..][..g.width].fill(0.0);
                for token in 0..g.capacity {
                    if !mask[token] {
                        continue;
                    }
                    let base = (token * g.kv + h * g.kv / g.heads) * g.width;
                    for d in 0..g.width {
                        out[at + d] += scores[token] * self.v[base + d] / denominator;
                    }
                }
            }
        }
    }

    /// The scalar loss, gated or not (qsa_backward_reference.zig:84 loss).
    pub fn loss(&self, gated: bool) -> f64 {
        self.loss_with(&self.q, gated)
    }

    fn loss_with(&self, q: &[f64], gated: bool) -> f64 {
        let mut ctx = vec![0f64; self.q.len()];
        self.context_with(q, &mut ctx);
        let mut value = 0.0;
        for i in 0..ctx.len() {
            let x = ctx[i];
            value += self.dy[i]
                * if gated {
                    (x + self.context_offset[i])
                        * (1.0 / (1.0 + (-self.gate[i]).exp()) + self.sigmoid_offset[i])
                } else {
                    x
                };
        }
        value
    }

    /// The central slope of the loss in `values[index]`
    /// (qsa_backward_reference.zig:94 coordinate; upstream mutates the
    /// point's own slice, the port takes the values).
    pub fn coordinate(&self, values: &[f64], index: usize, step: f64, gated: bool) -> f64 {
        let mut plus = values.to_vec();
        plus[index] += step;
        let mut minus = values.to_vec();
        minus[index] -= step;
        (self.loss_with(&plus, gated) - self.loss_with(&minus, gated)) / (2.0 * step)
    }

    /// The stored context and sigmoid with the forward's rounding offsets
    /// (qsa_backward_reference.zig:103 rounding).
    pub fn rounding(
        &mut self,
        enabled: bool,
        saved_context: &mut [f64],
        saved_sigmoid: &mut [f64],
    ) {
        self.context(saved_context);
        for i in 0..saved_context.len() {
            let plain_x = saved_context[i];
            let plain_s = 1.0 / (1.0 + (-self.gate[i]).exp());
            saved_sigmoid[i] = if enabled { bf(plain_s) } else { plain_s };
            saved_context[i] = if enabled { bf(plain_x) } else { plain_x };
            self.context_offset[i] = saved_context[i] - plain_x;
            self.sigmoid_offset[i] = saved_sigmoid[i] - plain_s;
        }
    }
}

/// The bf16 rounding of an f64 (qsa_backward_reference.zig:116 bf).
pub fn bf(x: f64) -> f64 {
    let bits = (x as f32).to_bits();
    let word = (bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) & 0xffff_0000;
    f64::from(f32::from_bits(word))
}

/// A scalar `T` the fixture casts to (`cast`).
pub trait FromF64: Copy {
    fn from_f64(v: f64) -> Self;
}

impl FromF64 for f32 {
    fn from_f64(v: f64) -> Self {
        v as f32
    }
}

impl FromF64 for f64 {
    fn from_f64(v: f64) -> Self {
        v
    }
}

/// `values` cast to `T` (qsa_backward_reference.zig:122 cast).
pub fn cast<T: FromF64>(values: &[f64]) -> Vec<T> {
    values.iter().map(|v| T::from_f64(*v)).collect()
}

/// The running worst error and its per-type tolerance
/// (qsa_backward_reference.zig:128 Error).
#[derive(Debug, Default)]
pub struct Error {
    pub max_absolute: f64,
    pub max_relative: f64,
    pub coordinates: usize,
}

/// The finite-difference refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mismatch;

impl std::fmt::Display for Mismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("QsaFiniteDifferenceMismatch")
    }
}

impl std::error::Error for Mismatch {}

impl Error {
    /// Record `actual` against `exact`, refusing past the type's tolerance
    /// (an f64 slope tighter than an f32 one).
    ///
    /// # Errors
    /// [`Mismatch`] for a non-finite or too-far value.
    pub fn check<T: Into<f64>>(&mut self, exact: f64, actual: T) -> Result<(), Mismatch> {
        let actual = actual.into();
        let delta = (exact - actual).abs();
        self.max_absolute = self.max_absolute.max(delta);
        self.max_relative = self.max_relative.max(delta / 1e-10f64.max(exact.abs()));
        self.coordinates += 1;
        let limit = if std::mem::size_of::<T>() == 8 {
            1e-8 + 1e-6 * exact.abs()
        } else {
            2e-7 + 3e-5 * exact.abs()
        };
        if !exact.is_finite() || !actual.is_finite() || delta > limit {
            return Err(Mismatch);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qsa_backward::{backward, gate_backward};

    /// The reference and the adjoints agree on a tiny dense case by central
    /// slopes of its loss, and the rounding offsets are zero when disabled.
    #[test]
    fn the_reference_slopes_match_the_adjoints() {
        let g = Shape {
            rows: 1,
            heads: 2,
            kv: 1,
            width: 2,
            capacity: 3,
            scale: 0.5,
        };
        let rows = [Row::dense(3)];
        let mut p = Point::init(g, &rows);
        let mut dq = [0f64; 4];
        let mut dk = [0f64; 6];
        let mut dv = [0f64; 6];
        backward(g, &rows, &p.q, &p.k, &p.v, &p.dy, &mut dq, &mut dk, &mut dv).unwrap();
        let mut error = Error::default();
        let step = 1e-6;
        for (i, analytic) in dq.iter().enumerate() {
            let slope = p.coordinate(&p.q, i, step, false);
            error.check::<f64>(slope, *analytic).unwrap();
        }
        assert_eq!(error.coordinates, p.q.len());
        // disabled rounding leaves no offsets
        let mut ctx = vec![0f64; p.q.len()];
        let mut sig = vec![0f64; p.q.len()];
        p.rounding(false, &mut ctx, &mut sig);
        assert!(p.context_offset.iter().all(|v| *v == 0.0));
        assert!(p.sigmoid_offset.iter().all(|v| *v == 0.0));
        // enabled, the offsets are the bf16 rounding error
        p.rounding(true, &mut ctx, &mut sig);
        assert!(p.context_offset.iter().any(|v| *v != 0.0));
    }

    /// The gate's adjoints are the analytic straight-through derivatives.
    #[test]
    fn the_gate_adjoints_are_its_analytic_derivatives() {
        let g = Shape {
            rows: 1,
            heads: 2,
            kv: 1,
            width: 2,
            capacity: 3,
            scale: 0.5,
        };
        let rows = [Row::dense(3)];
        let p = Point::init(g, &rows);
        let mut ctx = vec![0f64; p.q.len()];
        let mut sig = vec![0f64; p.q.len()];
        p.context(&mut ctx);
        for i in 0..ctx.len() {
            sig[i] = 1.0 / (1.0 + (-p.gate[i]).exp());
        }
        let mut dx = vec![0f64; p.q.len()];
        let mut dg = vec![0f64; p.q.len()];
        gate_backward(&ctx, &p.gate, &sig, &p.dy, &mut dx, &mut dg).unwrap();
        for i in 0..ctx.len() {
            let s = sig[i];
            assert_eq!(dx[i], p.dy[i] * s);
            assert!((dg[i] - p.dy[i] * ctx[i] * s * (1.0 - s)).abs() < 1e-15);
        }
    }

    /// bf16 rounds to nearest even at 8 significant bits.
    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(bf(1.0), 1.0);
        assert_eq!(bf(0.5), 0.5);
        // just above 1.0 by less than half a bf16 ulp rounds back to 1.0
        assert_eq!(bf(1.0 + f64::from(f32::EPSILON) / 4.0), 1.0);
    }

    /// The tolerance is per type: an f64 slope is checked tighter than f32.
    #[test]
    fn the_error_tolerance_depends_on_the_type() {
        let mut e = Error::default();
        e.check::<f64>(1.0, 1.0 + 1e-9).unwrap();
        assert_eq!(e.coordinates, 1);
        assert!(e.check::<f32>(1.0, 1.0 + 1e-4).is_err());
        assert_eq!(e.coordinates, 2);
    }
}
