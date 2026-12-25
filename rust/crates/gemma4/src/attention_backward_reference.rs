//! Independent dense-mask binary64 objective; does not call the adjoint's indexing or arithmetic helpers.
//!
//! Port of `zig/src/families/gemma4/attention_backward_reference.zig` (88 lines).
//! Upstream's seeded Zig PRNG is replaced by a small deterministic LCG over
//! the same range (the finite-difference checks compare slopes, not fixed
//! fixture values). No allocator arguments: buffers are owned `Vec`s.

use crate::attention_backward::{Row, Shape};

/// Why the finite-difference check refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    GemmaFiniteDifferenceMismatch,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GemmaFiniteDifferenceMismatch")
    }
}

impl std::error::Error for Error {}

/// A finite-difference reference point (attention_backward_reference.zig:4 Point).
pub struct Point {
    pub shape: Shape,
    pub rows: Vec<Row>,
    pub q: Vec<f64>,
    pub k: Vec<f64>,
    pub v: Vec<f64>,
    pub dy: Vec<f64>,
}

struct Lcg(u64);

impl Lcg {
    fn next_in_range(&mut self, lo: i32, hi: i32) -> i32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let span = (hi - lo + 1) as u64;
        lo + ((self.0 >> 33) % span) as i32
    }
}

impl Point {
    /// Initializes the point with the upstream seed (1803) and range [-31, 31]/32.
    ///
    /// Upstream: `attention_backward_reference.zig:13  pub fn init`.
    pub fn init(shape: Shape, rows: &[Row]) -> Result<Point, Error> {
        let nq = shape.rows * shape.heads * shape.width;
        let nk = shape.capacity * shape.kv * shape.width;
        let mut rng = Lcg(1803);
        let mut fill = |n: usize, part: usize| -> Vec<f64> {
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                let mut x = rng.next_in_range(-31, 31) as f64 / 32.0;
                if shape.width >= 256 && part < 2 {
                    x *= 0.25;
                }
                out.push(x);
            }
            out
        };
        let q = fill(nq, 0);
        let k = fill(nk, 1);
        let v = fill(nk, 2);
        let dy = fill(nq, 3);
        Ok(Point {
            shape,
            rows: rows.to_vec(),
            q,
            k,
            v,
            dy,
        })
    }

    /// The dense-mask objective the reference differentiates (attention_backward_reference.zig:34 loss).
    pub fn loss(&self) -> Result<f64, Error> {
        let g = self.shape;
        let mut scores = vec![0.0; g.capacity];
        let mut mask = vec![false; g.capacity];
        let mut result = 0.0;
        for r in 0..g.rows {
            for (slot, yes) in mask.iter_mut().enumerate() {
                let logical = if g.ring {
                    g.first + (slot + g.capacity - g.first % g.capacity) % g.capacity
                } else {
                    slot
                };
                *yes = logical >= self.rows[r].begin && logical < self.rows[r].end;
            }
            for h in 0..g.heads {
                let at = (r * g.heads + h) * g.width;
                let kh = h * g.kv / g.heads;
                let mut top = f64::NEG_INFINITY;
                for (slot, s) in scores.iter_mut().enumerate() {
                    *s = f64::NEG_INFINITY;
                    if !mask[slot] {
                        continue;
                    }
                    let mut v = 0.0;
                    for d in 0..g.width {
                        v += self.q[at + d] * self.k[(slot * g.kv + kh) * g.width + d];
                    }
                    *s = v;
                    top = top.max(v);
                }
                let mut total = 0.0;
                for s in scores.iter_mut() {
                    *s = (*s - top).exp();
                    total += *s;
                }
                for d in 0..g.width {
                    let mut context = 0.0;
                    for ((weight, yes), slot) in scores.iter().zip(mask.iter()).zip(0..) {
                        if !*yes {
                            continue;
                        }
                        context += weight / total * self.v[(slot * g.kv + kh) * g.width + d];
                    }
                    result += context * self.dy[at + d];
                }
            }
        }
        Ok(result)
    }
}

/// One coordinate's central difference over `part` (0 q, 1 k, 2 v)
/// (attention_backward_reference.zig:58 coordinate). The safe port addresses
/// the point's own buffer by part instead of aliasing an external slice.
///
/// Upstream: `attention_backward_reference.zig:58  pub fn coordinate`.
pub fn coordinate(p: &mut Point, part: usize, index: usize, step: f64) -> f64 {
    let saved = match part {
        0 => p.q[index],
        1 => p.k[index],
        _ => p.v[index],
    };
    let set = |p: &mut Point, value: f64| match part {
        0 => p.q[index] = value,
        1 => p.k[index] = value,
        _ => p.v[index] = value,
    };
    set(p, saved + step);
    let plus = p.loss().unwrap();
    set(p, saved - step);
    let minus = p.loss().unwrap();
    set(p, saved);
    (plus - minus) / (2.0 * step)
}

/// Conversion from f64 to the checked scalar width.
pub trait Cast: Sized {
    const IS_F32: bool;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl Cast for f32 {
    const IS_F32: bool = true;
    fn from_f64(v: f64) -> f32 {
        v as f32
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl Cast for f64 {
    const IS_F32: bool = false;
    fn from_f64(v: f64) -> f64 {
        v
    }
    fn to_f64(self) -> f64 {
        self
    }
}

/// The upstream `cast` helper: f64 inputs to T (attention_backward_reference.zig:67 cast).
pub fn cast<T: Cast>(xs: &[f64]) -> Vec<T> {
    xs.iter().map(|&x| T::from_f64(x)).collect()
}

/// Error accumulations and the finite-difference tolerance check
/// (attention_backward_reference.zig:73 Error).
#[derive(Clone, Copy, Debug, Default)]
pub struct Check {
    pub probes: usize,
    pub max_absolute: f64,
    pub max_relative: f64,
}

impl Check {
    /// Upstream: `attention_backward_reference.zig:80  pub fn check` — f64
    /// and f32 widths keep their own bounds.
    ///
    /// # Errors
    /// [`Error::GemmaFiniteDifferenceMismatch`] outside the width's bound.
    pub fn check<T: Cast>(&mut self, slope: f64, actual: T) -> Result<(), Error> {
        let actual = actual.to_f64();
        let distance = (slope - actual).abs();
        self.probes += 1;
        self.max_absolute = self.max_absolute.max(distance);
        self.max_relative = self
            .max_relative
            .max(distance / 1e-10f64.max(slope.abs()));
        let bound = if T::IS_F32 {
            2e-7 + 3e-5 * slope.abs()
        } else {
            1e-8 + 1e-6 * slope.abs()
        };
        if !slope.is_finite() || !actual.is_finite() || distance > bound {
            return Err(Error::GemmaFiniteDifferenceMismatch);
        }
        Ok(())
    }
}
