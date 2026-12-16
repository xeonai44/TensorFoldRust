//! Control vectors: the operator's parameters, its float64 reference, the
//! bounds the gates check and its launch.
//!
//! Port of `zig/src/core/contract/steer.zig` (280 lines). The allocator and
//! its errors are gone (the vectors own their storage), the RNG is the port's
//! splitmix64 stand-in, and Zig's hex-float literals are written as powers of
//! two.

use crate::bf16_round;
use crate::contract::rows::Fill;
use crate::contract::{Accum, Elem, Shape, Spec, Sums, Tile, from_bf16, to_bf16};

/// The hidden width this family's residual stream has.
pub const HIDDEN: usize = 5120;

/// The elements a thread of the fused norm holds, so the row's squares are
/// spread over `HIDDEN / ELEMENTS` threads.
pub const ELEMENTS: usize = 16;

/// The threads a row is spread over, as the kernel launches it.
pub const THREADS: usize = HIDDEN / ELEMENTS;

/// The threadgroup memory the kernel's one set of partials takes, in the
/// 16-byte units the Metal compiler allocates.
pub const GROUP_MEMORY: usize = (THREADS / 32) * 4usize.div_ceil(16) * 16;

/// Why a steer call was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadDirectionWidth,
    OrderInvisible,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadDirectionWidth => "BadDirectionWidth",
            Error::OrderInvisible => "OrderInvisible",
        })
    }
}

impl std::error::Error for Error {}

/// The operator's parameters: the strength, the rows and the hidden width.
///
/// Upstream: `steer.zig:13  pub const Params`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub alpha: f32,
    pub rows: usize,
    pub hidden: usize,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            alpha: 1.0,
            rows: 1,
            hidden: HIDDEN,
        }
    }
}

/// One call's inputs: the residual rows in bf16 and the direction in fp32.
///
/// Upstream: `steer.zig:20  pub const Steer` (its `deinit` is drop).
#[derive(Debug)]
pub struct Steer {
    pub p: Params,
    pub x: Vec<u16>,
    pub dir: Vec<f32>,
}

impl Steer {
    /// A call's rows and a zeroed direction as wide as they are.
    ///
    /// Upstream: `steer.zig:27  pub fn init`.
    ///
    /// # Errors
    /// [`Error::BadDirectionWidth`] for a zero hidden width or row count.
    pub fn init(p: Params) -> Result<Steer, Error> {
        if p.hidden == 0 || p.rows == 0 {
            return Err(Error::BadDirectionWidth);
        }
        Ok(Steer {
            p,
            x: vec![0; p.rows * p.hidden],
            dir: vec![0.0; p.hidden],
        })
    }

    /// A call whose direction is the caller's width: a width that does not
    /// match the rows is refused.
    ///
    /// Upstream: `steer.zig:36  pub fn withDirection`.
    ///
    /// # Errors
    /// [`Error::BadDirectionWidth`] for a zero hidden width or row count.
    pub fn with_direction(p: Params, dir: &[f32]) -> Result<Steer, Error> {
        if p.hidden == 0 || p.rows == 0 {
            return Err(Error::BadDirectionWidth);
        }
        Ok(Steer {
            p,
            x: vec![0; p.rows * p.hidden],
            dir: dir.to_vec(),
        })
    }

    /// The outputs a call writes: the rows times the hidden width.
    ///
    /// Upstream: `steer.zig:46  pub fn outputs`.
    pub fn outputs(p: Params) -> usize {
        p.rows * p.hidden
    }

    /// Fill the operands for a gate.
    ///
    /// Upstream: `steer.zig:51  pub fn fill`.
    pub fn fill(&mut self, mode: Fill, seed: u64) {
        let mut rng = crate::test_rng::Rng::new(seed);
        for d in self.dir.iter_mut() {
            *d = rng.float32() * 2.0 - 1.0;
        }
        for v in self.x.iter_mut() {
            *v = to_bf16(rng.float32() * 4.0 - 2.0);
        }
        match mode {
            Fill::Random | Fill::Stress => {}
            Fill::Nonfinite => self.plant(),
        }
    }

    /// A NaN and both infinities, where float64 and the kernel must agree on
    /// the class.
    ///
    /// Upstream: `steer.zig:63  fn plant`.
    fn plant(&mut self) {
        let k = self.p.hidden;
        if k < 4 {
            return;
        }
        let nan = to_bf16(f32::NAN);
        let inf = to_bf16(f32::INFINITY);
        let ninf = to_bf16(f32::NEG_INFINITY);
        let at = [(0, k / 3), (1, k / 2), (2, k - 1), (3, 0), (3, k - 1)];
        let put = [nan, inf, ninf, inf, ninf];
        for (p, v) in at.iter().zip(put) {
            if p.0 < self.p.rows {
                self.x[p.0 * k + p.1] = v;
            }
        }
    }

    /// Rows whose bf16 sum shows the add's order: x cancels alpha * d's bf16
    /// part, leaving a tie its rounding breaks.
    ///
    /// Upstream: `steer.zig:81  pub fn fillOrdered`.
    ///
    /// # Errors
    /// [`Error::OrderInvisible`] when no element's two orders differ (a
    /// power-of-two strength makes every product exact).
    pub fn fill_ordered(&mut self, seed: u64) -> Result<(), Error> {
        let mut rng = crate::test_rng::Rng::new(seed);
        let k = self.p.hidden;
        for i in 0..k {
            let mut found = None;
            for _ in 0..(1 << 20) {
                let dir = rng.float32() * 2.0 - 1.0;
                let step = self.p.alpha * dir;
                if step == 0.0 {
                    continue;
                }
                let row: u16 = ((-step).to_bits() >> 16) as u16;
                let v = from_bf16(row);
                if bits(v, self.p.alpha, dir) != fused(v, self.p.alpha, dir) {
                    found = Some((dir, row));
                    break;
                }
            }
            let (d, x) = found.ok_or(Error::OrderInvisible)?;
            self.dir[i] = d;
            for r in 0..self.p.rows {
                self.x[r * k + i] = x;
            }
        }
        Ok(())
    }

    /// The float64 outputs and, per output, the magnitude a sum's error would
    /// carry into it: there are no sums.
    ///
    /// Upstream: `steer.zig:104  pub fn reference`.
    ///
    /// # Errors
    /// [`Error::BadDirectionWidth`] when the direction is not the hidden
    /// width.
    pub fn reference(&self, want: &mut [f64], mag: &mut [f64]) -> Result<(), Error> {
        if self.dir.len() != self.p.hidden {
            return Err(Error::BadDirectionWidth);
        }
        let k = self.p.hidden;
        for r in 0..self.p.rows {
            for i in 0..k {
                let x = from_bf16(self.x[r * k + i]);
                let g: f64 = f64::from(self.dir[i]);
                want[r * k + i] = f64::from(x) + f64::from(self.p.alpha) * g;
                mag[r * k + i] = 0.0;
            }
        }
        Ok(())
    }

    /// The kernel's own arithmetic: the product and the sum in fp32, then the
    /// stream's bf16 rounding.
    ///
    /// Upstream: `steer.zig:118  pub fn kernelOut`.
    pub fn kernel_out(&self, out: &mut [f64]) {
        let k = self.p.hidden;
        for r in 0..self.p.rows {
            for i in 0..k {
                let x = from_bf16(self.x[r * k + i]);
                let step: f32 = self.p.alpha * self.dir[i];
                let v: f32 = if step == 0.0 { x } else { x + step };
                out[r * k + i] = f64::from(bf16_round::round32(v));
            }
        }
    }

    /// The allowance per output: the product's and the sum's fp32 roundings,
    /// then the output's own rounding.
    ///
    /// Upstream: `steer.zig:127  pub fn bounds`.
    pub fn bounds(&self, want: &[f64], allow: &mut [f64]) {
        let u = 2f64.powi(-24);
        let k = self.p.hidden;
        let scale = f64::from(self.p.alpha).abs();
        for r in 0..self.p.rows {
            for i in 0..k {
                let w = want[r * k + i];
                if !w.is_finite() {
                    allow[r * k + i] = 0.0; // the nonfinite gate compares classes, not distances
                    continue;
                }
                let prod = scale * f64::from(self.dir[i]).abs();
                let work = u * (prod + w.abs());
                allow[r * k + i] = work + 2f64.powi(-8) * (w.abs() + work) + 2f64.powi(-133);
            }
        }
    }
}

/// The kernel's sum as bf16 bits: the product rounded to fp32, then the sum,
/// then the stream's rounding.
///
/// Upstream: `steer.zig:145  pub fn bits`.
pub fn bits(x: f32, alpha: f32, d: f32) -> u16 {
    let step: f32 = alpha * d;
    to_bf16(if step == 0.0 { x } else { x + step })
}

/// The same sum contracted into one fused multiply-add: the form the
/// reference ordering must tell apart.
///
/// Upstream: `steer.zig:151  pub fn fused`.
pub fn fused(x: f32, alpha: f32, d: f32) -> u16 {
    to_bf16(alpha.mul_add(d, x))
}

/// The kernel has no sums to round.
///
/// Upstream: `steer.zig:156  pub fn depthNone`.
pub fn depth_none(_: Shape) -> usize {
    0
}

/// The shapes the kernel is served at.
const SERVED: [Shape; 3] = [
    Shape {
        rows: 1,
        n: HIDDEN,
        k: HIDDEN,
    },
    Shape {
        rows: 8,
        n: HIDDEN,
        k: HIDDEN,
    },
    Shape {
        rows: 64,
        n: HIDDEN,
        k: HIDDEN,
    },
];

/// The kernel's registration: the served shapes and the bound of its one
/// product and one sum.
///
/// Upstream: `steer.zig:161  pub fn spec`.
pub fn spec() -> Spec<'static> {
    Spec {
        ops: 2.0,
        in_place: false,
        tiles: [
            Tile {
                size: 8,
                step: 8,
                min: 8,
            },
            Tile {
                size: HIDDEN,
                step: HIDDEN,
                min: HIDDEN,
            },
            Tile {
                size: HIDDEN,
                step: HIDDEN,
                min: HIDDEN,
            },
        ],
        sums: Sums {
            why: "Each output is one product and one sum of two values, with no iterative accumulation.",
            ..Sums::default()
        },
        ..Spec::new("qwen27 steer", Accum::None, depth_none, Elem::Bf16, &SERVED)
    }
}

/// Upstream: `steer.zig:186  test "the kernel's own arithmetic lands inside
/// the bound the spec declares"`.
#[test]
fn the_kernels_own_arithmetic_lands_inside_the_bound_the_spec_declares() {
    let mut s = Steer::init(Params {
        alpha: 0.75,
        rows: 8,
        ..Params::default()
    })
    .unwrap();
    s.fill(Fill::Random, 11);
    let n = Steer::outputs(s.p);
    let mut want = vec![0.0; n];
    let mut mag = vec![0.0; n];
    let mut got = vec![0.0; n];
    let mut allow = vec![0.0; n];
    s.reference(&mut want, &mut mag).unwrap();
    s.kernel_out(&mut got);
    s.bounds(&want, &mut allow);
    for ((g, w), l) in got.iter().zip(&want).zip(&allow) {
        assert!((g - w).abs() <= *l);
    }
}

/// Upstream: `steer.zig:202  test "the reference adds the strength times the
/// direction, whatever the direction's length"`.
#[test]
fn the_reference_adds_the_strength_times_the_direction_whatever_the_directions_length() {
    let mut s = Steer::with_direction(
        Params {
            alpha: 2.0,
            rows: 1,
            hidden: 2,
        },
        &[3.0, 4.0],
    )
    .unwrap();
    s.x[0] = to_bf16(1.0);
    s.x[1] = to_bf16(0.0);
    let mut want = [0f64; 2];
    let mut mag = [0f64; 2];
    s.reference(&mut want, &mut mag).unwrap();
    assert_eq!(want[0], 7.0); // 1 + 2 * 3
    assert_eq!(want[1], 8.0); // 0 + 2 * 4
}

/// Upstream: `steer.zig:215  test "a NaN in a row stays in its own element,
/// as float64 does"`.
#[test]
fn a_nan_in_a_row_stays_in_its_own_element_as_float64_does() {
    let mut s = Steer::init(Params {
        alpha: 1.0,
        rows: 5,
        hidden: 64,
    })
    .unwrap();
    s.fill(Fill::Nonfinite, 3);
    let n = Steer::outputs(s.p);
    let mut want = vec![0.0; n];
    let mut mag = vec![0.0; n];
    let mut got = vec![0.0; n];
    s.reference(&mut want, &mut mag).unwrap();
    s.kernel_out(&mut got);
    assert!(want[21].is_nan());
    assert!(want[0].is_finite());
    for (g, w) in got.iter().zip(&want) {
        assert_eq!(crate::contract::class_of(*w), crate::contract::class_of(*g));
    }
}

/// Upstream: `steer.zig:231  test "a zero-length or mismatched direction is
/// refused"`.
#[test]
fn a_zero_length_or_mismatched_direction_is_refused() {
    assert_eq!(
        Steer::init(Params {
            rows: 1,
            hidden: 0,
            ..Params::default()
        })
        .unwrap_err(),
        Error::BadDirectionWidth
    );
    let s = Steer::with_direction(
        Params {
            rows: 1,
            hidden: 4,
            ..Params::default()
        },
        &[1.0, 2.0, 3.0],
    )
    .unwrap();
    let mut want = [0f64; 4];
    let mut mag = [0f64; 4];
    assert_eq!(
        s.reference(&mut want, &mut mag),
        Err(Error::BadDirectionWidth)
    );
}

/// Upstream: `steer.zig:245  test "ordered rows tell the separately rounded
/// add from a fused multiply-add in every element"`.
#[test]
fn ordered_rows_tell_the_separately_rounded_add_from_a_fused_multiply_add_in_every_element() {
    for alpha in [0.1f32, 0.3] {
        let mut s = Steer::init(Params {
            alpha,
            rows: 3,
            hidden: 512,
        })
        .unwrap();
        s.fill_ordered(7).unwrap();
        let mut got = vec![0.0; Steer::outputs(s.p)];
        s.kernel_out(&mut got);
        for (j, v) in got.iter().enumerate() {
            let x = from_bf16(s.x[j]);
            let d = s.dir[j % 512];
            assert_eq!(bits(x, alpha, d), to_bf16(*v as f32));
            assert_ne!(fused(x, alpha, d), bits(x, alpha, d));
        }
    }
    // A power-of-two strength makes every product exact: no row can tell the
    // two orders apart.
    let mut s = Steer::init(Params {
        alpha: 1.0,
        rows: 1,
        hidden: 4,
    })
    .unwrap();
    assert_eq!(s.fill_ordered(7), Err(Error::OrderInvisible));
}

/// Upstream: `steer.zig:272  test "zero scaled step preserves negative-zero
/// residual"`.
#[test]
fn zero_scaled_step_preserves_negative_zero_residual() {
    let neg_zero: u16 = 0x8000;
    assert_eq!(bits(from_bf16(neg_zero), 1.0, 0.0), neg_zero);
    assert_eq!(bits(from_bf16(neg_zero), 1e-25, 1e-25), neg_zero);
}
