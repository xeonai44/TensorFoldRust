//! Independent scalar products for the shared attention P x V, including the
//! legacy operand cut.
//!
//! Port of `zig/src/core/contract/attention_pv.zig` (151 lines). The
//! allocator argument and the allocation errors are gone -- the fixture owns
//! its two vectors -- so `init` and `fill` are infallible. The random fills
//! use the port's splitmix64 stand-in for `std.Random`.

use crate::contract::rows::{self, Fill, Op, Order, Rows};
use crate::contract::{Accum, Elem, Shape, Spec, Tile, from_bf16, to_bf16};

/// The three arithmetic modes the shared attention product is checked in.
///
/// Upstream: `attention_pv.zig:5  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Cut,
    Fp32,
    CutControl,
}

pub const SHAPES: [Shape; 3] = [
    Shape {
        rows: 4,
        n: 32,
        k: 32,
    },
    Shape {
        rows: 17,
        n: 33,
        k: 65,
    },
    Shape {
        rows: 4,
        n: 32,
        k: 4096,
    },
];

/// The mode's display name.
///
/// Upstream: `attention_pv.zig:7  pub fn name`.
pub fn name(m: Mode) -> &'static str {
    match m {
        Mode::Cut => "metal attention PV cut",
        Mode::Fp32 => "metal attention PV fp32",
        Mode::CutControl => "control: metal attention PV cut against fp32",
    }
}

/// The reduction length of a shape.
///
/// Upstream: `attention_pv.zig:15  fn depth`.
fn depth(s: Shape) -> usize {
    s.k
}

/// The kernel's registration for a mode.
///
/// Upstream: `attention_pv.zig:18  pub fn spec`.
pub fn spec(m: Mode) -> Spec<'static> {
    Spec {
        tiles: [
            Tile {
                size: 16,
                ..Tile::default()
            },
            Tile {
                size: 32,
                ..Tile::default()
            },
            Tile {
                size: 16,
                ..Tile::default()
            },
        ],
        ..Spec::new(name(m), Accum::F32, depth, Elem::F32, &SHAPES)
    }
}

/// The observed M5 relaxed operand conversion, independent of the device
/// helper.
///
/// Upstream: `attention_pv.zig:24  pub fn cut`.
pub fn cut(p: f32) -> f32 {
    f32::from_bits(p.to_bits() & 0xffff_e000)
}

/// The P and V operands of one shape.
///
/// Upstream: `attention_pv.zig:27  pub const Fixture`.
pub struct Fixture {
    pub shape: Shape,
    pub p: Vec<f32>,
    pub v: Vec<u16>,
}

impl Fixture {
    /// The two operands, zeroed.
    ///
    /// Upstream: `attention_pv.zig:33  pub fn init` (its allocator failures
    /// are `Vec`'s own now).
    pub fn init(s: Shape) -> Fixture {
        Fixture {
            shape: s,
            p: vec![0.0; s.rows * s.k],
            v: vec![0; s.k * s.n],
        }
    }

    /// Fill the operands for a walk.
    ///
    /// Upstream: `attention_pv.zig:41  pub fn fill`.
    pub fn fill(&mut self, mode: Fill, seed: u64) {
        let s = self.shape;
        let mut rng = crate::test_rng::Rng::new(seed);
        for p in self.p.iter_mut() {
            *p = rng.float32();
        }
        for v in self.v.iter_mut() {
            *v = to_bf16(rng.float32() * 2.0 - 1.0);
        }
        if mode == Fill::Stress {
            let mut d = Rows::init(
                Op::Dot,
                Shape {
                    rows: s.rows,
                    n: 1,
                    k: s.k,
                },
            );
            d.fill(Fill::Stress, seed);
            for (p, x) in self.p.iter_mut().zip(&d.x) {
                *p = from_bf16(*x);
            }
            for k in 0..s.k {
                self.v[k * s.n..][..s.n].fill(d.w[k]);
            }
        } else if mode == Fill::Nonfinite {
            let values = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
            for (r, v) in values.iter().enumerate() {
                if r < s.rows {
                    self.p[r * s.k] = *v;
                }
            }
            if s.rows > 3 {
                self.p[3 * s.k] = 0.0;
                self.v[0] = to_bf16(f32::INFINITY);
            }
        } else if s.k >= 2 {
            // Cancellation exposes a cut probability even when a long random
            // row would hide it.
            self.p[..s.k].fill(0.0);
            self.p[0] = 1.0;
            #[allow(clippy::excessive_precision)] // the exact binary value, as upstream writes it
            {
                self.p[1] = 0.999267578125;
            }
            for j in 0..s.n {
                self.v[j] = to_bf16(1.0);
                self.v[s.n + j] = to_bf16(-1.0);
            }
        }
    }

    /// The exact per-term products of output `(r, j)` in FP64.
    ///
    /// Upstream: `attention_pv.zig:75  fn terms`.
    fn terms(&self, m: Mode, r: usize, j: usize, out: &mut [f64]) {
        for (k, t) in out.iter_mut().enumerate() {
            let p = self.p[r * self.shape.k + k];
            *t = f64::from(if m == Mode::Cut { cut(p) } else { p })
                * f64::from(from_bf16(self.v[k * self.shape.n + j]));
        }
    }

    /// The FP64 reference sums and magnitudes.
    ///
    /// Upstream: `attention_pv.zig:81  pub fn reference`.
    pub fn reference(&self, m: Mode, want: &mut [f64], mag: &mut [f64]) {
        let mut t = vec![0.0; self.shape.k];
        for r in 0..self.shape.rows {
            for j in 0..self.shape.n {
                self.terms(m, r, j, &mut t);
                let mut sum = 0.0;
                let mut magnitude = 0.0;
                for v in &t {
                    sum += v;
                    magnitude += v.abs();
                }
                want[r * self.shape.n + j] = sum;
                mag[r * self.shape.n + j] = magnitude;
            }
        }
    }

    /// The same sums through one simulated accumulator and order.
    ///
    /// Upstream: `attention_pv.zig:96  pub fn simulate`.
    pub fn simulate(&self, m: Mode, acc: Accum, order: Order, out: &mut [f64]) {
        let mut t = vec![0.0; self.shape.k];
        for r in 0..self.shape.rows {
            for j in 0..self.shape.n {
                self.terms(m, r, j, &mut t);
                out[r * self.shape.n + j] = rows::sum_in(acc, order, &t);
            }
        }
    }
}

/// Upstream: `attention_pv.zig:106  test "attention PV: the cut mode fails
/// the full probability's derived bound"`.
#[test]
fn the_cut_mode_fails_the_full_probabilitys_derived_bound() {
    use crate::contract::bound;
    let mut f = Fixture::init(SHAPES[0]);
    f.fill(Fill::Random, 1772);
    let mut want = [0f64; 128];
    let mut mag = [0f64; 128];
    let mut legacy = [0f64; 128];
    f.reference(Mode::Fp32, &mut want, &mut mag);
    f.simulate(Mode::Cut, Accum::F32, Order::Sequential, &mut legacy);
    assert_eq!(want[0], 3.0 / 4096.0);
    assert_eq!(legacy[0], 1.0 / 1024.0);
    assert!((legacy[0] - want[0]).abs() > bound(&spec(Mode::Fp32), SHAPES[0], want[0], mag[0]));
}

/// Upstream: `attention_pv.zig:120  test "attention PV: stress requires fp32
/// sums in all three independent orders"`.
#[test]
fn stress_requires_fp32_sums_in_all_three_independent_orders() {
    use crate::contract::bound_exact;
    let mut f = Fixture::init(SHAPES[2]);
    f.fill(Fill::Stress, 1772);
    let mut want = [0f64; 128];
    let mut mag = [0f64; 128];
    let mut got = [0f64; 128];
    f.reference(Mode::Fp32, &mut want, &mut mag);
    for order in [Order::Sequential, Order::Pairwise, Order::Strided] {
        f.simulate(Mode::Fp32, Accum::F32, order, &mut got);
        assert_eq!(&want, &got);
        for acc in [Accum::F16, Accum::Bf16] {
            f.simulate(Mode::Fp32, acc, order, &mut got);
            let mut most: f64 = 0.0;
            for (g, v) in got.iter().zip(&want) {
                most = most.max(if g.is_finite() {
                    (g - v).abs() / bound_exact(&spec(Mode::Fp32), *v)
                } else {
                    f64::INFINITY
                });
            }
            assert!(most >= 100.0);
        }
    }
}

/// Upstream: `attention_pv.zig:140  test "attention PV: every M5 FMA supplier
/// maps to the requested matrix coordinate"`.
#[test]
fn every_m5_fma_supplier_maps_to_the_requested_matrix_coordinate() {
    for lane in 0..32usize {
        for k in 0..16usize {
            let row = ((lane & 16) >> 2) | ((lane >> 1) & 3);
            let col = (lane & 8) + ((lane & 1) << 2);
            let pl = (lane & 22) | ((k >> 2) & 1) | ((k >> 3) << 3);
            let vl = ((k & 3) << 1) | ((k & 4) << 2) | (lane & 9);
            assert_eq!(row, ((pl & 16) >> 2) | ((pl >> 1) & 3));
            assert_eq!(k, (pl & 8) + ((pl & 1) << 2) + (k & 3));
            assert_eq!(k, ((vl & 16) >> 2) | ((vl >> 1) & 3) | ((k >> 3) * 8));
            assert_eq!(col, (vl & 8) + ((vl & 1) << 2));
        }
    }
}
