//! Qwen3.8-27B decode attention's slice merge: its partials, the float64
//! merge and the exact-sum stress fixture.
//!
//! Port of `zig/src/core/contract/xpu_merge_ref.zig` (282 lines). The
//! allocator and its errors are gone (the fixture owns its vectors), the RNG
//! is the port's splitmix64 stand-in, and `std.hash.Wyhash` is the ported
//! [`Wyhash`].

use crate::contract::rows::{self, Fill, Order};
use crate::contract::{Accum, Elem, Shape, Spec, Tile};
use crate::wyhash::Wyhash;

pub const Q_HEADS: usize = 24;
pub const HEAD_DIM: usize = 256;
pub const WIDTH: usize = Q_HEADS * HEAD_DIM;
pub const SPLIT: usize = 32;
pub const MAX_KEYS: usize = 131073;

/// `shape.k` is the root's visible key count, including itself; `shape.rows`
/// is the tree width.
///
/// Upstream: `xpu_merge_ref.zig:13  pub const served`.
pub const SERVED: [Shape; 17] = [
    Shape {
        rows: 1,
        n: WIDTH,
        k: 33,
    },
    Shape {
        rows: 16,
        n: WIDTH,
        k: 33,
    },
    Shape {
        rows: 1,
        n: WIDTH,
        k: 34,
    },
    Shape {
        rows: 16,
        n: WIDTH,
        k: 34,
    },
    Shape {
        rows: 1,
        n: WIDTH,
        k: 8193,
    },
    Shape {
        rows: 2,
        n: WIDTH,
        k: 8193,
    },
    Shape {
        rows: 4,
        n: WIDTH,
        k: 8193,
    },
    Shape {
        rows: 8,
        n: WIDTH,
        k: 8193,
    },
    Shape {
        rows: 12,
        n: WIDTH,
        k: 8193,
    },
    Shape {
        rows: 16,
        n: WIDTH,
        k: 8193,
    },
    Shape {
        rows: 1,
        n: WIDTH,
        k: 32768,
    },
    Shape {
        rows: 16,
        n: WIDTH,
        k: 32768,
    },
    Shape {
        rows: 1,
        n: WIDTH,
        k: 32769,
    },
    Shape {
        rows: 16,
        n: WIDTH,
        k: 32769,
    },
    Shape {
        rows: 1,
        n: WIDTH,
        k: 32770,
    },
    Shape {
        rows: 16,
        n: WIDTH,
        k: 32770,
    },
    Shape {
        rows: 1,
        n: WIDTH,
        k: MAX_KEYS,
    },
];

/// One add a slice for the denominator and for each output, then the exp, the
/// product and the divide.
///
/// Upstream: `xpu_merge_ref.zig:34  pub fn depth`.
pub fn depth(s: Shape) -> usize {
    2 + (s.k - 1 + s.rows).div_ceil(SPLIT)
}

/// The kernel's registration.
///
/// Upstream: `xpu_merge_ref.zig:38  pub fn spec`.
pub fn spec() -> Spec<'static> {
    Spec {
        ops: 4.0,
        replaces: Some("the attn_merge of 8a7838a65"),
        tiles: [
            Tile {
                size: 16,
                ..Tile::default()
            },
            Tile::default(),
            Tile {
                size: SPLIT,
                ..Tile::default()
            },
        ],
        ..Spec::new(
            "xpu attn_merge (16 subgroups a head)",
            Accum::F32,
            depth,
            Elem::Bf16,
            &SERVED,
        )
    }
}

/// Whether a shape is one the merge serves.
///
/// Upstream: `xpu_merge_ref.zig:51  pub fn valid`.
pub fn valid(s: Shape) -> bool {
    s.rows > 0 && s.rows <= 16 && s.n == WIDTH && s.k > 0 && s.k <= MAX_KEYS
}

/// What the slices past a row's last hold: a kernel that weighs them cannot
/// match the bytes of one that does not.
const STALE_M: f32 = 100.0;
const STALE_L: f32 = 1e6;

/// Why the fixture could not be built or used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidShape,
    ExpectedStressFixture,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidShape => "InvalidShape",
            Error::ExpectedStressFixture => "ExpectedStressFixture",
        })
    }
}

impl std::error::Error for Error {}

/// The partials of one decode step (max, sum and weighted values a slice) and
/// the tree table of its rows.
///
/// Upstream: `xpu_merge_ref.zig:60  pub const Fixture`.
pub struct Fixture {
    pub shape: Shape,
    pub pm: Vec<f32>,
    pub pl: Vec<f32>,
    pub po: Vec<f32>,
    pub tree: Vec<i32>,
    pub stress: bool,
}

impl Fixture {
    /// The partials for a shape, zeroed.
    ///
    /// Upstream: `xpu_merge_ref.zig:69  pub fn init`.
    ///
    /// # Errors
    /// [`Error::InvalidShape`] when [`valid`] refuses the shape.
    pub fn init(s: Shape) -> Result<Fixture, Error> {
        if !valid(s) {
            return Err(Error::InvalidShape);
        }
        let parts = s.rows * Q_HEADS * (s.k - 1 + s.rows).div_ceil(SPLIT);
        let mut tree = vec![0i32; s.rows * 17];
        for t in 0..s.rows {
            tree[t * 17] = (t + 1).ilog2() as i32;
        }
        Ok(Fixture {
            shape: s,
            pm: vec![0.0; parts],
            pl: vec![0.0; parts],
            po: vec![0.0; parts * HEAD_DIM],
            tree,
            stress: false,
        })
    }

    /// The slices a row can have.
    ///
    /// Upstream: `xpu_merge_ref.zig:91  pub fn slices`.
    pub fn slices(&self) -> usize {
        (self.shape.k - 1 + self.shape.rows).div_ceil(SPLIT)
    }

    /// The slices of row `t` that hold keys: the merge reads these and no
    /// others.
    ///
    /// Upstream: `xpu_merge_ref.zig:96  pub fn used`.
    pub fn used(&self, t: usize) -> usize {
        (self.shape.k - 1 + (self.tree[t * 17] & 255) as usize) / SPLIT + 1
    }

    /// Where row `t`'s head `h` slice `s` starts.
    ///
    /// Upstream: `xpu_merge_ref.zig:100  fn part`.
    fn part(&self, t: usize, h: usize, s: usize) -> usize {
        (t * Q_HEADS + h) * self.slices() + s
    }

    /// Fill every slice a row holds, and poison the ones it does not.
    ///
    /// Upstream: `xpu_merge_ref.zig:104  pub fn fill`.
    pub fn fill(&mut self, mode: Fill, seed: u64) {
        let mut rng = crate::test_rng::Rng::new(seed);
        self.stress = mode == Fill::Stress;
        self.pm.fill(STALE_M);
        self.pl.fill(STALE_L);
        self.po.fill(STALE_L);
        for t in 0..self.shape.rows {
            let u = self.used(t);
            for h in 0..Q_HEADS {
                for s in 0..u {
                    let at = self.part(t, h, s);
                    if mode == Fill::Stress {
                        self.pm[at] = 0.0;
                        self.pl[at] = 1.0;
                        let v = stress_term(self.shape.k, u, s) as f32;
                        self.po[at * HEAD_DIM..][..HEAD_DIM].fill(v);
                        continue;
                    }
                    self.pm[at] = (rng.float() * 12.0 - 6.0) as f32;
                    self.pl[at] = (1.0 + rng.float() * 39.0) as f32;
                    for x in &mut self.po[at * HEAD_DIM..][..HEAD_DIM] {
                        *x = ((rng.float() * 2.0 - 1.0) * f64::from(self.pl[at])) as f32;
                    }
                }
            }
        }
        if mode != Fill::Nonfinite {
            return;
        }
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        let at = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (4, 5)];
        for (i, p) in at.iter().enumerate() {
            if p.0 >= self.shape.rows {
                continue;
            }
            let x = self.part(p.0, p.1, 0);
            // row 4: an infinity in the last slice, in two heads; a merge
            // reading past it would weigh it by zero
            let last = self.part(p.0, p.1, self.used(p.0) - 1);
            match i {
                0 => self.pm[x] = nan,
                1 => self.po[x * HEAD_DIM + 3] = inf,
                2 => self.po[x * HEAD_DIM + 5] = -inf,
                4 => self.po[last * HEAD_DIM + 7] = inf,
                5 => self.po[last * HEAD_DIM + 9] = -inf,
                _ => self.pl[x] = nan,
            }
        }
    }

    /// The float64 merged outputs and their magnitudes.
    ///
    /// Upstream: `xpu_merge_ref.zig:156  pub fn reference`.
    pub fn reference(&self, want: &mut [f64], mag: &mut [f64]) {
        if self.stress {
            self.uniform(Accum::None, Order::Sequential, want, Some(mag));
            return;
        }
        for t in 0..self.shape.rows {
            for h in 0..Q_HEADS {
                let u = self.used(t);
                let mut top = f64::NEG_INFINITY;
                for s in 0..u {
                    let x = f64::from(self.pm[self.part(t, h, s)]);
                    if x.is_nan() || top.is_nan() {
                        top = f64::NAN;
                    } else {
                        top = top.max(x);
                    }
                }
                let mut den = 0.0;
                let at = (t * Q_HEADS + h) * HEAD_DIM;
                want[at..][..HEAD_DIM].fill(0.0);
                mag[at..][..HEAD_DIM].fill(0.0);
                for s in 0..u {
                    let p = self.part(t, h, s);
                    let w = (f64::from(self.pm[p]) - top).exp();
                    den += f64::from(self.pl[p]) * w;
                    for d in 0..HEAD_DIM {
                        let term = f64::from(self.po[p * HEAD_DIM + d]) * w;
                        want[at + d] += term;
                        mag[at + d] += term.abs();
                    }
                }
                for d in 0..HEAD_DIM {
                    want[at + d] /= den;
                    mag[at + d] /= den.abs();
                }
            }
        }
    }

    /// Stress partials have unit weights and one value for every dimension,
    /// so the merge is a sum over a count.
    ///
    /// Upstream: `xpu_merge_ref.zig:190  fn uniform`.
    fn uniform(&self, acc: Accum, order: Order, out: &mut [f64], mut mag: Option<&mut [f64]>) {
        let mut terms = vec![0.0; self.slices()];
        let ones = vec![1.0; terms.len()];
        for t in 0..self.shape.rows {
            let u = self.used(t);
            let mut magnitude = 0.0;
            for (s, v) in terms[..u].iter_mut().enumerate() {
                *v = stress_term(self.shape.k, u, s);
                magnitude += v.abs();
            }
            let value =
                rows::sum_in(acc, order, &terms[..u]) / rows::sum_in(acc, order, &ones[..u]);
            out[t * WIDTH..][..WIDTH].fill(value);
            if let Some(m) = mag.as_deref_mut() {
                m[t * WIDTH..][..WIDTH].fill(magnitude / u as f64);
            }
        }
    }

    /// The stress fixture's merged outputs through one accumulator and order.
    ///
    /// Upstream: `xpu_merge_ref.zig:209  pub fn simulate`.
    ///
    /// # Errors
    /// [`Error::ExpectedStressFixture`] when the fixture was not filled with
    /// [`Fill::Stress`].
    pub fn simulate(&self, acc: Accum, order: Order, out: &mut [f64]) -> Result<(), Error> {
        if !self.stress {
            return Err(Error::ExpectedStressFixture);
        }
        self.uniform(acc, order, out, None);
        Ok(())
    }
}

/// Slice `s` of `u`, exact in fp32 in any order: the first half adds
/// 256v + e, the second takes back all but 2048.
///
/// Upstream: `xpu_merge_ref.zig:146  fn stressTerm`.
fn stress_term(k: usize, u: usize, s: usize) -> f64 {
    let half = u / 2;
    let j = if s < half { s } else { s - half };
    let h = Wyhash::hash(k as u64, &j.to_ne_bytes());
    let x: f64 = ((1 + h % 32) * 256 + (h >> 8) % 251) as f64;
    if s < half {
        return x;
    }
    if s < 2 * half {
        return (if j < 8 { 256.0 } else { 0.0 }) - x;
    }
    0.0
}

/// Upstream: `xpu_merge_ref.zig:215  test "XPU merge: only the slices a row
/// holds count, and each row's depth sets how many"`.
#[test]
fn only_the_slices_a_row_holds_count_and_each_rows_depth_sets_how_many() {
    let f = Fixture::init(Shape {
        rows: 8,
        n: WIDTH,
        k: 33,
    })
    .unwrap();
    assert_eq!(f.slices(), 2);
    assert_eq!(f.used(0), 2);
    assert_eq!(f.used(7), 2);
    let g = Fixture::init(Shape {
        rows: 4,
        n: WIDTH,
        k: 32,
    })
    .unwrap();
    assert_eq!(g.used(0), 1);
    assert_eq!(g.used(1), 2);
    assert_eq!(g.used(3), 2);
}

/// Upstream: `xpu_merge_ref.zig:228  test "XPU merge: two slices weigh by
/// their maxima, sums and values"`.
#[test]
fn two_slices_weigh_by_their_maxima_sums_and_values() {
    let mut f = Fixture::init(Shape {
        rows: 1,
        n: WIDTH,
        k: 33,
    })
    .unwrap();
    f.fill(Fill::Random, 1);
    f.pm[0] = 0.0;
    f.pm[1] = 3f32.ln();
    f.pl[0] = 1.0;
    f.pl[1] = 2.0;
    f.po[..HEAD_DIM].fill(4.0);
    f.po[HEAD_DIM..2 * HEAD_DIM].fill(2.0);
    let mut want = [0f64; WIDTH];
    let mut mag = [0f64; WIDTH];
    f.reference(&mut want, &mut mag);
    assert!(((4.0 + 3.0 * 2.0) / (1.0 + 3.0 * 2.0) - want[0]).abs() <= 1e-6);
}

/// Upstream: `xpu_merge_ref.zig:244  test "XPU merge: nonfinite partials leave
/// finite, NaN and infinite classes"`.
#[test]
#[allow(clippy::identity_op)] // the row and head indexes keep upstream's literal pattern
fn nonfinite_partials_leave_finite_nan_and_infinite_classes() {
    use crate::contract::{Class, class_of};
    let mut f = Fixture::init(Shape {
        rows: 5,
        n: WIDTH,
        k: 33,
    })
    .unwrap();
    f.fill(Fill::Nonfinite, 0x6b63);
    let mut want = vec![0.0; 5 * WIDTH];
    let mut mag = vec![0.0; want.len()];
    f.reference(&mut want, &mut mag);
    assert_eq!(class_of(want[0]), Class::Nan);
    assert_eq!(
        class_of(want[(1 * Q_HEADS + 1) * HEAD_DIM + 3]),
        Class::PosInf
    );
    assert_eq!(
        class_of(want[(2 * Q_HEADS + 2) * HEAD_DIM + 5]),
        Class::NegInf
    );
    assert_eq!(class_of(want[(3 * Q_HEADS + 3) * HEAD_DIM]), Class::Nan);
    assert_eq!(
        class_of(want[(4 * Q_HEADS + 4) * HEAD_DIM + 7]),
        Class::PosInf
    );
    assert_eq!(
        class_of(want[(4 * Q_HEADS + 5) * HEAD_DIM + 9]),
        Class::NegInf
    );
    assert_eq!(class_of(want[(1 * Q_HEADS + 1) * HEAD_DIM]), Class::Finite);
}

/// Upstream: `xpu_merge_ref.zig:262  test "XPU merge: gate 4 distinguishes
/// both reduced accumulators in every order"`.
#[test]
fn gate_4_distinguishes_both_reduced_accumulators_in_every_order() {
    use crate::contract::bound_exact;
    for n in [32769usize, 32770, MAX_KEYS] {
        let mut f = Fixture::init(Shape {
            rows: 1,
            n: WIDTH,
            k: n,
        })
        .unwrap();
        f.fill(Fill::Stress, Wyhash::hash(0x6b63, spec().name.as_bytes()));
        let mut want = [0f64; WIDTH];
        let mut mag = [0f64; WIDTH];
        let mut got = [0f64; WIDTH];
        f.reference(&mut want, &mut mag);
        assert_eq!(2048.0 / f.used(0) as f64, want[0]);
        for order in [Order::Sequential, Order::Pairwise, Order::Strided] {
            f.simulate(Accum::F32, order, &mut got).unwrap();
            assert_eq!(&want, &got);
            for acc in [Accum::F16, Accum::Bf16] {
                f.simulate(acc, order, &mut got).unwrap();
                assert!(
                    !got[0].is_finite()
                        || (got[0] - want[0]).abs() >= 100.0 * bound_exact(&spec(), want[0])
                );
            }
        }
    }
}
