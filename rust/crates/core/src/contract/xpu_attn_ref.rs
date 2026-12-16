//! Qwen3.8-27B decode attention: independent float64 softmax over prefix keys
//! and the tree's visible ancestors.
//!
//! Port of `zig/src/core/contract/xpu_attn_ref.zig` (316 lines). The
//! allocator and its errors are gone (the fixture owns its vectors), the RNG
//! is the port's splitmix64 stand-in, and `std.hash.Wyhash` is the ported
//! [`Wyhash`].

use crate::contract::rows::{self, Fill, Order};
use crate::contract::{Accum, Elem, Shape, Spec, Tile, from_bf16, to_bf16};

pub const Q_HEADS: usize = 24;
pub const KV_HEADS: usize = 4;
pub const HEAD_DIM: usize = 256;
pub const WIDTH: usize = Q_HEADS * HEAD_DIM;
pub const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
pub const SCALE: f64 = 1.0 / 16.0;
pub const SPLIT: usize = 32;

/// `shape.k` is the root's visible key count, including itself; `shape.rows`
/// is the tree width.
///
/// Upstream: `xpu_attn_ref.zig:14  pub const served`.
pub const SERVED: [Shape; 16] = [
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
        rows: 16,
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
        rows: 1,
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
        k: 32768,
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
];

/// Sixteen lane products, four subgroup additions, online slice updates, then
/// the ordered slice merge.
///
/// Upstream: `xpu_attn_ref.zig:37  pub fn depth`.
pub fn depth(s: Shape) -> usize {
    16 + 4 + 2 * SPLIT + 2 * ((s.k + s.rows - 1).div_ceil(SPLIT))
}

/// The kernel's registration.
///
/// Upstream: `xpu_attn_ref.zig:42  pub fn spec`.
pub fn spec() -> Spec<'static> {
    Spec {
        ops: 8.0,
        replaces: Some("upstream 1a5644892 attn_decode + attn_merge"),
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
            "xpu attn_decode + attn_merge (bf16 cache, tree)",
            Accum::F32,
            depth,
            Elem::Bf16,
            &SERVED,
        )
    }
}

/// Whether a shape is one the attention serves.
///
/// Upstream: `xpu_attn_ref.zig:54  pub fn valid`.
pub fn valid(s: Shape) -> bool {
    s.rows > 0 && s.rows <= 16 && s.n == WIDTH && s.k > 0 && s.k <= 32770
}

/// A f64 rounded to the bf16 cache.
fn bf(v: f64) -> u16 {
    to_bf16(v as f32)
}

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

/// BF16 inputs and a branching binary tree, independent of the device's
/// sliced online softmax.
///
/// Upstream: `xpu_attn_ref.zig:61  pub const Fixture`.
pub struct Fixture {
    pub shape: Shape,
    pub q: Vec<u16>,
    pub k: Vec<u16>,
    pub v: Vec<u16>,
    pub tree: Vec<i32>,
    pub stress: bool,
}

impl Fixture {
    /// The inputs for a shape, zeroed, with each row's ancestor path.
    ///
    /// Upstream: `xpu_attn_ref.zig:70  pub fn init`.
    ///
    /// # Errors
    /// [`Error::InvalidShape`] when [`valid`] refuses the shape.
    pub fn init(s: Shape) -> Result<Fixture, Error> {
        if !valid(s) {
            return Err(Error::InvalidShape);
        }
        let q = vec![0; s.rows * WIDTH];
        let k = vec![0; (s.k - 1 + s.rows) * KV_WIDTH];
        let v = vec![0; k.len()];
        let mut tree = vec![0i32; s.rows * 17];
        for t in 0..s.rows {
            let mut at = t;
            let mut path = [0i32; 16];
            let mut n = 0;
            loop {
                path[n] = at as i32;
                n += 1;
                if at == 0 {
                    break;
                }
                at = (at - 1) / 2;
            }
            tree[t * 17] = (n - 1) as i32;
            for d in 0..n {
                tree[t * 17 + 1 + d] = path[n - 1 - d];
            }
        }
        Ok(Fixture {
            shape: s,
            q,
            k,
            v,
            tree,
            stress: false,
        })
    }

    /// The keys row `t` can see: the prefix plus its ancestors.
    ///
    /// Upstream: `xpu_attn_ref.zig:103  pub fn keys`.
    pub fn keys(&self, t: usize) -> usize {
        self.shape.k + (self.tree[t * 17] & 255) as usize
    }

    /// The physical key row of logical key `j` for tree row `t`.
    ///
    /// Upstream: `xpu_attn_ref.zig:107  pub fn keyRow`.
    pub fn key_row(&self, t: usize, j: usize) -> usize {
        let p0 = self.shape.k - 1;
        if j < p0 {
            j
        } else {
            p0 + self.tree[t * 17 + 1 + j - p0] as usize
        }
    }

    /// The slices a row can have.
    ///
    /// Upstream: `xpu_attn_ref.zig:112  pub fn slices`.
    pub fn slices(&self) -> usize {
        (self.shape.k - 1 + self.shape.rows).div_ceil(SPLIT)
    }

    /// Fill the inputs for a walk.
    ///
    /// Upstream: `xpu_attn_ref.zig:116  pub fn fill`.
    pub fn fill(&mut self, mode: Fill, seed: u64) {
        let mut rng = crate::test_rng::Rng::new(seed);
        self.stress = mode == Fill::Stress;
        if mode == Fill::Stress {
            self.q.fill(0);
            self.k.fill(0);
            self.v.fill(0);
            let half = self.shape.k / 2;
            for j in 0..half {
                let v = f64::from(1 + rng.less_than(64));
                self.v[j * KV_WIDTH..][..KV_WIDTH].fill(bf(v * 8.0));
                self.v[(half + j) * KV_WIDTH..][..KV_WIDTH].fill(bf((if j < 8 {
                    1.0
                } else {
                    0.0
                } - v)
                    * 8.0));
            }
            return;
        }
        for x in self.q.iter_mut() {
            *x = bf(rng.float() - 0.5);
        }
        for x in self.k.iter_mut() {
            *x = bf(rng.float() - 0.5);
        }
        for x in self.v.iter_mut() {
            *x = bf(rng.float() * 2.0 - 1.0);
        }
        if mode == Fill::Nonfinite {
            let values = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
            for (r, v) in values.iter().enumerate() {
                if r < self.shape.rows {
                    self.q[r * WIDTH + r * HEAD_DIM] = bf(*v);
                }
            }
            if self.shape.rows > 3 {
                self.q[3 * WIDTH + 3 * HEAD_DIM] = bf(f64::INFINITY);
                self.q[3 * WIDTH + 3 * HEAD_DIM + 1] = bf(f64::NEG_INFINITY);
            }
            self.v[HEAD_DIM] = bf(f64::INFINITY);
            self.v[2 * HEAD_DIM] = bf(f64::NEG_INFINITY);
            self.v[3 * HEAD_DIM] = bf(f64::NAN);
        } else {
            // The root's last key makes a lost one-key slice visible after the
            // bf16 store.
            self.v[(self.shape.k - 1) * KV_WIDTH..][..KV_WIDTH].fill(bf(32.0));
        }
    }

    /// The exact softmax over row `t`'s visible keys for query head `h`.
    ///
    /// Upstream: `xpu_attn_ref.zig:153  fn probabilities`.
    fn probabilities(&self, t: usize, h: usize, p: &mut [f64]) {
        let hk = h / (Q_HEADS / KV_HEADS);
        let mut top = f64::NEG_INFINITY;
        for (j, s) in p.iter_mut().enumerate() {
            let kr = self.key_row(t, j);
            let mut dot = 0.0;
            for d in 0..HEAD_DIM {
                dot += f64::from(from_bf16(self.q[(t * Q_HEADS + h) * HEAD_DIM + d]))
                    * f64::from(from_bf16(self.k[(kr * KV_HEADS + hk) * HEAD_DIM + d]));
            }
            *s = dot * SCALE;
            if s.is_nan() || top.is_nan() {
                top = f64::NAN;
            } else {
                top = top.max(*s);
            }
        }
        let mut den = 0.0;
        for s in p.iter_mut() {
            *s = (*s - top).exp();
            den += *s;
        }
        for s in p.iter_mut() {
            *s /= den;
        }
    }

    /// The float64 attention outputs and their magnitudes.
    ///
    /// Upstream: `xpu_attn_ref.zig:172  pub fn reference`.
    pub fn reference(&self, want: &mut [f64], mag: &mut [f64]) {
        if self.stress {
            self.uniform(Accum::None, Order::Sequential, want, Some(mag));
            return;
        }
        let mut p = vec![0.0; self.shape.k + self.shape.rows];
        for t in 0..self.shape.rows {
            for h in 0..Q_HEADS {
                let n = self.keys(t);
                self.probabilities(t, h, &mut p[..n]);
                let hk = h / (Q_HEADS / KV_HEADS);
                let at = (t * Q_HEADS + h) * HEAD_DIM;
                want[at..][..HEAD_DIM].fill(0.0);
                mag[at..][..HEAD_DIM].fill(0.0);
                for (j, prob) in p[..n].iter().enumerate() {
                    let kr = self.key_row(t, j);
                    for d in 0..HEAD_DIM {
                        let term = prob
                            * f64::from(from_bf16(self.v[(kr * KV_HEADS + hk) * HEAD_DIM + d]));
                        want[at + d] += term;
                        mag[at + d] += term.abs();
                    }
                }
            }
        }
    }

    /// Uniform stress attention has exact unit probabilities before
    /// normalization and identical value columns.
    ///
    /// Upstream: `xpu_attn_ref.zig:198  fn uniform`.
    fn uniform(&self, acc: Accum, order: Order, out: &mut [f64], mut mag: Option<&mut [f64]>) {
        let mut terms = vec![0.0; self.shape.k + self.shape.rows];
        let ones = vec![1.0; terms.len()];
        for t in 0..self.shape.rows {
            let n = self.keys(t);
            let mut magnitude = 0.0;
            for (j, v) in terms[..n].iter_mut().enumerate() {
                *v = f64::from(from_bf16(self.v[self.key_row(t, j) * KV_WIDTH]));
                magnitude += v.abs();
            }
            let den = rows::sum_in(acc, order, &ones[..n]);
            let value = rows::sum_in(acc, order, &terms[..n]) / den;
            out[t * WIDTH..][..WIDTH].fill(value);
            if let Some(m) = mag.as_deref_mut() {
                m[t * WIDTH..][..WIDTH].fill(magnitude / n as f64);
            }
        }
    }

    /// The stress fixture's outputs through one accumulator and order.
    ///
    /// Upstream: `xpu_attn_ref.zig:218  pub fn simulate`.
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

/// Upstream: `xpu_attn_ref.zig:224  test "XPU attention: tree ancestors
/// exclude siblings, and GQA maps six query heads to each KV head"`.
#[test]
fn tree_ancestors_exclude_siblings_and_gqa_maps_six_query_heads_to_each_kv_head() {
    let mut f = Fixture::init(Shape {
        rows: 4,
        n: WIDTH,
        k: 1,
    })
    .unwrap();
    f.q.fill(0);
    f.k.fill(0);
    for j in 0..4 {
        for h in 0..KV_HEADS {
            f.v[(j * KV_HEADS + h) * HEAD_DIM..][..HEAD_DIM].fill(bf((j * 4 + h) as f64));
        }
    }
    let mut want = vec![0.0; 4 * WIDTH];
    let mut mag = vec![0.0; want.len()];
    f.reference(&mut want, &mut mag);
    assert_eq!(f.key_row(3, 1), 1);
    assert_eq!(f.key_row(3, 2), 3);
    for h in 0..Q_HEADS {
        let hk: f64 = (h / 6) as f64;
        assert!((hk - want[h * HEAD_DIM]).abs() <= 1e-12);
        assert!((4.0 + hk - want[(2 * Q_HEADS + h) * HEAD_DIM]).abs() <= 1e-12);
        assert!((16.0 / 3.0 + hk - want[(3 * Q_HEADS + h) * HEAD_DIM]).abs() <= 1e-12);
    }
}

/// Upstream: `xpu_attn_ref.zig:247  test "XPU attention: scaled dot products
/// give the independent softmax of prefix and root"`.
#[test]
fn scaled_dot_products_give_the_independent_softmax_of_prefix_and_root() {
    let mut f = Fixture::init(Shape {
        rows: 1,
        n: WIDTH,
        k: 2,
    })
    .unwrap();
    f.q.fill(0);
    f.k.fill(0);
    f.v.fill(0);
    f.q[0] = bf(16.0);
    f.k[KV_WIDTH] = bf(1.0);
    f.v[KV_WIDTH..][..HEAD_DIM].fill(bf(5.0));
    let mut want = [0f64; WIDTH];
    let mut mag = [0f64; WIDTH];
    f.reference(&mut want, &mut mag);
    assert!(
        (5.0 * 1f64.exp() / (1.0 + 1f64.exp()) - want[0]).abs() <= 1e-12,
        "{}",
        want[0]
    );
    assert_eq!(want[HEAD_DIM], 2.5);
    assert_eq!(want[6 * HEAD_DIM], 0.0);
}

/// Upstream: `xpu_attn_ref.zig:264  test "XPU attention: nonfinite inputs
/// leave both finite and nonfinite reference classes"`.
#[test]
fn nonfinite_inputs_leave_both_finite_and_nonfinite_reference_classes() {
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
    let nonfinite = want.iter().filter(|v| !v.is_finite()).count();
    assert!(nonfinite > 0 && nonfinite < want.len());
    assert_eq!(class_of(want[0]), Class::Nan);
    assert_eq!(class_of(want[6 * HEAD_DIM]), Class::PosInf);
    assert_eq!(class_of(want[12 * HEAD_DIM]), Class::NegInf);
}

/// Upstream: `xpu_attn_ref.zig:283  test "XPU attention: losing the one-key
/// tail changes every bf16 output in the control's first shape"`.
#[test]
fn losing_the_one_key_tail_changes_every_bf16_output_in_the_controls_first_shape() {
    use crate::wyhash::Wyhash;
    let mut f = Fixture::init(SERVED[0]).unwrap();
    f.fill(
        Fill::Random,
        Wyhash::hash(
            0x6b63,
            b"control: xpu attention merge losing its last slice",
        ),
    );
    let mut want = [0f64; WIDTH];
    let mut mag = [0f64; WIDTH];
    let mut dropped = [0f64; WIDTH];
    f.reference(&mut want, &mut mag);
    f.shape.k -= 1;
    f.reference(&mut dropped, &mut mag);
    for (w, d) in want.iter().zip(&dropped) {
        assert_ne!(bf(*w), bf(*d));
    }
}

/// Upstream: `xpu_attn_ref.zig:296  test "XPU attention: gate 4
/// distinguishes both reduced accumulators in every order"`.
#[test]
fn gate_4_distinguishes_both_reduced_accumulators_in_every_order() {
    use crate::contract::bound_exact;
    use crate::wyhash::Wyhash;
    for n in [32769usize, 32770] {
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
        assert_eq!(64.0 / n as f64, want[0]);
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
