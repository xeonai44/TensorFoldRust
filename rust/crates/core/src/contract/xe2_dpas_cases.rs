//! Tiles of operands for the Xe2 DPAS model: hand-built adversarial cases,
//! slot sweeps and seeded random classes.
//!
//! Port of `zig/src/core/contract/xe2_dpas_cases.zig` (362 lines). The seeded
//! classes use the bit-exact [`Random`] restatement of Zig's `DefaultPrng`,
//! and `f16` halves are decoded and encoded by hand (Rust's `f16` is
//! unstable). A `Tile` is fixed-size arrays, so it is `Copy` with a written
//! `Default`.

use crate::contract::xe2_dpas::{self as dpas, Kind, half_to_f32};
use crate::contract::zig_random::Random;

/// An 8 x 16 output tile: A is 8 rows of K operands, B K rows of 16 columns,
/// C the accumulators; operands are raw bits.
///
/// Upstream: `xe2_dpas_cases.zig:8  pub const Tile`.
#[derive(Clone, Copy)]
pub struct Tile {
    pub a: [[u32; 16]; 8],
    pub b: [[u32; 16]; 16],
    pub c: [[f32; 16]; 8],
}

impl Default for Tile {
    fn default() -> Tile {
        Tile {
            a: [[0; 16]; 8],
            b: [[0; 16]; 16],
            c: [[0.0; 16]; 8],
        }
    }
}

/// A random tile's class.
///
/// Upstream: `xe2_dpas_cases.zig:10  pub const Class`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Tight,
    Mid,
    Wide,
    Subnormal,
    Ties,
    Cancel,
    Nearcancel,
}

/// The random classes a format is checked with.
///
/// Upstream: `xe2_dpas_cases.zig:13  pub fn classes`.
pub fn classes(kind: Kind) -> &'static [Class] {
    match kind {
        Kind::Bf16 => &[
            Class::Tight,
            Class::Mid,
            Class::Wide,
            Class::Subnormal,
            Class::Ties,
            Class::Cancel,
            Class::Nearcancel,
        ],
        Kind::F16 | Kind::Tf32 => &[
            Class::Tight,
            Class::Mid,
            Class::Subnormal,
            Class::Cancel,
            Class::Nearcancel,
        ],
    }
}

/// One format's operand layout as the generators read it.
///
/// Upstream: `xe2_dpas_cases.zig:20  const Layout`.
#[derive(Clone, Copy)]
struct Layout {
    mant: u8,
    exp_bits: u8,
    center: i32,
}

/// The format's layout.
///
/// Upstream: `xe2_dpas_cases.zig:22  fn layout`.
fn layout(kind: Kind) -> Layout {
    match kind {
        Kind::Bf16 => Layout {
            mant: 7,
            exp_bits: 8,
            center: 127,
        },
        Kind::F16 => Layout {
            mant: 10,
            exp_bits: 5,
            center: 15,
        },
        Kind::Tf32 => Layout {
            mant: 23,
            exp_bits: 8,
            center: 127,
        },
    }
}

/// The format's sign bit.
///
/// Upstream: `xe2_dpas_cases.zig:30  fn signBit`.
fn sign_bit(kind: Kind) -> u32 {
    let l = layout(kind);
    1 << (l.mant + l.exp_bits)
}

/// f32 to binary16 bits, to nearest even (only exactly representable inputs
/// survive `operand`'s round-trip check).
fn to_half(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let round = rem > (1 << (shift - 1)) || (rem == (1 << (shift - 1)) && half & 1 == 1);
        return sign | (half + u32::from(round)) as u16;
    }
    let half = (mant >> 13) as u16;
    let rem = mant & 0x1fff;
    let round = rem > 0x1000 || (rem == 0x1000 && half & 1 == 1);
    let mut out = (e as u16) << 10 | half;
    if round {
        out += 1; // a carry into the exponent is the next binade
    }
    sign | out
}

/// The exact value of an operand word, as the unit sees it (tf32 cut to ten
/// mantissa bits).
///
/// Upstream: `xe2_dpas_cases.zig:36  pub fn valueOf`.
pub fn value_of(kind: Kind, w: u32) -> f64 {
    match kind {
        Kind::Bf16 => f64::from(f32::from_bits(w << 16)),
        Kind::F16 => f64::from(half_to_f32(w as u16)),
        Kind::Tf32 => f64::from(f32::from_bits(w & 0xffff_e000)),
    }
}

/// `x` as an operand word when the format holds it exactly (an infinity, or
/// finite with nothing cut), else `None`.
///
/// Upstream: `xe2_dpas_cases.zig:45  pub fn operand`.
pub fn operand(kind: Kind, x: f32) -> Option<u32> {
    let w: u32 = match kind {
        Kind::Bf16 => x.to_bits() >> 16,
        Kind::F16 => u32::from(to_half(x)),
        Kind::Tf32 => x.to_bits(),
    };
    if kind == Kind::Tf32 && w & 0x1fff != 0 {
        return None;
    }
    if x.is_nan() || value_of(kind, w) != f64::from(x) {
        return None;
    }
    Some(w)
}

/// The generators' view: one RNG and the format.
///
/// Upstream: `xe2_dpas_cases.zig:56  const Rand`.
struct Rand<'r> {
    r: &'r mut Random,
    kind: Kind,
}

impl Rand<'_> {
    /// One random operand word of the format.
    ///
    /// Upstream: `xe2_dpas_cases.zig:60  fn word`.
    fn word(&mut self, spread: i32, center: i32, zero_p: f64, sub_p: f64) -> u32 {
        let l = layout(self.kind);
        let top: i32 = (1 << l.exp_bits) - 2;
        let mut e = (center + self.r.int_range_i32(-spread, spread)).clamp(0, top);
        if sub_p > 0.0 && self.r.float() < sub_p {
            e = 0;
        }
        let m = self.r.uint_less_than_u32(1 << l.mant);
        let v = (if self.r.boolean() {
            sign_bit(self.kind)
        } else {
            0
        }) | ((e as u32) << l.mant)
            | m;
        if self.r.float() < zero_p { 0 } else { v }
    }

    /// One random f32 accumulator.
    ///
    /// Upstream: `xe2_dpas_cases.zig:70  fn f32w`.
    fn f32w(&mut self, spread: i32, center: i32) -> f32 {
        let e: u32 = (center + self.r.int_range_i32(-spread, spread)).clamp(0, 254) as u32;
        let sign: u32 = if self.r.boolean() { 0x8000_0000 } else { 0 };
        f32::from_bits(sign | (e << 23) | self.r.uint_less_than_u32(1 << 23))
    }

    /// Fill A's first `k` columns.
    ///
    /// Upstream: `xe2_dpas_cases.zig:76  fn fillA`.
    fn fill_a(
        &mut self,
        t: &mut Tile,
        k: usize,
        spread: i32,
        center: i32,
        zero_p: f64,
        sub_p: f64,
    ) {
        for row in t.a.iter_mut() {
            for x in &mut row[..k] {
                *x = self.word(spread, center, zero_p, sub_p);
            }
        }
    }

    /// Fill B's first `k` rows.
    ///
    /// Upstream: `xe2_dpas_cases.zig:82  fn fillB`.
    fn fill_b(
        &mut self,
        t: &mut Tile,
        k: usize,
        spread: i32,
        center: i32,
        zero_p: f64,
        sub_p: f64,
    ) {
        for row in t.b[..k].iter_mut() {
            for x in row.iter_mut() {
                *x = self.word(spread, center, zero_p, sub_p);
            }
        }
    }

    /// Fill C.
    ///
    /// Upstream: `xe2_dpas_cases.zig:88  fn fillC`.
    fn fill_c(&mut self, t: &mut Tile, spread: i32, center: i32, zero_p: f64) {
        for row in t.c.iter_mut() {
            for x in row.iter_mut() {
                *x = if self.r.float() < zero_p {
                    0.0
                } else {
                    self.f32w(spread, center)
                };
            }
        }
    }
}

/// A tile whose products pair off to cancel; `near` sets each accumulator to
/// the negated exact sum, jittered.
///
/// Upstream: `xe2_dpas_cases.zig:96  fn cancelTile`.
fn cancel_tile(s: &mut Rand<'_>, kind: Kind, near: bool) -> Tile {
    let k = dpas::depth(kind);
    let half = k / 2;
    let mut t = Tile::default();
    let c = layout(kind).center;
    let spread = s.r.int_range_i32(2, 29);
    s.fill_a(&mut t, k, spread, c, 0.1, 0.0);
    s.fill_b(&mut t, k, spread, c, 0.1, 0.0);
    let mut perm = [0usize; 8];
    for (i, p) in perm[..half].iter_mut().enumerate() {
        *p = i;
    }
    s.r.shuffle(&mut perm[..half]);
    for i in 0..half {
        for row in t.a.iter_mut() {
            row[i + half] = row[perm[i]] ^ sign_bit(kind);
        }
        t.b[i + half] = t.b[perm[i]];
    }
    for row in t.a.iter_mut() {
        for x in &mut row[..k] {
            if s.r.float() < 0.3 {
                *x ^= s.r.uint_less_than_u32(8);
            }
        }
    }
    for m in 0..t.c.len() {
        for n in 0..t.c[m].len() {
            if !near {
                t.c[m][n] = s.f32w(10, 127);
                continue;
            }
            let mut sum: f64 = 0.0;
            for i in 0..k {
                sum += value_of(kind, t.a[m][i]) * value_of(kind, t.b[i][n]);
            }
            let mut f: f32 = -sum as f32;
            if s.r.boolean() {
                f = f32::from_bits(f.to_bits().wrapping_add(s.r.int_range_i32(-3, 3) as u32));
            }
            t.c[m][n] = if f.is_finite() { f } else { 0.0 };
        }
    }
    t
}

/// A tile of one random class with every output element an independent draw
/// of its row and column.
///
/// Upstream: `xe2_dpas_cases.zig:129  pub fn randomTile`.
pub fn random_tile(kind: Kind, class: Class, r: &mut Random) -> Tile {
    let k = dpas::depth(kind);
    let c = layout(kind).center;
    let mut s = Rand { r, kind };
    let mut t = Tile::default();
    match class {
        Class::Tight => {
            let sp: i32 = if kind == Kind::F16 { 2 } else { 3 };
            s.fill_a(&mut t, k, sp, c, 0.15, 0.0);
            s.fill_b(&mut t, k, sp, c, 0.15, 0.0);
            let spread = if kind == Kind::F16 { 8 } else { 10 };
            s.fill_c(&mut t, spread, 127, 0.0);
        }
        Class::Mid => {
            let r = &mut *s.r;
            let sp: i32 = if kind == Kind::F16 {
                r.int_range_i32(2, 11)
            } else {
                r.int_range_i32(4, 39)
            };
            s.fill_a(&mut t, k, sp, c, 0.15, 0.0);
            s.fill_b(&mut t, k, sp, c, 0.15, 0.0);
            s.fill_c(&mut t, 3 * sp, 127, 0.2);
        }
        Class::Wide => {
            s.fill_a(&mut t, k, 60, c, 0.15, 0.0);
            s.fill_b(&mut t, k, 60, c, 0.15, 0.0);
            s.fill_c(&mut t, 100, 127, 0.0);
        }
        Class::Subnormal => {
            let ca = [2i32, 5, 60, 200, 250];
            let cb = [2i32, 5, 60, 127, 200];
            let cc = [0i32, 2, 60, 127, 200];
            let small = [2i32, 4, 8, 15];
            let sub = kind == Kind::F16;
            let center = if sub {
                small[s.r.uint_less_than_usize(4)]
            } else {
                ca[s.r.uint_less_than_usize(5)]
            };
            s.fill_a(&mut t, k, 4, center, 0.15, 0.3);
            let center = if sub {
                small[s.r.uint_less_than_usize(4)]
            } else {
                cb[s.r.uint_less_than_usize(5)]
            };
            s.fill_b(&mut t, k, 4, center, 0.15, 0.3);
            let center = if sub {
                100
            } else {
                cc[s.r.uint_less_than_usize(5)]
            };
            s.fill_c(&mut t, 4, center, 0.3);
        }
        Class::Ties => {
            s.fill_a(&mut t, k, 7, 127, 0.3, 0.0);
            s.fill_b(&mut t, k, 7, 127, 0.3, 0.0);
            let drop = !((1u32 << (layout(kind).mant - 2)) - 1);
            for row in t.a.iter_mut() {
                for x in &mut row[..k] {
                    *x &= drop;
                }
            }
            for row in t.b[..k].iter_mut() {
                for x in row.iter_mut() {
                    *x &= drop;
                }
            }
            s.fill_c(&mut t, 12, 127, 0.3);
        }
        Class::Cancel => return cancel_tile(&mut s, kind, false),
        Class::Nearcancel => return cancel_tile(&mut s, kind, true),
    }
    t
}

/// A tile whose 128 outputs are one case: row 0 of A, column 0 of B and
/// C[0][0] copied to every row and column.
///
/// Upstream: `xe2_dpas_cases.zig:181  fn replicate`.
fn replicate(a: &[u32], b: &[u32], acc: f32) -> Tile {
    let mut t = Tile::default();
    for row in t.a.iter_mut() {
        row[..a.len()].copy_from_slice(a);
    }
    for (k, x) in b.iter().enumerate() {
        t.b[k] = [*x; 16];
    }
    t.c = [[acc; 16]; 8];
    t
}

/// A pair of operand values.
///
/// Upstream: `xe2_dpas_cases.zig:189  const P`.
pub type P = [f32; 2];

/// One hand-built case: operand pairs and the accumulator.
///
/// Upstream: `xe2_dpas_cases.zig:190  const Case`.
pub struct Case {
    pub pairs: &'static [P],
    pub acc: f32,
}

/// 2^e as f32, subnormals included (upstream's comptime `u`).
///
/// Upstream: `xe2_dpas_cases.zig:192  fn u`.
pub const fn u(e: i32) -> f32 {
    if e >= -126 {
        return f32::from_bits(((e + 127) as u32) << 23);
    }
    f32::from_bits(1u32 << (e + 149))
}

/// Hand-built cases, each aimed at one rule of the model; the host test
/// requires each to catch a planted fault.
///
/// Upstream: `xe2_dpas_cases.zig:198  pub const handmade`.
pub const HANDMADE: &[Case] = &[
    Case {
        pairs: &[[u(-12), u(-12)], [u(-12), u(-12)]],
        acc: 1.0,
    },
    Case {
        pairs: &[[u(-12), u(-12)], [u(-14), u(-9)]],
        acc: 1.0,
    },
    Case {
        pairs: &[[u(-12), u(-12)], [u(-12), u(-12)], [u(-13), u(-13)]],
        acc: 1.0,
    },
    Case {
        pairs: &[[u(-12), u(-12)]],
        acc: 1.0,
    },
    Case {
        pairs: &[[u(-12), u(-12)]],
        acc: 1.0 + u(-23),
    },
    Case {
        pairs: &[[u(-12), -u(-12)]],
        acc: 1.0 + u(-23),
    },
    Case {
        pairs: &[[u(-13), -u(-13)]],
        acc: 1.0,
    },
    Case {
        pairs: &[[1.0, 1.0], [-u(-14), u(-14)]],
        acc: 0.0,
    },
    Case {
        pairs: &[[1.0, 1.0], [-u(-14), u(-14)], [-u(-14), u(-14)]],
        acc: 0.0,
    },
    Case {
        pairs: &[
            [1.0, 1.0],
            [-1.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [u(-14), -u(-14)],
        ],
        acc: 0.0,
    },
    Case {
        pairs: &[
            [1024.0, 1.0],
            [-1016.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [u(-10), u(-11)],
            [u(-11), u(-11)],
        ],
        acc: 0.0,
    },
    Case {
        pairs: &[
            [1024.0, 1.0],
            [-1016.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [-u(-10), u(-11)],
            [-u(-11), u(-11)],
        ],
        acc: 0.0,
    },
    Case {
        pairs: &[[u(-60), 1.0]],
        acc: -1.0,
    },
    Case {
        pairs: &[[u(60), u(60)]],
        acc: 3.4028235e38,
    },
    Case {
        pairs: &[[u(-80), -u(-80)]],
        acc: 0.0,
    },
    Case {
        pairs: &[[u(-70), -u(-70)]],
        acc: 0.0,
    },
    Case {
        pairs: &[[u(-70), -u(-70)]],
        acc: -u(-130),
    },
    Case {
        pairs: &[[0.0, 1.0]],
        acc: u(-130),
    },
    // a subnormal product keys the window (field exponent, or f16's own); it
    // floors or keeps the other's half-ulp tail
    Case {
        pairs: &[[u(-133), u(100)], [1.125 * u(-30), u(-27)]],
        acc: 0.0,
    },
    Case {
        pairs: &[[u(-136), u(100)], [1.125 * u(-30), u(-30)]],
        acc: 0.0,
    },
    Case {
        pairs: &[[u(-24), u(15)], [1.125 * u(-14), u(-19)]],
        acc: 0.0,
    },
    Case {
        pairs: &[[1.9921875, 1.9921875], [-1.9921875, 1.9921875]],
        acc: u(-30),
    },
    Case {
        pairs: &[[1.9921875, 1.9921875], [u(-14), u(-14)], [u(-14), u(-14)]],
        acc: -4.0,
    },
];

/// The `i`-th hand-built case as a tile of `kind`, or `None` when the format
/// cannot hold its values.
///
/// Upstream: `xe2_dpas_cases.zig:226  pub fn handmadeTile`.
pub fn handmade_tile(kind: Kind, i: usize) -> Option<Tile> {
    let case = &HANDMADE[i];
    let mut a = [0u32; 16];
    let mut b = [0u32; 16];
    for (k, p) in case.pairs.iter().enumerate() {
        a[k] = operand(kind, p[0])?;
        b[k] = operand(kind, p[1])?;
    }
    let k = dpas::depth(kind);
    Some(replicate(&a[..k], &b[..k], case.acc))
}

/// The count of slot-sweep tiles: one large term at slot i and two small ones
/// at the slots j < l, all distinct.
///
/// Upstream: `xe2_dpas_cases.zig:238  pub fn sweepCount`.
pub fn sweep_count(kind: Kind) -> usize {
    let k = dpas::depth(kind);
    k * (k - 1) * (k - 2) / 2
}

/// Sweep tile `n`: 1 and two products 2^-25 + 0.75 x 2^-27 (1.0 if floored
/// beside the 1, 1 + 2^-23 if summed first).
///
/// Upstream: `xe2_dpas_cases.zig:244  pub fn sweepTile`.
pub fn sweep_tile(kind: Kind, n: usize, negative: bool) -> Tile {
    let k = dpas::depth(kind);
    let mut at = 0;
    for i in 0..k {
        for j in 0..k {
            for l in j + 1..k {
                if i == j || i == l {
                    continue;
                }
                if at == n {
                    let mut a = [0u32; 16];
                    let mut b = [0u32; 16];
                    let small: f32 = 1.1875 * u(-12);
                    a[i] = operand(kind, 1.0).unwrap();
                    b[i] = operand(kind, 1.0).unwrap();
                    for x in [j, l] {
                        a[x] = operand(kind, if negative { -small } else { small }).unwrap();
                        b[x] = operand(kind, u(-13)).unwrap();
                    }
                    return replicate(&a[..k], &b[..k], 0.0);
                }
                at += 1;
            }
        }
    }
    unreachable!()
}

/// Operand sets outside the finite model, as raw words (tf32 as f32 bits):
/// NaNs, infinities, inf x 0, overflow.
///
/// Upstream: `xe2_dpas_cases.zig:267  pub const Special`.
pub struct Special {
    pub kind: Kind,
    pub a: &'static [u32],
    pub b: &'static [u32],
    pub acc: u32,
}

pub const SPECIALS: &[Special] = &[
    Special {
        kind: Kind::Bf16,
        a: &[0x3f80],
        b: &[0x3f80],
        acc: 0x7f80_0000,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0x3f80],
        b: &[0x3f80],
        acc: 0xff80_0000,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0x3f80],
        b: &[0x3f80],
        acc: 0x7fa1_2345,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0],
        b: &[0],
        acc: 0x7f80_0000,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0xff7f, 0xff7f],
        b: &[0x7f7f, 0x7f7f],
        acc: 0x7f80_0000,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0x7f7f, 0x7f7f],
        b: &[0x7f7f, 0x7f7f],
        acc: 0xff7f_ffff,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0x7f7f, 0, 0, 0, 0xff7f],
        b: &[0x7f7f, 0, 0, 0, 0x7f7f],
        acc: 0x3f80_0000,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0x7f80],
        b: &[0x3f80],
        acc: 0,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0x7f80],
        b: &[0x0001],
        acc: 0,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0x7f80],
        b: &[0x8000],
        acc: 0,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0x7f80, 0xff80],
        b: &[0x3f80, 0x3f80],
        acc: 0,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0x7f80],
        b: &[0x3f80],
        acc: 0xff80_0000,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0xff80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x7f80],
        b: &[0x3f80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3f80],
        acc: 0,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0x7f80, 0xff7f],
        b: &[0x3f80, 0x7f7f],
        acc: 0,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0x7f81],
        b: &[0x3f80],
        acc: 0,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0xffa5],
        b: &[0x3f80],
        acc: 0x3f80_0000,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x7fc0],
        b: &[0],
        acc: 0x3f80_0000,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0x8000],
        b: &[0x3f80],
        acc: 0x8000_0000,
    },
    Special {
        kind: Kind::Bf16,
        a: &[0x8000; 16],
        b: &[0x3f80; 16],
        acc: 0x8000_0000,
    },
    Special {
        kind: Kind::F16,
        a: &[0x8000; 16],
        b: &[0x3c00; 16],
        acc: 0x8000_0000,
    },
    Special {
        kind: Kind::Tf32,
        a: &[0x8000_0000; 8],
        b: &[0x3f80_0000; 8],
        acc: 0x8000_0000,
    },
    Special {
        kind: Kind::F16,
        a: &[0x3c00],
        b: &[0x3c00],
        acc: 0x7f80_0000,
    },
    Special {
        kind: Kind::F16,
        a: &[0x3c00],
        b: &[0x3c00],
        acc: 0x7fa1_2345,
    },
    Special {
        kind: Kind::F16,
        a: &[0x7c00],
        b: &[0x0001],
        acc: 0,
    },
    Special {
        kind: Kind::F16,
        a: &[0x7c00],
        b: &[0],
        acc: 0,
    },
    Special {
        kind: Kind::F16,
        a: &[0xfc00],
        b: &[0x3c00],
        acc: 0xff80_0000,
    },
    Special {
        kind: Kind::F16,
        a: &[0x7c01],
        b: &[0x3c00],
        acc: 0,
    },
    Special {
        kind: Kind::Tf32,
        a: &[0x3f80_0000],
        b: &[0x3f80_0000],
        acc: 0x7f80_0000,
    },
    Special {
        kind: Kind::Tf32,
        a: &[0x3f80_0000],
        b: &[0x3f80_0000],
        acc: 0x7fa1_2345,
    },
    Special {
        kind: Kind::Tf32,
        a: &[0x7f80_0000],
        b: &[0x0000_2000],
        acc: 0,
    },
    Special {
        kind: Kind::Tf32,
        a: &[0x7f80_0000],
        b: &[0x0000_1fff],
        acc: 0,
    },
    Special {
        kind: Kind::Tf32,
        a: &[0x7f80_0001],
        b: &[0x3f80_0000],
        acc: 0,
    },
    Special {
        kind: Kind::Tf32,
        a: &[0x7fa0_2000],
        b: &[0x3f80_0000],
        acc: 0,
    },
    Special {
        kind: Kind::Tf32,
        a: &[0x3f80_0000],
        b: &[0x0000_1fff],
        acc: 0x8000_0000,
    },
    Special {
        kind: Kind::Tf32,
        a: &[0x7f7f_e000, 0x7f7f_e000],
        b: &[0x7f7f_e000, 0x7f7f_e000],
        acc: 0,
    },
];

/// The `i`-th special case as a tile, or `None` when it is another format's.
///
/// Upstream: `xe2_dpas_cases.zig:308  pub fn specialTile`.
pub fn special_tile(kind: Kind, i: usize) -> Option<Tile> {
    let c = &SPECIALS[i];
    if c.kind != kind {
        return None;
    }
    let mut a = [0u32; 16];
    let mut b = [0u32; 16];
    a[..c.a.len()].copy_from_slice(c.a);
    b[..c.b.len()].copy_from_slice(c.b);
    let k = dpas::depth(kind);
    Some(replicate(&a[..k], &b[..k], f32::from_bits(c.acc)))
}

/// The corpus in four parts: hand-built cases, the special values, the slot
/// sweep and the seeded random classes.
///
/// Upstream: `xe2_dpas_cases.zig:319  pub const Part`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Handmade,
    Special,
    Sweep,
    Random,
}

/// The tiles of one part for `kind`; `per_class` random tiles of each class
/// from `seed`.
///
/// Upstream: `xe2_dpas_cases.zig:322  pub fn tiles`.
pub fn tiles(kind: Kind, part: Part, seed: u64, per_class: usize) -> Vec<Tile> {
    let mut list = Vec::new();
    match part {
        Part::Handmade => {
            for i in 0..HANDMADE.len() {
                if let Some(t) = handmade_tile(kind, i) {
                    list.push(t);
                }
            }
        }
        Part::Special => {
            for i in 0..SPECIALS.len() {
                if let Some(t) = special_tile(kind, i) {
                    list.push(t);
                }
            }
        }
        Part::Sweep => {
            for neg in [false, true] {
                for n in 0..sweep_count(kind) {
                    list.push(sweep_tile(kind, n, neg));
                }
            }
        }
        Part::Random => {
            for class in classes(kind) {
                let mut prng = Random::new(seed ^ ((kind as u64) << 8) ^ (*class as u64));
                for _ in 0..per_class {
                    list.push(random_tile(kind, *class, &mut prng));
                }
            }
        }
    }
    list
}

/// The faults a part must catch on every format, the rules its cases aim at;
/// the random classes have none of their own.
///
/// Upstream: `xe2_dpas_cases.zig:338  pub fn required`.
pub fn required(part: Part) -> &'static [dpas::Fault] {
    use dpas::Fault::*;
    match part {
        Part::Handmade => &[
            Window26,
            Window28,
            Reverse,
            Truncate,
            AccFirst,
            NormaliseFlip,
            NoReset,
            Renormalise,
            TowardZero,
            TiesAway,
            Flush,
            Chain,
            Exact,
        ],
        Part::Special => &[NanPositive, IeeeZero],
        Part::Sweep => &[Window26, Window28, GroupHalf, GroupDouble, Reverse],
        Part::Random => &[],
    }
}

/// The outputs of tile `i` of `part` that the vectors file records: one of a
/// replicated tile, two of a random one.
///
/// Upstream: `xe2_dpas_cases.zig:348  pub fn recorded`.
pub fn recorded(part: Part, i: usize) -> &'static [[usize; 2]] {
    match part {
        Part::Handmade | Part::Special => &[[0, 0]],
        Part::Sweep => {
            if i % 32 == 0 {
                &[[0, 0]]
            } else {
                &[]
            }
        }
        Part::Random => &[[0, 0], [5, 9]],
    }
}

/// Operand words of output (m, n) of `t`: row m of A and column n of B.
///
/// Upstream: `xe2_dpas_cases.zig:357  pub fn operands`.
pub fn operands(kind: Kind, t: &Tile, m: usize, n: usize, a: &mut [u32; 16], b: &mut [u32; 16]) {
    for i in 0..dpas::depth(kind) {
        a[i] = t.a[m][i];
        b[i] = t.b[i][n];
    }
}
