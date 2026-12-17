//! Intel Xe2 DPAS (bf16, f16, tf32) as a host function: a windowed fixed-point
//! sum of products, the accumulator last.
//!
//! Port of `zig/src/core/contract/xe2_dpas.zig` (319 lines). Two Zig types
//! have no stable Rust equivalent: `i1024` (the exact model's accumulator) is
//! the private sign-magnitude [`Wide`] here, and `f16` is decoded to `f32`.

/// The operand formats one DPAS call takes.
///
/// Upstream: `xe2_dpas.zig:4  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Bf16,
    F16,
    Tf32,
}

/// Why a DPAS call was refused.
///
/// Upstream: `xe2_dpas.zig:6  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadLength,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadLength")
    }
}

impl std::error::Error for Error {}

/// Bits of the window below the largest product exponent that a group's
/// products keep.
///
/// Upstream: `xe2_dpas.zig:9  pub const window`.
pub const WINDOW: u8 = 27;

/// Every NaN result, whatever NaNs went in: the sign set, quiet, no payload.
///
/// Upstream: `xe2_dpas.zig:12  pub const nan`.
pub const NAN: u32 = 0xffc0_0000;

/// The rules of one DPAS call: `DEFAULT` is the card's; each other value is a
/// planted fault (`faulty`).
///
/// Upstream: `xe2_dpas.zig:15  pub const Model`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Model {
    pub window: u8,
    /// products a group sums; None: the format's, 4 for bf16 and f16, 2 for tf32
    pub group: Option<usize>,
    /// groups taken from the last slot down instead of the first up
    pub reverse: bool,
    /// products and the running sum floored into the window; false: cut toward zero
    pub floor: bool,
    /// the accumulator added after the groups with the one rounding; false: it enters the window first
    pub acc_last: bool,
    /// subnormal operands normalised for the window exponent; None: the format's, f16 only
    pub normalise: Option<bool>,
    /// a running sum that cancels to zero restarts the window at the next group; false: it keeps its exponent
    pub reset: bool,
    /// true: after a partial cancellation the window narrows to the running sum's own exponent
    pub renormalise: bool,
    /// the result rounded to nearest even; false: toward zero, overflow to the largest finite
    pub nearest: bool,
    /// true: a result below the smallest normal is a zero of its sign
    pub flush: bool,
    /// true: tf32 operands rounded to nearest even instead of cut to ten mantissa bits
    pub tf32_nearest: bool,
    /// false: a NaN result is the positive quiet NaN
    pub nan_negative: bool,
    /// true: a tie of the final rounding goes away from zero
    pub ties_away: bool,
    /// true: a zero result takes IEEE's sign (-0 when every term is a negative zero); the card's is +0
    pub ieee_zero: bool,
    /// true: the products added one at a time into the accumulator by fused f32 multiply-adds, in slot order
    pub chain: bool,
    /// true: the products and the accumulator summed exactly, rounded once
    pub exact: bool,
}

impl Model {
    /// The card's model, usable in constants.
    pub const DEFAULT: Model = Model {
        window: WINDOW,
        group: None,
        reverse: false,
        floor: true,
        acc_last: true,
        normalise: None,
        reset: true,
        renormalise: false,
        nearest: true,
        flush: false,
        tf32_nearest: false,
        nan_negative: true,
        ties_away: false,
        ieee_zero: false,
        chain: false,
        exact: false,
    };
}

impl Default for Model {
    fn default() -> Model {
        Model::DEFAULT
    }
}

/// The card's model.
///
/// Upstream: `xe2_dpas.zig:49  pub const measured`.
pub const MEASURED: Model = Model::DEFAULT;

/// One format's bit layout.
///
/// Upstream: `xe2_dpas.zig:51  const Fmt`.
#[derive(Clone, Copy, Debug)]
struct Fmt {
    mant: u8,
    exp_bits: u8,
    bias: i32,
    k: usize,
    group: usize,
    normalise: bool,
}

/// The format's layout.
///
/// Upstream: `xe2_dpas.zig:53  fn fmt`.
fn fmt(kind: Kind) -> Fmt {
    match kind {
        Kind::Bf16 => Fmt {
            mant: 7,
            exp_bits: 8,
            bias: 127,
            k: 16,
            group: 4,
            normalise: false,
        },
        Kind::F16 => Fmt {
            mant: 10,
            exp_bits: 5,
            bias: 15,
            k: 16,
            group: 4,
            normalise: true,
        },
        Kind::Tf32 => Fmt {
            mant: 10,
            exp_bits: 8,
            bias: 127,
            k: 8,
            group: 2,
            normalise: false,
        },
    }
}

/// Products one DPAS call sums (the reduction depth of one instruction).
///
/// Upstream: `xe2_dpas.zig:62  pub fn depth`.
pub fn depth(kind: Kind) -> usize {
    fmt(kind).k
}

/// Products a group of `kind` sums before the window moves on.
///
/// Upstream: `xe2_dpas.zig:67  pub fn group`.
pub fn group(kind: Kind) -> usize {
    fmt(kind).group
}

/// A planted fault: one rule of the model changed to a plausible other
/// hardware's.
///
/// Upstream: `xe2_dpas.zig:72  pub const Fault`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    Window26,
    Window28,
    GroupHalf,
    GroupDouble,
    Reverse,
    Truncate,
    AccFirst,
    NormaliseFlip,
    NoReset,
    Renormalise,
    TowardZero,
    TiesAway,
    Flush,
    IeeeZero,
    Tf32Nearest,
    NanPositive,
    Chain,
    Exact,
}

/// The model with `fault` planted, or `None` when the fault does not apply to
/// `kind` (`Tf32Nearest` outside tf32).
///
/// Upstream: `xe2_dpas.zig:75  pub fn faulty`.
pub fn faulty(kind: Kind, fault: Fault) -> Option<Model> {
    let f = fmt(kind);
    Some(match fault {
        Fault::Window26 => Model {
            window: 26,
            ..Model::default()
        },
        Fault::Window28 => Model {
            window: 28,
            ..Model::default()
        },
        Fault::GroupHalf => Model {
            group: Some(f.group / 2),
            ..Model::default()
        },
        Fault::GroupDouble => Model {
            group: Some(f.group * 2),
            ..Model::default()
        },
        Fault::Reverse => Model {
            reverse: true,
            ..Model::default()
        },
        Fault::Truncate => Model {
            floor: false,
            ..Model::default()
        },
        Fault::AccFirst => Model {
            acc_last: false,
            ..Model::default()
        },
        Fault::NormaliseFlip => Model {
            normalise: Some(!f.normalise),
            ..Model::default()
        },
        Fault::NoReset => Model {
            reset: false,
            ..Model::default()
        },
        Fault::Renormalise => Model {
            renormalise: true,
            ..Model::default()
        },
        Fault::TowardZero => Model {
            nearest: false,
            ..Model::default()
        },
        Fault::TiesAway => Model {
            ties_away: true,
            ..Model::default()
        },
        Fault::Flush => Model {
            flush: true,
            ..Model::default()
        },
        Fault::IeeeZero => Model {
            ieee_zero: true,
            ..Model::default()
        },
        Fault::Tf32Nearest => {
            if kind != Kind::Tf32 {
                return None;
            }
            Model {
                tf32_nearest: true,
                ..Model::default()
            }
        }
        Fault::NanPositive => Model {
            nan_negative: false,
            ..Model::default()
        },
        Fault::Chain => Model {
            chain: true,
            ..Model::default()
        },
        Fault::Exact => Model {
            exact: true,
            ..Model::default()
        },
    })
}

/// An operand word as the unit reads it: bf16 and f16 as they are, a tf32
/// operand's f32 bits cut to ten mantissa bits.
///
/// Upstream: `xe2_dpas.zig:100  fn decode`.
fn decode(kind: Kind, model: &Model, w: u32) -> u32 {
    if kind != Kind::Tf32 {
        return w;
    }
    if !model.tf32_nearest || ((w >> 23) & 255) == 255 {
        return w >> 13;
    }
    let low = w & 0x1fff;
    let mut q = w >> 13;
    if low > 0x1000 || (low == 0x1000 && q & 1 == 1) {
        q += 1; // a carry into the exponent is the next binade
    }
    q
}

/// An operand's class.
///
/// Upstream: `xe2_dpas.zig:109  const Class`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Zero,
    Finite,
    Inf,
    Nan,
}

/// The word's class under the format.
///
/// Upstream: `xe2_dpas.zig:111  fn classOf`.
fn class_of(f: Fmt, w: u32) -> Class {
    let e = (w >> f.mant) & ((1u32 << f.exp_bits) - 1);
    let m = w & ((1u32 << f.mant) - 1);
    if e == (1u32 << f.exp_bits) - 1 {
        return if m == 0 { Class::Inf } else { Class::Nan };
    }
    if e == 0 && m == 0 {
        Class::Zero
    } else {
        Class::Finite
    }
}

/// The word's sign bit.
///
/// Upstream: `xe2_dpas.zig:118  fn negative`.
fn negative(f: Fmt, w: u32) -> bool {
    (w >> (f.mant + f.exp_bits)) & 1 == 1
}

/// One operand pair's finite product.
///
/// Upstream: `xe2_dpas.zig:122  const Product`.
#[derive(Clone, Copy, Debug)]
struct Product {
    nz: bool,
    neg: bool,
    m: i64,
    e: i32,
    ew: i32,
}

/// The index of `x`'s most significant set bit.
///
/// Upstream: `xe2_dpas.zig:124  fn msb`.
fn msb(x: i64) -> i32 {
    63 - (x as u64).leading_zeros() as i32
}

/// A finite product: its integer mantissa `m`, its value m * 2^(e - 2 mant),
/// `ew` the exponent its window keys on.
///
/// Upstream: `xe2_dpas.zig:129  fn product`.
fn product(f: Fmt, normalise: bool, ua: u32, ub: u32) -> Product {
    let exp_mask: u32 = (1u32 << f.exp_bits) - 1;
    let man_mask: u32 = (1u32 << f.mant) - 1;
    let ea = (ua >> f.mant) & exp_mask;
    let eb = (ub >> f.mant) & exp_mask;
    let mut ma: i64 = i64::from(ua & man_mask);
    let mut mb: i64 = i64::from(ub & man_mask);
    if ea != 0 {
        ma |= 1i64 << f.mant;
    }
    if eb != 0 {
        mb |= 1i64 << f.mant;
    }
    let fa: i32 = (ea as i32).max(1);
    let fb: i32 = (eb as i32).max(1);
    let e = fa + fb - 2 * f.bias;
    let mut ew = e;
    if normalise {
        let la: i32 = if ea != 0 {
            ea as i32
        } else if ma != 0 {
            1 - (i32::from(f.mant) - msb(ma))
        } else {
            1
        };
        let lb: i32 = if eb != 0 {
            eb as i32
        } else if mb != 0 {
            1 - (i32::from(f.mant) - msb(mb))
        } else {
            1
        };
        ew = la + lb - 2 * f.bias;
    }
    Product {
        nz: ma != 0 && mb != 0,
        neg: negative(f, ua) != negative(f, ub),
        m: ma * mb,
        e,
        ew,
    }
}

/// `v` shifted right by `n` bits, floored (two's complement) or cut toward
/// zero.
///
/// Upstream: `xe2_dpas.zig:151  fn shiftDown`.
fn shift_down(v: i64, n: i32, floor: bool) -> i64 {
    if !floor && v < 0 {
        return -shift_down(-v, n, true);
    }
    if n >= 63 {
        return if v < 0 { -1 } else { 0 };
    }
    v >> n
}

/// An integer the rounding reads.
trait Roundable: Copy {
    const BITS: i32;
    fn is_zero(self) -> bool;
    fn is_negative(self) -> bool;
    /// The unsigned magnitude.
    fn magnitude(self) -> u128;
}

impl Roundable for i64 {
    const BITS: i32 = 64;
    fn is_zero(self) -> bool {
        self == 0
    }
    fn is_negative(self) -> bool {
        self < 0
    }
    fn magnitude(self) -> u128 {
        u128::from(self.unsigned_abs())
    }
}

impl Roundable for i128 {
    const BITS: i32 = 128;
    fn is_zero(self) -> bool {
        self == 0
    }
    fn is_negative(self) -> bool {
        self < 0
    }
    fn magnitude(self) -> u128 {
        self.unsigned_abs()
    }
}

/// `x * 2^n`, exactly as `std.math.ldexp`.
fn ldexp(x: f64, n: i32) -> f64 {
    x * 2f64.powi(n)
}

/// `v * 2^lo` as an f32: gradual underflow, signed zeros kept, to nearest even
/// or toward zero as `model` says.
///
/// Upstream: `xe2_dpas.zig:158  fn round`.
fn round<T: Roundable>(v: T, lo: i32, model: &Model) -> f32 {
    if v.is_zero() {
        return 0.0;
    }
    let neg = v.is_negative();
    let a = v.magnitude();
    let n: i32 = 128 - a.leading_zeros() as i32;
    let top = n - 1 + lo;
    if model.flush && top < -126 {
        return if neg { -0.0 } else { 0.0 };
    }
    let ulp: i32 = if top < -126 { -149 } else { top - 23 };
    let sh = ulp - lo;
    if sh >= T::BITS {
        return if neg { -0.0 } else { 0.0 }; // under half the smallest subnormal
    }
    let m: u128 = if sh <= 0 {
        a << ((-sh) as u32)
    } else {
        let s = sh as u32;
        let mut q = a >> s;
        let rem = a & ((1u128 << s) - 1);
        let half = 1u128 << (s - 1);
        if model.nearest && (rem > half || (rem == half && (model.ties_away || q & 1 == 1))) {
            q += 1;
        }
        q
    };
    let mut d = ldexp(m as f64, ulp); // m: 24 bits, 25 on a carry
    if d >= 2f64.powi(128) {
        d = if model.nearest {
            f64::INFINITY
        } else {
            f64::from(f32::MAX)
        };
    }
    let f = d as f32;
    if neg { -f } else { f }
}

/// The exact model's accumulator: a sign and sixteen little-endian magnitude
/// limbs. Zig's `i1024` has no Rust equivalent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Wide {
    neg: bool,
    mag: [u64; 16],
}

impl Wide {
    /// `v * 2^sh` for a non-negative `sh`.
    fn shifted(v: i64, sh: i32) -> Wide {
        let neg = v < 0;
        let a = u128::from(v.unsigned_abs());
        let sh = sh as u32;
        let limb = (sh / 64) as usize;
        let bits = sh % 64;
        let mut mag = [0u64; 16];
        mag[limb] = (a as u64) << bits;
        if bits > 0 && limb + 1 < 16 {
            mag[limb + 1] = (a as u64) >> (64 - bits);
        }
        Wide { neg, mag }
    }

    /// Signed addition.
    fn add_assign(&mut self, other: Wide) {
        if other.mag.iter().all(|l| *l == 0) {
            return;
        }
        if self.mag.iter().all(|l| *l == 0) {
            *self = other;
            return;
        }
        if self.neg == other.neg {
            let mut carry = 0u128;
            for i in 0..16 {
                let s = u128::from(self.mag[i]) + u128::from(other.mag[i]) + carry;
                self.mag[i] = s as u64;
                carry = s >> 64;
            }
        } else if mag_cmp(&self.mag, &other.mag) == std::cmp::Ordering::Less {
            self.mag = mag_sub(&other.mag, &self.mag);
            self.neg = other.neg;
        } else {
            self.mag = mag_sub(&self.mag, &other.mag);
        }
    }

    fn is_zero(&self) -> bool {
        self.mag.iter().all(|l| *l == 0)
    }
}

/// Magnitude comparison, most significant limb first.
fn mag_cmp(a: &[u64; 16], b: &[u64; 16]) -> std::cmp::Ordering {
    for i in (0..16).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    std::cmp::Ordering::Equal
}

/// `a - b` for `a >= b`.
fn mag_sub(a: &[u64; 16], b: &[u64; 16]) -> [u64; 16] {
    let mut out = [0u64; 16];
    let mut borrow = 0i128;
    for i in 0..16 {
        let d = i128::from(a[i]) - i128::from(b[i]) - borrow;
        out[i] = d as u64;
        borrow = if d < 0 { 1 } else { 0 };
    }
    out
}

/// The magnitude's bit length.
fn mag_bits(a: &[u64; 16]) -> i32 {
    for i in (0..16).rev() {
        if a[i] != 0 {
            return i as i32 * 64 + (64 - a[i].leading_zeros() as i32);
        }
    }
    0
}

/// The magnitude shifted left.
fn mag_shl(a: &[u64; 16], n: u32) -> [u64; 16] {
    let mut out = [0u64; 16];
    let limb = (n / 64) as usize;
    let bits = n % 64;
    for i in (0..16).rev() {
        if i < limb {
            continue;
        }
        let j = i - limb;
        out[i] = a[j] << bits;
        if bits > 0 && j > 0 {
            out[i] |= a[j - 1] >> (64 - bits);
        }
    }
    out
}

/// The magnitude shifted right.
fn mag_shr(a: &[u64; 16], n: u32) -> [u64; 16] {
    let mut out = [0u64; 16];
    let limb = (n / 64) as usize;
    let bits = n % 64;
    for (i, o) in out.iter_mut().enumerate() {
        let j = i + limb;
        if j >= 16 {
            break;
        }
        *o = a[j] >> bits;
        if bits > 0 && j + 1 < 16 {
            *o |= a[j + 1] << (64 - bits);
        }
    }
    out
}

/// Bit `pos` of the magnitude.
fn mag_bit(a: &[u64; 16], pos: u32) -> bool {
    let limb = (pos / 64) as usize;
    if limb >= 16 {
        return false;
    }
    (a[limb] >> (pos % 64)) & 1 == 1
}

/// Whether any bit below `pos` is set.
fn mag_any_below(a: &[u64; 16], pos: u32) -> bool {
    let limb = (pos / 64) as usize;
    for l in &a[..limb.min(16)] {
        if *l != 0 {
            return true;
        }
    }
    if limb >= 16 {
        return true;
    }
    let bits = pos % 64;
    bits > 0 && a[limb] & ((1u64 << bits) - 1) != 0
}

/// The magnitude's low 128 bits.
fn mag_low(a: &[u64; 16]) -> u128 {
    u128::from(a[0]) | (u128::from(a[1]) << 64)
}

/// [`round`] over the exact accumulator; it is at most 25 significant bits by construction.
fn round_wide(s: Wide, lo: i32, model: &Model) -> f32 {
    if s.is_zero() {
        return 0.0;
    }
    let neg = s.neg;
    let a = s.mag;
    let n = mag_bits(&a);
    let top = n - 1 + lo;
    if model.flush && top < -126 {
        return if neg { -0.0 } else { 0.0 };
    }
    let ulp: i32 = if top < -126 { -149 } else { top - 23 };
    let sh = ulp - lo;
    if sh >= 1024 {
        return if neg { -0.0 } else { 0.0 };
    }
    let m: u128 = if sh <= 0 {
        mag_low(&mag_shl(&a, (-sh) as u32))
    } else {
        let sh = sh as u32;
        let mut q = mag_low(&mag_shr(&a, sh));
        let half_set = mag_bit(&a, sh - 1);
        let low_set = mag_any_below(&a, sh - 1);
        if model.nearest
            && (half_set && low_set || half_set && !low_set && (model.ties_away || q & 1 == 1))
        {
            q += 1;
        }
        q
    };
    let mut d = ldexp(m as f64, ulp);
    if d >= 2f64.powi(128) {
        d = if model.nearest {
            f64::INFINITY
        } else {
            f64::from(f32::MAX)
        };
    }
    let f = d as f32;
    if neg { -f } else { f }
}

/// The planted `chain` fault: each product fused into the running f32 in slot
/// order, the accumulator first.
///
/// Upstream: `xe2_dpas.zig:184  fn chained`.
fn chained(kind: Kind, ua: &[u32], ub: &[u32], acc: f32) -> f32 {
    let mut r = acc;
    for (x, y) in ua.iter().zip(ub) {
        r = value(kind, *x).mul_add(value(kind, *y), r);
    }
    r
}

/// The planted `exact` fault: every term exact on one accumulator from
/// 2^-320 (the least product is 2^-272), rounded once.
///
/// Upstream: `xe2_dpas.zig:191  fn summed`.
fn summed(f: Fmt, p: &[Product], acc_m: i64, acc_lo: i32, model: &Model) -> f32 {
    let lo = -320;
    let mut s = Wide::shifted(acc_m, acc_lo - lo);
    for x in p {
        if x.nz {
            let mut v = Wide::shifted(x.m, x.e - 2 * i32::from(f.mant) - lo);
            if x.neg {
                v.neg = !v.neg;
            }
            s.add_assign(v);
        }
    }
    round_wide(s, lo, model)
}

/// A binary16 bit pattern as f32: Rust's `f16` is unstable.
pub(crate) fn half_to_f32(w: u16) -> f32 {
    let sign = u32::from(w & 0x8000) << 16;
    let mant = u32::from(w & 0x3ff);
    let exp = (w >> 10) & 0x1f;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e: i32 = -14;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (((e + 127) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((u32::from(exp) + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// The exact value of a decoded operand word (tf32 already cut).
///
/// Upstream: `xe2_dpas.zig:202  fn value`.
fn value(kind: Kind, w: u32) -> f32 {
    match kind {
        Kind::Bf16 => f32::from_bits(w << 16),
        Kind::F16 => half_to_f32(w as u16),
        Kind::Tf32 => f32::from_bits(w << 13),
    }
}

/// One DPAS call under `model`: `a` and `b` hold `depth(kind)` operand words
/// (bf16 or f16 bits, tf32 as f32 bits).
///
/// Upstream: `xe2_dpas.zig:211  pub fn madModel`.
///
/// # Errors
/// [`Error::BadLength`] when either operand list is not the format's depth.
pub fn mad_model(kind: Kind, model: &Model, a: &[u32], b: &[u32], acc: f32) -> Result<f32, Error> {
    let f = fmt(kind);
    if a.len() != f.k || b.len() != f.k {
        return Err(Error::BadLength);
    }
    let mut ua = [0u32; 16];
    let mut ub = [0u32; 16];
    for i in 0..f.k {
        ua[i] = decode(kind, model, a[i]);
        ub[i] = decode(kind, model, b[i]);
    }
    // IEEE first: a NaN, inf x 0 or inf - inf is NaN; an infinity otherwise
    // wins over every finite term
    let nan_result = f32::from_bits(if model.nan_negative { NAN } else { 0x7fc0_0000 });
    let mut plus_inf = false;
    let mut minus_inf = false;
    for i in 0..f.k {
        let x = ua[i];
        let y = ub[i];
        let cx = class_of(f, x);
        let cy = class_of(f, y);
        if cx == Class::Nan || cy == Class::Nan {
            return Ok(nan_result);
        }
        if cx != Class::Inf && cy != Class::Inf {
            continue;
        }
        if cx == Class::Zero || cy == Class::Zero {
            return Ok(nan_result);
        }
        if negative(f, x) != negative(f, y) {
            minus_inf = true;
        } else {
            plus_inf = true;
        }
    }
    if acc.is_nan() {
        return Ok(nan_result);
    }
    if acc.is_infinite() {
        if acc > 0.0 {
            plus_inf = true;
        } else {
            minus_inf = true;
        }
    }
    if plus_inf && minus_inf {
        return Ok(nan_result);
    }
    if plus_inf {
        return Ok(f32::INFINITY);
    }
    if minus_inf {
        return Ok(f32::NEG_INFINITY);
    }
    if model.chain {
        return Ok(chained(kind, &ua[..f.k], &ub[..f.k], acc));
    }
    let win: i32 = i32::from(model.window);
    let fr: i32 = 2 * i32::from(f.mant);
    let normalise = model.normalise.unwrap_or(f.normalise);
    let mut p = [Product {
        nz: false,
        neg: false,
        m: 0,
        e: 0,
        ew: 0,
    }; 16];
    for i in 0..f.k {
        p[i] = product(f, normalise, ua[i], ub[i]);
    }
    let bits = acc.to_bits();
    let ea: i32 = ((bits >> 23) & 255) as i32;
    let mut ma: i64 = i64::from(bits & 0x7f_ffff);
    if ea != 0 {
        ma |= 0x80_0000;
    }
    let lea: i32 = if ea != 0 { ea - 150 } else { -149 };
    if (bits >> 31) == 1 {
        ma = -ma;
    }
    if model.exact {
        return Ok(summed(f, &p[..f.k], ma, lea, model));
    }
    let mut s: i64 = 0;
    let mut ereg: i32 = 0;
    let mut have = false;
    if !model.acc_last && ma != 0 {
        // the accumulator as the window's first term, its leading bit at the
        // window top
        ereg = lea + 23;
        s = ma << ((win - 23) as u32);
        have = true;
    }
    let size = model.group.unwrap_or(f.group);
    for gi in 0..f.k / size {
        let g = (if model.reverse {
            f.k / size - 1 - gi
        } else {
            gi
        }) * size;
        let mut em: i32 = i32::MIN;
        let mut any = false;
        for x in &p[g..][..size] {
            if x.nz {
                any = true;
                em = em.max(x.ew);
            }
        }
        if !any {
            continue;
        }
        if have {
            em = em.max(ereg);
            if em > ereg {
                s = shift_down(s, em - ereg, model.floor);
            }
        }
        for x in &p[g..][..size] {
            if x.nz {
                let v: i64 = if x.neg { -x.m } else { x.m };
                let sh = x.e - em + win - fr;
                s += if sh >= 0 {
                    v << (sh as u32)
                } else {
                    shift_down(v, -sh, model.floor)
                };
            }
        }
        ereg = em;
        have = s != 0 || !model.reset; // the card closes the window when the sum cancels
        if model.renormalise && s != 0 {
            // the sum's top bit where a product's would sit: [2^e, 2^(e + 2))
            let e = ereg - win + msb(if s < 0 { -s } else { s }) - 1;
            if e < ereg {
                s <<= (ereg - e) as u32;
                ereg = e;
            }
        }
    }
    if !model.acc_last {
        return Ok(round(s, ereg - win, model));
    }
    if !have || s == 0 {
        // a zero sum has no magnitude, even under a window kept open
        // (`no_reset`)
        if ma != 0 {
            return Ok(if model.flush && ea == 0 {
                if ma < 0 { -0.0 } else { 0.0 }
            } else {
                acc
            });
        }
        let mut all_negative = (bits >> 31) == 1;
        for x in &p[..f.k] {
            all_negative = all_negative && x.neg;
        }
        return Ok(if model.ieee_zero && all_negative {
            -0.0
        } else {
            0.0
        });
    }
    let lq = ereg - win;
    if ma == 0 {
        return Ok(round(s, lq, model));
    }
    let lo = lea.min(lq);
    if lea.max(lq) - lo > 60 {
        // the smaller term only decides a tie: a sticky bit below the larger
        // one
        if lea < lq {
            return Ok(round(
                (i128::from(s) << 60) + if ma < 0 { -1i128 } else { 1 },
                lq - 60,
                model,
            ));
        }
        return Ok(round(
            (i128::from(ma) << 60) + if s < 0 { -1i128 } else { 1 },
            lea - 60,
            model,
        ));
    }
    Ok(round(
        (i128::from(ma) << ((lea - lo) as u32)) + (i128::from(s) << ((lq - lo) as u32)),
        lo,
        model,
    ))
}

/// One DPAS call as the card computes it.
///
/// Upstream: `xe2_dpas.zig:307  pub fn mad`.
///
/// # Errors
/// [`Error::BadLength`].
pub fn mad(kind: Kind, a: &[u32], b: &[u32], acc: f32) -> Result<f32, Error> {
    mad_model(kind, &MEASURED, a, b, acc)
}

/// A K-blocked dot product: DPAS calls of `depth(kind)` products in order,
/// each taking the last result as accumulator.
///
/// Upstream: `xe2_dpas.zig:312  pub fn dot`.
///
/// # Errors
/// [`Error::BadLength`] when the lists differ or are not whole calls.
pub fn dot(kind: Kind, a: &[u32], b: &[u32], acc: f32) -> Result<f32, Error> {
    let k = depth(kind);
    if a.len() != b.len() || a.len() % k != 0 {
        return Err(Error::BadLength);
    }
    let mut r = acc;
    let mut at = 0;
    while at < a.len() {
        r = mad(kind, &a[at..][..k], &b[at..][..k], r)?;
        at += k;
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// bf16 bits of a small float.
    fn bf16(v: f32) -> u32 {
        v.to_bits() >> 16
    }

    /// Each format has its depth, group and layout, and the faults that do not
    /// apply are refused.
    #[test]
    fn formats_have_their_depths_and_groups() {
        assert_eq!((depth(Kind::Bf16), group(Kind::Bf16)), (16, 4));
        assert_eq!((depth(Kind::F16), group(Kind::F16)), (16, 4));
        assert_eq!((depth(Kind::Tf32), group(Kind::Tf32)), (8, 2));
        assert_eq!(fmt(Kind::Bf16).mant, 7);
        assert_eq!(fmt(Kind::F16).exp_bits, 5);
        assert_eq!(fmt(Kind::Tf32).mant, 10);
        assert!(faulty(Kind::Bf16, Fault::Tf32Nearest).is_none());
        assert!(faulty(Kind::Tf32, Fault::Tf32Nearest).is_some());
        for kind in [Kind::Bf16, Kind::F16, Kind::Tf32] {
            assert_eq!(faulty(kind, Fault::Window26).unwrap().window, 26);
            assert_eq!(
                faulty(kind, Fault::GroupHalf).unwrap().group,
                Some(group(kind) / 2)
            );
            assert!(faulty(kind, Fault::Exact).unwrap().exact);
        }
    }

    /// A tf32 operand is cut to ten mantissa bits, or rounded to nearest when
    /// the fault says so.
    #[test]
    fn tf32_operands_are_cut_or_rounded() {
        let bits = 1.5f32.to_bits();
        assert_eq!(decode(Kind::Tf32, &Model::DEFAULT, bits), bits >> 13);
        let nearest = faulty(Kind::Tf32, Fault::Tf32Nearest).unwrap();
        // a mantissa tie rounds to even: an odd kept mantissa goes up
        let tie = (127u32 << 23) | (0x1001 << 12) | 0x800;
        assert_eq!(decode(Kind::Tf32, &nearest, tie), (tie >> 13) + 1);
        let even = (127u32 << 23) | (0x1000 << 12) | 0x800;
        assert_eq!(decode(Kind::Tf32, &nearest, even), even >> 13);
        // a non-finite never rounds
        assert_eq!(decode(Kind::Tf32, &nearest, 0x7f80_0000), 0x7f80_0000 >> 13);
    }

    /// One call sums the sixteen products and adds the accumulator.
    #[test]
    fn one_call_sums_the_products_and_the_accumulator() {
        let mut a = [0u32; 16];
        let mut b = [0u32; 16];
        a[0] = bf16(2.0);
        b[0] = bf16(3.0);
        a[1] = bf16(-1.0);
        b[1] = bf16(5.0);
        assert_eq!(mad(Kind::Bf16, &a, &b, 1.0).unwrap(), 2.0);
        assert_eq!(mad(Kind::Bf16, &a, &b, 0.0).unwrap(), 1.0);
        assert_eq!(mad(Kind::Bf16, &a[..8], &b, 0.0), Err(Error::BadLength));
        // the second call takes the first result
        let mut all = [0u32; 32];
        all[..16].copy_from_slice(&a);
        let mut bb = [0u32; 32];
        bb[..16].copy_from_slice(&b);
        assert_eq!(dot(Kind::Bf16, &all, &bb, 1.0).unwrap(), 1.0 + 1.0);
        assert_eq!(dot(Kind::Bf16, &all[..17], &bb, 0.0), Err(Error::BadLength));
    }

    /// An infinity or a NaN in either operand wins, and NaN times zero is NaN.
    #[test]
    fn nonfinite_operands_leave_nan_and_both_infinities() {
        let mut a = [0u32; 16];
        let mut b = [0u32; 16];
        b[0] = bf16(1.0);
        a[0] = bf16(f32::INFINITY);
        assert_eq!(mad(Kind::Bf16, &a, &b, 0.0).unwrap(), f32::INFINITY);
        assert_eq!(mad(Kind::Bf16, &a, &b, -1.0).unwrap(), f32::INFINITY);
        a[0] = bf16(f32::NEG_INFINITY);
        assert_eq!(mad(Kind::Bf16, &a, &b, 0.0).unwrap(), f32::NEG_INFINITY);
        assert_eq!(
            mad(Kind::Bf16, &a, &b, f32::INFINITY).unwrap().to_bits(),
            NAN
        );
        let zero = [0u32; 16];
        assert_eq!(mad(Kind::Bf16, &a, &zero, 0.0).unwrap().to_bits(), NAN);
        a[0] = bf16(f32::NAN);
        assert!(mad(Kind::Bf16, &a, &b, 0.0).unwrap().is_nan());
    }

    /// The exactly summed model agrees with the windowed one when every term
    /// fits the window.
    #[test]
    fn the_exact_model_agrees_when_every_term_fits() {
        let mut a = [0u32; 16];
        let mut b = [0u32; 16];
        for i in 0..16 {
            a[i] = bf16(1.0 + i as f32);
            b[i] = bf16(1.0);
        }
        let exact = faulty(Kind::Bf16, Fault::Exact).unwrap();
        let measured = mad(Kind::Bf16, &a, &b, 3.0).unwrap();
        let summed_value = mad_model(Kind::Bf16, &exact, &a, &b, 3.0).unwrap();
        assert_eq!(measured, summed_value);
    }

    /// The bf16 word for `v` when the format holds it exactly.
    fn operand_bf16(v: f32) -> u32 {
        let w = v.to_bits() >> 16;
        assert_eq!(f32::from_bits(w << 16), v, "not a bf16 value");
        w
    }

    /// Two products of 2^-24 on 1.0 add up in one group, where a serial chain
    /// rounds each away.
    ///
    /// Upstream: `xe2_dpas_test.zig:109  test "xe2 dpas: two products of 2^-24
    /// on 1.0 add up in one group, where a serial chain rounds each away"`.
    #[test]
    fn two_products_of_2_pow_minus_24_add_in_one_group() {
        let q = operand_bf16(2f32.powi(-12));
        let mut x = [0u32; 16];
        x[0] = q;
        x[1] = q;
        assert_eq!(mad(Kind::Bf16, &x, &x, 1.0).unwrap().to_bits(), 0x3f80_0001);
        assert_eq!(
            mad_model(
                Kind::Bf16,
                &faulty(Kind::Bf16, Fault::Chain).unwrap(),
                &x,
                &x,
                1.0
            )
            .unwrap()
            .to_bits(),
            0x3f80_0000
        );
    }

    /// NaN, inf x 0 and inf - inf give the one NaN; an infinity beats every
    /// finite term.
    ///
    /// Upstream: `xe2_dpas_test.zig:118  test "xe2 dpas: NaN, inf x 0 and inf
    /// - inf give the one NaN; an infinity beats every finite term"`.
    #[test]
    fn nan_inf_times_zero_and_inf_minus_inf_give_the_one_nan() {
        let mut one = [0u32; 16];
        one[0] = 0x3f80;
        let mut inf = one;
        inf[0] = 0x7f80;
        let mut zero = [0u32; 16];
        assert_eq!(mad(Kind::Bf16, &inf, &zero, 1.0).unwrap().to_bits(), NAN);
        assert_eq!(
            mad(Kind::Bf16, &inf, &one, f32::NEG_INFINITY)
                .unwrap()
                .to_bits(),
            NAN
        );
        assert_eq!(
            mad(Kind::Bf16, &one, &one, f32::NAN).unwrap().to_bits(),
            NAN
        );
        assert_eq!(
            mad(Kind::Bf16, &inf, &one, -3.4028235e38)
                .unwrap()
                .to_bits(),
            f32::INFINITY.to_bits()
        );
        zero[0] = 0x7f7f;
        let mut big = zero;
        big[0] = 0xff7f;
        assert_eq!(
            mad(Kind::Bf16, &big, &zero, f32::INFINITY)
                .unwrap()
                .to_bits(),
            f32::INFINITY.to_bits()
        );
    }

    /// A K-blocked dot is the chain of its calls, and a block that overflows
    /// carries its infinity on.
    ///
    /// Upstream: `xe2_dpas_test.zig:133  test "xe2 dpas: a K-blocked dot is
    /// the chain of its calls, and a block that overflows carries its
    /// infinity on"`.
    #[test]
    fn a_k_blocked_dot_is_the_chain_of_its_calls() {
        let mut a = [0u32; 32];
        let mut b = [0u32; 32];
        for i in 0..32 {
            a[i] = operand_bf16((i + 1) as f32);
            b[i] = operand_bf16(0.5);
        }
        let first = mad(Kind::Bf16, &a[0..16], &b[0..16], 0.25).unwrap();
        assert_eq!(
            mad(Kind::Bf16, &a[16..], &b[16..], first)
                .unwrap()
                .to_bits(),
            dot(Kind::Bf16, &a, &b, 0.25).unwrap().to_bits()
        );
        a = [0; 32];
        b = [0; 32];
        a[0] = 0x7f7f;
        b[0] = 0x7f7f;
        assert_eq!(
            dot(Kind::Bf16, &a, &b, 0.0).unwrap().to_bits(),
            f32::INFINITY.to_bits()
        );
        a[16] = 0xff7f;
        b[16] = 0x7f7f;
        assert_eq!(
            dot(Kind::Bf16, &a, &b, 0.0).unwrap().to_bits(),
            f32::INFINITY.to_bits()
        );
    }

    /// Wrong lengths are refused.
    ///
    /// Upstream: `xe2_dpas_test.zig:152  test "xe2 dpas: wrong lengths are
    /// refused"`.
    #[test]
    fn wrong_lengths_are_refused() {
        let z = [0u32; 16];
        assert_eq!(
            mad(Kind::Bf16, &z[0..8], &z[0..8], 0.0),
            Err(Error::BadLength)
        );
        assert_eq!(
            dot(Kind::Tf32, &z[0..12], &z[0..12], 0.0),
            Err(Error::BadLength)
        );
    }

    /// The chained fault adds each product with one fused multiply-add.
    #[test]
    fn the_chained_fault_adds_products_fused() {
        let mut a = [0u32; 16];
        let mut b = [0u32; 16];
        a[0] = bf16(0.1);
        b[0] = bf16(0.2);
        a[1] = bf16(0.3);
        b[1] = bf16(0.4);
        let chain = faulty(Kind::Bf16, Fault::Chain).unwrap();
        let mut want = 0.0f32;
        for i in 0..16 {
            want = value(Kind::Bf16, a[i]).mul_add(value(Kind::Bf16, b[i]), want);
        }
        assert_eq!(mad_model(Kind::Bf16, &chain, &a, &b, 0.0).unwrap(), want);
    }
}
