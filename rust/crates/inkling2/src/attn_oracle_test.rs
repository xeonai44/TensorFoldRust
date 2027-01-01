//! Host attention-model parity against the tiny oracle dump (`attn_tiny.bin`).
//!
//! Upstream: `zig/src/families/inkling2/attn_test.zig` (188 lines) and its
//! five walks (`:86`, `:105`, `:118`, `:147`, `:161`). The oracle fixture is
//! already present at `crates/inkling2/tests/fixtures/attn_tiny.bin` and is
//! byte-identical to `zig/src/families/inkling2/fixtures/attn_tiny.bin`
//! (verified with `cmp`); nothing was copied or edited. The arithmetic uses
//! the existing host models `attn::{attend_f64, attend_f32, shaped}`,
//! `attn_order::attend_order` and `bf16_round::{bits, value}`; no GPU, Metal
//! or device runtime is involved.

use crate::attn::{self, Inputs, Shape};
use crate::attn_order::{self, Options};
use crate::bf16_round;

const DUMP: &[u8] = include_bytes!("../tests/fixtures/attn_tiny.bin");

struct Case {
    kind: u32,
    shape: Shape,
    input: InputsOwned,
    y: Vec<f64>,
    torch16: Vec<u16>,
}

#[derive(Clone, Debug)]
struct InputsOwned {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    rel: Vec<f32>,
    proj: Vec<f32>,
    sink: Vec<f32>,
    gate: Vec<f32>,
}

impl InputsOwned {
    fn as_inputs(&self) -> Inputs<'_> {
        Inputs {
            q: &self.q,
            k: &self.k,
            v: &self.v,
            rel: &self.rel,
            proj: &self.proj,
            sink: &self.sink,
            gate: &self.gate,
        }
    }
}

fn at_u32(off: usize) -> u32 {
    u32::from_le_bytes(DUMP[off..][..4].try_into().unwrap())
}

fn at_u64(off: usize) -> u64 {
    u64::from_le_bytes(DUMP[off..][..8].try_into().unwrap())
}

fn at_u16(off: usize) -> u16 {
    u16::from_le_bytes(DUMP[off..][..2].try_into().unwrap())
}

fn widen(off: &mut usize, n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(bf16_round::value(at_u16(*off)));
        *off += 2;
    }
    out
}

/// The fixture reader (`attn_test.zig:21` `cases`): six calls, each with its
/// bf16 inputs widened to f32, the float64 oracle output and the transformers
/// bf16 output bits.
fn cases() -> Vec<Case> {
    assert_eq!(&DUMP[0..8], b"TFINKAT1");
    let count = at_u32(8) as usize;
    let mut off = 12usize;
    let mut list = Vec::with_capacity(count);
    for _ in 0..count {
        let kind = at_u32(off);
        let mut f = [0usize; 8];
        for (i, v) in f.iter_mut().enumerate() {
            *v = at_u32(off + 4 + 4 * i) as usize;
        }
        let shape = Shape {
            heads: f[0],
            kv_heads: f[1],
            hd: f[2],
            drel: f[3],
            rext: f[4],
            window: f[5],
            rows: f[6],
            pos0: f[7],
        };
        off += 36;
        let s = shape;
        let out = s.rows * s.heads * s.hd;
        let pos = s.pos0 + s.rows;
        let input = InputsOwned {
            q: widen(&mut off, out),
            k: widen(&mut off, pos * s.kv_heads * s.hd),
            v: widen(&mut off, pos * s.kv_heads * s.hd),
            rel: widen(&mut off, s.rows * s.heads * s.drel),
            proj: widen(&mut off, s.drel * s.rext),
            sink: widen(&mut off, s.rows * s.heads),
            gate: widen(&mut off, out),
        };
        let mut y = Vec::with_capacity(out);
        for _ in 0..out {
            y.push(f64::from_bits(at_u64(off)));
            off += 8;
        }
        let mut torch16 = Vec::with_capacity(out);
        for _ in 0..out {
            torch16.push(at_u16(off));
            off += 2;
        }
        list.push(Case {
            kind,
            shape,
            input,
            y,
            torch16,
        });
    }
    assert_eq!(DUMP.len(), off);
    list
}

/// The least bound / |e| over every head, e = got - y,
/// bound = (|y| + the head's max |y|) 2^-k; inf where every e is 0
/// (`attn_test.zig:61` `margin`).
fn margin(c: &Case, got: &[f64], k: i32) -> f64 {
    let hd = c.shape.hd;
    let mut least = f64::INFINITY;
    for h in 0..c.shape.rows * c.shape.heads {
        let want = &c.y[h * hd..][..hd];
        let mut top: f64 = 0.0;
        for v in want {
            top = top.max(v.abs());
        }
        for (w, v) in want.iter().zip(&got[h * hd..][..hd]) {
            let e = (v - w).abs();
            if e != 0.0 {
                least = least.min((w.abs() + top) * 2f64.powi(-k) / e);
            }
        }
    }
    least
}

/// A bf16 value's place among all bf16 values in order, so a distance counts
/// the values between two (`attn_test.zig:151` `place`).
fn place(bits: u16) -> i32 {
    if bits & 0x8000 != 0 {
        0x8000 - i32::from(bits & 0x7fff)
    } else {
        0x8000 + i32::from(bits)
    }
}

/// Mirrors `attn_test.zig:86`: the inputs are bf16 values and the fixture
/// holds both kinds, the seams and the checkpoint's tables.
#[test]
fn the_inputs_are_bf16_values_and_the_fixture_holds_both_kinds_the_seams_and_the_checkpoint_tables()
{
    let list = cases();
    let mut sliding: usize = 0;
    for c in &list {
        sliding += usize::from(c.kind == 0);
        attn::shaped(c.shape, &c.input.as_inputs(), c.y.len()).unwrap();
        let arrays: [&[f32]; 7] = [
            &c.input.q,
            &c.input.k,
            &c.input.v,
            &c.input.rel,
            &c.input.proj,
            &c.input.sink,
            &c.input.gate,
        ];
        for x in arrays {
            for v in x {
                assert_eq!(v.to_bits() & 0xffff, 0);
            }
        }
    }
    assert_eq!(list.len(), 6);
    assert_eq!(sliding, 3);
    // The window of 64 reaches its edge inside the rows (positions 62 to 65);
    // one case starts at position 0.
    assert_eq!(list[2].shape.window, 64);
    assert_eq!(list[2].shape.pos0, 62);
    assert_eq!(list[4].shape.pos0, 0);
}

/// Mirrors `attn_test.zig:105`: the float64 model equals the oracle's dump to
/// 2^-40, per element.
#[test]
fn the_float64_model_equals_the_oracles_dump_to_2_pow_minus_40_per_element() {
    for c in &cases() {
        let mut got = vec![0f64; c.y.len()];
        attn::attend_f64(c.shape, &c.input.as_inputs(), &mut got).unwrap();
        let m = margin(c, &got, 40);
        assert!(m >= 1.0, "margin {m} on kind {}", c.kind);
    }
}

/// Mirrors `attn_test.zig:118`: the eager-point model gives transformers'
/// bf16 bits (at least 99.9% equal and at worst one bf16 step apart).
#[test]
fn eager_fidelity_the_eager_point_model_gives_transformers_bf16_bits() {
    let mut total: usize = 0;
    let mut equal: usize = 0;
    let mut worst: u32 = 0;
    for c in &cases() {
        let mut y32 = vec![0f32; c.y.len()];
        attn::attend_f32(true, c.shape, &c.input.as_inputs(), &mut y32).unwrap();
        let mut same: usize = 0;
        for (v, want) in y32.iter().zip(&c.torch16) {
            let raw = v.to_bits();
            assert_eq!(raw & 0xffff, 0); // the model rounds its output to bf16 itself
            let bits = (raw >> 16) as u16;
            same += usize::from(bits == *want);
            let step = (i32::from(bits) - i32::from(*want)).unsigned_abs();
            worst = worst.max(step);
        }
        total += y32.len();
        equal += same;
    }
    // A libm with another last bit in exp may flip a rounding: a thousandth
    // may differ by one step.
    assert!(equal * 1000 >= total * 999);
    assert!(worst <= 1);
}

/// Mirrors `attn_test.zig:147`: a bf16 tie goes to the even neighbour, above
/// it up, infinity stays and a NaN stays a NaN.
#[test]
fn bf16_bits_a_tie_goes_to_the_even_neighbour_above_it_up_infinity_stays_and_a_nan_stays_a_nan() {
    let one = 1.0f32.to_bits();
    assert_eq!(0x3f80, bf16_round::bits(f32::from_bits(one + 0x8000)));
    assert_eq!(0x3f81, bf16_round::bits(f32::from_bits(one + 0x8001)));
    assert_eq!(
        0x3f82,
        bf16_round::bits(f32::from_bits(one + 0x10000 + 0x8000))
    );
    assert_eq!(0x7f80, bf16_round::bits(f32::INFINITY));
    assert!(
        bf16_round::value(bf16_round::bits(f32::NAN)).is_nan(),
        "a NaN stays a NaN"
    );
}

/// Mirrors `attn_test.zig:161`: the kernels' order against transformers' bf16
/// bits, reported (upstream computes and prints the counts without asserting).
#[test]
fn eager_fidelity_the_kernels_order_against_transformers_bf16_bits_reported() {
    let mut total: usize = 0;
    let mut equal: usize = 0;
    let mut one: usize = 0;
    let mut worst: u32 = 0;
    let mut rel: f64 = 0.0;
    for c in &cases() {
        let mut y32 = vec![0f32; c.y.len()];
        attn_order::attend_order(c.shape, &c.input.as_inputs(), &mut y32, Options::default())
            .unwrap();
        let hd = c.shape.hd;
        for h in 0..c.shape.rows * c.shape.heads {
            let mut top: f64 = 0.0;
            for w in &c.torch16[h * hd..][..hd] {
                top = top.max(f64::from(bf16_round::value(*w).abs()));
            }
            for (v, w) in y32[h * hd..][..hd].iter().zip(&c.torch16[h * hd..][..hd]) {
                let step = (place(bf16_round::bits(*v)) - place(*w)).unsigned_abs();
                equal += usize::from(step == 0);
                one += usize::from(step == 1);
                worst = worst.max(step);
                let want = f64::from(bf16_round::value(*w));
                rel = rel.max((f64::from(*v) - want).abs() / (want.abs() + top));
            }
        }
        total += y32.len();
    }
    eprintln!(
        "attn order vs transformers bf16 bits: {equal} of {total} equal, {one} one step apart, worst {worst} steps, worst relative {rel:e}"
    );
}
