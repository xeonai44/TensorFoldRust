//! The host's part of a MOSS-Image pass: the rotary tables, and the time
//! embedding's modulation all blocks share.
//!
//! Port of `zig/src/families/moss_image/host.zig` (212 lines).

use crate::config::{BANDS, HEAD_DIM, HIDDEN, THETA, TIME_DIM};
use tensorfold_core::bf16_round;

/// fp32 to bf16, round to nearest even (torch's cast); NaN stays NaN
/// (host.zig:7).
pub use tensorfold_core::bf16_round::bits as bf16;

pub fn widen(h: u16) -> f32 {
    bf16_round::value(h)
}

pub fn round(x: f32) -> f32 {
    bf16_round::round32(x)
}

/// The serving host's 8-bit picture rule: clamp, rescale, `* 255`, then round
/// ties to even (host.zig:18 quantize).
pub fn quantize(out: &mut [u8], pixels: &[f32]) {
    for (o, v) in out.iter_mut().zip(pixels) {
        let unit = v.clamp(-1.0, 1.0) * 0.5 + 0.5;
        *o = round_even(unit * 255.0);
    }
}

/// A value from 0 through 255 as the nearest whole number, ties to even
/// (host.zig:26 roundEven).
pub fn round_even(x: f32) -> u8 {
    let whole = x.trunc();
    let at = whole as u32;
    let frac = x - whole;
    let up = u32::from(frac > 0.5 || (frac == 0.5 && at % 2 == 1));
    (at + up).min(255) as u8
}

/// Rotary cos and sin (image + text rows, `head_dim / 2`) in bf16: image rows
/// at frame `text`, centred, then prompt rows by frame (host.zig:35 rotary).
///
/// # Panics
/// Buffers that are not `(image + text) * head_dim / 2`.
pub fn rotary(
    cos: &mut [f32],
    sin: &mut [f32],
    bands: &[f32; BANDS],
    text: usize,
    rows: usize,
    columns: usize,
) {
    let half = HEAD_DIM / 2;
    let image = rows * columns;
    assert_eq!(cos.len(), (image + text) * half);
    assert_eq!(sin.len(), cos.len());
    let top = (rows - 1) as f32 / 2.0;
    let left = (columns - 1) as f32 / 2.0;
    for r in 0..image + text {
        let at: [f32; 4] = if r < image {
            [
                0.0,
                text as f32,
                (r / columns) as f32 - top,
                (r % columns) as f32 - left,
            ]
        } else {
            [0.0, (r - image) as f32, 0.0, 0.0]
        };
        for j in 0..half {
            let angle = at[j / BANDS] * bands[j % BANDS];
            cos[r * half + j] = round(angle.cos());
            sin[r * half + j] = round(angle.sin());
        }
    }
}

/// `y[o] = bf16(sum over k of x[k] w[o, k] + b[o])`, `w` stored
/// (outputs, inputs): fp32 sums, one rounding after the bias (host.zig:55
/// project).
///
/// # Panics
/// `w` not `x * y` wide, or `b` not `y` wide.
pub fn project(w: &[u16], b: &[u16], x: &[f32], y: &mut [f32]) {
    assert_eq!(w.len(), x.len() * y.len());
    assert_eq!(b.len(), y.len());
    for (row, o) in y.iter_mut().enumerate() {
        let ws = &w[row * x.len()..][..x.len()];
        let mut acc = [0f32; 8];
        let mut k = 0usize;
        while k + 8 <= x.len() {
            for i in 0..8 {
                acc[i] += widen(ws[k + i]) * x[k + i];
            }
            k += 8;
        }
        let mut sum: f32 = acc.iter().sum();
        while k < x.len() {
            sum += widen(ws[k]) * x[k];
            k += 1;
        }
        *o = round(sum + widen(b[row]));
    }
}

/// The bf16 projections the modulation reads, each stored (outputs, inputs)
/// with its bias (host.zig:74 Weights).
#[derive(Clone, Copy, Debug)]
pub struct Weights<'a> {
    pub time_1: &'a [u16],
    pub time_1_b: &'a [u16],
    pub time_2: &'a [u16],
    pub time_2_b: &'a [u16],
    pub blocks: &'a [u16],
    pub blocks_b: &'a [u16],
    pub head: &'a [u16],
    pub head_b: &'a [u16],
}

/// The shared vectors a pass at one timestep gives the kernels (host.zig:86
/// Vector).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vector {
    ScaleA,
    ShiftA,
    GateA,
    ScaleF,
    ShiftF,
    GateF,
    ScaleOut,
    ShiftOut,
    Ones,
}

impl Vector {
    pub const ALL: [Vector; 9] = [
        Vector::ScaleA,
        Vector::ShiftA,
        Vector::GateA,
        Vector::ScaleF,
        Vector::ShiftF,
        Vector::GateF,
        Vector::ScaleOut,
        Vector::ShiftOut,
        Vector::Ones,
    ];

    pub const COUNT: usize = Vector::ALL.len();

    fn index(self) -> usize {
        self as usize
    }
}

/// The blocks' and head's modulation at `timestep` (sigma x 1,000), scales
/// as bf16 `1 + scale`, as torch makes them (host.zig:90 modulation).
pub fn modulation(out: &mut [[u16; HIDDEN]; Vector::COUNT], w: Weights<'_>, timestep: f32) {
    let h = HIDDEN;
    let mut emb = vec![0f32; TIME_DIM];
    let mut mid = vec![0f32; h];
    let mut time = vec![0f32; h];
    let mut table = vec![0f32; 6 * h];
    let mut head = vec![0f32; 2 * h];
    let half = TIME_DIM / 2;
    for i in 0..half {
        let freq = THETA.powf(-(i as f64) / half as f64);
        let phase = f64::from(timestep) * freq;
        emb[i] = round((phase.cos()) as f32);
        emb[half + i] = round((phase.sin()) as f32);
    }
    project(w.time_1, w.time_1_b, &emb, &mut mid);
    for x in &mut mid {
        *x = round(*x / (1.0 + (-*x).exp()));
    }
    project(w.time_2, w.time_2_b, &mid, &mut time);
    project(w.blocks, w.blocks_b, &time, &mut table);
    project(w.head, w.head_b, &time, &mut head);
    // the blocks' table is shift, scale, gate for attention then the MLP;
    // the head's is shift, scale
    for (vector, src, plus_one) in [
        (Vector::ShiftA, &table[0..h], false),
        (Vector::ScaleA, &table[h..2 * h], true),
        (Vector::GateA, &table[2 * h..3 * h], false),
        (Vector::ShiftF, &table[3 * h..4 * h], false),
        (Vector::ScaleF, &table[4 * h..5 * h], true),
        (Vector::GateF, &table[5 * h..6 * h], false),
        (Vector::ShiftOut, &head[0..h], false),
        (Vector::ScaleOut, &head[h..2 * h], true),
    ] {
        for (o, v) in out[vector.index()].iter_mut().zip(src) {
            *o = bf16(if plus_one { 1.0 + v } else { *v });
        }
    }
    out[Vector::Ones.index()] = [bf16(1.0); HIDDEN];
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's first walk (host.zig:127): bf16 rounds to nearest even and
    /// keeps NaN.
    #[test]
    fn bf16_rounds_to_nearest_even_and_keeps_nan() {
        assert_eq!(bf16(1.0), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert!(widen(bf16(f32::NAN)).is_nan());
    }

    /// Upstream's second walk (host.zig:134): the image is centred at the
    /// prompt's length, then the prompt along the frame axis.
    #[test]
    fn the_rotary_positions_are_centred_and_framed() {
        let (text, rows, columns) = (3usize, 4usize, 6usize);
        let n = (text + rows * columns) * 64;
        let mut cos = vec![0f32; n];
        let mut sin = vec![0f32; n];
        let bands: [f32; BANDS] =
            std::array::from_fn(|i| 1.0 / 10000f32.powf(i as f32 / BANDS as f32));
        rotary(&mut cos, &mut sin, &bands, text, rows, columns);
        // band 0 of each axis turns by its coordinate
        assert_eq!(sin[0], 0.0);
        assert_eq!(cos[0], 1.0);
        assert_eq!(round(3.0f32.sin()), sin[16]);
        assert_eq!(round((-1.5f32).sin()), sin[32]);
        assert_eq!(round((-2.5f32).sin()), sin[48]);
        let last_image = (rows * columns - 1) * 64;
        assert_eq!(round(1.5f32.sin()), sin[last_image + 32]);
        assert_eq!(round(2.5f32.sin()), sin[last_image + 48]);
        let second_text = (rows * columns + 1) * 64;
        assert_eq!(round(1.0f32.sin()), sin[second_text + 16]);
        assert_eq!(sin[second_text + 32], 0.0);
    }

    /// Upstream's third walk (host.zig:161): the projection sums in fp32 and
    /// adds the bias before its one rounding.
    #[test]
    fn the_projection_sums_then_rounds_once() {
        let row: Vec<u16> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.5]
            .into_iter()
            .map(bf16)
            .collect();
        let w: Vec<u16> = row.iter().chain(&row).copied().collect();
        let x = [1f32; 10];
        let b = [bf16(0.25), bf16(0.0)];
        let mut y = [0f32; 2];
        project(&w, &b, &x, &mut y);
        assert_eq!(y[0], 45.75);
        assert_eq!(y[1], 45.5);
        // 45.6 + 0.125 rounds to 45.75; rounding 45.6 first would leave a tie
        // at 45.625 that goes to 45.5
        let one = [bf16(1.0)];
        let eighth = [bf16(0.125)];
        let mut z = [0f32; 1];
        project(&one, &eighth, &[45.6], &mut z);
        assert_eq!(z[0], 45.75);
    }

    /// Upstream's fourth walk (host.zig:178): the old spelling's bits on
    /// every zero, subnormal, infinity, NaN and tie.
    #[test]
    fn bf16_matches_the_old_spelling_everywhere() {
        fn spelled(x: f32) -> u16 {
            let b = x.to_bits();
            if b & 0x7fff_ffff > 0x7f80_0000 {
                return ((b >> 16) | 0x40) as u16;
            }
            (b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1) >> 16) as u16
        }
        fn kept(u: u32) {
            let v = f32::from_bits(u);
            let h = bf16(v);
            assert_eq!(spelled(v), h, "{u:#x}");
            if v.is_nan() {
                assert!(widen(h).is_nan());
            }
        }
        // sign, exponent 0 or 255, every mantissa
        for i in 0..1u32 << 25 {
            let top: u32 = if i & (1 << 23) != 0 { 0x7f80_0000 } else { 0 };
            kept(((i >> 24) << 31) | top | (i & 0x7f_ffff));
        }
        for hi in 0..1u32 << 16 {
            for lo in [0u32, 1, 0x7fff, 0x8000, 0x8001, 0xffff] {
                kept((hi << 16) | lo);
            }
        }
        let mut rng = crate::tests::Rng::new(1863);
        for _ in 0..1 << 22 {
            kept(rng.next() as u32);
        }
    }

    /// Upstream's fifth walk (host.zig:203): the host's 8-bit rule clamps,
    /// scales and rounds ties to even.
    #[test]
    fn the_picture_rule_clamps_and_rounds_to_even() {
        assert_eq!(round_even(0.5), 0);
        assert_eq!(round_even(1.5), 2);
        assert_eq!(round_even(2.5), 2);
        assert_eq!(round_even(127.5), 128);
        let pixels = [-2f32, 0.0, 1.0, 2.0, 0.5, 0.25];
        let mut out = [0u8; 6];
        quantize(&mut out, &pixels);
        assert_eq!(out, [0, 128, 255, 255, 191, 159]);
    }
}
