//! The host's part of a Qwen-Image-2.1 pass: rotary tables, the time
//! embedding and the modulation all blocks share.
//!
//! Port of `zig/src/families/qwen_image/host.zig` (172 lines).

use crate::config as cfg;

const H: usize = cfg::HIDDEN;

/// fp32 to bf16, round to nearest even (torch's and MLX's cast); NaN stays
/// NaN.
#[must_use]
pub fn bf16(x: f32) -> u16 {
    tensorfold_core::bf16_round::bits(x)
}

#[must_use]
pub fn widen(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

#[must_use]
pub fn round(x: f32) -> f32 {
    widen(bf16(x))
}

/// Rotary cos, sin (rows, 64): prompt rows on the diagonal of all three axes,
/// then the image centred at frame `text`.
///
/// Upstream: `host.zig:18  pub fn rotary`.
pub fn rotary(cos: &mut [f32], sin: &mut [f32], text: usize, rows: usize, columns: usize) {
    let half = cfg::HEAD_DIM / 2;
    assert!(cos.len() == (text + rows * columns) * half && sin.len() == cos.len());
    for r in 0..text + rows * columns {
        let mut pos: [f64; 3] = [r as f64, r as f64, r as f64];
        if r >= text {
            let i = r - text;
            let top: i64 = (rows - rows / 2) as i64;
            let left: i64 = (columns - columns / 2) as i64;
            pos = [
                text as f64,
                (i / columns) as i64 as f64 - top as f64,
                (i % columns) as i64 as f64 - left as f64,
            ];
        }
        let mut at: usize = 0;
        for (dim, p) in cfg::AXES.into_iter().zip(pos) {
            for j in 0..dim / 2 {
                let freq: f32 = (1.0
                    / cfg::THETA.powf((2 * j) as f64 / dim as f64))
                    as f32;
                let angle: f32 = p as f32 * freq;
                cos[r * half + at] = angle.cos();
                sin[r * half + at] = angle.sin();
                at += 1;
            }
        }
    }
}

/// y[o] = bf16(sum over k of x[k] w[o, k]) for a bf16 projection stored
/// (outputs, inputs), fp32 sums.
///
/// Upstream: `host.zig:41  pub fn project`.
pub fn project(w: &[u16], x: &[f32], y: &mut [f32]) {
    assert!(w.len() == x.len() * y.len());
    for (row, o) in y.iter_mut().enumerate() {
        let ws = &w[row * x.len()..][..x.len()];
        let mut acc = [0.0f32; 8];
        let mut k = 0usize;
        while k + 8 <= x.len() {
            for j in 0..8 {
                acc[j] += widen(ws[k + j]) * x[k + j];
            }
            k += 8;
        }
        let mut sum = 0.0f32;
        for a in acc {
            sum += a;
        }
        while k < x.len() {
            sum += widen(ws[k]) * x[k];
            k += 1;
        }
        *o = round(sum);
    }
}

/// silu in place, as x * sigmoid(x) with each stage rounded to bf16.
///
/// Upstream: `host.zig:58  pub fn silu`.
pub fn silu(v: &mut [f32]) {
    for x in v.iter_mut() {
        *x = round(*x * round(1.0 / (1.0 + (-*x).exp())));
    }
}

/// The bf16 projections the modulation reads, each stored (outputs, inputs).
///
/// Upstream: `host.zig:63  pub const Weights`.
pub struct Weights<'a> {
    pub time_1: &'a [u16],
    pub time_2: &'a [u16],
    pub modulation: &'a [u16],
    pub norm_out: &'a [u16],
}

/// What a pass at one noise level gives every block: one plus each norm's
/// scale, each gate's tanh, the output's scale.
///
/// Upstream: `host.zig:66  pub const Modulation`.
pub struct Modulation {
    pub scale_1: [u16; H],
    pub gate_1: [u16; H],
    pub scale_2: [u16; H],
    pub gate_2: [u16; H],
    pub scale_out: [u16; H],
}

impl Default for Modulation {
    fn default() -> Self {
        Self::new()
    }
}

impl Modulation {
    #[must_use]
    pub fn new() -> Self {
        Modulation {
            scale_1: [0; H],
            gate_1: [0; H],
            scale_2: [0; H],
            gate_2: [0; H],
            scale_out: [0; H],
        }
    }

    /// At noise level `sigma` (prompt rows read 0): the sinusoid in bf16, the
    /// time MLP, silu, then both projections.
    ///
    /// Upstream: `host.zig:80  pub fn at`.
    pub fn at(&mut self, w: &Weights<'_>, sigma: f32) {
        let mut emb = vec![0.0f32; cfg::TIME_DIM];
        let mut mid = vec![0.0f32; H];
        let mut temb = vec![0.0f32; H];
        let mut table = vec![0.0f32; 4 * H];
        let half = cfg::TIME_DIM / 2;
        for i in 0..half {
            let freq: f32 =
                (-(10000.0f32).ln() * i as f32 / half as f32).exp();
            let angle = sigma * 1000.0 * freq;
            emb[i] = round(angle.cos());
            emb[half + i] = round(angle.sin());
        }
        project(w.time_1, &emb, &mut mid);
        silu(&mut mid);
        project(w.time_2, &mid, &mut temb);
        silu(&mut temb);
        project(w.modulation, &temb, &mut table);
        let parts: [&mut [u16; H]; 4] = [
            &mut self.scale_1,
            &mut self.gate_1,
            &mut self.scale_2,
            &mut self.gate_2,
        ];
        for (p, out) in parts.into_iter().enumerate() {
            for (o, &v) in out.iter_mut().zip(&table[p * H..][..H]) {
                *o = bf16(if p % 2 == 0 { 1.0 + v } else { v.tanh() });
            }
        }
        project(w.norm_out, &temb, &mut mid);
        for (o, &v) in self.scale_out.iter_mut().zip(&mid) {
            *o = bf16(1.0 + v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors host.zig:108: bf16 rounds to nearest even and keeps NaN.
    #[test]
    fn bf16_rounds_to_nearest_even_and_keeps_nan() {
        assert_eq!(0x3f80, bf16(1.0));
        assert_eq!(0x3f80, bf16(f32::from_bits(0x3f80_8000)));
        assert_eq!(0x3f82, bf16(f32::from_bits(0x3f81_8000)));
        assert!(widen(bf16(f32::NAN)).is_nan());
    }

    /// Mirrors host.zig:115: Qwen-Image bf16: the old spelling's bits on every
    /// zero, subnormal, infinity, NaN and tie.
    #[test]
    fn qwen_image_bf16_the_old_spellings_bits_on_every_zero_subnormal_infinity_nan_and_tie() {
        fn spelled(x: f32) -> u16 {
            let b = x.to_bits();
            if b & 0x7fff_ffff > 0x7f80_0000 {
                return ((b >> 16) | 0x40) as u16;
            }
            ((b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1)) >> 16) as u16
        }
        fn kept(u: u32) {
            let v = f32::from_bits(u);
            let h = bf16(v);
            assert_eq!(spelled(v), h);
            if v.is_nan() {
                assert!(widen(h).is_nan());
            }
        }
        for i in 0..1u32 << 25 {
            // sign, exponent 0 or 255, every mantissa
            let top: u32 = if i & (1 << 23) != 0 { 0x7f80_0000 } else { 0 };
            kept(((i >> 24) << 31) | top | (i & 0x7f_ffff));
        }
        for hi in 0..1u32 << 16 {
            for lo in [0u32, 1, 0x7fff, 0x8000, 0x8001, 0xffff] {
                kept((hi << 16) | lo);
            }
        }
        let mut state: u64 = 1863;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };
        for _ in 0..1usize << 22 {
            kept(next());
        }
        assert!(round(-f32::NAN).is_nan()); // a NaN modulation stays NaN
    }

    /// Mirrors host.zig:141: rotary positions: the prompt on the diagonal, the
    /// image centred, the frame held at the prompt's length.
    #[test]
    fn rotary_positions_the_prompt_on_the_diagonal_the_image_centred_the_frame_held() {
        let text = 3;
        let rows = 4;
        let columns = 6;
        let n = (text + rows * columns) * 64;
        let mut cos = vec![0.0f32; n];
        let mut sin = vec![0.0f32; n];
        rotary(&mut cos, &mut sin, text, rows, columns);
        // channel 0 of each axis turns by its position (frequency 1): frame at
        // 0, height at 8, width at 36
        assert!((2.0f32.sin() - sin[2 * 64]).abs() < 1e-6);
        assert!((2.0f32.sin() - sin[2 * 64 + 8]).abs() < 1e-6);
        let first = text * 64;
        assert!((3.0f32.sin() - sin[first]).abs() < 1e-6);
        assert!(((-2.0f32).sin() - sin[first + 8]).abs() < 1e-6);
        assert!(((-3.0f32).sin() - sin[first + 36]).abs() < 1e-6);
        let last = (text + rows * columns - 1) * 64;
        assert!((1.0f32.sin() - sin[last + 8]).abs() < 1e-6);
        assert!((2.0f32.sin() - sin[last + 36]).abs() < 1e-6);
    }

    /// Mirrors host.zig:164: project sums in fp32 and rounds once.
    #[test]
    fn project_sums_in_fp32_and_rounds_once() {
        let row = [
            bf16(1.0),
            bf16(2.0),
            bf16(3.0),
            bf16(4.0),
            bf16(5.0),
            bf16(6.0),
            bf16(7.0),
            bf16(8.0),
            bf16(9.0),
            bf16(0.5),
        ];
        let w: Vec<u16> = row.iter().chain(row.iter()).copied().collect();
        let x = [1.0f32; 10];
        let mut y = [0.0f32; 2];
        project(&w, &x, &mut y);
        assert_eq!(45.5, y[0]);
        assert_eq!(45.5, y[1]);
    }
}
