//! MLX's affine layout on the host at any group and code width; at 4 bits in
//! groups of 64 it is `affine4_host`'s.
//!
//! Port of `zig/src/living/affine.zig` (127 lines).

use tensorfold_core::bf16_round;

use crate::family::Quant;

/// A bf16 bit pattern as f32.
///
/// Upstream: `affine.zig:6  pub fn f32of`.
pub fn f32of(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// The nearest bf16, ties to even; NaN stays NaN.
///
/// Upstream: `affine.zig:11  pub const bf16of`.
pub fn bf16of(x: f32) -> u16 {
    bf16_round::bits(x)
}

/// u32 words `n` values take at `q`'s width.
///
/// Upstream: `affine.zig:14  pub fn wordsOf`.
pub fn words_of(q: Quant, n: usize) -> usize {
    n * q.bits as usize / 32
}

/// Row-major values from codes, scales and biases: `scale * code + bias` in
/// f32 (the rows a whole number of groups).
///
/// Upstream: `affine.zig:19  pub fn dequantize`.
pub fn dequantize(q: Quant, words: &[u32], scales: &[u16], biases: &[u16], out: &mut [f32]) {
    let per = 32 / q.bits as usize;
    let mask: u32 = ((1u64 << q.bits) - 1) as u32;
    for (i, o) in out.iter_mut().enumerate() {
        let c = (words[i / per] >> (q.bits as usize * (i % per))) & mask;
        *o = f32of(scales[i / q.group]) * c as f32 + f32of(biases[i / q.group]);
    }
}

/// Codes, scales and biases for row-major values: a group's minimum is its
/// bias, its range over the top code its scale.
///
/// Upstream: `affine.zig:29  pub fn quantize`.
pub fn quantize(q: Quant, values: &[f32], words: &mut [u32], scales: &mut [u16], biases: &mut [u16]) {
    encode(q, values, words, scales, biases, false);
}

/// Fit a new learned group to a grid whose endpoint codes are present before
/// the ordinary writer sees it.
///
/// Upstream: `affine.zig:34  pub fn quantizeFixed`.
pub fn quantize_fixed(
    q: Quant,
    values: &[f32],
    words: &mut [u32],
    scales: &mut [u16],
    biases: &mut [u16],
) {
    encode(q, values, words, scales, biases, true);
}

fn encode(
    q: Quant,
    values: &[f32],
    words: &mut [u32],
    scales: &mut [u16],
    biases: &mut [u16],
    fixed: bool,
) {
    debug_assert_eq!(32 % q.bits, 0);
    let per = 32 / q.bits as usize;
    let top: f32 = ((1u64 << q.bits) - 1) as f32;
    words.fill(0);
    for g in 0..values.len() / q.group {
        let v = &values[g * q.group..][..q.group];
        let lo = v.iter().fold(f32::INFINITY, |a, b| a.min(*b));
        let hi = v.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
        biases[g] = bf16of(lo);
        if fixed && f32of(biases[g]) == 0.0 {
            biases[g] = 0;
        }
        let b = f32of(biases[g]);
        // Use the stored bias for the range; near an exponent seam it can
        // have a coarser f32 grid than lo.
        let range = if fixed {
            if lo == hi { 0.0 } else { (hi - b).max(0.0) }
        } else {
            hi - lo
        };
        scales[g] = bf16of(range / top);
        let s = f32of(scales[g]);
        for (x, i) in v.iter().zip(g * q.group..) {
            // A rounded bias can push every code away from an endpoint in a
            // narrow group far from zero.
            let invalid = fixed && (!s.is_finite() || !b.is_finite());
            let c: u32 = if s == 0.0 || invalid || (fixed && *x == lo) {
                0
            } else if fixed && *x == hi {
                top as u32
            } else {
                (((*x - b) / s).round().max(0.0).min(top)) as u32
            };
            words[i / per] |= c << (q.bits as usize * (i % per));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `affine.zig:68  test "a row at 4 bits in groups of 32 lands
    /// within half a step of each value, a flat group exactly on its bias"`.
    #[test]
    fn a_row_lands_within_half_a_step() {
        let q = Quant { bits: 4, group: 32 };
        let mut values = [0f32; 3 * 32];
        for (i, v) in values.iter_mut().enumerate() {
            *v = (i as f32 * 0.41).sin() * 0.07;
        }
        values[64..].fill(-0.03);
        let mut words = vec![0u32; words_of(q, 3 * 32)];
        let mut scales = [0u16; 3];
        let mut biases = [0u16; 3];
        quantize(q, &values, &mut words, &mut scales, &mut biases);
        let mut back = [0f32; 3 * 32];
        dequantize(q, &words, &scales, &biases, &mut back);
        for (i, (v, b)) in values.iter().zip(back).enumerate() {
            assert!(
                (v - b).abs() <= f32of(scales[i / 32]) * 0.51 + 1e-3,
                "row {i}"
            );
        }
        for b in &back[64..] {
            assert_eq!(*b, f32of(bf16of(-0.03)));
        }
        // written again from what it reads back, a row is the same codes: a
        // save's values are a fixed point
        let mut again = vec![0u32; words_of(q, 3 * 32)];
        let mut s2 = [0u16; 3];
        let mut b2 = [0u16; 3];
        quantize(q, &back, &mut again, &mut s2, &mut b2);
        let mut back2 = [0f32; 3 * 32];
        dequantize(q, &again, &s2, &b2, &mut back2);
        for (x, y) in back.iter().zip(back2) {
            assert!((x - y).abs() < 1e-6);
        }
    }

    /// Upstream: `affine.zig:91  test "8-bit codes pack four a word"`.
    #[test]
    fn eight_bit_codes_pack_four_a_word() {
        let q = Quant { bits: 8, group: 32 };
        let mut values = [0f32; 32];
        for (i, v) in values.iter_mut().enumerate() {
            *v = i as f32 / 31.0;
        }
        let mut words = [0u32; 8];
        let mut s = [0u16; 1];
        let mut b = [0u16; 1];
        quantize(q, &values, &mut words, &mut s, &mut b);
        let mut back = [0f32; 32];
        dequantize(q, &words, &s, &b, &mut back);
        for (v, x) in values.iter().zip(back) {
            assert!((v - x).abs() <= f32of(s[0]) * 0.51 + 1e-3, "{v} vs {x}");
        }
    }


    /// A deterministic stand-in for Zig's seeded PRNG.
    struct Rng(u64);

    impl Rng {
        fn float(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / (1u64 << 24) as f32
        }

        fn boolean(&mut self) -> bool {
            self.float() < 0.5
        }

        fn normal(&mut self) -> f32 {
            let u1 = self.float().max(f32::MIN_POSITIVE);
            let u2 = self.float();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        }
    }

    fn bits(xs: &[f32]) -> Vec<u32> {
        xs.iter().map(|x| x.to_bits()).collect()
    }

    /// Upstream: `pocket_round_test.zig:85  test "learned fixed point:
    /// generated affine groups retain values and packing in the ordinary
    /// encoder"`.
    #[test]
    fn the_affine_groups_are_a_fixed_point() {
        let mut rng = Rng(1807);
        for f in crate::families::ALL {
            let q = f.quant;
            let g = q.group;
            for trial in 0..20000 {
                let spread = 10f32.powf(-38.0 + 70.0 * rng.float());
                let offset = spread * 256.0 * rng.float() * if rng.boolean() { 1.0 } else { -1.0 };
                let values: Vec<f32> = (0..g)
                    .map(|_| match trial % 6 {
                        0 => spread * rng.normal(),
                        1 | 2 => offset + spread * rng.normal(),
                        3 => offset,
                        4 => {
                            if rng.boolean() {
                                -0.0
                            } else {
                                0.0
                            }
                        }
                        _ => offset + offset * 2f32.powi(-22) * rng.normal(),
                    })
                    .collect();
                let mut w = vec![0u32; words_of(q, g)];
                let mut s = [0u16; 1];
                let mut b = [0u16; 1];
                quantize_fixed(q, &values, &mut w, &mut s, &mut b);
                let mut once = vec![0f32; g];
                dequantize(q, &w, &s, &b, &mut once);
                let mut w2 = vec![0u32; words_of(q, g)];
                let mut s2 = [0u16; 1];
                let mut b2 = [0u16; 1];
                quantize(q, &once, &mut w2, &mut s2, &mut b2);
                let mut twice = vec![0f32; g];
                dequantize(q, &w2, &s2, &b2, &mut twice);
                assert_eq!(bits(&once), bits(&twice), "trial {trial}");
                assert_eq!(w, w2);
                assert_eq!(s, s2);
                assert_eq!(b, b2);
                // Endpoint pinning adds at most the grid's bf16 endpoint
                // error to nearest-code rounding error.
                let lo = values.iter().fold(f32::INFINITY, |a, x| a.min(*x));
                let hi = values.iter().fold(f32::NEG_INFINITY, |a, x| a.max(*x));
                let step = f32of(s[0]);
                let endpoint = (f32of(b[0]) - lo).abs() + (15.0 * step - (hi - lo)).abs();
                for (v, x) in values.iter().zip(&once) {
                    assert!((v - x).abs() <= 0.51 * step + endpoint, "{v} vs {x}");
                }
            }
        }
    }

    /// Upstream: `affine.zig:104  test "living bf16of: the old spelling's bits
    /// on every zero, subnormal, infinity, NaN and tie"`. The random tail uses
    /// a deterministic stand-in for Zig's PRNG.
    #[test]
    fn bf16of_matches_the_old_spelling() {
        fn spelled(x: f32) -> u16 {
            let u = x.to_bits();
            if x.is_nan() {
                return ((u >> 16) | 0x40) as u16;
            }
            ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
        }

        fn kept(u: u32) {
            let v = f32::from_bits(u);
            let h = bf16of(v);
            assert_eq!(spelled(v), h, "{u:#x}");
            if v.is_nan() {
                assert!(f32of(h).is_nan());
            }
        }

        for i in 0..(1u32 << 25) {
            let top: u32 = if i & (1 << 23) != 0 { 0x7f80_0000 } else { 0 };
            kept(((i >> 24) << 31) | top | (i & 0x7f_ffff));
        }
        for hi in 0..(1u32 << 16) {
            for lo in [0u32, 1, 0x7fff, 0x8000, 0x8001, 0xffff] {
                kept((hi << 16) | lo);
            }
        }
        let mut state = 1863u64;
        for _ in 0..(1usize << 22) {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            kept((state >> 32) as u32);
        }
    }
}
