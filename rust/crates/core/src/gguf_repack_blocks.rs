//! Serialized field extraction only. All input/output sizes and finite half
//! fields are checked by the public API.
//!
//! Port of `zig/src/core/gguf_repack_blocks.zig` (152 lines). The half
//! decoding is hand-written (no native half type), the output view is a
//! struct of borrowed slices, and every loop keeps upstream's order so the
//! packed words and coefficient offsets are bit for bit the same. Upstream
//! has no tests in the file; the walks here pin the packing per kind and
//! check the extractor element by element against the independent FP64
//! definition in [`crate::gguf_repack_ref`].

use crate::gguf_tensor::Kind;

/// An IEEE half widened to f32, infinities and NaNs included as they are.
///
/// Upstream: `gguf_repack_blocks.zig:4  fn half`.
pub(crate) fn half(b: &[u8], at: usize) -> f32 {
    let u = u16::from(b[at]) | (u16::from(b[at + 1]) << 8);
    let sign = u32::from(u & 0x8000) << 16;
    let exp = (u >> 10) & 0x1f;
    let mant = u32::from(u & 0x3ff);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // subnormal: shift the mantissa up to a leading one, lowering
            // the exponent from 2^-14
            let mut m = mant;
            let mut e: u32 = 127 - 15 + 1;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((u32::from(exp) + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Why a block is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NonFiniteQuantScale,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NonFiniteQuantScale")
    }
}

impl std::error::Error for Error {}

/// Every block's scale and second half must be finite.
///
/// Upstream: `gguf_repack_blocks.zig:7  pub fn validate`.
///
/// # Errors
/// [`Error::NonFiniteQuantScale`] for an infinity or a NaN in a half field.
pub fn validate(kind: Kind, src: &[u8]) -> Result<(), Error> {
    let size = kind.block().bytes;
    let mut at = 0;
    while at < src.len() {
        let b = &src[at..at + size];
        let d_at: usize = match kind {
            Kind::Q2K => 80,
            Kind::Q3K => 108,
            Kind::Q6K => 208,
            _ => 0,
        };
        if !half(b, d_at).is_finite() {
            return Err(Error::NonFiniteQuantScale);
        }
        match kind {
            Kind::Q4_1 | Kind::Q5_1 | Kind::Q4K | Kind::Q5K if !half(b, 2).is_finite() => {
                return Err(Error::NonFiniteQuantScale);
            }
            Kind::Q2K if !half(b, 82).is_finite() => {
                return Err(Error::NonFiniteQuantScale);
            }
            _ => {}
        }
        at += size;
    }
    Ok(())
}

/// The caller's output arrays, with the running block base.
///
/// Upstream: `gguf_repack_blocks.zig:26  const Output`.
struct Output<'a> {
    bits: u8,
    group: usize,
    base: usize,
    words: &'a mut [u32],
    scales: &'a mut [f32],
    biases: &'a mut [f32],
}

impl Output<'_> {
    /// Write group `g`'s scale and bias.
    ///
    /// Upstream: `gguf_repack_blocks.zig:33  fn coefficient`.
    fn coefficient(&mut self, g: usize, s: f32, b: f32) {
        let at = self.base / self.group + g;
        self.scales[at] = s;
        self.biases[at] = b;
    }

    /// Pack element `i`'s code at its bit position, across a word boundary
    /// when it straddles one.
    ///
    /// Upstream: `gguf_repack_blocks.zig:38  fn code`.
    fn code(&mut self, i: usize, v: u8) {
        let element = self.base + i;
        let bit = (element % 32) * usize::from(self.bits);
        let at = element / 32 * usize::from(self.bits) + bit / 32;
        let shift = bit % 32;
        self.words[at] |= u32::from(v) << shift;
        if shift + usize::from(self.bits) > 32 {
            self.words[at + 1] |= u32::from(v) >> (32 - shift);
        }
    }
}

/// The 32-value block formats: one scale, a center (or a minimum), and 4-,
/// 5- or 8-bit codes.
///
/// Upstream: `gguf_repack_blocks.zig:47  fn small`.
fn small(kind: Kind, b: &[u8], out: &mut Output<'_>) {
    let d = half(b, 0);
    let center: f32 = match kind {
        Kind::Q4_0 => 8.0,
        Kind::Q5_0 => 16.0,
        Kind::Q8_0 => 128.0,
        _ => 0.0,
    };
    let bias = if kind == Kind::Q4_1 || kind == Kind::Q5_1 {
        half(b, 2)
    } else {
        -center * d
    };
    out.coefficient(0, d, bias);
    if kind == Kind::Q8_0 {
        for (i, v) in b[2..].iter().enumerate() {
            out.code(i, *v ^ 0x80);
        }
        return;
    }
    let q_at: usize = match kind {
        Kind::Q4_0 => 2,
        Kind::Q4_1 => 4,
        Kind::Q5_0 => 6,
        Kind::Q5_1 => 8,
        _ => unreachable!(),
    };
    let h_at: usize = if kind == Kind::Q5_1 { 4 } else { 2 };
    let h: u32 = if kind == Kind::Q5_0 || kind == Kind::Q5_1 {
        u32::from(b[h_at])
            | (u32::from(b[h_at + 1]) << 8)
            | (u32::from(b[h_at + 2]) << 16)
            | (u32::from(b[h_at + 3]) << 24)
    } else {
        0
    };
    for i in 0..16 {
        let lo = (((h >> i) & 1) * 16) as u8;
        let hi = (((h >> (i + 16)) & 1) * 16) as u8;
        out.code(i, (b[q_at + i] & 15) | lo);
        out.code(i + 16, (b[q_at + i] >> 4) | hi);
    }
}

/// Group `g`'s six-bit scale and minimum, split across the table.
///
/// Upstream: `gguf_repack_blocks.zig:77  fn sixBit`.
fn six_bit(q: &[u8], g: usize) -> (u8, u8) {
    if g < 4 {
        return (q[g] & 63, q[g + 4] & 63);
    }
    (
        (q[g + 4] & 15) | ((q[g - 4] >> 6) << 4),
        (q[g + 4] >> 4) | ((q[g] >> 6) << 4),
    )
}

/// The 256-value four- and five-bit formats.
///
/// Upstream: `gguf_repack_blocks.zig:81  fn fourFive`.
fn four_five(kind: Kind, b: &[u8], out: &mut Output<'_>) {
    let d = half(b, 0);
    let m = half(b, 2);
    let q_at: usize = if kind == Kind::Q5K { 48 } else { 16 };
    for g in 0..8 {
        let (s, mn) = six_bit(&b[4..16], g);
        out.coefficient(g, d * f32::from(s), -m * f32::from(mn));
        for j in 0..32 {
            let shift = 4 * (g % 2);
            let mut q = (b[q_at + 32 * (g / 2) + j] >> shift) & 15;
            if kind == Kind::Q5K {
                q |= ((b[16 + j] >> g) & 1) << 4;
            }
            out.code(g * 32 + j, q);
        }
    }
}

/// The 256-value six-bit format.
///
/// Upstream: `gguf_repack_blocks.zig:96  fn six`.
fn six(b: &[u8], out: &mut Output<'_>) {
    let d = half(b, 208);
    for g in 0..16 {
        let signed = b[192 + g] as i8;
        let scale = d * f32::from(signed);
        out.coefficient(g, scale, -32.0 * scale);
    }
    for n in 0..2 {
        for j in 0..32 {
            for quarter in 0..4 {
                let low = b[n * 64 + j + (quarter % 2) * 32];
                let l = (low >> ((quarter / 2) * 4)) & 15;
                let h = (b[128 + n * 32 + j] >> (quarter * 2)) & 3;
                out.code(n * 128 + quarter * 32 + j, l | (h << 4));
            }
        }
    }
}

/// The 256-value three-bit format.
///
/// Upstream: `gguf_repack_blocks.zig:110  fn three`.
fn three(b: &[u8], out: &mut Output<'_>) {
    let d = half(b, 108);
    // The scale bytes split into four groups of four low nibbles, plus four
    // 2-bit planes.
    for g in 0..16 {
        let byte = b[96 + g % 8];
        let low = (byte >> ((g / 8) * 4)) & 15;
        let high = (b[104 + g % 4] >> (2 * (g / 4))) & 3;
        let signed = i16::from(low | (high << 4)) - 32;
        let scale = d * f32::from(signed);
        out.coefficient(g, scale, -4.0 * scale);
    }
    for n in 0..2 {
        for run in 0..4 {
            for j in 0..32 {
                let low = (b[32 + n * 32 + j] >> (2 * run)) & 3;
                let high = (b[j] >> (n * 4 + run)) & 1;
                out.code(n * 128 + run * 32 + j, low | (high << 2));
            }
        }
    }
}

/// The 256-value two-bit format.
///
/// Upstream: `gguf_repack_blocks.zig:127  fn two`.
fn two(b: &[u8], out: &mut Output<'_>) {
    let d = half(b, 80);
    let m = half(b, 82);
    for (g, v) in b[..16].iter().enumerate() {
        out.coefficient(g, d * f32::from(*v & 15), -m * f32::from(*v >> 4));
    }
    for n in 0..2 {
        for run in 0..4 {
            for j in 0..32 {
                out.code(
                    n * 128 + run * 32 + j,
                    (b[16 + n * 32 + j] >> (2 * run)) & 3,
                );
            }
        }
    }
}

/// Extract every block's codes and coefficients into the caller's arrays.
///
/// Upstream: `gguf_repack_blocks.zig:135  pub fn write`.
///
/// `bits` is the packed code width, `group` the elements per scale, and the
/// words are zeroed first. Indexing past the caller's arrays is the caller's
/// bug, as upstream's unchecked slices are.
pub fn write(
    kind: Kind,
    src: &[u8],
    bits: u8,
    group: usize,
    words: &mut [u32],
    scales: &mut [f32],
    biases: &mut [f32],
) {
    words.fill(0);
    let block = kind.block();
    let mut out = Output {
        bits,
        group,
        base: 0,
        words,
        scales,
        biases,
    };
    let mut at = 0;
    while at < src.len() {
        let b = &src[at..at + block.bytes];
        match kind {
            Kind::Q4_0 | Kind::Q4_1 | Kind::Q5_0 | Kind::Q5_1 | Kind::Q8_0 => {
                small(kind, b, &mut out);
            }
            Kind::Q4K | Kind::Q5K => four_five(kind, b, &mut out),
            Kind::Q6K => six(b, &mut out),
            Kind::Q3K => three(b, &mut out),
            Kind::Q2K => two(b, &mut out),
            _ => unreachable!(),
        }
        out.base += block.values;
        at += block.bytes;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_repack_ref as reference;

    /// The arrays one block's extraction writes.
    fn extract(kind: Kind, src: &[u8]) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
        let g = reference::geometry(kind);
        let values = src.len() / g.bytes * g.values;
        let mut words = vec![0u32; values * usize::from(g.bits) / 32];
        let mut scales = vec![0f32; values / g.group];
        let mut biases = vec![0f32; values / g.group];
        write(
            kind,
            src,
            g.bits,
            g.group,
            &mut words,
            &mut scales,
            &mut biases,
        );
        (words, scales, biases)
    }

    /// Deterministic bytes for a block, with the half fields replaced by
    /// finite values (1.0 for the scale, 0.5 for a second half).
    fn block(kind: Kind, seed: u64) -> Vec<u8> {
        let g = reference::geometry(kind);
        let mut b = vec![0u8; g.bytes];
        let mut x = seed | 1;
        for v in b.iter_mut() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *v = x as u8;
        }
        for at in g.halves {
            let v = if *at == 0 { 1.0f32 } else { 0.5f32 };
            // f16 bits for 1.0 and 0.5
            let bits: u16 = if v == 1.0 { 0x3c00 } else { 0x3800 };
            b[*at..*at + 2].copy_from_slice(&bits.to_le_bytes());
        }
        b
    }

    /// Every extractor agrees with the independent FP64 definition element by
    /// element: value = scale * code + bias, within f32's rounding.
    #[test]
    fn every_extractor_agrees_with_the_independent_definition() {
        for kind in reference::KINDS {
            let src = block(kind, 0x9e37_79b9_7f4a_7c15);
            let (words, scales, biases) = extract(kind, &src);
            let g = reference::geometry(kind);
            let values = g.values;
            for i in 0..values {
                // read back the packed code with the extractor's own layout
                let bit = (i % 32) * usize::from(g.bits);
                let at = i / 32 * usize::from(g.bits) + bit / 32;
                let shift = bit % 32;
                let mut q = words[at] >> shift;
                if shift + usize::from(g.bits) > 32 {
                    q |= words[at + 1] << (32 - shift);
                }
                q &= (1u32 << g.bits) - 1;
                let got = scales[i / g.group] * q as f32 + biases[i / g.group];
                let want = reference::value(kind, &src, i).unwrap() as f32;
                assert!(
                    (f64::from(got) - f64::from(want)).abs() <= 1e-3 * (1.0 + want.abs() as f64),
                    "{kind:?} element {i}: got {got}, want {want}"
                );
            }
        }
    }

    /// The 32-value formats: the scale, the centered or minimum bias, and
    /// q8_0's byte XOR with 128.
    #[test]
    fn small_formats_center_or_offset_their_codes() {
        // q8_0: d = 1, element 0's byte 128 is code 0, byte 255 is 127
        let mut b = vec![0u8; 34];
        b[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[2] = 128;
        b[3] = 255;
        let (words, scales, biases) = extract(Kind::Q8_0, &b);
        assert_eq!((scales[0], biases[0]), (1.0, -128.0));
        assert_eq!(words[0] & 0xff, 0);
        assert_eq!((words[0] >> 8) & 0xff, 127);

        // q4_0: d = 2, element 0's low nibble 15 and element 16's high nibble 1
        let mut b = vec![0u8; 18];
        b[..2].copy_from_slice(&0x4000u16.to_le_bytes());
        b[2] = 0x1f;
        let (words, scales, biases) = extract(Kind::Q4_0, &b);
        assert_eq!((scales[0], biases[0]), (2.0, -16.0));
        assert_eq!(words[0] & 0xf, 15);
        assert_eq!(words[2] & 0xf, 1);

        // q4_1: the second half is added, not centered
        let mut b = vec![0u8; 20];
        b[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        b[4] = 0x03;
        let (_, scales, biases) = extract(Kind::Q4_1, &b);
        assert_eq!((scales[0], biases[0]), (1.0, 0.5));

        // q5_0: the fifth bit planes sit at 2..6
        let mut b = vec![0u8; 22];
        b[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[6] = 0x0f; // element 0's low four bits
        b[2] = 0b1; // element 0's fifth bit
        b[4] = 0b1; // element 16's fifth bit
        let (words, _, _) = extract(Kind::Q5_0, &b);
        assert_eq!(words[0] & 0x1f, 0x1f);
        assert_eq!((words[2] >> 16) & 0x1f, 0x10);
    }

    /// The 256-value formats: six-bit scales, the q5_k high bits, the q6_k
    /// signed scales and the q3_k two-bit planes.
    #[test]
    fn large_formats_split_their_scales_and_planes() {
        // q4_k: d = 1, min = 0.5; group 0's six-bit scale is 3
        let mut b = vec![0u8; 144];
        b[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        b[4] = 3;
        b[16] = 0x21;
        let (words, scales, biases) = extract(Kind::Q4K, &b);
        assert_eq!((scales[0], biases[0]), (3.0, -0.0));
        assert_eq!(words[0] & 0xf, 1);
        assert_eq!(words[4] & 0xf, 2);

        // q5_k: the same scales, with a fifth bit from bytes 16..48
        let mut b = vec![0u8; 176];
        b[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[48] = 0x01;
        b[16] = 0b1;
        let (words, _, _) = extract(Kind::Q5K, &b);
        assert_eq!(words[0] & 0x1f, 0x11);

        // q6_k: group 0's scale byte 0xff is -1
        let mut b = vec![0u8; 210];
        b[208..210].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[192] = 0xff;
        b[0] = 5;
        b[128] = 3;
        let (words, scales, biases) = extract(Kind::Q6K, &b);
        assert_eq!((scales[0], biases[0]), (-1.0, 32.0));
        assert_eq!(words[0] & 0x3f, 5 | (3 << 4));

        // q3_k: group 0's scale is byte 96's low nibble minus 32
        let mut b = vec![0u8; 110];
        b[108..110].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[96] = 4; // the low nibble
        b[104] = 2; // the high two bits: 4 | 2 << 4 = 36, minus 32 is 4
        b[32] = 0b0000_0011;
        b[0] = 0b1;
        let (words, scales, biases) = extract(Kind::Q3K, &b);
        assert_eq!((scales[0], biases[0]), (4.0, -16.0));
        assert_eq!(words[0] & 0x7, 0b111);

        // q2_k: byte 0's low nibble is group 0's scale, high nibble its minimum
        let mut b = vec![0u8; 84];
        b[80..82].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[82..84].copy_from_slice(&0x3800u16.to_le_bytes());
        b[0] = 0x11;
        b[16] = 0b0000_0010;
        let (words, scales, biases) = extract(Kind::Q2K, &b);
        assert_eq!((scales[0], biases[0]), (1.0, -0.5));
        assert_eq!(words[0] & 0x3, 2);
    }

    /// A non-finite scale or minimum is refused before any extraction, and a
    /// finite block passes.
    #[test]
    fn non_finite_halves_are_refused() {
        let mut b = vec![0u8; 18];
        b[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        assert_eq!(validate(Kind::Q4_0, &b), Ok(()));
        b[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert_eq!(validate(Kind::Q4_0, &b), Err(Error::NonFiniteQuantScale));
        // two blocks: the second one's scale is checked too
        let mut b = vec![0u8; 36];
        b[18..20].copy_from_slice(&0xfc00u16.to_le_bytes());
        assert_eq!(validate(Kind::Q4_0, &b), Err(Error::NonFiniteQuantScale));
        // q2_k checks its minimum at 82 as well as its scale at 80
        let mut b = vec![0u8; 84];
        b[80..82].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[82..84].copy_from_slice(&0x7e00u16.to_le_bytes());
        assert_eq!(validate(Kind::Q2K, &b), Err(Error::NonFiniteQuantScale));
        // an empty source has nothing to check
        assert_eq!(validate(Kind::Q6K, &[]), Ok(()));
    }
}
