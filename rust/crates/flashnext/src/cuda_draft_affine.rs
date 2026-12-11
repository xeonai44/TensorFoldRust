//! An optional group-32 affine proposal head; the main checkpoint and its
//! verifier remain unchanged.
//!
//! Port of `zig/src/families/flashnext/cuda_draft_affine.zig` (91 lines).

/// The bf16 bits of a value, round to nearest even (cuda_draft_affine.zig:4).
pub fn bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    (bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1) >> 16) as u16
}

/// The bf16 value at element `i` of the little-endian u16 bytes
/// (cuda_draft_affine.zig:9).
fn value(bytes: &[u8], i: usize) -> f32 {
    let h = u16::from_le_bytes(bytes[i * 2..][..2].try_into().expect("two bytes"));
    f32::from_bits(u32::from(h) << 16)
}

/// A value's 4-bit code: clamped to 0..=15, then rounded half to even
/// (cuda_draft_affine.zig:13).
fn code(x: f32) -> u8 {
    let bounded = x.clamp(0.0, 15.0);
    let lo = bounded.floor();
    let integer = lo as u8;
    let fraction = bounded - lo;
    integer + u8::from(fraction > 0.5 || (fraction == 0.5 && integer & 1 == 1))
}

/// The refusals of a proposal row (upstream's `error.UnexpectedTensor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnexpectedTensor;

impl std::fmt::Display for UnexpectedTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnexpectedTensor")
    }
}

impl std::error::Error for UnexpectedTensor {}

/// Codes use the FP32 range before its BF16 table rounding, matching the
/// Python proposal-head recipe (cuda_draft_affine.zig:22).
///
/// # Errors
/// [`UnexpectedTensor`] for a bad length, a non-finite value or scale.
pub fn row(
    input: &[u8],
    words: &mut [u8],
    scales: &mut [u8],
    biases: &mut [u8],
) -> Result<(), UnexpectedTensor> {
    let n = input.len() / 2;
    if n == 0
        || n % 32 != 0
        || input.len() != n * 2
        || words.len() != n / 2
        || scales.len() != n / 16
        || biases.len() != scales.len()
    {
        return Err(UnexpectedTensor);
    }
    for group in 0..n / 32 {
        let at = group * 32;
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for i in 0..32 {
            let v = value(input, at + i);
            if !v.is_finite() {
                return Err(UnexpectedTensor);
            }
            lo = lo.min(v);
            hi = hi.max(v);
        }
        let scale = ((hi - lo) / 15.0).max(1e-8);
        if !scale.is_finite() {
            return Err(UnexpectedTensor);
        }
        scales[group * 2..][..2].copy_from_slice(&bf16(scale).to_le_bytes());
        biases[group * 2..][..2].copy_from_slice(&bf16(lo).to_le_bytes());
        for j in 0..16 {
            let low = code((value(input, at + j * 2) - lo) / scale);
            let high = code((value(input, at + j * 2 + 1) - lo) / scale);
            words[group * 16 + j] = low | (high << 4);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's first walk (cuda_draft_affine.zig:48): known nearest-even
    /// ties, and a flat row stays on its exact bias.
    #[test]
    fn the_codes_have_known_ties_and_a_flat_row_stays_on_its_bias() {
        let mut input = [0u8; 128];
        for i in 0..64 {
            let v = if i < 32 { (i.min(30)) as f32 / 2.0 } else { 7.0 };
            input[i * 2..][..2].copy_from_slice(&bf16(v).to_le_bytes());
        }
        let mut words = [0u8; 32];
        let mut scales = [0u8; 4];
        let mut biases = [0u8; 4];
        row(&input, &mut words, &mut scales, &mut biases).unwrap();
        assert_eq!(words[0], 0x00);
        assert_eq!(words[1], 0x21);
        assert_eq!(words[2], 0x22);
        assert_eq!(u16::from_le_bytes(scales[0..2].try_into().unwrap()), 0x3f80);
        assert_eq!(u16::from_le_bytes(biases[2..4].try_into().unwrap()), 0x40e0);
        assert!(words[16..].iter().all(|b| *b == 0));
        input[0..2].copy_from_slice(&0x7f80u16.to_le_bytes());
        assert_eq!(
            row(&input, &mut words, &mut scales, &mut biases),
            Err(UnexpectedTensor)
        );
    }

    /// Upstream's second walk (cuda_draft_affine.zig:65): the approximation
    /// is bounded per value against an independent FP64 dequantizer.
    #[test]
    fn the_approximation_is_bounded_per_value() {
        let mut input = [0u8; 128];
        for i in 0..64 {
            let v = ((i as f32) * 0.37).sin() * 0.05;
            input[i * 2..][..2].copy_from_slice(&bf16(v).to_le_bytes());
        }
        let mut words = [0u8; 32];
        let mut scales = [0u8; 4];
        let mut biases = [0u8; 4];
        row(&input, &mut words, &mut scales, &mut biases).unwrap();
        for g in 0..2 {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for i in 0..32 {
                let v = f64::from(value(&input, g * 32 + i));
                lo = lo.min(v);
                hi = hi.max(v);
            }
            let scale = (hi - lo) / 15.0;
            let stored_s = f64::from(value(&scales, g));
            let stored_b = f64::from(value(&biases, g));
            let bound = scale * 0.50001 + 15.0 * (stored_s - scale).abs() + (stored_b - lo).abs();
            for i in 0..32 {
                let at = g * 32 + i;
                let q = (words[at / 2] >> ((at % 2) * 4)) & 15;
                let back = f64::from(q) * stored_s + stored_b;
                assert!((back - f64::from(value(&input, at))).abs() <= bound);
            }
        }
    }
}
