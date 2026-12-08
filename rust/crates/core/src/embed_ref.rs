//! Token rows in float64 at their rounding points: MLX's affine
//! dequantize and a bf16 scale.
//!
//! Port of `zig/src/core/embed_ref.zig` (47 lines).

use crate::bf16_round::round32;

/// Code i of an MLX row packed `bits` wide in little-endian u32 words, low
/// code first (a code may cross a word) (upstream embed_ref.zig:5 code).
pub fn code(row: &[u32], i: usize, bits: u32) -> u32 {
    let bit = i * bits as usize;
    let sh = (bit % 32) as u32;
    let mut v: u64 = row[bit / 32] as u64;
    if sh + bits > 32 {
        v |= (row[bit / 32 + 1] as u64) << 32;
    }
    ((v >> sh) & ((1u64 << bits) - 1)) as u32
}

/// MLX's dequantize, q s + b in fp32 then bf16, times the bf16 `scale`
/// (None: none) in fp32 then bf16 again (upstream embed_ref.zig:14
/// affine).
pub fn affine(q: u32, s: f64, b: f64, scale: Option<f64>) -> f64 {
    // q s is exact in fp32
    let e: f32 = q as f32 * s as f32 + b as f32;
    let v = round32(e);
    let Some(x) = scale else {
        return v as f64;
    };
    // exact in float64: two bf16 values
    let p: f32 = (v as f64 * x) as f32;
    round32(p) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlxs_packing_codes_in_order_across_word_edges_at_every_width() {
        // upstream embed_ref.zig:23's test
        let mut rng = tensorfold_core_rng();
        for bits in [2u32, 3, 4, 5, 6, 8] {
            let mut want = [0u32; 128];
            let mut row = [0u32; 33];
            for q in want.iter_mut() {
                *q = rng() & ((1u32 << bits) - 1);
            }
            // fill row from want
            for (i, q) in want.iter().enumerate() {
                let bit = i * bits as usize;
                row[bit / 32] |= q << (bit % 32);
                if bit % 32 + bits as usize > 32 {
                    row[bit / 32 + 1] |= q >> (32 - bit % 32);
                }
            }
            for (i, q) in want.iter().enumerate() {
                assert_eq!(*q, code(&row, i, bits), "bits {bits} code {i}");
            }
        }
        assert_eq!(code(&[0x8765_4321], 7, 4), 8); // the top nibble is code 7
    }

    /// The port's deterministic uniform u32.
    fn tensorfold_core_rng() -> impl FnMut() -> u32 {
        let mut state = 11u64;
        move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (z ^ (z >> 31)) as u32
        }
    }

    #[test]
    fn the_rounding_points_the_bf16_value_before_the_scale_and_the_scales_product_rounded_once() {
        // upstream embed_ref.zig:37's test
        assert_eq!(affine(3, 0.5, -1.0, None), 3.0 * 0.5 - 1.0);
        assert_eq!(affine(15, 2.0, 1.0, Some(1.0)), 31.0); // exact throughout
        // 1 + 2^-8 rounds to 1 (a tie to even) before the scale: times 3
        // gives 3, where the unrounded value gives 3 + 2^-6
        assert_eq!(affine(1, 1.0, 2f64.powi(-8), Some(3.0)), 3.0);
        assert_eq!(round32(((1.0 + 2f64.powi(-8)) * 3.0) as f32) as f64, 3.0 + 2f64.powi(-6));
        assert!(affine(1, f64::NAN, 0.0, Some(62.0)).is_nan());
        assert!(affine(255, 2f64.powi(120), 0.0, Some(2f64.powi(10))).is_infinite()); // past fp32's range
    }
}
