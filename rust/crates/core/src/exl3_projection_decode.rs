//! CPU mirror of the Metal two-word circular decoder, tested against the
//! deliberately scalar format oracle.
//!
//! Port of `zig/src/core/exl3_projection_decode.zig` (121 lines). The fp16
//! result of [`value`] is a `u16` bit pattern (Rust's `f16` is unstable), the
//! same representation [`crate::exl3_format`] uses.

use crate::exl3_format as fmt;

fn word(tile: &[i16], i: usize) -> u32 {
    let lo = tile[2 * i] as u16 as u32;
    let hi = tile[2 * i + 1] as u16 as u32;
    lo | (hi << 16)
}

/// The 16-bit stream state ending at `p`'s window in the circular tile
/// bitstream (upstream `exl3_projection_decode.zig:8  pub fn state`).
pub fn state(width: fmt::Width, tile: &[i16], p: u32) -> u16 {
    let halves = width.halves as u32;
    let ring: u32 = 128 * halves;
    let end = ((p + 1) * halves - if width.is_half() { (p + 1) & 1 } else { 0 }) / 2;
    let start = (end + ring - 16) % ring;
    let wi = start / 32;
    let off = start % 32;
    let lo = word(tile, wi as usize);
    if off <= 16 {
        return (lo >> (16 - off)) as u16;
    }
    let hi = word(tile, ((wi + 1) % (ring / 32)) as usize);
    ((lo << (off - 16)) | (hi >> (48 - off))) as u16
}

/// FP32 arithmetic used by Metal is exact here, followed by exactly one FP16
/// rounding. Returns the fp16 bits.
///
/// Upstream: `exl3_projection_decode.zig:21  pub fn value`.
pub fn value(codebook: fmt::Codebook, s: u16) -> u16 {
    let mul = match codebook {
        fmt::Codebook::Mul1 => fmt::MUL1_MUL,
        fmt::Codebook::Mcg => fmt::MCG_MUL,
        fmt::Codebook::Inst3 => fmt::INST3_MUL,
    };
    let mut x: u32 = (s as u32).wrapping_mul(mul);
    if codebook == fmt::Codebook::Mul1 {
        let h: f32 = (1024
            + (x & 255)
            + ((x >> 8) & 255)
            + ((x >> 16) & 255)
            + (x >> 24)) as f32;
        let scale = fmt::f64_of_f16_bits(fmt::MUL1_SCALE_BITS) as f32;
        let bias = fmt::f64_of_f16_bits(fmt::MUL1_BIAS_BITS) as f32;
        return fmt::f64_of_f16_rounded(f64::from(h.mul_add(scale, bias)));
    }
    if codebook == fmt::Codebook::Inst3 {
        x = x.wrapping_add(fmt::INST3_ADD);
    }
    x = (x & fmt::MASK) ^ fmt::FLIP;
    let lo = fmt::f64_of_f16_bits((x & 0xFFFF) as u16) as f32;
    let hi = fmt::f64_of_f16_bits((x >> 16) as u16) as f32;
    fmt::f64_of_f16_rounded(f64::from(lo + hi))
}

/// The row/column inverse of the CUDA fragment permutation lets the MMA
/// decoder place each stream value.
///
/// Upstream: `exl3_projection_decode.zig:41  pub fn placement`.
pub fn placement(p: u32) -> fmt::Placement {
    let l = p / 8;
    let j = p % 8;
    fmt::Placement {
        row: (2 * (l % 4) + (j & 1) + 8 * ((j >> 1) & 1)) as u8,
        col: (l / 4 + 8 * (j >> 2)) as u8,
    }
}

/// Same seven FP32 butterfly stages as the SIMDgroup transform, normalized
/// only at the end.
///
/// Upstream: `exl3_projection_decode.zig:48  pub fn hadamard`.
pub fn hadamard(block: &mut [f32; 128]) {
    let mut d: usize = 1;
    while d < 128 {
        let mut base: usize = 0;
        while base < 128 {
            for j in 0..d {
                let a = block[base + j];
                let b = block[base + j + d];
                block[base + j] = a + b;
                block[base + j + d] = a - b;
            }
            base += 2 * d;
        }
        d *= 2;
    }
    const INV_SQRT_128: f32 = 0.088_388_346;
    for x in block.iter_mut() {
        *x *= INV_SQRT_128;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::zig_random::Random;

    /// Upstream: `exl3_projection_decode.zig:64  test "two-word circular
    /// extraction agrees at every stream boundary and supported half width"`.
    #[test]
    fn two_word_circular_extraction_agrees_at_every_stream_boundary_and_supported_half_width() {
        let mut prng = Random::new(0x45584c3353544154);
        let mut tile = [0i16; 128];
        for halves in [2u16, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16] {
            let width = fmt::Width { halves };
            for pattern in 0..12 {
                for (j, v) in tile[..width.tile_words()].iter_mut().enumerate() {
                    *v = match pattern {
                        0 => 0,
                        1 => -1,
                        2 => {
                            let bits: u16 = if j % 2 == 0 { 0x8001 } else { 0x1234 };
                            bits as i16
                        }
                        _ => prng.int_range_i32(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                    };
                }
                let mut expected = [0u32; 256];
                fmt::tile_states(width, &tile[..width.tile_words()], &mut expected);
                for (p, want) in expected.iter().enumerate() {
                    assert_eq!(
                        *want as u16,
                        state(width, &tile[..width.tile_words()], p as u32),
                        "halves {halves} pattern {pattern} p {p}"
                    );
                }
            }
        }
    }

    /// Upstream: `exl3_projection_decode.zig:84  test "Metal FP32 codebook
    /// arithmetic preserves FP16 bits for all 65536 states and all codebooks"`.
    #[test]
    fn metal_fp32_codebook_arithmetic_preserves_fp16_bits_for_all_states_and_codebooks() {
        for codebook in [fmt::Codebook::Inst3, fmt::Codebook::Mcg, fmt::Codebook::Mul1] {
            for s in 0..65536u32 {
                let got = value(codebook, s as u16);
                let want = fmt::codebook_value(codebook, s as u16);
                assert_eq!(want, got, "{codebook:?} state {s}");
            }
        }
    }

    /// Upstream: `exl3_projection_decode.zig:94  test "fragment placement is a
    /// bijection agreeing with the scalar oracle"`.
    #[test]
    fn fragment_placement_is_a_bijection_agreeing_with_the_scalar_oracle() {
        let mut expected = [fmt::Placement { row: 0, col: 0 }; 256];
        fmt::tile_placement(&mut expected);
        let mut visited = [false; 256];
        for (p, want) in expected.iter().enumerate() {
            let got = placement(p as u32);
            assert_eq!(*want, got);
            let at = got.row as usize * 16 + got.col as usize;
            assert!(!visited[at]);
            visited[at] = true;
        }
    }

    /// Upstream: `exl3_projection_decode.zig:107  test "fixed butterfly
    /// transform preserves block signs and is its own inverse"`.
    #[test]
    fn fixed_butterfly_transform_preserves_block_signs_and_is_its_own_inverse() {
        let mut x = [0f32; 128];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (i as i32 - 64) as f32 / 32.0;
        }
        let before = x;
        hadamard(&mut x);
        hadamard(&mut x);
        for (got, want) in x.iter().zip(before.iter()) {
            assert!((want - got).abs() <= 0.000002, "got {got} want {want}");
        }
        let mut impulse = [0f32; 128];
        impulse[67] = 1.0;
        hadamard(&mut impulse);
        for (i, got) in impulse.iter().enumerate() {
            let mag: f32 = 0.088_388_346;
            let want = if (i & 67).count_ones() & 1 == 0 {
                mag
            } else {
                -mag
            };
            assert_eq!(want, *got);
        }
    }
}
