//! Host-side MLX affine 8-bit quantization and NAX reg_layout tile packing for
//! the Inkling 2 Mini DFlash2 drafter only.
//!
//! Port of `families/inkling2/q8_pack.zig` (129 lines).

/// Weights a group.
pub const GROUP: usize = 64;

fn bf16_value(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

fn bf16_round(x: f32) -> u16 {
    let u = x.to_bits();
    (u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1) >> 16) as u16
}

/// Rounds halves to even, matching Metal rint.
pub fn rint(x: f32) -> f32 {
    if (x - x.trunc()).abs() == 0.5 {
        return 2.0 * (x / 2.0).round();
    }
    x.round()
}

/// Why a pack is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidShape;

impl std::fmt::Display for InvalidShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidShape")
    }
}

impl std::error::Error for InvalidShape {}

/// `mx.quantize(group_size=64, bits=8)` of a BF16 `[n, k]` matrix: four codes
/// a word, low byte first; BF16 scale and bias (q8_pack.zig:22).
pub fn quantize(
    src: &[u16],
    n: usize,
    k: usize,
    words: &mut [u32],
    scales: &mut [u16],
    biases: &mut [u16],
) {
    let groups = k / GROUP;
    for r in 0..n {
        for g in 0..groups {
            let base = r * k + g * GROUP;
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for h in &src[base..][..GROUP] {
                let v = bf16_value(*h);
                lo = lo.min(v);
                hi = hi.max(v);
            }
            let mut scale = ((hi - lo) / 255.0).max(1e-7);
            let side = lo.abs() > hi.abs();
            if !side {
                scale = -scale;
            }
            let edge = if side { lo } else { hi };
            let q0 = rint(edge / scale);
            let mut bias: f32 = 0.0;
            if q0 != 0.0 {
                scale = edge / q0;
                bias = edge;
            }
            scales[r * groups + g] = bf16_round(scale);
            biases[r * groups + g] = bf16_round(bias);
            let row_words = r * (k / 4) + g * (GROUP / 4);
            for wi in 0..GROUP / 4 {
                let mut word: u32 = 0;
                for bi in 0..4 {
                    let v = bf16_value(src[base + wi * 4 + bi]);
                    let code = rint((v - bias) / scale).clamp(0.0, 255.0) as u32;
                    word |= code << (8 * bi);
                }
                words[row_words + wi] = word;
            }
        }
    }
}

/// Rewrites tile-order 8-bit g64 words in place into NAX reg_layout order
/// (q8_pack.zig:59).
///
/// # Errors
/// [`InvalidShape`] unless n is whole 32s and k whole 64s of the words' length.
pub fn reg_order8(words: &mut [u32], n: usize, k: usize) -> Result<(), InvalidShape> {
    if n == 0 || n % 32 != 0 || k == 0 || k % 64 != 0 || words.len() != n * k / 4 {
        return Err(InvalidShape);
    }
    let mut block = [0u32; 512];
    let mut at: usize = 0;
    while at < words.len() {
        let tiled = &mut words[at..][..512];
        for lane_id in 0..32 {
            for w in 0..8 {
                let col = ((lane_id >> 1) & 3) + 4 * ((lane_id >> 4) & 1) + 8 * (w >> 1);
                let first = 2 * (((lane_id >> 3) & 1) + 4 * (w & 1)) + (lane_id & 1);
                let q = w >> 1;
                let j = 2 * (w & 1);
                block[(q * 32 + lane_id) * 4 + j] = tiled[col * 16 + first];
                block[(q * 32 + lane_id) * 4 + j + 1] = tiled[col * 16 + first + 4];
            }
        }
        tiled.copy_from_slice(&block);
        at += 512;
    }
    Ok(())
}

/// Quantizes and packs one tile's `live` BF16 rows (at most 32) directly into
/// 8-bit reg_layout words and metadata (q8_pack.zig:78).
///
/// # Errors
/// The layout's refusal.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors upstream q8_pack.zig:78 packTileReg8Rows"
)]
pub fn pack_tile_reg8_rows(
    live_rows: &[u16],
    live: usize,
    n_pad: usize,
    k: usize,
    tile: usize,
    tile_src: &mut [u16],
    tile_words: &mut [u32],
    tile_scales: &mut [u16],
    tile_biases: &mut [u16],
    out_w: &mut [u32],
    out_sb: &mut [u16],
) -> Result<(), InvalidShape> {
    let ng = k / GROUP;
    let wp = GROUP / 4;
    let row_words = k / 4;
    let n0 = tile * 32;
    if live == 32 {
        quantize(
            &live_rows[..32 * k],
            32,
            k,
            tile_words,
            tile_scales,
            tile_biases,
        );
    } else {
        tile_src[..live * k].copy_from_slice(&live_rows[..live * k]);
        tile_src[live * k..32 * k].fill(0);
        // the padded tile is quantized as a copy would be
        let padded = tile_src[..32 * k].to_vec();
        quantize(&padded, 32, k, tile_words, tile_scales, tile_biases);
    }
    let tile_base = tile * ng * 32 * wp;
    for g in 0..ng {
        for col in 0..32 {
            let dst = tile_base + (g * 32 + col) * wp;
            out_w[dst..][..wp].copy_from_slice(&tile_words[col * row_words + g * wp..][..wp]);
            let sb = (g * n_pad + n0 + col) * 2;
            out_sb[sb] = tile_scales[col * ng + g];
            out_sb[sb + 1] = tile_biases[col * ng + g];
        }
    }
    reg_order8(&mut out_w[tile_base..][..ng * 32 * wp], 32, k)
}

/// Quantizes and packs one 32-row BF16 tile from a full matrix slice into
/// 8-bit reg_layout words and metadata (q8_pack.zig:113).
///
/// # Errors
/// The layout's refusal.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors upstream q8_pack.zig:113 packTileReg8"
)]
pub fn pack_tile_reg8(
    src: &[u16],
    vocab: usize,
    n_pad: usize,
    k: usize,
    tile: usize,
    tile_src: &mut [u16],
    tile_words: &mut [u32],
    tile_scales: &mut [u16],
    tile_biases: &mut [u16],
    out_w: &mut [u32],
    out_sb: &mut [u16],
) -> Result<(), InvalidShape> {
    let n0 = tile * 32;
    let live = 32.min(vocab.saturating_sub(n0));
    pack_tile_reg8_rows(
        &src[n0 * k..][..live * k],
        live,
        n_pad,
        k,
        tile,
        tile_src,
        tile_words,
        tile_scales,
        tile_biases,
        out_w,
        out_sb,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rounding_is_half_to_even() {
        assert_eq!(rint(2.5), 2.0);
        assert_eq!(rint(3.5), 4.0);
        assert_eq!(rint(-2.5), -2.0);
        assert_eq!(rint(2.4), 2.0);
        assert_eq!(rint(-0.5), -0.0);
    }

    /// A one-group row quantizes to codes that dequantize within a step, and
    /// the scale/bias are the BF16 rounded ones.
    #[test]
    fn a_group_quantizes_within_a_step() {
        // 64 values from -1 to 1 in bf16
        let src: Vec<u16> = (0..64)
            .map(|i| {
                let v = -1.0 + 2.0 * i as f32 / 63.0;
                bf16_round(v)
            })
            .collect();
        let mut words = [0u32; 16];
        let mut scales = [0u16; 1];
        let mut biases = [0u16; 1];
        quantize(&src, 1, 64, &mut words, &mut scales, &mut biases);
        let scale = bf16_value(scales[0]);
        let bias = bf16_value(biases[0]);
        let step = (scale.abs() * 255.0) / 63.0;
        for i in 0..64 {
            let code = ((words[i / 4] >> (8 * (i % 4))) & 0xFF) as f32;
            let back = code * scale + bias;
            let want = bf16_value(src[i]);
            assert!(
                (back - want).abs() <= step.max(1e-3),
                "{i}: {back} vs {want}"
            );
        }
    }

    /// The reg order refuses a shape it cannot tile and permutes a good one
    /// without losing a word.
    #[test]
    fn the_reg_order_permutes_a_tile() {
        assert_eq!(reg_order8(&mut [0u32; 4], 33, 64), Err(InvalidShape));
        assert_eq!(reg_order8(&mut [0u32; 4], 32, 32), Err(InvalidShape));
        let mut words: Vec<u32> = (0..512).collect();
        reg_order8(&mut words, 32, 64).unwrap();
        let mut sorted = words.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..512).collect::<Vec<u32>>());
    }
}
