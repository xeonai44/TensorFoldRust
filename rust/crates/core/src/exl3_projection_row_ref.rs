//! Serial one-row EXL3 dot from the scalar decoder: the bits the Metal one-row
//! kernel must reproduce.
//!
//! Port of `zig/src/core/exl3_projection_row_ref.zig` (59 lines). As in
//! [`crate::exl3_format`] and [`crate::exl3_projection_decode`], fp16 inputs
//! are `u16` bit patterns (Rust's `f16` is unstable on the pinned toolchain).

use crate::exl3_format as fmt;

/// One product into a column's TwoSum pair: `next` rounds once and its error is
/// added to `low` (upstream `exl3_projection_row_ref.zig:6 fn add`).
fn add(high: &mut f32, low: &mut f32, product: f32) {
    let next = *high + product;
    let part = next - *high;
    *low += (*high - (next - part)) + (product - part);
    *high = next;
}

fn f32_of(bits: u16) -> f32 {
    fmt::f64_of_f16_bits(bits) as f32
}

/// Tile columns [tn0, tn0 + out.len / 16) of one rotated row; stored tiles
/// [x.len/16][tiles_n], k ascending (upstream
/// `exl3_projection_row_ref.zig:14 pub fn dot`).
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn dot(
    width: fmt::Width,
    codebook: fmt::Codebook,
    trellis: &[i16],
    tiles_n: usize,
    x: &[u16],
    tn0: usize,
    out: &mut [f32],
) {
    let words = width.tile_words();
    let mut wq = [0u16; 256];
    for t in 0..out.len() / 16 {
        let mut high = [0f32; 16];
        let mut low = [0f32; 16];
        for tk in 0..x.len() / 16 {
            let start = (tk * tiles_n + tn0 + t) * words;
            fmt::unpack(
                width,
                codebook,
                &trellis[start..start + words],
                1,
                1,
                &mut wq,
            );
            for r in 0..16 {
                let xr = f32_of(x[tk * 16 + r]);
                // fp16 times fp16 is exact in fp32
                for c in 0..16 {
                    add(&mut high[c], &mut low[c], xr * f32_of(wq[r * 16 + c]));
                }
            }
        }
        for ((o, h), l) in out[t * 16..][..16].iter_mut().zip(high).zip(low) {
            *o = h + l;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::zig_random::Random;

    /// Upstream: `exl3_projection_row_ref.zig:32  test "the compensated chain
    /// keeps small terms that a large cancelling pair hides from a plain fp32
    /// chain"`.
    #[test]
    fn the_compensated_chain_keeps_small_terms_that_a_large_cancelling_pair_hides_from_a_plain_fp32_chain()
     {
        let width = fmt::Width { halves: 8 };
        let words = width.tile_words();
        let mut prng = Random::new(0x524f_5752);
        let mut trellis = [0i16; 4 * 128];
        for v in &mut trellis[..words] {
            *v = prng.int_range_i32(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        }
        for t in 1..4 {
            trellis.copy_within(0..words, t * words);
        }
        // Row 0 adds 4096 * w, row 48 (the same tile row) takes it back; the 62 rows between are 2^-12 * w.
        let tiny = fmt::f64_of_f16_rounded(2f64.powi(-12));
        let big = fmt::f64_of_f16_rounded(4096.0);
        let neg_big = fmt::f64_of_f16_rounded(-4096.0);
        let mut x = [tiny; 64];
        x[0] = big;
        x[48] = neg_big;
        let mut got = [0f32; 16];
        dot(width, fmt::Codebook::Mcg, &trellis, 1, &x, 0, &mut got);
        let mut wq = [0u16; 256];
        fmt::unpack(width, fmt::Codebook::Mcg, &trellis[..words], 1, 1, &mut wq);
        let mut plain_differs = false;
        for (c, &g) in got.iter().enumerate() {
            let mut exact: f64 = 0.0;
            let mut plain: f32 = 0.0;
            for (k, &xv) in x.iter().enumerate() {
                let w = f32_of(wq[(k % 16) * 16 + c]);
                exact += f64::from(f32_of(xv)) * f64::from(w);
                plain += f32_of(xv) * w;
            }
            assert_eq!(exact as f32, g, "column {c}");
            plain_differs = plain_differs || plain != g;
        }
        assert!(plain_differs);
    }
}
