//! Serial one-row EXL3 dot from the scalar decoder: the bits the Metal
//! one-row kernel must reproduce.
//!
//! Port of `zig/src/core/exl3_projection_row_ref.zig` (59 lines). Rust's
//! `f16` is unstable, so `x` and the unpacked `W_q` keep their fp16 bit
//! patterns as `u16`, exactly as `exl3_format` does.

use crate::exl3_format as fmt;
use crate::exl3_format::f64_of_f16_bits;

/// One product into a column's TwoSum pair: `next` rounds once and its error
/// is added to `low`.
fn add(high: &mut f32, low: &mut f32, product: f32) {
    let next = *high + product;
    let part = next - *high;
    *low += (*high - (next - part)) + (product - part);
    *high = next;
}

/// Tile columns `[tn0, tn0 + out.len() / 16)` of one rotated row; stored tiles
/// `[x.len()/16][tiles_n]`, k ascending.
///
/// `x` holds fp16 bit patterns (the rotated row the kernel reads).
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
            let at = (tk * tiles_n + tn0 + t) * words;
            fmt::unpack(
                width,
                codebook,
                &trellis[at..][..words],
                1,
                1,
                &mut wq,
            );
            for r in 0..16 {
                // fp16 times fp16 is exact in fp32
                let xr = f64_of_f16_bits(x[tk * 16 + r]) as f32;
                for c in 0..16 {
                    let w = f64_of_f16_bits(wq[r * 16 + c]) as f32;
                    add(&mut high[c], &mut low[c], xr * w);
                }
            }
        }
        for c in 0..16 {
            out[t * 16 + c] = high[c] + low[c];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::zig_random::Random;

    /// Upstream: `exl3_projection_row_ref.zig:34  test "the compensated chain
    /// keeps small terms that a large cancelling pair hides from a plain fp32
    /// chain"`.
    #[test]
    fn the_compensated_chain_keeps_small_terms_that_a_large_cancelling_pair_hides_from_a_plain_fp32_chain()
    {
        let width = fmt::Width { halves: 8 };
        let words = width.tile_words();
        let mut prng = Random::new(0x524f_5752);
        let mut trellis = vec![0i16; 4 * words];
        for v in &mut trellis[..words] {
            *v = prng.next() as i16;
        }
        let first: Vec<i16> = trellis[..words].to_vec();
        for t in 1..4 {
            trellis[t * words..][..words].copy_from_slice(&first);
        }
        // Row 0 adds 4096 * w, row 48 (the same tile row) takes it back; the 62
        // rows between are 2^-12 * w.
        let small = fmt::f64_of_f16_rounded(2f64.powi(-12));
        let positive = fmt::f64_of_f16_rounded(4096.0);
        let negative = fmt::f64_of_f16_rounded(-4096.0);
        let mut x = vec![small; 64];
        x[0] = positive;
        x[48] = negative;
        let mut got = [0f32; 16];
        dot(width, fmt::Codebook::Mcg, &trellis, 1, &x, 0, &mut got);
        let mut wq = [0u16; 256];
        fmt::unpack(
            width,
            fmt::Codebook::Mcg,
            &trellis[..words],
            1,
            1,
            &mut wq,
        );
        let mut plain_differs = false;
        for (c, g) in got.iter().enumerate() {
            let mut exact: f64 = 0.0;
            let mut plain: f32 = 0.0;
            for (k, xv) in x.iter().enumerate() {
                let w = f64_of_f16_bits(wq[(k % 16) * 16 + c]);
                let xv = f64_of_f16_bits(*xv);
                exact += xv * w;
                plain += (xv as f32) * (w as f32);
            }
            assert_eq!(exact as f32, *g);
            plain_differs = plain_differs || plain != *g;
        }
        assert!(plain_differs);
    }
}
