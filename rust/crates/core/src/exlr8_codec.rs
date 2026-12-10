//! EXLR8 tiles: the mcg trellis codebook rounded to E4M3, the tile placement,
//! and W = diag(suh) Hb T Hb diag(svh).
//!
//! Port of `zig/src/core/exlr8_codec.zig` (254 lines).

use crate::exl3_format::{self as exl3, Codebook as Exl3Codebook};

/// The codec's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadExlr8Reconstruct,
    BadExlr8Run,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadExlr8Reconstruct => "BadExlr8Reconstruct",
            Error::BadExlr8Run => "BadExlr8Run",
        })
    }
}

impl std::error::Error for Error {}

/// Bytes of one 16x16 tile at width k: 256 values of k bits.
pub fn tile_bytes(k: u32) -> usize {
    if k & 65536 != 0 {
        16 * (k & 255) as usize
    } else {
        32 * k as usize
    }
}

/// OCP E4M3 (float8_e4m3fn): nearest even, saturating at 448; NaN keeps its
/// sign as 0x7F.
pub fn e4m3_from_f32(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let a = bits & 0x7FFF_FFFF;
    if a > 0x7F80_0000 {
        return sign | 0x7F;
    }
    if a >= 0x43E0_0000 {
        return sign | 0x7E;
    }
    if a >= 0x3C80_0000 {
        // at or above 2^-6: keep three mantissa bits; a carry moves the
        // exponent up exactly
        let r = (a.wrapping_add(0x7FFFF).wrapping_add((a >> 20) & 1)) & 0xFFF0_0000;
        return sign | (((r >> 23) - 120) << 3 | ((r >> 20) & 7)) as u8;
    }
    let e = a >> 23;
    if e == 0 || e < 141 - 40 {
        return sign;
    }
    // below 2^-6 the codes count steps of 2^-9: n = round_even(a / 2^-9), and
    // code 8 is 2^-6 itself
    let s = 141 - e;
    let m: u64 = u64::from(a & 0x7FFFFF) | 0x800000;
    let half = 1u64 << (s - 1);
    let rem = m & ((1u64 << s) - 1);
    let mut n = m >> s;
    if rem > half || (rem == half && n & 1 == 1) {
        n += 1;
    }
    sign | n as u8
}

/// The value of an E4M3 code; 0x7F and 0xFF are NaN.
pub fn e4m3_value(code: u8) -> f32 {
    let e = (code >> 3) & 15;
    let m = f32::from(code & 7);
    let v = if e == 15 && code & 7 == 7 {
        f32::NAN
    } else if e == 0 {
        m * (2f32).powi(-9)
    } else {
        (8.0 + m) * (2f32).powi(i32::from(e) - 10)
    };
    if code & 0x80 != 0 { -v } else { v }
}

/// Scale an E4M3/E2M1 value by its E8M0 exponent without an overflowing power
/// intermediate.
pub fn scale_quantized(value: f32, exponent: u8) -> f32 {
    let bits = value.to_bits();
    let a = bits & 0x7FFF_FFFF;
    let sign = bits & 0x8000_0000;
    if a == 0 || a >= 0x7F80_0000 {
        return value;
    }
    let e = (a >> 23) as i32 + i32::from(exponent) - 127;
    if e >= 255 {
        return f32::from_bits(sign | 0x7F80_0000);
    }
    if e > 0 {
        return f32::from_bits(sign | ((e as u32) << 23) | (a & 0x7F_FFFF));
    }
    f32::from_bits(sign | (((a & 0x7F_FFFF) | 0x80_0000) >> (1 - e) as u32))
}

/// One state's weight code: the fp16 sum of the mcg codebook, then E4M3.
pub fn codebook_code(state: u16) -> u8 {
    e4m3_from_f32(exl3::f64_of_f16_bits(exl3::codebook_value(Exl3Codebook::Mcg, state)) as f32)
}

/// Every state's code, computed once for fast decoding.
pub struct Codebook {
    pub codes: [u8; 65536],
}

impl Codebook {
    /// Fills every state's code.
    pub fn init(&mut self) {
        for (s, v) in self.codes.iter_mut().enumerate() {
            *v = codebook_code(s as u16);
        }
    }
}

fn word(tile: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(tile[4 * i..][..4].try_into().expect("4 bytes"))
}

/// The 16-bit state of stream value p: the bits ending at (p + 1) k, circular,
/// MSB first in little-endian u32 words.
pub fn tile_state(k: u8, tile: &[u8], p: usize) -> u16 {
    let ring = 256 * k as usize;
    let start = ((p + 1) * k as usize + ring - 16) % ring;
    let off = (start % 32) as u32;
    let lo = word(tile, start / 32);
    if off <= 16 {
        return (lo >> (16 - off)) as u16;
    }
    let hi = word(tile, (start / 32 + 1) % (ring / 32));
    ((lo << (off - 16)) | (hi >> (48 - off))) as u16
}

/// Value p = 8 l + j sits at row 2 (l mod 4) + (j & 1) + 8 ((j >> 1) & 1),
/// column l / 4 + 8 (j >> 2).
pub fn placement(p: usize) -> [u8; 2] {
    let l = p / 8;
    let j = p % 8;
    [
        (2 * (l % 4) + (j & 1) + 8 * ((j >> 1) & 1)) as u8,
        (l / 4 + 8 * (j >> 2)) as u8,
    ]
}

/// A tile's 256 codes at their (row, column), written with the given row
/// stride.
pub fn decode_tile(book: &Codebook, k: u8, tile: &[u8], out: &mut [u8], stride: usize) {
    for p in 0..256 {
        let at = placement(p);
        out[at[0] as usize * stride + at[1] as usize] = book.codes[tile_state(k, tile, p) as usize];
    }
}

/// Tile order of a run: gate/up halves put tile (k16, c) at 8 k16 + c, down
/// halves tile (b, r, c) at 64 b + 8 r + c.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    OutMajor,
    InMajor,
}

/// The codes of a run of tiles as a row-major (rows, cols) matrix, rows the
/// input side.
///
/// # Errors
/// [`Error::BadExlr8Run`] for a mismatched order, shape or byte count.
pub fn decode_run(
    book: &Codebook,
    k: u8,
    order: Order,
    bytes: &[u8],
    rows: usize,
    cols: usize,
    out: &mut [u8],
) -> Result<(), Error> {
    let tb = tile_bytes(u32::from(k));
    if (order == Order::OutMajor && cols != 128)
        || (order == Order::InMajor && rows != 128)
        || rows % 16 != 0
        || cols % 128 != 0
        || bytes.len() != rows * cols / 256 * tb
        || out.len() != rows * cols
    {
        return Err(Error::BadExlr8Run);
    }
    for tr in 0..rows / 16 {
        for tc in 0..cols / 16 {
            let index = match order {
                Order::OutMajor => 8 * tr + tc,
                Order::InMajor => 64 * (tc / 8) + 8 * tr + tc % 8,
            };
            decode_tile(
                book,
                k,
                &bytes[index * tb..][..tb],
                &mut out[(16 * tr) * cols + 16 * tc..],
                cols,
            );
        }
    }
    Ok(())
}

fn fwht(v: &mut [f64], stride: usize) {
    let mut d: usize = 1;
    while d < 128 {
        let mut base: usize = 0;
        while base < 128 {
            for i in base..base + d {
                let a = v[i * stride];
                let b = v[(i + d) * stride];
                v[i * stride] = a + b;
                v[(i + d) * stride] = a - b;
            }
            base += 2 * d;
        }
        d *= 2;
    }
}

/// The reference's fp32 Hadamard entry: 1/sqrt(128) rounded to f64, then to
/// f32 (a function, since sqrt is not const).
pub fn had_f32() -> f32 {
    (1.0 / (128f64).sqrt()) as f32
}

fn had(i: usize, k: usize) -> f32 {
    let h = had_f32();
    if (i & k).count_ones() % 2 == 0 { h } else { -h }
}

/// W = diag(suh) Hb T Hb diag(svh), exact in f64.
///
/// # Errors
/// [`Error::BadExlr8Reconstruct`] for a shape or length mismatch.
pub fn reconstruct(
    codes: &[u8],
    rows: usize,
    cols: usize,
    suh: &[f32],
    svh: &[f32],
    out: &mut [f64],
) -> Result<(), Error> {
    if rows % 128 != 0
        || cols % 128 != 0
        || codes.len() != rows * cols
        || out.len() != codes.len()
        || suh.len() != rows
        || svh.len() != cols
    {
        return Err(Error::BadExlr8Reconstruct);
    }
    let mut block = [0f64; 128 * 128];
    for bi in 0..rows / 128 {
        for bj in 0..cols / 128 {
            reconstruct_block(codes, cols, bi, bj, suh, svh, &mut block);
            for r in 0..128 {
                out[(bi * 128 + r) * cols + bj * 128..][..128]
                    .copy_from_slice(&block[r * 128..][..128]);
            }
        }
    }
    Ok(())
}

/// Block (bi, bj) of W as a row-major 128 x 128 array, from row-major codes
/// `cols` wide.
pub fn reconstruct_block(
    codes: &[u8],
    cols: usize,
    bi: usize,
    bj: usize,
    suh: &[f32],
    svh: &[f32],
    out: &mut [f64; 128 * 128],
) {
    for r in 0..128 {
        for c in 0..128 {
            out[r * 128 + c] = f64::from(e4m3_value(codes[(bi * 128 + r) * cols + bj * 128 + c]));
        }
    }
    for c in 0..128 {
        fwht(&mut out[c..], 128);
    }
    for r in 0..128 {
        fwht(&mut out[r * 128..], 1);
    }
    for r in 0..128 {
        for c in 0..128 {
            out[r * 128 + c] *= f64::from(suh[bi * 128 + r]) * f64::from(svh[bj * 128 + c]) / 128.0;
        }
    }
}

/// Block (bi, bj) of W in fp32 in the reference's order: X = H T, then X' H,
/// each a fused chain in k order.
pub fn reconstruct_block_f32(
    codes: &[u8],
    cols: usize,
    bi: usize,
    bj: usize,
    suh: &[f32],
    svh: &[f32],
    out: &mut [f32; 128 * 128],
) {
    let mut t = [[0f32; 128]; 128];
    for k in 0..128 {
        for c in 0..128 {
            t[k][c] = e4m3_value(codes[(bi * 128 + k) * cols + bj * 128 + c]);
        }
    }
    reconstruct_values_block_f32(&t, &suh[bi * 128..], &svh[bj * 128..], out);
}

/// The same two ordered FP32 Hadamard products for codebooks whose values need
/// more than E4M3 codes.
pub fn reconstruct_values_block_f32(
    t: &[[f32; 128]; 128],
    suh: &[f32],
    svh: &[f32],
    out: &mut [f32; 128 * 128],
) {
    let mut x = [[0f32; 128]; 128];
    for i in 0..128 {
        for c in 0..128 {
            let mut acc: f32 = 0.0;
            for (k, row) in t.iter().enumerate() {
                acc = had(i, k).mul_add(row[c], acc);
            }
            x[i][c] = acc * suh[i];
        }
    }
    for r in 0..128 {
        for j in 0..128 {
            let mut acc: f32 = 0.0;
            for (m, value) in x[r].iter().enumerate() {
                acc = value.mul_add(had(m, j), acc);
            }
            out[r * 128 + j] = acc * svh[j];
        }
    }
}

/// W in fp32 exactly as the reference loader computes it.
///
/// # Errors
/// [`Error::BadExlr8Reconstruct`] for a shape or length mismatch.
pub fn reconstruct_f32(
    codes: &[u8],
    rows: usize,
    cols: usize,
    suh: &[f32],
    svh: &[f32],
    out: &mut [f32],
) -> Result<(), Error> {
    if rows % 128 != 0
        || cols % 128 != 0
        || codes.len() != rows * cols
        || out.len() != codes.len()
        || suh.len() != rows
        || svh.len() != cols
    {
        return Err(Error::BadExlr8Reconstruct);
    }
    let mut block = [0f32; 128 * 128];
    for bi in 0..rows / 128 {
        for bj in 0..cols / 128 {
            reconstruct_block_f32(codes, cols, bi, bj, suh, svh, &mut block);
            for r in 0..128 {
                out[(bi * 128 + r) * cols + bj * 128..][..128]
                    .copy_from_slice(&block[r * 128..][..128]);
            }
        }
    }
    Ok(())
}

/// The sum of |T| over each 128 x 128 block: a bound's scale for fp32
/// reconstructions of that block.
pub fn block_abs(codes: &[u8], rows: usize, cols: usize, out: &mut [f64]) {
    out.fill(0.0);
    for r in 0..rows {
        for c in 0..cols {
            out[(r / 128) * (cols / 128) + c / 128] += f64::from(e4m3_value(codes[r * cols + c]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's first walk: E4M3 rounding is nearest even with saturation,
    /// and codes decode to their values (exlr8_codec.zig:210).
    #[test]
    fn the_e4m3_rounding_is_nearest_even() {
        for c in 0..256usize {
            let code = c as u8;
            let v = e4m3_value(code);
            if v.is_nan() {
                continue;
            }
            assert_eq!(e4m3_from_f32(v), code, "{code}");
        }
        assert_eq!(e4m3_from_f32(1e9), 0x7E);
        assert_eq!(e4m3_from_f32(f32::NEG_INFINITY), 0xFE);
        assert_eq!(e4m3_from_f32(463.9), 0x7E);
        // a tie between 0 and 2^-9 goes to 0
        assert_eq!(e4m3_from_f32((2f32).powi(-10)), 0x00);
        // a tie between 1 and 2 steps goes to 2
        assert_eq!(e4m3_from_f32(3.0 * (2f32).powi(-10)), 0x02);
        assert_eq!(e4m3_from_f32(-(2f32).powi(-12)), 0x80);
        // 7.75 steps round up to 2^-6
        assert_eq!(e4m3_from_f32(31.0 * (2f32).powi(-11)), 0x08);
        // 1 + 1/16 is a tie: down to 1.0; 1 + 3/16 ties up to 1.25
        assert_eq!(e4m3_from_f32(1.0625), 0x38);
        assert_eq!(e4m3_from_f32(1.1875), 0x3A);
    }

    /// A deterministic byte stream for the state walk (Zig's DefaultPrng is
    /// not reproduced).
    fn random_bytes(out: &mut [u8], seed: &mut u64) {
        for b in out {
            *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            *b = (*seed >> 33) as u8;
        }
    }

    /// Upstream's second walk: the word-based state extraction equals the
    /// scalar EXL3 bitstream at K2, K3 and K4 (exlr8_codec.zig:228).
    #[test]
    fn the_word_state_equals_the_scalar_bitstream() {
        let mut seed: u64 = 0x45584C5238;
        let mut bytes = [0u8; 128];
        for k in [2u8, 3, 4] {
            for _ in 0..6 {
                random_bytes(&mut bytes, &mut seed);
                let words: Vec<i16> = bytes[..32 * k as usize]
                    .chunks_exact(2)
                    .map(|c| i16::from_ne_bytes(c.try_into().expect("2 bytes")))
                    .collect();
                let mut want = [0u32; 256];
                exl3::tile_states(
                    exl3::Width {
                        halves: 2 * u16::from(k),
                    },
                    &words,
                    &mut want,
                );
                for (p, expected) in want.iter().enumerate() {
                    assert_eq!(
                        tile_state(k, &bytes[..32 * k as usize], p),
                        *expected as u16
                    );
                }
            }
        }
    }

    /// Upstream's third walk: a reconstruction of one sign-only block is the
    /// transform of T, divided by 128 (exlr8_codec.zig:240).
    #[test]
    fn a_sign_only_block_reconstructs_to_the_transform() {
        let mut codes = vec![0u8; 128 * 128];
        codes[3 * 128 + 5] = e4m3_from_f32(2.0);
        let ones = [1f32; 128];
        let mut w = vec![0f64; 128 * 128];
        reconstruct(&codes, 128, 128, &ones, &ones, &mut w).unwrap();
        for i in 0..128usize {
            for j in 0..128usize {
                let sign: f64 = if ((i & 3).count_ones() + (j & 5).count_ones()) % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };
                assert_eq!(w[i * 128 + j], sign * 2.0 / 128.0, "{i} {j}");
            }
        }
        // the shape is checked
        assert_eq!(
            reconstruct(&codes, 128, 129, &ones, &ones, &mut w).err(),
            Some(Error::BadExlr8Reconstruct)
        );
    }

    /// The placement is a bijection of 256 values into the 16 x 16 tile, and a
    /// run decodes at its shape.
    #[test]
    fn the_placement_is_a_bijection_and_a_run_decodes() {
        let mut seen = std::collections::HashSet::new();
        for p in 0..256 {
            let at = placement(p);
            assert!(seen.insert((at[0], at[1])));
        }
        assert_eq!(seen.len(), 256);
        // K2 tiles: 32 * 2 bytes each; one 128-column block of 16 rows
        let mut book = Codebook { codes: [0; 65536] };
        book.init();
        let tile_bytes = tile_bytes(2);
        let bytes = vec![0u8; 16 * 128 / 256 * tile_bytes];
        let mut out = vec![0u8; 16 * 128];
        decode_run(&book, 2, Order::OutMajor, &bytes, 16, 128, &mut out).unwrap();
        assert_eq!(
            decode_run(&book, 2, Order::OutMajor, &bytes, 16, 64, &mut out).err(),
            Some(Error::BadExlr8Run)
        );
    }
}
