//! Independent FP64 definition: per-element source decoding, with no
//! production extractor or native-half conversion.
//!
//! Port of `zig/src/core/gguf_repack_ref.zig` (132 lines). The half decoding
//! is spelled out bit by bit rather than going through a native conversion,
//! so the definition stays independent of the extractor it checks. Indexing
//! past a block is the caller's bug in upstream too (the public API checks
//! every size first); the port keeps the indexing and leaves the checks
//! there.

use crate::gguf_tensor::Kind;

/// The kinds this reference decodes.
///
/// Upstream: `gguf_repack_ref.zig:3  pub const kinds`.
pub const KINDS: [Kind; 10] = [
    Kind::Q8_0,
    Kind::Q4_0,
    Kind::Q4_1,
    Kind::Q5_0,
    Kind::Q5_1,
    Kind::Q4K,
    Kind::Q5K,
    Kind::Q6K,
    Kind::Q3K,
    Kind::Q2K,
];

/// One block's geometry: its byte size, values, bits per code, group width
/// and where its halves sit.
///
/// Upstream: `gguf_repack_ref.zig:4  pub const Geometry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub bytes: usize,
    pub values: usize,
    pub bits: u8,
    pub group: usize,
    pub halves: &'static [usize],
}

/// Why the reference refuses a block.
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

/// The kind's geometry.
///
/// Upstream: `gguf_repack_ref.zig:5  pub fn geometry`.
pub fn geometry(k: Kind) -> Geometry {
    match k {
        Kind::Q8_0 => Geometry {
            bytes: 34,
            values: 32,
            bits: 8,
            group: 32,
            halves: &[0],
        },
        Kind::Q4_0 => Geometry {
            bytes: 18,
            values: 32,
            bits: 4,
            group: 32,
            halves: &[0],
        },
        Kind::Q4_1 => Geometry {
            bytes: 20,
            values: 32,
            bits: 4,
            group: 32,
            halves: &[0, 2],
        },
        Kind::Q5_0 => Geometry {
            bytes: 22,
            values: 32,
            bits: 5,
            group: 32,
            halves: &[0],
        },
        Kind::Q5_1 => Geometry {
            bytes: 24,
            values: 32,
            bits: 5,
            group: 32,
            halves: &[0, 2],
        },
        Kind::Q4K => Geometry {
            bytes: 144,
            values: 256,
            bits: 4,
            group: 32,
            halves: &[0, 2],
        },
        Kind::Q5K => Geometry {
            bytes: 176,
            values: 256,
            bits: 5,
            group: 32,
            halves: &[0, 2],
        },
        Kind::Q6K => Geometry {
            bytes: 210,
            values: 256,
            bits: 6,
            group: 16,
            halves: &[208],
        },
        Kind::Q3K => Geometry {
            bytes: 110,
            values: 256,
            bits: 3,
            group: 16,
            halves: &[108],
        },
        Kind::Q2K => Geometry {
            bytes: 84,
            values: 256,
            bits: 2,
            group: 16,
            halves: &[80, 82],
        },
        // upstream's `else => unreachable`: only the ten kinds above reach here
        _ => unreachable!("geometry is defined for the reference's own kinds"),
    }
}

/// `count` bits from `start`, least significant first.
///
/// Upstream: `gguf_repack_ref.zig:20  pub fn integer`.
pub fn integer(b: &[u8], start: usize, count: usize) -> u32 {
    let mut out = 0u32;
    for j in 0..count {
        let at = start + j;
        let bit = (b[at / 8] >> (at % 8)) & 1;
        out |= u32::from(bit) << j;
    }
    out
}

/// One IEEE half, widened to an f64 by hand.
///
/// Upstream: `gguf_repack_ref.zig:29  pub fn half`.
///
/// # Errors
/// [`Error::NonFiniteQuantScale`] for an infinity or a NaN.
pub fn half(b: &[u8], at: usize) -> Result<f64, Error> {
    let u = u16::from(b[at]) + 256 * u16::from(b[at + 1]);
    let e = (u >> 10) & 31;
    let sign = u64::from(u >> 15) << 63;
    let mut m = u64::from(u & 1023);
    if e == 31 {
        return Err(Error::NonFiniteQuantScale);
    }
    if e != 0 {
        return Ok(f64::from_bits(
            sign | ((u64::from(e) + 1008) << 52) | (m << 42),
        ));
    }
    if m == 0 {
        return Ok(f64::from_bits(sign));
    }
    let mut exponent = 1009u64;
    while m < 1024 {
        m *= 2;
        exponent -= 1;
    }
    Ok(f64::from_bits(sign | (exponent << 52) | ((m - 1024) << 42)))
}

/// A block's scale, step, minimum, minimum's step and zero point.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Params {
    d: f64,
    s: f64,
    min: f64,
    m: f64,
    zero: f64,
}

impl Params {
    fn only(d: f64) -> Params {
        Params {
            d,
            s: 1.0,
            min: 0.0,
            m: 0.0,
            zero: 0.0,
        }
    }
}

/// One little-endian word.
///
/// Upstream: `gguf_repack_ref.zig:45  fn word`.
fn word(b: &[u8], at: usize) -> u32 {
    u32::from(b[at])
        + 256 * u32::from(b[at + 1])
        + 65_536 * u32::from(b[at + 2])
        + 16_777_216 * u32::from(b[at + 3])
}

/// Group `g`'s parameters.
///
/// Upstream: `gguf_repack_ref.zig:48  fn params`.
fn params(k: Kind, b: &[u8], g: usize) -> Result<Params, Error> {
    match k {
        Kind::Q8_0 => Ok(Params {
            zero: 128.0,
            ..Params::only(half(b, 0)?)
        }),
        Kind::Q4_0 => Ok(Params {
            zero: 8.0,
            ..Params::only(half(b, 0)?)
        }),
        Kind::Q5_0 => Ok(Params {
            zero: 16.0,
            ..Params::only(half(b, 0)?)
        }),
        Kind::Q4_1 | Kind::Q5_1 => Ok(Params {
            min: -half(b, 2)?,
            m: 1.0,
            ..Params::only(half(b, 0)?)
        }),
        Kind::Q4K | Kind::Q5K => {
            let table = &b[4..16];
            let sc = if g < 4 {
                integer(table, 8 * g, 6)
            } else {
                integer(table, 8 * (g + 4), 4) + 16 * integer(table, 8 * (g - 4) + 6, 2)
            };
            let mn = if g < 4 {
                integer(table, 8 * (g + 4), 6)
            } else {
                integer(table, 8 * (g + 4) + 4, 4) + 16 * integer(table, 8 * g + 6, 2)
            };
            Ok(Params {
                s: f64::from(sc),
                min: half(b, 2)?,
                m: f64::from(mn),
                ..Params::only(half(b, 0)?)
            })
        }
        Kind::Q6K => {
            let raw = b[192 + g];
            let s = if raw < 128 {
                i32::from(raw)
            } else {
                i32::from(raw) - 256
            };
            Ok(Params {
                s: f64::from(s),
                zero: 32.0,
                ..Params::only(half(b, 208)?)
            })
        }
        Kind::Q3K => {
            // Independently follow the definition's three-word to four-word
            // transformation.
            let a0 = word(b, 96);
            let a1 = word(b, 100);
            let t = word(b, 104);
            let k1: u32 = 0x0303_0303;
            let k2: u32 = 0x0f0f_0f0f;
            let words = [
                (a0 & k2) | ((t & k1) << 4),
                (a1 & k2) | (((t >> 2) & k1) << 4),
                ((a0 >> 4) & k2) | (((t >> 4) & k1) << 4),
                ((a1 >> 4) & k2) | (((t >> 6) & k1) << 4),
            ];
            let signed = i32::from(((words[g / 4] >> (8 * (g % 4))) & 255) as u8) - 32;
            Ok(Params {
                s: f64::from(signed),
                zero: 4.0,
                ..Params::only(half(b, 108)?)
            })
        }
        Kind::Q2K => Ok(Params {
            s: f64::from(integer(b, g * 8, 4)),
            min: half(b, 82)?,
            m: f64::from(integer(b, g * 8 + 4, 4)),
            ..Params::only(half(b, 80)?)
        }),
        // upstream's `else => unreachable`
        _ => unreachable!("params is defined for the reference's own kinds"),
    }
}

/// Group `g`'s scale and bias.
///
/// Upstream: `gguf_repack_ref.zig:85  pub fn coefficients`.
///
/// # Errors
/// The half's [`Error::NonFiniteQuantScale`].
pub fn coefficients(k: Kind, b: &[u8], g: usize) -> Result<(f64, f64), Error> {
    let p = params(k, b, g)?;
    Ok((p.d * p.s, -p.d * p.s * p.zero - p.min * p.m))
}

/// Element `i`'s code.
///
/// Upstream: `gguf_repack_ref.zig:89  pub fn code`.
pub fn code(k: Kind, b: &[u8], i: usize) -> u32 {
    match k {
        Kind::Q8_0 => {
            if b[i + 2] < 128 {
                u32::from(b[i + 2]) + 128
            } else {
                u32::from(b[i + 2]) - 128
            }
        }
        Kind::Q4_0 | Kind::Q4_1 | Kind::Q5_0 | Kind::Q5_1 => {
            let q_at: usize = match k {
                Kind::Q4_0 => 2,
                Kind::Q4_1 => 4,
                Kind::Q5_0 => 6,
                Kind::Q5_1 => 8,
                _ => unreachable!(),
            };
            let low = integer(b, 8 * (q_at + i % 16) + 4 * (i / 16), 4);
            if k == Kind::Q4_0 || k == Kind::Q4_1 {
                low
            } else {
                let h_at: usize = if k == Kind::Q5_0 { 2 } else { 4 };
                low + 16 * integer(b, 8 * h_at + i, 1)
            }
        }
        Kind::Q4K | Kind::Q5K => {
            let start: usize = if k == Kind::Q4K { 16 } else { 48 };
            let low = integer(
                b,
                8 * (start + (i / 64) * 32 + i % 32) + 4 * ((i / 32) % 2),
                4,
            );
            if k == Kind::Q5K {
                low + 16 * integer(b, 8 * (16 + i % 32) + i / 32, 1)
            } else {
                low
            }
        }
        Kind::Q6K => {
            let n = i / 128;
            let quarter = (i % 128) / 32;
            let lane = i % 32;
            let low_at = n * 64 + lane + if quarter == 1 || quarter == 3 { 32 } else { 0 };
            integer(b, low_at * 8 + if quarter >= 2 { 4 } else { 0 }, 4)
                + 16 * integer(b, (128 + n * 32 + lane) * 8 + 2 * quarter, 2)
        }
        Kind::Q3K | Kind::Q2K => {
            let start: usize = if k == Kind::Q3K { 32 } else { 16 };
            let low = integer(
                b,
                (start + (i / 128) * 32 + i % 32) * 8 + 2 * ((i / 32) % 4),
                2,
            );
            if k == Kind::Q3K {
                low + 4 * integer(b, (i % 32) * 8 + i / 32, 1)
            } else {
                low
            }
        }
        // upstream's `else => unreachable`
        _ => unreachable!("code is defined for the reference's own kinds"),
    }
}

/// Element `i`'s value: the original unshifted expression, deliberately not
/// an evaluation of the affine output.
///
/// Upstream: `gguf_repack_ref.zig:127  pub fn value`.
///
/// # Errors
/// The half's [`Error::NonFiniteQuantScale`].
pub fn value(k: Kind, b: &[u8], i: usize) -> Result<f64, Error> {
    let g = geometry(k);
    let p = params(k, b, i / g.group)?;
    let q = f64::from(code(k, b, i));
    Ok(p.d * p.s * (q - p.zero) - p.min * p.m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_bytes(v: u16) -> [u8; 2] {
        v.to_le_bytes()
    }

    /// Each kind's geometry is the one the format pins, and its halves sit
    /// where the definition says.
    #[test]
    fn every_kind_has_its_geometry_and_half_offsets() {
        for (kind, bytes, values, bits, group, halves) in [
            (Kind::Q8_0, 34usize, 32usize, 8u8, 32usize, &[0usize][..]),
            (Kind::Q4_0, 18, 32, 4, 32, &[0]),
            (Kind::Q4_1, 20, 32, 4, 32, &[0, 2]),
            (Kind::Q5_0, 22, 32, 5, 32, &[0]),
            (Kind::Q5_1, 24, 32, 5, 32, &[0, 2]),
            (Kind::Q4K, 144, 256, 4, 32, &[0, 2]),
            (Kind::Q5K, 176, 256, 5, 32, &[0, 2]),
            (Kind::Q6K, 210, 256, 6, 16, &[208]),
            (Kind::Q3K, 110, 256, 3, 16, &[108]),
            (Kind::Q2K, 84, 256, 2, 16, &[80, 82]),
        ] {
            let g = geometry(kind);
            assert_eq!(
                g,
                Geometry {
                    bytes,
                    values,
                    bits,
                    group,
                    halves
                },
                "{kind:?}"
            );
            assert_eq!(kind.block().bytes, bytes);
            assert_eq!(kind.block().values, values);
            assert!(KINDS.contains(&kind));
        }
        assert_eq!(KINDS.len(), 10);
    }

    /// Bit runs read least significant first, and halves widen by hand:
    /// ordinary, subnormal and zero are exact, infinities and NaNs refuse.
    #[test]
    fn bits_and_halves_are_read_the_definition_way() {
        assert_eq!(integer(&[0b1010_0101, 0b0000_0011], 0, 4), 0b0101);
        assert_eq!(integer(&[0b1010_0101, 0b0000_0011], 4, 4), 0b1010);
        assert_eq!(integer(&[0b1010_0101, 0b0000_0011], 8, 2), 0b11);

        assert_eq!(half(&f16_bytes(0x3c00), 0), Ok(1.0));
        assert_eq!(half(&f16_bytes(0xc000), 0), Ok(-2.0));
        assert_eq!(half(&f16_bytes(0x3555), 0), Ok(0.333_251_953_125));
        assert_eq!(half(&f16_bytes(0x0000), 0), Ok(0.0));
        assert_eq!(half(&f16_bytes(0x8000), 0), Ok(-0.0));
        assert_eq!(half(&f16_bytes(0x0001), 0), Ok(2f64.powi(-24)));
        assert_eq!(
            half(&f16_bytes(0x03ff), 0),
            Ok((1023.0 / 1024.0) * 2f64.powi(-14))
        );
        for bad in [0x7c00u16, 0xfc00, 0x7e00] {
            assert_eq!(half(&f16_bytes(bad), 0), Err(Error::NonFiniteQuantScale));
        }
    }

    /// A q8_0 block's codes and values: d times the signed code past 128, and
    /// the coefficients agree with the per-element expression.
    #[test]
    fn q8_0_codes_and_values_agree_with_their_coefficients() {
        let mut b = vec![0u8; 34];
        b[..2].copy_from_slice(&f16_bytes(0x3c00)); // d = 1
        for i in 0..32 {
            b[2 + i] = i as u8; // 0..31: signed +128
        }
        assert_eq!(code(Kind::Q8_0, &b, 0), 128);
        assert_eq!(code(Kind::Q8_0, &b, 31), 159);
        assert_eq!(value(Kind::Q8_0, &b, 0), Ok(0.0));
        assert_eq!(value(Kind::Q8_0, &b, 31), Ok(31.0));
        assert_eq!(coefficients(Kind::Q8_0, &b, 0), Ok((1.0, -128.0)));
        // a byte past 127 is the negative half of the signed code
        b[2] = 0xff;
        assert_eq!(code(Kind::Q8_0, &b, 0), 127);
        assert_eq!(value(Kind::Q8_0, &b, 0), Ok(-1.0));
    }

    /// A q4_0 block: the low nibbles are elements 0..16 and the high nibbles
    /// 16..32, with the zero point at 8.
    #[test]
    fn q4_0_nibbles_split_at_sixteen_with_zero_at_eight() {
        let mut b = vec![0u8; 18];
        b[..2].copy_from_slice(&f16_bytes(0x4000)); // d = 2
        b[2] = 0x1f; // element 0 -> 15, element 16 -> 1
        assert_eq!(code(Kind::Q4_0, &b, 0), 15);
        assert_eq!(code(Kind::Q4_0, &b, 16), 1);
        assert_eq!(value(Kind::Q4_0, &b, 0), Ok(14.0));
        assert_eq!(value(Kind::Q4_0, &b, 16), Ok(-14.0));
        assert_eq!(coefficients(Kind::Q4_0, &b, 0), Ok((2.0, -16.0)));
    }

    /// A q4_k block's six-bit scale and minimum split across the table, and
    /// its low bits are four to a byte over 32 values.
    #[test]
    fn q4_k_scales_and_minimums_split_across_the_table() {
        let mut b = vec![0u8; 144];
        b[..2].copy_from_slice(&f16_bytes(0x3c00)); // d = 1
        b[2..4].copy_from_slice(&f16_bytes(0x3800)); // min = 0.5
        // group 0's scale: byte 0 bits 0..6 = 3; group 4's: byte 8 low nibble
        b[4] = 3;
        b[12] = 2; // group 4: 8*(4+4) = byte 12 -> 2
        b[5] = 2; // group 1's six-bit scale
        let p = params(Kind::Q4K, &b, 0).unwrap();
        assert_eq!((p.d, p.s, p.min, p.m, p.zero), (1.0, 3.0, 0.5, 0.0, 0.0));
        let p4 = params(Kind::Q4K, &b, 4).unwrap();
        assert_eq!(p4.s, 2.0);
        assert_eq!(coefficients(Kind::Q4K, &b, 0), Ok((3.0, -0.0)));
        // element 0's low nibble is byte 16's low half; element 32's is its
        // high half (the second half of the same 32-value run)
        b[16] = 0x21;
        assert_eq!(code(Kind::Q4K, &b, 0), 1);
        assert_eq!(code(Kind::Q4K, &b, 32), 2);
        assert_eq!(value(Kind::Q4K, &b, 0), Ok(3.0));
        assert_eq!(value(Kind::Q4K, &b, 32), Ok(4.0));
    }

    /// A q6_k block: six-bit codes split low and high, and the signed
    /// six-bit group scale offsets the zero point to 32.
    #[test]
    fn q6_k_puts_its_signed_scale_at_192_and_its_half_at_208() {
        let mut b = vec![0u8; 210];
        b[208..210].copy_from_slice(&f16_bytes(0x3c00)); // d = 1
        b[192] = 0xff; // group 0's scale is -1
        b[0] = 0x05; // element 0's low four bits
        assert_eq!(params(Kind::Q6K, &b, 0).unwrap().s, -1.0);
        assert_eq!(code(Kind::Q6K, &b, 0) & 0xf, 5);
        assert_eq!(value(Kind::Q6K, &b, 0), Ok(27.0));
        // the top two bits of the high half add 16 to the low four
        b[128] = 0x03; // element 0, quarter 0: bits 0..2
        assert_eq!(code(Kind::Q6K, &b, 0), 5 + 16 * 3);
        assert_eq!(value(Kind::Q6K, &b, 0), Ok(-21.0));
    }
}
