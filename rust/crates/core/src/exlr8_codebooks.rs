//! FORMAT.md 4376bd61: integer and pair trellis codebooks, their rounding,
//! widths and circular states.
//!
//! Port of `zig/src/core/exlr8_codebooks.zig` (124 lines).

use crate::exl3_format::{self as old, f64_of_f16_bits, f64_of_f16_rounded};
use crate::exlr8_codec as codec;

/// Why a codebook or width is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedExlr8Codebook,
    UnsupportedExlr8Width,
    BadExlr8Tile,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedExlr8Codebook => "UnsupportedExlr8Codebook",
            Error::UnsupportedExlr8Width => "UnsupportedExlr8Width",
            Error::BadExlr8Tile => "BadExlr8Tile",
        })
    }
}

impl std::error::Error for Error {}

/// The eight trellis codebooks, their backing numbers the bits (a pair's
/// second bit, an fp16 book's fourth) (exlr8_codebooks.zig:6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Codebook {
    Mcg = 0,
    Mul1 = 1,
    Pmcgx = 2,
    Pmul1x = 3,
    McgF16 = 4,
    Mul1F16 = 5,
    PmcgxF16 = 6,
    Pmul1xF16 = 7,
}

impl Codebook {
    /// Every codebook, in declaration order.
    pub const ALL: [Codebook; 8] = [
        Codebook::Mcg,
        Codebook::Mul1,
        Codebook::Pmcgx,
        Codebook::Pmul1x,
        Codebook::McgF16,
        Codebook::Mul1F16,
        Codebook::PmcgxF16,
        Codebook::Pmul1xF16,
    ];

    /// The codebook a name gives.
    ///
    /// # Errors
    /// [`Error::UnsupportedExlr8Codebook`] for any other name.
    pub fn parse(text: &str) -> Result<Codebook, Error> {
        Codebook::ALL
            .into_iter()
            .find(|book| text == book.name())
            .ok_or(Error::UnsupportedExlr8Codebook)
    }

    pub fn name(self) -> &'static str {
        match self {
            Codebook::Mcg => "mcg",
            Codebook::Mul1 => "mul1",
            Codebook::Pmcgx => "pmcgx",
            Codebook::Pmul1x => "pmul1x",
            Codebook::McgF16 => "mcg-f16",
            Codebook::Mul1F16 => "mul1-f16",
            Codebook::PmcgxF16 => "pmcgx-f16",
            Codebook::Pmul1xF16 => "pmul1x-f16",
        }
    }

    /// Whether the book holds pairs of states.
    pub fn pair(self) -> bool {
        (self as u8) & 2 != 0
    }

    /// Whether the book keeps its values at fp16.
    pub fn fp16(self) -> bool {
        (self as u8) & 4 != 0
    }

    /// The states the book has.
    pub fn states(self) -> usize {
        if self.pair() { 1 << 20 } else { 1 << 16 }
    }

    fn sum_bytes(x: u32) -> u32 {
        (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24)
    }

    /// The integer code of a state, a pair book splitting its two hashes by
    /// parity (exlr8_codebooks.zig:46).
    pub fn integer(self, state: u32, odd: bool) -> i16 {
        let sum = if self.pair() {
            let x = state.wrapping_mul(0x1375_5EC1);
            let y = state.wrapping_mul(0xF8D9_B559);
            if odd {
                Self::sum_bytes((x & 0xFFFF_0000) | (y & 0xFFFF))
            } else {
                Self::sum_bytes((x & 0xFFFF) | (y & 0xFFFF_0000))
            }
        } else {
            Self::sum_bytes(state.wrapping_mul(old::MUL1_MUL))
        };
        sum as i16 - 510
    }

    fn half(bits: u16) -> f64 {
        f64_of_f16_bits(bits)
    }

    /// The raw fp16 value of a state, as its bits (exlr8_codebooks.zig:57).
    pub fn raw(self, state: u32, odd: bool) -> u16 {
        let base = (self as u8) & 3;
        if base == 1 || base == 3 {
            let h = f64::from(i32::from(self.integer(state, odd)) + 1534);
            return f64_of_f16_rounded(
                h * Self::half(old::MUL1_SCALE_BITS) + Self::half(old::MUL1_BIAS_BITS),
            );
        }
        let x = (state.wrapping_mul(old::MCG_MUL) & old::MASK) ^ old::FLIP;
        let y = (state.wrapping_mul(0xBCA1_4C51) & old::MASK) ^ old::FLIP;
        let a: u16 = if base == 2 && odd {
            (x >> 16) as u16
        } else {
            x as u16
        };
        let b: u16 = if base == 2 {
            if odd { y as u16 } else { (y >> 16) as u16 }
        } else {
            (x >> 16) as u16
        };
        f64_of_f16_rounded(Self::half(a) + Self::half(b))
    }

    /// The value the kernels read: the fp16 books their integer times the
    /// scale, else the raw value quantized to E4M3 (or kept at fp16)
    /// (exlr8_codebooks.zig:69).
    pub fn value(self, state: u32, odd: bool) -> f32 {
        if self == Codebook::Mul1F16 || self == Codebook::Pmul1xF16 {
            return self.integer(state, odd) as f32 * f64_of_f16_bits(old::MUL1_SCALE_BITS) as f32;
        }
        let v = f64_of_f16_bits(self.raw(state, odd)) as f32;
        if self.fp16() {
            v
        } else {
            codec::e4m3_value(codec::e4m3_from_f32(v))
        }
    }
}

/// A trellis: a width in halves and its codebook
/// (exlr8_codebooks.zig:78).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trellis {
    pub halves: u8,
    pub book: Codebook,
}

impl Trellis {
    /// A trellis of `halves` halves: at most ten (twelve for an fp16 book),
    /// and even for a non-pair book.
    ///
    /// # Errors
    /// [`Error::UnsupportedExlr8Width`] for an impossible width.
    pub fn init(halves: u8, book: Codebook) -> Result<Trellis, Error> {
        let most: u8 = if book.fp16() { 12 } else { 10 };
        if halves == 0 || halves > most || (!book.pair() && halves & 1 != 0) {
            return Err(Error::UnsupportedExlr8Width);
        }
        Ok(Trellis { halves, book })
    }

    /// A trellis from a `kN` or `kNp5` name: the k doubled, plus the half
    /// width's extra bit (exlr8_codebooks.zig:88).
    ///
    /// # Errors
    /// [`Error::UnsupportedExlr8Width`] for a bad name or width.
    pub fn parse(name: &str, book: Codebook) -> Result<Trellis, Error> {
        if name.len() < 2 || !name.starts_with('k') {
            return Err(Error::UnsupportedExlr8Width);
        }
        let half_width = name.ends_with("p5");
        let digits = &name[1..name.len() - if half_width { 2 } else { 0 }];
        let k: u8 = digits.parse().map_err(|_| Error::UnsupportedExlr8Width)?;
        let h = k.checked_mul(2).ok_or(Error::UnsupportedExlr8Width)?;
        Trellis::init(
            h.checked_add(u8::from(half_width))
                .ok_or(Error::UnsupportedExlr8Width)?,
            book,
        )
    }

    /// The tile's bytes.
    pub fn tile_bytes(&self) -> usize {
        16 * self.halves as usize
    }

    /// The tag the kernels read: a plain mcg book of four to eight even
    /// halves is its half count, else a marked word
    /// (exlr8_codebooks.zig:99).
    pub fn gpu_tag(&self) -> u32 {
        if self.book == Codebook::Mcg && (4..=8).contains(&self.halves) && self.halves % 2 == 0 {
            return u32::from(self.halves / 2);
        }
        65536 | u32::from(self.halves) | (u32::from(self.book as u8) << 8)
    }

    /// The state ending at value `p` in the tile's bit ring
    /// (exlr8_codebooks.zig:104).
    pub fn state(&self, tile: &[u8], p: usize) -> u32 {
        let ring = 128 * self.halves as usize;
        let count: usize = if self.book.pair() { 20 } else { 16 };
        let end = if self.book.pair() {
            (p / 2 + 1) * self.halves as usize
        } else {
            (p + 1) * self.halves as usize / 2
        };
        let start = (end + ring - count) % ring;
        let mut s: u32 = 0;
        for i in 0..count {
            let bit = (start + i) % ring;
            let word = u32::from_le_bytes(tile[bit / 32 * 4..][..4].try_into().expect("4 bytes"));
            s = (s << 1) | ((word >> (31 - bit % 32)) & 1);
        }
        s
    }

    /// The tile's 256 values at their placed positions
    /// (exlr8_codebooks.zig:117).
    ///
    /// # Errors
    /// [`Error::BadExlr8Tile`] for a wrong tile or output length.
    pub fn decode(&self, tile: &[u8], out: &mut [f32], stride: usize) -> Result<(), Error> {
        if tile.len() != self.tile_bytes() || stride < 16 || out.len() < 15 * stride + 16 {
            return Err(Error::BadExlr8Tile);
        }
        for p in 0..256 {
            let at = codec::placement(p);
            out[at[0] as usize * stride + at[1] as usize] =
                self.book.value(self.state(tile, p), p & 1 != 0);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every codebook round-trips through its name, and its pair/fp16/state bits follow the backing number
    /// (exlr8_codebooks.zig:16-42).
    #[test]
    fn the_codebooks_round_trip_and_read_their_bits() {
        for book in Codebook::ALL {
            assert_eq!(Codebook::parse(book.name()), Ok(book));
            let n = book as u8;
            assert_eq!(book.pair(), n & 2 != 0);
            assert_eq!(book.fp16(), n & 4 != 0);
            assert_eq!(book.states(), if book.pair() { 1 << 20 } else { 1 << 16 });
        }
        assert_eq!(
            Codebook::parse("nope"),
            Err(Error::UnsupportedExlr8Codebook)
        );
        // the integer code is a bounded hash difference
        for state in [0u32, 1, 12345, 0xFFFF_FFFF] {
            let v = Codebook::Mcg.integer(state, false);
            assert!((-510..=510).contains(&v), "{v}");
        }
        assert_eq!(Codebook::Mcg.integer(0, false), -510);
    }

    /// The trellis width parses from its name and the tag marks the odd books
    /// (exlr8_codebooks.zig:83-103).
    #[test]
    fn the_trellis_widths_and_tags() {
        assert_eq!(Trellis::parse("k4", Codebook::Mcg).unwrap().halves, 8);
        assert_eq!(Trellis::parse("k4p5", Codebook::Pmcgx).unwrap().halves, 9);
        assert_eq!(
            Trellis::parse("k4p5", Codebook::Mcg),
            Err(Error::UnsupportedExlr8Width)
        );
        assert_eq!(
            Trellis::parse("x4", Codebook::Mcg),
            Err(Error::UnsupportedExlr8Width)
        );
        // a plain mcg book tags its half count
        assert_eq!(Trellis::init(8, Codebook::Mcg).unwrap().gpu_tag(), 4);
        assert_eq!(
            Trellis::init(10, Codebook::Mcg).unwrap().gpu_tag(),
            65536 | 10
        );
        assert_eq!(
            Trellis::init(4, Codebook::Pmcgx).unwrap().gpu_tag(),
            65536 | 4 | (2 << 8)
        );
    }

    /// A zero tile has the zero state, and decoding places a value a position
    /// (exlr8_codebooks.zig:104-123).
    #[test]
    fn a_zero_tile_decodes_at_its_placements() {
        let t = Trellis::init(2, Codebook::Mcg).unwrap();
        let tile = vec![0u8; t.tile_bytes()];
        assert_eq!(t.state(&tile, 0), 0);
        let mut out = vec![0f32; 16 * 16];
        t.decode(&tile, &mut out, 16).unwrap();
        // the value of state 0 at parity 0 is the E4M3 of its raw half
        let want = Codebook::Mcg.value(0, false);
        assert_eq!(out[0], want);
        assert!(out.iter().all(|v| *v == want));
        // a wrong tile length refuses
        assert_eq!(t.decode(&tile[..1], &mut out, 16), Err(Error::BadExlr8Tile));
    }
}
