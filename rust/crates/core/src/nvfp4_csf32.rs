//! csf_32x2_v1 NVFP4 block scales, decoded and encoded on the host
//! (local-inference-lab's docs/csf-scale-blocks.md).
//!
//! Port of `zig/src/core/nvfp4_csf32.zig` (428 lines).

/// Rows of a block; a block is two columns wide, the last of an odd column
/// count one.
const BLOCK_ROWS: usize = 32;
/// A tile is 4 block rows by 2 column pairs; a page indexes 32 tiles.
const TILE_ROWS: usize = 4;
const TILE_PAIRS: usize = 2;
const PAGE_TILES: usize = 32;

/// The highest NVFP4 base: base + 15 is still a byte.
///
/// Upstream: `nvfp4_csf32.zig:13  pub const max_base`.
pub const MAX_BASE: u8 = 240;

/// Why a scale matrix is refused.
///
/// Upstream: `nvfp4_csf32.zig:15  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The parts' lengths disagree with an R x C matrix (R a positive
    /// multiple of 32, C positive).
    CsfShape,
    /// A row base above [`MAX_BASE`].
    CsfBase,
    /// A page's prefixes not from 0 or decreasing, its origin not after the
    /// records before it, or records left over.
    CsfIndex,
    /// An exception outside its block, or not after the block's previous one.
    CsfRecord,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::CsfShape => "csf shape",
            Error::CsfBase => "csf base",
            Error::CsfIndex => "csf index",
            Error::CsfRecord => "csf record",
        })
    }
}

impl std::error::Error for Error {}

/// A scale matrix as stored, little-endian: u8 bases `[R]` and codes
/// `[R*C/2]`, u32 page_bases `[P]`, u16 offsets `[B+P]`.
///
/// Upstream: `nvfp4_csf32.zig:27  pub const Parts`.
#[derive(Clone, Copy, Debug)]
pub struct Parts<'a> {
    pub bases: &'a [u8],
    pub codes: &'a [u8],
    pub page_bases: &'a [u8],
    pub offsets: &'a [u8],
    pub exceptions: &'a [u8],
}

#[derive(Clone, Copy, Debug)]
struct Geometry {
    rows: usize,
    cols: usize,
}

impl Geometry {
    fn of(rows: usize, cols: usize) -> Result<Geometry, Error> {
        if rows == 0 || rows % BLOCK_ROWS != 0 || cols == 0 {
            return Err(Error::CsfShape);
        }
        rows.checked_mul(cols).ok_or(Error::CsfShape)?;
        Ok(Geometry { rows, cols })
    }

    fn block_rows(self) -> usize {
        self.rows / BLOCK_ROWS
    }

    fn pairs(self) -> usize {
        self.cols.div_ceil(2)
    }

    fn blocks(self) -> usize {
        self.block_rows() * self.pairs()
    }

    fn pages(self) -> usize {
        let tiles = self.block_rows().div_ceil(TILE_ROWS) * self.pairs().div_ceil(TILE_PAIRS);
        tiles.div_ceil(PAGE_TILES)
    }
}

/// A block: its first row and column, its width, its tile, and whether it
/// opens a page.
#[derive(Clone, Copy, Debug)]
struct Block {
    row: usize,
    col: usize,
    width: usize,
    tile: usize,
    opens: bool,
}

/// The blocks in stream order: tiles row-major; in a tile, the first column
/// pair's block rows, then the second's.
struct Blocks {
    g: Geometry,
    /// The tile's first block row.
    row: usize,
    /// The tile's first column pair.
    pair: usize,
    /// The block within the tile.
    at: usize,
    tile: usize,
}

impl Iterator for Blocks {
    type Item = Block;

    fn next(&mut self) -> Option<Block> {
        while self.row < self.g.block_rows() {
            let h = TILE_ROWS.min(self.g.block_rows() - self.row);
            let w = TILE_PAIRS.min(self.g.pairs() - self.pair);
            if self.at < h * w {
                let pair = self.pair + self.at / h;
                let b = Block {
                    row: (self.row + self.at % h) * BLOCK_ROWS,
                    col: 2 * pair,
                    width: 2.min(self.g.cols - 2 * pair),
                    tile: self.tile,
                    opens: self.at == 0 && self.tile % PAGE_TILES == 0,
                };
                self.at += 1;
                return Some(b);
            }
            self.at = 0;
            self.tile += 1;
            self.pair += TILE_PAIRS;
            if self.pair >= self.g.pairs() {
                self.pair = 0;
                self.row += TILE_ROWS;
            }
        }
        None
    }
}

fn read16(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(b[2 * i..][..2].try_into().expect("a u16"))
}

fn read32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[4 * i..][..4].try_into().expect("a u32"))
}

fn write16(b: &mut [u8], i: usize, v: u16) {
    b[2 * i..][..2].copy_from_slice(&v.to_le_bytes());
}

fn write32(b: &mut [u8], i: usize, v: u32) {
    b[4 * i..][..4].copy_from_slice(&v.to_le_bytes());
}

/// The R x C scale bytes `p` encodes, row-major into `out`: each offset
/// added to its row's base, then the exceptions.
///
/// Upstream: `nvfp4_csf32.zig:119  pub fn decode`.
///
/// # Errors
/// [`Error::CsfShape`] for mismatched lengths, [`Error::CsfBase`] for a base
/// past the maximum, [`Error::CsfIndex`] or [`Error::CsfRecord`] for a bad
/// page or exception sequence.
pub fn decode(p: Parts<'_>, rows: usize, cols: usize, out: &mut [u8]) -> Result<(), Error> {
    let g = Geometry::of(rows, cols)?;
    let pages = g.pages();
    if out.len() != rows * cols
        || p.bases.len() != rows
        || p.codes.len() != rows * cols / 2
        || p.page_bases.len() != 4 * pages
        || p.offsets.len() != 2 * (g.blocks() + pages)
        || p.exceptions.len() % 2 != 0
    {
        return Err(Error::CsfShape);
    }
    if p.bases.iter().any(|&b| b > MAX_BASE) {
        return Err(Error::CsfBase);
    }
    let records = p.exceptions.len() / 2;
    // Offsets read.
    let mut field: usize = 0;
    // The block's first prefix.
    let mut entry: usize = 0;
    // The page's first record.
    let mut origin: usize = 0;
    // The page's records so far.
    let mut end: usize = 0;
    let it = Blocks {
        g,
        row: 0,
        pair: 0,
        at: 0,
        tile: 0,
    };
    for b in it {
        if b.opens {
            if b.tile != 0 {
                // Past the closed page's terminal prefix.
                entry += 1;
                origin += end;
            }
            if read32(p.page_bases, b.tile / PAGE_TILES) != (2 * origin) as u32
                || read16(p.offsets, entry) != 0
            {
                return Err(Error::CsfIndex);
            }
        }
        for r in 0..BLOCK_ROWS {
            for c in 0..b.width {
                let byte = p.codes[field / 2];
                let offset = if field % 2 == 0 {
                    byte & 0xF
                } else {
                    byte >> 4
                };
                out[(b.row + r) * cols + b.col + c] = p.bases[b.row + r] + offset;
                field += 1;
            }
        }
        let lo = usize::from(read16(p.offsets, entry));
        let hi = usize::from(read16(p.offsets, entry + 1));
        if hi < lo || origin + hi > records {
            return Err(Error::CsfIndex);
        }
        // The lowest position the next record may take.
        let mut after: usize = 0;
        for k in origin + lo..origin + hi {
            let rec = read16(p.exceptions, k);
            // 2 * row + column within the block.
            let at = usize::from(rec & 0xFF);
            if at < after || at / 2 >= BLOCK_ROWS || at % 2 >= b.width {
                return Err(Error::CsfRecord);
            }
            after = at + 1;
            out[(b.row + at / 2) * cols + b.col + at % 2] = (rec >> 8) as u8;
        }
        end = hi;
        entry += 1;
    }
    if origin + end != records {
        return Err(Error::CsfIndex);
    }
    Ok(())
}

/// One matrix's parts, each its own allocation.
///
/// Upstream: `nvfp4_csf32.zig:163  pub const Encoded`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Encoded {
    pub bases: Vec<u8>,
    pub codes: Vec<u8>,
    pub page_bases: Vec<u8>,
    pub offsets: Vec<u8>,
    pub exceptions: Vec<u8>,
}

impl Encoded {
    /// The parts as borrowed slices.
    ///
    /// Upstream: `nvfp4_csf32.zig:170  pub fn parts`.
    pub fn parts(&self) -> Parts<'_> {
        Parts {
            bases: &self.bases,
            codes: &self.codes,
            page_bases: &self.page_bases,
            offsets: &self.offsets,
            exceptions: &self.exceptions,
        }
    }
}

/// `scale` (R x C, row-major) encoded: a row's base starts its most covering
/// 16-wide window, the lowest on a tie.
///
/// Upstream: `nvfp4_csf32.zig:180  pub fn encode`.
///
/// # Errors
/// [`Error::CsfShape`] for bad geometry or lengths, or an exception count
/// past the u32 arena origins.
pub fn encode(scale: &[u8], rows: usize, cols: usize) -> Result<Encoded, Error> {
    let g = Geometry::of(rows, cols)?;
    if scale.len() != rows * cols {
        return Err(Error::CsfShape);
    }
    let pages = g.pages();
    let mut bases = vec![0u8; rows];
    // Exceptions.
    let mut count: usize = 0;
    for (r, base) in bases.iter_mut().enumerate() {
        let mut hist = [0usize; 256];
        for &v in &scale[r * cols..][..cols] {
            hist[v as usize] += 1;
        }
        let mut cover: usize = hist[..16].iter().sum();
        let mut best = cover;
        *base = 0;
        for b in 1..=usize::from(MAX_BASE) {
            cover = cover + hist[b + 15] - hist[b - 1];
            if cover > best {
                best = cover;
                *base = b as u8;
            }
        }
        count += cols - best;
    }
    // The arena's byte origins are u32.
    if count > u32::MAX as usize / 2 {
        return Err(Error::CsfShape);
    }
    let mut codes = vec![0u8; rows * cols / 2];
    let mut page_bases = vec![0u8; 4 * pages];
    let mut offsets = vec![0u8; 2 * (g.blocks() + pages)];
    let mut exceptions = vec![0u8; 2 * count];
    let mut field: usize = 0;
    let mut record: usize = 0;
    let mut entry: usize = 0;
    let mut origin: usize = 0;
    let it = Blocks {
        g,
        row: 0,
        pair: 0,
        at: 0,
        tile: 0,
    };
    for b in it {
        if b.opens {
            if b.tile != 0 {
                entry += 1;
            }
            origin = record;
            write32(&mut page_bases, b.tile / PAGE_TILES, (2 * origin) as u32);
            write16(&mut offsets, entry, 0);
        }
        for r in 0..BLOCK_ROWS {
            for c in 0..b.width {
                let v = scale[(b.row + r) * cols + b.col + c];
                let base = bases[b.row + r];
                let offset: u8 = if v >= base && v - base < 16 {
                    v - base
                } else {
                    write16(
                        &mut exceptions,
                        record,
                        (u16::from(v) << 8) | (2 * r + c) as u16,
                    );
                    record += 1;
                    0
                };
                if field % 2 == 0 {
                    codes[field / 2] = offset;
                } else {
                    codes[field / 2] |= offset << 4;
                }
                field += 1;
            }
        }
        entry += 1;
        // A page holds at most 16384 scales.
        write16(&mut offsets, entry, (record - origin) as u16);
    }
    Ok(Encoded {
        bases,
        codes,
        page_bases,
        offsets,
        exceptions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    /// The decode tests' block: R 32 x C 2, base 10, offset (r + c) % 16,
    /// exceptions 200 at (0, 1) and 3 at (31, 0).
    struct Hand {
        bases: [u8; 32],
        codes: [u8; 32],
        page_bases: [u8; 4],
        offsets: [u8; 4],
        exceptions: [u8; 4],
    }

    impl Hand {
        fn new() -> Hand {
            let mut codes = [0u8; 32];
            for (r, c) in codes.iter_mut().enumerate() {
                // Row r's two offsets, column 0 in the low nibble.
                *c = (r % 16) as u8 | (((r + 1) % 16) as u8) << 4;
            }
            Hand {
                bases: [10; 32],
                codes,
                page_bases: [0; 4],
                offsets: [0, 0, 2, 0],
                exceptions: [1, 200, 62, 3],
            }
        }

        fn parts(&self) -> Parts<'_> {
            Parts {
                bases: &self.bases,
                codes: &self.codes,
                page_bases: &self.page_bases,
                offsets: &self.offsets,
                exceptions: &self.exceptions,
            }
        }
    }

    /// A test matrix: a band per row with stray bytes.
    fn sample(i: usize, row: usize) -> u8 {
        let mut x: u32 = (i as u32)
            .wrapping_mul(0x9E37_79B1)
            .wrapping_add(0x7F4A_7C15);
        x ^= x >> 16;
        x = x.wrapping_mul(0x85EB_CA6B);
        x ^= x >> 13;
        x = x.wrapping_mul(0xC2B2_AE35);
        x ^= x >> 16;
        if x % 11 == 0 {
            return (x >> 8) as u8;
        }
        (96 + (row * 37) % 64 + (x >> 4) as usize % 18) as u8
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Mirrors nvfp4_csf32.zig:269: a block decodes as its row bases plus
    /// offsets, then its exceptions.
    #[test]
    fn a_block_decodes_as_bases_offsets_then_exceptions() {
        let h = Hand::new();
        let mut out = [0u8; 64];
        decode(h.parts(), 32, 2, &mut out).expect("decode");
        for r in 0..32 {
            for c in 0..2 {
                let want: u8 = if r == 0 && c == 1 {
                    200
                } else if r == 31 && c == 0 {
                    3
                } else {
                    (10 + (r + c) % 16) as u8
                };
                assert_eq!(want, out[r * 2 + c]);
            }
        }
    }

    /// Mirrors nvfp4_csf32.zig:279: blocks run tile by tile, the first column
    /// pair's block rows first.
    #[test]
    fn blocks_run_tile_by_tile() {
        let mut scale = [0u8; 64 * 4];
        for r in 0..64 {
            for c in 0..4 {
                scale[r * 4 + c] = (1 + c / 2 * 2 + r / 32) as u8;
            }
        }
        let e = encode(&scale, 64, 4).expect("encode");
        assert_eq!(e.bases, [0u8; 64]);
        for n in 0..4 {
            for &b in &e.codes[32 * n..][..32] {
                assert_eq!(b, 0x11 * (n as u8 + 1));
            }
        }
        assert_eq!(e.exceptions.len(), 0);
    }

    /// Mirrors nvfp4_csf32.zig:293: a row's base is its most covering window,
    /// the lowest on a tie, at most 240.
    #[test]
    fn a_rows_base_is_its_most_covering_window() {
        let mut scale = [5u8; 64];
        scale[..4].copy_from_slice(&[0, 16, 255, 255]);
        let e = encode(&scale, 32, 2).expect("encode");
        assert_eq!(&e.bases[..3], &[0, 240, 0]);
        // 16 at (0, 1).
        assert_eq!(e.exceptions, [1, 16]);
    }

    /// Mirrors nvfp4_csf32.zig:303: parts match the reference encoder's
    /// bytes (each part's sha256 of the `sample` matrix).
    #[test]
    fn parts_match_the_reference_encoders_bytes() {
        let golden: [(usize, usize, [&str; 5]); 3] = [
            (
                32,
                1,
                [
                    "22398d175284dd029a1d821b2246c4dd8a5f26792f18288d4b40a20b2ac81f93",
                    "5ac6a5945f16500911219129984ba8b387a06f24fe383ce4e81a73294065461b",
                    "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119",
                    "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119",
                    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                ],
            ),
            (
                160,
                3,
                [
                    "9d619ac307c9069040829a6706abc714a70e211e4cc11a7ef2f8f061711f15db",
                    "fa7e29965dd9df08cb889d6d92b0b43c7f7653160a0f49b3900f7e380e354816",
                    "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119",
                    "38cbb6ef752ceaff2bc461ca353b7b1c207de8bddcc50509b54921b0cb572895",
                    "b70b64afbf3d1fbcf9024540a08bce3d5d1e387f39604fa3e4c6ffab49b049bb",
                ],
            ),
            (
                160,
                67,
                [
                    "8bfb5a39f0230d3c2010cb2ebd404712c3a599349be267090f1ee3e13fc0443e",
                    "17fc8131793cf5760f182531ce1de42e492a7016f957952784f973c01363fb09",
                    "724141ec21c423374babec5b754ad8556c45639c0183aee003976853f41919a4",
                    "1679e3a939225bcf8ea373a4238cd81696b022eaac1f45e71b66668c63d41534",
                    "e318269691664c405d4ddde7868983f3bf85ed73ca0eae3f956c40d55dad76e0",
                ],
            ),
        ];
        for (rows, cols, want) in golden {
            let scale: Vec<u8> = (0..rows * cols).map(|i| sample(i, i / cols)).collect();
            let e = encode(&scale, rows, cols).expect("encode");
            let got = [&e.bases, &e.codes, &e.page_bases, &e.offsets, &e.exceptions];
            for (bytes, want) in got.into_iter().zip(want) {
                let digest = Sha256::digest(bytes);
                assert_eq!(hex(&digest), want, "{rows}x{cols}");
            }
        }
    }

    /// A splitmix64 stand-in for `std.Random.DefaultPrng`.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: u8) -> u8 {
            (self.next() % u64::from(n)) as u8
        }

        fn byte(&mut self) -> u8 {
            self.next() as u8
        }
    }

    /// Mirrors nvfp4_csf32.zig:343: matrices of every boundary shape decode
    /// to what was encoded (the random source is the port's stand-in).
    #[test]
    fn boundary_shapes_round_trip() {
        let mut rng = Rng(17);
        let shapes = [
            (32usize, 1usize),
            (32, 3),
            (160, 3),
            (160, 67),
            (128, 132),
            (2048, 256),
            (4096, 128),
        ];
        for (rows, cols) in shapes {
            let scale: Vec<u8> = (0..rows * cols)
                .map(|i| {
                    if rng.below(8) == 0 {
                        rng.byte()
                    } else {
                        (100 + i / cols % 50 + usize::from(rng.below(18))) as u8
                    }
                })
                .collect();
            let e = encode(&scale, rows, cols).expect("encode");
            let mut back = vec![0u8; scale.len()];
            decode(e.parts(), rows, cols, &mut back).expect("decode");
            assert_eq!(scale, back, "{rows}x{cols}");
        }
    }

    /// Mirrors nvfp4_csf32.zig:362: malformed parts are refused.
    #[test]
    fn malformed_parts_are_refused() {
        let mut out = [0u8; 64];
        let mut h = Hand::new();
        h.bases[5] = 241;
        assert_eq!(decode(h.parts(), 32, 2, &mut out), Err(Error::CsfBase));
        h = Hand::new();
        // Out of order.
        h.exceptions = [62, 3, 1, 200];
        assert_eq!(decode(h.parts(), 32, 2, &mut out), Err(Error::CsfRecord));
        // Repeated.
        h.exceptions = [1, 200, 1, 3];
        assert_eq!(decode(h.parts(), 32, 2, &mut out), Err(Error::CsfRecord));
        // Row 32.
        h.exceptions = [1, 200, 64, 3];
        assert_eq!(decode(h.parts(), 32, 2, &mut out), Err(Error::CsfRecord));
        h = Hand::new();
        // The page's prefixes start at 1.
        h.offsets = [1, 0, 2, 0];
        assert_eq!(decode(h.parts(), 32, 2, &mut out), Err(Error::CsfIndex));
        // A record left over.
        h.offsets = [0, 0, 1, 0];
        assert_eq!(decode(h.parts(), 32, 2, &mut out), Err(Error::CsfIndex));
        h = Hand::new();
        // The arena starts after a record.
        h.page_bases = [2, 0, 0, 0];
        assert_eq!(decode(h.parts(), 32, 2, &mut out), Err(Error::CsfIndex));
        h = Hand::new();
        assert_eq!(decode(h.parts(), 48, 2, &mut out), Err(Error::CsfShape));
        assert_eq!(decode(h.parts(), 32, 3, &mut out), Err(Error::CsfShape));

        // C 1: column 1 is outside the block.
        let bases = [0u8; 32];
        let codes = [0u8; 16];
        let narrow = Parts {
            bases: &bases,
            codes: &codes,
            page_bases: &[0, 0, 0, 0],
            offsets: &[0, 0, 1, 0],
            exceptions: &[1, 9],
        };
        assert_eq!(decode(narrow, 32, 1, &mut out[..32]), Err(Error::CsfRecord));

        // R 64 x C 2: the second block's prefixes decrease.
        let zeros = [0u8; 64];
        let falling = Parts {
            bases: &zeros,
            codes: &zeros,
            page_bases: &[0, 0, 0, 0],
            offsets: &[0, 0, 1, 0, 0, 0],
            exceptions: &[0, 7],
        };
        let mut wide = [0u8; 128];
        assert_eq!(decode(falling, 64, 2, &mut wide), Err(Error::CsfIndex));
    }

    /// Mirrors nvfp4_csf32.zig:397: a page's origin continues the arena.
    #[test]
    fn a_pages_origin_continues_the_arena() {
        let scale: Vec<u8> = (0..160 * 67).map(|i| sample(i, i / 67)).collect();
        let mut e = encode(&scale, 160, 67).expect("encode");
        let mut out = vec![0u8; scale.len()];
        decode(e.parts(), 160, 67, &mut out).expect("decode");
        let origin = read32(&e.page_bases, 1) + 2;
        write32(&mut e.page_bases, 1, origin);
        assert_eq!(decode(e.parts(), 160, 67, &mut out), Err(Error::CsfIndex));
    }

    /// Mirrors nvfp4_csf32.zig:411: overflowing matrix geometry is refused
    /// before indexing or allocation.
    #[test]
    fn overflowing_geometry_is_refused() {
        let empty = Parts {
            bases: &[],
            codes: &[],
            page_bases: &[],
            offsets: &[],
            exceptions: &[],
        };
        let huge = usize::MAX;
        for (rows, cols) in [(32usize, huge), (huge & !31, 32usize)] {
            assert_eq!(decode(empty, rows, cols, &mut []), Err(Error::CsfShape));
            assert_eq!(encode(&[], rows, cols), Err(Error::CsfShape));
        }
    }

    // Upstream's allocation-failure walk (:426) has no Rust equivalent: the
    // OOM paths are not injectable into Vec/alloc here.
}
