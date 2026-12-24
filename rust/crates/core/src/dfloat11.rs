//! DFloat11 groups: checks their tables and decodes their Huffman-coded BF16 exponents block by block.
//!
//! Port of `zig/src/core/dfloat11.zig` (475 lines). The group's byte buffers
//! stay borrowed slices, as upstream's `Group` holds them; no allocator is
//! needed to check or decode a group.

use std::fmt;

/// Why a DFloat11 group was refused.
///
/// Upstream: `dfloat11.zig:5  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The lookup tables are not a whole number of tables, or fewer than two.
    LutsShape,
    /// A table entry names a table past the last one.
    LutsPointer,
    /// A table is reached twice, or a pointer makes a cycle.
    LutsTree,
    /// A path walks more than four tables.
    LutsDepth,
    /// The output positions are not a whole number of entries, or fewer than two.
    PositionsShape,
    /// The output positions do not cover the sign-mantissa bytes in order.
    PositionsRange,
    /// The encoded stream's block count does not match the output positions.
    StreamBlocks,
    /// The gaps are not sized for the blocks and threads.
    GapsShape,
    /// A block's codes do not end at its next output position.
    BlockCount,
    /// A thread's gap does not match where the stream walk is.
    GapMismatch,
    /// A code reached an element whose code length is zero.
    CodeLength,
    /// A code's length does not match the depth of the tables walked.
    CodeDepth,
    /// The stream ended before the last element's code fit in it.
    StreamEnd,
    /// The split positions are not a valid split of the members.
    SplitPositions,
    /// `bytes_per_thread` is not 8.
    UnsupportedBytesPerThread,
    /// `threads_per_block` is zero.
    UnsupportedThreadsPerBlock,
    /// The output slice is not twice the sign-mantissa bytes.
    OutputSize,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::LutsShape => "LutsShape",
            Error::LutsPointer => "LutsPointer",
            Error::LutsTree => "LutsTree",
            Error::LutsDepth => "LutsDepth",
            Error::PositionsShape => "PositionsShape",
            Error::PositionsRange => "PositionsRange",
            Error::StreamBlocks => "StreamBlocks",
            Error::GapsShape => "GapsShape",
            Error::BlockCount => "BlockCount",
            Error::GapMismatch => "GapMismatch",
            Error::CodeLength => "CodeLength",
            Error::CodeDepth => "CodeDepth",
            Error::StreamEnd => "StreamEnd",
            Error::SplitPositions => "SplitPositions",
            Error::UnsupportedBytesPerThread => "UnsupportedBytesPerThread",
            Error::UnsupportedThreadsPerBlock => "UnsupportedThreadsPerBlock",
            Error::OutputSize => "OutputSize",
        })
    }
}

impl std::error::Error for Error {}

/// One group's stored tensors, as the bytes of the safetensors file.
///
/// Upstream: `dfloat11.zig:26  pub const Group`.
///
/// Upstream's defaults are `bytes_per_thread = 8` and `threads_per_block =
/// 512`; Rust struct literals cannot omit fields, so callers spell them out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group<'a> {
    pub luts: &'a [u8],
    pub encoded_exponent: &'a [u8],
    pub sign_mantissa: &'a [u8],
    pub output_positions: &'a [u8],
    pub gaps: &'a [u8],
    pub bytes_per_thread: u32,
    pub threads_per_block: u32,
}

/// Member j's element range `[begin, end)`.
///
/// Upstream: `dfloat11.zig:150  pub fn member`'s anonymous return struct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    pub begin: usize,
    pub end: usize,
}

const POINTER: usize = 240; // entries from here to 255 name table 256 - entry
const MAX_TABLES: usize = 4; // tables on a path: a code has at most 32 bits
const THREAD_BITS: u64 = 64; // the bits of a thread's chunk, n = 8 bytes

/// Checks the group's shapes and tables (everything that can be checked without walking the stream).
///
/// Upstream: `dfloat11.zig:41  pub fn check`.
///
/// # Errors
/// The first shape or table rule the group breaks, named as upstream names it.
pub fn check(g: Group<'_>) -> Result<(), Error> {
    if g.bytes_per_thread != 8 {
        return Err(Error::UnsupportedBytesPerThread);
    }
    if g.threads_per_block == 0 {
        return Err(Error::UnsupportedThreadsPerBlock);
    }
    if g.luts.len() % 256 != 0 || g.luts.len() < 2 * 256 {
        return Err(Error::LutsShape);
    }
    check_tree(g.luts)?;
    let p = g.output_positions;
    if p.len() % 4 != 0 || p.len() < 8 {
        return Err(Error::PositionsShape);
    }
    let blocks = p.len() / 4 - 1;
    if position(p, 0) != 0 || position(p, blocks) as usize != g.sign_mantissa.len() {
        return Err(Error::PositionsRange);
    }
    for b in 1..blocks + 1 {
        if position(p, b) < position(p, b - 1) {
            return Err(Error::PositionsRange);
        }
    }
    let t: u64 = g.threads_per_block as u64;
    let threads = (g.encoded_exponent.len() as u64).div_ceil(8);
    if threads.div_ceil(t) != blocks as u64 {
        return Err(Error::StreamBlocks);
    }
    if g.gaps.len() as u64 != (5 * blocks as u64 * t).div_ceil(8) {
        return Err(Error::GapsShape);
    }
    Ok(())
}

/// Walks the tables from table 0: each pointer names a table below k, reached once, at most four tables deep.
///
/// Upstream: `dfloat11.zig:58  fn checkTree`.
fn check_tree(luts: &[u8]) -> Result<(), Error> {
    let k = luts.len() / 256 - 1;
    let mut depth = [0u8; 257 - POINTER];
    let mut queue = [0usize; 257 - POINTER];
    depth[0] = 1;
    queue[0] = 0;
    let mut queued: usize = 1;
    for i in 0..depth.len() {
        if i == queued {
            break;
        }
        let t = queue[i];
        for &e in &luts[256 * t..][..256] {
            if (e as usize) < POINTER {
                continue;
            }
            let c = 256 - e as usize;
            if c >= k {
                return Err(Error::LutsPointer);
            }
            if depth[c] != 0 {
                return Err(Error::LutsTree);
            }
            if depth[t] as usize == MAX_TABLES {
                return Err(Error::LutsDepth);
            }
            depth[c] = depth[t] + 1;
            queue[queued] = c;
            queued += 1;
        }
    }
    Ok(())
}

/// Decodes the whole group into out, 2 * N bytes of little-endian BF16; out is unspecified on an error.
///
/// Upstream: `dfloat11.zig:82  pub fn decode`.
///
/// # Errors
/// [`Error::OutputSize`] when `out` is not twice the sign-mantissa bytes, or
/// any error [`check`] or a block walk returns.
pub fn decode(g: Group<'_>, out: &mut [u8]) -> Result<(), Error> {
    if out.len() != 2 * g.sign_mantissa.len() {
        return Err(Error::OutputSize);
    }
    check(g)?;
    for b in 0..g.output_positions.len() / 4 - 1 {
        decode_block(g, b, out)?;
    }
    Ok(())
}

/// Decodes the codes that begin in block b's bytes, from its first gap to where the next block's first gap points.
///
/// Upstream: `dfloat11.zig:89  fn decodeBlock`.
fn decode_block(g: Group<'_>, b: usize, out: &mut [u8]) -> Result<(), Error> {
    let k = g.luts.len() / 256 - 1;
    let lengths = &g.luts[256 * k..][..256];
    let s = g.encoded_exponent;
    let s_bits = 8 * s.len() as u64;
    let n = g.sign_mantissa.len();
    let last = b + 2 == g.output_positions.len() / 4;
    let first = b as u64 * g.threads_per_block as u64;
    let end = (first + g.threads_per_block as u64) * THREAD_BITS;
    let stop: usize = position(g.output_positions, b + 1) as usize;
    let mut i: usize = position(g.output_positions, b) as usize;
    if b == 0 && gap(g.gaps, 0) != 0 {
        return Err(Error::GapMismatch);
    }
    let mut pos = first * THREAD_BITS + gap(g.gaps, first);
    let mut thread = first; // the thread whose gap the walk has met
    while pos < end {
        if i == stop {
            if last {
                break;
            }
            return Err(Error::BlockCount);
        }
        let at = pos / THREAD_BITS;
        if at != thread {
            if pos - at * THREAD_BITS != gap(g.gaps, at) {
                return Err(Error::GapMismatch);
            }
            thread = at;
        }
        let mut e = g.luts[byte_at(s, pos) as usize];
        let mut d: u64 = 1;
        while (e as usize) >= POINTER {
            e = g.luts[256 * (256 - e as usize) + byte_at(s, pos + 8 * d) as usize];
            d += 1;
        }
        let len: u64 = lengths[e as usize] as u64;
        if len == 0 {
            return Err(Error::CodeLength);
        }
        if len.div_ceil(8) != d {
            return Err(Error::CodeDepth);
        }
        let sm = g.sign_mantissa[i];
        let v = ((sm & 0x80) as u16) << 8 | (e as u16) << 7 | (sm & 0x7f) as u16;
        out[2 * i..][..2].copy_from_slice(&v.to_le_bytes());
        pos += len;
        i += 1;
        if i == n && (pos > s_bits || pos + 8 <= s_bits) {
            return Err(Error::StreamEnd);
        }
    }
    if i != stop {
        return Err(Error::BlockCount);
    }
    if !last && pos != end + gap(g.gaps, first + g.threads_per_block as u64) {
        return Err(Error::GapMismatch);
    }
    Ok(())
}

/// Upstream: `dfloat11.zig:130  fn position`.
fn position(p: &[u8], b: usize) -> u32 {
    let bytes: [u8; 4] = p[4 * b..][..4]
        .try_into()
        .expect("a position is four bytes");
    u32::from_le_bytes(bytes)
}

/// Thread j's 5-bit gap, packed most significant bit first; bits past the packing are zero, as `byteAt` reads them.
///
/// Upstream: `dfloat11.zig:135  fn gap`.
fn gap(gaps: &[u8], j: u64) -> u64 {
    let q = (5 * j / 8) as usize;
    let hi = if q < gaps.len() { gaps[q] } else { 0 } as u16;
    let lo = if q + 1 < gaps.len() { gaps[q + 1] } else { 0 } as u16;
    let pair = hi << 8 | lo;
    let shift = (11 - 5 * j % 8) as u32;
    ((pair >> shift) & 31) as u64
}

/// The 8 stream bits from bit `bit`, most significant first; bits past the stream are zero.
///
/// Upstream: `dfloat11.zig:142  fn byteAt`.
fn byte_at(s: &[u8], bit: u64) -> u8 {
    let q = bit / 8;
    let hi: u16 = if q < s.len() as u64 {
        s[q as usize] as u16
    } else {
        0
    };
    let lo: u16 = if q + 1 < s.len() as u64 {
        s[(q + 1) as usize] as u16
    } else {
        0
    };
    let shift = (8 - bit % 8) as u32;
    ((hi << 8 | lo) >> shift) as u8
}

/// Member j's element range [begin, end) from split_positions' bytes (little-endian i64, members - 1 of them).
///
/// Upstream: `dfloat11.zig:150  pub fn member`.
///
/// # Errors
/// [`Error::SplitPositions`] when the member index is out of range, the
/// split bytes are the wrong count, a split is negative, or the splits are
/// out of order or past `elements`.
pub fn member(
    split_positions: &[u8],
    members: usize,
    elements: usize,
    j: usize,
) -> Result<Bounds, Error> {
    if members == 0 || j >= members {
        return Err(Error::SplitPositions);
    }
    if split_positions.len() % 8 != 0 || split_positions.len() / 8 != members - 1 {
        return Err(Error::SplitPositions);
    }
    let mut begin: usize = 0;
    let mut end: usize = 0;
    let mut prev: usize = 0;
    for i in 0..members {
        let split = if i + 1 == members {
            elements
        } else {
            let bytes: [u8; 8] = split_positions[8 * i..][..8]
                .try_into()
                .expect("a split is eight bytes");
            usize::try_from(i64::from_le_bytes(bytes)).map_err(|_| Error::SplitPositions)?
        };
        if split < prev {
            return Err(Error::SplitPositions);
        }
        if i == j {
            begin = prev;
            end = split;
        }
        prev = split;
    }
    Ok(Bounds { begin, end })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::zig_random::Random;
    use crate::dfloat11_fixtures::{GROUPS, Group as FixtureGroup};

    /// Upstream: `dfloat11.zig:171  const Buf`.
    struct Buf {
        luts: [u8; 6 * 256],
        enc: [u8; 512],
        pos: [u8; 64],
        gaps: [u8; 384],
        sm: [u8; 1536],
        luts_len: usize,
        enc_len: usize,
        pos_len: usize,
        gaps_len: usize,
        sm_len: usize,
        threads_per_block: u32,
        bytes_per_thread: u32,
    }

    impl Buf {
        /// Upstream: `dfloat11.zig:185  fn init`.
        fn init(f: &FixtureGroup) -> Buf {
            let mut b = Buf {
                luts: [0; 6 * 256],
                enc: [0; 512],
                pos: [0; 64],
                gaps: [0; 384],
                sm: [0; 1536],
                luts_len: f.luts.len(),
                enc_len: f.encoded_exponent.len(),
                pos_len: f.output_positions.len(),
                gaps_len: f.gaps.len(),
                sm_len: f.sign_mantissa.len(),
                threads_per_block: f.threads_per_block,
                bytes_per_thread: 8,
            };
            b.luts[..f.luts.len()].copy_from_slice(f.luts);
            b.enc[..f.encoded_exponent.len()].copy_from_slice(f.encoded_exponent);
            b.pos[..f.output_positions.len()].copy_from_slice(f.output_positions);
            b.gaps[..f.gaps.len()].copy_from_slice(f.gaps);
            b.sm[..f.sign_mantissa.len()].copy_from_slice(f.sign_mantissa);
            b
        }

        /// Upstream: `dfloat11.zig:202  fn group`.
        fn group(&self) -> Group<'_> {
            Group {
                luts: &self.luts[..self.luts_len],
                encoded_exponent: &self.enc[..self.enc_len],
                sign_mantissa: &self.sm[..self.sm_len],
                output_positions: &self.pos[..self.pos_len],
                gaps: &self.gaps[..self.gaps_len],
                bytes_per_thread: self.bytes_per_thread,
                threads_per_block: self.threads_per_block,
            }
        }

        /// Upstream: `dfloat11.zig:214  fn bytes`.
        fn bytes(&mut self, which: usize) -> &mut [u8] {
            match which {
                0 => &mut self.luts[..self.luts_len],
                1 => &mut self.enc[..self.enc_len],
                2 => &mut self.pos[..self.pos_len],
                _ => &mut self.gaps[..self.gaps_len],
            }
        }

        /// Upstream: `dfloat11.zig:223  fn position`.
        fn position(&self, i: usize) -> u32 {
            position(&self.pos, i)
        }

        /// Upstream: `dfloat11.zig:227  fn setPosition`.
        fn set_position(&mut self, i: usize, v: u32) {
            self.pos[4 * i..][..4].copy_from_slice(&v.to_le_bytes());
        }

        /// Upstream: `dfloat11.zig:231  fn setGap`.
        fn set_gap(&mut self, j: usize, v: u8) {
            for i in 0..5 {
                let bit = 5 * j + i;
                let mask = 0x80u8 >> (bit % 8) as u32;
                if (v >> (4 - i) as u32) & 1 == 1 {
                    self.gaps[bit / 8] |= mask;
                } else {
                    self.gaps[bit / 8] &= !mask;
                }
            }
        }

        /// Upstream: `dfloat11.zig:239  fn decoded`.
        fn decoded<'a>(&self, out: &'a mut [u8]) -> Result<&'a [u8], Error> {
            let n = 2 * self.sm_len;
            decode(self.group(), &mut out[..n])?;
            Ok(&out[..n])
        }

        /// Upstream: `dfloat11.zig:244  fn refused`.
        fn refused(&self, want: Error) {
            let mut out = [0u8; 2 * 1536];
            assert_eq!(self.decoded(&mut out), Err(want));
        }
    }

    /// Upstream: `dfloat11.zig:250  fn splitBytes`.
    fn split_bytes(f: &FixtureGroup) -> Vec<u8> {
        let mut buf = vec![0u8; 8 * f.split_positions.len()];
        for (i, &s) in f.split_positions.iter().enumerate() {
            buf[8 * i..][..8].copy_from_slice(&s.to_le_bytes());
        }
        buf
    }

    /// Upstream: `dfloat11.zig:255  test "every fixture group passes the
    /// checks, decodes to its bytes and splits into its members"`.
    #[test]
    fn every_fixture_group_passes_the_checks_decodes_to_its_bytes_and_splits_into_its_members() {
        let mut out = [0u8; 2 * 1536];
        for f in GROUPS {
            let b = Buf::init(f);
            check(b.group()).expect("fixture group passes the checks");
            assert_eq!(f.want, b.decoded(&mut out).expect("fixture group decodes"));
            assert_eq!(f.tables, f.luts.len() / 256 - 1);
            let split = split_bytes(f);
            let mut at: usize = 0;
            for j in 0..f.members {
                let r = member(&split, f.members, f.elements, j).expect("member bounds");
                assert_eq!(at, r.begin);
                if j + 1 < f.members {
                    assert_eq!(f.split_positions[j], r.end as i64);
                }
                at = r.end;
            }
            assert_eq!(f.elements, at);
        }
    }

    /// Upstream: `dfloat11.zig:275  test "a stream of the wrong length is
    /// refused"`.
    #[test]
    fn a_stream_of_the_wrong_length_is_refused() {
        let fx = GROUPS;
        let mut b = Buf::init(&fx[1]);
        b.enc_len -= 33;
        b.refused(Error::StreamBlocks);
        b = Buf::init(&fx[1]);
        b.enc_len += 32;
        b.refused(Error::StreamBlocks);
        b = Buf::init(&fx[1]);
        b.enc_len = 0;
        b.refused(Error::StreamBlocks);
        b = Buf::init(&fx[0]);
        b.enc_len -= 1;
        b.refused(Error::StreamEnd);
        b = Buf::init(&fx[0]);
        b.enc_len += 1;
        b.refused(Error::StreamEnd);
        b = Buf::init(&fx[0]);
        b.sm_len = 192;
        b.set_position(1, 192);
        b.refused(Error::StreamEnd);
        b.enc_len = 24;
        let mut out = [0u8; 2 * 1536];
        assert_eq!(
            &fx[0].want[..2 * 192],
            b.decoded(&mut out).expect("short group decodes")
        );
    }

    /// Upstream: `dfloat11.zig:301  test "sign_mantissa, gaps and
    /// output_positions of the wrong shape are refused"`.
    #[test]
    fn sign_mantissa_gaps_and_output_positions_of_the_wrong_shape_are_refused() {
        let fx = GROUPS;
        let mut b = Buf::init(&fx[1]);
        b.sm_len -= 1;
        b.refused(Error::PositionsRange);
        b = Buf::init(&fx[1]);
        b.sm_len += 1;
        b.refused(Error::PositionsRange);
        b = Buf::init(&fx[1]);
        b.gaps_len -= 1;
        b.refused(Error::GapsShape);
        b = Buf::init(&fx[1]);
        b.gaps_len += 1;
        b.refused(Error::GapsShape);
        b = Buf::init(&fx[1]);
        b.pos_len -= 1;
        b.refused(Error::PositionsShape);
        b = Buf::init(&fx[1]);
        b.pos_len -= 4;
        b.refused(Error::PositionsRange);
        b = Buf::init(&fx[1]);
        b.pos_len = 4;
        b.refused(Error::PositionsShape);
    }

    /// Upstream: `dfloat11.zig:326  test "output positions that do not count
    /// the blocks' elements are refused"`.
    #[test]
    fn output_positions_that_do_not_count_the_blocks_elements_are_refused() {
        let fx = GROUPS;
        let mut b = Buf::init(&fx[1]);
        b.set_position(0, 1);
        b.refused(Error::PositionsRange);
        b = Buf::init(&fx[1]);
        b.set_position(5, 241);
        b.refused(Error::PositionsRange);
        b = Buf::init(&fx[1]);
        let next = b.position(3) + 1;
        b.set_position(2, next);
        b.refused(Error::PositionsRange);
        b = Buf::init(&fx[1]);
        let next = b.position(1) + 1;
        b.set_position(1, next);
        b.refused(Error::BlockCount);
    }

    /// Upstream: `dfloat11.zig:342  test "tables that are not a tree of at
    /// most four levels are refused"`.
    #[test]
    fn tables_that_are_not_a_tree_of_at_most_four_levels_are_refused() {
        let fx = GROUPS;
        let mut b = Buf::init(&fx[0]);
        b.luts_len = 256;
        b.refused(Error::LutsShape);
        b = Buf::init(&fx[0]);
        b.luts_len = 513;
        b.refused(Error::LutsShape);
        b = Buf::init(&fx[0]);
        b.luts[7] = 255; // upstream's 256 - 1
        b.refused(Error::LutsPointer);
        b = Buf::init(&fx[2]);
        assert_eq!(255u8, b.luts[255]);
        b.luts[3] = 255;
        b.refused(Error::LutsTree);
        b = Buf::init(&fx[0]);
        b.luts_len = 6 * 256;
        b.luts.fill(0);
        for t in 0..4 {
            b.luts[256 * t] = (255 - t) as u8;
        }
        b.refused(Error::LutsDepth);
    }

    /// Upstream: `dfloat11.zig:364  test "elements whose code has no length,
    /// or a length that does not fit its tables, are refused"`.
    #[test]
    fn elements_whose_code_has_no_length_or_a_length_that_does_not_fit_its_tables_are_refused() {
        let fx = GROUPS;
        let mut b = Buf::init(&fx[0]);
        b.luts[256 + 0x78] = 9;
        b.refused(Error::CodeDepth);
        b = Buf::init(&fx[0]);
        b.luts[128..256].fill(0);
        b.enc[3] = 0x10;
        b.refused(Error::CodeLength);
    }

    /// Upstream: `dfloat11.zig:375  test "a gap that names another offset,
    /// or an unsupported n or T, is refused"`.
    #[test]
    fn a_gap_that_names_another_offset_or_an_unsupported_n_or_t_is_refused() {
        let fx = GROUPS;
        let mut b = Buf::init(&fx[1]);
        b.set_gap(1, 2);
        b.refused(Error::GapMismatch);
        b = Buf::init(&fx[0]);
        b.bytes_per_thread = 4;
        b.refused(Error::UnsupportedBytesPerThread);
        b = Buf::init(&fx[0]);
        b.threads_per_block = 0;
        b.refused(Error::UnsupportedThreadsPerBlock);
    }

    /// Upstream: `dfloat11.zig:388  test "split positions out of order, past
    /// N or of the wrong count are refused"`.
    #[test]
    fn split_positions_out_of_order_past_n_or_of_the_wrong_count_are_refused() {
        let f = &GROUPS[1];
        let mut split = split_bytes(f);
        assert_eq!(member(&split, 3, f.elements, 0), Err(Error::SplitPositions));
        assert_eq!(
            member(&split[..16], 4, f.elements, 0),
            Err(Error::SplitPositions)
        );
        assert_eq!(member(&split, 4, 210, 0), Err(Error::SplitPositions));
        split[..8].copy_from_slice(&62i64.to_le_bytes());
        assert_eq!(member(&split, 4, f.elements, 3), Err(Error::SplitPositions));
        split[..8].copy_from_slice(&(-1i64).to_le_bytes());
        assert_eq!(member(&split, 4, f.elements, 3), Err(Error::SplitPositions));
    }

    /// Upstream: `dfloat11.zig:401  test "bits after the last element are not
    /// checked, whatever entries they reach"`.
    #[test]
    fn bits_after_the_last_element_are_not_checked_whatever_entries_they_reach() {
        let f = &GROUPS[0];
        let mut out = [0u8; 2 * 1536];
        for v in [0x79u8, 0x00] {
            let mut b = Buf::init(f);
            b.luts[128..256].fill(v);
            b.luts[256 + 0x79] = 20;
            b.enc[24] |= 0x1f;
            assert_eq!(
                f.want,
                b.decoded(&mut out).expect("trailing bits do not matter")
            );
        }
    }

    /// Upstream: `dfloat11.zig:413  test "random single-byte changes are
    /// refused or decoded, never anything else"`.
    #[test]
    fn random_single_byte_changes_are_refused_or_decoded_never_anything_else() {
        let mut r = Random::new(1117);
        let mut out = [0u8; 2 * 1536];
        let mut seen = [0usize; 2];
        for _ in 0..4000 {
            let index = r.uint_less_than_usize(GROUPS.len());
            let mut b = Buf::init(&GROUPS[index]);
            let which = r.uint_less_than_usize(4);
            let field_len = b.bytes(which).len();
            let at = r.uint_less_than_usize(field_len);
            let value = r.u8();
            b.bytes(which)[at] = value;
            if b.decoded(&mut out).is_err() {
                seen[0] += 1;
                continue;
            }
            seen[1] += 1;
        }
        assert!(seen[0] > 0 && seen[1] > 0);
    }

    /// Upstream: `dfloat11.zig:432  test "every block's first gap must
    /// continue the stream where the block before it ended"`.
    #[test]
    fn every_blocks_first_gap_must_continue_the_stream_where_the_block_before_it_ended() {
        let fx = GROUPS;
        let mut b = Buf::init(&fx[0]);
        b.set_gap(0, 5);
        b.refused(Error::GapMismatch);
        for f in GROUPS {
            let blocks = f.output_positions.len() / 4 - 1;
            if blocks == 1 {
                continue;
            }
            for k in 0..blocks {
                let j = k * f.threads_per_block as usize;
                for step in [1i64, -1] {
                    let v = gap(f.gaps, j as u64) as i64 + step;
                    if !(0..=31).contains(&v) {
                        continue;
                    }
                    b = Buf::init(f);
                    b.set_gap(j, v as u8);
                    b.refused(Error::GapMismatch);
                }
            }
        }
    }

    /// Upstream: `dfloat11.zig:453  test "a table no pointer names is not
    /// walked and does not change the values"`.
    #[test]
    fn a_table_no_pointer_names_is_not_walked_and_does_not_change_the_values() {
        let f = &GROUPS[2];
        let mut b = Buf::init(f);
        b.luts[768..1024].copy_from_slice(&f.luts[512..768]);
        for (i, e) in b.luts[512..768].iter_mut().enumerate() {
            *e = (i * 151 + 7) as u8;
        }
        b.luts_len = 1024;
        let mut out = [0u8; 2 * 1536];
        assert_eq!(f.want, b.decoded(&mut out).expect("unused table ignored"));
    }

    /// Upstream: `dfloat11.zig:463  test "an output of the wrong size is
    /// refused"`.
    #[test]
    fn an_output_of_the_wrong_size_is_refused() {
        let b = Buf::init(&GROUPS[1]);
        let mut out = [0u8; 2 * 1536];
        assert_eq!(
            decode(b.group(), &mut out[..2 * b.sm_len + 2]),
            Err(Error::OutputSize)
        );
        assert_eq!(
            decode(b.group(), &mut out[..2 * b.sm_len - 1]),
            Err(Error::OutputSize)
        );
    }

    /// Upstream: `dfloat11.zig:470  test "a gap past the packing reads as
    /// zero bits, as a stream byte past the stream does"`.
    #[test]
    fn a_gap_past_the_packing_reads_as_zero_bits_as_a_stream_byte_past_the_stream_does() {
        let gaps = [0xffu8]; // threads 0 and 1 (bits 0..9): 31, then 0b11100 = 28 from the byte and two zero bits
        assert_eq!(gap(&gaps, 0), 31);
        assert_eq!(gap(&gaps, 1), 28);
        assert_eq!(gap(&gaps, 2), 0);
    }
}
