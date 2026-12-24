//! Lossless byte-window4 scale planes, with sorted u24-position/u8-value
//! exceptions.
//!
//! Port of `zig/src/core/nvfp4_csf.zig` (90 lines). This is the fixed-stream
//! checkpoint-plane codec, distinct from the `csf_32x2_v1` encoded block parts
//! of [`crate::nvfp4_csf32`].

/// The exact format tag callers must match before reading a plane.
///
/// Upstream: `nvfp4_csf.zig:5  pub const codec`.
pub const CODEC: &str = "byte-window4-fixed-stream-u24-exceptions/1";

/// The highest byte base: base + 15 is still a byte.
const MAX_BASE: u8 = 240;

/// The largest byte count a plane can contain.
const MAX_PLANE_BYTES: usize = 1 << 24;

/// Why a plane's stored streams or a decode request are refused.
///
/// Upstream: `nvfp4_csf.zig:6  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Rows not a positive multiple of 16, columns not a positive multiple
    /// of two, or a plane larger than 2^24 bytes.
    BadGeometry,
    /// The fixed stream's extent or a row base is invalid.
    BadFixedStream,
    /// Exception bytes are not whole words, out of range, or not strictly
    /// increasing by position.
    BadExceptions,
    /// The requested rectangle is out of bounds or disagrees with `out`.
    BadSlice,
    /// `out` aliases the fixed or exception stream.
    OverlappingOutput,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadGeometry => "bad geometry",
            Error::BadFixedStream => "bad fixed stream",
            Error::BadExceptions => "bad exceptions",
            Error::BadSlice => "bad slice",
            Error::OverlappingOutput => "overlapping output",
        })
    }
}

impl std::error::Error for Error {}

/// A validated, borrowed checkpoint plane; callers keep both streams
/// immutable until decoding finishes.
///
/// Upstream: `nvfp4_csf.zig:9  pub const Plane`.
#[derive(Clone, Copy, Debug)]
pub struct Plane<'a> {
    pub rows: usize,
    pub columns: usize,
    pub fixed: &'a [u8],
    pub exceptions: &'a [u8],
}

impl<'a> Plane<'a> {
    /// Slabs hold 16 row bases followed by those rows' low-even/high-odd
    /// packed offsets.
    ///
    /// Upstream: `nvfp4_csf.zig:16  pub fn init`.
    ///
    /// # Errors
    /// [`Error::BadGeometry`] for an invalid shape, [`Error::BadFixedStream`]
    /// for a wrong extent or row base above [`MAX_BASE`], and
    /// [`Error::BadExceptions`] for malformed or unordered exception words.
    pub fn init(
        rows: usize,
        columns: usize,
        fixed: &'a [u8],
        exceptions: &'a [u8],
    ) -> Result<Plane<'a>, Error> {
        if rows == 0 || rows % 16 != 0 || columns == 0 || columns % 2 != 0 {
            return Err(Error::BadGeometry);
        }
        if columns > MAX_PLANE_BYTES || rows > MAX_PLANE_BYTES / columns {
            return Err(Error::BadGeometry);
        }
        let stride = 16 + 8 * columns;
        let slabs = rows / 16;
        if fixed.len() != slabs.checked_mul(stride).ok_or(Error::BadFixedStream)? {
            return Err(Error::BadFixedStream);
        }
        for slab in 0..slabs {
            for &base in &fixed[slab * stride..][..16] {
                if base > MAX_BASE {
                    return Err(Error::BadFixedStream);
                }
            }
        }
        if exceptions.len() % 4 != 0 {
            return Err(Error::BadExceptions);
        }
        let cells = rows.checked_mul(columns).ok_or(Error::BadExceptions)?;
        let mut previous: Option<u32> = None;
        let mut offset = 0;
        while offset < exceptions.len() {
            let position = word(exceptions, offset) & 0xffffff;
            if position as usize >= cells {
                return Err(Error::BadExceptions);
            }
            if let Some(p) = previous {
                if position <= p {
                    return Err(Error::BadExceptions);
                }
            }
            previous = Some(position);
            offset += 4;
        }
        Ok(Plane {
            rows,
            columns,
            fixed,
            exceptions,
        })
    }

    /// Decode a rectangular TP slice into exactly sized row-major bytes,
    /// without allocating or rounding.
    ///
    /// Upstream: `nvfp4_csf.zig:37  pub fn decode`.
    ///
    /// # Errors
    /// [`Error::BadSlice`] for an out-of-bounds rectangle or mismatched `out`
    /// length, and [`Error::OverlappingOutput`] if `out` aliases either stream.
    pub fn decode(
        &self,
        out: &mut [u8],
        row: usize,
        rows: usize,
        column: usize,
        columns: usize,
    ) -> Result<(), Error> {
        if row > self.rows
            || rows > self.rows - row
            || column > self.columns
            || columns > self.columns - column
        {
            return Err(Error::BadSlice);
        }
        if out.len() != rows.checked_mul(columns).ok_or(Error::BadSlice)? {
            return Err(Error::BadSlice);
        }
        if overlaps(out, self.fixed) || overlaps(out, self.exceptions) {
            return Err(Error::OverlappingOutput);
        }
        if rows == 0 || columns == 0 {
            return Ok(());
        }
        let stride = 16 + 8 * self.columns;
        for r in 0..rows {
            let source_row = row + r;
            let slab = source_row / 16 * stride;
            let base = self.fixed[slab + source_row % 16];
            let codes = slab + 16 + source_row % 16 * (self.columns / 2);
            for c in 0..columns {
                let source_column = column + c;
                let codes_byte = self.fixed[codes + source_column / 2];
                let shift = if source_column % 2 == 0 { 0 } else { 4 };
                out[r * columns + c] = base + ((codes_byte >> shift) & 15);
            }
            let start = source_row * self.columns + column;
            let mut i = self.lower_bound(start);
            let end = start + columns;
            while i < self.exceptions.len() {
                let entry = word(self.exceptions, i);
                let position = (entry & 0xffffff) as usize;
                if position >= end {
                    break;
                }
                out[r * columns + position - start] = (entry >> 24) as u8;
                i += 4;
            }
        }
        Ok(())
    }

    /// The byte offset of the first exception whose position is at least
    /// `position`.
    ///
    /// Upstream: `nvfp4_csf.zig:66  fn lowerBound`.
    fn lower_bound(&self, position: usize) -> usize {
        let mut lo: usize = 0;
        let mut hi = self.exceptions.len() / 4;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if ((word(self.exceptions, mid * 4) & 0xffffff) as usize) < position {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo * 4
    }
}

/// One little-endian exception word at `offset`.
///
/// Upstream: `nvfp4_csf.zig:77  fn word`.
fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..][..4].try_into().expect("a u32"))
}

/// Whether the two byte spans share any address.
///
/// Upstream: `nvfp4_csf.zig:81  fn overlaps`.
fn overlaps(out: &[u8], source: &[u8]) -> bool {
    if out.is_empty() || source.is_empty() {
        return false;
    }
    let a = out.as_ptr() as usize;
    let b = source.as_ptr() as usize;
    if a <= b {
        b - a < out.len()
    } else {
        a - b < source.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors nvfp4_csf_test.zig:7: a handwritten slab preserves nibble
    /// order, bases and exception bytes.
    #[test]
    fn handwritten_slab_preserves_nibble_order_bases_and_exception_bytes() {
        let mut fixed = [0u8; 32];
        fixed[0] = 240;
        fixed[1] = 1;
        fixed[16] = 0xf0;
        fixed[17] = 0x21;
        let exceptions = [2u8, 0, 0, 255, 31, 0, 0, 128];
        let plane = Plane::init(16, 2, &fixed, &exceptions).expect("plane");
        let mut out = [0u8; 32];
        plane.decode(&mut out, 0, 16, 0, 2).expect("decode");
        assert_eq!(&out[..4], &[240, 255, 255, 3]);
        assert_eq!(out[31], 128);
        let mut odd = [0u8; 2];
        plane.decode(&mut odd, 0, 2, 1, 1).expect("decode odd");
        assert_eq!(&odd, &[255, 3]);
    }

    /// An independently generated source plus both stored streams.
    struct Fixture {
        fixed: Vec<u8>,
        exceptions: Vec<u8>,
        source: Vec<u8>,
        rows: usize,
        columns: usize,
    }

    impl Fixture {
        fn init(rows: usize, columns: usize) -> Fixture {
            let len = rows * columns;
            let mut source = vec![0u8; len];
            let mut fixed = vec![0u8; rows + len / 2];
            let mut exceptions = vec![0u8; len.div_ceil(97) * 4];
            let mut cursor = 0usize;
            for row in 0..rows {
                let base = ((row * 37 + 19) % 241) as u8;
                let slab = row / 16 * (16 + columns * 8);
                fixed[slab + row % 16] = base;
                for column in 0..columns {
                    let i = row * columns + column;
                    let delta = ((column * 11 + row * 3) % 16) as u8;
                    source[i] = base + delta;
                    let offset = slab + 16 + row % 16 * (columns / 2) + column / 2;
                    fixed[offset] |= delta << if column % 2 == 0 { 0 } else { 4 };
                    if i % 97 == 0 {
                        source[i] = ((i / 97) % 256) as u8;
                        let record = i as u32 | (u32::from(source[i]) << 24);
                        exceptions[cursor..][..4].copy_from_slice(&record.to_le_bytes());
                        cursor += 4;
                    }
                }
            }
            Fixture {
                fixed,
                exceptions,
                source,
                rows,
                columns,
            }
        }

        fn check(&self, row: usize, rows: usize, column: usize, columns: usize) {
            let mut out = vec![0xd6u8; rows * columns];
            let plane =
                Plane::init(self.rows, self.columns, &self.fixed, &self.exceptions).expect("plane");
            plane
                .decode(&mut out, row, rows, column, columns)
                .expect("decode");
            for r in 0..rows {
                assert_eq!(
                    &out[r * columns..][..columns],
                    &self.source[(row + r) * self.columns + column..][..columns],
                );
            }
        }
    }

    /// Mirrors nvfp4_csf_test.zig:79: full planes and row/column TP
    /// partitions reproduce independent source bytes.
    #[test]
    fn full_planes_and_row_and_column_tp_partitions_reproduce_source_bytes() {
        for (rows, columns) in [(16usize, 2usize), (32, 20), (640, 160), (2560, 40)] {
            let fixture = Fixture::init(rows, columns);
            fixture.check(0, rows, 0, columns);
            for rank in 0..2 {
                fixture.check(rank * rows / 2, rows / 2, 0, columns);
                fixture.check(0, rows, rank * columns / 2, columns / 2);
            }
            fixture.check(15, 1, 1, columns - 1);
        }
    }

    /// Mirrors nvfp4_csf_test.zig:92: all 256 byte values survive exception
    /// decoding unchanged.
    #[test]
    fn all_256_byte_values_survive_exception_decoding_unchanged() {
        let fixed = [0u8; 144];
        let mut exceptions = [0u8; 1024];
        for i in 0..256 {
            let record = (i as u32) * 0x0100_0001;
            exceptions[i * 4..][..4].copy_from_slice(&record.to_le_bytes());
        }
        let plane = Plane::init(16, 16, &fixed, &exceptions).expect("plane");
        let mut out = [0u8; 256];
        plane.decode(&mut out, 0, 16, 0, 16).expect("decode");
        for (i, &value) in out.iter().enumerate() {
            assert_eq!(value, i as u8);
        }
    }

    /// Mirrors nvfp4_csf_test.zig:102: the last u24 position is valid and
    /// larger planes are refused.
    #[test]
    fn last_u24_position_is_valid_and_larger_planes_are_refused() {
        let columns = 1 << 20;
        let fixed = vec![0u8; 16 + 8 * columns];
        let plane = Plane::init(16, columns, &fixed, &[255, 255, 255, 173]).expect("plane");
        let mut out = [0u8; 1];
        plane
            .decode(&mut out, 15, 1, columns - 1, 1)
            .expect("decode");
        assert_eq!(&out, &[173]);
        assert_eq!(
            Plane::init(32, columns, &fixed, &[]).unwrap_err(),
            Error::BadGeometry
        );
    }

    /// Mirrors nvfp4_csf_test.zig:114: bad geometry, truncated streams,
    /// overflow bases and unordered exceptions are refused.
    #[test]
    fn bad_geometry_truncated_streams_overflow_bases_and_unordered_exceptions_are_refused() {
        let mut fixed = [0u8; 32];
        for (rows, columns) in [
            (0usize, 2usize),
            (1, 2),
            (16, 0),
            (16, 3),
            (16, 1 << 24),
            (1 << 24, 2),
        ] {
            assert_eq!(
                Plane::init(rows, columns, &fixed, &[]).unwrap_err(),
                Error::BadGeometry
            );
        }
        assert_eq!(
            Plane::init(16, 2, &fixed[..31], &[]).unwrap_err(),
            Error::BadFixedStream
        );
        fixed[15] = 241;
        assert_eq!(
            Plane::init(16, 2, &fixed, &[]).unwrap_err(),
            Error::BadFixedStream
        );
        fixed[15] = 0;
        assert_eq!(
            Plane::init(16, 2, &fixed, &[0]).unwrap_err(),
            Error::BadExceptions
        );
        assert_eq!(
            Plane::init(16, 2, &fixed, &[32, 0, 0, 1]).unwrap_err(),
            Error::BadExceptions
        );
        assert_eq!(
            Plane::init(16, 2, &fixed, &[1, 0, 0, 2, 1, 0, 0, 3]).unwrap_err(),
            Error::BadExceptions
        );
        assert_eq!(
            Plane::init(16, 2, &fixed, &[2, 0, 0, 2, 1, 0, 0, 3]).unwrap_err(),
            Error::BadExceptions
        );
    }

    /// Mirrors nvfp4_csf_test.zig:129: invalid slices and aliased storage
    /// fail before output changes.
    ///
    /// The two aliased-output calls upstream (:142-143) pass `&mut fixed` and
    /// `&mut exceptions` as the output while the plane borrows those same
    /// buffers; safe Rust cannot form that mutable alias, so the overlap
    /// predicate is walked directly here and `decode`'s rejection is kept in
    /// its validation path.
    #[test]
    fn invalid_slices_and_aliased_storage_fail_before_output_changes() {
        let fixed = [0u8; 32];
        let exceptions = [0u8, 0, 0, 1];
        let plane = Plane::init(16, 2, &fixed, &exceptions).expect("plane");
        let mut out = [0xd6u8; 32];
        assert_eq!(plane.decode(&mut out, 17, 0, 0, 2), Err(Error::BadSlice));
        assert_eq!(plane.decode(&mut out, 0, 17, 0, 2), Err(Error::BadSlice));
        assert_eq!(plane.decode(&mut out, 0, 16, 3, 0), Err(Error::BadSlice));
        assert_eq!(plane.decode(&mut out, 0, 16, 1, 2), Err(Error::BadSlice));
        assert_eq!(
            plane.decode(&mut out[..31], 0, 16, 0, 2),
            Err(Error::BadSlice)
        );
        let poison = [0xd6u8; 32];
        assert_eq!(&out, &poison);

        // Upstream nvfp4_csf_test.zig:142-143 overlap checks, adapted to
        // shared slices of one buffer.
        let storage = [0u8; 32];
        assert!(overlaps(&storage, &storage));
        assert!(overlaps(&storage[..16], &storage[8..24]));
        assert!(overlaps(&storage[8..24], &storage[..16]));
        assert!(overlaps(&storage[8..16], &storage[..24]));
        assert!(overlaps(&storage[..24], &storage[8..16]));
        assert!(!overlaps(&storage[..16], &storage[16..]));
        assert!(!overlaps(&storage[16..], &storage[..16]));
        assert!(!overlaps(&storage[..0], &storage));
        assert!(!overlaps(&storage, &storage[..0]));
        assert!(!overlaps(&storage[..0], &storage[..0]));

        plane
            .decode(&mut out[..0], 16, 0, 2, 0)
            .expect("empty slice");
    }
}
