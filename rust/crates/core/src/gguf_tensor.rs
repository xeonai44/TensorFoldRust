//! GGUF tensor dimensions are stored with the contiguous dimension first;
//! blocks may not cross its row boundary.
//!
//! Port of `zig/src/core/gguf_tensor.zig` (101 lines). The kind ids keep
//! upstream's numbering (including the gaps), and the cursor's
//! `unsupported` slot records the name and id of a tensor whose kind the port
//! does not know, as upstream's `problem.*` does. Upstream has no tests in
//! this file; the walks here build the serialized records by hand and read
//! them back.

use crate::gguf_value::{self, UnsupportedTensor};

/// A tensor's storage kind.
///
/// Upstream: `gguf_tensor.zig:4  pub const Kind`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Bf16 = 30,
}

/// One block's shape: the values it holds and the bytes it takes.
///
/// Upstream: `gguf_tensor.zig:26  pub fn block` (the anonymous struct it
/// returns).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub values: usize,
    pub bytes: usize,
}

impl Kind {
    /// The kind's block shape.
    ///
    /// Upstream: `gguf_tensor.zig:26  pub fn block`.
    pub fn block(self) -> Block {
        match self {
            Kind::F32 | Kind::I32 => Block {
                values: 1,
                bytes: 4,
            },
            Kind::F16 | Kind::Bf16 | Kind::I16 => Block {
                values: 1,
                bytes: 2,
            },
            Kind::I8 => Block {
                values: 1,
                bytes: 1,
            },
            Kind::I64 | Kind::F64 => Block {
                values: 1,
                bytes: 8,
            },
            Kind::Q4_0 => Block {
                values: 32,
                bytes: 18,
            },
            Kind::Q4_1 => Block {
                values: 32,
                bytes: 20,
            },
            Kind::Q5_0 => Block {
                values: 32,
                bytes: 22,
            },
            Kind::Q5_1 => Block {
                values: 32,
                bytes: 24,
            },
            Kind::Q8_0 => Block {
                values: 32,
                bytes: 34,
            },
            Kind::Q8_1 => Block {
                values: 32,
                bytes: 36,
            },
            Kind::Q2K => Block {
                values: 256,
                bytes: 84,
            },
            Kind::Q3K => Block {
                values: 256,
                bytes: 110,
            },
            Kind::Q4K => Block {
                values: 256,
                bytes: 144,
            },
            Kind::Q5K => Block {
                values: 256,
                bytes: 176,
            },
            Kind::Q6K => Block {
                values: 256,
                bytes: 210,
            },
            Kind::Q8K => Block {
                values: 256,
                bytes: 292,
            },
        }
    }

    /// The kind with id `id`, if it is one of the assigned ids.
    ///
    /// Upstream: `std.enums.fromInt(Kind, kind)` in `gguf_tensor.zig:83`.
    pub fn from_u32(id: u32) -> Option<Kind> {
        Some(match id {
            0 => Kind::F32,
            1 => Kind::F16,
            2 => Kind::Q4_0,
            3 => Kind::Q4_1,
            6 => Kind::Q5_0,
            7 => Kind::Q5_1,
            8 => Kind::Q8_0,
            9 => Kind::Q8_1,
            10 => Kind::Q2K,
            11 => Kind::Q3K,
            12 => Kind::Q4K,
            13 => Kind::Q5K,
            14 => Kind::Q6K,
            15 => Kind::Q8K,
            24 => Kind::I8,
            25 => Kind::I16,
            26 => Kind::I32,
            27 => Kind::I64,
            28 => Kind::F64,
            30 => Kind::Bf16,
            _ => return None,
        })
    }
}

/// A tensor's index record: its name, kind, dimensions (contiguous first) and
/// byte range, with the bytes themselves when they are attached.
///
/// Upstream: `gguf_tensor.zig:49  pub const Tensor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tensor<'a> {
    pub name: &'a [u8],
    pub kind: Kind,
    pub rank: u8,
    pub shape: [u64; 4],
    pub offset: usize,
    pub len: usize,
    pub bytes: &'a [u8],
}

/// Why a tensor's row cannot be borrowed, or its record cannot be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidTensorRow,
    InvalidTensorName,
    InvalidTensorRank,
    ZeroTensorDimension,
    TensorShapeOverflow,
    UnsupportedTensorType,
    InvalidBlockShape,
    TensorOffsetOverflow,
    /// The cursor's own refusal (truncated or over-limit input).
    Cursor(gguf_value::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidTensorRow => "InvalidTensorRow",
            Error::InvalidTensorName => "InvalidTensorName",
            Error::InvalidTensorRank => "InvalidTensorRank",
            Error::ZeroTensorDimension => "ZeroTensorDimension",
            Error::TensorShapeOverflow => "TensorShapeOverflow",
            Error::UnsupportedTensorType => "UnsupportedTensorType",
            Error::InvalidBlockShape => "InvalidBlockShape",
            Error::TensorOffsetOverflow => "TensorOffsetOverflow",
            Error::Cursor(e) => return write!(f, "{e}"),
        })
    }
}

impl std::error::Error for Error {}

impl From<gguf_value::Error> for Error {
    fn from(e: gguf_value::Error) -> Self {
        Error::Cursor(e)
    }
}

impl<'a> Tensor<'a> {
    /// Borrow one row of a matrix as a rank-one tensor. The original bytes
    /// must remain alive.
    ///
    /// Upstream: `gguf_tensor.zig:60  pub fn row`.
    ///
    /// # Errors
    /// [`Error::InvalidTensorRow`] for a tensor that is not a matrix whose
    /// rows are whole blocks, holds no attached bytes, is shorter than its
    /// rows need, or for an index past the last row.
    pub fn row(&self, index: usize) -> Result<Tensor<'a>, Error> {
        // A zero-row matrix fails `index >= t.shape[1]` for every index, so
        // `rows` below is never zero.
        if self.rank != 2 || index >= self.shape[1] as usize || self.bytes.len() != self.len {
            return Err(Error::InvalidTensorRow);
        }
        let width = usize::try_from(self.shape[0]).map_err(|_| Error::InvalidTensorRow)?;
        let rows = usize::try_from(self.shape[1]).map_err(|_| Error::InvalidTensorRow)?;
        let layout = self.kind.block();
        if width == 0 || width % layout.values != 0 {
            return Err(Error::InvalidTensorRow);
        }
        let stride = (width / layout.values)
            .checked_mul(layout.bytes)
            .ok_or(Error::InvalidTensorRow)?;
        if self.len / rows != stride || self.len % rows != 0 {
            return Err(Error::InvalidTensorRow);
        }

        let start = index * stride;
        let mut out = *self;
        out.rank = 1;
        out.shape = [width as u64, 1, 1, 1];
        out.offset = self
            .offset
            .checked_add(start)
            .ok_or(Error::InvalidTensorRow)?;
        out.len = stride;
        out.bytes = &self.bytes[start..start + stride];
        Ok(out)
    }

    /// One tensor's index record, borrowing its name from the cursor's bytes
    /// and recording an unassigned kind in the cursor's `unsupported` slot.
    ///
    /// Upstream: `gguf_tensor.zig:76  pub fn read`.
    ///
    /// # Errors
    /// [`Error::InvalidTensorName`] for an empty or NUL-bearing name,
    /// [`Error::InvalidTensorRank`] outside 1..=4,
    /// [`Error::ZeroTensorDimension`], [`Error::TensorShapeOverflow`],
    /// [`Error::UnsupportedTensorType`] for an unassigned kind,
    /// [`Error::InvalidBlockShape`] when the contiguous dimension is not a
    /// whole number of blocks, [`Error::TensorOffsetOverflow`], and
    /// [`Error::Cursor`] for the cursor's own refusals.
    pub fn read(c: &mut gguf_value::Cursor<'a>) -> Result<Tensor<'a>, Error> {
        let name = c.string()?;
        if name.is_empty() || name.contains(&0) {
            return Err(Error::InvalidTensorName);
        }
        let rank = c.int::<u32>()?;
        if rank == 0 || rank > 4 {
            return Err(Error::InvalidTensorRank);
        }
        let mut out = Tensor {
            name,
            kind: Kind::F32,
            rank: rank as u8,
            shape: [1; 4],
            offset: 0,
            len: 0,
            bytes: &[],
        };
        let mut n: u64 = 1;
        for dim in out.shape[..rank as usize].iter_mut() {
            *dim = c.int::<u64>()?;
            if *dim == 0 {
                return Err(Error::ZeroTensorDimension);
            }
            n = n.checked_mul(*dim).ok_or(Error::TensorShapeOverflow)?;
        }
        let kind = c.int::<u32>()?;
        out.kind = match Kind::from_u32(kind) {
            Some(k) => k,
            None => {
                c.unsupported = Some(UnsupportedTensor { name, kind });
                return Err(Error::UnsupportedTensorType);
            }
        };
        let layout = out.kind.block();
        if out.shape[0] % layout.values as u64 != 0 {
            return Err(Error::InvalidBlockShape);
        }
        let bytes = (n / layout.values as u64)
            .checked_mul(layout.bytes as u64)
            .ok_or(Error::TensorShapeOverflow)?;
        out.len = usize::try_from(bytes).map_err(|_| Error::TensorShapeOverflow)?;
        out.offset = usize::try_from(c.int::<u64>()?).map_err(|_| Error::TensorOffsetOverflow)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_value::{Cursor, Limits};

    /// One serialized tensor record: name, rank, dimensions, kind, offset.
    fn record(name: &[u8], rank: u32, dims: &[u64], kind: u32, offset: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&(name.len() as u64).to_le_bytes());
        b.extend_from_slice(name);
        b.extend_from_slice(&rank.to_le_bytes());
        for d in dims {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&kind.to_le_bytes());
        b.extend_from_slice(&offset.to_le_bytes());
        b
    }

    fn cursor(bytes: &[u8]) -> Cursor<'_> {
        Cursor {
            bytes,
            pos: 0,
            ceiling: bytes.len(),
            limits: Limits::default(),
            unsupported: None,
        }
    }

    /// Every kind's block shape is the one upstream pins, and the gaps in the
    /// ids stay gaps.
    #[test]
    fn every_kind_knows_its_block_and_the_id_gaps_stay_unassigned() {
        for (id, kind, values, bytes) in [
            (0u32, Kind::F32, 1usize, 4usize),
            (1, Kind::F16, 1, 2),
            (2, Kind::Q4_0, 32, 18),
            (3, Kind::Q4_1, 32, 20),
            (6, Kind::Q5_0, 32, 22),
            (7, Kind::Q5_1, 32, 24),
            (8, Kind::Q8_0, 32, 34),
            (9, Kind::Q8_1, 32, 36),
            (10, Kind::Q2K, 256, 84),
            (11, Kind::Q3K, 256, 110),
            (12, Kind::Q4K, 256, 144),
            (13, Kind::Q5K, 256, 176),
            (14, Kind::Q6K, 256, 210),
            (15, Kind::Q8K, 256, 292),
            (24, Kind::I8, 1, 1),
            (25, Kind::I16, 1, 2),
            (26, Kind::I32, 1, 4),
            (27, Kind::I64, 1, 8),
            (28, Kind::F64, 1, 8),
            (30, Kind::Bf16, 1, 2),
        ] {
            assert_eq!(Kind::from_u32(id), Some(kind));
            assert_eq!(kind.block(), Block { values, bytes });
        }
        for gap in [4u32, 5, 16, 17, 18, 19, 20, 21, 22, 23, 29, 31] {
            assert_eq!(Kind::from_u32(gap), None);
        }
    }

    fn read<'a>(bytes: &'a [u8]) -> Result<Tensor<'a>, Error> {
        let mut c = cursor(bytes);
        Tensor::read(&mut c)
    }

    /// A record round-trips: the dimensions are contiguous-first, the length
    /// is whole blocks, and a matrix lends its rows.
    #[test]
    fn a_record_round_trips_and_a_matrix_lends_its_rows() {
        let b = record(b"blk.0.weight", 2, &[64, 3], 2, 128);
        let t = read(&b).unwrap();
        assert_eq!(t.name, b"blk.0.weight");
        assert_eq!(t.kind, Kind::Q4_0);
        assert_eq!(t.rank, 2);
        assert_eq!(t.shape, [64, 3, 1, 1]);
        assert_eq!(t.offset, 128);
        // 3 rows of 2 blocks of 18 bytes
        assert_eq!(t.len, 108);

        let bytes = vec![7u8; 108];
        let with_bytes = Tensor { bytes: &bytes, ..t };
        let row = with_bytes.row(1).unwrap();
        assert_eq!(row.rank, 1);
        assert_eq!(row.shape, [64, 1, 1, 1]);
        assert_eq!(row.offset, 128 + 36);
        assert_eq!(row.len, 36);
        assert_eq!(row.bytes, &bytes[36..72]);
        assert_eq!(row.row(0), Err(Error::InvalidTensorRow));
        assert_eq!(
            with_bytes.row(3).map(|r| r.len),
            Err(Error::InvalidTensorRow)
        );
        // without attached bytes a row cannot know its stride's source
        assert_eq!(t.row(0), Err(Error::InvalidTensorRow));
    }

    /// Malformed records are refused by name, and an unassigned kind leaves
    /// its name and id in the cursor's slot.
    #[test]
    fn malformed_records_are_refused_and_a_strange_kind_is_recorded() {
        let b = record(b"", 2, &[32, 2], 0, 0);
        let mut c = cursor(&b);
        assert_eq!(Tensor::read(&mut c).unwrap_err(), Error::InvalidTensorName);
        let b = record(b"a\0b", 2, &[32, 2], 0, 0);
        let mut c = cursor(&b);
        assert_eq!(Tensor::read(&mut c).unwrap_err(), Error::InvalidTensorName);
        let b = record(b"t", 0, &[], 0, 0);
        let mut c = cursor(&b);
        assert_eq!(Tensor::read(&mut c).unwrap_err(), Error::InvalidTensorRank);
        let b = record(b"t", 5, &[1, 1, 1, 1, 1], 0, 0);
        let mut c = cursor(&b);
        assert_eq!(Tensor::read(&mut c).unwrap_err(), Error::InvalidTensorRank);
        let b = record(b"t", 1, &[0], 0, 0);
        let mut c = cursor(&b);
        assert_eq!(
            Tensor::read(&mut c).unwrap_err(),
            Error::ZeroTensorDimension
        );
        // 32 is not a whole Q4_0 block
        let b = record(b"t", 1, &[33], 2, 0);
        let mut c = cursor(&b);
        assert_eq!(Tensor::read(&mut c).unwrap_err(), Error::InvalidBlockShape);
        assert_eq!(c.unsupported, None);

        let b = record(b"odd", 1, &[32], 4, 0);
        let mut c = cursor(&b);
        assert_eq!(
            Tensor::read(&mut c).unwrap_err(),
            Error::UnsupportedTensorType
        );
        assert_eq!(
            c.unsupported,
            Some(UnsupportedTensor {
                name: b"odd",
                kind: 4
            })
        );

        // a truncated record is the cursor's refusal
        let b = record(b"t", 2, &[32, 2], 0, 0);
        let mut c = cursor(&b[..8]);
        assert_eq!(
            Tensor::read(&mut c).unwrap_err(),
            Error::Cursor(gguf_value::Error::TruncatedInput)
        );
    }
}
