//! EXL3 groups as the pack stores them: trellis geometry, codebooks, a
//! rank's TP slice as byte spans, expert layouts.
//!
//! Port of `zig/src/core/exl3_layout.zig` (252 lines) and its three inline
//! walks. The codebook is re-exported from [`crate::exl3_load`] (itself
//! [`crate::exl3_format`]'s enum); upstream's allocator arguments are gone
//! from [`Layout::of`], which owns its `Vec`s.

/// The three codebooks (upstream `exl3_layout.zig:5` re-export of
/// `exl3_load.zig`'s `Codebook`).
pub use crate::exl3_load::Codebook;

/// The `.mul1` marker magic (upstream `exl3_layout.zig:6 marker_mul1`).
pub const MARKER_MUL1: u32 = 0x83DC_D12D;
/// The `.mcg` marker magic (upstream `exl3_layout.zig:7 marker_mcg`).
pub const MARKER_MCG: u32 = 0xCBAC_1FED;

/// Why a codebook marker, a trellis shape, a TP split or an expert layout
/// refused (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Upstream `error.UnknownCodebookMarker`.
    UnknownCodebookMarker,
    /// Upstream `error.BadTrellis`.
    BadTrellis,
    /// Upstream `error.SplitNotOnBlocks`.
    SplitNotOnBlocks,
    /// Upstream `error.NoExperts`.
    NoExperts,
    /// Upstream `error.ExpertShapesDiffer`.
    ExpertShapesDiffer,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnknownCodebookMarker => "UnknownCodebookMarker",
            Error::BadTrellis => "BadTrellis",
            Error::SplitNotOnBlocks => "SplitNotOnBlocks",
            Error::NoExperts => "NoExperts",
            Error::ExpertShapesDiffer => "ExpertShapesDiffer",
        })
    }
}

impl std::error::Error for Error {}

/// The codebook a group's trellis decodes with: the `.mul1` / `.mcg`
/// marker's value, else the 3-instruction default (upstream
/// `exl3_layout.zig:9 fromMarker`).
///
/// # Errors
/// [`Error::UnknownCodebookMarker`] for any other value.
pub fn from_marker(v: u32) -> Result<Codebook, Error> {
    match v {
        MARKER_MUL1 => Ok(Codebook::Mul1),
        MARKER_MCG => Ok(Codebook::Mcg),
        _ => Err(Error::UnknownCodebookMarker),
    }
}

impl Codebook {
    /// `from_marker` as upstream's test spells it (`Codebook.fromMarker`).
    ///
    /// # Errors
    /// [`Error::UnknownCodebookMarker`] for any other value.
    pub fn from_marker(v: u32) -> Result<Codebook, Error> {
        from_marker(v)
    }
}

/// How a rank holds a group under TP (every boundary a multiple of 128, so
/// Hadamard blocks stay whole) (upstream `exl3_layout.zig:17 Split`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    /// all of it, on every rank
    Whole,
    /// this rank's output columns: N tiles and `svh`
    Col,
    /// this rank's input rows: K tiles and `suh` (a partial sum the ranks
    /// exchange)
    Row,
}

/// One EXL3 matrix y = x @ W, W [K, N]: trellis int16 [K/16, N/16, words],
/// suh fp16 [K], svh fp16 [N] (upstream `exl3_layout.zig:28 Group`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub k_tiles: u32,
    pub n_tiles: u32,
    /// int16 words a 16x16 tile: 16 x bits (the trellis's last dimension)
    pub words: u32,
}

impl Group {
    /// From the trellis entry's shape; a tile must hold whole K2 bytes and 1
    /// to 8 bits a value (upstream `exl3_layout.zig:36 fromShape`).
    ///
    /// # Errors
    /// [`Error::BadTrellis`] for a rank other than 3, an oversized tile
    /// count, a word count outside 16..=128 or not a multiple of 8, or an
    /// empty dimension.
    pub fn from_shape(shape: &[usize]) -> Result<Group, Error> {
        if shape.len() != 3 {
            return Err(Error::BadTrellis);
        }
        if shape[0] > (u32::MAX / 16) as usize || shape[1] > (u32::MAX / 16) as usize {
            return Err(Error::BadTrellis);
        }
        let w = shape[2];
        if !(16..=128).contains(&w) || w % 8 != 0 || shape[0] == 0 || shape[1] == 0 {
            return Err(Error::BadTrellis);
        }
        Ok(Group {
            k_tiles: shape[0] as u32,
            n_tiles: shape[1] as u32,
            words: w as u32,
        })
    }

    pub fn k(&self) -> u32 {
        16 * self.k_tiles
    }

    pub fn n(&self) -> u32 {
        16 * self.n_tiles
    }

    /// Half-bits a value (the kernels' K2): 4 for 2 bits, 16 for 8 bits
    /// (upstream `exl3_layout.zig:52 k2`).
    pub fn k2(&self) -> u32 {
        self.words / 8
    }

    /// Bits a value, in halves exact (k2 / 2) (upstream `exl3_layout.zig:56
    /// bits`).
    pub fn bits(&self) -> f32 {
        self.words as f32 / 16.0
    }

    pub fn tile_bytes(&self) -> u64 {
        u64::from(self.words) * 2
    }

    pub fn trellis_bytes(&self) -> u64 {
        u64::from(self.k_tiles) * u64::from(self.n_tiles) * self.tile_bytes()
    }

    /// The rank's part of the group; a split that does not fall on
    /// 128-value blocks is refused (upstream `exl3_layout.zig:66 part`).
    ///
    /// # Errors
    /// [`Error::SplitNotOnBlocks`] for an impossible world/rank or a split
    /// that does not land on 128-value blocks.
    pub fn part(&self, split: Split, rank: u32, world: u32) -> Result<Part, Error> {
        if world == 0 || rank >= world || world > u32::MAX / 128 {
            return Err(Error::SplitNotOnBlocks);
        }
        let mut p = Part {
            group: *self,
            trellis: Span {
                offset: 0,
                len: self.trellis_bytes(),
                ..Span::default()
            },
            suh: Span {
                offset: 0,
                len: 2 * u64::from(self.k()),
                ..Span::default()
            },
            svh: Span {
                offset: 0,
                len: 2 * u64::from(self.n()),
                ..Span::default()
            },
        };
        match split {
            Split::Whole => {}
            Split::Row => {
                if self.k() % (world * 128) != 0 {
                    return Err(Error::SplitNotOnBlocks);
                }
                let per = self.k_tiles / world;
                p.group.k_tiles = per;
                let row = u64::from(self.n_tiles) * self.tile_bytes();
                p.trellis = Span {
                    offset: u64::from(rank) * u64::from(per) * row,
                    len: u64::from(per) * row,
                    ..Span::default()
                };
                p.suh = Span {
                    offset: 2 * 16 * u64::from(rank) * u64::from(per),
                    len: 2 * 16 * u64::from(per),
                    ..Span::default()
                };
            }
            Split::Col => {
                if self.n() % (world * 128) != 0 {
                    return Err(Error::SplitNotOnBlocks);
                }
                let per = self.n_tiles / world;
                p.group.n_tiles = per;
                // one K-tile row at a time: this rank's N tiles are a run
                // inside each row
                p.trellis = Span {
                    offset: u64::from(rank) * u64::from(per) * self.tile_bytes(),
                    len: u64::from(per) * self.tile_bytes(),
                    stride: u64::from(self.n_tiles) * self.tile_bytes(),
                    count: u64::from(self.k_tiles),
                };
                p.svh = Span {
                    offset: 2 * 16 * u64::from(rank) * u64::from(per),
                    len: 2 * 16 * u64::from(per),
                    ..Span::default()
                };
            }
        }
        Ok(p)
    }
}

/// Bytes of a stored tensor to read: `count` runs of `len` bytes, `stride`
/// apart, from `offset` into the tensor (upstream `exl3_layout.zig:106
/// Span`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub offset: u64,
    pub len: u64,
    pub stride: u64,
    pub count: u64,
}

impl Default for Span {
    fn default() -> Self {
        Span {
            offset: 0,
            len: 0,
            stride: 0,
            count: 1,
        }
    }
}

impl Span {
    pub fn bytes(&self) -> u64 {
        self.len * self.count
    }

    /// The `i`th run's start (upstream `exl3_layout.zig:119 at`).
    pub fn at(&self, i: u64) -> u64 {
        self.offset + i * self.stride
    }
}

/// A rank's slice of a group: its geometry and where its trellis, suh and
/// svh bytes sit in the stored tensors (upstream `exl3_layout.zig:124
/// Part`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub group: Group,
    pub trellis: Span,
    pub suh: Span,
    pub svh: Span,
}

impl Part {
    pub fn bytes(&self) -> u64 {
        self.trellis.bytes() + self.suh.bytes() + self.svh.bytes()
    }
}

/// Whether a routed expert projection stacks one width or goes ragged with a
/// width per expert (upstream's anonymous `kind: enum { stack, ragged }`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutKind {
    Stack,
    Ragged,
}

/// Routed experts of one projection on a rank: one width (X3Stack) or a
/// width per expert (X3Ragged, E2) (upstream `exl3_layout.zig:137
/// Layout`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub kind: LayoutKind,
    pub k_tiles: u32,
    pub n_tiles: u32,
    /// each expert's int16 words a tile
    pub words: Vec<u16>,
    /// each expert's first int16 element in the projection's trellis buffer
    /// (back to back, as `ragged()` packs them)
    pub offsets: Vec<u64>,
    /// int16 elements of every expert's trellis
    pub elements: u64,
}

impl Layout {
    /// The layout of the rank's expert parts; parts must share K and N (the
    /// kernels' tables index one shape) (upstream `exl3_layout.zig:149 of`).
    ///
    /// # Errors
    /// [`Error::NoExperts`] with no parts, [`Error::ExpertShapesDiffer`] for
    /// mismatched K/N, or [`Error::BadTrellis`] on an overflowing
    /// element/byte total.
    pub fn of(parts: &[Part]) -> Result<Layout, Error> {
        if parts.is_empty() {
            return Err(Error::NoExperts);
        }
        let mut words = Vec::with_capacity(parts.len());
        let mut offsets = Vec::with_capacity(parts.len());
        let kt = parts[0].group.k_tiles;
        let nt = parts[0].group.n_tiles;
        let mut at: u64 = 0;
        let mut same = true;
        for p in parts {
            if p.group.k_tiles != kt || p.group.n_tiles != nt {
                return Err(Error::ExpertShapesDiffer);
            }
            let w = u16::try_from(p.group.words).map_err(|_| Error::BadTrellis)?;
            let offset = at;
            let tiles = u64::from(kt)
                .checked_mul(u64::from(nt))
                .ok_or(Error::BadTrellis)?;
            let elements_added = tiles
                .checked_mul(u64::from(p.group.words))
                .ok_or(Error::BadTrellis)?;
            at = at
                .checked_add(elements_added)
                .ok_or(Error::BadTrellis)?;
            if at > u64::MAX / 2 {
                return Err(Error::BadTrellis);
            }
            words.push(w);
            offsets.push(offset);
            same = same && p.group.words == parts[0].group.words;
        }
        Ok(Layout {
            kind: if same {
                LayoutKind::Stack
            } else {
                LayoutKind::Ragged
            },
            k_tiles: kt,
            n_tiles: nt,
            words,
            offsets,
            elements: at,
        })
    }

    pub fn count(&self) -> usize {
        self.words.len()
    }

    pub fn trellis_bytes(&self) -> u64 {
        2 * self.elements
    }

    /// Byte offset of expert `e`'s trellis in the projection buffer: 16-byte
    /// aligned (a tile is 16 K2 bytes) (upstream `exl3_layout.zig:183
    /// byteOffset`).
    pub fn byte_offset(&self, e: usize) -> u64 {
        2 * self.offsets[e]
    }

    /// Experts at each K2 (index = K2, 1..16): the widths x3gm launches once
    /// each (upstream `exl3_layout.zig:188 histogram`).
    pub fn histogram(&self) -> [u32; 17] {
        let mut h = [0u32; 17];
        for &w in &self.words {
            h[(w / 8) as usize] += 1;
        }
        h
    }

    /// Distinct widths: x3gm's launches for this projection (upstream
    /// `exl3_layout.zig:195 widths`).
    pub fn widths(&self) -> u32 {
        self.histogram().iter().filter(|&&c| c > 0).count() as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_geometry_and_k2() {
        // upstream exl3_layout.zig:200
        let g = Group::from_shape(&[320, 144, 32]).unwrap();
        assert_eq!(g.k(), 5120);
        assert_eq!(g.n(), 2304);
        assert_eq!(g.k2(), 4);
        assert_eq!(g.bits(), 2.0);
        assert_eq!(Group::from_shape(&[320, 144, 30]), Err(Error::BadTrellis));
        assert_eq!(Group::from_shape(&[320, 144]), Err(Error::BadTrellis));
        assert_eq!(Codebook::from_marker(0xCBAC_1FED), Ok(Codebook::Mcg));
        assert_eq!(from_marker(0xCBAC_1FED), Ok(Codebook::Mcg));
        assert_eq!(
            Codebook::from_marker(7),
            Err(Error::UnknownCodebookMarker)
        );
    }

    #[test]
    fn tp_parts_rows_contiguous_columns_a_run_a_k_tile_row() {
        // upstream exl3_layout.zig:212
        let w2 = Group::from_shape(&[144, 320, 48]).unwrap(); // a 3-bit routed down projection: 2304 -> 5120
        let r1 = w2.part(Split::Row, 1, 2).unwrap();
        assert_eq!(r1.group.k_tiles, 72);
        assert_eq!(r1.trellis.len, 72 * 320 * 96);
        assert_eq!(r1.trellis.len, r1.trellis.offset);
        assert_eq!(
            r1.suh,
            Span {
                offset: 2 * 1152,
                len: 2 * 1152,
                ..Span::default()
            }
        );
        assert_eq!(r1.svh.len, 2 * 5120);
        let w1 = Group::from_shape(&[320, 144, 32]).unwrap();
        let c1 = w1.part(Split::Col, 1, 2).unwrap();
        assert_eq!(c1.group.n_tiles, 72);
        assert_eq!(c1.trellis.count, 320);
        assert_eq!(c1.trellis.stride, 144 * 64);
        assert_eq!(c1.trellis.offset, 72 * 64);
        assert_eq!(c1.group.trellis_bytes(), c1.trellis.bytes());
        // the 8-bit indexer key projection (512 -> 128) cannot split its 128
        // outputs over two ranks
        let wk = Group::from_shape(&[32, 8, 128]).unwrap();
        assert_eq!(
            wk.part(Split::Col, 0, 2),
            Err(Error::SplitNotOnBlocks)
        );
        assert_eq!(
            wk.trellis_bytes(),
            wk.part(Split::Whole, 1, 2).unwrap().trellis.bytes()
        );
    }

    #[test]
    fn expert_layouts_one_width_stacks_mixed_widths_go_ragged_with_aligned_offsets() {
        // upstream exl3_layout.zig:236
        let two = Group::from_shape(&[144, 320, 32])
            .unwrap()
            .part(Split::Row, 0, 2)
            .unwrap();
        let three = Group::from_shape(&[144, 320, 48])
            .unwrap()
            .part(Split::Row, 0, 2)
            .unwrap();
        let stack = Layout::of(&[two, two, two]).unwrap();
        assert_eq!(stack.kind, LayoutKind::Stack);
        assert_eq!(stack.widths(), 1);
        // a mixed-bit pack's layer 2 down projection on rank 0: 383 experts
        // at 2 bits and one at 3 bits
        let mut parts = [two; 384];
        parts[200] = three;
        let rag = Layout::of(&parts).unwrap();
        assert_eq!(rag.kind, LayoutKind::Ragged);
        assert_eq!(rag.trellis_bytes(), 566968320);
        assert_eq!(rag.histogram()[4], 383);
        assert_eq!(rag.histogram()[6], 1);
        assert_eq!(rag.byte_offset(201) % 16, 0);
        assert_eq!(
            rag.byte_offset(201),
            rag.byte_offset(200) + three.trellis.bytes()
        );
        let odd = Group::from_shape(&[144, 160, 32])
            .unwrap()
            .part(Split::Row, 0, 2)
            .unwrap();
        assert_eq!(
            Layout::of(&[two, odd]),
            Err(Error::ExpertShapesDiffer)
        );
    }
}
