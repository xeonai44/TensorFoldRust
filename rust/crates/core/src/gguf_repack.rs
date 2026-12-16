//! Compact affine codes with FP32 metadata, written from the GGUF block-layout
//! definitions for the ten plain quants.
//!
//! Port of `zig/src/core/gguf_repack.zig` (109 lines). `Affine` owns its three
//! vectors, so upstream's allocator argument and `deinit` become `Vec` and
//! `Drop`. `decodeBlock`'s comptime kind becomes a runtime parameter, and the
//! same output it produced in Zig is kept: the code mask is taken before the
//! zero point is subtracted and only q4_k adds its bias back (q6_k and q5_0
//! keep the definition's signed sum). `into` still checks its inputs for
//! overlap by address and length; safe Rust already rules out aliasing
//! between the borrowed slices, so the check is a contract check rather than
//! a soundness one.

use crate::gguf_repack_blocks as blocks;
use crate::gguf_tensor::Kind;

pub use blocks::validate;

/// A kind's packed-code width and elements per scale group.
///
/// Upstream: `gguf_repack.zig:6  pub const Format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    pub bits: u8,
    pub group: usize,
}

/// Why a repack request was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedRepackType,
    InvalidBlockLength,
    RepackSizeOverflow,
    InvalidRepackStorage,
    OverlappingRepackStorage,
    NonFiniteQuantScale,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedRepackType => "UnsupportedRepackType",
            Error::InvalidBlockLength => "InvalidBlockLength",
            Error::RepackSizeOverflow => "RepackSizeOverflow",
            Error::InvalidRepackStorage => "InvalidRepackStorage",
            Error::OverlappingRepackStorage => "OverlappingRepackStorage",
            Error::NonFiniteQuantScale => "NonFiniteQuantScale",
        })
    }
}

impl std::error::Error for Error {}

impl From<blocks::Error> for Error {
    fn from(e: blocks::Error) -> Self {
        match e {
            blocks::Error::NonFiniteQuantScale => Error::NonFiniteQuantScale,
        }
    }
}

/// A kind's packed-code format.
///
/// Upstream: `gguf_repack.zig:7  pub fn format`.
///
/// # Errors
/// [`Error::UnsupportedRepackType`] for the kinds the affine formats do not
/// cover.
pub fn format(kind: Kind) -> Result<Format, Error> {
    Ok(match kind {
        Kind::Q8_0 => Format { bits: 8, group: 32 },
        Kind::Q4_0 | Kind::Q4_1 | Kind::Q4K => Format { bits: 4, group: 32 },
        Kind::Q5_0 | Kind::Q5_1 | Kind::Q5K => Format { bits: 5, group: 32 },
        Kind::Q6K => Format { bits: 6, group: 16 },
        Kind::Q3K => Format { bits: 3, group: 16 },
        Kind::Q2K => Format { bits: 2, group: 16 },
        _ => return Err(Error::UnsupportedRepackType),
    })
}

/// The storage a repack produces.
///
/// Upstream: `gguf_repack.zig:18  pub const Layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub format: Format,
    pub elements: usize,
    pub groups: usize,
    pub words: usize,
}

/// The layout for `bytes` of source blocks.
///
/// Upstream: `gguf_repack.zig:24  pub fn layout`.
///
/// # Errors
/// [`Error::UnsupportedRepackType`], [`Error::InvalidBlockLength`] for an
/// empty or partial block, and [`Error::RepackSizeOverflow`].
pub fn layout(kind: Kind, bytes: usize) -> Result<Layout, Error> {
    let f = format(kind)?;
    let block = kind.block();
    if bytes == 0 || bytes % block.bytes != 0 {
        return Err(Error::InvalidBlockLength);
    }
    let n = (bytes / block.bytes)
        .checked_mul(block.values)
        .ok_or(Error::RepackSizeOverflow)?;
    let words = (n / 32)
        .checked_mul(usize::from(f.bits))
        .ok_or(Error::RepackSizeOverflow)?;
    Ok(Layout {
        format: f,
        elements: n,
        groups: n / f.group,
        words,
    })
}

/// One repacked source: the layout and the three owned arrays.
///
/// The packed words hold logical element `i` at bits `[i*bits, (i+1)*bits)`,
/// low bit first; group boundaries need not be word boundaries. Upstream's
/// `gpa` and `deinit` are the vectors' own allocation and `Drop`.
///
/// Upstream: `gguf_repack.zig:32  pub const Affine`.
#[derive(Clone, Debug, PartialEq)]
pub struct Affine {
    pub shape: Layout,
    pub words: Vec<u32>,
    pub scales: Vec<f32>,
    pub biases: Vec<f32>,
}

/// A finite-block repack with owned storage and no narrowing; affine
/// cancellation can change the sign of zero.
///
/// Upstream: `gguf_repack.zig:48  pub fn repack`.
///
/// # Errors
/// The layout's refusals and [`Error::NonFiniteQuantScale`] for a non-finite
/// half field.
pub fn repack(kind: Kind, src: &[u8]) -> Result<Affine, Error> {
    let l = layout(kind, src.len())?;
    blocks::validate(kind, src)?;
    let mut words = vec![0u32; l.words];
    let mut scales = vec![0f32; l.groups];
    let mut biases = vec![0f32; l.groups];
    blocks::write(
        kind,
        src,
        l.format.bits,
        l.format.group,
        &mut words,
        &mut scales,
        &mut biases,
    );
    Ok(Affine {
        shape: l,
        words,
        scales,
        biases,
    })
}

/// A slice's address and byte length.
fn span<T>(s: &[T]) -> (usize, usize) {
    (s.as_ptr() as usize, std::mem::size_of_val(s))
}

/// Whether two byte ranges overlap, by address and length.
///
/// Upstream: `gguf_repack.zig:60  fn overlap`.
pub(crate) fn overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    if a.1 == 0 || b.1 == 0 {
        return false;
    }
    if a.0 <= b.0 {
        b.0 - a.0 < a.1
    } else {
        a.0 - b.0 < b.1
    }
}

/// Repack into caller-provided storage. All admission checks finish before
/// any write; inputs and all three outputs must be disjoint.
///
/// Upstream: `gguf_repack.zig:67  pub fn into`.
///
/// # Errors
/// The layout's refusals, [`Error::InvalidRepackStorage`] when any array's
/// length disagrees with the layout, [`Error::OverlappingRepackStorage`],
/// and [`Error::NonFiniteQuantScale`].
pub fn into(
    kind: Kind,
    src: &[u8],
    words: &mut [u32],
    scales: &mut [f32],
    biases: &mut [f32],
) -> Result<(), Error> {
    let l = layout(kind, src.len())?;
    if words.len() != l.words || scales.len() != l.groups || biases.len() != l.groups {
        return Err(Error::InvalidRepackStorage);
    }
    let parts = [span(src), span(words), span(scales), span(biases)];
    for i in 0..parts.len() {
        for j in i + 1..parts.len() {
            if overlap(parts[i], parts[j]) {
                return Err(Error::OverlappingRepackStorage);
            }
        }
    }
    blocks::validate(kind, src)?;
    blocks::write(
        kind,
        src,
        l.format.bits,
        l.format.group,
        words,
        scales,
        biases,
    );
    Ok(())
}

/// Decode one Q4_K, Q6_K or Q5_0 block to F32 with the source's rounding and
/// signed zero.
///
/// Upstream: `gguf_repack.zig:79  pub fn decodeBlock`.
///
/// # Errors
/// [`Error::UnsupportedRepackType`] for any other kind,
/// [`Error::InvalidBlockLength`] for a source or output of the wrong size,
/// and the repack's own refusals.
pub fn decode_block(kind: Kind, src: &[u8], output: &mut [f32]) -> Result<(), Error> {
    let zero_point: i32 = match kind {
        Kind::Q4K => 0,
        Kind::Q6K => 32,
        Kind::Q5_0 => 16,
        _ => return Err(Error::UnsupportedRepackType),
    };
    let block = kind.block();
    if src.len() != block.bytes || output.len() != block.values {
        return Err(Error::InvalidBlockLength);
    }
    let l = layout(kind, block.bytes)?;
    let mut words = vec![0u32; l.words];
    let mut scales = vec![0f32; l.groups];
    let mut biases = vec![0f32; l.groups];
    into(kind, src, &mut words, &mut scales, &mut biases)?;
    let bits = l.format.bits;
    for (i, v) in output.iter_mut().enumerate() {
        let at = i * usize::from(bits);
        let shift = at % 32;
        let mut code = words[at / 32] >> shift;
        if shift + usize::from(bits) > 32 {
            code |= words[at / 32 + 1] << (32 - shift);
        }
        code &= (1u32 << bits) - 1;
        let group = i / l.format.group;
        let centered = code as i32 - zero_point;
        *v = scales[group] * centered as f32;
        if kind == Kind::Q4K {
            *v += biases[group];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic block whose half fields are finite: 1.0 for the scale,
    /// 0.5 for any second half.
    fn block(kind: Kind, seed: u64) -> Vec<u8> {
        let g = crate::gguf_repack_ref::geometry(kind);
        let mut b = vec![0u8; g.bytes];
        let mut x = seed | 1;
        for v in b.iter_mut() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *v = x as u8;
        }
        for at in g.halves {
            let bits: u16 = if *at == 0 { 0x3c00 } else { 0x3800 };
            b[*at..*at + 2].copy_from_slice(&bits.to_le_bytes());
        }
        b
    }

    /// Every affine kind has its format, its layout scales with the block
    /// count, and the unrepacked kinds refuse.
    #[test]
    fn formats_and_layouts_cover_the_ten_kinds_and_refuse_the_rest() {
        for (kind, bits, group) in [
            (Kind::Q8_0, 8u8, 32usize),
            (Kind::Q4_0, 4, 32),
            (Kind::Q4_1, 4, 32),
            (Kind::Q4K, 4, 32),
            (Kind::Q5_0, 5, 32),
            (Kind::Q5_1, 5, 32),
            (Kind::Q5K, 5, 32),
            (Kind::Q6K, 6, 16),
            (Kind::Q3K, 3, 16),
            (Kind::Q2K, 2, 16),
        ] {
            assert_eq!(format(kind), Ok(Format { bits, group }));
            let block = kind.block();
            let l = layout(kind, block.bytes * 2).unwrap();
            assert_eq!(l.elements, block.values * 2);
            assert_eq!(l.groups, block.values * 2 / group);
            assert_eq!(l.words, block.values * 2 / 32 * usize::from(bits));
        }
        for kind in [Kind::F32, Kind::F16, Kind::I8, Kind::Bf16] {
            assert_eq!(format(kind), Err(Error::UnsupportedRepackType));
            assert_eq!(layout(kind, 32), Err(Error::UnsupportedRepackType));
        }
        assert_eq!(layout(Kind::Q4_0, 0), Err(Error::InvalidBlockLength));
        assert_eq!(layout(Kind::Q4_0, 17), Err(Error::InvalidBlockLength));
        assert!(decode_block(Kind::Q4_0, &[], &mut []).is_err());
    }

    /// `repack` owns arrays of the layout's size, refuses a non-finite half,
    /// and `into` refuses storage that does not match or might overlap.
    #[test]
    fn repack_owns_its_storage_and_refuses_bad_sizes_and_halves() {
        let src = block(Kind::Q4_0, 0x1234);
        let a = repack(Kind::Q4_0, &src).unwrap();
        assert_eq!(a.shape.elements, 32);
        assert_eq!(a.words.len(), a.shape.words);
        assert_eq!(a.scales.len(), a.shape.groups);
        assert_eq!(a.biases.len(), a.shape.groups);
        // d = 1.0, zero point 8: bias is -8
        assert_eq!(a.scales[0], 1.0);
        assert_eq!(a.biases[0], -8.0);

        let mut words = vec![0u32; a.shape.words];
        let mut scales = vec![0f32; a.shape.groups];
        let mut biases = vec![0f32; a.shape.groups];
        into(Kind::Q4_0, &src, &mut words, &mut scales, &mut biases).unwrap();
        assert_eq!(words, a.words);
        assert_eq!(scales, a.scales);
        assert_eq!(biases, a.biases);
        assert_eq!(
            into(Kind::Q4_0, &src, &mut words[..1], &mut scales, &mut biases),
            Err(Error::InvalidRepackStorage)
        );

        let mut bad = src.clone();
        bad[..2].copy_from_slice(&0x7c00u16.to_le_bytes()); // inf scale
        assert_eq!(repack(Kind::Q4_0, &bad), Err(Error::NonFiniteQuantScale));
        assert_eq!(
            into(Kind::Q4_0, &bad, &mut words, &mut scales, &mut biases),
            Err(Error::NonFiniteQuantScale)
        );
    }

    /// `decode_block` turns packed codes back into the definition's values:
    /// q4_k adds its bias, q5_0 subtracts 16, q6_k subtracts 32; the source
    /// and output sizes must be one block exactly.
    #[test]
    fn decode_block_reconstructs_the_three_supported_kinds() {
        // q5_0: d = 1, element 0's code 5 -> 5 - 16 = -11
        let mut src = vec![0u8; 22];
        src[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        src[6] = 5;
        let mut out = vec![0f32; 32];
        decode_block(Kind::Q5_0, &src, &mut out).unwrap();
        assert_eq!(out[0], -11.0);
        assert_eq!(out[1], -16.0);

        // q6_k: signed scale -1, element 0's code 5 -> -1 * (5 - 32) = 27
        let mut src = vec![0u8; 210];
        src[208..210].copy_from_slice(&0x3c00u16.to_le_bytes());
        src[192] = 0xff;
        src[0] = 5;
        let mut out = vec![0f32; 256];
        decode_block(Kind::Q6K, &src, &mut out).unwrap();
        assert_eq!(out[0], 27.0);

        // q4_k: d = 1, min = 0.5, group 0's scale 3 and minimum 0:
        // element 0's code 1 -> 3 * 1 + 0 = 3
        let mut src = vec![0u8; 144];
        src[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        src[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        src[4] = 3;
        src[16] = 1;
        let mut out = vec![0f32; 256];
        decode_block(Kind::Q4K, &src, &mut out).unwrap();
        assert_eq!(out[0], 3.0);

        assert_eq!(
            decode_block(Kind::Q5_0, &src, &mut out[..32]),
            Err(Error::InvalidBlockLength)
        );
        assert_eq!(
            decode_block(Kind::Q8_0, &src, &mut out),
            Err(Error::UnsupportedRepackType)
        );
    }
}
