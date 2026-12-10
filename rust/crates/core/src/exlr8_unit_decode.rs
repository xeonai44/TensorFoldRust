//! Materialize one verified expert unit in HF orientation using the same
//! ordered FP32 reference transforms.
//!
//! Port of `zig/src/core/exlr8_unit_decode.zig` (35 lines).

use crate::exlr8_codec;
use crate::exlr8_experts::{Half, Proj};
use crate::exlr8_layer::Unit;

/// Why a unit decode is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Exlr8ChecksumMismatch,
    BadExlr8Rows,
    BadExlr8Tile,
    Native,
    Widths,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Exlr8ChecksumMismatch => "Exlr8ChecksumMismatch",
            Error::BadExlr8Rows => "BadExlr8Rows",
            Error::BadExlr8Tile => "BadExlr8Tile",
            Error::Native => "BadExlr8NativeUnit",
            Error::Widths => "UnsupportedExlr8Width",
        })
    }
}

impl std::error::Error for Error {}

/// One verified expert unit in HF orientation (`out` is rows by cols) --
/// the half's tiles decoded at their offsets, then the two ordered Hadamard
/// products with both scale vectors (exlr8_unit_decode.zig:5).
///
/// # Errors
/// A failed checksum, a wrong output length, a bad tile or width.
pub fn decode(unit: &Unit<'_>, out: &mut [f32]) -> Result<(), Error> {
    let h: &Half<'_> = match unit {
        Unit::Native(n) => return n.decode(out).map_err(|_| Error::Native),
        Unit::Trellis(h) => h,
    };
    if !h.verify() {
        return Err(Error::Exlr8ChecksumMismatch);
    }
    let rows = h.rows();
    let cols = h.cols();
    if out.len() != rows.checked_mul(cols).ok_or(Error::BadExlr8Rows)? {
        return Err(Error::BadExlr8Rows);
    }
    let t = h.spec().map_err(|_| Error::Widths)?;
    let mut values = vec![0f32; out.len()];
    for ri in 0..rows / 16 {
        for co in 0..cols / 16 {
            let offset = if h.proj == Proj::Down {
                (co / 8 * 64 + ri * 8 + co % 8) * t.tile_bytes()
            } else {
                (ri * 8 + co) * t.tile_bytes()
            };
            if offset > h.trellis.len() || t.tile_bytes() > h.trellis.len() - offset {
                return Err(Error::BadExlr8Tile);
            }
            t.decode(
                &h.trellis[offset..][..t.tile_bytes()],
                &mut values[ri * 16 * cols + co * 16..],
                cols,
            )
            .map_err(|_| Error::BadExlr8Tile)?;
        }
    }
    let mut su = vec![0f32; rows];
    let mut sv = vec![0f32; cols];
    h.suh(&mut su);
    h.svh(&mut sv);
    let mut block = [0f32; 128 * 128];
    for bi in 0..rows / 128 {
        for bj in 0..cols / 128 {
            let mut tile = [[0f32; 128]; 128];
            for k in 0..128 {
                tile[k].copy_from_slice(&values[(bi * 128 + k) * cols + bj * 128..][..128]);
            }
            exlr8_codec::reconstruct_values_block_f32(
                &tile,
                &su[bi * 128..],
                &sv[bj * 128..],
                &mut block,
            );
            for r in 0..128 {
                for c in 0..128 {
                    out[(bj * 128 + c) * rows + bi * 128 + r] = block[r * 128 + c];
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exlr8_codebooks::Codebook;

    /// A zero half decodes into its orientation, a wrong checksum or length refuses
    /// (exlr8_unit_decode.zig:5).
    #[test]
    fn a_half_decodes_and_its_checksum_is_checked() {
        let dims = 128;
        let halves = 4u8;
        let t = crate::exlr8_codebooks::Trellis {
            halves,
            book: Codebook::Mcg,
        };
        let tiles = (dims / 16) * (dims / 16);
        let trellis = vec![0u8; tiles * t.tile_bytes()];
        let chan = vec![0x3C00u16; 128];
        let block = vec![0x3C00u16; 48];
        let mut hasher = crate::xxhash64::Hasher::init(0);
        hasher.update(&trellis);
        hasher.update(
            &chan
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        hasher.update(
            &block
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let checksum = hasher.final_();
        let h = Half {
            k: 2,
            half_width: halves,
            book: Codebook::Mcg,
            dims,
            codebook_id: None,
            proj: Proj::Gate,
            trellis: &trellis,
            chan: &chan,
            block: &block,
            signs: &vec![1i8; dims],
            checksum,
            base_verified: false,
        };
        let mut out = vec![0f32; dims * dims];
        decode(&Unit::Trellis(h.clone()), &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        // a wrong checksum refuses
        let bad = Half {
            checksum: checksum ^ 1,
            ..h.clone()
        };
        assert_eq!(
            decode(&Unit::Trellis(bad), &mut out),
            Err(Error::Exlr8ChecksumMismatch)
        );
        // a wrong output length refuses
        let h = Half { checksum, ..h.clone() };
        assert_eq!(
            decode(&Unit::Trellis(h), &mut out[..1]),
            Err(Error::BadExlr8Rows)
        );
    }
}
