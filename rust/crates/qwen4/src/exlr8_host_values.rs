//! Materialize exactly the tables both served adapters upload, retaining the
//! core's ordered FP32 reconstruction.
//!
//! Port of `zig/src/families/qwen_shared/exlr8_host_values.zig` (30 lines).
//! The comptime module bundle `ex` becomes the concrete EXL8 types the port
//! has: `exlr8_pack`, `exlr8_codebooks` and `exlr8_codec`.

use tensorfold_core::exlr8_codebooks::{self, Codebook, Trellis};
use tensorfold_core::exlr8_codec;
use tensorfold_core::exlr8_job::NONE;
use tensorfold_core::exlr8_pack::{Pack, Trellis as PackTrellis};
use tensorfold_core::tfq4_format::half_to_f32;

/// Why a table refused.
///
/// Upstream: `exlr8_host_values.zig:3  materialize`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    QwenExlr8Shape,
    QwenExlr8Book,
    Width(exlr8_codebooks::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::QwenExlr8Shape => f.write_str("QwenExlr8Shape"),
            Error::QwenExlr8Book => f.write_str("QwenExlr8Book"),
            Error::Width(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<exlr8_codebooks::Error> for Error {
    fn from(e: exlr8_codebooks::Error) -> Error {
        Error::Width(e)
    }
}

/// Writes a 16x16 tile's codebook values into the block at `(row, col)`.
///
/// Upstream: `exlr8_codebooks.zig:117  Trellis.decode` (its stride is the
/// block's 128 here, and the tile length is the slice's bound).
fn decode_tile(t: &Trellis, tile: &[u8], values: &mut [[f32; 128]; 128], row: usize, col: usize) {
    for p in 0..256 {
        let at = exlr8_codec::placement(p);
        let state = exlr8_codec::tile_state(t.halves, tile, p);
        values[row + at[0] as usize][col + at[1] as usize] =
            t.book.value(u32::from(state), p & 1 != 0);
    }
}

/// Fills `out` with the projection's values.
///
/// Upstream: `exlr8_host_values.zig:3  pub fn materialize`.
///
/// # Errors
/// The output shape is not the trellis's, a job's width is not its codec's
/// tag, or the width is impossible.
pub fn materialize(p: &Pack, t: PackTrellis, book: Codebook, out: &mut [f32]) -> Result<(), Error> {
    if out.len() != t.r#in as usize * t.out as usize {
        return Err(Error::QwenExlr8Shape);
    }
    for j in &p.jobs[t.jobs.lo as usize..t.jobs.hi as usize] {
        let width = (j.k & 255) as u8;
        let codec = Trellis::init(width, book)?;
        if j.k != codec.gpu_tag() {
            return Err(Error::QwenExlr8Book);
        }
        for bi in 0..j.blocks as usize {
            let mut values = [[0f32; 128]; 128];
            let at = p.bases[j.base as usize + bi] as usize;
            for r in 0..8 {
                for c in 0..8 {
                    let bytes =
                        &p.bytes[at + (r * 8 + c) * codec.tile_bytes()..][..codec.tile_bytes()];
                    decode_tile(&codec, bytes, &mut values, r * 16, c * 16);
                }
            }
            let mut su = [0f32; 128];
            let mut sv = [0f32; 128];
            for i in 0..128 {
                su[i] = if t.scale != NONE {
                    half_to_f32(p.halves[t.scale as usize + bi * 128 + i])
                } else {
                    f32::from(p.signs[t.sign as usize + bi * 128 + i])
                        * half_to_f32(p.halves[j.in_scale as usize + bi])
                };
                sv[i] = half_to_f32(p.halves[j.out_scale as usize + i]);
            }
            let mut block = [0f32; 128 * 128];
            exlr8_codec::reconstruct_values_block_f32(&values, &su, &sv, &mut block);
            for i in 0..128 {
                for o in 0..128 {
                    out[(j.y_col as usize + o) * t.r#in as usize + bi * 128 + i] =
                        block[i * 128 + o];
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the shape refusal (the value path
    /// needs a packed trellis no fixture builds yet).
    #[test]
    fn the_output_must_match_the_trellis_shape() {
        let p = Pack::default();
        let t = PackTrellis {
            r#in: 4,
            out: 8,
            ..PackTrellis::default()
        };
        let mut out = [0f32; 32];
        assert_eq!(materialize(&p, t, Codebook::Mcg, &mut out), Ok(()));
        assert_eq!(
            materialize(&p, t, Codebook::Mcg, &mut out[..31]),
            Err(Error::QwenExlr8Shape)
        );
    }
}
