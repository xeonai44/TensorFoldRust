//! Host arithmetic for GLM-5.3's packed EXLR8 weight projections: the
//! combined projection column layout, the per-Mac half cap and the tile-run
//! offset tables.
//!
//! Port of the pure host constants and offset-table builders of
//! `zig/src/families/glm_dsa/weights.zig` (`proj_width`/`kv_col`/`wk_col`/
//! `wp_col`, `max_halves`, `runs`, and `loadMoe`'s down bases). The safetensors
//! loading, Metal pack upload and kernel bindings stay device gaps.

use tensorfold_core::exlr8_codec;
use tensorfold_core::exlr8_pack::{Half, Pack};

use crate::gpu_host::LayoutError;

/// x's projections in one dispatch: q_a `[0, 2048)`, kv_a `[2048, 2624)`,
/// then the indexer's key and head weights.
///
/// Upstream: `weights.zig:11  pub const proj_width`.
pub const PROJ_WIDTH: usize = 2784;
/// Upstream: `weights.zig:12  pub const kv_col`.
pub const KV_COL: u32 = 2048;
/// Upstream: `weights.zig:13  pub const wk_col`.
pub const WK_COL: u32 = 2624;
/// Upstream: `weights.zig:14  pub const wp_col`.
pub const WP_COL: u32 = 2752;

/// The most 128-channel halves one Mac holds of an expert (all 16 on one Mac).
///
/// Upstream: `weights.zig:31-32  pub const max_halves = 16`.
pub const MAX_HALVES: usize = 16;

/// The number of down output blocks whose bases `loadMoe` appends.
///
/// Upstream: `weights.zig:175  for (0..48)`.
pub const DOWN_BLOCKS: u64 = 48;

fn tile_bytes_u64(k: u32) -> Result<u64, LayoutError> {
    let bytes = exlr8_codec::tile_bytes(k);
    u64::try_from(bytes).map_err(|_| LayoutError::Overflow)
}

/// `n` tile runs of a half, `step` runs apart (64 tiles a run): their
/// offsets appended to the pack's bases, returning the first index.
///
/// Upstream: `weights.zig:181-184  fn runs`.
///
/// # Errors
/// [`LayoutError::Overflow`] when the starting base index does not fit `u32`
/// or an offset overflows `u64`. The bases are left untouched on error.
pub fn runs(p: &mut Pack, h: &Half, n: usize, step: usize) -> Result<u32, LayoutError> {
    let at = u32::try_from(p.bases.len()).map_err(|_| LayoutError::Overflow)?;
    let tile = tile_bytes_u64(h.k)?;
    let step_u64 = u64::try_from(step).map_err(|_| LayoutError::Overflow)?;
    let stride = step_u64
        .checked_mul(64)
        .and_then(|v| v.checked_mul(tile))
        .ok_or(LayoutError::Overflow)?;
    let mut offsets = Vec::with_capacity(n);
    for b in 0..n {
        let b_u64 = u64::try_from(b).map_err(|_| LayoutError::Overflow)?;
        let off = b_u64
            .checked_mul(stride)
            .and_then(|v| h.at.checked_add(v))
            .ok_or(LayoutError::Overflow)?;
        offsets.push(off);
    }
    p.bases.extend(offsets);
    Ok(at)
}

/// The down output blocks' bases: `48` blocks, each local half's `at` plus
/// `ob * 64 * tileBytes(k)`, appended in block-major order. Returns the first
/// index (`e.down_base`).
///
/// Upstream: `weights.zig:174-175  e.down_base = ...; for (0..48) ...`.
///
/// # Errors
/// [`LayoutError::Overflow`] when the starting base index does not fit `u32`
/// or an offset overflows `u64`. The bases are left untouched on error.
pub fn down_bases(p: &mut Pack, down: &[Half]) -> Result<u32, LayoutError> {
    let at = u32::try_from(p.bases.len()).map_err(|_| LayoutError::Overflow)?;
    let mut offsets = Vec::with_capacity(
        down.len()
            .checked_mul(DOWN_BLOCKS as usize)
            .ok_or(LayoutError::Overflow)?,
    );
    for ob in 0..DOWN_BLOCKS {
        let ob64 = ob.checked_mul(64).ok_or(LayoutError::Overflow)?;
        for d in down {
            let stride = ob64
                .checked_mul(tile_bytes_u64(d.k)?)
                .ok_or(LayoutError::Overflow)?;
            let off = d.at.checked_add(stride).ok_or(LayoutError::Overflow)?;
            offsets.push(off);
        }
    }
    p.bases.extend(offsets);
    Ok(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: projection columns partition `proj_width`, the half cap is
    /// 16, `runs` appends `n` offsets `step * 64 * tileBytes(k)` apart after
    /// any existing bases, and both release and trellis tile widths are used.
    #[test]
    fn port_added_projection_layout_and_runs_match_upstream() {
        assert_eq!(PROJ_WIDTH, 2784);
        assert_eq!(KV_COL, 2048);
        assert_eq!(WK_COL, 2624);
        assert_eq!(WP_COL, 2752);
        assert_eq!((WK_COL - KV_COL) as usize, 576);
        assert_eq!((WP_COL - WK_COL) as usize, 128);
        assert_eq!((PROJ_WIDTH as u32 - WP_COL) as usize, 32);
        assert_eq!(MAX_HALVES, 16);

        let mut p = Pack::default();
        p.bases.push(123);
        let half = Half {
            at: 4096,
            k: 2,
            chan: 0,
            block: 0,
        };
        // tileBytes(2) = 32 * 2 = 64; step 1 -> 64 * 64 = 4096 apart.
        let at = runs(&mut p, &half, 48, 1).unwrap();
        assert_eq!(at, 1);
        assert_eq!(p.bases.len(), 49);
        assert_eq!(p.bases[0], 123);
        assert_eq!(p.bases[1], 4096);
        assert_eq!(p.bases[2], 8192);
        assert_eq!(p.bases[48], 4096 + 47 * 4096);

        // Trellis width (k bit 16 set, 3 bits): tileBytes = 16 * 3 = 48;
        // step 2 -> 2 * 64 * 48 = 6144 apart.
        let trellis = Half {
            at: 100,
            k: 65536 | 3,
            chan: 0,
            block: 0,
        };
        let at = runs(&mut p, &trellis, 3, 2).unwrap();
        assert_eq!(at, 49);
        assert_eq!(&p.bases[49..], &[100, 6244, 12388]);
    }

    /// Port-added: down bases are block-major (48 blocks, each half's offset),
    /// and overflowing offsets or base indices refuse without mutating bases.
    #[test]
    fn port_added_down_bases_order_and_overflow_refusals() {
        let mut p = Pack::default();
        p.bases.push(7);
        let down = [
            Half {
                at: 1000,
                k: 1,
                chan: 0,
                block: 0,
            },
            Half {
                at: 2000,
                k: 2,
                chan: 0,
                block: 0,
            },
        ];
        let at = down_bases(&mut p, &down).unwrap();
        assert_eq!(at, 1);
        assert_eq!(p.bases.len(), 1 + 2 * 48);
        // tileBytes(1)=32, tileBytes(2)=64.
        // Block 0: 1000 + 0, 2000 + 0; block 1: 1000 + 64*32, 2000 + 64*64.
        assert_eq!(p.bases[0], 7);
        assert_eq!(p.bases[1], 1000);
        assert_eq!(p.bases[2], 2000);
        assert_eq!(p.bases[3], 1000 + 64 * 32);
        assert_eq!(p.bases[4], 2000 + 64 * 64);
        assert_eq!(p.bases[1 + 94], 1000 + 47 * 2048);
        assert_eq!(p.bases[1 + 95], 2000 + 47 * 4096);

        let before = p.bases.clone();
        let overflow = Half {
            at: u64::MAX,
            k: 2,
            chan: 0,
            block: 0,
        };
        assert_eq!(runs(&mut p, &overflow, 2, 1), Err(LayoutError::Overflow));
        assert_eq!(p.bases, before);
        assert_eq!(
            down_bases(
                &mut p,
                &[Half {
                    at: u64::MAX - 10,
                    k: 2,
                    ..Half::default()
                }]
            ),
            Err(LayoutError::Overflow)
        );
        assert_eq!(p.bases, before);
    }
}
