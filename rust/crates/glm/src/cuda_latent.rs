//! GLM's MLA on the latent cache (DSA layers), BF16 row by row: 512 wide,
//! or 576 with full GLM-5.3's roped key columns.
//!
//! Port of the host planning/tiling half of
//! `zig/src/families/glm/cuda_latent.zig` (179 lines): tiling rules, roped-row
//! validation, latent cache bytes and the attention launch plan. Device
//! launches remain CUDA gaps (ADR-239).

/// `latent.CHUNK`, `KT`, `HB`, `HB_WIDE`, `PROMPT_ROWS`, `PROMPT_RB`.
pub const CHUNK: usize = 512;
pub const KEY_TILE: usize = 32;
pub const HEADS_TILE: usize = 16;
pub const HEADS_TILE_WIDE: usize = 32;
pub const PROMPT_ROWS: usize = 64;
pub const PROMPT_RB: usize = 64;
/// The latent's width, and the roped key columns a full GLM-5.3 row carries
/// past it (`cuda.mla`'s).
pub const LATENT_WIDTH: usize = 512;
pub const ROPE_WIDTH: usize = 64;
pub const ROPED_ROW: usize = LATENT_WIDTH + ROPE_WIDTH;
pub const GLM_NOPE: usize = 192;

/// Why a latent call was refused.
///
/// Upstream: `cuda_latent.zig`'s error set, plus `cuda.mla`'s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatentError {
    LatentShape,
    HeadBlock,
    NoRopedKernels,
    NoRopeFreqs,
    Fp8OnPages,
}

impl std::fmt::Display for LatentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LatentError::LatentShape => "LatentShape",
            LatentError::HeadBlock => "HeadBlock",
            LatentError::NoRopedKernels => "NoRopedKernels",
            LatentError::NoRopeFreqs => "NoRopeFreqs",
            LatentError::Fp8OnPages => "Fp8OnPages",
        })
    }
}

impl std::error::Error for LatentError {}

/// `latent.head_block`: a rank's 32 heads a program in prompt chunks (each
/// key read once), 16 in decode windows.
///
/// Upstream: `cuda_latent.zig:18  pub fn headBlock`.
#[must_use]
pub fn head_block(rows: usize) -> usize {
    if rows >= 64 {
        HEADS_TILE_WIDE
    } else {
        HEADS_TILE
    }
}

/// `headBlock` for rows `row` wide: roped rows keep 16 heads, as
/// `wide_smem<32, 64>()` is past a block's shared memory.
///
/// Upstream: `cuda_latent.zig:28  pub fn headBlockFor`.
#[must_use]
pub fn head_block_for(rows: usize, row: usize) -> usize {
    if row == ROPED_ROW {
        HEADS_TILE
    } else {
        head_block(rows)
    }
}

/// The roped key columns of a q and key row: none at 512 (GLM-5.3-Flash),
/// 64 at 576 (full GLM-5.3).
///
/// Upstream: `cuda_latent.zig:34  fn ropeOf`.
///
/// # Errors
/// [`LatentError::LatentShape`] for any other width.
pub fn rope_of(row: usize) -> Result<usize, LatentError> {
    match row {
        LATENT_WIDTH => Ok(0),
        ROPED_ROW => Ok(ROPE_WIDTH),
        _ => Err(LatentError::LatentShape),
    }
}

/// `latent.chunks_for`: 512-key chunks to cover `length` keys.
///
/// Upstream: `cuda_latent.zig:44  pub fn chunksFor`.
#[must_use]
pub fn chunks_for(length: usize) -> usize {
    length.div_ceil(CHUNK)
}

fn cdiv(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

/// Shared bytes one chunks kernel stages (`cuda_mla.chunksSmem` /
/// `cuda_glue.chunksSmem`).
///
/// Upstream: `cuda_glue.zig:188  chunksSmem` and `cuda/mla.zig:45`.
#[must_use]
pub fn chunks_smem(hb: u32) -> u32 {
    (hb * 512 + 2 * 32 * 512 + hb * 32) * 2 + (hb * 4 + 2 * hb) * 4
}

/// Which absorb path a call takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbsorbPath {
    Row,
    Roped,
}

/// The absorb shape rules: roped calls take 192-wide q over 64 roped
/// columns, plain calls 256-wide q over 512 latent columns.
///
/// Upstream: `cuda_latent.zig:62  pub fn absorbQ` (validation).
///
/// # Errors
/// [`LatentError::LatentShape`] for any other shape.
pub fn absorb_shape(d: usize, rd: usize, lw: usize) -> Result<AbsorbPath, LatentError> {
    if rd != 0 {
        if rd != ROPE_WIDTH || d != GLM_NOPE {
            return Err(LatentError::LatentShape);
        }
        return Ok(AbsorbPath::Roped);
    }
    if d != 256 || lw != LATENT_WIDTH {
        return Err(LatentError::LatentShape);
    }
    Ok(AbsorbPath::Row)
}

/// A latent cache holds BF16 rows, or E4M3 rows followed by one FP32 scale
/// per row.
///
/// Upstream: `cuda_latent.zig:113  pub fn cacheBytes`.
///
/// # Errors
/// [`LatentError::LatentShape`] for an E4M3 cache wider than 512.
pub fn cache_bytes(capacity: usize, lw: usize, kv8: bool) -> Result<usize, LatentError> {
    if kv8 && lw != LATENT_WIDTH {
        return Err(LatentError::LatentShape);
    }
    let row = if kv8 {
        lw.checked_add(4).ok_or(LatentError::LatentShape)?
    } else {
        lw.checked_mul(2).ok_or(LatentError::LatentShape)?
    };
    capacity.checked_mul(row).ok_or(LatentError::LatentShape)
}

/// On pages: the stream's table (i32 page ids) and the step from page to
/// page in bytes and latent rows; 0: in order.
///
/// Upstream: `cuda_latent.zig:118  pub const Table`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Table {
    pub pt: u64,
    pub ps: u64,
    pub page_rows: u64,
}

/// One attention call's grid and shared memory.
///
/// Upstream: `cuda_latent.zig:145  attentionFormat` + `chunks`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionPlan {
    pub grid: [u32; 3],
    pub block: u32,
    pub shared: u32,
    pub merge_grid: [u32; 3],
    pub roped: bool,
}

/// The `latent._dense_chunks` grid sharing rule for plain/roped rows.
///
/// Upstream: `cuda_latent.zig:145  attentionFormat` and `:151  chunks`.
///
/// # Errors
/// [`LatentError::Fp8OnPages`] for an E4M3 cache on pages;
/// [`LatentError::LatentShape`] for an E4M3 roped cache; [`LatentError::HeadBlock`]
/// for a roped call without 16-head blocks or a plain call with a bad head block.
pub fn attention_plan(
    rows: usize,
    heads: usize,
    lw: usize,
    nch: usize,
    scales: bool,
    t: Table,
    hb: usize,
) -> Result<AttentionPlan, LatentError> {
    let rope_cols = rope_of(lw)?;
    if scales && t.pt != 0 {
        return Err(LatentError::Fp8OnPages);
    }
    if rope_cols != 0 {
        if scales {
            return Err(LatentError::LatentShape);
        }
        if hb != HEADS_TILE {
            return Err(LatentError::HeadBlock);
        }
        let shared = chunks_smem(HEADS_TILE as u32);
        return Ok(AttentionPlan {
            grid: [rows as u32, cdiv(heads, hb), nch as u32],
            block: 256,
            shared,
            merge_grid: [rows as u32, heads as u32, 1],
            roped: true,
        });
    }
    let shared = match hb {
        HEADS_TILE => chunks_smem(HEADS_TILE as u32),
        HEADS_TILE_WIDE => chunks_smem(HEADS_TILE_WIDE as u32),
        _ => return Err(LatentError::HeadBlock),
    };
    Ok(AttentionPlan {
        grid: [rows as u32, cdiv(heads, hb), nch as u32],
        block: 256,
        shared,
        merge_grid: [rows as u32, heads as u32, 1],
        roped: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_latent.zig:174  test "latent.py's tiling rules"`.
    #[test]
    fn latent_pys_tiling_rules() {
        assert_eq!(16, head_block(8));
        assert_eq!(32, head_block(64));
        assert_eq!(3, chunks_for(1025));
        assert_eq!(1, chunks_for(512));
    }

    /// Mirrors `cuda_latent_test.zig:204  test "GLM latent: roped rows keep 16 heads a block, as 32 would take 113,408 bytes of smem, past sm_86..121's 99 KiB"`.
    #[test]
    fn glm_latent_roped_rows_keep_16_heads_a_block() {
        assert_eq!(32, head_block_for(64, 512));
        assert_eq!(16, head_block_for(8, 512));
        assert_eq!(16, head_block_for(64, ROPED_ROW));
        let wide32: u32 = (32 * 576 + 2 * 32 * 576 + 32 * 32) * 2 + (32 * 4 + 2 * 32) * 4;
        assert_eq!(113_408, wide32);
        assert!(wide32 > 101_376 && chunks_smem(16) <= 101_376);
    }

    /// Port-added: covers `cacheBytes`, `ropeOf` and the absorb/chunks validation
    /// rules of upstream's device-launch tests.
    #[test]
    fn port_added_latent_cache_bytes_ropes_and_launch_shapes_validate() {
        assert_eq!(Ok(0), rope_of(512));
        assert_eq!(Ok(64), rope_of(576));
        assert_eq!(Err(LatentError::LatentShape), rope_of(544));
        assert_eq!(Ok(512 * 512 * 2), cache_bytes(512, 512, false));
        assert_eq!(Ok(512 * (512 + 4)), cache_bytes(512, 512, true));
        assert_eq!(Err(LatentError::LatentShape), cache_bytes(512, 576, true));
        assert_eq!(Ok(AbsorbPath::Row), absorb_shape(256, 0, 512));
        assert_eq!(Ok(AbsorbPath::Roped), absorb_shape(192, 64, 512));
        assert_eq!(Err(LatentError::LatentShape), absorb_shape(192, 0, 512));
        assert_eq!(Err(LatentError::LatentShape), absorb_shape(256, 64, 512));
        let t = Table { pt: 0x60, ps: 13056 * 512, page_rows: 512 };
        let plan = attention_plan(3, 32, 512, 2, false, t, 16).unwrap();
        assert_eq!([3, 2, 2], plan.grid);
        assert_eq!(chunks_smem(16), plan.shared);
        assert_eq!([3, 32, 1], plan.merge_grid);
        assert!(!plan.roped);
        let plan = attention_plan(3, 22, ROPED_ROW, 2, false, t, 16).unwrap();
        assert_eq!([3, 2, 2], plan.grid);
        assert_eq!(256, plan.block);
        assert!(plan.roped);
        assert_eq!(
            Err(LatentError::HeadBlock),
            attention_plan(64, 22, ROPED_ROW, 1, false, t, 32)
        );
        assert_eq!(
            Err(LatentError::Fp8OnPages),
            attention_plan(3, 22, ROPED_ROW, 1, true, t, 16)
        );
        let unpaged = Table { pt: 0, ..t };
        assert_eq!(
            Err(LatentError::LatentShape),
            attention_plan(3, 22, ROPED_ROW, 1, true, unpaged, 16)
        );
        assert_eq!(
            Err(LatentError::Fp8OnPages),
            attention_plan(3, 22, 512, 1, true, t, 16)
        );
    }
}
