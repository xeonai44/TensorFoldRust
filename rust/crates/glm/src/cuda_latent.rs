//! GLM's MLA on the latent cache (DSA layers), BF16 row by row: 512 wide,
//! or 576 with full GLM-5.3's roped key columns.
//!
//! Port of the host planning/tiling half of
//! `zig/src/families/glm/cuda_latent.zig` (179 lines): tiling rules, roped-row
//! validation, latent cache bytes and the attention launch plan. Device
//! launches remain CUDA gaps (ADR-239).

use crate::cuda_capture::{Args, Function, Seen};
use crate::cuda_glue::{self, Set};

pub use crate::cuda_mla::RopeRows;
pub use crate::cuda_mla::Partials;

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
    Overflow,
}

impl std::fmt::Display for LatentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LatentError::LatentShape => "LatentShape",
            LatentError::HeadBlock => "HeadBlock",
            LatentError::NoRopedKernels => "NoRopedKernels",
            LatentError::NoRopeFreqs => "NoRopeFreqs",
            LatentError::Fp8OnPages => "Fp8OnPages",
            LatentError::Overflow => "Overflow",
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
        lw.checked_add(4).ok_or(LatentError::Overflow)?
    } else {
        lw.checked_mul(2).ok_or(LatentError::Overflow)?
    };
    capacity.checked_mul(row).ok_or(LatentError::Overflow)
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

fn cdiv_usize(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

/// The absorb and expand launches: rows in one block in decode windows,
/// `PROMPT_RB` a block in prompt chunks.
///
/// Upstream: `cuda_latent.zig:70  fn rowBlocks`.
#[allow(clippy::too_many_arguments)]
fn row_blocks(
    set: &Set<'_>,
    f: Function,
    input: u64,
    w: u64,
    out: u64,
    rows: usize,
    heads: usize,
    cols: usize,
    extra: &[u64],
) {
    let rb = if rows >= PROMPT_ROWS { PROMPT_RB } else { rows };
    let mut a = Args::new();
    a.add64(input)
        .add64(w)
        .add64(out)
        .add_i64(rows as i64)
        .add_i64(heads as i64)
        .add_i64(rb as i64);
    for v in extra {
        a.add64(*v);
    }
    set.launch(
        f,
        [heads as u32, cols as u32, cdiv_usize(rows, rb)],
        128,
        0,
        &a,
    );
}

/// `latent.absorb_q` (BF16 kv_b): out [rows][heads][lw + rd] = q [rows][heads][d + rd] . wk, fp32; rd roped columns.
///
/// Upstream: `cuda_latent.zig:55  pub fn absorbQ`.
///
/// # Errors
/// [`LatentError::LatentShape`] / [`LatentError::NoRopedKernels`].
#[allow(clippy::too_many_arguments)]
pub fn absorb_q(
    set: &Set<'_>,
    q: u64,
    wk: u64,
    out: u64,
    rows: usize,
    heads: usize,
    d: usize,
    rd: usize,
    lw: usize,
) -> Result<(), LatentError> {
    if rd != 0 {
        if rd != ROPE_WIDTH || d != GLM_NOPE {
            return Err(LatentError::LatentShape);
        }
        let mla = set.mla.ok_or(LatentError::NoRopedKernels)?;
        return mla.absorb_q(
            &set.rec,
            q,
            d + rd,
            wk,
            out,
            lw + rd,
            rows,
            heads,
            d,
            lw,
        );
    }
    if d != 256 || lw != 512 {
        return Err(LatentError::LatentShape);
    }
    row_blocks(
        set,
        set.glue.absorb_q,
        q,
        wk,
        out,
        rows,
        heads,
        lw / 32,
        &[],
    );
    Ok(())
}

/// The GPT-J pairs of `heads` heads a row at device i32 pos + r, fp32
/// frequencies `inv` [32] (no YaRN factor).
///
/// Upstream: `cuda_latent.zig:68  pub fn rope`.
///
/// # Errors
/// [`LatentError::NoRopeFreqs`] / [`LatentError::NoRopedKernels`].
#[allow(clippy::too_many_arguments)]
pub fn rope(
    set: &Set<'_>,
    v: RopeRows,
    rows: usize,
    heads: usize,
    pos: u64,
    inv: u64,
) -> Result<(), LatentError> {
    if inv == 0 {
        return Err(LatentError::NoRopeFreqs);
    }
    let mla = set.mla.ok_or(LatentError::NoRopedKernels)?;
    mla.rope(&set.rec, v, rows, heads, pos, inv, 1.0)
}

/// `latent.expand_v` (BF16 kv_b): out [rows][heads][dv] bf16 = o_lat [rows][heads][lw] . wv.
///
/// Upstream: `cuda_latent.zig:89  pub fn expandV`.
///
/// # Errors
/// [`LatentError::LatentShape`] for another width.
#[allow(clippy::too_many_arguments)]
pub fn expand_v(
    set: &Set<'_>,
    ol: u64,
    wv: u64,
    out: u64,
    rows: usize,
    heads: usize,
    dv: usize,
    lw: usize,
) -> Result<(), LatentError> {
    if dv != 256 || lw != 512 {
        return Err(LatentError::LatentShape);
    }
    row_blocks(
        set,
        set.glue.expand_v,
        ol,
        wv,
        out,
        rows,
        heads,
        dv / 16,
        &[],
    );
    Ok(())
}

/// BF16 rows through `t`, or E4M3 rows and their scales (scales nonzero),
/// which take no pages.
///
/// Upstream: `cuda_latent.zig:124  pub fn latentWriteFormat`.
///
/// # Errors
/// [`LatentError::LatentShape`] / [`LatentError::Fp8OnPages`].
#[allow(clippy::too_many_arguments)]
pub fn latent_write_format(
    set: &Set<'_>,
    lat: u64,
    lat_stride: usize,
    cache: u64,
    scales: u64,
    t: Table,
    pos: u64,
    rows: usize,
    lw: usize,
) -> Result<(), LatentError> {
    if scales == 0 {
        return latent_write(set, lat, lat_stride, cache, t, pos, rows, lw);
    }
    if lw != 512 {
        return Err(LatentError::LatentShape);
    }
    if t.pt != 0 {
        return Err(LatentError::Fp8OnPages);
    }
    let mut a = Args::new();
    a.add64(lat)
        .add_i64(lat_stride as i64)
        .add64(cache)
        .add64(scales)
        .add64(pos);
    set.launch(
        set.glue.lat_write_fp8,
        [rows as u32, 1, 1],
        512,
        0,
        &a,
    );
    Ok(())
}

/// `latent.latent_write`: rows of `lat` (stride `lat_stride`) into slots
/// pos .. pos + rows - 1 (pos an i32 on device).
///
/// Upstream: `cuda_latent.zig:134  pub fn latentWrite`.
///
/// # Errors
/// None for the host slice.
#[allow(clippy::too_many_arguments)]
pub fn latent_write(
    set: &Set<'_>,
    lat: u64,
    lat_stride: usize,
    cache: u64,
    t: Table,
    pos: u64,
    rows: usize,
    lw: usize,
) -> Result<(), LatentError> {
    let mut a = Args::new();
    a.add64(lat)
        .add_i64(lat_stride as i64)
        .add64(cache)
        .add64(pos)
        .add_i64(lw as i64)
        .add64(t.pt)
        .add_i64(t.ps as i64);
    set.launch(
        set.glue.lat_write,
        [rows as u32, 1, 1],
        128,
        0,
        &a,
    );
    Ok(())
}

/// `latent.attention`: causal qa over the cache in `nch` 512-key chunks into
/// out bf16; `dummy`: the merge's count i32.
///
/// Upstream: `cuda_latent.zig:154  pub fn attention`.
///
/// # Errors
/// The chunks/merge shape refusals.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    set: &Set<'_>,
    qa: u64,
    cache: u64,
    t: Table,
    pos: u64,
    p: Partials,
    out: u64,
    dummy: u64,
    rows: usize,
    heads: usize,
    lw: usize,
    nch: usize,
    scale: f32,
    hb: usize,
) -> Result<(), LatentError> {
    attention_format(
        set, qa, cache, 0, t, pos, p, out, dummy, rows, heads, lw, nch, scale, hb,
    )
}

/// Upstream: `cuda_latent.zig:158  pub fn attentionFormat`.
///
/// # Errors
/// The chunks/merge shape refusals.
#[allow(clippy::too_many_arguments)]
pub fn attention_format(
    set: &Set<'_>,
    qa: u64,
    cache: u64,
    scales: u64,
    t: Table,
    pos: u64,
    p: Partials,
    out: u64,
    dummy: u64,
    rows: usize,
    heads: usize,
    lw: usize,
    nch: usize,
    scale: f32,
    hb: usize,
) -> Result<(), LatentError> {
    chunks(
        set, qa, cache, scales, t, pos, 0, 0, p, rows, heads, lw, nch, 0, scale, hb, false,
    )?;
    merge(set, p, out, dummy, rows, heads, lw, nch, false)
}

/// `latent._dense_chunks` (keys through pos + r) and `_sparse_chunks`
/// (row r's `counts` of `tokens`); `lw` 512 or 576.
///
/// Upstream: `cuda_latent.zig:164  fn chunks`.
///
/// # Errors
/// [`LatentError`]'s shape/roped refusals.
#[allow(clippy::too_many_arguments)]
fn chunks(
    set: &Set<'_>,
    qa: u64,
    cache: u64,
    scales: u64,
    t: Table,
    pos: u64,
    tokens: u64,
    counts: u64,
    p: Partials,
    rows: usize,
    heads: usize,
    lw: usize,
    nch: usize,
    w: usize,
    scale: f32,
    hb: usize,
    sparse: bool,
) -> Result<(), LatentError> {
    let rope_cols = rope_of(lw)?;
    if scales != 0 && t.pt != 0 {
        return Err(LatentError::Fp8OnPages);
    }
    if rope_cols != 0 {
        if scales != 0 {
            return Err(LatentError::LatentShape); // the E4M3 cache holds the latent alone
        }
        if hb != HEADS_TILE {
            return Err(LatentError::HeadBlock);
        }
        let mla = set.mla.ok_or(LatentError::NoRopedKernels)?;
        let on = crate::cuda_mla::On {
            pt: t.pt,
            ps: t.ps as usize,
            tokens,
            counts,
            w,
            sparse,
        };
        return mla.chunks_on(
            &set.rec,
            qa,
            cache,
            pos,
            on,
            p,
            rows,
            heads,
            nch,
            scale,
        );
    }
    let f = match hb {
        HEADS_TILE => {
            if scales == 0 {
                set.glue.chunks_16
            } else {
                set.glue.chunks_16_fp8
            }
        }
        HEADS_TILE_WIDE => {
            if scales == 0 {
                set.glue.chunks_32
            } else {
                set.glue.chunks_32_fp8
            }
        }
        _ => return Err(LatentError::HeadBlock),
    };
    let mut a = Args::new();
    a.add64(qa).add64(cache);
    if scales != 0 {
        a.add64(scales);
    }
    a.add64(pos)
        .add64(tokens)
        .add64(counts)
        .add64(p.po)
        .add64(p.pm)
        .add64(p.pl)
        .add_i64(rows as i64)
        .add_i64(heads as i64)
        .add_i64(w as i64)
        .add_f32(scale)
        .add_i32(i32::from(sparse));
    if scales == 0 {
        a.add64(t.pt).add_i64(t.ps as i64);
    }
    let shared = if hb == HEADS_TILE_WIDE {
        cuda_glue::chunks_smem(HEADS_TILE_WIDE as u32)
    } else {
        cuda_glue::chunks_smem(HEADS_TILE as u32)
    };
    set.launch(
        f,
        [rows as u32, cdiv_usize(heads, hb), nch as u32],
        256,
        shared,
        &a,
    );
    Ok(())
}

/// `latent.sparse_attention`: rows with counts > 0 over their selected tokens
/// (i32 [rows][w]); others left alone.
///
/// Upstream: `cuda_latent.zig:197  pub fn sparseAttention`.
///
/// # Errors
/// The chunks/merge shape refusals.
#[allow(clippy::too_many_arguments)]
pub fn sparse_attention(
    set: &Set<'_>,
    qa: u64,
    cache: u64,
    t: Table,
    tokens: u64,
    counts: u64,
    w: usize,
    p: Partials,
    out: u64,
    rows: usize,
    heads: usize,
    lw: usize,
    scale: f32,
) -> Result<(), LatentError> {
    sparse_attention_format(
        set, qa, cache, 0, t, tokens, counts, w, p, out, rows, heads, lw, scale,
    )
}

/// Upstream: `cuda_latent.zig:201  pub fn sparseAttentionFormat`.
///
/// # Errors
/// The chunks/merge shape refusals.
#[allow(clippy::too_many_arguments)]
pub fn sparse_attention_format(
    set: &Set<'_>,
    qa: u64,
    cache: u64,
    scales: u64,
    t: Table,
    tokens: u64,
    counts: u64,
    w: usize,
    p: Partials,
    out: u64,
    rows: usize,
    heads: usize,
    lw: usize,
    scale: f32,
) -> Result<(), LatentError> {
    let nch = chunks_for(w);
    chunks(
        set,
        qa,
        cache,
        scales,
        t,
        0,
        tokens,
        counts,
        p,
        rows,
        heads,
        lw,
        nch,
        w,
        scale,
        head_block_for(rows, lw),
        true,
    )?;
    merge(set, p, out, counts, rows, heads, lw, nch, true)
}

/// The partials and out hold the latent alone (the roped columns score, the
/// values are the latent's).
///
/// Upstream: `cuda_latent.zig:207  fn merge`.
///
/// # Errors
/// [`LatentError::LatentShape`] for a bad `lw`.
#[allow(clippy::too_many_arguments)]
fn merge(
    set: &Set<'_>,
    p: Partials,
    out: u64,
    counts: u64,
    rows: usize,
    heads: usize,
    lw: usize,
    nch: usize,
    sparse: bool,
) -> Result<(), LatentError> {
    let _ = rope_of(lw)?;
    let mut a = Args::new();
    a.add64(p.po)
        .add64(p.pm)
        .add64(p.pl)
        .add64(out)
        .add64(counts)
        .add_i64(rows as i64)
        .add_i64(heads as i64)
        .add_i32(nch as i32)
        .add_i32(i32::from(sparse));
    let seen: Seen = set.launch(
        set.glue.merge,
        [rows as u32, heads as u32, 1],
        128,
        0,
        &a,
    );
    let mut rec = set.rec.borrow_mut();
    if rec.simulate_merges {
        rec.merge_writes(&seen);
    }
    Ok(())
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
    use crate::cuda_capture::{shared_recorder, MergeSim, Ops, Seen, SharedRecorder};
    use crate::cuda_dsa_block::{self as dsa, Caches, DsaError, Kernels as DsaKernels, Layer, Scratch};
    use crate::cuda_glue::{self, Kernels as GlueKernels};
    use crate::cuda_mla::{self, Mla, Partials as MlaPartials};
    use crate::cuda_proj::{bf16_ptr, Proj};
    use crate::cuda_snapshot_layout::Shape as CacheShape;
    use crate::cuda_sparse::Geometry as SparseGeometry;
    use crate::{config, cuda_mm};

    const FLASH_PS: u64 = 13_056 * 512;
    const FULL_PS: u64 = 79 * 1408 * 512 + 4096;

    struct Fake {
        rec: SharedRecorder,
        ks: GlueKernels,
        m: Mla,
    }

    impl Fake {
        fn new() -> Fake {
            Fake {
                rec: shared_recorder(),
                ks: GlueKernels::fake(),
                m: Mla::fake(),
            }
        }
        fn reset(&self) {
            self.rec.borrow_mut().reset();
        }
        fn set(&self, full: bool) -> Set<'_> {
            let mut set = Set::new(&self.ks, self.rec.clone());
            if full {
                set = set.with_mla(&self.m);
            }
            set
        }
        fn seen(&self) -> Vec<Seen> {
            self.rec.borrow().seen.clone()
        }
    }

    fn args16(vals: &[u64]) -> [u64; 16] {
        let mut a = [0u64; 16];
        a[..vals.len()].copy_from_slice(vals);
        a
    }

    fn layer(full: bool) -> Layer {
        Layer {
            proj: Proj::Bf16(0),
            q_norm: 0,
            kv_norm: 0,
            q_b: Proj::Bf16(0),
            wk: 0x11_0000,
            wv: 0x12_0000,
            o: Proj::Bf16(0),
            index: dsa::Index {
                kw: Proj::Bf16(0),
                gate: 0,
                ln_w: 0,
                ln_b: 0,
                ape: 0,
                qb: Proj::Bf16(0),
                heads: 32,
                d: 128,
                geom: if full {
                    SparseGeometry {
                        pool: 1,
                        topk: 2048,
                        ..SparseGeometry::default()
                    }
                } else {
                    SparseGeometry::default()
                },
                own: true,
                apart: false,
            },
            heads: if full { 22 } else { 32 },
            qk: if full { 192 } else { 256 },
            dv: 256,
            lw: 512,
            q_lora: if full { 2048 } else { 1536 },
            dims: 6144,
            eps: 1e-5,
            dense_limit: 1 << 20,
            rope: if full { 64 } else { 0 },
            rope_inv: if full { 0x13_0000 } else { 0 },
        }
    }

    fn scratch() -> Scratch {
        Scratch {
            dp: 0x100_0000,
            lat: 0x200_0000,
            q: 0x300_0000,
            qa: 0x400_0000,
            ol: 0x500_0000,
            tokens: 0x600_0000,
            counts: 0x610_0000,
            partials: MlaPartials {
                po: 0x700_0000,
                pm: 0x710_0000,
                pl: 0x720_0000,
            },
            dummy: 0x730_0000,
            ..Scratch::default()
        }
    }

    fn expect_no_query_reads(f: &Fake, s: &Scratch) {
        for seen in &f.rec.borrow().seen {
            for &arg in &seen.args {
                assert!(
                    arg != s.qr && arg != s.q && arg != s.qa && arg != s.qi,
                    "poisoned query read in launch {}",
                    seen.id
                );
            }
        }
    }

    /// Mirrors `cuda_latent_test.zig:144  test "GLM latent: GLM-5.3-Flash's absorb, chunks and merge keep their kernels, grids, smem and arguments"`.
    #[test]
    fn glm_latent_glm53_flashs_absorb_chunks_and_merge_keep_their_kernels_grids_smem_and_arguments() {
        let f = Fake::new();
        let set = f.set(false);
        let p = Partials {
            po: 0x1000,
            pm: 0x2000,
            pl: 0x3000,
        };
        absorb_q(&set, 0x10, 0x20, 0x30, 100, 32, 256, 0, 512).unwrap();
        assert_eq!(
            Seen {
                id: cuda_glue::field_id("absorb_q"),
                grid: [32, 16, 2],
                block: 128,
                shared: 0,
                args: args16(&[0x10, 0x20, 0x30, 100, 32, 64]),
            },
            f.seen()[0]
        );
        assert_eq!(
            Err(LatentError::LatentShape),
            absorb_q(&set, 0x10, 0x20, 0x30, 3, 32, 192, 0, 512)
        );
        for (hb, id, smem) in [
            (
                16usize,
                cuda_glue::field_id("chunks_16"),
                cuda_glue::chunks_smem(16),
            ),
            (
                32,
                cuda_glue::field_id("chunks_32"),
                cuda_glue::chunks_smem(32),
            ),
        ] {
            f.reset();
            attention_format(
                &set,
                0x40,
                0x50,
                0,
                Table {
                    pt: 0x60,
                    ps: FLASH_PS,
                    page_rows: 0,
                },
                0x70,
                p,
                0x80,
                0x90,
                3,
                32,
                512,
                2,
                0.0625,
                hb,
            )
            .unwrap();
            let seen = f.seen();
            assert_eq!(2, seen.len());
            let c = seen[0];
            assert_eq!(id, c.id);
            assert_eq!([3, (32 / hb) as u32, 2], c.grid);
            assert_eq!(smem, c.shared);
            assert_eq!(
                &[
                    0x40u64,
                    0x50,
                    0x70,
                    0,
                    0,
                    0x1000,
                    0x2000,
                    0x3000,
                    3,
                    32,
                    0,
                    u64::from(0.0625f32.to_bits()),
                    0,
                    0x60,
                    FLASH_PS,
                ],
                &c.args[0..15]
            );
            assert_eq!(
                Seen {
                    id: cuda_glue::field_id("merge"),
                    grid: [3, 32, 1],
                    block: 128,
                    shared: 0,
                    args: args16(&[0x1000, 0x2000, 0x3000, 0x80, 0x90, 3, 32, 2, 0]),
                },
                seen[1]
            );
        }
        f.reset();
        sparse_attention(
            &set,
            0x40,
            0x50,
            Table::default(),
            0xa0,
            0xb0,
            2051,
            p,
            0x80,
            64,
            32,
            512,
            0.0625,
        )
        .unwrap();
        let seen = f.seen();
        assert_eq!(cuda_glue::field_id("chunks_32"), seen[0].id);
        assert_eq!([64, 1, 5], seen[0].grid);
        assert_eq!(1, seen[0].args[12]);
    }

    /// Mirrors `cuda_latent_test.zig:169  test "GLM latent: full GLM-5.3's 576-wide rows take cuda.mla's absorb_q_192 and 16-head roped tiles, the same merge"`.
    #[test]
    fn glm_latent_full_glm53s_576_wide_rows_take_mlas_absorb_q_192_and_16_head_roped_tiles() {
        let f = Fake::new();
        let set = f.set(true);
        let p = Partials {
            po: 0x1000,
            pm: 0x2000,
            pl: 0x3000,
        };
        absorb_q(&set, 0x10, 0x20, 0x30, 3, 22, 192, 64, 512).unwrap();
        assert_eq!(
            Seen {
                id: 205,
                grid: [22, 16, 1],
                block: 128,
                shared: 0,
                args: args16(&[0x10, 0x20, 0x30, 3, 22, 3, 256, 576]),
            },
            f.seen()[0]
        );
        assert_eq!(1, f.seen().len());
        f.reset();
        attention_format(
            &set,
            0x40,
            0x50,
            0,
            Table {
                pt: 0x60,
                ps: FULL_PS,
                page_rows: 0,
            },
            0x70,
            p,
            0x80,
            0x90,
            3,
            22,
            ROPED_ROW,
            2,
            0.0625,
            16,
        )
        .unwrap();
        let seen = f.seen();
        assert_eq!(2, seen.len());
        let c = seen[0];
        assert_eq!(201, c.id);
        assert_eq!([3, 2, 2], c.grid);
        assert_eq!(256, c.block);
        assert_eq!(cuda_mla::chunks_smem(16), c.shared);
        assert_eq!(
            &[
                0x40u64,
                0x50,
                0x70,
                0,
                0,
                0x1000,
                0x2000,
                0x3000,
                3,
                22,
                0,
                u64::from(0.0625f32.to_bits()),
                0,
                0x60,
                FULL_PS,
            ],
            &c.args[0..15]
        );
        assert_eq!(
            Seen {
                id: cuda_glue::field_id("merge"),
                grid: [3, 22, 1],
                block: 128,
                shared: 0,
                args: args16(&[0x1000, 0x2000, 0x3000, 0x80, 0x90, 3, 22, 2, 0]),
            },
            seen[1]
        );
        f.reset();
        sparse_attention(
            &set,
            0x40,
            0x50,
            Table {
                pt: 0x60,
                ps: FULL_PS,
                page_rows: FULL_PS / 1152,
            },
            0xa0,
            0xb0,
            2048,
            p,
            0x80,
            64,
            22,
            ROPED_ROW,
            0.0625,
        )
        .unwrap();
        let seen = f.seen();
        let s = seen[0];
        assert_eq!(201, s.id);
        assert_eq!([64, 2, 4], s.grid);
        assert_eq!(
            &[
                0u64,
                0xa0,
                0xb0,
                0x1000,
                0x2000,
                0x3000,
                64,
                22,
                2048,
                u64::from(0.0625f32.to_bits()),
                1,
                0x60,
                FULL_PS,
            ],
            &s.args[2..15]
        );
        assert_eq!(1, seen[1].args[8]);
        f.reset();
        assert_eq!(
            Err(LatentError::HeadBlock),
            attention_format(
                &set,
                0x40,
                0x50,
                0,
                Table::default(),
                0x70,
                p,
                0x80,
                0x90,
                64,
                22,
                ROPED_ROW,
                1,
                0.0625,
                32,
            )
        );
        assert_eq!(
            Err(LatentError::LatentShape),
            attention_format(
                &set,
                0x40,
                0x50,
                0x55,
                Table::default(),
                0x70,
                p,
                0x80,
                0x90,
                3,
                22,
                ROPED_ROW,
                1,
                0.0625,
                16,
            )
        );
        assert_eq!(
            Err(LatentError::LatentShape),
            attention_format(
                &set,
                0x40,
                0x50,
                0,
                Table::default(),
                0x70,
                p,
                0x80,
                0x90,
                3,
                22,
                544,
                1,
                0.0625,
                16,
            )
        );
        let flash = f.set(false);
        assert_eq!(
            Err(LatentError::NoRopedKernels),
            absorb_q(&flash, 0x10, 0x20, 0x30, 3, 22, 192, 64, 512)
        );
        assert_eq!(
            Err(LatentError::NoRopedKernels),
            sparse_attention(
                &flash,
                0x40,
                0x50,
                Table::default(),
                0xa0,
                0xb0,
                2048,
                p,
                0x80,
                3,
                22,
                ROPED_ROW,
                0.0625,
            )
        );
        assert_eq!(
            Err(LatentError::LatentShape),
            absorb_q(&set, 0x10, 0x20, 0x30, 3, 22, 256, 64, 512)
        );
        assert_eq!(0, f.seen().len());
    }

    /// Mirrors `cuda_latent_test.zig:232  test "GLM DSA block: a window's rows from r0 rope full GLM-5.3's keys and queries at 576 wide, GLM-5.3-Flash's none"`.
    #[test]
    fn glm_dsa_block_a_windows_rows_from_r0_rope_full_glm53s_keys_and_queries_at_576_wide() {
        let f = Fake::new();
        let r0 = 2usize;
        let s = scratch();
        for full in [false, true] {
            f.reset();
            let set = f.set(full);
            let k = DsaKernels {
                set,
                ops: Ops::default(),
            };
            let l = layer(full);
            let c = Caches {
                lc: 0x800_0000,
                ls: 0,
                ik: 0x810_0000,
                ig: 0x820_0000,
                pk: 0x830_0000,
                pk_rows: 4098,
                pt: 0x840_0000,
                ps: if full { FULL_PS } else { FLASH_PS },
                pks: 0,
            };
            dsa::attend(&k, &l, &c, &s, r0, 3, 0x850_0000, 5, 1, 3).unwrap();
            let seen = f.seen();
            let row: u64 = if full { 576 } else { 512 };
            let heads = l.heads as u64;
            let lat = seen
                .iter()
                .find(|x| x.id == cuda_glue::field_id("lat_write"))
                .unwrap();
            assert_eq!(
                &[
                    s.lat + (r0 as u64) * row * 2,
                    row,
                    c.lc,
                    0x850_0000,
                    row,
                    c.pt,
                    c.ps
                ],
                &lat.args[0..7]
            );
            let ropes: Vec<Seen> = seen.iter().copied().filter(|x| x.id == 207).collect();
            assert_eq!(if full { 2 } else { 0 }, ropes.len());
            if full {
                let one = u64::from(1.0f32.to_bits());
                let width: u64 = 2048 + 576;
                assert_eq!([3, 1, 1], ropes[0].grid);
                assert_eq!(
                    &[
                        s.dp + (r0 as u64) * width * 2 + (2048 + 512) * 2,
                        width,
                        0,
                        s.lat + (r0 as u64) * 576 * 2 + 512 * 2,
                        576,
                        0,
                        0x850_0000,
                        0x13_0000,
                        one,
                    ],
                    &ropes[0].args[0..9]
                );
                assert_eq!([3, 22, 1], ropes[1].grid);
                assert_eq!(32, ropes[1].block);
                assert_eq!(
                    &[
                        s.q + (r0 as u64) * 22 * 256 * 2 + 192 * 2,
                        22 * 256,
                        256,
                        s.qa + (r0 as u64) * 22 * 576 * 2 + 512 * 2,
                        22 * 576,
                        576,
                        0x850_0000,
                        0x13_0000,
                        one,
                    ],
                    &ropes[1].args[0..9]
                );
                assert_eq!(207, seen[0].id);
            }
            let chunk_id = if full {
                201
            } else {
                cuda_glue::field_id("chunks_16")
            };
            let chunk = seen.iter().find(|x| x.id == chunk_id).unwrap();
            assert_eq!([3, heads.div_ceil(16) as u32, 1], chunk.grid);
            assert_eq!(
                &[
                    s.qa + (r0 as u64) * heads * row * 2,
                    c.lc
                ],
                &chunk.args[0..2]
            );
            assert_eq!(
                u64::from(0.0625f32.to_bits()),
                chunk.args[11]
            );
            let merge = seen
                .iter()
                .find(|x| x.id == cuda_glue::field_id("merge"))
                .unwrap();
            assert_eq!(
                s.ol + (r0 as u64) * heads * 512 * 2,
                merge.args[3]
            );
        }
        let l = Layer {
            rope_inv: 0,
            ..layer(true)
        };
        f.reset();
        let set = f.set(true);
        let k = DsaKernels {
            set,
            ops: Ops::default(),
        };
        let c = Caches::default();
        assert_eq!(
            Err(DsaError::Latent(LatentError::NoRopeFreqs)),
            dsa::attend(&k, &l, &c, &s, 0, 3, 0x850_0000, 5, 1, 3)
        );
    }

    /// Mirrors `cuda_latent_test.zig:271  test "prefill exact: E3 boundary dense prefix keeps the full chunk's head block"`.
    #[test]
    fn prefill_exact_e3_boundary_dense_prefix_keeps_the_full_chunks_head_block() {
        let f = Fake::new();
        let set = f.set(false);
        let k = DsaKernels {
            set,
            ops: Ops::default(),
        };
        let mut l = layer(false);
        l.dense_limit = 2051;
        l.heads = 1;
        let rows = 2048usize;
        let stride = l.heads * LATENT_WIDTH * 2;
        let c = Caches {
            lc: 0x800_0000,
            ls: 0,
            ik: 0x810_0000,
            ig: 0x820_0000,
            pk: 0x830_0000,
            pk_rows: 4098,
            pt: 0x840_0000,
            ps: FLASH_PS,
            pks: 0,
        };
        let mut s = scratch();
        let out_addr = 0x900_0000u64;
        let counts_addr = 0xa00_0000u64;
        let mut counts = vec![1u32; rows];
        counts[0..3].fill(0);
        let mut want = vec![0xd3u8; rows * stride];
        want[3 * stride..].fill(0x5a);
        {
            let mut rec = f.rec.borrow_mut();
            rec.simulate_merges = true;
            rec.merge = Some(MergeSim {
                out: out_addr,
                bytes: vec![0xa5; rows * stride],
                counts: Some((counts_addr, counts)),
            });
        }
        s.counts = counts_addr;
        s.ol = out_addr;
        dsa::attend(&k, &l, &c, &s, 0, rows, 0x850_0000, 2048, 8, 512).unwrap();
        let seen = f.seen();
        let chunks: Vec<Seen> = seen
            .iter()
            .copied()
            .filter(|x| x.id == cuda_glue::field_id("chunks_32"))
            .collect();
        assert_eq!(2, chunks.len());
        assert_eq!([3, 1, 8], chunks[0].grid);
        assert_eq!(
            &[
                s.qa,
                c.lc,
                0x850_0000,
                0,
                0,
                s.partials.po,
                s.partials.pm,
                s.partials.pl,
                3,
                1,
                0,
                u64::from(0.0625f32.to_bits()),
                0,
                c.pt,
                c.ps,
            ],
            &chunks[0].args[0..15]
        );
        assert_eq!([2048, 1, 5], chunks[1].grid);
        assert_eq!(2048, chunks[1].args[8]);
        assert_eq!(s.counts, chunks[1].args[4]);
        assert_eq!(1, chunks[1].args[12]);
        let merges: Vec<Seen> = seen
            .iter()
            .copied()
            .filter(|x| x.id == cuda_glue::field_id("merge"))
            .collect();
        assert_eq!(2, merges.len());
        assert_eq!([3, 1, 1], merges[0].grid);
        assert_eq!(
            &[
                s.partials.po,
                s.partials.pm,
                s.partials.pl,
                s.ol,
                s.dummy,
                3,
                1,
                8,
                0,
            ],
            &merges[0].args[0..9]
        );
        assert_eq!([2048, 1, 1], merges[1].grid);
        assert_eq!(
            &[
                s.partials.po,
                s.partials.pm,
                s.partials.pl,
                s.ol,
                s.counts,
                2048,
                1,
                5,
                1,
            ],
            &merges[1].args[0..9]
        );
        let got = f.rec.borrow().merge.as_ref().unwrap().bytes.clone();
        assert_eq!(want, got);
    }

    /// Mirrors `cuda_latent_test.zig:316  test "GLM DSA block: token lists resolve pages to 576-wide rows on full GLM-5.3's padded page, Flash's 6,528 rows"`.
    #[test]
    fn glm_dsa_block_token_lists_resolve_pages_to_576_wide_rows() {
        for full in [false, true] {
            let f = Fake::new();
            let set = f.set(full);
            let k = DsaKernels {
                set,
                ops: Ops::default(),
            };
            let mut l = layer(full);
            l.dense_limit = 1;
            let c = Caches {
                lc: 0x800_0000,
                ls: 0,
                ik: 0x810_0000,
                ig: 0x820_0000,
                pk: 0x830_0000,
                pk_rows: 4098,
                pt: 0x840_0000,
                ps: if full { FULL_PS } else { FLASH_PS },
                pks: 0,
            };
            dsa::attend(&k, &l, &c, &scratch(), 0, 3, 0x850_0000, 4096, 1, 3).unwrap();
            let seen = f.seen();
            let tok = seen.iter().find(|x| x.id == 301).unwrap();
            assert_eq!(if full { 49_440 } else { 6_528 }, tok.args[6]);
            let chunk_id = if full {
                201
            } else {
                cuda_glue::field_id("chunks_16")
            };
            let chunk = seen.iter().find(|x| x.id == chunk_id).unwrap();
            assert_eq!(if full { 4 } else { 5 }, chunk.grid[2]);
            assert_eq!(1, chunk.args[12]);
        }
        let flash = CacheShape::of(&config::Config::default(), 12);
        let full = CacheShape::of(
            &config::Config {
                rope: 64,
                kpool: 1,
                ..config::Config::default()
            },
            79,
        );
        assert_eq!(FLASH_PS, flash.page_bytes());
        assert_eq!(FULL_PS, full.page_bytes());
    }

    fn poison_queries(s: &mut Scratch) {
        s.qr = 0xdead_1000;
        s.q = 0xdead_2000;
        s.qa = 0xdead_3000;
        s.qi = 0xdead_4000;
    }

    /// Mirrors `cuda_latent_test.zig:350  test "prefill exact: E4 keys-only commit slices only safe KV and never reads poisoned queries"`.
    #[test]
    fn prefill_exact_e4_keys_only_commit_slices_only_safe_kv_and_never_reads_poisoned_queries() {
        let f = Fake::new();
        let mut mk = cuda_mm::Kernels::fake();
        mk.prompt_fixed_k = false;
        mk.pdl = false;
        let mut l = layer(false);
        l.dense_limit = 1;
        l.proj = Proj::Bf16(0x900_0000);
        l.q_b = Proj::Bf16(0x910_0000);
        l.index.kw = Proj::Bf16(0x920_0000);
        l.index.qb = Proj::Bf16(0x930_0000);
        let c = Caches {
            lc: 0x800_0000,
            ls: 0,
            ik: 0x810_0000,
            ig: 0x820_0000,
            pk: 0x830_0000,
            pk_rows: 4098,
            pt: 0x840_0000,
            ps: FLASH_PS,
            pks: 0,
        };
        let x = 0xa00_0000u64;
        let rows = 128usize;
        let mut s = scratch();
        poison_queries(&mut s);

        {
            let set = f.set(false).with_prompt(true).with_mm(&mk);
            let kt = DsaKernels {
                set,
                ops: Ops::default(),
            };
            dsa::commit(&kt, &l, &c, &s, x, l.dims, rows, 0x850_0000, 4096).unwrap();
        }
        expect_no_query_reads(&f, &s);
        let seen = f.seen();
        let compact: Vec<Seen> = seen.iter().copied().filter(|x| x.id == 401).collect();
        assert_eq!(2, compact.len());
        assert_eq!([1, 8, 1], compact[0].grid);
        assert_eq!(
            &[
                x,
                l.dims as u64,
                bf16_ptr(l.proj).unwrap() + (l.q_lora * l.dims * 2) as u64,
                0,
                s.dp,
                s.mm_part,
                0,
                rows as u64,
                l.row() as u64,
                l.dims as u64,
                1,
            ],
            &compact[0].args[0..11]
        );
        assert_eq!(bf16_ptr(l.index.kw).unwrap(), compact[1].args[2]);
        let kv_norm: Vec<Seen> = seen
            .iter()
            .copied()
            .filter(|x| x.id == cuda_glue::field_id("rmsnorm_512"))
            .collect();
        assert_eq!(1, kv_norm.len());
        assert_eq!(
            &[
                s.dp,
                l.row() as u64,
                l.kv_norm,
                s.lat,
                l.row() as u64,
                s.xs_lat,
            ],
            &kv_norm[0].args[0..6]
        );
        assert_eq!(
            0,
            seen.iter()
                .filter(|x| x.id == cuda_glue::field_id("rmsnorm_1536"))
                .count()
        );
        assert_eq!(
            0,
            seen.iter()
                .filter(|x| x.id == cuda_glue::field_id("absorb_q"))
                .count()
        );

        f.reset();
        {
            let set = f.set(false).with_prompt(true);
            let ku = DsaKernels {
                set,
                ops: Ops::default(),
            };
            dsa::commit(&ku, &l, &c, &s, x, l.dims, rows, 0x850_0000, 4096).unwrap();
        }
        expect_no_query_reads(&f, &s);
        let seen = f.seen();
        let full: Vec<Seen> = seen
            .iter()
            .copied()
            .filter(|x| x.id == cuda_glue::field_id("bmm_tile"))
            .collect();
        assert_eq!(2, full.len());
        assert_eq!(bf16_ptr(l.proj).unwrap(), full[0].args[1]);
        assert_eq!(
            &[
                s.dp,
                rows as u64,
                l.dims as u64,
                (l.q_lora + l.row()) as u64,
                l.dims as u64,
            ],
            &full[0].args[2..7]
        );
        let wide_norm: Vec<Seen> = seen
            .iter()
            .copied()
            .filter(|x| x.id == cuda_glue::field_id("rmsnorm_512"))
            .collect();
        assert_eq!(1, wide_norm.len());
        assert_eq!(
            &[
                s.dp + (l.q_lora * 2) as u64,
                (l.q_lora + l.row()) as u64,
                l.kv_norm,
                s.lat,
                l.row() as u64,
                s.xs_lat,
            ],
            &wide_norm[0].args[0..6]
        );
        assert_eq!(
            0,
            seen.iter()
                .filter(|x| x.id == cuda_glue::field_id("rmsnorm_1536"))
                .count()
        );
        assert_eq!(
            0,
            seen.iter()
                .filter(|x| x.id == cuda_glue::field_id("absorb_q"))
                .count()
        );
    }

}
