//! GLM's MLA on the latent cache (DSA layers), BF16 row by row: 512 wide,
//! or 576 with full GLM-5.3's roped key columns.
//!
//! Port of the host planning/tiling half of
//! `zig/src/families/glm/cuda_latent.zig` (179 lines): tiling rules, roped-row
//! validation, latent cache bytes, the attention launch plan and the pure
//! launch specifications (kernel class, grid, block, shared bytes and argument
//! words) the upstream mock-driver tests assert. Device launches remain CUDA
//! gaps (ADR-239).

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

/// `cuda.mla.chunksSmem`: the roped chunk tile's shared bytes.
///
/// Upstream: `cuda/mla.zig:45  pub fn chunksSmem`.
#[must_use]
pub fn chunks_smem_roped(hb: u32) -> u32 {
    (hb * 576 + 2 * 32 * 576 + hb * 32) * 2 + (hb * 4 + 2 * hb) * 4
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
/// [`LatentError::LatentShape`] for an E4M3 cache wider than 512 or a size
/// overflow.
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
        let shared = chunks_smem_roped(HEADS_TILE as u32);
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

/// The host kernel classes the latent and DSA launch planners name.
///
/// Upstream: `cuda_glue.Kernels`, `cuda.mla.Mla` and `glm_ops`'s functions;
/// the port names each by its role instead of a device handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    AbsorbQ,
    ExpandV,
    LatWrite,
    LatWriteFp8,
    Chunks16,
    Chunks32,
    Chunks16Fp8,
    Chunks32Fp8,
    Merge,
    MlaChunks,
    MlaAbsorbQ128,
    MlaAbsorbQ192,
    MlaRope,
    RmsNorm512,
    RmsNorm1536,
    RmsNorm4096,
    BmmTile,
    BmmTile1,
    BmmRows,
    BmmDecode,
    MmPrompt,
    MmRows,
    MmReduce,
    IndexWrite,
    PoolKeys,
    OpsDsaTokens,
    OpsAddI32,
}

/// One planned launch as the upstream mock driver records it: kernel class,
/// grid, block, dynamic shared bytes and argument words. Pointer and 64-bit
/// arguments are zero-extended u64; 32-bit arguments (f32 bit patterns and
/// c_int values) occupy the low 32 bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Launch {
    pub kernel: Kernel,
    pub grid: [u32; 3],
    pub block: u32,
    pub shared: u32,
    pub args: Vec<u64>,
}

impl Launch {
    fn new(kernel: Kernel, grid: [u32; 3], block: u32, shared: u32, args: Vec<u64>) -> Launch {
        Launch {
            kernel,
            grid,
            block,
            shared,
            args,
        }
    }
}

/// `f32` as its argument word (bit pattern in a 32-bit slot).
#[must_use]
pub fn f32_arg(v: f32) -> u64 {
    u64::from(v.to_bits())
}

/// Where rope turns a row's 64 columns: from `x + r x_row + h x_head` into
/// `out + r o_row + h o_head` (bf16 elements).
///
/// Upstream: `cuda/mla.zig:33  pub const RopeRows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopeRows {
    pub x: u64,
    pub x_row: usize,
    pub x_head: usize,
    pub out: u64,
    pub o_row: usize,
    pub o_head: usize,
}

/// The chunk partials of one attention call: po fp32 [nch][rows][heads][512],
/// pm and pl fp32 [nch][rows][heads].
///
/// Upstream: `cuda_latent.zig:115  pub const Partials`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Partials {
    pub po: u64,
    pub pm: u64,
    pub pl: u64,
}

fn row_blocks(
    kernel: Kernel,
    q: u64,
    wk: u64,
    out: u64,
    rows: usize,
    heads: usize,
    cols: usize,
) -> Vec<Launch> {
    if rows == 0 {
        return Vec::new();
    }
    let rb = if rows >= PROMPT_ROWS { PROMPT_RB } else { rows };
    vec![Launch::new(
        kernel,
        [heads as u32, cols as u32, cdiv(rows, rb)],
        128,
        0,
        vec![
            q,
            wk,
            out,
            rows as u64,
            heads as u64,
            rb as u64,
        ],
    )]
}

/// The absorb launch: plain 256-wide q (glue's `absorb_q`), or the roped
/// 192-wide q (cuda.mla's `absorb_q_192`).
///
/// Upstream: `cuda_latent.zig:55  pub fn absorbQ` and `cuda/mla.zig:83  absorbQ`.
///
/// # Errors
/// [`LatentError::LatentShape`], or [`LatentError::NoRopedKernels`] for a
/// roped call without the mla kernels.
#[allow(clippy::too_many_arguments)]
pub fn absorb_q_launches(
    mla: bool,
    q: u64,
    wk: u64,
    out: u64,
    rows: usize,
    heads: usize,
    d: usize,
    rd: usize,
    lw: usize,
) -> Result<Vec<Launch>, LatentError> {
    if rd != 0 {
        if rd != ROPE_WIDTH || d != GLM_NOPE {
            return Err(LatentError::LatentShape);
        }
        if !mla {
            return Err(LatentError::NoRopedKernels);
        }
        let q_stride = d + rd;
        let out_stride = lw + rd;
        if lw != LATENT_WIDTH || q_stride < d || out_stride < lw {
            return Err(LatentError::LatentShape);
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        let rb = if rows >= PROMPT_ROWS { PROMPT_RB } else { rows };
        return Ok(vec![Launch::new(
            Kernel::MlaAbsorbQ192,
            [heads as u32, (lw / 32) as u32, cdiv(rows, rb)],
            128,
            0,
            vec![
                q,
                wk,
                out,
                rows as u64,
                heads as u64,
                rb as u64,
                q_stride as u64,
                out_stride as u64,
            ],
        )]);
    }
    if d != 256 || lw != LATENT_WIDTH {
        return Err(LatentError::LatentShape);
    }
    Ok(row_blocks(Kernel::AbsorbQ, q, wk, out, rows, heads, lw / 32))
}

/// `latent.expand_v`: out [rows][heads][dv] bf16 = o_lat [rows][heads][lw] .
/// wv [heads][dv][lw].
///
/// Upstream: `cuda_latent.zig:82  pub fn expandV` and `cuda/mla.zig:98  expandV`.
///
/// # Errors
/// [`LatentError::LatentShape`] for a width other than 256/512.
pub fn expand_v_launches(
    ol: u64,
    wv: u64,
    out: u64,
    rows: usize,
    heads: usize,
    dv: usize,
    lw: usize,
) -> Result<Vec<Launch>, LatentError> {
    if dv != 256 || lw != LATENT_WIDTH {
        return Err(LatentError::LatentShape);
    }
    Ok(row_blocks(
        Kernel::ExpandV,
        ol,
        wv,
        out,
        rows,
        heads,
        dv / 16,
    ))
}

/// `latent.latent_write` launch.
///
/// Upstream: `cuda_latent.zig:108  pub fn latentWrite`.
#[must_use]
pub fn latent_write_launches(
    lat: u64,
    lat_stride: usize,
    cache: u64,
    t: Table,
    pos: u64,
    rows: usize,
    lw: usize,
) -> Vec<Launch> {
    vec![Launch::new(
        Kernel::LatWrite,
        [rows as u32, 1, 1],
        128,
        0,
        vec![
            lat,
            lat_stride as u64,
            cache,
            pos,
            lw as u64,
            t.pt,
            t.ps,
        ],
    )]
}

/// BF16 rows through `t`, or E4M3 rows and their scales (scales nonzero),
/// which take no pages.
///
/// Upstream: `cuda_latent.zig:98  pub fn latentWriteFormat`.
///
/// # Errors
/// [`LatentError::LatentShape`] for an E4M3 cache not 512 wide;
/// [`LatentError::Fp8OnPages`] for an E4M3 cache on pages.
#[allow(clippy::too_many_arguments)]
pub fn latent_write_format_launches(
    lat: u64,
    lat_stride: usize,
    cache: u64,
    scales: u64,
    t: Table,
    pos: u64,
    rows: usize,
    lw: usize,
) -> Result<Vec<Launch>, LatentError> {
    if scales == 0 {
        return Ok(latent_write_launches(
            lat, lat_stride, cache, t, pos, rows, lw,
        ));
    }
    if lw != LATENT_WIDTH {
        return Err(LatentError::LatentShape);
    }
    if t.pt != 0 {
        return Err(LatentError::Fp8OnPages);
    }
    Ok(vec![Launch::new(
        Kernel::LatWriteFp8,
        [rows as u32, 1, 1],
        512,
        0,
        vec![
            lat,
            lat_stride as u64,
            cache,
            scales,
            pos,
        ],
    )])
}

/// The rope launch of `heads` heads at device i32 pos + r with fp32
/// frequencies `inv` (no YaRN factor: scale 1).
///
/// Upstream: `cuda_latent.zig:68  pub fn rope` and `cuda/mla.zig:112  rope`.
///
/// # Errors
/// [`LatentError::NoRopeFreqs`] when `inv` is zero, and
/// [`LatentError::NoRopedKernels`] without the mla kernels.
pub fn rope_launches(
    mla: bool,
    v: RopeRows,
    rows: usize,
    heads: usize,
    pos: u64,
    inv: u64,
) -> Result<Vec<Launch>, LatentError> {
    if inv == 0 {
        return Err(LatentError::NoRopeFreqs);
    }
    if !mla {
        return Err(LatentError::NoRopedKernels);
    }
    if rows == 0 || heads == 0 {
        return Ok(Vec::new());
    }
    Ok(vec![Launch::new(
        Kernel::MlaRope,
        [rows as u32, heads as u32, 1],
        32,
        0,
        vec![
            v.x,
            v.x_row as u64,
            v.x_head as u64,
            v.out,
            v.o_row as u64,
            v.o_head as u64,
            pos,
            inv,
            f32_arg(1.0),
        ],
    )])
}

#[allow(clippy::too_many_arguments)]
fn chunks_launch(
    mla: bool,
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
) -> Result<Option<Launch>, LatentError> {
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
        if !mla {
            return Err(LatentError::NoRopedKernels);
        }
        if rows == 0 || nch == 0 {
            return Ok(None);
        }
        return Ok(Some(Launch::new(
            Kernel::MlaChunks,
            [rows as u32, cdiv(heads, HEADS_TILE), nch as u32],
            256,
            chunks_smem_roped(HEADS_TILE as u32),
            vec![
                qa,
                cache,
                pos,
                tokens,
                counts,
                p.po,
                p.pm,
                p.pl,
                rows as u64,
                heads as u64,
                w as u64,
                f32_arg(scale),
                u64::from(sparse),
                t.pt,
                t.ps,
            ],
        )));
    }
    let kernel = match hb {
        HEADS_TILE => {
            if scales == 0 {
                Kernel::Chunks16
            } else {
                Kernel::Chunks16Fp8
            }
        }
        HEADS_TILE_WIDE => {
            if scales == 0 {
                Kernel::Chunks32
            } else {
                Kernel::Chunks32Fp8
            }
        }
        _ => return Err(LatentError::HeadBlock),
    };
    let mut args = vec![qa, cache];
    if scales != 0 {
        args.push(scales);
    }
    args.extend([
        pos,
        tokens,
        counts,
        p.po,
        p.pm,
        p.pl,
        rows as u64,
        heads as u64,
        w as u64,
        f32_arg(scale),
        u64::from(sparse),
    ]);
    if scales == 0 {
        args.push(t.pt);
        args.push(t.ps);
    }
    let shared = if hb == HEADS_TILE_WIDE {
        chunks_smem(HEADS_TILE_WIDE as u32)
    } else {
        chunks_smem(HEADS_TILE as u32)
    };
    Ok(Some(Launch::new(
        kernel,
        [rows as u32, cdiv(heads, hb), nch as u32],
        256,
        shared,
        args,
    )))
}

/// The partials and out hold the latent alone (the roped columns score, the
/// values are the latent's).
///
/// Upstream: `cuda_latent.zig:167  fn merge`.
///
/// # Errors
/// [`LatentError::LatentShape`] for a row that is neither 512 nor 576.
#[allow(clippy::too_many_arguments)]
pub fn merge_launch(
    p: Partials,
    out: u64,
    counts: u64,
    rows: usize,
    heads: usize,
    lw: usize,
    nch: usize,
    sparse: bool,
) -> Result<Launch, LatentError> {
    let _ = rope_of(lw)?;
    Ok(Launch::new(
        Kernel::Merge,
        [rows as u32, heads as u32, 1],
        128,
        0,
        vec![
            p.po,
            p.pm,
            p.pl,
            out,
            counts,
            rows as u64,
            heads as u64,
            nch as u64,
            u64::from(sparse),
        ],
    ))
}

/// `latent.attentionFormat`: the chunks launch then the merge launch.
///
/// Upstream: `cuda_latent.zig:122  pub fn attentionFormat`.
///
/// # Errors
/// The chunks and merge refusals.
#[allow(clippy::too_many_arguments)]
pub fn attention_format_launches(
    mla: bool,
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
) -> Result<Vec<Launch>, LatentError> {
    let mut out_launches = Vec::new();
    if let Some(l) = chunks_launch(
        mla, qa, cache, scales, t, pos, 0, 0, p, rows, heads, lw, nch, 0, scale, hb, false,
    )? {
        out_launches.push(l);
    }
    out_launches.push(merge_launch(
        p, out, dummy, rows, heads, lw, nch, false,
    )?);
    Ok(out_launches)
}

/// `latent.attention`: causal qa over the cache into out bf16.
///
/// Upstream: `cuda_latent.zig:118  pub fn attention`.
///
/// # Errors
/// The attention refusals.
#[allow(clippy::too_many_arguments)]
pub fn attention_launches(
    mla: bool,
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
) -> Result<Vec<Launch>, LatentError> {
    attention_format_launches(
        mla, qa, cache, 0, t, pos, p, out, dummy, rows, heads, lw, nch, scale, hb,
    )
}

/// `latent.sparseAttentionFormat`: rows attend their selected tokens.
///
/// Upstream: `cuda_latent.zig:160  pub fn sparseAttentionFormat`.
///
/// # Errors
/// The chunks and merge refusals.
#[allow(clippy::too_many_arguments)]
pub fn sparse_attention_format_launches(
    mla: bool,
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
) -> Result<Vec<Launch>, LatentError> {
    let nch = chunks_for(w);
    let mut out_launches = Vec::new();
    if let Some(l) = chunks_launch(
        mla,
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
    )? {
        out_launches.push(l);
    }
    out_launches.push(merge_launch(
        p, out, counts, rows, heads, lw, nch, true,
    )?);
    Ok(out_launches)
}

/// `latent.sparseAttention` (BF16 rows).
///
/// Upstream: `cuda_latent.zig:156  pub fn sparseAttention`.
///
/// # Errors
/// The chunks and merge refusals.
#[allow(clippy::too_many_arguments)]
pub fn sparse_attention_launches(
    mla: bool,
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
) -> Result<Vec<Launch>, LatentError> {
    sparse_attention_format_launches(
        mla, qa, cache, 0, t, tokens, counts, w, p, out, rows, heads, lw, scale,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(launches: &[Launch], kernel: Kernel) -> Vec<&Launch> {
        launches.iter().filter(|l| l.kernel == kernel).collect()
    }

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
        assert_eq!(93_568, chunks_smem_roped(16));
        assert!(chunks_smem_roped(16) <= 101_376);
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
        let t = Table {
            pt: 0x60,
            ps: 13056 * 512,
            page_rows: 512,
        };
        let plan = attention_plan(3, 32, 512, 2, false, t, 16).unwrap();
        assert_eq!([3, 2, 2], plan.grid);
        assert_eq!(chunks_smem(16), plan.shared);
        assert_eq!([3, 32, 1], plan.merge_grid);
        assert!(!plan.roped);
        let plan = attention_plan(3, 22, ROPED_ROW, 2, false, t, 16).unwrap();
        assert_eq!([3, 2, 2], plan.grid);
        assert_eq!(256, plan.block);
        assert_eq!(chunks_smem_roped(16), plan.shared);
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

    /// Mirrors `cuda_latent_test.zig:144  test "GLM latent: GLM-5.3-Flash's absorb, chunks and merge keep their kernels, grids, smem and arguments"`.
    #[test]
    fn glm_latent_flash_absorb_chunks_and_merge_keep_their_kernels_grids_smem_and_arguments() {
        let p = Partials {
            po: 0x1000,
            pm: 0x2000,
            pl: 0x3000,
        };
        let flash_ps: u64 = 13056 * 512;
        let launches = absorb_q_launches(false, 0x10, 0x20, 0x30, 100, 32, 256, 0, 512).unwrap();
        assert_eq!(
            Launch {
                kernel: Kernel::AbsorbQ,
                grid: [32, 16, 2],
                block: 128,
                shared: 0,
                args: vec![0x10, 0x20, 0x30, 100, 32, 64],
            },
            launches[0]
        );
        assert_eq!(
            Err(LatentError::LatentShape),
            absorb_q_launches(false, 0x10, 0x20, 0x30, 3, 32, 192, 0, 512)
        );
        for (hb, kernel, smem) in [
            (16usize, Kernel::Chunks16, chunks_smem(16)),
            (32, Kernel::Chunks32, chunks_smem(32)),
        ] {
            let launches = attention_format_launches(
                false,
                0x40,
                0x50,
                0,
                Table {
                    pt: 0x60,
                    ps: flash_ps,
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
            assert_eq!(2, launches.len());
            let c = &launches[0];
            assert_eq!(kernel, c.kernel);
            assert_eq!([3, 32 / hb as u32, 2], c.grid);
            assert_eq!(smem, c.shared);
            assert_eq!(
                &[
                    0x40,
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
                    f32_arg(0.0625),
                    0,
                    0x60,
                    flash_ps
                ],
                &c.args[..15]
            );
            assert_eq!(
                Launch {
                    kernel: Kernel::Merge,
                    grid: [3, 32, 1],
                    block: 128,
                    shared: 0,
                    args: vec![0x1000, 0x2000, 0x3000, 0x80, 0x90, 3, 32, 2, 0],
                },
                launches[1]
            );
        }
        let launches = sparse_attention_launches(
            false, 0x40, 0x50, Table::default(), 0xa0, 0xb0, 2051, p, 0x80, 64, 32, 512,
            0.0625,
        )
        .unwrap();
        assert_eq!(Kernel::Chunks32, launches[0].kernel);
        assert_eq!([64, 1, 5], launches[0].grid);
        assert_eq!(1, launches[0].args[12]);
    }

    /// Mirrors `cuda_latent_test.zig:169  test "GLM latent: full GLM-5.3's 576-wide rows take cuda.mla's absorb_q_192 and 16-head roped tiles, the same merge"`.
    #[test]
    fn glm_latent_full_roped_rows_take_mla_absorb_192_and_16_head_tiles_the_same_merge() {
        let p = Partials {
            po: 0x1000,
            pm: 0x2000,
            pl: 0x3000,
        };
        let full_ps: u64 = 79 * 1408 * 512 + 4096;
        let launches = absorb_q_launches(true, 0x10, 0x20, 0x30, 3, 22, 192, 64, 512).unwrap();
        assert_eq!(
            Launch {
                kernel: Kernel::MlaAbsorbQ192,
                grid: [22, 16, 1],
                block: 128,
                shared: 0,
                args: vec![0x10, 0x20, 0x30, 3, 22, 3, 256, 576],
            },
            launches[0]
        );
        assert_eq!(1, launches.len());
        let launches = attention_format_launches(
            true,
            0x40,
            0x50,
            0,
            Table {
                pt: 0x60,
                ps: full_ps,
                page_rows: full_ps / 1152,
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
        assert_eq!(2, launches.len());
        let c = &launches[0];
        assert_eq!(Kernel::MlaChunks, c.kernel);
        assert_eq!([3, 2, 2], c.grid);
        assert_eq!(256, c.block);
        assert_eq!(chunks_smem_roped(16), c.shared);
        assert_eq!(
            &[
                0x40,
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
                f32_arg(0.0625),
                0,
                0x60,
                full_ps
            ],
            &c.args[..15]
        );
        assert_eq!(
            Launch {
                kernel: Kernel::Merge,
                grid: [3, 22, 1],
                block: 128,
                shared: 0,
                args: vec![0x1000, 0x2000, 0x3000, 0x80, 0x90, 3, 22, 2, 0],
            },
            launches[1]
        );
        let launches = sparse_attention_launches(
            true,
            0x40,
            0x50,
            Table {
                pt: 0x60,
                ps: full_ps,
                page_rows: full_ps / 1152,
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
        let s = &launches[0];
        assert_eq!(Kernel::MlaChunks, s.kernel);
        assert_eq!([64, 2, 4], s.grid);
        assert_eq!(
            &[
                0,
                0xa0,
                0xb0,
                0x1000,
                0x2000,
                0x3000,
                64,
                22,
                2048,
                f32_arg(0.0625),
                1,
                0x60,
                full_ps
            ],
            &s.args[2..15]
        );
        assert_eq!(1, launches[1].args[8]);
        assert_eq!(
            Err(LatentError::HeadBlock),
            attention_format_launches(
                true,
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
                32
            )
        );
        assert_eq!(
            Err(LatentError::LatentShape),
            attention_format_launches(
                true,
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
                16
            )
        );
        assert_eq!(
            Err(LatentError::LatentShape),
            attention_format_launches(
                true,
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
                16
            )
        );
        assert_eq!(
            Err(LatentError::NoRopedKernels),
            absorb_q_launches(false, 0x10, 0x20, 0x30, 3, 22, 192, 64, 512)
        );
        assert_eq!(
            Err(LatentError::NoRopedKernels),
            sparse_attention_launches(
                false, 0x40, 0x50, Table::default(), 0xa0, 0xb0, 2048, p, 0x80, 3, 22, ROPED_ROW,
                0.0625
            )
        );
        assert_eq!(
            Err(LatentError::LatentShape),
            absorb_q_launches(true, 0x10, 0x20, 0x30, 3, 22, 256, 64, 512)
        );
        let _ = of(&launches, Kernel::MlaChunks);
    }
}
