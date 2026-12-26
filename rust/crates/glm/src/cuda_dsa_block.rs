//! GLM-5.3-Flash's DSA block on CUDA, a rank's latent-path share to an fp32
//! partial.
//!
//! Port of the host planning half of
//! `zig/src/families/glm/cuda_dsa_block.zig` (336 lines): the layer, cache and
//! scratch records, the sparse indexer geometry, tables, cache writes, query
//! rope, dense/sparse attention and the keys-only commit paths, producing
//! [`Launch`] records the upstream mock-driver tests assert without a device.
//! Device launches, profiling spans, host-page gathers and non-bf16 weight
//! projections stay CUDA/loader gaps (ADR-239).

use crate::cuda_latent::{
    self, f32_arg, Kernel, Launch, LatentError, Partials, RopeRows, Table,
};

/// A prompt chunk's rows one dense latent attention call takes.
///
/// Upstream: `cuda_dsa_block.zig:14  pub const prompt_att_rows`.
pub const PROMPT_ATT_ROWS: usize = 512;

/// `cuda_sparse` constants used by the indexer planner.
pub const SPARSE_POOL: usize = 4;
pub const SPARSE_TOPK_POOLS: usize = 512;
pub const SPARSE_SELECT_LIST: usize = 1024;
pub const SPARSE_SELECT_ROWS: usize = 512;

/// `cuda_b16`/`cuda_glue` shared-memory values the host launch plans report.
///
/// Upstream: `cuda_b16.zig:9  bk`, `cuda_glue.zig:184  bmm_tile_smem`,
/// `:186  bmm_tile1_smem`.
pub const B16_BK: usize = 64;
pub const B16_SPLIT_TARGET: usize = 192;
pub const B16_SPLIT_COLS: usize = 64;
pub const B16_MAX_SLICES: usize = 8;
pub const B16_ROWS_FROM: usize = 128;
pub const BMM_TILE_SMEM: u32 = 3 * (128 + 64) * 64 * 2;
pub const BMM_TILE1_SMEM: [u32; 2] = [3 * (128 + 128) * 32 * 2, 128 * (128 + 4) * 4];
pub const MM_SPLIT_TARGET: usize = 192;

/// Why a DSA planning call refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DsaError {
    Latent(LatentError),
    IndexShape,
    ShapeMismatch,
    KNotMultipleOf64,
    BadWindow,
}

impl From<LatentError> for DsaError {
    fn from(e: LatentError) -> DsaError {
        DsaError::Latent(e)
    }
}

impl std::fmt::Display for DsaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DsaError::Latent(e) => e.fmt(f),
            DsaError::IndexShape => f.write_str("IndexShape"),
            DsaError::ShapeMismatch => f.write_str("ShapeMismatch"),
            DsaError::KNotMultipleOf64 => f.write_str("KNotMultipleOf64"),
            DsaError::BadWindow => f.write_str("BadWindow"),
        }
    }
}

impl std::error::Error for DsaError {}

/// A rank's projection as stored: only the bf16 form the host planner plans;
/// FP8/TFQ/mul1 formats are loader/device gaps.
///
/// Upstream: `cuda_proj.zig:8  pub const Proj`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proj {
    Bf16(u64),
    Other,
}

/// The indexer's shape: rows a pooled key sums (1: keys as written), pools a
/// row keeps, roped dims and their frequencies.
///
/// Upstream: `cuda_sparse.zig:17  pub const Geometry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub pool: usize,
    pub topk: usize,
    pub rope: usize,
    pub inv: u64,
}

impl Default for Geometry {
    fn default() -> Self {
        Geometry {
            pool: SPARSE_POOL,
            topk: SPARSE_TOPK_POOLS,
            rope: 0,
            inv: 0,
        }
    }
}

impl Geometry {
    /// A row's token list: its pools' tokens, then the incomplete pool's up to
    /// `pool - 1`.
    ///
    /// Upstream: `cuda_sparse.zig:26  Geometry.width`.
    #[must_use]
    pub fn width(&self) -> usize {
        self.topk * self.pool + self.pool - 1
    }

    /// The kernels' cases: pools of 4 (gated) or 1, rope on whole lanes'
    /// pairs (a multiple of 4) with its frequencies.
    ///
    /// Upstream: `cuda_sparse.zig:31  Geometry.check`.
    ///
    /// # Errors
    /// [`DsaError::IndexShape`] for an unsupported pool, topk or rope shape.
    pub fn check(&self) -> Result<(), DsaError> {
        if (self.pool != SPARSE_POOL && self.pool != 1)
            || self.topk == 0
            || self.rope % 4 != 0
            || self.rope > 128
            || (self.rope > 0) != (self.inv != 0)
        {
            return Err(DsaError::IndexShape);
        }
        Ok(())
    }
}

/// The indexer's weights, replicated.
///
/// Upstream: `cuda_dsa_block.zig:17  pub const Index`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Index {
    pub kw: Proj,
    pub gate: u64,
    pub ln_w: u64,
    pub ln_b: u64,
    pub ape: u64,
    pub qb: Proj,
    pub heads: usize,
    pub d: usize,
    pub geom: Geometry,
    pub own: bool,
    pub apart: bool,
}

/// One DSA layer on a rank of `heads` heads.
///
/// Upstream: `cuda_dsa_block.zig:32  pub const Layer`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    pub proj: Proj,
    pub q_norm: u64,
    pub kv_norm: u64,
    pub q_b: Proj,
    pub wk: u64,
    pub wv: u64,
    pub o: Proj,
    pub index: Index,
    pub heads: usize,
    pub qk: usize,
    pub dv: usize,
    pub lw: usize,
    pub q_lora: usize,
    pub dims: usize,
    pub eps: f32,
    pub dense_limit: usize,
    pub rope: usize,
    pub rope_inv: u64,
}

impl Layer {
    /// A latent cache row and an absorbed q row: the latent, then the roped
    /// key columns (512 or 576).
    ///
    /// Upstream: `cuda_dsa_block.zig:53  pub fn row`.
    #[must_use]
    pub fn row(&self) -> usize {
        self.lw + self.rope
    }

    /// A q head's columns from q_b: qk latent-path dims, then the roped ones.
    ///
    /// Upstream: `cuda_dsa_block.zig:58  pub fn qHead`.
    #[must_use]
    pub fn q_head(&self) -> usize {
        self.qk + self.rope
    }

    /// The softmax scale: 1 / sqrt(qk + rope), 1 / 16 on both.
    ///
    /// Upstream: `cuda_dsa_block.zig:63  pub fn scale`.
    #[must_use]
    pub fn scale(&self) -> f32 {
        (self.q_head() as f64).powf(-0.5) as f32
    }
}

/// The caches: latent bf16 [capacity][lw], index keys/gates, pooled keys.
///
/// Upstream: `cuda_dsa_block.zig:69  pub const Caches`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Caches {
    pub lc: u64,
    pub ls: u64,
    pub ik: u64,
    pub ig: u64,
    pub pk: u64,
    pub pk_rows: usize,
    pub pt: u64,
    pub ps: u64,
    pub pks: u64,
}

/// The block's scratch for up to `rows` rows (the fields the planner reads).
///
/// Upstream: `cuda_dsa_block.zig:82  pub const Scratch`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scratch {
    pub dp: u64,
    pub qr: u64,
    pub xs_qr: u64,
    pub lat: u64,
    pub xs_lat: u64,
    pub q: u64,
    pub ikr: u64,
    pub igr: u64,
    pub router_part: u64,
    pub qa: u64,
    pub ol: u64,
    pub vn: u64,
    pub qi: u64,
    pub partials: Partials,
    pub dummy: u64,
    pub pools: u64,
    pub ls: u64,
    pub li: u64,
    pub at: u64,
    pub tokens: u64,
    pub counts: u64,
    pub mm_part: u64,
}

/// The kernel set the planner reads: mla kernels present, the glue set's
/// prompt/tiled-matmul flags.
///
/// Upstream: `cuda_glue.zig:10  pub const Set` (its boolean fields).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Set {
    pub mla: bool,
    pub prompt: bool,
    pub mm: bool,
    pub prompt_fixed_k: bool,
    pub packs: bool,
}

/// The captured kernel set and ops module.
///
/// Upstream: `cuda_dsa_block.zig:106  pub const Kernels`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Kernels {
    pub set: Set,
}

/// Whether a sequence at `host_pos` has rows past the dense limit among its
/// next `rows` (the sparse pass).
///
/// Upstream: `cuda_dsa_block.zig:130  pub fn sparseRows`.
#[must_use]
pub fn sparse_rows(l: &Layer, host_pos: usize, rows: usize) -> bool {
    host_pos + rows.saturating_sub(1) >= l.dense_limit
}

/// A cache's tables: latent rows `t`, and pooled keys `tk` (on their own
/// device pages under TF_GLM_KV_HOST).
///
/// Upstream: `cuda_dsa_block.zig:295  fn tables`.
///
/// # Errors
/// [`LatentError::LatentShape`] when a page is not a whole number of latent
/// rows.
pub fn tables(l: &Layer, c: &Caches) -> Result<(Table, Table), DsaError> {
    let rb = (l.row() * 2) as u64;
    if rb == 0 || c.ps % rb != 0 {
        return Err(DsaError::Latent(LatentError::LatentShape));
    }
    let t = Table {
        pt: c.pt,
        ps: c.ps,
        page_rows: c.ps / rb,
    };
    let tk = Table {
        pt: c.pt,
        ps: if c.pks != 0 { c.pks } else { c.ps },
        page_rows: t.page_rows,
    };
    Ok((t, tk))
}

/// `sparse.index_update`: the window's LayerNormed (and roped) index keys and
/// gates into ik, ig; completed pools into pk.
///
/// Upstream: `cuda_sparse.zig:113  pub fn indexUpdate`.
///
/// # Errors
/// [`DsaError::IndexShape`] for an unsupported geometry.
#[allow(clippy::too_many_arguments)]
pub fn index_update_launches(
    k_raw: u64,
    k_stride: usize,
    gate: u64,
    ln_w: u64,
    ln_b: u64,
    ape: u64,
    ik: u64,
    ig: u64,
    pk: u64,
    t: Table,
    pos: u64,
    rows: usize,
    g: &Geometry,
) -> Result<Vec<Launch>, DsaError> {
    g.check()?;
    let mut out = vec![Launch {
        kernel: Kernel::IndexWrite,
        grid: [rows as u32, 1, 1],
        block: 32,
        shared: 0,
        args: vec![
            k_raw,
            k_stride as u64,
            gate,
            ln_w,
            ln_b,
            ik,
            ig,
            pos,
            f32_arg(1e-6),
            g.rope as u64,
            g.inv,
        ],
    }];
    out.push(Launch {
        kernel: Kernel::PoolKeys,
        grid: [(rows / g.pool + 2) as u32, 1, 1],
        block: 32,
        shared: 0,
        args: vec![
            ik,
            ig,
            ape,
            pk,
            pos,
            rows as u64,
            t.pt,
            t.ps,
            g.pool as u64,
        ],
    });
    Ok(out)
}

fn write_latent_launches(
    k: &Kernels,
    l: &Layer,
    c: &Caches,
    s: &Scratch,
    t: Table,
    pos: u64,
    rows: usize,
) -> Result<Vec<Launch>, DsaError> {
    let mut out = Vec::new();
    if l.rope != 0 {
        let kpe = RopeRows {
            x: s.dp + ((l.q_lora + l.lw) * 2) as u64,
            x_row: l.q_lora + l.row(),
            x_head: 0,
            out: s.lat + (l.lw * 2) as u64,
            o_row: l.row(),
            o_head: 0,
        };
        out.extend(cuda_latent::rope_launches(
            k.set.mla,
            kpe,
            rows,
            1,
            pos,
            l.rope_inv,
        )?);
    }
    out.extend(cuda_latent::latent_write_format_launches(
        s.lat,
        l.row(),
        c.lc,
        c.ls,
        t,
        pos,
        rows,
        l.row(),
    )?);
    Ok(out)
}

fn write_keys_launches(
    k: &Kernels,
    l: &Layer,
    c: &Caches,
    s: &Scratch,
    rows: usize,
    pos: u64,
) -> Result<Vec<Launch>, DsaError> {
    let ix = &l.index;
    let kw_rows = ix.d + ix.heads;
    let (t, tk) = tables(l, c)?;
    let mut out = write_latent_launches(k, l, c, s, t, pos, rows)?;
    if !ix.own {
        return Ok(out); // a shared layer keeps no index keys
    }
    out.extend(index_update_launches(
        s.ikr,
        kw_rows,
        s.igr,
        ix.ln_w,
        ix.ln_b,
        ix.ape,
        c.ik,
        c.ig,
        c.pk,
        tk,
        pos,
        rows,
        &ix.geom,
    )?);
    Ok(out)
}

fn rope_queries_launches(
    k: &Kernels,
    l: &Layer,
    s: &Scratch,
    rows: usize,
    pos: u64,
) -> Result<Vec<Launch>, DsaError> {
    if l.rope == 0 {
        return Ok(Vec::new());
    }
    let q = RopeRows {
        x: s.q + (l.qk * 2) as u64,
        x_row: l.heads * l.q_head(),
        x_head: l.q_head(),
        out: s.qa + (l.lw * 2) as u64,
        o_row: l.heads * l.row(),
        o_head: l.row(),
    };
    Ok(cuda_latent::rope_launches(
        k.set.mla,
        q,
        rows,
        l.heads,
        pos,
        l.rope_inv,
    )?)
}

/// The minimal `sparse.select_tokens` host plan: validation and the
/// `tf_glm_dsa_tokens` assemble launch whose page-row argument the upstream
/// tests read. The score/select kernel launches are device-bound gaps.
///
/// Upstream: `cuda_sparse.zig:165  pub fn selectTokensProfile`.
#[allow(clippy::too_many_arguments)]
pub fn select_tokens_launches(
    qi: u64,
    pk: u64,
    tk: Table,
    pos: u64,
    rows: usize,
    heads: usize,
    d: usize,
    g: &Geometry,
    s: &Scratch,
) -> Result<Vec<Launch>, DsaError> {
    let _ = (qi, pk);
    g.check()?;
    if d != 128 || heads > 32 {
        return Err(DsaError::IndexShape);
    }
    Ok(vec![Launch {
        kernel: Kernel::OpsDsaTokens,
        grid: [rows as u32, 1, 1],
        block: 256,
        shared: 0,
        args: vec![
            s.pools,
            pos,
            g.topk as u64,
            s.tokens,
            s.counts,
            tk.pt,
            tk.page_rows,
            g.pool as u64,
        ],
    }])
}

#[allow(clippy::too_many_arguments)]
fn dense_attention_launches(
    k: &Kernels,
    l: &Layer,
    c: &Caches,
    s: &Scratch,
    pos: u64,
    rows: usize,
    nch: usize,
    part_rows: usize,
    scale: f32,
    hb: usize,
) -> Result<Vec<Launch>, DsaError> {
    let mut out = Vec::new();
    let mut r0 = 0usize;
    while r0 < rows {
        let n = part_rows.min(rows - r0);
        let at = if r0 > 0 {
            out.push(Launch {
                kernel: Kernel::OpsAddI32,
                grid: [1, 1, 1],
                block: 32,
                shared: 0,
                args: vec![pos, r0 as u64, s.at],
            });
            s.at
        } else {
            pos
        };
        let qa = s.qa + (r0 * l.heads * l.row() * 2) as u64;
        let o = s.ol + (r0 * l.heads * l.lw * 2) as u64;
        out.extend(cuda_latent::attention_format_launches(
            k.set.mla,
            qa,
            c.lc,
            c.ls,
            Table {
                pt: c.pt,
                ps: c.ps,
                page_rows: 0,
            },
            at,
            s.partials,
            o,
            s.dummy,
            n,
            l.heads,
            l.row(),
            nch,
            scale,
            hb,
        )?);
        r0 += part_rows;
    }
    Ok(out)
}

/// One sequence's rows r0..r0 + rows at pos: latent and index keys written,
/// dense then sparse attention into s.ol.
///
/// Upstream: `cuda_dsa_block.zig:176  pub fn attend`.
///
/// # Errors
/// The latent geometry, rope, indexer and projection refusals.
#[allow(clippy::too_many_arguments)]
pub fn attend_launches(
    k: &Kernels,
    l: &Layer,
    c: &Caches,
    s: &Scratch,
    r0: usize,
    rows: usize,
    pos: u64,
    host_pos: usize,
    nch: usize,
    part_rows: usize,
) -> Result<Vec<Launch>, DsaError> {
    let ix = &l.index;
    let kw_rows = ix.d + ix.heads;
    let mut v = *s; // the scratch from row r0
    v.dp += (r0 * (l.q_lora + l.row()) * 2) as u64;
    v.lat += (r0 * l.row() * 2) as u64;
    v.ikr += (r0 * kw_rows * 2) as u64;
    v.igr += (r0 * ix.d * 4) as u64;
    v.q += (r0 * l.heads * l.q_head() * 2) as u64;
    v.qa += (r0 * l.heads * l.row() * 2) as u64;
    v.ol += (r0 * l.heads * l.lw * 2) as u64;
    v.qi += (r0 * ix.heads * ix.d * 2) as u64;
    if ix.apart {
        v.tokens += (r0 * ix.geom.width() * 4) as u64;
        v.counts += (r0 * 4) as u64;
    }
    let mut out = write_keys_launches(k, l, c, &v, rows, pos)?;
    out.extend(rope_queries_launches(k, l, &v, rows, pos)?);
    let (t, tk) = tables(l, c)?;
    let scale = l.scale();
    if host_pos < l.dense_limit {
        let dense_rows = rows.min(l.dense_limit - host_pos);
        out.extend(dense_attention_launches(
            k,
            l,
            c,
            &v,
            pos,
            dense_rows,
            nch,
            part_rows,
            scale,
            cuda_latent::head_block_for(rows, l.row()),
        )?);
    }
    if sparse_rows(l, host_pos, rows) {
        if ix.own {
            out.extend(select_tokens_launches(
                v.qi,
                c.pk,
                tk,
                pos,
                rows,
                ix.heads,
                ix.d,
                &ix.geom,
                &v,
            )?);
        }
        out.extend(cuda_latent::sparse_attention_format_launches(
            k.set.mla,
            v.qa,
            c.lc,
            c.ls,
            t,
            v.tokens,
            v.counts,
            ix.geom.width(),
            v.partials,
            v.ol,
            rows,
            l.heads,
            l.row(),
            scale,
        )?);
    }
    Ok(out)
}

fn mm_smem(bm: usize) -> u32 {
    3 * ((bm * 128 + 8 * 32 * 8 * 4 + 128) as u32)
}

fn mm_split_k(n: usize, k: usize) -> usize {
    let tiles = n.div_ceil(64);
    let steps = k / 64;
    let mut sk = 1usize;
    while sk < 8 && tiles * sk < MM_SPLIT_TARGET && steps % (sk * 2) == 0 && steps / (sk * 2) >= 4 {
        sk *= 2;
    }
    sk
}

fn b16_split_k(n: usize, k: usize) -> usize {
    let tiles = n.div_ceil(B16_SPLIT_COLS);
    let steps = k / B16_BK;
    let mut sk = 1usize;
    while sk < B16_MAX_SLICES
        && tiles * sk < B16_SPLIT_TARGET
        && steps % (sk * 2) == 0
        && steps / (sk * 2) >= 4
    {
        sk *= 2;
    }
    sk
}

/// `cuda_b16.matmul` / `cuda_mm.matmul`'s host launch choices for a bf16
/// weight. Other weight formats are loader/device gaps.
///
/// Upstream: `cuda_proj.zig:22  pub fn matmul`, `cuda_b16.zig:58  pub fn matmul`
/// and `cuda_mm.zig:102  pub fn matmul`.
#[allow(clippy::too_many_arguments)]
fn projection_matmul_launches(
    k: &Kernels,
    proj: Proj,
    x: u64,
    x_stride: usize,
    out: u64,
    part: u64,
    m: usize,
    n: usize,
    k_dim: usize,
    wide: bool,
) -> Result<Vec<Launch>, DsaError> {
    let Proj::Bf16(w) = proj else {
        return Ok(Vec::new());
    };
    if k_dim % B16_BK != 0 {
        return Err(DsaError::KNotMultipleOf64);
    }
    let mut launches = Vec::new();
    if k.set.mm {
        // cuda_mm.matmul: tiled bf16 weights, prompt or row-bucket windows.
        let mut done = 0usize;
        while done < m {
            let big = if k.set.prompt {
                !k.set.prompt_fixed_k
            } else {
                m - done >= 128
            };
            let rows = if big { m - done } else { (m - done).min(64) };
            let i = if big {
                3usize
            } else if rows <= 16 {
                0
            } else if rows <= 32 {
                1
            } else {
                2
            };
            let bm = 16usize << i;
            let sk = if big { 1 } else { mm_split_k(n, k_dim) };
            let o = out + (done * n * if wide { 4 } else { 2 }) as u64;
            let args = vec![
                x + (done * x_stride * 2) as u64,
                x_stride as u64,
                w,
                0,
                o,
                part,
                u64::from(wide),
                rows as u64,
                n as u64,
                k_dim as u64,
                sk as u64,
            ];
            let cols = n.div_ceil(64) as u32;
            let row_blocks = rows.div_ceil(bm) as u32;
            if big {
                launches.push(Launch {
                    kernel: Kernel::MmPrompt,
                    grid: [row_blocks, cols, 1],
                    block: 256,
                    shared: mm_smem(128),
                    args,
                });
            } else {
                launches.push(Launch {
                    kernel: Kernel::MmRows,
                    grid: [cols, row_blocks, sk as u32],
                    block: if bm <= 32 { 128 } else { 256 },
                    shared: mm_smem(bm),
                    args,
                });
            }
            if sk > 1 {
                let total = rows * n;
                launches.push(Launch {
                    kernel: Kernel::MmReduce,
                    grid: [total.div_ceil(256) as u32, 1, 1],
                    block: 256,
                    shared: 0,
                    args: vec![
                        part,
                        o,
                        total as u64,
                        sk as u64,
                        u64::from(wide),
                    ],
                });
            }
            done += rows;
        }
        return Ok(launches);
    }
    // cuda_b16.matmul without tiled weights.
    let sk = b16_split_k(n, k_dim);
    let mut args = vec![x, w, out];
    if m < B16_ROWS_FROM {
        args.push(if sk > 1 { part } else { out });
    }
    args.extend([
        m as u64,
        x_stride as u64,
        n as u64,
        k_dim as u64,
        sk as u64,
        u64::from(wide),
    ]);
    if m >= B16_ROWS_FROM
        && x % 16 == 0
        && x_stride % 8 == 0
        && n % 8 == 0
        && out % 16 == 0
    {
        let one = sk == 1 && n > 256;
        let kernel = if one {
            Kernel::BmmTile1
        } else {
            Kernel::BmmTile
        };
        let bn = if one { 128 } else { 64 };
        let shared = if one {
            BMM_TILE1_SMEM[usize::from(wide)]
        } else {
            BMM_TILE_SMEM
        };
        launches.push(Launch {
            kernel,
            grid: [
                m.div_ceil(128) as u32,
                n.div_ceil(bn) as u32,
                1,
            ],
            block: 256,
            shared,
            args,
        });
    } else if m >= B16_ROWS_FROM {
        launches.push(Launch {
            kernel: Kernel::BmmRows,
            grid: [m.div_ceil(128) as u32, n.div_ceil(64) as u32, 1],
            block: 128,
            shared: 0,
            args,
        });
    } else {
        launches.push(Launch {
            kernel: Kernel::BmmDecode,
            grid: [m.div_ceil(16) as u32, n.div_ceil(64) as u32, sk as u32],
            block: 128,
            shared: 0,
            args,
        });
    }
    Ok(launches)
}

/// `glue.rmsnorm`'s launch for the widths the shape admits.
///
/// Upstream: `cuda_glue.zig:130  pub fn rmsnorm`.
///
/// # Errors
/// [`DsaError::ShapeMismatch`] for an unsupported width.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_launches(
    x: u64,
    x_stride: usize,
    w: u64,
    out: u64,
    o_stride: usize,
    xs: Option<u64>,
    eps: f32,
    rows: usize,
    d: usize,
) -> Result<Vec<Launch>, DsaError> {
    let (kernel, warps) = match d {
        4096 => (Kernel::RmsNorm4096, 8u32),
        1536 => (Kernel::RmsNorm1536, 4),
        512 => (Kernel::RmsNorm512, 4),
        _ => return Err(DsaError::ShapeMismatch),
    };
    Ok(vec![Launch {
        kernel,
        grid: [rows as u32, 1, 1],
        block: warps * 32,
        shared: 0,
        args: vec![
            x,
            x_stride as u64,
            w,
            out,
            o_stride as u64,
            xs.unwrap_or(0),
            f32_arg(eps),
            u64::from(xs.is_some()),
        ],
    }])
}

fn compact_kv(k: &Kernels, l: &Layer) -> bool {
    if !k.set.prompt
        || k.set.packs
        || l.rope != 0
        || l.q_lora % 8 != 0
        || !matches!(l.proj, Proj::Bf16(_))
    {
        return false;
    }
    k.set.mm && !k.set.prompt_fixed_k
}

#[allow(clippy::too_many_arguments)]
fn prepare_mode_launches(
    k: &Kernels,
    l: &Layer,
    s: &Scratch,
    x: u64,
    x_stride: usize,
    rows: usize,
    qi: bool,
    keys_only: bool,
) -> Result<Vec<Launch>, DsaError> {
    let mut out = Vec::new();
    let width = l.q_lora + l.row();
    let compact = keys_only && compact_kv(k, l);
    if compact {
        let Proj::Bf16(proj) = l.proj else {
            unreachable!("compact_kv requires bf16");
        };
        out.extend(projection_matmul_launches(
            k,
            Proj::Bf16(proj + (l.q_lora * l.dims * 2) as u64),
            x,
            x_stride,
            s.dp,
            s.mm_part,
            rows,
            l.row(),
            l.dims,
            false,
        )?);
    } else {
        out.extend(projection_matmul_launches(
            k,
            l.proj,
            x,
            x_stride,
            s.dp,
            s.mm_part,
            rows,
            width,
            l.dims,
            false,
        )?);
    }
    if !keys_only {
        out.extend(rmsnorm_launches(
            s.dp,
            width,
            l.q_norm,
            s.qr,
            l.q_lora,
            Some(s.xs_qr),
            l.eps,
            rows,
            l.q_lora,
        )?);
    }
    let kv_offset = if compact { 0 } else { l.q_lora * 2 };
    let kv_stride = if compact { l.row() } else { width };
    out.extend(rmsnorm_launches(
        s.dp + kv_offset as u64,
        kv_stride,
        l.kv_norm,
        s.lat,
        l.row(),
        Some(s.xs_lat),
        l.eps,
        rows,
        l.lw,
    )?);
    if !keys_only {
        out.extend(projection_matmul_launches(
            k,
            l.q_b,
            s.qr,
            l.q_lora,
            s.q,
            s.mm_part,
            rows,
            l.heads * l.q_head(),
            l.q_lora,
            false,
        )?);
    }
    let ix = &l.index;
    if ix.own {
        out.extend(projection_matmul_launches(
            k,
            ix.kw,
            x,
            x_stride,
            s.ikr,
            s.mm_part,
            rows,
            ix.d + ix.heads,
            l.dims,
            false,
        )?);
    }
    // glue.router when ix.own and ix.gate != 0 is a device gap; the GPU
    // indexer's gate weights are not exercised by the host-tested paths.
    if !keys_only {
        out.extend(cuda_latent::absorb_q_launches(
            k.set.mla,
            s.q,
            l.wk,
            s.qa,
            rows,
            l.heads,
            l.qk,
            l.rope,
            l.lw,
        )?);
        if qi && ix.own {
            out.extend(projection_matmul_launches(
                k,
                ix.qb,
                s.qr,
                l.q_lora,
                s.qi,
                s.mm_part,
                rows,
                ix.heads * ix.d,
                l.q_lora,
                false,
            )?);
        }
    }
    Ok(out)
}

/// Keys-only commit: `prepareMode(keys_only)` + `writeKeys`.
///
/// Upstream: `cuda_dsa_block.zig:333  pub fn commit`.
///
/// # Errors
/// The projection, norm, rope, latent and indexer refusals.
#[allow(clippy::too_many_arguments)]
pub fn commit_launches(
    k: &Kernels,
    l: &Layer,
    c: &Caches,
    s: &Scratch,
    x: u64,
    stride: usize,
    rows: usize,
    pos: u64,
    host_pos: usize,
) -> Result<Vec<Launch>, DsaError> {
    let mut out = prepare_mode_launches(k, l, s, x, stride, rows, sparse_rows(l, host_pos, rows), true)?;
    out.extend(write_keys_launches(k, l, c, s, rows, pos)?);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_snapshot_layout::Shape;

    const FLASH_PS: u64 = 13056 * 512;
    const FULL_PS: u64 = 79 * 1408 * 512 + 4096;

    fn of(launches: &[Launch], kernel: Kernel) -> Vec<&Launch> {
        launches.iter().filter(|l| l.kernel == kernel).collect()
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
            index: Index {
                kw: Proj::Bf16(0),
                gate: 0,
                ln_w: 0,
                ln_b: 0,
                ape: 0,
                qb: Proj::Bf16(0),
                heads: 32,
                d: 128,
                geom: if full {
                    Geometry {
                        pool: 1,
                        topk: 2048,
                        ..Geometry::default()
                    }
                } else {
                    Geometry::default()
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
            partials: Partials {
                po: 0x700_0000,
                pm: 0x710_0000,
                pl: 0x720_0000,
            },
            dummy: 0x730_0000,
            pools: 0x740_0000,
            ..Scratch::default()
        }
    }

    fn flash_caches() -> Caches {
        Caches {
            lc: 0x800_0000,
            ls: 0,
            ik: 0x810_0000,
            ig: 0x820_0000,
            pk: 0x830_0000,
            pk_rows: 4098,
            pt: 0x840_0000,
            ps: FLASH_PS,
            pks: 0,
        }
    }

    /// Mirrors `cuda_latent_test.zig:232  test "GLM DSA block: a window's rows from r0 rope full GLM-5.3's keys and queries at 576 wide, GLM-5.3-Flash's none"`.
    #[test]
    fn glm_dsa_block_a_window_s_rows_from_r0_rope_full_keys_and_queries_at_576_wide() {
        let r0 = 2usize;
        let s = scratch();
        for full in [false, true] {
            let k = Kernels {
                set: Set {
                    mla: full,
                    ..Set::default()
                },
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
            let launches =
                attend_launches(&k, &l, &c, &s, r0, 3, 0x850_0000, 5, 1, 3).unwrap();
            let row = if full { 576u64 } else { 512 };
            let heads = l.heads as u64;
            let lat_write = of(&launches, Kernel::LatWrite);
            assert_eq!(
                &[
                    s.lat + r0 as u64 * row * 2,
                    row,
                    c.lc,
                    0x850_0000,
                    row,
                    c.pt,
                    c.ps
                ],
                &lat_write[0].args[..7]
            );
            let ropes = of(&launches, Kernel::MlaRope);
            assert_eq!(if full { 2 } else { 0 }, ropes.len());
            if full {
                let one = f32_arg(1.0);
                let width = 2048u64 + 576;
                assert_eq!([3, 1, 1], ropes[0].grid);
                assert_eq!(
                    &[
                        s.dp + r0 as u64 * width * 2 + (2048 + 512) * 2,
                        width,
                        0,
                        s.lat + r0 as u64 * 576 * 2 + 512 * 2,
                        576,
                        0,
                        0x850_0000,
                        0x13_0000,
                        one
                    ],
                    &ropes[0].args[..9]
                );
                assert_eq!([3, 22, 1], ropes[1].grid);
                assert_eq!(32, ropes[1].block);
                assert_eq!(
                    &[
                        s.q + r0 as u64 * 22 * 256 * 2 + 192 * 2,
                        22 * 256,
                        256,
                        s.qa + r0 as u64 * 22 * 576 * 2 + 512 * 2,
                        22 * 576,
                        576,
                        0x850_0000,
                        0x13_0000,
                        one
                    ],
                    &ropes[1].args[..9]
                );
                assert_eq!(Kernel::MlaRope, launches[0].kernel);
            }
            let chunk_kernel = if full {
                Kernel::MlaChunks
            } else {
                Kernel::Chunks16
            };
            let chunks = of(&launches, chunk_kernel);
            let chunk = chunks[0];
            assert_eq!(
                [3, heads.div_ceil(16) as u32, 1],
                chunk.grid
            );
            assert_eq!(
                &[s.qa + r0 as u64 * heads * row * 2, c.lc],
                &chunk.args[..2]
            );
            assert_eq!(f32_arg(0.0625), chunk.args[11]);
            let merges = of(&launches, Kernel::Merge);
            assert_eq!(s.ol + r0 as u64 * heads * 512 * 2, merges[0].args[3]);
        }
        let mut l = layer(true);
        l.rope_inv = 0;
        let k = Kernels {
            set: Set {
                mla: true,
                ..Set::default()
            },
        };
        let res = attend_launches(
            &k,
            &l,
            &Caches::default(),
            &s,
            0,
            3,
            0x850_0000,
            5,
            1,
            3,
        );
        assert_eq!(
            Err(DsaError::Latent(LatentError::NoRopeFreqs)),
            res.map(|_| ())
        );
    }

    /// Mirrors `cuda_latent_test.zig:271  test "prefill exact: E3 boundary dense prefix keeps the full chunk's head block"`.
    #[test]
    fn prefill_exact_e3_boundary_dense_prefix_keeps_the_full_chunk_s_head_block() {
        let mut l = layer(false);
        l.dense_limit = 2051;
        l.heads = 1;
        let rows = 2048usize;
        let stride = l.heads * cuda_latent::LATENT_WIDTH * 2;
        let c = flash_caches();
        let mut s = scratch();
        let mut counts = vec![1u32; rows];
        counts[..3].fill(0);
        let mut got = vec![0xa5u8; rows * stride];
        let mut want = vec![0xd3u8; rows * stride];
        want[3 * stride..].fill(0x5a);
        s.counts = counts.as_ptr() as u64;
        s.ol = got.as_mut_ptr() as u64;
        let k = Kernels {
            set: Set {
                mla: false,
                ..Set::default()
            },
        };
        let launches = attend_launches(&k, &l, &c, &s, 0, rows, 0x850_0000, 2048, 8, 512).unwrap();
        let chunks = of(&launches, Kernel::Chunks32);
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
                f32_arg(0.0625),
                0,
                c.pt,
                c.ps
            ],
            &chunks[0].args[..15]
        );
        assert_eq!([2048, 1, 5], chunks[1].grid);
        assert_eq!(2048, chunks[1].args[8]);
        assert_eq!(s.counts, chunks[1].args[4]);
        assert_eq!(1, chunks[1].args[12]);
        let merges = of(&launches, Kernel::Merge);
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
                0
            ],
            &merges[0].args[..9]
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
                1
            ],
            &merges[1].args[..9]
        );
        // Simulate the merge kernels' writes: count-zero rows retain dense
        // bytes; every other row is sparse-overwritten.
        for m in &merges {
            let m_rows = m.args[5] as usize;
            let m_heads = m.args[6] as usize;
            let m_stride = m_heads * cuda_latent::LATENT_WIDTH * 2;
            let offset = (m.args[3] - s.ol) as usize;
            let sparse = m.args[8] != 0;
            for (r, count) in counts.iter().enumerate().take(m_rows) {
                if sparse && *count == 0 {
                    continue;
                }
                let at = offset + r * m_stride;
                got[at..at + m_stride].fill(if sparse { 0x5a } else { 0xd3 });
            }
        }
        assert_eq!(want, got);
    }

    /// Mirrors `cuda_latent_test.zig:316  test "GLM DSA block: token lists resolve pages to 576-wide rows on full GLM-5.3's padded page, Flash's 6,528 rows"`.
    #[test]
    fn glm_dsa_block_token_lists_resolve_pages_to_576_wide_rows_on_full_and_flash_pages() {
        for full in [false, true] {
            let k = Kernels {
                set: Set {
                    mla: full,
                    ..Set::default()
                },
            };
            let mut l = layer(full);
            l.dense_limit = 1; // every row sparse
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
            let launches =
                attend_launches(&k, &l, &c, &scratch(), 0, 3, 0x850_0000, 4096, 1, 3).unwrap();
            let toks = of(&launches, Kernel::OpsDsaTokens);
            assert_eq!(if full { 49_440 } else { 6_528 }, toks[0].args[6]);
            let chunk_kernel = if full {
                Kernel::MlaChunks
            } else {
                Kernel::Chunks16
            };
            let chunks = of(&launches, chunk_kernel);
            assert_eq!(if full { 4 } else { 5 }, chunks[0].grid[2]);
            assert_eq!(1, chunks[0].args[12]);
        }
        let flash = Shape::of_parts(12, 512, 128, 4, false, &[]);
        let full = Shape::of_parts(79, 576, 128, 1, false, &[]);
        assert_eq!(FLASH_PS, flash.page_bytes());
        assert_eq!(FULL_PS, full.page_bytes());
    }

    /// Mirrors `cuda_latent_test.zig:350  test "prefill exact: E4 keys-only commit slices only safe KV and never reads poisoned queries"`.
    #[test]
    fn prefill_exact_e4_keys_only_commit_slices_only_safe_kv_and_never_reads_poisoned_queries() {
        let mut l = layer(false);
        l.dense_limit = 1;
        l.proj = Proj::Bf16(0x900_0000);
        l.q_b = Proj::Bf16(0x910_0000);
        l.index.kw = Proj::Bf16(0x920_0000);
        l.index.qb = Proj::Bf16(0x930_0000);
        let c = flash_caches();
        let x = 0xa00_0000u64;
        let rows = 128usize;
        let mut s = scratch();
        s.qr = 0xdead_1000;
        s.q = 0xdead_2000;
        s.qa = 0xdead_3000;
        s.qi = 0xdead_4000;
        let poisoned = [s.qr, s.q, s.qa, s.qi];
        let expect_no_query_reads = |launches: &[Launch]| {
            for launch in launches {
                for arg in &launch.args {
                    assert!(!poisoned.contains(arg));
                }
            }
        };
        let kt = Kernels {
            set: Set {
                mla: false,
                prompt: true,
                mm: true,
                prompt_fixed_k: false,
                packs: false,
            },
        };
        let launches = commit_launches(
            &kt,
            &l,
            &c,
            &s,
            x,
            l.dims,
            rows,
            0x850_0000,
            4096,
        )
        .unwrap();
        expect_no_query_reads(&launches);
        let compact = of(&launches, Kernel::MmPrompt);
        assert_eq!(2, compact.len());
        assert_eq!([1, 8, 1], compact[0].grid);
        assert_eq!(
            &[
                x,
                l.dims as u64,
                0x900_0000 + (l.q_lora * l.dims * 2) as u64,
                0,
                s.dp,
                s.mm_part,
                0,
                rows as u64,
                l.row() as u64,
                l.dims as u64,
                1
            ],
            &compact[0].args[..11]
        );
        let Proj::Bf16(kw) = l.index.kw else {
            unreachable!();
        };
        assert_eq!(kw, compact[1].args[2]);
        let kv_norm = of(&launches, Kernel::RmsNorm512);
        assert_eq!(1, kv_norm.len());
        assert_eq!(
            &[
                s.dp,
                l.row() as u64,
                l.kv_norm,
                s.lat,
                l.row() as u64,
                s.xs_lat
            ],
            &kv_norm[0].args[..6]
        );
        assert_eq!(0, of(&launches, Kernel::RmsNorm1536).len());
        assert_eq!(0, of(&launches, Kernel::AbsorbQ).len());

        let ku = Kernels {
            set: Set {
                mla: false,
                ..Set::default()
            },
        };
        let launches = commit_launches(
            &ku,
            &l,
            &c,
            &s,
            x,
            l.dims,
            rows,
            0x850_0000,
            4096,
        )
        .unwrap();
        expect_no_query_reads(&launches);
        let full = of(&launches, Kernel::BmmTile);
        assert_eq!(2, full.len());
        let Proj::Bf16(proj) = l.proj else {
            unreachable!();
        };
        assert_eq!(proj, full[0].args[1]);
        assert_eq!(
            &[
                s.dp,
                rows as u64,
                l.dims as u64,
                (l.q_lora + l.row()) as u64,
                l.dims as u64
            ],
            &full[0].args[2..7]
        );
        let wide_norm = of(&launches, Kernel::RmsNorm512);
        assert_eq!(1, wide_norm.len());
        assert_eq!(
            &[
                s.dp + (l.q_lora * 2) as u64,
                (l.q_lora + l.row()) as u64,
                l.kv_norm,
                s.lat,
                l.row() as u64,
                s.xs_lat
            ],
            &wide_norm[0].args[..6]
        );
        assert_eq!(0, of(&launches, Kernel::RmsNorm1536).len());
        assert_eq!(0, of(&launches, Kernel::AbsorbQ).len());
    }

    /// Port-added: covers the sparse indexer geometry checks and the sparse update launch shapes.
    #[test]
    fn port_added_sparse_geometry_and_index_update_launch_shapes() {
        let flash = Geometry::default();
        assert_eq!(2051, flash.width());
        assert_eq!(Ok(()), flash.check());
        let full = Geometry {
            pool: 1,
            topk: 2048,
            rope: 64,
            inv: 0x1000,
        };
        assert_eq!(2048, full.width());
        assert_eq!(Ok(()), full.check());
        for bad in [
            Geometry {
                pool: 2,
                ..Geometry::default()
            },
            Geometry {
                rope: 64,
                ..Geometry::default()
            },
            Geometry {
                topk: 0,
                ..Geometry::default()
            },
        ] {
            assert_eq!(Err(DsaError::IndexShape), bad.check());
        }
        for g in [flash, full] {
            let launches = index_update_launches(
                0x100,
                160,
                0x200,
                0x300,
                0x400,
                0x500,
                0x600,
                0x700,
                0x800,
                Table::default(),
                0x900,
                64,
                &g,
            )
            .unwrap();
            assert_eq!(2, launches.len());
            assert_eq!(64, launches[0].grid[0]);
            assert_eq!((64 / g.pool + 2) as u32, launches[1].grid[0]);
            assert_eq!(g.rope as u64, launches[0].args[9]);
            assert_eq!(g.pool as u64, launches[1].args[8]);
        }
        let err = index_update_launches(
            0,
            160,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            Table::default(),
            0,
            64,
            &Geometry {
                pool: 2,
                ..Geometry::default()
            },
        );
        assert_eq!(Err(DsaError::IndexShape), err.map(|_| ()));
    }
}
