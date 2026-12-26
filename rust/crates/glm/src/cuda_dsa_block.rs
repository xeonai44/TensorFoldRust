//! GLM-5.3-Flash's DSA block on CUDA, a rank's latent-path share (the Python
//! family's `dsa_block`) to an fp32 partial.
//!
//! Port of the host launch surface of `zig/src/families/glm/cuda_dsa_block.zig`
//! (336 lines): `Index`/`Layer`/`Caches`/`Scratch`/`Kernels`, `attend`,
//! `denseAttention`, the cache write/rope/index-update path, `prepareMode` and
//! `commit` over the safe launch recorder. Device profiling/host-KV branches
//! stay gaps.

use crate::cuda_capture::{Function, Ops, Seen};
use crate::cuda_glue::{self, GlueError, Set};
use crate::cuda_latent::{self, LatentError, Partials, RopeRows, Table};
use crate::cuda_proj::{self, Proj};
use crate::cuda_sparse::{self, Geometry as SparseGeometry, Scratch as SparseScratch};

/// A prompt chunk's rows one dense latent attention call takes
/// (`geometry.MLA_PROMPT_ATT_ROWS`).
pub const PROMPT_ATT_ROWS: usize = 512;

/// The indexer's weights, replicated.
///
/// Upstream: `cuda_dsa_block.zig:17  pub const Index`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Index {
    pub kw: Proj,
    /// GLM-5.3-Flash's pool gate (0: pools of 1, keys as written).
    pub gate: u64,
    pub ln_w: u64,
    pub ln_b: u64,
    pub ape: u64,
    pub qb: Proj,
    pub heads: usize,
    pub d: usize,
    pub geom: SparseGeometry,
    /// False: a shared layer (full GLM-5.3) attends the token lists its indexed
    /// layer left in Scratch.
    pub own: bool,
    /// Full GLM-5.3: each sequence's token lists at its own rows.
    pub apart: bool,
}

impl Default for Index {
    fn default() -> Index {
        Index {
            kw: Proj::Bf16(0),
            gate: 0,
            ln_w: 0,
            ln_b: 0,
            ape: 0,
            qb: Proj::Bf16(0),
            heads: 32,
            d: 128,
            geom: SparseGeometry::default(),
            own: true,
            apart: false,
        }
    }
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

impl Default for Layer {
    fn default() -> Layer {
        Layer {
            proj: Proj::Bf16(0),
            q_norm: 0,
            kv_norm: 0,
            q_b: Proj::Bf16(0),
            wk: 0,
            wv: 0,
            o: Proj::Bf16(0),
            index: Index::default(),
            heads: 32,
            qk: 256,
            dv: 256,
            lw: 512,
            q_lora: 1536,
            dims: 6144,
            eps: 1e-5,
            dense_limit: 1 << 20,
            rope: 0,
            rope_inv: 0,
        }
    }
}

impl Layer {
    /// A latent cache row and an absorbed q row: the latent, then the roped
    /// key columns (512 or 576).
    #[must_use]
    pub fn row(&self) -> usize {
        self.lw + self.rope
    }

    /// A q head's columns from q_b: qk latent-path dims, then the roped ones.
    #[must_use]
    pub fn q_head(&self) -> usize {
        self.qk + self.rope
    }

    /// The softmax scale: 1 / sqrt(qk + rope), 1 / 16 on both.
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

/// The block's scratch for up to `rows` rows.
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
    pub select: SparseScratch,
    pub tokens: u64,
    pub counts: u64,
    pub mm_part: u64,
    pub at: u64,
}

/// The kernels: the captured Triton set and `glm_ops`.
///
/// Upstream: `cuda_dsa_block.zig:106  pub const Kernels`.
#[derive(Clone)]
pub struct Kernels<'a> {
    pub set: Set<'a>,
    pub ops: Ops,
}

/// The block's refusals (latent shape/rope, glue/projection error, sparse
/// index shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DsaError {
    Latent(LatentError),
    Glue(GlueError),
    Sparse(cuda_sparse::IndexShape),
}

impl std::fmt::Display for DsaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DsaError::Latent(e) => e.fmt(f),
            DsaError::Glue(e) => e.fmt(f),
            DsaError::Sparse(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for DsaError {}

impl From<LatentError> for DsaError {
    fn from(e: LatentError) -> DsaError {
        DsaError::Latent(e)
    }
}

impl From<GlueError> for DsaError {
    fn from(e: GlueError) -> DsaError {
        DsaError::Glue(e)
    }
}

impl From<cuda_sparse::IndexShape> for DsaError {
    fn from(e: cuda_sparse::IndexShape) -> DsaError {
        DsaError::Sparse(e)
    }
}

/// Whether a sequence at `host_pos` has rows past the dense limit among its
/// next `rows` (the sparse pass).
///
/// Upstream: `cuda_dsa_block.zig:135  pub fn sparseRows`.
#[must_use]
pub fn sparse_rows(l: &Layer, host_pos: usize, rows: usize) -> bool {
    // host_pos + rows - 1 >= dense_limit (no underflow when rows == 0)
    host_pos + rows > l.dense_limit
}

/// A cache's tables: latent rows `t`, and pooled keys `tk`.
///
/// Upstream: `cuda_dsa_block.zig:280  fn tables`.
///
/// # Errors
/// [`LatentError::LatentShape`] when pages are not whole latent rows apart.
fn tables(l: &Layer, c: &Caches) -> Result<(Table, Table), LatentError> {
    let rb = (l.row() * 2) as u64;
    if c.ps % rb != 0 {
        return Err(LatentError::LatentShape);
    }
    let page_rows = c.ps / rb;
    let t = Table {
        pt: c.pt,
        ps: c.ps,
        page_rows,
    };
    let tk = Table {
        pt: c.pt,
        ps: if c.pks != 0 { c.pks } else { c.ps },
        page_rows,
    };
    Ok((t, tk))
}

/// The latent rows into the cache at `pos`; a roped row's key columns roped
/// first (`k_pe` from dp, at pos + r).
///
/// Upstream: `cuda_dsa_block.zig:299  fn writeLatent`.
///
/// # Errors
/// The rope/latent refusals.
#[allow(clippy::too_many_arguments)]
fn write_latent(
    set: &Set<'_>,
    l: &Layer,
    c: &Caches,
    s: &Scratch,
    t: Table,
    pos: u64,
    rows: usize,
) -> Result<(), DsaError> {
    if l.rope != 0 {
        let kpe = RopeRows {
            x: s.dp + ((l.q_lora + l.lw) * 2) as u64,
            x_row: l.q_lora + l.row(),
            x_head: 0,
            out: s.lat + (l.lw * 2) as u64,
            o_row: l.row(),
            o_head: 0,
        };
        cuda_latent::rope(set, kpe, rows, 1, pos, l.rope_inv)?;
    }
    cuda_latent::latent_write_format(
        set,
        s.lat,
        l.row(),
        c.lc,
        c.ls,
        t,
        pos,
        rows,
        l.row(),
    )?;
    Ok(())
}

/// A roped row's queries: each head's rope dims of q (past qk) roped at
/// pos + r into qa past the latent.
///
/// Upstream: `cuda_dsa_block.zig:309  fn ropeQueries`.
///
/// # Errors
/// The rope refusals.
#[allow(clippy::too_many_arguments)]
fn rope_queries(
    set: &Set<'_>,
    l: &Layer,
    s: &Scratch,
    rows: usize,
    pos: u64,
) -> Result<(), DsaError> {
    if l.rope == 0 {
        return Ok(());
    }
    let q = RopeRows {
        x: s.q + (l.qk * 2) as u64,
        x_row: l.heads * l.q_head(),
        x_head: l.q_head(),
        out: s.qa + (l.lw * 2) as u64,
        o_row: l.heads * l.row(),
        o_head: l.row(),
    };
    cuda_latent::rope(set, q, rows, l.heads, pos, l.rope_inv)?;
    Ok(())
}

/// `writeKeys`: latent write, then the indexer's update when this layer owns
/// its indexer.
///
/// Upstream: `cuda_dsa_block.zig:283  fn writeKeys`.
#[allow(clippy::too_many_arguments)]
fn write_keys(
    k: &Kernels<'_>,
    l: &Layer,
    c: &Caches,
    s: &Scratch,
    rows: usize,
    pos: u64,
) -> Result<(), DsaError> {
    let set = &k.set;
    let ix = &l.index;
    let kw_rows = ix.d + ix.heads;
    let (t, tk) = tables(l, c)?;
    write_latent(set, l, c, s, t, pos, rows)?;
    if !ix.own {
        return Ok(());
    }
    cuda_sparse::index_update(
        set,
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
        ix.geom,
    )?;
    Ok(())
}

/// `forward.dense_attention`: latent.attention in `part_rows`-row blocks,
/// each at its first row's position.
///
/// Upstream: `cuda_dsa_block.zig:262  fn denseAttention`.
#[allow(clippy::too_many_arguments)]
fn dense_attention(
    k: &Kernels<'_>,
    l: &Layer,
    c: &Caches,
    s: &Scratch,
    pos: u64,
    rows: usize,
    nch: usize,
    part_rows: usize,
    scale: f32,
    hb: usize,
) -> Result<(), DsaError> {
    let set = &k.set;
    let mut r0 = 0usize;
    while r0 < rows {
        let n = part_rows.min(rows - r0);
        let mut at = pos;
        if r0 > 0 {
            let mut args = crate::cuda_capture::Args::new();
            args.add64(pos)
                .add_i32(r0 as i32)
                .add64(s.at);
            let add: Function = k.ops.function("tf_glm_add_i32");
            set.launch(add, [1, 1, 1], 32, 0, &args);
            at = s.at;
        }
        let qa = s.qa + (r0 * l.heads * l.row() * 2) as u64;
        cuda_latent::attention_format(
            set,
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
            s.ol + (r0 * l.heads * l.lw * 2) as u64,
            s.dummy,
            n,
            l.heads,
            l.row(),
            nch,
            scale,
            hb,
        )?;
        r0 += part_rows;
    }
    Ok(())
}

/// One sequence's rows `r0..r0 + rows` at `pos`: latent and index keys
/// written, dense then sparse attention into `s.ol`.
///
/// Upstream: `cuda_dsa_block.zig:176  pub fn attend`.
///
/// # Errors
/// Any latent/rope/sparse/index refusal.
#[allow(clippy::too_many_arguments)]
pub fn attend(
    k: &Kernels<'_>,
    l: &Layer,
    c: &Caches,
    s: &Scratch,
    r0: usize,
    rows: usize,
    pos: u64,
    host_pos: usize,
    nch: usize,
    part_rows: usize,
) -> Result<(), DsaError> {
    let set = &k.set;
    let ix = &l.index;
    let kw_rows = ix.d + ix.heads;
    let mut v = *s;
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
    write_keys(k, l, c, &v, rows, pos)?;
    rope_queries(set, l, &v, rows, pos)?;
    let (t, tk) = tables(l, c)?;
    let scale = l.scale();
    if host_pos < l.dense_limit {
        let dense_rows = rows.min(l.dense_limit - host_pos);
        dense_attention(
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
        )?;
    }
    if sparse_rows(l, host_pos, rows) {
        if ix.own {
            cuda_sparse::select_tokens_profile(
                set,
                &k.ops,
                v.qi,
                v.ikr + (ix.d * 2) as u64,
                kw_rows,
                c.pk,
                tk,
                pos,
                host_pos,
                rows,
                ix.heads,
                ix.d,
                ix.geom,
                c.pk_rows.saturating_sub(2),
                v.select,
                v.tokens,
                v.counts,
            )?;
        }
        cuda_latent::sparse_attention_format(
            set,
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
        )?;
    }
    Ok(())
}

/// Whether a keys-only commit can slice the tiled K reduction (`compactKv`).
///
/// Upstream: `cuda_dsa_block.zig:164  fn compactKv`.
#[must_use]
pub fn compact_kv(set: &Set<'_>, l: &Layer) -> bool {
    if !set.prompt
        || set.packs.is_some()
        || l.rope != 0
        || l.q_lora % 8 != 0
        || crate::cuda_proj::bf16_ptr(l.proj).is_none()
    {
        return false;
    }
    match set.mm {
        Some(mk) => !mk.prompt_fixed_k,
        None => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn projection_matmul(
    set: &Set<'_>,
    w: Proj,
    x: u64,
    x_stride: usize,
    out: u64,
    part: u64,
    m: usize,
    n: usize,
    k: usize,
    wide: bool,
) -> Result<(), DsaError> {
    cuda_proj::matmul(set, w, x, x_stride, out, part, m, n, k, wide)?;
    Ok(())
}

/// Keys-only commits keep KV and index keys; compact KV uses the same tiled K
/// reduction.
///
/// Upstream: `cuda_dsa_block.zig:141  fn prepareMode`.
#[allow(clippy::too_many_arguments)]
fn prepare_mode(
    set: &Set<'_>,
    l: &Layer,
    s: &Scratch,
    x: u64,
    x_stride: usize,
    rows: usize,
    qi: bool,
    keys_only: bool,
) -> Result<(), DsaError> {
    let width = l.q_lora + l.row();
    let compact = keys_only && compact_kv(set, l);
    if compact {
        let w = crate::cuda_proj::bf16_ptr(l.proj).expect("compact requires bf16")
            + (l.q_lora * l.dims * 2) as u64;
        projection_matmul(
            set,
            Proj::Bf16(w),
            x,
            x_stride,
            s.dp,
            s.mm_part,
            rows,
            l.row(),
            l.dims,
            false,
        )?;
    } else {
        projection_matmul(
            set,
            l.proj,
            x,
            x_stride,
            s.dp,
            s.mm_part,
            rows,
            width,
            l.dims,
            false,
        )?;
    }
    if !keys_only {
        cuda_glue::rmsnorm(
            set,
            s.dp,
            width,
            l.q_norm,
            s.qr,
            l.q_lora,
            Some(s.xs_qr),
            l.eps,
            rows,
            l.q_lora,
        )?;
    }
    let kv_offset: u64 = if compact { 0 } else { (l.q_lora * 2) as u64 };
    let kv_stride = if compact { l.row() } else { width };
    cuda_glue::rmsnorm(
        set,
        s.dp + kv_offset,
        kv_stride,
        l.kv_norm,
        s.lat,
        l.row(),
        Some(s.xs_lat),
        l.eps,
        rows,
        l.lw,
    )?;
    if !keys_only {
        projection_matmul(
            set,
            l.q_b,
            s.qr,
            l.q_lora,
            s.q,
            s.mm_part,
            rows,
            l.heads * l.q_head(),
            l.q_lora,
            false,
        )?;
    }
    let ix = l.index;
    if ix.own {
        projection_matmul(
            set,
            ix.kw,
            x,
            x_stride,
            s.ikr,
            s.mm_part,
            rows,
            ix.d + ix.heads,
            l.dims,
            false,
        )?;
    }
    if ix.own && ix.gate != 0 {
        cuda_glue::router(
            set,
            x,
            x_stride,
            ix.gate,
            s.igr,
            s.router_part,
            rows,
            l.dims,
            ix.d,
        )?;
    }
    if !keys_only {
        cuda_latent::absorb_q(
            set,
            s.q,
            l.wk,
            s.qa,
            rows,
            l.heads,
            l.qk,
            l.rope,
            l.lw,
        )?;
        if qi && ix.own {
            projection_matmul(
                set,
                ix.qb,
                s.qr,
                l.q_lora,
                s.qi,
                s.mm_part,
                rows,
                ix.heads * ix.d,
                l.q_lora,
                false,
            )?;
        }
    }
    Ok(())
}

/// Row-by-row preparation (projections, norms, q_b, indexer, absorbed query).
///
/// Upstream: `cuda_dsa_block.zig:140  pub fn prepare` / `:144 prepareProfile`.
///
/// # Errors
/// Any projection/glue/latent refusal.
#[allow(clippy::too_many_arguments)]
pub fn prepare(
    set: &Set<'_>,
    l: &Layer,
    s: &Scratch,
    x: u64,
    x_stride: usize,
    rows: usize,
    qi: bool,
) -> Result<(), DsaError> {
    prepare_mode(set, l, s, x, x_stride, rows, qi, false)
}

/// Latent/index cache writes only: query projections and attention are unread
/// on this path.
///
/// Upstream: `cuda_dsa_block.zig:333  pub fn commit`.
///
/// # Errors
/// Any projection/glue/latent/sparse refusal.
#[allow(clippy::too_many_arguments)]
pub fn commit(
    k: &Kernels<'_>,
    l: &Layer,
    c: &Caches,
    s: &Scratch,
    x: u64,
    stride: usize,
    rows: usize,
    pos: u64,
    host_pos: usize,
) -> Result<(), DsaError> {
    prepare_mode(
        &k.set,
        l,
        s,
        x,
        stride,
        rows,
        sparse_rows(l, host_pos, rows),
        true,
    )?;
    write_keys(k, l, c, s, rows, pos)?;
    Ok(())
}

/// `forward.out_proj`'s fill for the DSA block.
///
/// Upstream: `cuda_dsa_block.zig:114  pub fn fill`.
///
/// # Errors
/// Any projection refusal.
pub fn fill(
    set: &Set<'_>,
    l: &Layer,
    s: &Scratch,
    lo: usize,
    hi: usize,
    out: u64,
) -> Result<(), DsaError> {
    let w = l.heads * l.dv;
    projection_matmul(
        set,
        l.o,
        s.vn + (lo * w * 2) as u64,
        w,
        out,
        s.mm_part,
        hi - lo,
        l.dims,
        w,
        true,
    )
}

/// The block up to its out_proj (`fill(k.set, ...)` is the caller's).
///
/// Upstream: `cuda_dsa_block.zig:121  pub fn body`.
///
/// # Errors
/// Any prepare/attend/latent refusal.
#[allow(clippy::too_many_arguments)]
pub fn body(
    k: &Kernels<'_>,
    l: &Layer,
    c: &Caches,
    s: &Scratch,
    x: u64,
    x_stride: usize,
    rows: usize,
    pos: u64,
    host_pos: usize,
    nch: usize,
    part_rows: usize,
) -> Result<(), DsaError> {
    let set = &k.set;
    prepare_mode(
        set,
        l,
        s,
        x,
        x_stride,
        rows,
        sparse_rows(l, host_pos, rows),
        false,
    )?;
    attend(k, l, c, s, 0, rows, pos, host_pos, nch, part_rows)?;
    cuda_latent::expand_v(set, s.ol, l.wv, s.vn, rows, l.heads, l.dv, l.lw)?;
    Ok(())
}

/// Unused import bridge for the fake `Seen` view in tests.
#[allow(dead_code)]
fn _seen(_: &Seen) {}
