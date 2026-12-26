//! GLM-5.3-Flash's DSA indexer on CUDA (the Python family's sparse): each row
//! keeps its best 512 4-token pools.
//!
//! Port of the host-visible surface of `zig/src/families/glm/cuda_sparse.zig`
//! (lines 1-236): the sizing rules, `indexUpdate`, `poolBucket`,
//! `scoreColumns`, `headScale` and `selectTokensProfile`'s host launch
//! sequence over the safe recorder. NCCL split and device modules stay gaps.

use crate::cuda_capture::{Args, Function, Ops};
use crate::cuda_glue::Set;
use crate::cuda_latent::{LatentError, Table};

/// sparse.POOL, TOPK_POOLS, SELECT_LIST, SCORE_LOOP_FROM, SCORE_LOOP;
/// geometry.MLA_SELECT_ROWS.
pub const POOL: usize = 4;
pub const TOPK_POOLS: usize = 512;
pub const SELECT_LIST: usize = 1024;
pub const SCORE_LOOP_FROM: usize = 64;
pub const SCORE_LOOP: usize = 32;
pub const SELECT_ROWS: usize = 512;
/// A row's token list: the 512 pools' tokens, then the incomplete pool's up to
/// 3.
pub const WIDTH: usize = TOPK_POOLS * POOL + POOL - 1;

/// The indexer's shape: rows a pooled key sums (1: keys as written), pools a
/// row keeps, roped dims (`inv` [rope / 2]).
///
/// Upstream: `cuda_sparse.zig:18  pub const Geometry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub pool: usize,
    pub topk: usize,
    pub rope: usize,
    pub inv: u64,
}

impl Default for Geometry {
    fn default() -> Geometry {
        Geometry {
            pool: POOL,
            topk: TOPK_POOLS,
            rope: 0,
            inv: 0,
        }
    }
}

impl Geometry {
    /// A row's token list: its pools' tokens, then the incomplete pool's up to
    /// `pool - 1`.
    ///
    /// Upstream: `cuda_sparse.zig:28  pub fn width`.
    #[must_use]
    pub fn width(&self) -> usize {
        self.topk * self.pool + self.pool - 1
    }

    /// The kernels' cases: pools of 4 (gated) or 1, rope on whole lanes' pairs
    /// (a multiple of 4) with its frequencies.
    ///
    /// Upstream: `cuda_sparse.zig:33  pub fn check`.
    ///
    /// # Errors
    /// `IndexShape` for another shape.
    pub fn check(&self) -> Result<(), IndexShape> {
        if (self.pool != POOL && self.pool != 1)
            || self.topk == 0
            || self.rope % 4 != 0
            || self.rope > 128
            || (self.rope > 0) != (self.inv != 0)
        {
            return Err(IndexShape);
        }
        Ok(())
    }
}

/// `error.IndexShape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexShape;

impl std::fmt::Display for IndexShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("IndexShape")
    }
}

impl std::error::Error for IndexShape {}

/// Upstream: `cuda_sparse.zig:40  fn cdiv`.
fn cdiv(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

/// At most `wide_rows` rows over `wide_pools` pools or more: 1,024 threads a
/// row, the same bytes.
pub const WIDE_ROWS: usize = 48;
const WIDE_POOLS: usize = 4096;

fn wide_select(rows: usize, np: usize) -> bool {
    rows <= WIDE_ROWS && np >= WIDE_POOLS
}

/// `glm_index_decode.cuh`'s sizes.
pub const DSEL_SPAN: usize = 4096;
pub const DSEL_SCAN_THREADS: usize = 256;
pub const DSEL_CAP: usize = 4096;
pub const DSEL_MERGE_THREADS: usize = 1024;
/// The floor's aim, for speed only.
pub const DSEL_TARGET: usize = 2048;

/// The bytes of a decode select's gt and eq bit words for `rows` rows at `np`
/// pools.
///
/// Upstream: `cuda_sparse.zig:60  pub fn bitsBytes`.
#[must_use]
pub fn bits_bytes(rows: usize, np: usize) -> usize {
    rows * 2 * cdiv(np, 32) * 4
}

/// `tf_glm_dsel_scan`'s grid for `rows` rows from `host_pos`.
///
/// Upstream: `cuda_sparse.zig:65  pub fn dselScanCtas`.
#[must_use]
pub fn dsel_scan_ctas(host_pos: usize, rows: usize, np: usize, g: Geometry) -> usize {
    let last = np.min(((host_pos + rows) / g.pool).max(g.topk));
    if last <= DSEL_CAP {
        0
    } else {
        cdiv(last, DSEL_SPAN)
    }
}

/// `sparse.index_update`: the window's LayerNormed (and roped) index keys and
/// gates into ik, ig; completed pools into pk.
///
/// Upstream: `cuda_sparse.zig:99  pub fn indexUpdate`.
///
/// # Errors
/// `IndexShape` from `Geometry::check`.
#[allow(clippy::too_many_arguments)]
pub fn index_update(
    set: &Set<'_>,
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
    g: Geometry,
) -> Result<(), IndexShape> {
    g.check()?;
    let mut a = Args::new();
    a.add64(k_raw)
        .add_i64(k_stride as i64)
        .add64(gate)
        .add64(ln_w)
        .add64(ln_b)
        .add64(ik)
        .add64(ig)
        .add64(pos)
        .add_f32(1e-6)
        .add_i32(g.rope as i32)
        .add64(g.inv);
    set.launch(
        set.glue.index_write,
        [rows as u32, 1, 1],
        32,
        0,
        &a,
    );
    let mut b = Args::new();
    b.add64(ik)
        .add64(ig)
        .add64(ape)
        .add64(pk)
        .add64(pos)
        .add_i64(rows as i64)
        .add64(t.pt)
        .add_i64(t.ps as i64)
        .add_i32(g.pool as i32);
    set.launch(
        set.glue.pool_keys,
        [(rows / g.pool + 2) as u32, 1, 1],
        32,
        0,
        &b,
    );
    Ok(())
}

/// `sparse.pool_bucket`: visible pools for rows pos .. pos + rows - 1, a power
/// of two (at least 1024), at most `np_max`.
///
/// Upstream: `cuda_sparse.zig:110  pub fn poolBucket`.
#[must_use]
pub fn pool_bucket(pos: usize, rows: usize, np_max: usize, g: Geometry) -> usize {
    let visible = (pos + rows) / g.pool + 1;
    np_max.min(1024usize.max(visible.next_power_of_two()))
}

/// `sparse.score_columns`: the pool columns selection reads (the last row's
/// complete pools, at least topk).
///
/// Upstream: `cuda_sparse.zig:116  pub fn scoreColumns`.
#[must_use]
pub fn score_columns(pos: usize, rows: usize, np_max: usize, g: Geometry) -> usize {
    np_max.min(g.topk.max((pos + rows) / g.pool))
}

/// `select_tokens`' 1/sqrt(heads) head-weight scale.
///
/// Upstream: `cuda_sparse.zig:121  pub fn headScale`.
#[must_use]
pub fn head_scale(heads: usize) -> f32 {
    if heads == 32 {
        (1.0 / 5.656_854_249_492_381f64) as f32
    } else {
        (1.0 / (heads as f64).sqrt()) as f32
    }
}

/// The scratch of one `selectTokens`.
///
/// Upstream: `cuda_sparse.zig:128  pub const Scratch`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scratch {
    pub scores: u64,
    pub ls: u64,
    pub li: u64,
    pub pools: u64,
    pub at: u64,
    /// The rows of decode select bit words `ls` also holds.
    pub bits_rows: usize,
}

/// Whether rank 0 splits a prompt chunk's indexer rows at `start`.
///
/// Upstream: `cuda_sparse.zig:141  pub fn splitAt`.
#[must_use]
pub fn split_at(start: usize, from: usize, world: usize) -> bool {
    from > 0 && world > 1 && start >= from
}

/// `sparse.select_tokens`: rows' tokens (i32 [rows][width], ascending, -1
/// padded; on pages their rows); 0 if dense.
///
/// Upstream: `cuda_sparse.zig:146  pub fn selectTokens`.
///
/// # Errors
/// `LatentError::LatentShape` for a bad indexer width.
#[allow(clippy::too_many_arguments)]
pub fn select_tokens(
    set: &Set<'_>,
    ops: &Ops,
    qi: u64,
    wts: u64,
    w_stride: usize,
    pk: u64,
    t: Table,
    pos: u64,
    host_pos: usize,
    rows: usize,
    heads: usize,
    d: usize,
    g: Geometry,
    np_max_cap: usize,
    s: Scratch,
    tokens: u64,
    counts: u64,
) -> Result<(), LatentError> {
    select_tokens_profile(
        set,
        ops,
        qi,
        wts,
        w_stride,
        pk,
        t,
        pos,
        host_pos,
        rows,
        heads,
        d,
        g,
        np_max_cap,
        s,
        tokens,
        counts,
    )
}

/// `select_tokens` with the host launch sequence (the split/profiling hooks
/// stay device gaps).
///
/// Upstream: `cuda_sparse.zig:151  pub fn selectTokensProfile`.
///
/// # Errors
/// `LatentError::LatentShape` for an indexer width other than 128 or over 32
/// heads, or a bad geometry.
#[allow(clippy::too_many_arguments)]
pub fn select_tokens_profile(
    set: &Set<'_>,
    ops: &Ops,
    qi: u64,
    wts: u64,
    w_stride: usize,
    pk: u64,
    t: Table,
    pos: u64,
    host_pos: usize,
    rows: usize,
    heads: usize,
    d: usize,
    g: Geometry,
    np_max_cap: usize,
    s: Scratch,
    tokens: u64,
    counts: u64,
) -> Result<(), LatentError> {
    if g.check().is_err() || d != 128 || heads > 32 {
        return Err(LatentError::LatentShape);
    }
    let np_max = pool_bucket(host_pos, rows, np_max_cap, g);
    let b = rows.min(SELECT_ROWS);
    let loop_: usize = if rows >= SCORE_LOOP_FROM { SCORE_LOOP } else { 1 };
    let add: Function = ops.function("tf_glm_add_i32");
    let mut a = 0usize;
    while a < rows {
        let n = b.min(rows - a);
        let mut at = pos;
        if a > 0 {
            let mut args = Args::new();
            args.add64(pos).add_i32(a as i32).add64(s.at);
            set.launch(add, [1, 1, 1], 32, 0, &args);
            at = s.at;
        }
        let nb = cdiv(score_columns(host_pos + a, n, np_max, g), 64);
        let scale = (d as f64).powf(-0.5) as f32;
        let mut sa = Args::new();
        sa.add64(qi + (a * heads * d * 2) as u64)
            .add64(wts + (a * w_stride * 2) as u64)
            .add_i64(w_stride as i64)
            .add64(pk)
            .add64(s.scores)
            .add64(at)
            .add_i64(np_max as i64)
            .add_i64(nb as i64)
            .add_f32(scale)
            .add_f32(head_scale(heads))
            .add_i64(heads as i64)
            .add_i32(loop_ as i32)
            .add64(t.pt)
            .add_i64(t.ps as i64)
            .add_i32(g.pool as i32)
            .add_i32(g.rope as i32)
            .add64(g.inv);
        set.launch(
            set.glue.scores,
            [n as u32, cdiv(nb, loop_) as u32, 1],
            128,
            0,
            &sa,
        );
        let wide = wide_select(n, np_max);
        let mut sel = Args::new();
        sel.add64(s.scores)
            .add64(s.pools + (a * g.topk * 8) as u64)
            .add_i64(np_max as i64)
            .add64(at)
            .add_i32(g.topk as i32)
            .add_i32(g.pool as i32);
        if wide {
            set.launch(
                set.glue.select_rows_wide,
                [n as u32, 1, 1],
                1024,
                0,
                &sel,
            );
        } else {
            set.launch(set.glue.select_rows, [n as u32, 1, 1], 128, 0, &sel);
        }
        a += b;
    }
    let assemble = ops.function("tf_glm_dsa_tokens");
    let mut args = Args::new();
    args.add64(s.pools)
        .add64(pos)
        .add_i32(g.topk as i32)
        .add64(tokens)
        .add64(counts)
        .add64(t.pt)
        .add_i64(t.page_rows as i64)
        .add_i32(g.pool as i32);
    set.launch(assemble, [rows as u32, 1, 1], 256, 0, &args);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_sparse.zig:245  test "sparse.py's sizing rules"`.
    #[test]
    fn sparse_pys_sizing_rules() {
        assert_eq!(1024, pool_bucket(100, 1, 1 << 20, Geometry::default()));
        assert_eq!(2048, pool_bucket(5000, 1, 1 << 20, Geometry::default()));
        assert_eq!(
            512,
            score_columns(100, 1, 1024, Geometry::default())
        );
        assert_eq!(
            1250,
            score_columns(5000, 1, 2048, Geometry::default())
        );
        assert_eq!(2051, WIDTH);
        assert_eq!(WIDTH, Geometry::default().width());
        assert_eq!(
            (1.0 / 5.656_854_249_492_381f64) as f32,
            head_scale(32)
        );
    }

    /// Mirrors `cuda_sparse.zig:261  test "GLM index: a decode select's scan covers the last row's pools in spans, and none when the merge takes rows whole"`.
    #[test]
    fn glm_index_a_decode_selects_scan_covers_the_last_rows_pools_in_spans() {
        assert_eq!(
            53,
            dsel_scan_ctas(864_256 - 16, 16, 216_080, Geometry::default())
        );
        assert_eq!(
            8,
            dsel_scan_ctas(131_072 - 1, 1, 65_536, Geometry::default())
        );
        assert_eq!(
            0,
            dsel_scan_ctas(4 * 4096 - 1, 1, 8192, Geometry::default())
        );
        assert_eq!(
            2,
            dsel_scan_ctas(4 * 4096 + 3, 1, 8192, Geometry::default())
        );
        assert_eq!(0, dsel_scan_ctas(100, 1, 4096, Geometry::default()));
        assert_eq!(0, DSEL_SPAN % (32 * (DSEL_SCAN_THREADS / 32)));
        assert_eq!(16 * 2 * 6753 * 4, bits_bytes(16, 216_080));
    }

    /// Mirrors `cuda_sparse.zig:277  test "GLM index: rank 0 splits a prompt chunk's indexer rows from TF_GLM_INDEX_SPLIT's position on, over two ranks or more"`.
    #[test]
    fn glm_index_rank_0_splits_a_prompt_chunks_indexer_rows() {
        assert!(!split_at(65536, 0, 3));
        assert!(split_at(65536, 65536, 3));
        assert!(!split_at(63488, 65536, 3));
        assert!(!split_at(65536, 65536, 1));
        assert!(!split_at(0, 32768, 2));
        assert!(!split_at(28672, 32768, 2));
        assert!(split_at(32768, 32768, 2));
    }

    /// Mirrors `cuda_sparse.zig:287  test "GLM index geometry: full GLM-5.3's pools of 1 score every key, keep 2,048 and list them with no tail"`.
    #[test]
    fn glm_index_geometry_full_glm53_pools_of_1_score_every_key() {
        let full = Geometry {
            pool: 1,
            topk: 2048,
            rope: 64,
            inv: 0x1000,
        };
        full.check().unwrap();
        assert_eq!(2048, full.width());
        assert_eq!(8192, pool_bucket(5000, 1, 1 << 20, full));
        assert_eq!(2048, score_columns(100, 1, 1 << 20, full));
        assert_eq!(5001, score_columns(5000, 1, 8192, full));
        assert_eq!(2, dsel_scan_ctas(4097, 1, 8192, full));
        assert_eq!(0, dsel_scan_ctas(4095, 1, 8192, full));
        Geometry::default().check().unwrap();
    }
}
