//! Ripple's attention on CUDA (group 10, dim 128): prompt grid/admission and
//! the tree-attention global decode plan.
//!
//! Port of the host planning of `zig/src/families/ricursive/cuda_attn.zig`
//! (`Window`, `Pages`, `sliding`, `global`, `check`, `config`, `planBytes`,
//! `plan`, `planRow`, `stagePlan`, `commitRows`, `scratchBytes`, `DecodeArgs`,
//! `admit`, `admitRows`, `groupsOf`, `oneWarp`, `GlobalDecode.bytes`). Device
//! kernels and CUDA graph capture need a driver and are not part of this slice.

use crate::cuda_prep::{Dim3, Pages};

pub const HEAD_DIM: usize = 128;
/// Query heads a block: Ripple's group 10 is no multiple of the shared prompt's 4.
pub const HEADS_A_BLOCK: usize = 2;
/// Eight warps, each 16 rows of one head: 64 rows a block.
pub const ROWS_A_BLOCK: usize = 16 * (8 / HEADS_A_BLOCK);
/// window_attention.zig's prompt_smem: eight staging slots of 32 keys at head dim 128.
pub const PROMPT_SMEM: u32 = 8 * 32 * 16 * 16;
/// Global layers' heads: 80 query heads over 8 key heads (group 10).
pub const GLOBAL_HEADS: usize = 80;
pub const GLOBAL_KV_HEADS: usize = 8;
/// tree_attention.zig's key group span and slice items.
const TREE_SPAN: usize = 512;
const TREE_SLICES: usize = 4;
const TREE_SLICE_ITEMS: usize = 1024;

/// A sliding layer: keys `(pos - window, pos]` of a ring holding key p at row
/// `p % ring` (prompt and decode).
///
/// Upstream: `cuda_attn.zig:36  pub fn sliding`.
#[must_use]
pub fn sliding(h: usize, hk: usize, window: usize, ring: usize, scale: f32) -> Window {
    Window {
        h,
        hk,
        d: HEAD_DIM,
        win: window,
        ring,
        scale,
        pg: None,
    }
}

/// A global layer's prompt rows: every key up to the row's own, linear (key p at
/// row p) or in pages.
///
/// Upstream: `cuda_attn.zig:41  pub fn global`.
#[must_use]
pub fn global(h: usize, hk: usize, scale: f32, pg: Option<Pages>) -> Window {
    Window {
        h,
        hk,
        d: HEAD_DIM,
        win: 0,
        ring: 0,
        scale,
        pg,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub h: usize,
    pub hk: usize,
    pub d: usize,
    pub win: usize,
    pub ring: usize,
    pub scale: f32,
    pub pg: Option<Pages>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnConfig {
    pub grid: Dim3,
    pub block: Dim3,
    pub shared: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowError {
    WindowShape,
}

impl std::fmt::Display for WindowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WindowShape")
    }
}

impl std::error::Error for WindowError {}

/// A ring holds every key a call's rows see: it never wraps in the call, or it
/// takes the window and the rows.
fn ring_holds(w: &Window, p0: usize, n: usize) -> bool {
    if w.ring == 0 || p0 + n <= w.ring {
        return true;
    }
    w.win > 0 && w.win - 1 + n <= w.ring
}

/// The shapes the two-heads-a-block kernels take; the shared prompt's checks
/// plus the ring's.
///
/// Upstream: `cuda_attn.zig:52  pub fn check`.
///
/// # Errors
/// [`WindowError::WindowShape`].
pub fn check(w: &Window, p0: usize, n: usize) -> Result<(), WindowError> {
    if w.d != HEAD_DIM
        || w.hk == 0
        || w.h % w.hk != 0
        || (w.h / w.hk) % HEADS_A_BLOCK != 0
    {
        return Err(WindowError::WindowShape);
    }
    if p0 + n > i32::MAX as usize
        || w.win > i32::MAX as usize
        || w.ring > i32::MAX as usize
    {
        return Err(WindowError::WindowShape);
    }
    if let Some(pg) = w.pg {
        if w.win != 0 || w.ring != 0 || pg.tokens == 0 || pg.page_elems > i64::MAX as usize {
            return Err(WindowError::WindowShape);
        }
    }
    if !ring_holds(w, p0, n) {
        return Err(WindowError::WindowShape);
    }
    Ok(())
}

/// The launch: `(rows / 64) x (key heads x head pairs)` blocks of 256 threads,
/// 64 KiB of staged keys.
///
/// Upstream: `cuda_attn.zig:63  pub fn config`.
#[must_use]
pub fn config(w: &Window, n: usize) -> AttnConfig {
    let pairs = w.h / w.hk / HEADS_A_BLOCK;
    AttnConfig {
        grid: Dim3 {
            x: n.div_ceil(ROWS_A_BLOCK) as u32,
            y: (w.hk * pairs) as u32,
            z: 1,
        },
        block: Dim3 { x: 256, y: 1, z: 1 },
        shared: PROMPT_SMEM,
    }
}

/// A call's plan for tree_attention, int32 row_stream `[m]`, streams `[m, 4]`,
/// depths `[m]`, then int64 offs `[m, 2]`.
///
/// Upstream: `cuda_attn.zig:89  fn planBytes`.
#[must_use]
pub fn plan_bytes(max_rows: usize) -> usize {
    max_rows * (6 * 4 + 2 * 8)
}

fn write_i32(buf: &mut [u8], index: usize, v: i32) {
    buf[index * 4..index * 4 + 4].copy_from_slice(&v.to_le_bytes());
}

fn write_i64(buf: &mut [u8], offset: usize, index: usize, v: i64) {
    let at = offset + index * 8;
    buf[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

/// Row r its own stream (and its call table row), `committed` keys from the
/// pages, depth 0; K, V from `origin`.
///
/// Upstream: `cuda_attn.zig:96  fn planRow`.
pub fn plan_row(
    buf: &mut [u8],
    max_rows: usize,
    r: usize,
    committed: usize,
    k_off: i64,
    v_off: i64,
) {
    write_i32(buf, r, r as i32);
    let base = max_rows + 4 * r;
    write_i32(buf, base, r as i32);
    write_i32(buf, base + 1, 1);
    write_i32(buf, base + 2, committed as i32);
    write_i32(buf, base + 3, 0);
    write_i32(buf, 5 * max_rows + r, 0);
    let off = 24 * max_rows;
    write_i64(buf, off, 2 * r, k_off);
    write_i64(buf, off, 2 * r + 1, v_off);
}

/// Row r its own stream: committed keys `0..pos + r` from the pages, depth 0
/// (no path keys); K, V from `origin`.
///
/// Upstream: `cuda_attn.zig:96  fn plan`.
pub fn plan(buf: &mut [u8], max_rows: usize, pos: usize, rows: usize, k_off: i64, v_off: i64) {
    for r in 0..rows {
        plan_row(buf, max_rows, r, pos + r + 1, k_off, v_off);
    }
}

/// Every row's fixed fields, staged once: its own stream and table row, K at
/// the pool, V `v_off` past it, committed 0.
///
/// Upstream: `cuda_attn.zig:104  fn stagePlan`.
pub fn stage_plan(buf: &mut [u8], max_rows: usize, v_off: i64) {
    for r in 0..max_rows {
        plan_row(buf, max_rows, r, 0, 0, v_off);
    }
}

/// Row r's committed keys (`pos[r] + 1`) into the staged plan; returns the
/// streams' bytes to upload, 16 a row.
///
/// Upstream: `cuda_attn.zig:109  fn commitRows`.
pub fn commit_rows<'a>(buf: &'a mut [u8], max_rows: usize, pos: &[usize]) -> &'a [u8] {
    for (r, &p) in pos.iter().enumerate() {
        write_i32(buf, max_rows + 4 * r + 2, (p + 1) as i32);
    }
    let start = 4 * max_rows;
    &buf[start..start + 16 * pos.len()]
}

/// tree_attention's fp32 partials for `max_rows` rows over keys to `context`:
/// o, max, sum by group, then slices.
///
/// Upstream: `cuda_attn.zig:118  pub fn scratchBytes`.
#[must_use]
pub fn scratch_bytes(max_rows: usize, context: usize) -> usize {
    tree_scratch_bytes(
        max_rows,
        GLOBAL_HEADS,
        GLOBAL_KV_HEADS,
        tree_groups(context),
        HEAD_DIM,
    )
}

/// Groups a row with `keys` committed and path keys needs.
#[must_use]
pub fn tree_groups(keys: usize) -> usize {
    keys.div_ceil(TREE_SPAN)
}

/// tree_attention's fp32 partials for `rows` rows' `h` heads (`hk` key heads)
/// in `ng` groups: o, max, sum; then slice partials.
#[must_use]
pub fn tree_scratch_bytes(rows: usize, h: usize, hk: usize, ng: usize, dim: usize) -> usize {
    (rows * h * ng + TREE_SLICE_ITEMS * TREE_SLICES * (h / hk)) * (dim + 2) * 4
}

/// Global decode's arguments: q `[rows, 80, 128]`, row r at pos + r over keys
/// 0..pos + r of `pages` -> out.
///
/// Upstream: `cuda_attn.zig:218  pub const DecodeArgs`.
#[derive(Clone, Copy, Debug)]
pub struct DecodeArgs {
    pub q: u64,
    pub kc: u64,
    pub vc: u64,
    pub out: u64,
    pub pos: usize,
    pub rows: usize,
    pub pages: Pages,
    pub scale: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlobalError {
    GlobalShape,
}

impl std::fmt::Display for GlobalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GlobalShape")
    }
}

impl std::error::Error for GlobalError {}

/// The calls the plan takes: at most init's rows, keys to its context, pages of
/// whole int32 positions.
///
/// Upstream: `cuda_attn.zig:221  pub fn admit`.
///
/// # Errors
/// [`GlobalError::GlobalShape`].
pub fn admit(max_rows: usize, context: usize, a: &DecodeArgs) -> Result<(), GlobalError> {
    if a.rows > max_rows || a.pos > context || a.rows > context - a.pos {
        return Err(GlobalError::GlobalShape);
    }
    let pg = a.pages;
    if pg.tokens == 0
        || pg.tokens > i32::MAX as usize
        || pg.page_elems == 0
        || pg.page_elems > i64::MAX as usize
    {
        return Err(GlobalError::GlobalShape);
    }
    Ok(())
}

/// The device bytes init allocates: the partials and the plan.
///
/// Upstream: `cuda_attn.zig:125  GlobalDecode.bytes`.
#[must_use]
pub fn global_decode_bytes(max_rows: usize, context: usize) -> usize {
    scratch_bytes(max_rows, context) + plan_bytes(max_rows).div_ceil(256) * 256
}

/// The rounds the plan takes: 1 to init's rows, each position within its
/// context, V offsets of int64 elements.
///
/// Upstream: `cuda_attn.zig:263  pub fn admitRows`.
///
/// # Errors
/// [`GlobalError::GlobalShape`].
pub fn admit_rows(
    max_rows: usize,
    context: usize,
    pos: &[usize],
    v_off: usize,
) -> Result<(), GlobalError> {
    if pos.is_empty() || pos.len() > max_rows || v_off > i64::MAX as usize {
        return Err(GlobalError::GlobalShape);
    }
    for &p in pos {
        if p >= context {
            return Err(GlobalError::GlobalShape);
        }
    }
    Ok(())
}

/// The groups a call's partials are strided by: those of its row with the most
/// keys.
///
/// Upstream: `cuda_attn.zig:272  pub fn groupsOf`.
#[must_use]
pub fn groups_of(pos: &[usize]) -> usize {
    let mut most: usize = 0;
    for &p in pos {
        most = most.max(p + 1);
    }
    tree_groups(most)
}

/// tree_attention.zig's choice for a call: one-warp blocks (true) or four-warp
/// blocks, by rows, groups and key heads.
///
/// Upstream: `cuda_attn.zig:280  pub fn oneWarp`.
#[must_use]
pub fn one_warp(sms: usize, rows: usize, ng: usize) -> bool {
    sms > 0 && rows * ng * GLOBAL_KV_HEADS <= TREE_SLICE_ITEMS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ri32(buf: &[u8], i: usize) -> i32 {
        i32::from_le_bytes(buf[i * 4..i * 4 + 4].try_into().unwrap())
    }

    fn ri64(buf: &[u8], off: usize, i: usize) -> i64 {
        let at = off + i * 8;
        i64::from_le_bytes(buf[at..at + 8].try_into().unwrap())
    }

    /// Upstream: `cuda_attn.zig:264  test "Ripple's prompt grid: 64 rows a block, five head pairs of each of 8 key heads"`.
    #[test]
    fn ripples_prompt_grid_64_rows_a_block_five_head_pairs_of_each_of_8_key_heads() {
        let w = sliding(80, 8, 1024, 3072, 0.08838835);
        for (n, x) in [(2048u32, 32u32), (1000, 16), (333, 6), (1, 1)] {
            let cfg = config(&w, n as usize);
            assert_eq!(x, cfg.grid.x);
            assert_eq!(cfg.grid.y, 40);
            assert_eq!(cfg.block.x, 256);
            assert_eq!(cfg.shared, 65536);
        }
    }

    /// Upstream: `cuda_attn.zig:276  test "the ring takes the window and a 2,048-row chunk past its wrap; a longer chunk or a short ring is refused"`.
    #[test]
    fn the_ring_takes_the_window_and_a_2048_row_chunk_past_its_wrap_a_longer_chunk_or_a_short_ring_is_refused()
    {
        let w = sliding(80, 8, 1024, 3072, 0.08838835);
        check(&w, 8216, 2048).unwrap();
        check(&w, 0, 3072).unwrap();
        assert_eq!(check(&w, 8216, 2050), Err(WindowError::WindowShape));
        assert_eq!(
            check(&sliding(80, 8, 1024, 3000, 0.08838835), 8216, 2048),
            Err(WindowError::WindowShape)
        );
        check(&global(80, 8, 0.08838835, None), 6000, 2048).unwrap();
        let mut every = global(80, 8, 0.08838835, None);
        every.ring = 4096;
        assert_eq!(
            check(&every, 4000, 200),
            Err(WindowError::WindowShape)
        );
    }

    /// Upstream: `cuda_attn.zig:289  test "shapes the kernel does not take are refused"`.
    #[test]
    fn shapes_the_kernel_does_not_take_are_refused() {
        assert_eq!(
            check(&sliding(72, 8, 1024, 3072, 1.0), 0, 16),
            Err(WindowError::WindowShape)
        );
        let mut wide = sliding(80, 8, 1024, 3072, 1.0);
        wide.d = 256;
        assert_eq!(check(&wide, 0, 16), Err(WindowError::WindowShape));
        let mut pg = sliding(80, 8, 1024, 3072, 1.0);
        pg.pg = Some(Pages::new(0, 2 * 512 * 8 * 128, 512));
        assert_eq!(check(&pg, 0, 16), Err(WindowError::WindowShape));
        check(
            &global(80, 8, 1.0, Some(Pages::new(0, 2 * 512 * 8 * 128, 512))),
            6000,
            2048,
        )
        .unwrap();
    }

    /// Upstream: `cuda_attn.zig:301  test "global decode plan: each row its own stream, committed to its own key, no path keys"`.
    #[test]
    fn global_decode_plan_each_row_its_own_stream_committed_to_its_own_key_no_path_keys() {
        let mut buf = vec![0xeeu8; plan_bytes(4)];
        plan(&mut buf, 4, 510, 3, 0, 2048);
        for r in 0..3 {
            let ri = r as i32;
            assert_eq!(ri32(&buf, r), ri);
            assert_eq!(
                [
                    ri32(&buf, 4 + 4 * r),
                    ri32(&buf, 5 + 4 * r),
                    ri32(&buf, 6 + 4 * r),
                    ri32(&buf, 7 + 4 * r)
                ],
                [ri, 1, 511 + ri, 0]
            );
            assert_eq!(ri32(&buf, 20 + r), 0);
            assert_eq!(ri64(&buf, 96, 2 * r), 0);
            assert_eq!(ri64(&buf, 96, 2 * r + 1), 2048);
        }
        assert_eq!(ri32(&buf, 3), -0x11111112);
    }

    /// Upstream: `cuda_attn.zig:318  test "global decode takes 1 to 16 rows to the context, and pages of whole positions"`.
    #[test]
    fn global_decode_takes_1_to_16_rows_to_the_context_and_pages_of_whole_positions() {
        let pg = Pages::new(0, 2 * 512 * 8 * 128, 512);
        let at = |pos, rows, p| DecodeArgs {
            q: 0,
            kc: 0,
            vc: 0,
            out: 0,
            pos,
            rows,
            pages: p,
            scale: 0.08838835,
        };
        admit(16, 131072, &at(131056, 16, pg)).unwrap();
        admit(16, 131072, &at(0, 1, pg)).unwrap();
        assert_eq!(
            admit(16, 131072, &at(131057, 16, pg)),
            Err(GlobalError::GlobalShape)
        );
        assert_eq!(
            admit(16, 131072, &at(200000, 1, pg)),
            Err(GlobalError::GlobalShape)
        );
        assert_eq!(
            admit(16, 131072, &at(0, 17, pg)),
            Err(GlobalError::GlobalShape)
        );
        let mut none = pg;
        none.tokens = 0;
        assert_eq!(
            admit(16, 131072, &at(0, 1, none)),
            Err(GlobalError::GlobalShape)
        );
    }

    /// Upstream: `cuda_attn.zig:336  test "global decode rows: each row its own stream and call table row, committed to its own position"`.
    #[test]
    fn global_decode_rows_each_row_its_own_stream_and_call_table_row_committed_to_its_own_position()
    {
        let mut buf = vec![0xeeu8; plan_bytes(4)];
        let pos = [4095usize, 511, 3071];
        for (r, &p) in pos.iter().enumerate() {
            plan_row(&mut buf, 4, r, p + 1, 0, 4608);
        }
        for (r, &p) in pos.iter().enumerate() {
            let ri = r as i32;
            assert_eq!(ri32(&buf, r), ri);
            assert_eq!(
                [
                    ri32(&buf, 4 + 4 * r),
                    ri32(&buf, 5 + 4 * r),
                    ri32(&buf, 6 + 4 * r),
                    ri32(&buf, 7 + 4 * r)
                ],
                [ri, 1, (p + 1) as i32, 0]
            );
            assert_eq!(ri64(&buf, 96, 2 * r + 1), 4608);
        }
        let mut one = vec![0xeeu8; plan_bytes(4)];
        plan(&mut one, 4, 510, 3, 0, 4608);
        let mut rows = vec![0xeeu8; plan_bytes(4)];
        for r in 0..3 {
            plan_row(&mut rows, 4, r, 510 + r + 1, 0, 4608);
        }
        assert_eq!(one, rows);
        assert_eq!(groups_of(&pos), 8); // 4,096 keys: 8 groups of 512
        assert_eq!(groups_of(&[4096]), 9);
    }

    /// Upstream: `cuda_attn.zig:358  test "staged plan: fixed fields once, a round's committed keys its only upload, B1's per-row plan for its rows"`.
    #[test]
    fn staged_plan_fixed_fields_once_a_rounds_committed_keys_its_only_upload_b1s_per_row_plan_for_its_rows()
    {
        let mut staged = vec![0xeeu8; plan_bytes(4)];
        stage_plan(&mut staged, 4, 4608);
        let first = [4095usize, 511, 3071];
        let _ = commit_rows(&mut staged, 4, &first);
        let pos = [7usize, 3072];
        let up = commit_rows(&mut staged, 4, &pos).to_vec();
        assert_eq!(up.len(), 2 * 16);
        assert_eq!(&staged[16..16 + 32], &up[..]);
        let mut b1 = vec![0xeeu8; plan_bytes(4)];
        for r in 0..4 {
            plan_row(&mut b1, 4, r, 0, 0, 4608);
        }
        for (r, &p) in pos.iter().enumerate() {
            plan_row(&mut b1, 4, r, p + 1, 0, 4608);
        }
        plan_row(&mut b1, 4, 2, 3072, 0, 4608);
        assert_eq!(b1, staged);
    }

    /// Upstream: `cuda_attn.zig:377  test "a graph's key groups: the context's, at least any round's; their partials fit init's scratch"`.
    #[test]
    fn a_graphs_key_groups_the_contexts_at_least_any_rounds_their_partials_fit_inits_scratch() {
        assert_eq!(tree_groups(8192), 16);
        assert_eq!(tree_groups(32768), 64);
        assert!(groups_of(&[8191, 0]) <= tree_groups(8192));
        // the last slice sum's end matches scratch_bytes
        assert_eq!(
            scratch_bytes(48, 8192),
            tree_scratch_bytes(48, GLOBAL_HEADS, GLOBAL_KV_HEADS, 16, HEAD_DIM)
        );
    }

    /// Upstream: `cuda_attn.zig:386  test "global decode rows: 1 to init's rows, each position within the context"`.
    #[test]
    fn global_decode_rows_1_to_inits_rows_each_position_within_the_context() {
        admit_rows(16, 131072, &[131071, 0, 70000], 512 * 1024 * 256).unwrap();
        assert_eq!(
            admit_rows(16, 131072, &[131072], 0),
            Err(GlobalError::GlobalShape)
        );
        assert_eq!(
            admit_rows(2, 131072, &[1, 2, 3], 0),
            Err(GlobalError::GlobalShape)
        );
        assert_eq!(
            admit_rows(2, 131072, &[], 0),
            Err(GlobalError::GlobalShape)
        );
        assert!(!one_warp(0, 1, 1));
        assert!(one_warp(1, 1, 1));
        assert!(!one_warp(1, 2, 65));
    }

    /// Upstream: `cuda_attn.zig:394  test "global decode scratch: 16 rows' partials over 131,072 keys (256 groups), then the slices"`.
    #[test]
    fn global_decode_scratch_16_rows_partials_over_131072_keys_256_groups_then_the_slices() {
        assert_eq!(
            scratch_bytes(16, 131072),
            (16 * 80 * 256 + 1024 * 4 * 10) * 130 * 4
        );
        assert_eq!(scratch_bytes(16, 131072), 191_692_800);
        assert_eq!(
            global_decode_bytes(16, 131072),
            191_692_800 + plan_bytes(16).div_ceil(256) * 256
        );
    }
}
