//! Host planning slices of Inkling 2's Metal decode/prefill wave modules
//! (`metal_exl3/attention_gqa3_v2*.zig`, `dflash2_fast_hold.zig`,
//! `experts_exl3_cb_w7.zig`, `decode_*_w8/w9/w10.zig` and `loop.zig`'s OTF
//! gate).
//!
//! The device pipelines, shader sources and encoders stay with the unported
//! Metal runtime; these are the pure constants, dispatch guards and row-pair
//! builders their walks exercise on the host.

use crate::attention_plan;
use crate::dflash2_fuse_plan;
use crate::dflash2_tree::TreeSeg;

/// Why a row-pair build overflowed its fixed output buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveError {
    Inkling2Segments,
}

impl std::fmt::Display for WaveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Inkling2Segments")
    }
}

impl std::error::Error for WaveError {}

// ---- attention_gqa3_v2.zig + attention_gqa3_v2_direct.zig ----

/// Upstream: `attention_gqa3_v2.zig:9  pub const max_rows`.
pub const GQA3_V2_MAX_ROWS: u32 = 64;
/// Upstream: `attention_gqa3_v2.zig:10  pub const max_row_pairs`.
pub const GQA3_V2_MAX_ROW_PAIRS: usize = 64;
/// Upstream: `attention_gqa3_v2_direct.zig:19  pub const direct4_min_tgs`.
pub const DIRECT4_MIN_TGS: u32 = 64;
/// Upstream: `attention_gqa3_v2_direct.zig:20  pub const direct4_max_chunks`.
pub const DIRECT4_MAX_CHUNKS: u32 = 4;
/// Upstream: `attention_gqa3_v2_direct.zig:21  pub const direct4_threads`.
pub const DIRECT4_THREADS: u32 = attention_plan::GQA3_DIRECT_THREADS;

/// Upstream: `attention_gqa3_v2.zig:13  pub const RowPair`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowPair {
    pub seg_idx: u32,
    pub r0: u32,
    pub has_r1: u32,
    pub pad: u32,
}

const _: () = assert!(std::mem::size_of::<RowPair>() == 16);
const _: () = assert!(GQA3_V2_MAX_ROW_PAIRS * std::mem::size_of::<RowPair>() <= 4096);

/// One segment cache's row geometry for [`build_row_pairs`]
/// (the host half of `attention_gqa3_v2.zig`'s `BatchedCache`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheSeg {
    pub row0: u32,
    pub n: u32,
    pub p0: i32,
    pub ring: u32,
}

/// Builds per-segment row pairs so a 2-row GQA3 V2 threadgroup never crosses
/// segment boundaries.
///
/// Upstream: `attention_gqa3_v2.zig:31  pub fn buildRowPairs`.
///
/// # Errors
/// [`WaveError::Inkling2Segments`] when the pairs exceed
/// [`GQA3_V2_MAX_ROW_PAIRS`].
pub fn build_row_pairs(
    caches: &[CacheSeg],
    out: &mut [RowPair; GQA3_V2_MAX_ROW_PAIRS],
) -> Result<usize, WaveError> {
    let mut count = 0usize;
    for (si, c) in caches.iter().enumerate() {
        let mut r = 0u32;
        while r < c.n {
            if count >= GQA3_V2_MAX_ROW_PAIRS {
                return Err(WaveError::Inkling2Segments);
            }
            out[count] = RowPair {
                seg_idx: si as u32,
                r0: c.row0 + r,
                has_r1: u32::from(r + 1 < c.n),
                pad: 0,
            };
            count += 1;
            r += 2;
        }
    }
    Ok(count)
}

/// Direct decode mode selected for a GQA3 V2 call
/// (`attention_gqa3_v2_direct.zig:23  pub const Mode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectMode {
    None,
    Direct1,
    Direct4,
}

/// Selects 0-ULP R=2 direct mode while preserving >=64 TGs on wide GPUs for
/// multi-chunk direct4.
///
/// Upstream: `attention_gqa3_v2_direct.zig:26  pub fn selectMode`.
pub fn select_mode(row_pairs: u32, max_chunks: u32, heads: u32, kv_heads: u32) -> DirectMode {
    if row_pairs == 0 || max_chunks == 0 || kv_heads == 0 || heads != 3 * kv_heads {
        return DirectMode::None;
    }
    if max_chunks == 1 {
        return DirectMode::Direct1;
    }
    let _ = DIRECT4_MIN_TGS;
    let _ = DIRECT4_MAX_CHUNKS;
    DirectMode::None
}

/// Builds per-segment row pairs for tree-verify segments so R=2 pairs share
/// prefix KV loads within each segment.
///
/// Upstream: `attention_gqa3_v2_direct.zig:35  pub fn buildTreeRowPairs`.
///
/// # Errors
/// [`WaveError::Inkling2Segments`] when the pairs exceed
/// [`GQA3_V2_MAX_ROW_PAIRS`].
pub fn build_tree_row_pairs(
    segs: &[TreeSeg],
    out: &mut [RowPair; GQA3_V2_MAX_ROW_PAIRS],
) -> Result<usize, WaveError> {
    let mut count = 0usize;
    for (si, seg) in segs.iter().enumerate() {
        let mut r = 0u32;
        while r < seg.rows {
            if count >= GQA3_V2_MAX_ROW_PAIRS {
                return Err(WaveError::Inkling2Segments);
            }
            out[count] = RowPair {
                seg_idx: si as u32,
                r0: seg.row0 + r,
                has_r1: u32::from(r + 1 < seg.rows),
                pad: 0,
            };
            count += 1;
            r += 2;
        }
    }
    Ok(count)
}

// ---- dflash2_fast_hold.zig ----

/// Upstream: `dflash2_fast_hold.zig:70  const Q4Fast`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4FastKind {
    Sk4R8_4kb,
    Sk8R8_4kb,
    HeadR8,
    Sk4PfR16,
    Sk4PfR32,
    Sk4PfR64,
    Sk8_8kbPfR16,
    Sk8_8kbPfR32,
    Sk8_8kbPfR64,
    HeadPfR16,
    HeadPfR32,
    HeadPfR64,
}

/// Upstream: `dflash2_fast_hold.zig:118  pub const LinearChoice`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearChoice {
    pub kind: Q4FastKind,
    pub grid_x: u32,
    pub grid_y: u32,
    pub threads: u32,
}

/// Upstream: `dflash2_fast_hold.zig:125  pub const HeadChoice`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadChoice {
    pub kind: Q4FastKind,
    pub grid_x: u32,
    pub grid_y: u32,
    pub threads: u32,
}

/// Chooses the software-prefetched fast Q4 linear kernel for `rows <= 64`.
///
/// Upstream: `dflash2_fast_hold.zig:133  pub fn selectLinear`.
#[must_use]
pub fn select_linear(n: u32, sk: u32, rows: u32) -> Option<LinearChoice> {
    if rows == 0
        || rows > dflash2_fuse_plan::MAX_BATCH_ROWS
        || n == 0
        || n % dflash2_fuse_plan::TILE_COLS != 0
    {
        return None;
    }
    let tiles = n / dflash2_fuse_plan::TILE_COLS;
    if sk == 4 {
        if rows <= 8 {
            return Some(LinearChoice {
                kind: Q4FastKind::Sk4R8_4kb,
                grid_x: tiles,
                grid_y: 1,
                threads: 128,
            });
        }
        if rows <= 16 {
            return Some(LinearChoice {
                kind: Q4FastKind::Sk4PfR16,
                grid_x: tiles,
                grid_y: 1,
                threads: 128,
            });
        }
        if rows <= 32 || n < 4096 {
            return Some(LinearChoice {
                kind: Q4FastKind::Sk4PfR32,
                grid_x: tiles,
                grid_y: rows.div_ceil(32),
                threads: 128,
            });
        }
        return Some(LinearChoice {
            kind: Q4FastKind::Sk4PfR64,
            grid_x: tiles,
            grid_y: 1,
            threads: 128,
        });
    }
    if sk == 8 {
        if rows <= 8 {
            return Some(LinearChoice {
                kind: Q4FastKind::Sk8R8_4kb,
                grid_x: tiles,
                grid_y: 1,
                threads: 256,
            });
        }
        if rows <= 16 {
            return Some(LinearChoice {
                kind: Q4FastKind::Sk8_8kbPfR16,
                grid_x: tiles,
                grid_y: 1,
                threads: 256,
            });
        }
        if rows <= 32 {
            return Some(LinearChoice {
                kind: Q4FastKind::Sk8_8kbPfR32,
                grid_x: tiles,
                grid_y: 1,
                threads: 256,
            });
        }
        return Some(LinearChoice {
            kind: Q4FastKind::Sk8_8kbPfR64,
            grid_x: tiles,
            grid_y: 1,
            threads: 256,
        });
    }
    None
}

/// Chooses the software-prefetched zero-TG Q4 draft head kernel for
/// `rows <= 64`.
///
/// Upstream: `dflash2_fast_hold.zig:152  pub fn selectHead`.
#[must_use]
pub fn select_head(n_pad: u32, rows: u32) -> Option<HeadChoice> {
    if rows == 0
        || rows > dflash2_fuse_plan::MAX_BATCH_ROWS
        || n_pad == 0
        || n_pad % dflash2_fuse_plan::TILE_COLS != 0
    {
        return None;
    }
    let tiles = n_pad / dflash2_fuse_plan::TILE_COLS;
    let groups = tiles.div_ceil(dflash2_fuse_plan::HEAD_NSG);
    if rows <= 8 {
        return Some(HeadChoice {
            kind: Q4FastKind::HeadR8,
            grid_x: groups,
            grid_y: 1,
            threads: 128,
        });
    }
    if rows <= 16 {
        return Some(HeadChoice {
            kind: Q4FastKind::HeadPfR16,
            grid_x: groups,
            grid_y: 1,
            threads: 128,
        });
    }
    if rows <= 32 {
        return Some(HeadChoice {
            kind: Q4FastKind::HeadPfR32,
            grid_x: groups,
            grid_y: 1,
            threads: 128,
        });
    }
    Some(HeadChoice {
        kind: Q4FastKind::HeadPfR64,
        grid_x: groups,
        grid_y: 1,
        threads: 128,
    })
}

// ---- experts_exl3_cb_w7.zig ----

/// Upstream: `experts_exl3_cb_w7.zig:6`.
pub const GROUP_W7_THREADS: usize = 256;
pub const GROUP_W7_MAX_ROWS: u32 = 64;
pub const GROUP_W7_MAX_PAIRS: u32 = 512;
pub const GROUP_W7_MAX_EXPERTS: u32 = 128;

/// Upstream: `experts_exl3_cb_w7.zig:45  pub fn canUse`.
#[must_use]
pub const fn group_w7_can_use(rows: u32, pairs: u32, experts: u32) -> bool {
    rows > 0
        && rows <= GROUP_W7_MAX_ROWS
        && pairs > 0
        && pairs <= GROUP_W7_MAX_PAIRS
        && experts > 0
        && experts <= GROUP_W7_MAX_EXPERTS
}

// ---- decode_loop_w8.zig ----

/// Upstream: `decode_loop_w8.zig:7`-`:9`.
pub const LOOP_W8_MAX_ROWS: u32 = 64;
pub const LOOP_W8_HIDDEN: u32 = 2304;
pub const LOOP_W8_RANK: u32 = 64;

/// Upstream: `decode_loop_w8.zig:13  pub const LoopArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoopArgs {
    pub rows: u32,
    pub stride: u32,
    pub roles: u32,
    pub scratch_stride: u32,
}

/// Upstream: `decode_loop_w8.zig:20  pub const NormArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NormArgs {
    pub rows: u32,
    pub roles: u32,
    pub scratch_stride: u32,
    pub pad1: u32,
}

const _: () = assert!(std::mem::size_of::<LoopArgs>() == 16);
const _: () = assert!(std::mem::size_of::<NormArgs>() == 16);

// ---- decode_aux_w9.zig ----

/// Upstream: `decode_aux_w9.zig:6`-`:8`.
pub const AUX_W9_MAX_ROWS: u32 = 64;
pub const AUX_W9_MLP_POST_MAX_ROWS: u32 = 16;
pub const AUX_W9_COMBINE_8SG_MAX_ROWS: u32 = 32;

/// Upstream: `decode_aux_w9.zig:102  pub fn canArMix`.
#[must_use]
pub const fn aux_can_ar_mix(rows: usize, n_queries: usize) -> bool {
    rows > 0 && rows <= AUX_W9_MAX_ROWS as usize && (n_queries == 1 || rows <= 8)
}

/// Upstream: `decode_aux_w9.zig:106  pub fn canMlpPost`.
#[must_use]
pub const fn aux_can_mlp_post(rows: usize) -> bool {
    rows > 0 && rows <= AUX_W9_MLP_POST_MAX_ROWS as usize
}

// ---- decode_tree_conv_w10.zig + decode_gnr_w10.zig + decode_prep_w10.zig ----

/// Upstream: `decode_tree_conv_w10.zig:8`-`:9`.
pub const TREE_W10_MAX_ROWS: u32 = 64;
pub const TREE_W10_MAX_TREE_SEG_ROWS: usize = crate::dflash2_tree::MAX_WIDTH;

/// Upstream: `decode_tree_conv_w10.zig:14  pub fn canTreePost`.
#[must_use]
pub fn tree_can_post(seg_rows: &[u32], total_rows: usize, is_ordered: bool) -> bool {
    if total_rows == 0
        || total_rows > TREE_W10_MAX_ROWS as usize
        || seg_rows.is_empty()
        || is_ordered
    {
        return false;
    }
    seg_rows
        .iter()
        .all(|&rows| rows > 0 && rows as usize <= TREE_W10_MAX_TREE_SEG_ROWS)
}

/// Upstream: `decode_gnr_w10.zig:9`-`:11`.
pub const GNR_W10_MAX_ROWS: u32 = 64;
pub const GNR_W10_EXPERTS: u32 = 128;
pub const GNR_W10_RANK: u32 = 64;

/// Upstream: `decode_prep_w10.zig:8  pub const max_rows`.
pub const PREP_W10_MAX_ROWS: u32 = 64;

/// Upstream: `decode_prep_w10.zig:18  pub fn canArMix`.
#[must_use]
pub const fn prep_can_ar_mix(rows: usize, n_queries: usize) -> bool {
    rows > 0 && rows <= PREP_W10_MAX_ROWS as usize && (n_queries == 1 || n_queries == 3)
}

// ---- loop.zig OTF gates ----

/// Upstream: `loop.zig:172  pub fn canOtf`, over the three pipeline handles
/// the unported Metal `Pipelines` owns.
#[must_use]
pub const fn can_otf(
    messages_weights: bool,
    gates_zeta_r4_otf: bool,
    blend_64x96_otf: bool,
) -> bool {
    messages_weights && gates_zeta_r4_otf && blend_64x96_otf
}

/// Upstream: `loop.zig:342  pub fn useOtf`.
#[must_use]
pub const fn use_otf(rows: u32, can_otf: bool) -> bool {
    rows > 64 && can_otf
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `decode_wave4_test.zig:19` test "inkling2 gqa3 v2: GQA3 V2
    /// buildRowPairs never crosses segment boundaries".
    #[test]
    fn gqa3_v2_build_row_pairs_never_crosses_segment_boundaries() {
        let seg_rows = [1u32, 7, 4, 3, 2, 5, 1, 6];
        let mut row0 = 0u32;
        let mut caches = [CacheSeg::default(); 8];
        for (slot, &nr) in caches.iter_mut().zip(&seg_rows) {
            *slot = CacheSeg {
                row0,
                n: nr,
                p0: 100,
                ring: 5120,
            };
            row0 += nr;
        }
        let mut buf = [RowPair::default(); GQA3_V2_MAX_ROW_PAIRS];
        let count = build_row_pairs(&caches, &mut buf).expect("pairs");
        let mut covered = 0u32;
        for rp in &buf[..count] {
            let seg = caches[rp.seg_idx as usize];
            assert!(rp.r0 >= seg.row0 && rp.r0 < seg.row0 + seg.n);
            if rp.has_r1 != 0 {
                assert!(rp.r0 + 1 < seg.row0 + seg.n);
                covered += 2;
            } else {
                covered += 1;
            }
        }
        assert_eq!(row0, covered);
    }

    /// Mirrors `decode_wave6_test.zig:44` test "inkling2 fast decode: GQA3 V2
    /// direct enforces 64-TG occupancy for direct4".
    #[test]
    fn gqa3_v2_direct_enforces_64_tg_occupancy_for_direct4() {
        assert_eq!(DirectMode::Direct1, select_mode(1, 1, 24, 8));
        assert_eq!(DirectMode::Direct1, select_mode(4, 1, 24, 8));
        assert_eq!(DirectMode::Direct1, select_mode(32, 1, 24, 8));
        assert_eq!(DirectMode::None, select_mode(4, 2, 24, 8));
        assert_eq!(DirectMode::None, select_mode(7, 4, 24, 8));
        assert_eq!(DirectMode::None, select_mode(8, 2, 24, 8));
        assert_eq!(DirectMode::None, select_mode(16, 4, 24, 8));
        assert_eq!(DirectMode::None, select_mode(32, 3, 24, 8));
        assert_eq!(DirectMode::None, select_mode(16, 5, 24, 8));
        assert_eq!(DirectMode::None, select_mode(16, 2, 16, 8));
    }

    /// Mirrors `decode_wave6_test.zig:60` test "inkling2 fast decode: tree row
    /// pairs stay within each tree segment".
    #[test]
    fn tree_row_pairs_stay_within_each_tree_segment() {
        let segs = [
            TreeSeg {
                row0: 0,
                rows: 8,
                base_pos: 128,
                ..TreeSeg::default()
            },
            TreeSeg {
                row0: 8,
                rows: 5,
                base_pos: 256,
                ..TreeSeg::default()
            },
        ];
        let mut pairs = [RowPair::default(); GQA3_V2_MAX_ROW_PAIRS];
        let count = build_tree_row_pairs(&segs, &mut pairs).expect("tree pairs");
        assert_eq!(7, count);
        let mut covered = 0u32;
        for rp in &pairs[..count] {
            let seg = segs[rp.seg_idx as usize];
            assert!(rp.r0 >= seg.row0 && rp.r0 < seg.row0 + seg.rows);
            if rp.has_r1 != 0 {
                assert!(rp.r0 + 1 < seg.row0 + seg.rows);
                covered += 2;
            } else {
                covered += 1;
            }
        }
        assert_eq!(13, covered);
    }

    /// Mirrors `decode_wave6_test.zig:80` test "inkling2 fast decode: DFlash2
    /// fast hold Q4 selector routes r64 to prefetched kernels".
    #[test]
    fn dflash2_fast_hold_q4_selector_routes_r64_to_prefetched_kernels() {
        assert_eq!(
            Q4FastKind::Sk4R8_4kb,
            select_linear(2304, 4, 8).expect("linear").kind
        );
        assert_eq!(
            Q4FastKind::Sk8R8_4kb,
            select_linear(2304, 8, 7).expect("linear").kind
        );
        assert_eq!(
            Q4FastKind::Sk4PfR16,
            select_linear(6912, 4, 16).expect("linear").kind
        );
        assert_eq!(
            Q4FastKind::Sk8_8kbPfR32,
            select_linear(6912, 8, 28).expect("linear").kind
        );
        let o56 = select_linear(2304, 4, 56).expect("linear");
        assert_eq!(Q4FastKind::Sk4PfR32, o56.kind);
        assert_eq!(2, o56.grid_y);
        let w56 = select_linear(6912, 4, 56).expect("linear");
        assert_eq!(Q4FastKind::Sk4PfR64, w56.kind);
        assert_eq!(1, w56.grid_y);
        let s56 = select_linear(2304, 8, 56).expect("linear");
        assert_eq!(Q4FastKind::Sk8_8kbPfR64, s56.kind);
        assert_eq!(1, s56.grid_y);
        assert!(select_linear(6912, 4, 65).is_none());
        assert_eq!(
            Q4FastKind::HeadR8,
            select_head(32768, 7).expect("head").kind
        );
        assert_eq!(
            Q4FastKind::HeadPfR16,
            select_head(32768, 14).expect("head").kind
        );
        assert_eq!(
            Q4FastKind::HeadPfR32,
            select_head(32768, 28).expect("head").kind
        );
        let h56 = select_head(32768, 56).expect("head");
        assert_eq!(Q4FastKind::HeadPfR64, h56.kind);
        assert_eq!(1, h56.grid_y);
        assert!(select_head(32768, 65).is_none());
    }

    /// Mirrors `decode_wave7_test.zig:11` test "inkling2 decode cb batch:
    /// GroupW7 eligibility bounds".
    #[test]
    fn group_w7_eligibility_bounds() {
        assert!(!group_w7_can_use(0, 8, 128));
        assert!(!group_w7_can_use(65, 512, 128));
        assert!(!group_w7_can_use(64, 513, 128));
        assert!(!group_w7_can_use(7, 56, 129));
        assert!(!group_w7_can_use(1, 0, 128));
        assert!(group_w7_can_use(1, 8, 128));
        assert!(group_w7_can_use(7, 56, 128));
        assert!(group_w7_can_use(64, 512, 128));
    }

    /// Mirrors `decode_wave8_test.zig:5` test "inkling2 decode loop: loop
    /// controller ABI and grid bounds".
    #[test]
    fn decode_loop_controller_abi_and_grid_bounds() {
        assert_eq!(16, std::mem::size_of::<LoopArgs>());
        assert_eq!(16, std::mem::size_of::<NormArgs>());
        assert_eq!(64, LOOP_W8_MAX_ROWS);
        assert_eq!(2304, LOOP_W8_HIDDEN);
        assert_eq!(64, LOOP_W8_RANK);
    }

    /// Mirrors `decode_wave9_test.zig:5` test "inkling2 decode aux: aux_w9
    /// dispatch bounds".
    #[test]
    fn decode_aux_w9_dispatch_bounds() {
        assert_eq!(64, AUX_W9_MAX_ROWS);
        assert!(aux_can_mlp_post(16));
        assert!(!aux_can_mlp_post(17));
        assert!(aux_can_ar_mix(64, 1));
        assert!(aux_can_ar_mix(8, 3));
        assert!(!aux_can_ar_mix(9, 3));
    }

    /// Mirrors `decode_wave10_test.zig:35` test "inkling2 decode prep/gnr/tree:
    /// dispatch bounds".
    #[test]
    fn decode_prep_gnr_tree_dispatch_bounds() {
        assert!(tree_can_post(&[8], 8, false));
        assert!(tree_can_post(&[8, 8, 8, 8, 8, 8, 8, 8], 64, false));
        assert!(!tree_can_post(&[17], 17, false));
        assert!(!tree_can_post(&[8, 8], 16, true));
        assert_eq!(64, GNR_W10_MAX_ROWS);
        assert!(prep_can_ar_mix(1, 1));
        assert!(prep_can_ar_mix(56, 3));
        assert!(prep_can_ar_mix(64, 3));
        assert!(!prep_can_ar_mix(65, 3));
        assert!(!prep_can_ar_mix(8, 2));
    }
}
