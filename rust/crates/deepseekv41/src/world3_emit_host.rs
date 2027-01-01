//! Host metadata and the prefill-head admission predicate of the world-three
//! emitter walks: the rank head/group tables, attention column bytes,
//! padded-core fused shapes, prefill copy shapes and counts, prefetch source
//! counts, and the group-tiling refusal.
//!
//! Host subset of `zig/src/families/deepseek_v41/world3_emit_test.zig` (130
//! lines, 5 walks): the `heads`/`groups` tables (`:13`-`:14`), the
//! `expectOwnAttention` metadata (`:17`-`:25`), the decode/DSpark walks'
//! rank expectations (`:28`, `:40`), the prefill expectations of `:58`-`:104`
//! (`L.q`/`L.o`/`L.z`/`L.pf.q32`/`L.pf.sink32`/`L.pf.o32` bytes, `_fused`
//! constexprs/shapes/grid, `glue.pf_heads_{q,sink,out}` shapes and counts),
//! the prefetch expectations of `:107`-`:119` (`qGroup` width, `l2pfSources`
//! count) and the padded-share refusal test `:122`-`:129`.
//!
//! Blocked emitter halves: `block.emit`, `dspark_emit.emitPass` and
//! `block_prefill_emit.emitPrefill` are unported call emitters (CUDA/driver
//! side), so the four emitter walks' call lists are not built here. The host
//! metadata they assert is exposed via [`rank_heads`], [`rank_groups`],
//! [`own_attention_widths`], [`wo_a_suh_weights`], [`prefill_metadata`],
//! [`q_group_width`], [`prefetch_source_count`] and the host check
//! [`prefill_attention_check`] mirrors the two refusal conditions at
//! `block_prefill_attn.zig:222`-`:224`.
//!
//! Labelled adaptations: `Config` is borrowed instead of `Emitter`; the
//! check returns `Result<(), Error>` with `SplitNotOnGroups` for invalid
//! rank/world partitions and `Unsupported` for the two head/group gates;
//! `hg == 0` is a safe `Unsupported` refusal (upstream `@divExact` would trap
//! on a zero group width); no `cuda.aot` split/launch or buffer plan is built.

use crate::block_admission;
use crate::config::Config;
use crate::partition;
use crate::prefill_heads::{self, CORE_HEADS};

/// The three ranks' heads in the default 64-head/8-group config
/// (`world3_emit_test.zig:13`).
pub const HEADS: [u32; 3] = [24, 24, 16];

/// The three ranks' output groups (`world3_emit_test.zig:14`).
pub const GROUPS: [u32; 3] = [3, 3, 2];

/// The layers of the prefill walk (`world3_emit_test.zig:65`: `&{ 0, 40 }`).
pub const PREFILL_LAYERS: [u32; 2] = [0, 40];

/// The rows/start of the prefill walk (`:65`: `17, 0`).
pub const PREFILL_ROWS: i64 = 17;
pub const PREFILL_START: i64 = 0;

/// Core groups per rank's head-group width: `H / (real_heads / groups)` is
/// `32 / 8 = 4` for the padded 16/24-head shares
/// (`block_prefill_attn.zig:321`-`:324`).
pub const CORE_GROUPS: i64 = 4;

/// Heads per output group in the padded core (`hg` at
/// `block_prefill_attn.zig:225` for the 16/24-head shares).
pub const HG: i64 = 8;

/// A rank's attention head count by output groups
/// (`block.zig:428  pub fn rankHeads`).
///
/// # Errors
/// [`partition::Error`] from `output_share` for an invalid rank/world or a
/// head/group split that does not divide.
pub fn rank_heads(cfg: &Config, world: u32, rank: u32) -> Result<u32, partition::Error> {
    Ok(partition::output_share(cfg.heads, cfg.o_groups, rank as usize, world as usize)?.len)
}

/// A rank's output group count (`block.zig:433  pub fn rankGroups`).
///
/// # Errors
/// [`partition::Error`] from `output_groups`.
pub fn rank_groups(cfg: &Config, world: u32, rank: u32) -> Result<u32, partition::Error> {
    Ok(partition::output_groups(cfg.o_groups, rank as usize, world as usize)?.len)
}

/// The byte sizes of `L.q`, `L.o` and `L.oa` that `expectOwnAttention`
/// checks (`world3_emit_test.zig:20`-`:23`): bf16 views of
/// `[rows, heads * head_dim]`, `[rows, heads * head_dim]` and
/// `[rows, groups * o_lora]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnAttention {
    pub q_bytes: u64,
    pub o_bytes: u64,
    pub oa_bytes: u64,
}

#[must_use]
pub fn own_attention_widths(cfg: &Config, rows: i64, heads: u32, groups: u32) -> OwnAttention {
    let rows = rows as u64;
    let q = 2 * rows * u64::from(heads) * u64::from(cfg.head_dim);
    let oa = 2 * rows * u64::from(groups) * u64::from(cfg.o_lora);
    OwnAttention {
        q_bytes: q,
        o_bytes: q,
        oa_bytes: oa,
    }
}

/// The `wo_a.<g>.suh` weight keys a rank reads (`world3_emit_test.zig:24`-
/// `:25`): groups `0..groups`, never the next group.
#[must_use]
pub fn wo_a_suh_weights(layer: u32, groups: u32) -> Vec<String> {
    (0..groups)
        .map(|g| format!("L{layer}.attn.wo_a.{g}.suh"))
        .collect()
}

/// The `_fused` launch's host metadata (`world3_emit_test.zig:80`-`:88`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusedMeta {
    pub h: i64,
    pub bmq: i64,
    pub hg: i64,
    pub q_shape: [i64; 3],
    pub sink_shape: [i64; 1],
    pub out_shape: [i64; 3],
    pub grid: [i64; 3],
}

/// `_fused` metadata for `rows` rows and `total` core rows
/// (`block_prefill_attn.zig:277`-`:324`).
#[must_use]
pub fn fused_meta(rows: i64, total: i64, cfg: &Config) -> FusedMeta {
    let hd = i64::from(cfg.head_dim);
    let bmq = i64::from(block_admission::PREFILL_BMQ);
    FusedMeta {
        h: CORE_HEADS,
        bmq,
        hg: HG,
        q_shape: [rows, CORE_HEADS, hd],
        sink_shape: [CORE_HEADS],
        out_shape: [CORE_GROUPS, total, HG * hd],
        grid: [rows, CORE_HEADS / bmq, 1],
    }
}

/// The prefill walk's expected sizes, shapes and counts
/// (`world3_emit_test.zig:68`-`:103`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillMetadata {
    pub fused: FusedMeta,
    pub fused_calls: usize,
    pub q_bytes: u64,
    pub o_bytes: u64,
    pub z_bytes: u64,
    pub q32_bytes: u64,
    pub sink32_bytes: u64,
    pub o32_bytes: u64,
    pub q_copy_src: [i64; 2],
    pub q_copy_dst: [i64; 2],
    pub sink_copy_src: [i64; 1],
    pub out_copy_src: [i64; 3],
    pub out_copy_dst: [i64; 3],
    pub copies: [usize; 3],
}

/// The prefill metadata for one rank: `L.q`/`L.o` at the rank's own heads,
/// `L.z` at its own groups, the padded 32-head core buffers `q32`/`sink32`/
/// `o32`, and `n_layers` copies of each kind.
#[must_use]
pub fn prefill_metadata(
    cfg: &Config,
    heads: u32,
    groups: u32,
    rows: i64,
    total: i64,
    n_layers: usize,
) -> PrefillMetadata {
    let hd = i64::from(cfg.head_dim);
    let fused = fused_meta(rows, total, cfg);
    let own = own_attention_widths(cfg, rows, heads, groups);
    let z_bytes = 2 * rows as u64 * u64::from(groups) * u64::from(cfg.o_lora);
    let q_meta = prefill_heads::query_meta(rows, hd);
    let s_meta = prefill_heads::sink_meta();
    let q32_bytes = q_meta.shape[0] as u64 * q_meta.shape[1] as u64 * 2;
    let sink32_bytes = s_meta.shape[0] as u64 * 4;
    let o32_bytes =
        fused.out_shape[0] as u64 * fused.out_shape[1] as u64 * fused.out_shape[2] as u64 * 2;
    PrefillMetadata {
        fused,
        fused_calls: n_layers,
        q_bytes: own.q_bytes,
        o_bytes: own.o_bytes,
        z_bytes,
        q32_bytes,
        sink32_bytes,
        o32_bytes,
        q_copy_src: [rows, i64::from(heads) * hd],
        q_copy_dst: [rows, CORE_HEADS * hd],
        sink_copy_src: [i64::from(heads)],
        out_copy_src: fused.out_shape,
        out_copy_dst: [i64::from(groups), total, HG * hd],
        copies: [n_layers; 3],
    }
}

/// The number of L2 prefetch sources of a rank's `o` site
/// (`block_prefetch.zig:18`-`:35`, `world3_emit_test.zig:118`): `wo_a`'s
/// `groups` projections plus `wo_b`, each with suh, svh and trellis words.
#[must_use]
pub fn prefetch_source_count(groups: u32) -> usize {
    3 * (groups as usize + 1)
}

/// `qGroup`'s `wq_b` column count for a rank (`block.zig:446`,
/// `world3_emit_test.zig:116`).
#[must_use]
pub fn q_group_width(heads: u32, cfg: &Config) -> i64 {
    i64::from(heads) * i64::from(cfg.head_dim)
}

/// Why the prefill attention head/group gate refused (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    SplitNotOnGroups,
    Unsupported,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::SplitNotOnGroups => "SplitNotOnGroups",
            Error::Unsupported => "Unsupported",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The prefill attention head/group admission of
/// `block_prefill_attn.zig:221`-`:224`:
/// `((!padded(H) && H % bmq != 0) || H % groups != 0) -> Unsupported`, and
/// for a padded share `core_heads % (H / groups) != 0 -> Unsupported`.
///
/// # Errors
/// [`Error::SplitNotOnGroups`] when the config/world/rank cannot be split
/// into output groups; [`Error::Unsupported`] when the two head/group gates
/// refuse.
pub fn prefill_attention_check(cfg: &Config, world: u32, rank: u32) -> Result<(), Error> {
    let h = i64::from(rank_heads(cfg, world, rank).map_err(|_| Error::SplitNotOnGroups)?);
    let groups = i64::from(rank_groups(cfg, world, rank).map_err(|_| Error::SplitNotOnGroups)?);
    let bmq = i64::from(block_admission::PREFILL_BMQ);
    if (!prefill_heads::padded(h) && h % bmq != 0) || h % groups != 0 {
        return Err(Error::Unsupported);
    }
    let hg = h / groups;
    // Upstream `@divExact` would trap on a zero/inexact group width; the
    // exactness was checked above, and zero is refused here.
    if hg == 0 {
        return Err(Error::Unsupported);
    }
    if prefill_heads::padded(h) && CORE_HEADS % hg != 0 {
        return Err(Error::Unsupported);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added host metadata of the decode/DSpark walks
    /// (`world3_emit_test.zig:17`-`:51`, `:107`-`:119`): each rank's heads
    /// and groups follow the output-group partition, and the attention width
    /// and weight keys follow them.
    #[test]
    fn world_three_rank_heads_groups_and_attention_metadata() {
        let cfg = Config::default();
        for rank in 0..3usize {
            let heads = rank_heads(&cfg, 3, rank as u32).unwrap();
            let groups = rank_groups(&cfg, 3, rank as u32).unwrap();
            assert_eq!(heads, HEADS[rank]);
            assert_eq!(groups, GROUPS[rank]);
            let widths = own_attention_widths(&cfg, 17, heads, groups);
            assert_eq!(
                widths.q_bytes,
                2 * 17 * u64::from(HEADS[rank]) * u64::from(cfg.head_dim)
            );
            assert_eq!(widths.o_bytes, widths.q_bytes);
            assert_eq!(
                widths.oa_bytes,
                2 * 17 * u64::from(GROUPS[rank]) * u64::from(cfg.o_lora)
            );
            let weights = wo_a_suh_weights(0, groups);
            assert_eq!(weights.len(), GROUPS[rank] as usize);
            assert_eq!(
                weights.last().unwrap(),
                &format!("L0.attn.wo_a.{}.suh", GROUPS[rank] - 1)
            );
            assert!(!weights.contains(&format!("L0.attn.wo_a.{groups}.suh")));
            assert!(!weights.contains(&"L40.attn.wo_a.0.suh".to_owned()));
            assert_eq!(q_group_width(heads, &cfg), i64::from(heads) * 512);
            assert_eq!(prefetch_source_count(groups), 3 * (groups as usize + 1));
            assert_eq!(
                prefetch_source_count(groups),
                3 * (GROUPS[rank] as usize + 1)
            );
        }
    }

    /// Port-added host metadata of the padded prefill walk
    /// (`world3_emit_test.zig:58`-`:104`): core sizes, fused shapes/grid,
    /// per-rank copy shapes and the two-of-each copies for layers 0 and 40.
    #[test]
    fn prefill_metadata_pads_to_core_and_copies_own_groups() {
        let cfg = Config::default();
        for rank in 0..3usize {
            let meta = prefill_metadata(
                &cfg,
                HEADS[rank],
                GROUPS[rank],
                PREFILL_ROWS,
                PREFILL_ROWS,
                PREFILL_LAYERS.len(),
            );
            assert_eq!(
                meta.q_bytes,
                2 * 17 * u64::from(HEADS[rank]) * u64::from(cfg.head_dim)
            );
            assert_eq!(meta.o_bytes, meta.q_bytes);
            assert_eq!(
                meta.z_bytes,
                2 * 17 * u64::from(GROUPS[rank]) * u64::from(cfg.o_lora)
            );
            assert_eq!(meta.q32_bytes, 557_056);
            assert_eq!(meta.sink32_bytes, 128);
            assert_eq!(meta.o32_bytes, 557_056);
            assert_eq!(meta.fused_calls, 2);
            assert_eq!(meta.copies, [2, 2, 2]);
            assert_eq!(
                meta.fused,
                FusedMeta {
                    h: 32,
                    bmq: 32,
                    hg: 8,
                    q_shape: [17, 32, 512],
                    sink_shape: [32],
                    out_shape: [4, 17, 4096],
                    grid: [17, 1, 1],
                }
            );
            assert_eq!(meta.q_copy_src, [17, i64::from(HEADS[rank]) * 512]);
            assert_eq!(meta.q_copy_dst, [17, 32 * 512]);
            assert_eq!(meta.sink_copy_src, [i64::from(HEADS[rank])]);
            assert_eq!(meta.out_copy_src, [4, 17, 4096]);
            assert_eq!(meta.out_copy_dst, [i64::from(GROUPS[rank]), 17, 4096]);
            assert_eq!(meta.q_copy_src[1], q_group_width(HEADS[rank], &cfg));
        }
        // The metadata is exactly the prefill_heads emitter metadata.
        let cfg = Config::default();
        let q = prefill_heads::query_meta(17, 512);
        assert_eq!(q.shape[0] as u64 * q.shape[1] as u64 * 2, 557_056);
        let s = prefill_heads::sink_meta();
        assert_eq!(s.shape[0] * 4, 128);
        assert_eq!(PREFILL_START, 0);
        let _ = cfg;
    }

    /// Mirrors `world3_emit_test.zig:122` "prefill refuses a padded share
    /// whose group width does not tile the 32-head core": 48 heads over 2
    /// ranks gives each 24 heads in 2 groups (width 12), which 32 is not a
    /// multiple of; the default world-3/world-4 shares pass, and invalid
    /// partitions are `SplitNotOnGroups`.
    #[test]
    fn prefill_refuses_padded_share_whose_group_width_does_not_tile_core() {
        let cfg = Config {
            heads: 48,
            o_groups: 4,
            ..Config::default()
        };
        assert_eq!(prefill_attention_check(&cfg, 2, 0), Err(Error::Unsupported));
        assert_eq!(prefill_attention_check(&cfg, 2, 1), Err(Error::Unsupported));
        // 48 heads over 2 ranks is 24 per rank in 2 groups: padded, hg 12.
        assert_eq!(rank_heads(&cfg, 2, 0).unwrap(), 24);
        assert_eq!(rank_groups(&cfg, 2, 0).unwrap(), 2);
        let default = Config::default();
        for rank in 0..3u32 {
            assert_eq!(prefill_attention_check(&default, 3, rank), Ok(()));
        }
        for rank in 0..4u32 {
            assert_eq!(prefill_attention_check(&default, 4, rank), Ok(()));
        }
        assert_eq!(prefill_attention_check(&default, 2, 0), Ok(()));
        assert_eq!(prefill_attention_check(&default, 1, 0), Ok(()));
        assert_eq!(
            prefill_attention_check(&default, 0, 0),
            Err(Error::SplitNotOnGroups)
        );
        assert_eq!(
            prefill_attention_check(&default, 2, 2),
            Err(Error::SplitNotOnGroups)
        );
        let groups = Config {
            heads: 48,
            o_groups: 2,
            ..Config::default()
        };
        assert_eq!(
            prefill_attention_check(&groups, 3, 0),
            Err(Error::SplitNotOnGroups)
        );
        // A non-padded share whose heads do not fill a 32-head tile refuses
        // the first condition: 40 heads in 4 groups at one rank.
        let odd = Config {
            heads: 40,
            o_groups: 4,
            ..Config::default()
        };
        assert_eq!(prefill_attention_check(&odd, 1, 0), Err(Error::Unsupported));
    }
}
