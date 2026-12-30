//! A decode window as calls: every launch with its arguments and role-named
//! tensors ("s." / "w." / "L." lifetimes).
//!
//! Partial port of `zig/src/families/deepseek_v41/block.zig` (550 lines): the
//! standalone pure pieces whose dependencies are only maps and arithmetic —
//! [`Widths`], [`Pool`], [`k2_range`] and [`dec`]. The emitter (`Emitter`,
//! `Options`, `emit`, `window`, `fused`, the L2 prefetch and attention/index
//! re-exports) is skipped: it depends on `dsv41_kernels` (`dense`),
//! `block_moe`, `block_prefetch`, `block_attn`, `block_index`, `partition`,
//! `float_linear`, `knob_types`, `block_admission`, `buffers` and
//! `widths_listing` with its fixtures, none of which are ported yet.

use std::collections::HashMap;
use std::fmt;

/// The block refusals reached by the ported pieces: `Widths.k2` (`NoWidth`)
/// and `k2Range` (`NoInstance`); `InvalidBlock` is `emit`'s refusal, kept for
/// the upstream error name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoWidth,
    NoInstance,
    InvalidBlock,
}

impl Error {
    /// The upstream error's name.
    pub fn name(self) -> &'static str {
        match self {
            Error::NoWidth => "NoWidth",
            Error::NoInstance => "NoInstance",
            Error::InvalidBlock => "InvalidBlock",
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The widths the loader picked: K2 of each dense group and each routed layer's
/// expert K2 range (gate/up, down) (`block.zig:17  pub const Widths`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Widths {
    pub dense: HashMap<String, u32>,
    pub experts: HashMap<u32, [[u32; 2]; 2]>,
    /// each routed layer's expert K2s present (bit k2 set), gate/up and down:
    /// x3gm runs one launch a width present
    pub gm: HashMap<u32, [u32; 2]>,
}

impl Widths {
    /// `block.zig:27  pub fn k2`.
    ///
    /// # Errors
    /// `NoWidth` when the dense group has no recorded width.
    pub fn k2(&self, name: &str) -> Result<u32, Error> {
        self.dense.get(name).copied().ok_or(Error::NoWidth)
    }

    /// A projection the pack keeps as a float matrix (`<name>.plain`, no
    /// trellis): the width table records 0 (`block.zig:32  pub fn plain`).
    pub fn plain(&self, name: &str) -> bool {
        matches!(self.dense.get(name), Some(&0))
    }
}

/// The decode/prefill block options the host-testable pieces read. Partial
/// port of `block.zig:38  pub const Options`: the emitter-only fields wait
/// for `block.emit`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub image_keep: bool,
    pub image_rows: i64,
    pub world: u32,
    pub rank: u32,
    pub limit: i64,
    /// Index scratch budget (`block.zig:114  index_budget`).
    pub index_budget: i64,
    /// Rows a prefill segment holds at most (`block.zig:78  prefill_rows`,
    /// default 2048).
    pub prefill_rows: i64,
    /// TF_DSV41_PF_4K (`block.zig:80  pf4k`, default off).
    pub pf4k: bool,
    pub l2pf_budget: u64,
    pub l2pf_chunk: i64,
    pub l2pf_pace_gbps: f64,
    pub l2pf_pace_ctas: i64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            image_keep: false,
            image_rows: 0,
            world: 2,
            rank: 0,
            limit: 4096,
            index_budget: 256 << 20,
            prefill_rows: 2048,
            pf4k: false,
            l2pf_budget: 12 << 20,
            l2pf_chunk: 32768,
            l2pf_pace_gbps: 150.0,
            l2pf_pace_ctas: 2,
        }
    }
}

/// The paged pool as a window's calls see it: comp rows, index keys, page table
/// and split table (TF_DSV41_KV_SPLIT) (`block.zig:124  pub const Pool`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pool {
    /// pages each family tensor holds (comp: split's local pages + null + discard)
    pub comp_pages: i64,
    pub ik_pages: i64,
    /// pages a slot's table holds
    pub pts: i64,
    pub split: bool,
    /// TF_DSV41_KV_SPLIT_EARLY: an index layer's exchange right after its
    /// selection (side stream), beside the q group
    pub early: bool,
    /// split's union cap (TF_DSV41_KV_SPLIT_UNION_MIB): the prefill receive
    /// buffer's bytes
    pub union_cap: i64,
}

impl Default for Pool {
    fn default() -> Self {
        Pool {
            comp_pages: 0,
            ik_pages: 0,
            pts: 0,
            split: false,
            early: false,
            union_cap: 128 << 20,
        }
    }
}

impl Pool {
    /// `block.zig:136  pub const page`.
    pub const PAGE: i64 = 256;
    /// `block.zig:137  pub const row_bytes`.
    pub const ROW_BYTES: i64 = 584;
    /// `block.zig:138  pub const ik_bytes`.
    pub const IK_BYTES: i64 = 132;

    /// log2 of a family's rows a page (`block.zig:141  pub fn shift`).
    ///
    /// # Panics
    /// When `ratio` is not a positive divisor of [`Pool::PAGE`] leaving a
    /// power-of-two row count (upstream's `@divExact` and `log2_int`
    /// safety checks).
    pub fn shift(ratio: i64) -> i64 {
        assert!(ratio > 0 && Pool::PAGE % ratio == 0);
        let rows = (Pool::PAGE / ratio) as u64;
        assert!(rows.is_power_of_two());
        rows.ilog2() as i64
    }
}

/// A config value's float as the JSON number (f64), not the f32 we keep
/// (`block.zig:278  pub fn dec`, `Emitter::dec`).
pub fn dec(x: f32) -> f64 {
    // Zig's `{e}` is the shortest scientific f32 spelling; re-reading it as f64
    // yields the JSON decimal rather than the widened f32 bits.
    let s = format!("{x:e}");
    s.parse::<f64>().unwrap_or(f64::from(x))
}

/// exl3 expert_loads.k2_range: the instance covering a layer's half-bit widths
/// [lo, hi] (`block.zig:545  pub fn k2Range`).
///
/// # Errors
/// `NoInstance` when `[lo, hi]` is empty or no instance covers it.
pub fn k2_range(lo: u32, hi: u32) -> Result<[i64; 2], Error> {
    if lo < 2 || lo > hi {
        return Err(Error::NoInstance);
    }
    let ranges = [[8u32, 8], [2, 10], [2, 12]];
    for r in ranges {
        if r[0] <= lo && hi <= r[1] {
            return Ok([i64::from(r[0]), i64::from(r[1])]);
        }
    }
    Err(Error::NoInstance)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: pins the standalone `Widths` lookups and `k2Range` instance
    /// table (`block.zig:17`, `block.zig:545`).
    #[test]
    fn widths_and_k2_range_pin_the_lookup_and_instance_table() {
        let mut w = Widths::default();
        assert_eq!(w.k2("L0.attn.wq_a"), Err(Error::NoWidth));
        assert!(!w.plain("L0.attn.wq_a"));
        w.dense.insert("L0.attn.wq_a".to_owned(), 3);
        w.dense.insert("L0.attn.wq_b".to_owned(), 0);
        assert_eq!(w.k2("L0.attn.wq_a"), Ok(3));
        assert!(!w.plain("L0.attn.wq_a"));
        assert_eq!(w.k2("L0.attn.wq_b"), Ok(0));
        assert!(w.plain("L0.attn.wq_b"));
        w.experts.insert(0, [[8, 10], [8, 12]]);
        w.gm.insert(2, [1 << 4, 1 << 10]);
        assert_eq!(w.experts[&0], [[8, 10], [8, 12]]);
        assert_eq!(w.gm[&2], [1 << 4, 1 << 10]);

        assert_eq!(k2_range(8, 8), Ok([8, 8]));
        assert_eq!(k2_range(2, 10), Ok([2, 10]));
        assert_eq!(k2_range(3, 10), Ok([2, 10]));
        assert_eq!(k2_range(2, 12), Ok([2, 12]));
        assert_eq!(k2_range(10, 12), Ok([2, 12]));
        assert_eq!(k2_range(9, 10), Ok([2, 10]));
        assert_eq!(k2_range(9, 11), Ok([2, 12]));
        assert_eq!(k2_range(13, 13), Err(Error::NoInstance));
        assert_eq!(k2_range(1, 1), Err(Error::NoInstance));
        assert_eq!(k2_range(10, 9), Err(Error::NoInstance));
        assert_eq!(k2_range(2, 13), Err(Error::NoInstance));
    }

    /// Port-added: pins `Pool` geometry constants, `Pool::shift` and the union
    /// cap default (`block.zig:124`).
    #[test]
    fn pool_geometry_and_shift() {
        assert_eq!(Pool::PAGE, 256);
        assert_eq!(Pool::ROW_BYTES, 584);
        assert_eq!(Pool::IK_BYTES, 132);
        assert_eq!(Pool::default().union_cap, 128 << 20);
        assert_eq!(Pool::shift(1), 8);
        assert_eq!(Pool::shift(2), 7);
        assert_eq!(Pool::shift(4), 6);
        assert_eq!(Pool::shift(16), 4);
        assert_eq!(Pool::shift(128), 1);
        assert_eq!(Pool::shift(256), 0);
        let p = Pool {
            comp_pages: 3,
            ik_pages: 4,
            pts: 5,
            ..Pool::default()
        };
        assert_eq!((p.comp_pages, p.ik_pages, p.pts), (3, 4, 5));
        assert!(!p.split && !p.early);
    }

    /// Port-added: pins `Emitter::dec` as the JSON decimal of an f32, not its
    /// widened bits (`block.zig:278`).
    #[test]
    fn dec_reads_the_shortest_json_decimal_of_an_f32() {
        assert_eq!(dec(0.1f32), 0.1f64);
        assert_ne!(dec(0.1f32), f64::from(0.1f32));
        assert_eq!(dec(1.5f32), 1.5f64);
        assert_eq!(dec(2.0f32), 2.0f64);
        assert_eq!(dec(1e-20f32), 1e-20f64);
        assert_eq!(dec(0.0f32), 0.0f64);
    }

    /// Mirrors block_test.zig:14: skipped, needs `block.emit`, the `Emitter`
    /// (which calls `block_admission`), and dense/expert fixture widths.
    #[test]
    #[ignore = "requires block.emit/Emitter and block_admission (not ported)"]
    fn decode_emitter_rejects_zero_world_before_divisions() {}

    /// Mirrors block_test.zig:25: skipped, needs `block.emit`/`Emitter`.
    #[test]
    #[ignore = "requires block.emit/Emitter and block_admission (not ported)"]
    fn decode_emitter_rejects_empty_row_windows() {}

    /// Mirrors block_test.zig:35: skipped, needs the full emitter over all 40
    /// backbone and 3 DSpark layers plus `buffers.Plan`.
    #[test]
    #[ignore = "requires block.emit over block_moe/block_attn/block_index/block_prefetch/dsv41_kernels and buffers.Plan (not ported)"]
    fn whole_backbone_and_dspark_emit_named_calls_and_bounded_reusable_buffer_plans() {}

    /// Mirrors block_test.zig:66: skipped, needs `block_admission.options`,
    /// `block.emit` and fixture widths.
    #[test]
    #[ignore = "requires block.emit, block_admission and fixture widths (not ported)"]
    fn expert_scratch_admission_covers_backbone_and_dspark_windows() {}

    /// Mirrors block_test.zig:98: skipped, needs `block_moe` routing and the
    /// emitter's `_prune` launch.
    #[test]
    #[ignore = "requires block.emit/block_moe expert routing (not ported)"]
    fn default_expert_routing_is_exact_and_pruning_is_explicit() {}

    /// Mirrors block_test.zig:117: skipped, needs `block_attn.branching` via the
    /// emitter.
    #[test]
    #[ignore = "requires block.emit and block_attn branching (not ported)"]
    fn branch_row_threshold_falls_back_to_the_main_stream_above_its_limit() {}

    /// Mirrors block_test.zig:159: skipped, needs `float_linear.projections`,
    /// `block.emit` and `block_prefill.emitPrefill`.
    #[test]
    #[ignore = "requires float_linear, block.emit, block_prefill and fixture widths (not ported)"]
    fn a_float_projection_runs_on_plain_into_its_own_columns_in_a_decode_window_and_in_a_prompt_segment()
    {
    }

    /// Mirrors block_test.zig:189: skipped, needs `Emitter.l2pfSources` from
    /// `block_prefetch` and `float_linear.projections`.
    #[test]
    #[ignore = "requires Emitter.l2pfSources/block_prefetch and float_linear (not ported)"]
    fn a_float_projections_l2_prefetch_source_is_its_fp32_matrix_whole_never_its_exl3_parts() {}

    /// Mirrors block_test.zig:217: skipped, needs `block.emit` with `r1` over
    /// float projections.
    #[test]
    #[ignore = "requires block.emit with r1 and float_linear projections (not ported)"]
    fn with_r1_a_float_ix_wq_b_reads_the_q_rows_its_own_rms_launch_normed() {}
}
