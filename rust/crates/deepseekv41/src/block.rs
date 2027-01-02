//! A decode window as calls: every launch with its arguments and role-named
//! tensors ("s." / "w." / "L." lifetimes).
//!
//! Port of `zig/src/families/deepseek_v41/block.zig` (550 lines): the
//! standalone pure pieces ([`Widths`], [`Pool`], [`Options`], `k2_range`,
//! [`dec`]) here and the full decode emitter (`Emitter`, `window`, `fused`,
//! L2 prefetch and attention/index call emission) in [`crate::block_window`].
//! Device driver / fatbin loading remains excluded.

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

/// The decode/prefill block options the host-testable pieces read. Port of
/// the fields of `block.zig:38  pub const Options` that the ported host
/// planning/metadata reads (the emitter itself waits for `block.emit`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub image_keep: bool,
    pub image_rows: i64,
    pub world: u32,
    pub rank: u32,
    /// KV positions a slot holds (`block.zig:49`).
    pub limit: i64,
    /// rope table rows (`block.zig:51`).
    pub rope_rows: i64,
    pub expert_rows: i64,
    pub dspark_rows: i64,
    /// TF_DSV41_BRANCHES (`block.zig:56`).
    pub branches: bool,
    pub branch_rows: i64,
    /// TF_DSV41_MHC_DEFER (`block.zig:59`).
    pub mhc_defer: bool,
    pub mhc_defer_hold: bool,
    pub coef_late: bool,
    pub mhc_defer_hold_rows: i64,
    /// TF_DSV41_MHC_PFDEC (`block.zig:68`).
    pub mhc_pf_rows: i64,
    pub l2pf_budget: u64,
    pub l2pf_chunk: i64,
    pub l2pf_pace_gbps: f64,
    pub l2pf_pace_ctas: i64,
    pub sms: i64,
    pub expert_topp: Option<f64>,
    pub trace: bool,
    /// DSpark's taps (`block.zig:93`).
    pub taps: bool,
    /// Rows a prefill segment holds at most (`block.zig:95`).
    pub prefill_rows: i64,
    pub pf4k: bool,
    pub pf_overlap: i64,
    pub pf_overlap_site: bool,
    pub mhc_site_rows: i64,
    pub pf_tbo: bool,
    pub stream_rb: i64,
    pub index_bound: bool,
    pub r1: bool,
    pub router_group_rot: bool,
    pub x3ld_epi: bool,
    pub kv_norm_store: bool,
    pub r1_sig: bool,
    pub mhc_spin: i64,
    pub pool: Option<Pool>,
    pub pfd: Option<*const crate::knob_types::PfDense>,
    /// TF_DSV41_GM_V2 (`block.zig:115`).
    pub gm_v2: crate::knob_types::GmMode,
    pub gm_gu2: bool,
    /// Index scratch budget (`block.zig:119  index_budget`).
    pub index_budget: i64,
    pub rows: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            image_keep: false,
            image_rows: 0,
            world: 2,
            rank: 0,
            limit: 4096,
            rope_rows: 6144,
            expert_rows: 1024,
            dspark_rows: 64,
            branches: false,
            branch_rows: 64,
            mhc_defer: false,
            mhc_defer_hold: false,
            coef_late: false,
            mhc_defer_hold_rows: 0,
            mhc_pf_rows: 0,
            l2pf_budget: 12 << 20,
            l2pf_chunk: 32768,
            l2pf_pace_gbps: 150.0,
            l2pf_pace_ctas: 2,
            sms: 188,
            expert_topp: None,
            trace: false,
            taps: false,
            prefill_rows: 2048,
            pf4k: false,
            pf_overlap: 0,
            pf_overlap_site: false,
            mhc_site_rows: 0,
            pf_tbo: false,
            stream_rb: 0,
            index_bound: false,
            r1: false,
            router_group_rot: false,
            x3ld_epi: false,
            kv_norm_store: false,
            r1_sig: false,
            mhc_spin: 8000,
            pool: None,
            pfd: None,
            gm_v2: crate::knob_types::GmMode::Off,
            gm_gu2: false,
            index_budget: 256 << 20,
            rows: false,
        }
    }
}

impl Options {
    /// TF_DSV41_MHC_DEFER_AT(_ROWS): a program of `rows` rows issues its
    /// deferred launches at the next exchange (`block.zig:122  holdsDeferred`).
    #[must_use]
    pub fn holds_deferred(&self, rows: i64) -> bool {
        self.mhc_defer_hold && (self.mhc_defer_hold_rows == 0 || rows <= self.mhc_defer_hold_rows)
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

    // Mirrors of `block_test.zig` and the emitter walks live in
    // `crate::block_window_walks` now that `block_window` carries the full
    // decode emitter.
}
