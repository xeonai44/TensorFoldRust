//! Hy4-flash's Engram sublayer host helpers: BF16 lookup grid over the 16-head table layout.
//!
//! Port of `zig/src/families/hy4_flash/fp8/engram.zig` (273 lines). The
//! `engram_hash` import at its top is ported as `fp8_engram_hash`; the CUDA
//! launches (`Kernels`, `Scratch`, NVMe prefetch/fetch and rank-sum/gate
//! finishes) are device runtime and stay out of this host module. `bf16Grid`
//! and its test are ported.
#![allow(non_upper_case_globals)]

use crate::fp8_config::{engram_heads, engram_orders};

pub const streams: usize = 4;
pub const projections: usize = 5;
pub const threads: usize = 256;
pub const warps: usize = 8;
pub const norm_eps: f32 = 1e-6;

/// Upstream: `engram.zig:214  pub const Bf16Grid`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16Grid {
    pub full_groups: usize,
    pub rem_heads: usize,
    pub tail_offset_bytes: u64,
}

/// Maps `[rows, heads, dim]` BF16 rows onto main's 16-head `tf_hy4_engram_lookup` grid (at most 2 launches).
///
/// Upstream: `engram.zig:221  pub fn bf16Grid`.
#[must_use]
pub fn bf16_grid(rows: usize, heads: usize, dim: usize) -> Bf16Grid {
    let per_group = engram_heads / heads;
    let full_groups = rows / per_group;
    let rem_rows = rows % per_group;
    Bf16Grid {
        full_groups,
        rem_heads: rem_rows * heads,
        tail_offset_bytes: full_groups as u64 * engram_heads as u64 * dim as u64 * 2,
    }
}

/// Host planning for `Scratch`: sizes the exported host buffers and device
/// byte counts. Upstream `Scratch.init` allocates device buffers; this keeps
/// the byte arithmetic only (no allocator arguments).
///
/// Upstream: `engram.zig:41  Scratch.init`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchPlan {
    pub ext_rows: usize,
    pub idx_len: usize,
    pub mask_len: usize,
    pub host_rows_len: usize,
    pub dev_raw_len: usize,
    pub dev_mask_len: usize,
    pub dev_emb_len: usize,
    pub row_bytes: usize,
}

/// Upstream `engram_fp8.zig:12  pub const row_bytes` (96 + 4).
pub const engram_row_bytes: usize = 100;

#[must_use]
pub fn scratch_plan(c: &crate::fp8_config::Config, rows: usize) -> ScratchPlan {
    let ext_rows = rows + engram_orders;
    let max_pairs = ext_rows * engram_heads;
    let max_row_bytes = engram_row_bytes.max(c.engram_dim * 2);
    ScratchPlan {
        ext_rows,
        idx_len: max_pairs.max(1),
        mask_len: ext_rows.max(1),
        host_rows_len: (rows * engram_heads * max_row_bytes).max(16),
        dev_raw_len: (rows * engram_heads * max_row_bytes).max(16),
        dev_mask_len: rows.max(16),
        dev_emb_len: (rows * engram_heads * c.engram_dim * 2).max(16),
        row_bytes: max_row_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `engram.zig:256  test "bf16Grid covers every (row, head) pair across TP=1, 2 and 4 without overlap"`.
    #[test]
    fn bf16_grid_covers_every_row_head_pair_without_overlap() {
        for heads in [16usize, 8, 4] {
            for rows in [1usize, 2, 3, 4, 5, 7, 8, 17, 256] {
                let g = bf16_grid(rows, heads, 96);
                assert_eq!(rows * heads, g.full_groups * engram_heads + g.rem_heads);
                assert!(g.rem_heads < engram_heads);
                assert_eq!(
                    g.tail_offset_bytes,
                    g.full_groups as u64 * engram_heads as u64 * 96 * 2
                );
            }
        }
    }

    /// Port-added (upstream's second test only referenced declarations that need
    /// CUDA): `scratch_plan` mirrors the allocation lengths in `Scratch.init`.
    #[test]
    fn port_added_scratch_plan_lengths() {
        let mut why = crate::fp8_config::Why::default();
        let c = crate::fp8_config::parse(
            std::str::from_utf8(include_bytes!("../fixtures/fp8_config.json")).expect("utf8"),
            &mut why,
        )
        .expect("release");
        let p = scratch_plan(&c, 4);
        assert_eq!(p.ext_rows, 6);
        assert_eq!(p.idx_len, 6 * 16);
        assert_eq!(p.mask_len, 6);
        assert_eq!(p.row_bytes, 192);
        assert_eq!(p.host_rows_len, 4 * 16 * 192);
        assert_eq!(p.dev_mask_len, 16);
        assert_eq!(p.dev_emb_len, 4 * 16 * 96 * 2);
        let zero = scratch_plan(&c, 0);
        assert_eq!(zero.idx_len, 2 * 16);
        assert_eq!(zero.host_rows_len, 16);
        assert_eq!(zero.dev_mask_len, 16);
    }
}
