//! GLM's DFlash2 drafter top-k row admission: core bf16_topk's rows, bytes
//! and all, a threadgroup a row.
//!
//! Port of `zig/src/families/glm/metal_dflash_topk.zig` (67 lines): the host
//! [`takes`] predicate and its inline walk (`:61`). The Metal pipeline and
//! its `encode` launch are device-bound and stay unported.

use tensorfold_core::bf16_topk::{self as contract, Params};

/// Threads a row's threadgroup (`GLM_THREADS`) and the entries a row holds
/// (`GLM_MAX_K`, core's max k).
///
/// Upstream: `metal_dflash_topk.zig:8  pub const threads`.
pub const THREADS: usize = 512;

const _: () = assert!(
    contract::MAX_K == 16,
    "glm_draft_topk.metal's GLM_MAX_K is core bf16_topk's max k"
);

/// Rows a launch takes: a batched pass's streams' blocks (eight of 16 rows),
/// not only core's 16.
///
/// Upstream: `metal_dflash_topk.zig:16  pub const max_rows`.
pub const MAX_ROWS: u32 = 128;

/// Rows this kernel takes: core's checks but its row count, a vocabulary of
/// at least k, 16-bit counters' bins.
///
/// Upstream: `metal_dflash_topk.zig:19  pub fn takes`.
#[must_use]
pub fn takes(p: Params) -> bool {
    let one = Params {
        rows: p.rows.min(contract::MAX_ROWS as u32),
        ..p
    };
    if contract::check(one).is_err() {
        return false;
    }
    p.rows <= MAX_ROWS && p.vocab >= p.k && p.vocab / (THREADS as u32 / 32) < 0x10000
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `metal_dflash_topk.zig:61` test "the drafter's rows and a
    /// batch's fit; small, oversized or too many rows go back to core".
    #[test]
    fn the_drafters_rows_and_a_batchs_fit_small_oversized_or_too_many_rows_go_back_to_core() {
        assert!(takes(Params {
            rows: 15,
            vocab: 154_880,
            k: 16,
            stride: 154_880,
        }));
        assert!(takes(Params {
            rows: 48,
            vocab: 154_880,
            k: 16,
            stride: 154_880,
        }));
        assert!(!takes(Params {
            rows: 129,
            vocab: 154_880,
            k: 16,
            stride: 154_880,
        }));
        assert!(!takes(Params {
            rows: 15,
            vocab: 8,
            k: 16,
            stride: 8,
        }));
        assert!(!takes(Params {
            rows: 1,
            vocab: 2_000_000,
            k: 16,
            stride: 2_000_000,
        }));
    }
}
