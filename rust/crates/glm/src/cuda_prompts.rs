//! GLM-5.3-Flash's `prefill_many`: fresh streams' whole prompts in one prompt
//! pass, each left as its own pass leaves it.
//!
//! Port of the host rule of `zig/src/families/glm/cuda_prompts.zig` (63
//! lines): [`Prompt`] and [`fits`]. `prefillMany`/`pass` bind sequences,
//! gate, run the CUDA forward over `fw.Rank`/`fw.Forward`, feed the drafter's
//! `promptSegment`, draw logits and run MTP/commit (`cuda_forward.zig`,
//! `cuda_engine.zig`, `cuda_engine_shares.zig`), which are device-bound and
//! remain unported gaps. Upstream carries no inline test; [`fits`]'s edge
//! rules are pinned by port-added walks below.

use crate::cuda_pages::WINDOW_ROWS;
use crate::cuda_snapshot_layout::INDEX_RING;

/// A prompt chunk's rows (`cuda_state.zig:20  prefill_rows`).
pub const PREFILL_ROWS: usize = crate::cuda_pages::SNAP_GRID;
/// A solo prompt pass's rows (`cuda_state.zig:30  solo_rows`), used by the
/// paired/many row rules indirectly (`cuda_state.zig:28  index_ring`).
pub const SOLO_ROWS: usize = INDEX_RING;
/// Prompts one prompt pass takes together (`cuda_state.zig:22  prompt_heads`).
pub const MAX_TOGETHER: usize = 16;

/// One fresh prompt bound to a slot (`cuda_engine.zig:39  pub const Prompt`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prompt<'a> {
    pub slot: u32,
    pub ids: &'a [u32],
}

/// Whether `parts` go in one pass: 1 to `max_together` fresh prompts,
/// `prefill_rows` in all, each under the capacity.
///
/// Upstream: `cuda_prompts.zig:9  pub fn fits`.
#[must_use]
pub fn fits(parts: &[Prompt<'_>], capacity: usize) -> bool {
    if parts.is_empty() || parts.len() > MAX_TOGETHER {
        return false;
    }
    let mut rows: usize = 0;
    for (i, p) in parts.iter().enumerate() {
        if p.ids.is_empty() || p.ids.len() > PREFILL_ROWS || p.ids.len() + WINDOW_ROWS >= capacity {
            return false;
        }
        for q in &parts[..i] {
            if q.slot == p.slot {
                return false;
            }
        }
        rows += p.ids.len();
    }
    rows <= PREFILL_ROWS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: upstream `cuda_prompts.zig` has no inline test; pins the
    /// `fits` bounds (count, empty ids, row cap, capacity window, duplicate
    /// slots, total rows and the accepted boundary).
    #[test]
    fn fits_bounds_prompt_count_rows_capacity_and_slots() {
        let small = [1u32, 2, 3];
        let ok = [Prompt {
            slot: 0,
            ids: &small,
        }];
        assert!(fits(&ok, 64));
        assert!(!fits(&[], 16));
        assert!(!fits(&[Prompt { slot: 0, ids: &[] }], 16));
        assert!(!fits(&ok, small.len() + WINDOW_ROWS)); // ids + window_rows >= capacity
        assert!(fits(&ok, small.len() + WINDOW_ROWS + 1));

        let same_slot = [
            Prompt {
                slot: 4,
                ids: &small,
            },
            Prompt {
                slot: 4,
                ids: &small,
            },
        ];
        assert!(!fits(&same_slot, 64));
        let two_slots = [
            Prompt {
                slot: 4,
                ids: &small,
            },
            Prompt {
                slot: 5,
                ids: &small,
            },
        ];
        assert!(fits(&two_slots, 64));

        let max_rows = vec![1u32; PREFILL_ROWS];
        assert!(fits(
            &[Prompt {
                slot: 0,
                ids: &max_rows
            }],
            PREFILL_ROWS + WINDOW_ROWS + 1
        ));
        let over_rows = vec![1u32; PREFILL_ROWS + 1];
        assert!(!fits(
            &[Prompt {
                slot: 0,
                ids: &over_rows
            }],
            PREFILL_ROWS + WINDOW_ROWS + 2
        ));

        let half = vec![1u32; PREFILL_ROWS / 2];
        let pair = [
            Prompt {
                slot: 0,
                ids: &half,
            },
            Prompt {
                slot: 1,
                ids: &half,
            },
        ];
        assert!(fits(&pair, PREFILL_ROWS + WINDOW_ROWS + 1));
        let half_plus = vec![1u32; PREFILL_ROWS / 2 + 1];
        let over_total = [
            Prompt {
                slot: 0,
                ids: &half_plus,
            },
            Prompt {
                slot: 1,
                ids: &half,
            },
        ];
        assert!(!fits(&over_total, PREFILL_ROWS + WINDOW_ROWS + 2));

        let one = [9u32];
        let too_many: Vec<Prompt<'_>> = (0..=MAX_TOGETHER as u32)
            .map(|slot| Prompt { slot, ids: &one })
            .collect();
        assert_eq!(MAX_TOGETHER + 1, too_many.len());
        assert!(!fits(&too_many, 1024));
        assert!(fits(&too_many[..MAX_TOGETHER], 1024));
    }
}
