//! Stream context sizing constants and shared helpers for the CUDA drafter.
//!
//! Port of the host-portable part of
//! `zig/src/families/qwen3_5/cuda_draft_support.zig` (128 lines): the sizing
//! constants, `fullHeadEnabled`, the dense-27B copy-match rule
//! (`copyMatch`/`factsCopyMatch`, wired into drafter facts) and the
//! `cuda_draft_copy_test.zig` walks. `Ctx`'s device ring/parents/held buffers
//! and `timing`'s stderr printing stay with the unported CUDA drafter.

use tensorfold_lanes::windows::LONG_MATCH;

use crate::cuda_draft_config::Kind;
use crate::cuda_mtp_memory::{GRID_ROWS, MOST_VERIFY, MOST_WINDOW};
use crate::cuda_sm110::Geometry;

/// Rows an absorb runs at once (`cuda_draft_support.zig:14  max_rows`).
pub const MAX_ROWS: usize = MOST_VERIFY;
/// The logprob row's words (`sample.cu`'s `LP_WORDS`, `:15  lp_words`).
pub const LP_WORDS: usize = 3 + 2 * 20;
/// A hold's rows (`cuda_draft_support.zig:17  lp_top`).
pub const LP_TOP: usize = 20;
/// The dense 27B's copy match beside DSpine (`:26  copy_match_beside_dspine`).
pub const COPY_MATCH_BESIDE_DSPINE: i64 = 12;
/// A stream context's held/grown arrays (`engine.most_window`, `:21`).
pub const CTX_HELD: usize = MOST_WINDOW;
/// The target's prompt chunk rows (`engine.grid_rows` used by the support
/// test's drafter facts sizing).
pub const GRID: usize = GRID_ROWS;

/// Whether the full draft head runs (`TF_QWEN_DRAFT_FULL_HEAD`, default true).
///
/// Upstream: `cuda_draft_support.zig:42  pub fn fullHeadEnabled`.
#[must_use]
pub fn full_head_enabled() -> bool {
    tensorfold_core::environment_read::read::<bool>("TF_QWEN_DRAFT_FULL_HEAD", true).unwrap_or(true)
}

/// The copy match beside a drafter: the dense 27B leaves short copies to its
/// drafts (12 beside DSpine, `windows.long_match` 20 beside DFlash2), every
/// other target keeps its own (0).
///
/// Upstream: `cuda_draft_support.zig:29  pub fn copyMatch`.
#[must_use]
pub fn copy_match(g: &Geometry, kind: Kind) -> i64 {
    if !g.dense27() {
        return 0;
    }
    match kind {
        Kind::Dflash2 => LONG_MATCH,
        Kind::Dspine => COPY_MATCH_BESIDE_DSPINE,
    }
}

/// The copy match a loaded drafter reports in its facts: its target's
/// geometry and its own kind.
///
/// Upstream: `cuda_draft_support.zig:38  pub fn factsCopyMatch`.
#[must_use]
pub fn facts_copy_match(g: &Geometry, kind: Kind) -> i64 {
    copy_match(g, kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(hidden: usize, layers: usize, experts: usize) -> Geometry {
        Geometry {
            hidden,
            layers,
            experts,
            ..Geometry::default()
        }
    }

    /// Mirrors `cuda_draft_copy_test.zig:5  test "Qwen copy match: the dense 27B copies after 12 tokens beside DSpine, 20 beside DFlash2, 5 without; others keep the target's"`.
    /// Labelled adaptation: the no-drafter `5` and the lanes `long_match`
    /// threshold are checked as the already-ported constant/field values
    /// (`cuda_mtp_contract::Facts::default().copy_match` is 5).
    #[test]
    fn qwen_copy_match_dense_27b_beside_drafters_others_keep_target() {
        let dense = shape(5120, 64, 0);
        let moe = shape(2048, 40, 256);
        assert_eq!(copy_match(&dense, Kind::Dspine), 12);
        assert_eq!(copy_match(&dense, Kind::Dflash2), 20);
        assert_eq!(copy_match(&moe, Kind::Dspine), 0);
        assert_eq!(copy_match(&moe, Kind::Dflash2), 0);
        let facts = crate::cuda_native_plan::lane_facts(16, 64);
        assert_eq!(facts.copy_match, 5);
        assert!(facts.exact_width == 16 && facts.hidden_rows && facts.batch_rows == 64);
        assert_eq!(LONG_MATCH, 20);
    }

    /// Mirrors `cuda_draft_copy_test.zig:17  test "Qwen copy match: a drafter's facts use its own kind"`.
    #[test]
    fn qwen_copy_match_facts_use_drafter_kind() {
        let dense = shape(5120, 64, 0);
        assert_eq!(facts_copy_match(&dense, Kind::Dspine), 12);
        assert_eq!(facts_copy_match(&dense, Kind::Dflash2), 20);
    }

    /// Mirrors the inline `TF_TIMING` platform parse walk
    /// (`cuda_draft_support.zig:120`): unset, valid and malformed text.
    #[test]
    fn tf_timing_platform_parses_unset_valid_and_malformed_text() {
        use tensorfold_core::environment_read;
        assert_eq!(environment_read::parse("TF_TIMING", None), Ok(None));
        assert_eq!(environment_read::parse("TF_TIMING", Some("1")), Ok(Some(1)));
        assert!(environment_read::parse("TF_TIMING", Some("on")).is_err());
    }
}
