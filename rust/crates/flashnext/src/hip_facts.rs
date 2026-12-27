//! The lane core's facts of a loaded Flash Next model, pure so a host test
//! drives them without a device.
//!
//! Port of `zig/src/families/flashnext/hip/facts.zig` (66 lines) and its
//! three tests.

use tensorfold_lanes::config::Model as LaneModel;

use crate::hip_cache::MAX_WINDOW;

/// MTP drafts the HIP head takes at most: the window's rows less its pending
/// token.
///
/// Upstream: `facts.zig:8  pub const mtp_max_drafts`.
pub const MTP_MAX_DRAFTS: u32 = MAX_WINDOW as u32 - 1;

/// The default policy's MTP draft count (`zig/src/hip/policy.zig:15`).
pub const DEFAULT_POLICY_DRAFTS: u32 = 3;

/// The policy's `--mtp-drafts` capped at the head's.
///
/// Upstream: `facts.zig:11  pub fn capDrafts`.
#[must_use]
pub fn cap_drafts(asked: u8) -> u32 {
    MTP_MAX_DRAFTS.min(u32::from(asked))
}

/// A shared round's copy window and a lone stream's first: the pending row
/// and three copies; lone runs grow past it.
const SHARED_COPY_ROWS: u32 = 4;

/// Most head drafts a stream chains in a shared round; a lone stream chains
/// the policy's drafts.
///
/// Upstream: `facts.zig:19  pub const shared_chain_drafts`.
pub const SHARED_CHAIN_DRAFTS: u32 = 3;

/// The lane core's facts of a loaded model: `drafting` names a head that
/// drafts, `drafts` its capped chains.
///
/// Upstream: `facts.zig:22  pub fn factsFor`.
#[must_use]
pub fn facts_for(
    exact_width: u32,
    streams: usize,
    drafting: bool,
    drafts: u32,
) -> LaneModel<'static> {
    LaneModel {
        exact_width,
        first_copy_rows: SHARED_COPY_ROWS,
        gpu_tokens: false,
        mtp: drafting,
        speculate: drafting,
        speculate_early: false,
        drafts,
        shared_mtp_cap: SHARED_CHAIN_DRAFTS,
        hidden_rows: true,
        batch_rows: exact_width * streams as u32,
        max_streams: streams as u32,
        draft_streams: drafting,
        ..LaneModel::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_lanes::config::Config as LaneConfig;

    /// Mirrors `facts.zig:39  test "the shared round's copy window: the lane core takes three copies, a lone stream the whole window"`.
    #[test]
    fn shared_copy_window_and_lone_stream() {
        let facts = facts_for(MAX_WINDOW as u32, 2, true, 3);
        let cfg = LaneConfig::new(&facts, MAX_WINDOW as u32, MTP_MAX_DRAFTS).unwrap();
        assert_eq!(cfg.first_copy, 3);
        assert_eq!(cfg.max_copy, 7);
        assert_eq!(cfg.base_width, 4);
    }

    /// Mirrors `facts.zig:48  test "the extracted facts retain the loaded head drafting mode"`.
    #[test]
    fn extracted_facts_retain_drafting_mode() {
        for drafting in [false, true] {
            let facts = facts_for(MAX_WINDOW as u32, 2, drafting, 3);
            assert_eq!(drafting, facts.draft_streams);
        }
    }

    /// Mirrors `facts.zig:55  test "the facts cap shared chains at three, and the default policy asks the lane core for three drafts"`.
    #[test]
    fn facts_cap_shared_chains_at_three() {
        let asked = DEFAULT_POLICY_DRAFTS;
        let facts = facts_for(MAX_WINDOW as u32, 1, true, asked);
        let cfg = LaneConfig::new(&facts, MAX_WINDOW as u32, MTP_MAX_DRAFTS).unwrap();
        assert_eq!(cfg.most_drafts, 3);
        assert_eq!(cfg.shared_mtp_cap, 3);
        let deep_facts = facts_for(MAX_WINDOW as u32, 1, true, 7);
        let deep = LaneConfig::new(&deep_facts, MAX_WINDOW as u32, MTP_MAX_DRAFTS).unwrap();
        assert_eq!(deep.most_drafts, 7);
        assert_eq!(deep.shared_mtp_cap, 3);
    }
}
