//! GLM CUDA's kept-state disk admission: the TF_KV_SHARE/more-ranks-than-
//! prefixes refusals and the store's spill policy.
//!
//! Port of `zig/src/native/cuda_glm_disk.zig`'s `serves`, `refusal` and the
//! store options of `open` (lines 132-215). The multi-rank image, routing and
//! rank wire stay in the GLM CUDA runtime layer.

use tensorfold_engine::open::Spill;

/// Why a GLM kept-state attach is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// `TF_KV_SHARE` leaves a kept state's prefix pages in the pool's prompt cache, outside the lease the image reads.
    KvShareWithLearnConversations,
    /// More ranks than the eight-header prefix buffer holds.
    TooManyRanks,
}

impl Refusal {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Refusal::KvShareWithLearnConversations => "KvShareWithLearnConversations",
            Refusal::TooManyRanks => "TooManyRanks",
        }
    }
}

/// The entries whose kept states this store holds: GLM-5.3-Flash's and full GLM-5.3's, one engine.
///
/// Upstream: `cuda_glm_disk.zig:16  pub fn serves`.
#[must_use]
pub fn serves(model_type: &str) -> bool {
    matches!(model_type, "glm5_next" | "glm_moe_dsa")
}

/// What `--learn-conversations` refuses before it reads a rank: `TF_KV_SHARE`,
/// and more ranks than `prefix_buf` holds (8).
///
/// Upstream: `cuda_glm_disk.zig:143  fn refusal`.
///
/// # Errors
/// [`Refusal::KvShareWithLearnConversations`] or [`Refusal::TooManyRanks`].
pub fn refusal(share_pages: bool, world: usize) -> Result<(), Refusal> {
    if share_pages {
        return Err(Refusal::KvShareWithLearnConversations);
    }
    if world > 8 {
        return Err(Refusal::TooManyRanks);
    }
    Ok(())
}

/// The refusal's log words for a flagged model type (full GLM-5.3 vs Flash).
///
/// Upstream: `cuda_glm_disk.zig:148` selection.
#[must_use]
pub fn kv_share_log_name(model_type: &str) -> &'static str {
    if model_type == "glm_moe_dsa" {
        "full GLM-5.3"
    } else {
        "GLM-5.3-Flash"
    }
}

/// The GLM disk store's spill rule: off, since an eviction would gather on
/// rank 0 mid-pass while other ranks wait in the gate's all-reduce.
///
/// Upstream: `cuda_glm_disk.zig:184  fn open`.
#[must_use]
pub fn open_spill() -> Spill {
    Spill::Off
}

/// The store identity's fact words: world, capacity, ring rows, tail, head,
/// scales, drafter presence, then every rank's prefix length.
///
/// Upstream: `cuda_glm_disk.zig:161`.
#[must_use]
#[allow(clippy::too_many_arguments)] // upstream's fact list has the same fields
pub fn identity_facts(
    world: u64,
    capacity: u64,
    ring_rows: u64,
    tail: u64,
    head: bool,
    scales: bool,
    drafter: bool,
    prefixes: &[u64],
) -> Vec<u64> {
    let mut facts = vec![
        world,
        capacity,
        ring_rows,
        tail,
        u64::from(head),
        u64::from(scales),
        u64::from(drafter),
    ];
    facts.extend_from_slice(prefixes);
    facts
}

/// The open options a GLM attach reads under the shared rows store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpenRules<'a> {
    pub root: &'a str,
    pub identity: u64,
    pub lookahead: u32,
    pub planned: bool,
    pub grid: u32,
    pub slots: Option<usize>,
    pub longest: u32,
    pub spill: Spill,
}

impl<'a> OpenRules<'a> {
    /// The options `open(store, o, root, id, longest)` builds, with the store's
    /// rules (`lookahead`, `planned`, `grid`) and the open's identity.
    ///
    /// Upstream: `cuda_glm_disk.zig:196  fn open`.
    #[must_use]
    pub fn of(
        root: &'a str,
        identity: u64,
        lookahead: u32,
        planned: bool,
        grid: u32,
        slots: Option<usize>,
        longest: u32,
    ) -> OpenRules<'a> {
        OpenRules {
            root,
            identity,
            lookahead,
            planned,
            grid,
            slots,
            longest,
            spill: open_spill(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_glm_disk.zig` "GLM disk attach: TF_KV_SHARE and more ranks than the prefixes hold are refused by name".
    #[test]
    fn glm_disk_attach_tf_kv_share_and_more_ranks_than_the_prefixes_hold_are_refused_by_name() {
        assert!(refusal(false, 8).is_ok());
        assert_eq!(refusal(false, 9), Err(Refusal::TooManyRanks));
        assert_eq!(refusal(true, 2), Err(Refusal::KvShareWithLearnConversations));
        assert_eq!(Refusal::TooManyRanks.name(), "TooManyRanks");
        assert_eq!(Refusal::KvShareWithLearnConversations.name(), "KvShareWithLearnConversations");
    }

    /// Port-added: serves covers both GLM CUDA engines; the identity facts are
    /// in rank order and the store's spill stays off.
    #[test]
    fn port_added_serves_identity_facts_and_spill_policy() {
        assert!(serves("glm5_next"));
        assert!(serves("glm_moe_dsa"));
        assert!(!serves("glm4_moe"));
        assert_eq!(kv_share_log_name("glm_moe_dsa"), "full GLM-5.3");
        assert_eq!(kv_share_log_name("glm5_next"), "GLM-5.3-Flash");
        assert_eq!(open_spill(), Spill::Off);
        assert_eq!(
            identity_facts(2, 4096, 16, 3, true, false, true, &[100, 200]),
            vec![2, 4096, 16, 3, 1, 0, 1, 100, 200]
        );
        let rules = OpenRules::of("/learn", 7, 1, true, 0, Some(2), 4096);
        assert_eq!(rules.root, "/learn");
        assert_eq!((rules.identity, rules.lookahead, rules.planned, rules.grid), (7, 1, true, 0));
        assert_eq!((rules.slots, rules.longest, rules.spill), (Some(2), 4096, Spill::Off));
    }
}
