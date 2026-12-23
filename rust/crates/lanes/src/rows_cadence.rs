//! Opt-in imprint write cadence: token floor, coalesced incremental writes,
//! and clean-shutdown maximal tips.
//!
//! Port of `zig/src/core/rows_cadence.zig` (332 lines) — the policy, deferred
//! entry and chain records and the lifecycle first; `admit`, `promoteForSpill`,
//! `flushTips` and the Rows-coupled helpers follow with `Rows`.

use tensorfold_core::rows_chain::{Keying, Name, Span};

use crate::cache_modes;

/// The cadence floor policy.
///
/// Upstream: `rows_cadence.zig:14  pub const Policy`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Policy {
    pub min_tokens: u32,
    pub min_new_tokens: u32,
    pub min_turns: u32,
}

impl Policy {
    /// Whether any of the three floors is set.
    ///
    /// Upstream: `rows_cadence.zig:19  pub fn enabled`.
    pub fn enabled(&self) -> bool {
        self.min_tokens > 0 || self.min_new_tokens > 0 || self.min_turns > 0
    }

    /// Strict startup parsing: malformed values fail fast.
    ///
    /// Upstream: `rows_cadence.zig:24  pub fn fromEnv`.
    pub fn from_env() -> Result<Policy, tensorfold_core::environment::Error> {
        Ok(Policy {
            min_tokens: tensorfold_core::environment_read::read::<u32>("TF_IMPRINT_MIN_TOKENS", 0)?,
            min_new_tokens: tensorfold_core::environment_read::read::<u32>(
                "TF_IMPRINT_MIN_NEW_TOKENS",
                0,
            )?,
            min_turns: tensorfold_core::environment_read::read::<u32>("TF_IMPRINT_MIN_TURNS", 0)?,
        })
    }
}

/// A RAM entry deferred by cadence; `starts` is owned and dropped on every
/// exit path.
///
/// Upstream: `rows_cadence.zig:34  pub const Deferred` (its `*pc.Entry` is the
/// entry's id here, since the entries are values).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Deferred {
    pub entry: u64,
    pub starts: Vec<u32>,
    pub turns: u32,
    pub last_gen: u64,
}

/// One chain record: a state kept or deferred at `at` and the tail token its
/// children continue from.
///
/// Upstream: `rows_cadence.zig:41  const Chain` (upstream private; public here
/// because `Cadence::chains` is a field beside it).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Chain {
    pub at: u32,
    pub born: u32,
    pub tail: u32,
    pub name: Name,
    pub turns: u32,
    pub last_gen: u64,
    pub used: u64,
    pub admitted: bool,
}

/// The cadence state kept on a rows store.
///
/// Upstream: `rows_cadence.zig:52  pub const Cadence`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cadence {
    pub policy: Policy,
    pub deferred: Vec<Deferred>,
    pub chains: Vec<Chain>,
    pub clock: u64,
    pub next_gen: u64,
}

/// The chain records the store keeps at most.
///
/// Upstream: `rows_cadence.zig:53  const chain_cap`.
pub const CHAIN_CAP: usize = 4096;

impl Cadence {
    /// Releases the deferred entries and the chain ledger.
    ///
    /// Upstream: `rows_cadence.zig:60  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.clear_deferred();
        self.deferred = Vec::new();
        self.chains = Vec::new();
    }

    /// Releases the deferred entries' starts.
    ///
    /// Upstream: `rows_cadence.zig:66  pub fn clearDeferred`.
    pub fn clear_deferred(&mut self) {
        self.deferred.clear();
    }

    /// Drops every deferred entry and chain record.
    ///
    /// Upstream: `rows_cadence.zig:71  pub fn reset`.
    pub fn reset(&mut self) {
        self.clear_deferred();
        self.chains.clear();
    }

    /// Removes a RAM entry before the cache frees it, releasing its chunk
    /// starts.
    ///
    /// Upstream: `rows_cadence.zig:77  pub fn drop` (its `*pc.Entry` is the
    /// entry's id here).
    pub fn drop_entry(&mut self, entry: u64) {
        self.deferred.retain(|d| d.entry != entry);
    }
}

/// Whether `a` is a resumable prefix of `b` (including lookahead tokens,
/// decoded spans, and planned starts).
///
/// Upstream: `rows_cadence.zig:245  pub fn isPrefix`.
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn is_prefix(
    keying: Keying,
    a_at: u32,
    a_tokens: &[u32],
    a_spans: &[Span],
    a_starts: &[u32],
    b_at: u32,
    b_tokens: &[u32],
    b_spans: &[Span],
    b_starts: &[u32],
) -> bool {
    if a_at > b_at || a_tokens.len() > b_tokens.len() {
        return false;
    }
    if a_tokens != &b_tokens[..a_tokens.len()] {
        return false;
    }
    if !cache_modes::equal(a_spans, b_spans, a_at) {
        return false;
    }
    if !keying.planned {
        return true;
    }
    if a_at == b_at {
        return a_starts == b_starts;
    }
    tensorfold_core::rows_starts::same_below(b_starts, a_starts, a_at)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port-added walk covers the policy floor and the deferred lifecycle
    /// (upstream's cadence walks need `Rows` and follow with it).
    #[test]
    fn the_policy_and_deferred_lifecycle() {
        assert!(!Policy::default().enabled());
        assert!(Policy { min_tokens: 1, ..Policy::default() }.enabled());
        assert!(Policy { min_new_tokens: 1, ..Policy::default() }.enabled());
        assert!(Policy { min_turns: 1, ..Policy::default() }.enabled());
        let mut c = Cadence::default();
        c.deferred.push(Deferred { entry: 1, starts: vec![4], ..Deferred::default() });
        c.deferred.push(Deferred { entry: 2, starts: vec![8], ..Deferred::default() });
        c.deferred.push(Deferred { entry: 1, starts: vec![12], ..Deferred::default() });
        c.drop_entry(1);
        assert_eq!(c.deferred.len(), 1);
        assert_eq!(c.deferred[0].entry, 2);
        c.chains.push(Chain { at: 4, ..Chain::default() });
        c.reset();
        assert!(c.deferred.is_empty() && c.chains.is_empty());
        c.deferred.push(Deferred { entry: 3, ..Deferred::default() });
        c.deinit();
        assert!(c.deferred.is_empty());
    }

    /// The port-added walk pins the prefix rules over tokens, spans and
    /// planned starts.
    #[test]
    fn a_resumable_prefix_matches_tokens_spans_and_planned_starts() {
        let k = Keying { identity: 1, block: 4, planned: true, ..Keying::default() };
        let toks = [1u32, 2, 3, 4, 5, 6];
        assert!(is_prefix(k, 4, &toks[..4], &[], &[4], 4, &toks[..4], &[], &[4]));
        assert!(is_prefix(k, 4, &toks[..4], &[], &[], 6, &toks[..6], &[], &[4, 6]));
        assert!(is_prefix(k, 4, &toks[..4], &[], &[2], 6, &toks[..6], &[], &[2, 4, 6]));
        assert!(!is_prefix(k, 4, &toks[..4], &[], &[], 6, &toks[..6], &[], &[2, 4, 6]));
        assert!(!is_prefix(k, 4, &toks[..4], &[], &[2], 6, &toks[..6], &[], &[2, 6]));
        assert!(!is_prefix(k, 4, &toks[..4], &[], &[4], 4, &toks[..4], &[], &[2, 4]));
        let unplanned = Keying { planned: false, ..k };
        assert!(is_prefix(unplanned, 4, &toks[..4], &[], &[4], 6, &toks[..6], &[], &[2]));
        assert!(!is_prefix(k, 5, &toks[..5], &[], &[4], 4, &toks[..4], &[], &[4]));
        // spans compare clipped through a_at
        assert!(is_prefix(k, 4, &toks[..4], &[[0, 4]], &[], 6, &toks[..6], &[[0, 99]], &[4, 6]));
        assert!(!is_prefix(k, 4, &toks[..4], &[[0, 3]], &[], 6, &toks[..6], &[[0, 4]], &[4, 6]));
    }
}
