//! Opt-in imprint write cadence: token floor, coalesced incremental writes,
//! and clean-shutdown maximal tips.
//!
//! Port of `zig/src/core/rows_cadence.zig` (332 lines) — the policy, deferred
//! entry and chain records and the lifecycle first; `admit`, `promoteForSpill`,
//! `flushTips` and the Rows-coupled helpers follow with `Rows`.

use tensorfold_core::rows_chain::{self, Keying, Name, Span};

use crate::cache_modes;
use crate::rows_store::Rows;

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

    fn resolve_gen(&mut self, request_gen: u64) -> u64 {
        if request_gen != 0 {
            return request_gen;
        }
        self.next_gen = self.next_gen.wrapping_add(1);
        if self.next_gen == 0 {
            self.next_gen = 1;
        }
        self.next_gen | (1u64 << 63)
    }

    /// True when `e` should be queued now (the caller keeps `own`); false when
    /// consumed, deferred, or skipped. Returns the owned starts when queued.
    ///
    /// Upstream: `rows_cadence.zig:87  pub fn admit`.
    pub fn admit(
        &mut self,
        r: &mut Rows,
        entries: &[crate::prompt_cache::Entry],
        e: &crate::prompt_cache::Entry,
        own: Vec<u32>,
        request_gen: u64,
    ) -> Option<Vec<u32>> {
        let p = self.policy;
        debug_assert!(p.min_tokens == 0 || e.at >= p.min_tokens);
        if already_tracked(r, self, e) {
            return None;
        }
        let continues =
            (request_gen & crate::prompt_cache::CONTINUATION_BIT) != 0;
        let generation = self.resolve_gen(request_gen & !crate::prompt_cache::CONTINUATION_BIT);
        let state_name =
            rows_chain::state(r.keying, &e.tokens, &e.decode_spans, &own, e.at);
        let base = longest_base(r, entries, e.at, &e.tokens, &e.decode_spans, &own);
        let Some(base_at) = base else {
            self.record_chain(
                r.keying,
                e.at,
                e.born,
                &e.tokens,
                &e.decode_spans,
                &own,
                state_name,
                0,
                generation,
                true,
            );
            return Some(own);
        };
        if base_at == e.at {
            if let Some(idx) = r.find(state_name) {
                r.touch(idx);
                return None;
            }
            self.deferred.push(Deferred {
                entry: e.id,
                starts: own,
                turns: 0,
                last_gen: generation,
            });
            return None;
        }
        let delta = e.at - base_at;
        let turns = self.next_turns(
            entries,
            r.keying,
            base_at,
            e.at,
            e.born,
            &e.tokens,
            &e.decode_spans,
            &own,
            generation,
            continues,
        );
        let due = if p.min_new_tokens == 0 && p.min_turns == 0 {
            true
        } else {
            (p.min_new_tokens > 0 && delta >= p.min_new_tokens)
                || (p.min_turns > 0 && turns >= p.min_turns)
        };
        if due {
            self.record_chain(
                r.keying,
                e.at,
                e.born,
                &e.tokens,
                &e.decode_spans,
                &own,
                state_name,
                0,
                generation,
                true,
            );
            return Some(own);
        }
        self.record_chain(
            r.keying,
            e.at,
            e.born,
            &e.tokens,
            &e.decode_spans,
            &own,
            state_name,
            turns,
            generation,
            false,
        );
        self.deferred.push(Deferred {
            entry: e.id,
            starts: own,
            turns,
            last_gen: generation,
        });
        None
    }

    /// Move a deferred entry into `r.queue` on spill eviction; disk-covered
    /// or stopped entries drop cleanly.
    ///
    /// Upstream: `rows_cadence.zig:140  pub fn promoteForSpill`.
    pub fn promote_for_spill(&mut self, r: &mut Rows, e: &crate::prompt_cache::Entry) {
        let Some(i) = self.deferred.iter().position(|d| d.entry == e.id) else {
            return;
        };
        let d = self.deferred.remove(i);
        if r.stopped
            || covered_on_disk(r, e.at, &e.tokens, &e.decode_spans, &d.starts)
        {
            return;
        }
        r.queue.push(crate::rows_write_sync::Queued {
            entry: d.entry,
            starts: d.starts,
            waited: false,
        });
    }

    /// Select eligible maximal tips into `r.queue`; tips covered only by
    /// pending writes stay deferred for retry.
    ///
    /// Upstream: `rows_cadence.zig:158  pub fn flushTips`.
    pub fn flush_tips<F: crate::prompt_cache::Snapshots>(
        &mut self,
        r: &mut Rows,
        family: &mut F,
        entries: &[crate::prompt_cache::Entry],
    ) {
        if self.deferred.is_empty() {
            return;
        }
        let items = std::mem::take(&mut self.deferred);
        let eligible_bit: u8 = 1;
        let keep_bit: u8 = 2;
        let retain_bit: u8 = 4;
        let mut flags = vec![0u8; items.len()];
        for (i, d) in items.iter().enumerate() {
            flags[i] = if flush_eligible(r, family, entries, d.entry) {
                eligible_bit
            } else {
                0
            };
        }
        for (i, d) in items.iter().enumerate() {
            if (flags[i] & eligible_bit) == 0 {
                continue;
            }
            if dominated_by_eligible(r.keying, &items, entries, &flags, i) {
                continue;
            }
            let Some(e) = entry_of(entries, d.entry) else {
                continue;
            };
            if covered_on_disk(r, e.at, &e.tokens, &e.decode_spans, &d.starts) {
                continue;
            }
            if covered_by_pending(r, entries, e.at, &e.tokens, &e.decode_spans, &d.starts) {
                flags[i] |= retain_bit;
                continue;
            }
            flags[i] |= keep_bit;
        }
        let mut retained = Vec::new();
        for (i, d) in items.into_iter().enumerate() {
            if (flags[i] & retain_bit) != 0 {
                retained.push(d);
                continue;
            }
            if (flags[i] & keep_bit) == 0 {
                continue;
            }
            r.queue.push(crate::rows_write_sync::Queued {
                entry: d.entry,
                starts: d.starts,
                waited: false,
            });
        }
        self.deferred = retained;
    }

    #[allow(clippy::too_many_arguments)] // upstream's own signature
    fn next_turns(
        &self,
        entries: &[crate::prompt_cache::Entry],
        keying: Keying,
        base_at: u32,
        at: u32,
        born: u32,
        tokens: &[u32],
        spans: &[Span],
        starts: &[u32],
        generation: u64,
        continues: bool,
    ) -> u32 {
        let mut best_at: u32 = 0;
        let mut found = false;
        let mut best_turns: u32 = 0;
        let mut best_gen: u64 = 0;
        let mut best_born: u32 = 0;
        for d in &self.deferred {
            let Some(de) = entry_of(entries, d.entry) else {
                continue;
            };
            if de.at <= base_at || de.at > at {
                continue;
            }
            if found && de.at <= best_at {
                continue;
            }
            if !is_prefix(
                keying,
                de.at,
                &de.tokens,
                &de.decode_spans,
                &d.starts,
                at,
                tokens,
                spans,
                starts,
            ) {
                continue;
            }
            found = true;
            best_at = de.at;
            best_turns = d.turns;
            best_gen = d.last_gen;
            best_born = de.born;
        }
        for ch in &self.chains {
            if ch.at < base_at || ch.at > at {
                continue;
            }
            if ch.admitted && ch.at > base_at {
                continue;
            }
            if found && ch.at <= best_at {
                continue;
            }
            if ch.at > 0 && tokens.get(ch.at as usize - 1).copied() != Some(ch.tail) {
                continue;
            }
            let Some(prefix_name) =
                chain_name_at(keying, ch.at, at, tokens, spans, starts)
            else {
                continue;
            };
            if prefix_name != ch.name {
                continue;
            }
            found = true;
            best_at = ch.at;
            best_turns = if ch.at == base_at { 0 } else { ch.turns };
            best_gen = ch.last_gen;
            best_born = ch.born;
        }
        if !found {
            return 1;
        }
        if best_gen == generation || (continues && best_born == born) {
            best_turns
        } else {
            best_turns.saturating_add(1)
        }
    }

    #[allow(clippy::too_many_arguments)] // upstream's own signature
    fn record_chain(
        &mut self,
        keying: Keying,
        at: u32,
        born: u32,
        tokens: &[u32],
        spans: &[Span],
        starts: &[u32],
        name: Name,
        turns: u32,
        generation: u64,
        admitted: bool,
    ) {
        self.clock = self.clock.wrapping_add(1);
        let tail: u32 = if at > 0 {
            tokens.get(at as usize - 1).copied().unwrap_or(0)
        } else {
            0
        };
        let rec = Chain {
            at,
            born,
            tail,
            name,
            turns,
            last_gen: generation,
            used: self.clock,
            admitted,
        };
        let mut replaced = false;
        let mut i: usize = 0;
        while i < self.chains.len() {
            let same = self.chains[i].at == at && self.chains[i].name == name;
            if same {
                if !replaced {
                    self.chains[i] = rec.clone();
                    replaced = true;
                    i += 1;
                } else {
                    self.chains.swap_remove(i);
                }
                continue;
            }
            let ch = self.chains[i].clone();
            if ch.at < at
                && (!ch.admitted || ch.last_gen != generation)
                && (ch.at == 0
                    || tokens.get(ch.at as usize - 1).copied() == Some(ch.tail))
                && let Some(prefix_name) =
                    chain_name_at(keying, ch.at, at, tokens, spans, starts)
                && prefix_name == ch.name
            {
                if !replaced {
                    self.chains[i] = rec.clone();
                    replaced = true;
                    i += 1;
                } else {
                    self.chains.swap_remove(i);
                }
                continue;
            }
            i += 1;
        }
        if replaced {
            return;
        }
        if self.chains.len() < CHAIN_CAP {
            self.chains.push(rec);
        } else {
            self.evict_oldest_chain(rec);
        }
    }

    fn evict_oldest_chain(&mut self, rec: Chain) {
        if self.chains.is_empty() {
            return;
        }
        let mut oldest: usize = 0;
        let mut oldest_used = self.chains[0].used;
        for (i, ch) in self.chains.iter().enumerate().skip(1) {
            if ch.used < oldest_used {
                oldest = i;
                oldest_used = ch.used;
            }
        }
        self.chains[oldest] = rec;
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


fn entry_of(entries: &[crate::prompt_cache::Entry], id: u64) -> Option<&crate::prompt_cache::Entry> {
    entries.iter().find(|e| e.id == id)
}

fn flush_eligible<F: crate::prompt_cache::Snapshots>(
    _r: &Rows,
    family: &mut F,
    entries: &[crate::prompt_cache::Entry],
    id: u64,
) -> bool {
    let Some(e) = entry_of(entries, id) else {
        return false;
    };
    if e.expired && e.removed_as != crate::prompt_cache_miss::Reason::Expired {
        return false;
    }
    if let Some(h) = family.rows_image()
        && !h.whole(&e.saved)
    {
        return false;
    }
    true
}

/// A live, current-generation, non-abandoned, non-failed active sliced
/// gather.
fn active_live(r: &Rows) -> Option<&crate::rows_slice::Active> {
    let act = r.sliced.active.as_ref()?;
    let w = r.worker.as_ref()?;
    let j = act.job.as_ref()?;
    if !w.valid(j) || j.is_abandoned() {
        return None;
    }
    if j.is_done() && j.failure_name().is_some() {
        return None;
    }
    Some(act)
}

fn already_tracked(r: &Rows, c: &Cadence, e: &crate::prompt_cache::Entry) -> bool {
    if c.deferred.iter().any(|d| d.entry == e.id) {
        return true;
    }
    if r.queue.iter().any(|q| q.entry == e.id) {
        return true;
    }
    if r.job.as_ref().is_some_and(|j| j.entry == e.id) {
        return true;
    }
    r.sliced
        .active
        .as_ref()
        .is_some_and(|act| act.entry == e.id)
}

/// Longest matching persisted, queued, or live in-flight prefix.
fn longest_base(
    r: &Rows,
    entries: &[crate::prompt_cache::Entry],
    at: u32,
    tokens: &[u32],
    spans: &[Span],
    starts: &[u32],
) -> Option<u32> {
    let mut best: Option<u32> = None;
    for s in &r.states {
        if best.is_some_and(|b| s.at <= b) {
            continue;
        }
        if is_prefix(
            r.keying,
            s.at,
            &s.tokens,
            &s.spans,
            &s.starts,
            at,
            tokens,
            spans,
            starts,
        ) {
            best = Some(s.at);
        }
    }
    for q in &r.queue {
        let Some(e) = entry_of(entries, q.entry) else {
            continue;
        };
        if best.is_some_and(|b| e.at <= b) {
            continue;
        }
        if is_prefix(
            r.keying,
            e.at,
            &e.tokens,
            &e.decode_spans,
            &q.starts,
            at,
            tokens,
            spans,
            starts,
        ) {
            best = Some(e.at);
        }
    }
    if let Some(j) = &r.job
        && let Some(e) = entry_of(entries, j.entry)
        && !best.is_some_and(|b| e.at <= b)
        && is_prefix(
            r.keying,
            e.at,
            &e.tokens,
            &e.decode_spans,
            &j.starts,
            at,
            tokens,
            spans,
            starts,
        )
    {
        best = Some(e.at);
    }
    if let Some(act) = active_live(r)
        && let Some(j) = &act.job
        && !best.is_some_and(|b| j.at <= b)
        && is_prefix(
            r.keying,
            j.at,
            &j.tokens,
            &j.spans,
            &j.starts,
            at,
            tokens,
            spans,
            starts,
        )
    {
        best = Some(j.at);
    }
    if let Some(w) = &r.worker
        && let Some(w_at) = w.longest_matching(|w_at, w_tokens, w_spans, w_starts| {
            is_prefix(
                r.keying,
                w_at,
                w_tokens,
                w_spans,
                w_starts,
                at,
                tokens,
                spans,
                starts,
            )
        })
        && !best.is_some_and(|b| w_at <= b)
    {
        best = Some(w_at);
    }
    best
}

/// True when a state already persisted in `r.states` covers
/// `(at, tokens, spans, starts)`.
fn covered_on_disk(
    r: &Rows,
    at: u32,
    tokens: &[u32],
    spans: &[Span],
    starts: &[u32],
) -> bool {
    r.states.iter().any(|s| {
        is_prefix(
            r.keying,
            at,
            tokens,
            spans,
            starts,
            s.at,
            &s.tokens,
            &s.spans,
            &s.starts,
        )
    })
}

/// True when a queued, sync-active, sliced-active, or live async-worker job
/// covers `(at, tokens, spans, starts)`.
fn covered_by_pending(
    r: &Rows,
    entries: &[crate::prompt_cache::Entry],
    at: u32,
    tokens: &[u32],
    spans: &[Span],
    starts: &[u32],
) -> bool {
    for q in &r.queue {
        if let Some(e) = entry_of(entries, q.entry)
            && is_prefix(
                r.keying,
                at,
                tokens,
                spans,
                starts,
                e.at,
                &e.tokens,
                &e.decode_spans,
                &q.starts,
            )
        {
            return true;
        }
    }
    if let Some(j) = &r.job
        && let Some(e) = entry_of(entries, j.entry)
        && is_prefix(
            r.keying,
            at,
            tokens,
            spans,
            starts,
            e.at,
            &e.tokens,
            &e.decode_spans,
            &j.starts,
        )
    {
        return true;
    }
    if let Some(act) = active_live(r)
        && let Some(j) = &act.job
        && is_prefix(
            r.keying,
            at,
            tokens,
            spans,
            starts,
            j.at,
            &j.tokens,
            &j.spans,
            &j.starts,
        )
    {
        return true;
    }
    if let Some(w) = &r.worker
        && w.longest_matching(|w_at, w_tokens, w_spans, w_starts| {
            is_prefix(
                r.keying,
                at,
                tokens,
                spans,
                starts,
                w_at,
                w_tokens,
                w_spans,
                w_starts,
            )
        })
        .is_some()
    {
        return true;
    }
    false
}

fn chain_name_at(
    keying: Keying,
    prefix_at: u32,
    full_at: u32,
    full_tokens: &[u32],
    full_spans: &[Span],
    full_starts: &[u32],
) -> Option<Name> {
    let len = prefix_at as usize + keying.lookahead as usize;
    if prefix_at > full_at || len > full_tokens.len() {
        return None;
    }
    if !keying.planned {
        return Some(rows_chain::state(
            keying,
            &full_tokens[..len],
            full_spans,
            &[],
            prefix_at,
        ));
    }
    if prefix_at == full_at {
        return Some(rows_chain::state(
            keying,
            &full_tokens[..len],
            full_spans,
            full_starts,
            prefix_at,
        ));
    }
    if !full_starts.contains(&prefix_at) {
        return None;
    }
    let mut n: usize = 0;
    while n < full_starts.len() && full_starts[n] < prefix_at {
        n += 1;
    }
    Some(rows_chain::state(
        keying,
        &full_tokens[..len],
        full_spans,
        &full_starts[..n],
        prefix_at,
    ))
}

fn dominated_by_eligible(
    keying: Keying,
    items: &[Deferred],
    entries: &[crate::prompt_cache::Entry],
    flags: &[u8],
    i: usize,
) -> bool {
    let a = &items[i];
    let Some(ae) = entry_of(entries, a.entry) else {
        return false;
    };
    for (j, b) in items.iter().enumerate() {
        if i == j || (flags[j] & 1) == 0 {
            continue;
        }
        let Some(be) = entry_of(entries, b.entry) else {
            continue;
        };
        if ae.at > be.at {
            continue;
        }
        if ae.at == be.at && j < i {
            continue;
        }
        if is_prefix(
            keying,
            ae.at,
            &ae.tokens,
            &ae.decode_spans,
            &a.starts,
            be.at,
            &be.tokens,
            &be.decode_spans,
            &b.starts,
        ) {
            return true;
        }
    }
    false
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

#[cfg(test)]
mod admit_tests {
    use super::*;
    use crate::prompt_cache::{Entry, Seen};
    use crate::prompt_cache_miss::Reason;
    use crate::rows_store::Rows;

    fn entry(id: u64, tokens: Vec<u32>, at: u32) -> Entry {
        Entry {
            id,
            serial: 0,
            tokens,
            salt: None,
            decode_spans: Vec::new(),
            at,
            saved: Box::new(()),
            bytes: 0,
            born: at,
            used: 0,
            resume_credit: 0,
            last: Vec::new(),
            shared: false,
            seen: Seen::default(),
            branched: false,
            rewind: false,
            intermediate: false,
            ext: Vec::new(),
            borrowers: 0,
            images: Vec::new(),
            image_frame: 0,
            image_noted: false,
            expired: false,
            removed_as: Reason::default(),
            gone: crate::why::Reason::Evicted,
        }
    }

    /// The port-added walk covers a cold cadence seed admitted at once and
    /// the chain record it leaves (upstream's walks need the full store).
    #[test]
    fn a_cold_seed_is_admitted_and_recorded_in_the_chain() {
        let mut r = Rows::default();
        r.keying = Keying {
            identity: 1,
            block: 256,
            lookahead: 0,
            planned: false,
            ..Keying::default()
        };
        let entries = vec![entry(4, vec![1, 2, 3, 4], 4)];
        let mut c = Cadence {
            policy: Policy { min_tokens: 1, min_new_tokens: 0, min_turns: 2 },
            ..Cadence::default()
        };
        let own = c.admit(&mut r, &entries, &entries[0], vec![], 0);
        assert!(own.is_some());
        assert_eq!(c.chains.len(), 1);
        assert!(c.chains[0].admitted);
        assert_eq!(c.chains[0].at, 4);
        assert_eq!(c.chains[0].turns, 0);
    }
}

