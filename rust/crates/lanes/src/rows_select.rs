//! Select a compatible disk restore by feasible memory and estimated time
//! saved over the RAM prefix.
//!
//! Port of `zig/src/core/rows_select.zig` (100 lines).

use tensorfold_core::rows_chain::Span;

use crate::prompt_cache::{Entry, Snapshots, Store};
use crate::rows_store::Rows;

/// What a restore may use: a compatible disk state, the restore candidate,
/// and the read's estimated seconds.
///
/// Upstream: `rows_select.zig:7  pub const Choice`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Choice {
    pub disk: Option<usize>,
    pub restore: Option<usize>,
    pub read_seconds: f64,
}

/// Upstream: `rows_select.zig:13  pub fn choose`.
pub fn choose<F: Snapshots>(
    s: &mut Store<F>,
    prompt: &[u32],
    starts: &[u32],
    spans: &[Span],
    have: Option<u64>,
) -> Choice {
    choose_at(s, prompt, starts, spans, have, None)
}

/// A refused disk restore gets only the next-longest compatible, affordable
/// state strictly below it.
///
/// Upstream: `rows_select.zig:18  pub fn shorter`.
pub fn shorter<F: Snapshots>(
    s: &mut Store<F>,
    prompt: &[u32],
    starts: &[u32],
    spans: &[Span],
    have: Option<u64>,
    before: u32,
) -> Choice {
    choose_at(s, prompt, starts, spans, have, Some(before))
}

fn choose_at<F: Snapshots>(
    s: &mut Store<F>,
    prompt: &[u32],
    starts: &[u32],
    spans: &[Span],
    have: Option<u64>,
    before: Option<u32>,
) -> Choice {
    let Some(room) = capacity(s, have) else {
        return Choice::default();
    };
    let from = have
        .and_then(|id| s.entries.iter().find(|e| e.id == id))
        .map(|e| e.at)
        .unwrap_or(0);
    let Store { disk, family, .. } = s;
    let Some(r) = disk.as_mut() else {
        return Choice::default();
    };
    let mut out = Choice::default();
    let mut best_saved: f64 = 0.0;
    for (i, state) in r.states.iter().enumerate() {
        if let Some(at) = before
            && state.at >= at
        {
            continue;
        }
        if r.blank_bytes(family, state.at) > room {
            continue;
        }
        if !r.matches(state, prompt, starts, spans) {
            continue;
        }
        if out
            .disk
            .is_none_or(|d| state.at > r.states[d].at)
        {
            out.disk = Some(i);
        }
        if state.at <= from {
            continue;
        }
        if before.is_some() {
            if out
                .restore
                .is_none_or(|d| state.at > r.states[d].at)
            {
                out.restore = Some(i);
            }
            continue;
        }
        if let Some(saved) = saved_seconds(r, i, from) {
            if saved <= 0.0 || saved.is_nan() {
                continue;
            }
            if let Some(d) = out.restore
                && (saved < best_saved
                    || (saved == best_saved && state.at <= r.states[d].at))
            {
                continue;
            }
            best_saved = saved;
        } else if let Some(d) = out.restore
            && state.at <= r.states[d].at
        {
            continue;
        }
        out.restore = Some(i);
        out.read_seconds = read_seconds(r, i).unwrap_or(0.0);
    }
    if let Some(i) = out.restore {
        out.disk = Some(i);
        out.read_seconds = read_seconds(r, i).unwrap_or(0.0);
    }
    out
}

fn capacity<F: Snapshots>(s: &mut Store<F>, have: Option<u64>) -> Option<u64> {
    let mut reclaimable: u64 = 0;
    let mut protected: usize = 0;
    let spare_only = s.family.has_spare()
        && !s.family.has_trim()
        && !s.family.has_reuses();
    for e in &s.entries {
        // Unborrowed entries reclaim space; spare-only pools skip ancestors
        // of protected entries.
        if Some(e.id) == have || e.borrowers > 0 {
            protected += 1;
        } else if !spare_only || !held_by_protected(s, e, have) {
            reclaimable = reclaimable.saturating_add(e.bytes);
        }
    }
    if protected >= s.most {
        return None;
    }
    // a pool that reuses spare storage without trimming it: a read takes
    // spare or evicted pages
    if s.family.has_reuses() && !s.family.has_trim() {
        return Some(s.spare().saturating_add(reclaimable));
    }
    let fixed = s
        .held
        .saturating_sub(reclaimable)
        .saturating_add(if !s.family.has_trim() { s.spare() } else { 0 });
    if fixed > s.budget {
        return None;
    }
    Some(s.budget - fixed)
}

/// Scan protected entries for prefix matches, conservatively counting
/// separately backed matches as held.
fn held_by_protected<F: Snapshots>(
    s: &Store<F>,
    e: &Entry,
    have: Option<u64>,
) -> bool {
    for p in &s.entries {
        if p.id == e.id || !(Some(p.id) == have || p.borrowers > 0) {
            continue;
        }
        let at = e.at as usize;
        if p.at > e.at
            && p.tokens.len() >= at
            && e.tokens.len() >= at
            && p.tokens[..at] == e.tokens[..at]
        {
            return true;
        }
    }
    false
}

/// Upstream: `rows_select.zig:80  pub fn knownRate`.
pub fn known_rate(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

/// Upstream: `rows_select.zig:84  pub fn readSeconds`.
pub fn read_seconds(r: &Rows, i: usize) -> Option<f64> {
    if !known_rate(r.read_rate) {
        return None;
    }
    let state = &r.states[i];
    let seconds = state.own.saturating_add(state.rows) as f64 / r.read_rate;
    if seconds.is_finite() { Some(seconds) } else { None }
}

/// Upstream: `rows_select.zig:91  pub fn savedSeconds`.
pub fn saved_seconds(r: &Rows, i: usize, from: u32) -> Option<f64> {
    if !known_rate(r.prefill_rate) || !known_rate(r.read_rate) {
        return None;
    }
    let read = read_seconds(r, i)?;
    let prefill = r.states[i].at.saturating_sub(from) as f64 / r.prefill_rate;
    if prefill.is_finite() {
        Some(prefill - read)
    } else {
        Some(f64::NEG_INFINITY)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port-added walk pins the rate predicates and the tie arithmetic
    /// (upstream's seven selection walks ride with the store rig later).
    #[test]
    fn rates_and_read_time_are_bounded() {
        assert!(known_rate(1.0));
        assert!(!known_rate(0.0));
        assert!(!known_rate(-1.0));
        assert!(!known_rate(f64::NAN));
        assert!(!known_rate(f64::INFINITY));
        let mut r = crate::rows_store::Rows::default();
        r.read_rate = 1000.0;
        r.prefill_rate = 100.0;
        r.states.push(crate::rows_store::State {
            at: 30,
            own: 400,
            ..crate::rows_store::State::default()
        });
        assert_eq!(read_seconds(&r, 0), Some(0.4));
        let saved = saved_seconds(&r, 0, 10).unwrap();
        assert!((saved + 0.2).abs() < 1e-12);
        r.read_rate = 0.0;
        assert_eq!(read_seconds(&r, 0), None);
        assert_eq!(saved_seconds(&r, 0, 0), None);
    }
}

#[cfg(test)]
mod selection_tests {
    use super::*;
    use crate::prompt_cache::{Entry, Rules};
    use crate::rows_fake::Fake;
    use crate::rows_read::{Resume, ResumeFrom, resumable};
    use crate::rows_store::{self, Rows, State};
    use tensorfold_core::rows_chain::Keying;

    struct Rig {
        family: Fake,
        store: Store<Fake>,
        prompt: Vec<u32>,
    }

    impl Rig {
        fn new() -> Rig {
            let prompt: Vec<u32> = (0..64).map(|i| 101 + i * 7).collect();
            let family = Fake::default();
            family.with(|f| f.prompt = prompt.clone());
            let mut store = Store::new(
                family.clone(),
                Rules { lookahead: 1, min_prompt: 0, min_gap: 1, ..Rules::default() },
                1 << 20,
            );
            let mut disk = Rows::default();
            disk.keying = Keying {
                identity: 17,
                block: rows_store::BLOCK_TOKENS,
                lookahead: 1,
                ..Keying::default()
            };
            disk.cap = 1 << 30;
            disk.daily = 1 << 30;
            disk.read_rate = 1000.0;
            disk.prefill_rate = 100.0;
            disk.sync_writes = true;
            store.disk = Some(disk);
            Rig { family, store, prompt }
        }

        fn add(&mut self, at: u32, cost: u64) {
            let tokens = self.prompt[..at as usize + 1].to_vec();
            self.store
                .disk
                .as_mut()
                .unwrap()
                .states
                .push(State {
                    name: [0; 32],
                    at,
                    tokens,
                    spans: Vec::new(),
                    starts: Vec::new(),
                    own: cost,
                    rows: 0,
                    used: 0,
                    shared: false,
                    written_s: None,
                });
        }

        fn status(&mut self) -> Resume {
            self.family.with(|f| f.prompt = self.prompt.clone());
            resumable(&mut self.store, &self.prompt, &[], &[])
        }

        fn bytes(&self, at: u32) -> u64 {
            crate::prompt_cache::Snapshots::bytes(&self.family, at)
        }

        fn hold(&mut self, at: u32) -> u64 {
            let disk = self.store.disk.take();
            self.family.with(|f| {
                f.at = at;
                f.prompt = self.prompt.clone();
            });
            assert!(self.store.keep(&self.prompt, at, std::ptr::null_mut(), &[], &[]));
            self.store.disk = disk;
            self.store.entries.last().unwrap().id
        }

        fn entry_mut(&mut self, id: u64) -> &mut Entry {
            self.store.entries.iter_mut().find(|e| e.id == id).unwrap()
        }
    }

    /// Mirrors `rows_select_test.zig:47`: loose, tight and reduced budgets
    /// choose feasible prefixes only.
    #[test]
    fn loose_tight_and_reduced_budgets_choose_feasible_prefixes_only() {
        let mut x = Rig::new();
        x.add(10, 20);
        x.add(30, 1000);
        x.store.disk.as_mut().unwrap().prefill_rate = 0.0;
        assert_eq!(x.status().disk, 30);
        let b10 = x.bytes(10);
        x.store.budget = b10;
        assert_eq!(x.status().disk, 10);
        assert_eq!(x.status().from, ResumeFrom::Disk);
        x.store.budget = b10 - 1;
        let st = x.status();
        assert_eq!(st.from, ResumeFrom::None);
        assert_eq!(st.disk, 0);
        assert_eq!(x.store.counts.evicted, 0);
        assert_eq!(x.store.disk.as_ref().unwrap().counts.reads, 0);
        x.store.disk = None;
        assert_eq!(x.status().from, ResumeFrom::None);
    }

    /// Mirrors `rows_select_test.zig:65`: the greatest saved time beats the
    /// longest or cheapest file.
    #[test]
    fn the_greatest_saved_time_beats_the_longest_or_cheapest_file() {
        let mut x = Rig::new();
        x.add(8, 70);
        x.add(10, 20);
        x.add(20, 150);
        x.add(30, 400);
        let status = x.status();
        assert_eq!(status.from, ResumeFrom::Disk);
        assert_eq!(status.disk, 10);
        assert_eq!(status.disk_bytes, 20);
        assert!((status.seconds - 0.56).abs() < 1e-12);
        let _ = x.hold(15);
        let cached = x.status();
        assert_eq!(cached.from, ResumeFrom::Ram);
        assert_eq!(cached.ram, 15);
        assert!((cached.seconds - 0.49).abs() < 1e-12);
    }

    /// Mirrors `rows_select_test.zig:81`: equal savings and unknown rates
    /// preserve deterministic longest feasible ties.
    #[test]
    fn equal_savings_and_unknown_rates_preserve_longest_ties() {
        for reverse in [false, true] {
            let mut x = Rig::new();
            {
                let d = x.store.disk.as_mut().unwrap();
                d.prefill_rate = 64.0;
                d.read_rate = 128.0;
            }
            x.add(if reverse { 16 } else { 8 }, if reverse { 31 } else { 15 });
            x.add(if reverse { 8 } else { 16 }, if reverse { 15 } else { 31 });
            assert_eq!(x.status().disk, 16);
            for rate in [0.0, -1.0, f64::NAN, f64::INFINITY] {
                x.store.disk.as_mut().unwrap().prefill_rate = rate;
                let st = x.status();
                assert_eq!(st.from, ResumeFrom::Disk);
                assert_eq!(st.disk, 16);
                assert!(st.seconds.is_finite());
                let d = x.store.disk.as_mut().unwrap();
                d.prefill_rate = 64.0;
                d.read_rate = rate;
                let st = x.status();
                assert_eq!(st.from, ResumeFrom::Disk);
                assert_eq!(st.disk, 16);
                assert!(st.seconds.is_finite());
                let d = x.store.disk.as_mut().unwrap();
                d.read_rate = 128.0;
            }
        }
    }

    /// Mirrors `rows_select_test.zig:103`: protected bytes and slots leave
    /// borrowers and fallback untouched.
    #[test]
    fn protected_bytes_and_slots_leave_borrowers_and_fallback_untouched() {
        let mut x = Rig::new();
        x.add(10, 20);
        let one = x.hold(5);
        let two = x.hold(6);
        x.entry_mut(one).borrowers = 1;
        x.entry_mut(two).borrowers = 1;
        let held = x.store.held;
        let b10 = x.bytes(10);
        x.store.budget = held + b10 - 1;
        let st = x.status();
        assert_eq!(st.from, ResumeFrom::Ram);
        assert_eq!(st.ram, 6);
        for slots in [0usize, 2, 10] {
            x.store.most = slots;
            assert_eq!(x.status().from, ResumeFrom::Ram);
            assert_eq!(x.store.held, held);
            let e1 = x.store.entries.iter().find(|e| e.id == one).unwrap();
            let e2 = x.store.entries.iter().find(|e| e.id == two).unwrap();
            assert_eq!((e1.borrowers, e2.borrowers), (1, 1));
            assert_eq!(x.store.counts.evicted, 0);
        }
        x.store.budget += 1;
        x.store.most = 3;
        let st = x.status();
        assert_eq!(st.from, ResumeFrom::Disk);
        assert_eq!(st.disk, 10);
        x.store.most = 2;
        assert_eq!(x.status().from, ResumeFrom::Ram);
    }

    /// Mirrors `rows_select_test.zig:129`: lookahead roles and planned chunk
    /// boundaries remain compatible.
    #[test]
    fn lookahead_roles_and_planned_boundaries_remain_compatible() {
        let mut x = Rig::new();
        x.add(10, 1);
        x.prompt[10] += 1;
        assert_eq!(x.status().from, ResumeFrom::None);
        x.prompt[10] -= 1;
        assert_eq!(x.status().from, ResumeFrom::Disk);
        let spans = vec![[2u32, 10]];
        x.store.disk.as_mut().unwrap().states[0].spans = spans;
        assert_eq!(x.status().from, ResumeFrom::None);
        let requested = vec![[2u32, 15]];
        assert_eq!(
            resumable(&mut x.store, &x.prompt, &[], &requested).from,
            ResumeFrom::Disk
        );
        x.store.disk.as_mut().unwrap().keying.planned = true;
        let starts = vec![3u32, 8];
        x.store.disk.as_mut().unwrap().states[0].starts = starts;
        assert_eq!(
            resumable(&mut x.store, &x.prompt, &[3, 8, 10, 20], &requested).from,
            ResumeFrom::Disk
        );
        assert_eq!(
            resumable(&mut x.store, &x.prompt, &[3, 7, 10, 20], &requested).from,
            ResumeFrom::None
        );
        assert_eq!(
            resumable(&mut x.store, &x.prompt, &[3, 8, 11, 20], &requested).from,
            ResumeFrom::None
        );
    }

    /// Mirrors `rows_select_test.zig:150`: a spare-only pool counts other
    /// unborrowed entries as reclaimable.
    #[test]
    fn a_spare_only_pool_counts_other_unborrowed_entries_as_reclaimable() {
        let mut x = Rig::new();
        x.family.with(|f| f.has_spare = true);
        x.add(30, 20);
        let other: Vec<u32> = (0..64).map(|i| 9001 + i * 3).collect();
        x.family.with(|f| f.prompt = other.clone());
        let disk = x.store.disk.take();
        x.family.with(|f| f.at = 5);
        assert!(x.store.keep(&other, 5, std::ptr::null_mut(), &[], &[]));
        x.store.disk = disk;
        x.family.with(|f| f.prompt = x.prompt.clone());
        let unrelated = x.store.entries.last().unwrap().id;
        let unrelated_bytes = x.store.entries.last().unwrap().bytes;
        let _ = x.hold(6);
        let b30 = x.bytes(30);
        x.store.budget = x.store.held - unrelated_bytes + b30;
        let st = x.status();
        assert_eq!(st.from, ResumeFrom::Disk);
        assert_eq!(st.disk, 30);
        assert_eq!(x.store.counts.evicted, 0);
        x.entry_mut(unrelated).borrowers = 1;
        assert_eq!(x.status().from, ResumeFrom::Ram);
    }

    /// Mirrors `rows_select_test.zig:184`: a spare-only pool does not count an
    /// ancestor of a protected entry.
    #[test]
    fn a_spare_only_pool_does_not_count_a_protected_ancestor() {
        let mut x = Rig::new();
        x.family.with(|f| f.has_spare = true);
        x.add(30, 20);
        let ancestor = x.hold(5);
        let _ = x.hold(6);
        let ancestor_bytes = x
            .store
            .entries
            .iter()
            .find(|e| e.id == ancestor)
            .unwrap()
            .bytes;
        let b30 = x.bytes(30);
        x.store.budget = x.store.held - ancestor_bytes + b30;
        assert_eq!(x.status().from, ResumeFrom::Ram);
        // with trim the same entry counts
        x.family.with(|f| f.has_trim = true);
        let st = x.status();
        assert_eq!(st.from, ResumeFrom::Disk);
        assert_eq!(st.disk, 30);
    }
    /// The port-added walk drives the fixture's pass and fresh sum: a pass
    /// from zero keeps at its marks and ends at the fresh sum.
    #[test]
    fn the_fake_family_pass_keeps_at_its_marks_and_sums_like_fresh() {
        let mut x = Rig::new();
        let prompt = x.prompt.clone();
        let plan = crate::prompt_cache::Plan { from: 0, marks: vec![8, 16], why: Default::default(), miss: None };
        let sum = x.family.pass(&mut x.store, &plan);
        assert_eq!(sum, crate::rows_fake::fresh(&prompt));
        assert_eq!(x.store.entries.len(), 2);
    }
}
