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
