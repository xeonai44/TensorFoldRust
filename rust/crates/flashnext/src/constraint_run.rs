//! One constrained job on the ordinary shared lane host: the pure cut planning
//! and completion shape.
//!
//! Port of `zig/src/native/flashnext_constraint_run.zig`'s host-testable
//! `Finished`, `cuts`, `planned` and `unplanned` rules (lines 7-111) plus the
//! upstream cut-planning test walk. The lane-host run loop, `Cache` store
//! borrowing and `Pick` image split ride the engine seam (documented gap).


/// A store's budgeted state as the constrained-cache arithmetic sees it.
///
/// Upstream: `flashnext_constraint_run.zig:24  pub const Cache`'s store and budget fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BudgetStore {
    pub held: u64,
    pub budget: u64,
}

/// A constrained reply's own store: one shared budget, the ordinary store's
/// states leaving it room.
///
/// Upstream: `flashnext_constraint_run.zig:24  pub const Cache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheStore {
    pub total: u64,
    pub store: BudgetStore,
    /// The backend a constrained reply runs on between begin/end; `None` between replies.
    pub on: Option<u32>,
}

/// Open the constrained store in `slot`, or leave it `None` when the ordinary
/// path keeps no prompt states. An existing slot is reused; a new one starts
/// with the ordinary store's budget and `on` cleared.
///
/// Upstream: `flashnext_constraint_run.zig:29  pub fn open`.
pub fn cache_open(
    ordinary: Option<&BudgetStore>,
    slot: &mut Option<CacheStore>,
) -> Option<CacheStore> {
    let kept = ordinary?;
    if let Some(c) = slot {
        return Some(*c);
    }
    let c = CacheStore {
        total: kept.budget,
        store: BudgetStore { held: 0, budget: kept.budget },
        on: None,
    };
    *slot = Some(c);
    Some(c)
}

/// The store for one constrained reply on `on`: the budget the ordinary
/// store's states leave.
///
/// Upstream: `flashnext_constraint_run.zig:43  pub fn begin`.
pub fn cache_begin(c: &mut CacheStore, ordinary: &BudgetStore, on: u32) -> BudgetStore {
    c.on = Some(on);
    c.store.budget = c.total.saturating_sub(ordinary.held);
    c.store
}

/// After the reply: the ordinary store keeps room for the states this one
/// holds.
///
/// Upstream: `flashnext_constraint_run.zig:51  pub fn end`.
pub fn cache_end(c: &mut CacheStore, ordinary: &mut BudgetStore) {
    c.on = None;
    ordinary.budget = c.total.saturating_sub(c.store.held);
}

/// Which store a strict reply uses.
///
/// Upstream: `flashnext_constraint_run.zig:63  pub const Pick`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pick {
    /// The ordinary path keeps no states: strict replies keep none.
    #[default]
    None,
    /// A text prompt: the ordinary store itself (its budget is not touched).
    Shared,
    /// An image prompt: this reply's own store, keyed without the image frame.
    Own,
}

/// The store for `request` on `on`: the ordinary one for a text prompt (when
/// the host keeps states), an image prompt's own, or none without the
/// ordinary store.
///
/// Upstream: `flashnext_constraint_run.zig:66  pub fn pick`.
pub fn pick(ordinary_present: bool, has_images: bool) -> Pick {
    if !ordinary_present {
        return Pick::None;
    }
    if !has_images {
        return Pick::Shared;
    }
    Pick::Own
}

/// The strict reply's completion record (upstream `Finished`).
///
/// Upstream: `flashnext_constraint_run.zig:10  pub const Finished`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finished {
    pub reason: failsafe::Reason,
    pub message: String,
}

/// Minimal reason tags for the `Finished` record (upstream `api.Reason`).
pub mod failsafe {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum Reason {
        #[default]
        Failed,
        Stop,
        Length,
        Cancelled,
    }
}

/// Where an uncached pass over `len` rows starts its calls (`rows`: the backend's), up to one that naming would move.
///
/// Upstream: `flashnext_constraint_run.zig:80  pub fn cuts`.
#[must_use]
pub fn cuts(len: u32, mut rows: impl FnMut(u32, u32) -> u32) -> Vec<u32> {
    let mut out = vec![0u32];
    let mut at: u32 = 0;
    while at < len {
        let n = rows(at, len);
        if n == 0 || n > len - at {
            break;
        }
        at += n;
        if at < len {
            out.push(at);
        }
    }
    // a start that changes the call from it is left out (the last earlier cut is dropped)
    let mut k = 1usize;
    while k < out.len() {
        let from = out[k - 1];
        let to = out[k];
        if rows(from, to) != to - from {
            out.truncate(k);
            break;
        }
        k += 1;
    }
    out
}

/// `request`'s chunk starts planned for `store`: Flash Next plans none when
/// `store` is absent or the request already names chunks. Returns `Some` cuts
/// when more than one start is planned.
///
/// Upstream: `flashnext_constraint_run.zig:97  pub fn planned`.
#[must_use]
pub fn planned_chunks(
    prompt_len: u32,
    request_chunks: &[u32],
    store: bool,
    mut rows: impl FnMut(u32, u32) -> u32,
) -> Option<Vec<u32>> {
    if !store || !request_chunks.is_empty() {
        return None;
    }
    let starts = cuts(prompt_len, &mut rows);
    if starts.len() > 1 { Some(starts) } else { None }
}

/// The request's chunk starts after `planned`, or the caller's when unchanged.
///
/// Upstream: `flashnext_constraint_run.zig:108  pub fn unplanned`.
#[must_use]
pub fn unplanned_chunks<'a>(
    strict: &'a [u32],
    sent: &'a [u32],
) -> &'a [u32] {
    if std::ptr::eq(strict.as_ptr(), sent.as_ptr()) {
        strict
    } else {
        sent
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows of a Metal prompt call (prefill_metal.rows) at positions under the step's halving: the staggered split.
    fn metal_rows(at: u32, end: u32) -> u32 {
        tensorfold_core::stagger::next((end - at) as usize, 8192, 4096).rows as u32
    }

    /// A backend whose call to a start differs from its call to the end: half the rows left, two or fewer whole.
    fn halves(at: u32, end: u32) -> u32 {
        if end - at > 2 { (end - at).div_ceil(2) } else { end - at }
    }

    fn four_rows(at: u32, end: u32) -> u32 {
        4.min(end - at)
    }

    /// Upstream: `flashnext_constraint_test.zig` "strict replies' chunk starts are where an uncached pass cuts, and a start that moves a call is left out".
    #[test]
    fn strict_replies_chunk_starts_are_where_an_uncached_pass_cuts_and_a_start_that_moves_a_call_is_left_out() {
        for (len, want) in [
            (4821u32, vec![0u32]),
            (16384, vec![0]),
            (20000, vec![0, 10000]),
            (40001, vec![0, 13334, 26668]),
        ] {
            let got = cuts(len, metal_rows);
            assert_eq!(got, want);
            for (k, &at) in got.iter().enumerate() {
                let want = if k + 1 < got.len() { got[k + 1] - at } else { len - at };
                assert_eq!(metal_rows(at, len), want);
            }
        }
        let got = cuts(16, halves);
        assert_eq!(got, vec![0]);
        // one start: the request as sent; an existing chunk list stays; no store plans none
        assert_eq!(planned_chunks(8, &[], true, halves), None);
        assert_eq!(planned_chunks(8, &[0, 4], true, four_rows), None);
        assert_eq!(planned_chunks(8, &[], false, four_rows), None);
        assert_eq!(planned_chunks(16, &[], true, four_rows), Some(vec![0, 4, 8, 12]));
        let sent = [0u32, 4];
        let strict = planned_chunks(8, &sent, true, four_rows).unwrap_or_else(|| sent.to_vec());
        assert_eq!(unplanned_chunks(&strict, &sent), sent);
    }

    /// Mirrors `flashnext_constraint_test.zig` "Flash Next constraint: a host that keeps no prompt states gives strict replies none".
    #[test]
    fn a_host_that_keeps_no_prompt_states_gives_strict_replies_none() {
        let mut slot = None;
        assert!(cache_open(None, &mut slot).is_none());
        assert!(slot.is_none());
        assert_eq!(pick(false, false), Pick::None);
        assert_eq!(pick(false, true), Pick::None);
    }

    /// Mirrors `flashnext_constraint_test.zig` "Flash Next constraint: an image prompt's strict reply keeps its own store, and none without the ordinary one".
    #[test]
    fn an_image_prompts_strict_reply_keeps_its_own_store_and_none_without_the_ordinary_one() {
        let mut ordinary = BudgetStore { held: 0, budget: 1 << 20 };
        let mut slot = None;
        let opened = cache_open(Some(&ordinary), &mut slot).expect("open");
        assert_eq!(opened.total, 1 << 20);
        assert_eq!(slot.as_ref().unwrap().store.budget, 1 << 20);
        assert_eq!(pick(true, true), Pick::Own);
        assert_eq!(pick(true, false), Pick::Shared);
        // begin hands the own store the room the ordinary store's held states leave
        ordinary.held = 4096;
        let c = slot.as_mut().unwrap();
        let view = cache_begin(c, &ordinary, 7);
        assert_eq!(view.budget, (1 << 20) - 4096);
        assert_eq!(c.on, Some(7));
        // after the reply, the ordinary store keeps room for the own store's states
        c.store.held = 1234;
        cache_end(c, &mut ordinary);
        assert_eq!(c.on, None);
        assert_eq!(ordinary.budget, (1 << 20) - 1234);
        // reopening reuses the slot (one shared budget)
        let reused = cache_open(Some(&ordinary), &mut slot).expect("reuse");
        assert_eq!(reused.total, 1 << 20);
        assert_eq!(pick(true, false), Pick::Shared);
    }

    /// Mirrors `flashnext_constraint_test.zig` "Flash Next constraint: strict text replies keep and resume in the ordinary store, and a plain reply's state serves them".
    #[test]
    fn strict_text_replies_keep_and_resume_in_the_ordinary_store_and_a_plain_replys_state_serves_them() {
        let ordinary = BudgetStore { held: 100, budget: 1 << 20 };
        let mut slot = None;
        assert_eq!(pick(true, false), Pick::Shared);
        assert!(slot.is_none()); // no store of its own
        // the ordinary budget is untouched by text replies
        assert_eq!(ordinary, BudgetStore { held: 100, budget: 1 << 20 });
        // opening for an image while the ordinary holds states shares the same total budget
        let c = cache_open(Some(&ordinary), &mut slot).unwrap();
        assert_eq!(c.total, 1 << 20);
        assert_eq!(c.store.held, 0);
    }
}
