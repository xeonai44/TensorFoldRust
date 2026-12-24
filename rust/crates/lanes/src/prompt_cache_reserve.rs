//! Protect queued resumptions, keep the next endpoint and rewind state, trim
//! optional copies to the room left.
//!
//! Port of `zig/src/core/prompt_cache_reserve.zig` (194 lines).

use crate::cache_modes::{self, Span};
use crate::prompt_cache::{is_intermediate, Entry, Snapshots, Store};
use crate::prompt_cache_others;
use crate::prompt_cache_policy;
use std::sync::{Arc, Mutex};
use tensorfold_core::prompt_rules::Warm;

/// Bytes and slots a reservation may use or must leave.
///
/// Upstream: `prompt_cache_reserve.zig:8  pub const Room`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Room {
    pub bytes: u64,
    pub slots: usize,
}

/// The reservation's protection of kept states (an admitted lookup's
/// resumption, another pass's promise) and the room this lookup promises.
///
/// Upstream: `prompt_cache_reserve.zig:9  pub const Guard`. The port's
/// callback is a shareable closure over entry records rather than a raw
/// context pointer and function.
#[derive(Clone)]
pub struct Guard {
    pub needed: Arc<dyn Fn(&Entry) -> bool + Send + Sync>,
    /// true: the callback already selects each job's deepest match.
    pub exact: bool,
    /// Net room promised to other admitted passes.
    pub promised: Room,
    /// This lookup's net promise, owned by its job.
    pub promise: Option<Arc<Mutex<Room>>>,
}

impl Guard {
    /// A guard whose `needed` predicate is `needed`; exact false.
    pub fn new(needed: impl Fn(&Entry) -> bool + Send + Sync + 'static) -> Guard {
        Guard {
            needed: Arc::new(needed),
            exact: false,
            promised: Room::default(),
            promise: None,
        }
    }

    /// A guard that needs nothing (the tests' idle guard).
    pub fn idle() -> Guard {
        Guard::new(|_| false)
    }

    /// Whether the state beside a deeper needed copy is superseded by it.
    ///
    /// Upstream: `prompt_cache_reserve.zig:16  pub fn protects`.
    pub fn protects<F: Snapshots>(&self, s: &Store<F>, e: &Entry) -> bool {
        if !(self.needed)(e) {
            return false;
        }
        if self.exact {
            return true;
        }
        for id in &s.by_position {
            let o = s.entry(*id);
            if o.at <= e.at {
                break;
            }
            if !o.expired
                && o.tokens.len() >= e.tokens.len()
                && o.image_frame == e.image_frame
                && o.tokens[..e.tokens.len()] == e.tokens[..]
                && cache_modes::equal(&o.decode_spans, &e.decode_spans, e.at)
                && (self.needed)(o)
            {
                return false;
            }
        }
        true
    }
}

/// Bytes a new state at `at` would take: 0 when it is already kept.
///
/// Upstream: `prompt_cache_reserve.zig:30  fn newBytes`.
fn new_bytes<F: Snapshots>(s: &Store<F>, prompt: &[u32], at: u32, spans: &[Span]) -> u64 {
    if exists(s, prompt, at, spans) {
        0
    } else {
        s.family.bytes(at)
    }
}

/// Whether a live state at `at` of `prompt` with `spans` is already kept.
///
/// Upstream: `prompt_cache_reserve.zig:34  fn exists`.
fn exists<F: Snapshots>(s: &Store<F>, prompt: &[u32], at: u32, spans: &[Span]) -> bool {
    let n = at as usize + s.rules.lookahead as usize;
    for e in &s.entries {
        if !e.expired
            && e.at == at
            && e.tokens.len() == n
            && n <= prompt.len()
            && e.tokens[..] == prompt[..n]
            && cache_modes::equal(&e.decode_spans, spans, at)
            && s.images_match(e)
        {
            return true;
        }
    }
    false
}

/// The current restore funds its replacement only when no other borrower or
/// branch will still need it.
///
/// Upstream: `prompt_cache_reserve.zig:45  fn reclaimable`.
fn reclaimable<F: Snapshots>(
    s: &Store<F>,
    from: Option<u64>,
    prompt: &[u32],
    born: u32,
) -> Room {
    let Some(id) = from else {
        return Room::default();
    };
    let Some(e) = s.entries.iter().find(|e| e.id == id) else {
        return Room::default();
    };
    if e.borrowers > 0 || !prompt_cache_policy::redundant(s, e, prompt, born) {
        return Room::default();
    }
    if prompt_cache_policy::continued_later(s, e) && prompt != e.last.as_slice() {
        return Room::default();
    }
    if let Some(g) = s.reservation_guard.as_ref()
        && g.protects(s, e)
    {
        return Room::default();
    }
    Room {
        bytes: e.bytes,
        slots: 1,
    }
}

/// Bytes and slots the victim order can eventually free, excluding borrowed,
/// protected and skipped entries.
///
/// Upstream: `prompt_cache_reserve.zig:54  pub fn evictable`.
pub fn evictable<F: Snapshots>(s: &Store<F>, skip: Option<u64>, prompt: &[u32]) -> Room {
    let mut out = Room::default();
    for e in &s.entries {
        if e.borrowers > 0 || Some(e.id) == skip {
            continue;
        }
        if let Some(g) = s.reservation_guard.as_ref()
            && g.protects(s, e)
        {
            continue;
        }
        if s.keep_others && !prompt_cache_policy::own(e, skip, prompt) {
            continue;
        }
        out.bytes = out.bytes.saturating_add(e.bytes);
        out.slots += 1;
    }
    out
}

/// The room left for new states after the current restore and promises.
///
/// Upstream: `prompt_cache_reserve.zig:66  fn future`.
fn future<F: Snapshots>(
    s: &Store<F>,
    from: Option<u64>,
    prompt: &[u32],
    born: u32,
) -> Room {
    let credit = reclaimable(s, from, prompt, born);
    let promised = s
        .reservation_guard
        .as_ref()
        .map(|g| g.promised)
        .unwrap_or_default();
    Room {
        bytes: s
            .budget
            .saturating_sub(s.held)
            .saturating_add(credit.bytes)
            .saturating_sub(promised.bytes),
        slots: s
            .most
            .saturating_sub(s.entries.len())
            .saturating_add(credit.slots)
            .saturating_sub(promised.slots),
    }
}

/// The primary history mark follows the same warm/lookahead and short-prompt
/// cuts as `marksRewind`.
///
/// Upstream: `prompt_cache_reserve.zig:73  pub fn endpointFor`.
pub fn endpoint_for<F: Snapshots>(
    s: &Store<F>,
    prompt: &[u32],
    from: u32,
    history: u32,
    starts: &[u32],
    spans: &[Span],
) -> u32 {
    let mut at = history;
    if s.rules.warm != Warm::Off
        && history as usize == prompt.len()
        && s.rules.lookahead > 0
    {
        at = (prompt.len() - s.rules.lookahead as usize) as u32;
    }
    if !s.rules.planned && prompt.len() < s.rules.min_prompt as usize && s.rules.chunk > 0 {
        return crate::prompt_cuts::chunk_end(
            s.rules.chunk,
            from,
            at,
            prompt.len(),
            starts,
            spans,
        );
    }
    if history == 0 && s.rules.tail {
        at = (prompt.len() - std::cmp::max(1, s.rules.lookahead) as usize) as u32;
    }
    if !s.rules.planned {
        return at;
    }
    if starts.is_empty() && s.rules.grid > 0 {
        return at - at % s.rules.grid;
    }
    crate::prompt_cuts::floor_start(starts, at)
}

/// The endpoint if it is one of the marks.
///
/// Upstream: `prompt_cache_reserve.zig:85  fn priority`.
fn priority(marks: &[u32], endpoint: u32) -> Option<u32> {
    if marks.contains(&endpoint) {
        Some(endpoint)
    } else {
        None
    }
}

/// With message starts, a repeating client's rewind state at the last user
/// message's start: its next question's state.
///
/// Upstream: `prompt_cache_reserve.zig:91  pub fn rewindPriority`.
pub fn rewind_priority<F: Snapshots>(
    s: &Store<F>,
    marks: &[u32],
    endpoint: u32,
) -> Option<u32> {
    if s.rules.message_starts == 0
        || !s.active_rewind_repeat
        || s.active_rewind_at == 0
        || s.active_rewind_at == endpoint
    {
        return None;
    }
    priority(marks, s.active_rewind_at)
}

/// A guarded reservation makes room for the endpoint and, with message
/// starts, the rewind state; nothing else.
///
/// Upstream: `prompt_cache_reserve.zig:97  pub fn reserve`.
#[allow(clippy::too_many_arguments)]
pub fn reserve<F: Snapshots>(
    s: &mut Store<F>,
    prompt: &[u32],
    born: u32,
    from: Option<u64>,
    marks: &[u32],
    spans: &[Span],
    endpoint: u32,
) {
    if s.reservation_guard.is_some() {
        let end = priority(marks, endpoint);
        reserve_one(s, prompt, born, from, end, spans, 0);
        let ahead = if let Some(at) = end {
            new_bytes(s, prompt, at, spans)
        } else {
            0
        };
        // Other rewind states are protected too, so clients asking in turn
        // never evict each other's.
        let outer = s.reservation_guard.take().expect("the guard");
        let needed_outer = outer.needed.clone();
        let promised = outer.promised;
        // exact: whatever either guard needs stays, even beside a deeper
        // needed copy (only ever protects more).
        s.reservation_guard = Some(Guard {
            needed: Arc::new(move |e: &Entry| e.rewind || needed_outer(e)),
            exact: true,
            promised,
            promise: None,
        });
        reserve_one(
            s,
            prompt,
            born,
            from,
            rewind_priority(s, marks, endpoint),
            spans,
            ahead,
        );
        s.reservation_guard = Some(outer);
        return;
    }
    let mut need: u64 = 0;
    let mut new: usize = 0;
    for &at in marks {
        if !exists(s, prompt, at, spans) {
            need += s.family.bytes(at);
            new += 1;
        }
    }
    while s.held.saturating_add(need) > s.budget
        || s.entries.len() + new.min(s.most) > s.most
    {
        let Some(i) = prompt_cache_others::victim(
            s,
            from,
            prompt,
            born,
            need,
            new.min(s.most),
        ) else {
            return;
        };
        s.remove(i);
        s.counts.evicted += 1;
    }
}

/// Evict for one guarded priority state at `at` (None: none), after `ahead`
/// bytes an earlier priority state takes.
///
/// Upstream: `prompt_cache_reserve.zig:135  fn reserveOne`.
#[allow(clippy::too_many_arguments)]
fn reserve_one<F: Snapshots>(
    s: &mut Store<F>,
    prompt: &[u32],
    born: u32,
    from: Option<u64>,
    place: Option<u32>,
    spans: &[Span],
    ahead: u64,
) {
    let Some(at) = place else {
        return;
    };
    if exists(s, prompt, at, spans) {
        return;
    }
    let need = s.family.bytes(at).saturating_add(ahead);
    if need > s.budget || s.most == 0 {
        return;
    }
    let credit = reclaimable(s, from, prompt, born);
    let promised = s
        .reservation_guard
        .as_ref()
        .map(|g| g.promised)
        .unwrap_or_default();
    let new_slots: i128 = if ahead > 0 { 2 } else { 1 };
    // Preserve deficits: freeing a state must pay the other jobs' promises
    // before this state can fit.
    let mut bytes: i128 = s.budget as i128 - s.held as i128 + credit.bytes as i128
        - promised.bytes as i128;
    let mut slots: i128 = s.most as i128 - s.entries.len() as i128 + credit.slots as i128
        - promised.slots as i128;
    let can = evictable(s, from, prompt);
    if bytes + (can.bytes as i128) < i128::from(need)
        || slots + (can.slots as i128) < new_slots
    {
        return;
    }
    while bytes < i128::from(need) || slots < new_slots {
        let Some(i) = prompt_cache_others::victim(
            s,
            from,
            prompt,
            born,
            need,
            new_slots as usize,
        ) else {
            return;
        };
        bytes += s.entries[i].bytes as i128;
        slots += 1;
        s.remove(i);
        s.counts.evicted += 1;
    }
}

/// Plan the mark at `at` if it is kept already or fits the room left.
///
/// Upstream: `prompt_cache_reserve.zig:158  fn admit`.
fn admit<F: Snapshots>(
    s: &Store<F>,
    out: &mut Vec<u32>,
    room: &mut Room,
    prompt: &[u32],
    at: u32,
    spans: &[Span],
) {
    let bytes = new_bytes(s, prompt, at, spans);
    if bytes != 0 && (bytes > room.bytes || room.slots == 0) {
        return;
    }
    out.push(at);
    room.bytes -= bytes;
    if bytes > 0 {
        room.slots -= 1;
    }
}

/// The endpoint first; interior, rewind and extra shared cuts compete for the
/// room after it, ladder rungs last.
///
/// Upstream: `prompt_cache_reserve.zig:167  pub fn fitting`.
#[allow(clippy::too_many_arguments)]
pub fn fitting<F: Snapshots>(
    s: &mut Store<F>,
    prompt: &[u32],
    marks: Vec<u32>,
    spans: &[Span],
    from: Option<u64>,
    born: u32,
    endpoint: u32,
) -> Vec<u32> {
    if s.reservation_guard.is_none() {
        return marks;
    }
    let mut out: Vec<u32> = Vec::new();
    let mut room = future(s, from, prompt, born);
    let end = priority(&marks, endpoint);
    if let Some(at) = end {
        admit(s, &mut out, &mut room, prompt, at, spans);
    }
    // with message starts: the next question's state
    let rewind = rewind_priority(s, &marks, endpoint);
    if let Some(at) = rewind {
        admit(s, &mut out, &mut room, prompt, at, spans);
    }
    // ladder checkpoints take only what every other mark leaves
    for rungs in [false, true] {
        for &at in &marks {
            if Some(at) == end
                || Some(at) == rewind
                || is_intermediate(s.rules, prompt.len(), at) != rungs
            {
                continue;
            }
            admit(s, &mut out, &mut room, prompt, at, spans);
        }
    }
    s.counts.trimmed += (marks.len() - out.len()) as u64;
    let promise = s
        .reservation_guard
        .as_ref()
        .and_then(|g| g.promise.clone());
    if let Some(promise) = promise {
        let mut used = Room::default();
        for &at in &out {
            if !exists(s, prompt, at, spans) {
                used.bytes = used.bytes.saturating_add(s.family.bytes(at));
                used.slots = used.slots.saturating_add(1);
            }
        }
        let credit = reclaimable(s, from, prompt, born);
        let value = Room {
            bytes: used.bytes.saturating_sub(credit.bytes),
            slots: used.slots.saturating_sub(credit.slots),
        };
        if let Ok(mut slot) = promise.lock() {
            *slot = value;
        }
    }
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    //! All five walks of `zig/src/core/prompt_cache_queue_room_test.zig`.

    use super::*;
    use crate::prompt_cache::{Plan, Rules, Store};
    use crate::prompt_cache_fake::Fake;
    use std::cell::RefCell;
    use std::rc::Rc;
    use tensorfold_core::prompt_cache_note::{Heard, SINK};

    struct SinkGuard;

    impl Drop for SinkGuard {
        fn drop(&mut self) {
            SINK.with(|s| *s.borrow_mut() = None);
        }
    }

    /// "queued cache: a shared current restore cannot fund its next endpoint"
    /// (`prompt_cache_queue_room_test.zig:11`).
    #[test]
    fn a_shared_current_restore_cannot_fund_its_next_endpoint() {
        let mut f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules { min_prompt: 0, ..Rules::default() },
            116,
        );
        let words = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
        f.pass(&mut s, &words[..12], &Plan::default());
        assert!(s.keep(&words[..12], 12, std::ptr::null_mut(), &[], &[]));
        s.entries[0].shared = true;
        s.set_reservation_guard(Some(Guard::idle()));
        let l = s.lookup(&words, 16, &[], &[], &[]);
        assert_eq!(l.marks, Vec::<u32>::new());
        let from = l.entry.expect("the restore");
        s.resumed(from, &words, true);
        let plan = Plan {
            from: 12,
            marks: l.marks.clone(),
            ..Plan::default()
        };
        f.pass(&mut s, &words[..16], &plan);
        assert_eq!(s.entries[0].at, 12);
        assert_eq!(s.held(), 112);
    }

    /// "queued cache: endpoint has priority over a cheaper optional rewind
    /// with exactly one slot" (`prompt_cache_queue_room_test.zig:30`).
    #[test]
    fn endpoint_has_priority_over_a_cheaper_optional_rewind_with_exactly_one_slot() {
        let mut f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules {
                min_prompt: 0,
                warm: Warm::On,
                lookahead: 1,
                ..Rules::default()
            },
            119,
        );
        let words = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
        f.pass(&mut s, &words[..12], &Plan::default());
        assert!(s.keep(&words, 12, std::ptr::null_mut(), &[], &[]));
        s.most = 1;
        s.set_reservation_guard(Some(Guard::idle()));
        let primary = endpoint_for(&s, &words, 12, 20, &[], &[]);
        assert_eq!(primary, 19);
        let id = s.entries[0].id;
        let fitted = fitting(&mut s, &words, vec![4, 19], &[], Some(id), 20, primary);
        assert_eq!(fitted, vec![19]);
    }

    /// "queued cache: branched rewind and multiply borrowed restores cannot
    /// promise their room" (`prompt_cache_queue_room_test.zig:47`).
    #[test]
    fn branched_rewind_and_multiply_borrowed_restores_cannot_promise_their_room() {
        for kind in 0..3 {
            let mut f = Fake::default();
            let mut s = Store::new(
                f.clone(),
                Rules { min_prompt: 0, ..Rules::default() },
                116,
            );
            let words =
                [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
            f.pass(&mut s, &words[..12], &Plan::default());
            assert!(s.keep(&words[..12], 12, std::ptr::null_mut(), &[], &[]));
            let id = s.entries[0].id;
            match kind {
                0 => s.entries[0].branched = true,
                1 => s.active_rewind_at = 12,
                _ => s.entries[0].borrowers = 1,
            }
            s.set_reservation_guard(Some(Guard::idle()));
            let marks = fitting(&mut s, &words, vec![16], &[], Some(id), 20, 16);
            assert_eq!(marks.len(), 0);
            assert_eq!(s.counts.trimmed, 1);
        }
    }

    /// "queued cache: debug divergence names both token ids and preserves
    /// prompt-end resume" (`prompt_cache_queue_room_test.zig:70`).
    #[test]
    fn debug_divergence_names_both_token_ids_and_preserves_prompt_end_resume() {
        let mut f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules { min_prompt: 0, ..Rules::default() },
            1000,
        );
        let original =
            [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        f.pass(&mut s, &original[..8], &Plan::default());
        assert!(s.keep_born(&original, 8, 8, std::ptr::null_mut(), &[], &[]));
        f.pass(&mut s, &original[..14], &Plan::default());
        assert!(s.keep_born(&original, 8, 14, std::ptr::null_mut(), &[], &[]));
        let mut changed = original;
        changed[12] = 99;
        let heard = Rc::new(RefCell::new(Heard::default()));
        SINK.with(|x| *x.borrow_mut() = Some(heard.clone()));
        let _sink = SinkGuard;
        let l = s.lookup(&changed, 14, &[], &[], &[]);
        let id = l.entry.expect("the restore");
        assert_eq!(s.entry(id).at, 8);
        assert!(
            heard
                .borrow()
                .text()
                .contains("diverges at 12: kept token 13, request token 99; resuming at 8")
        );
        assert_eq!(
            crate::prompt_cache_divergence::find(
                &s,
                &original,
                &[],
                Some(s.entry(id)),
                &[],
                0
            ),
            None
        );
        changed[1] = 99;
        assert_eq!(
            crate::prompt_cache_divergence::find(&s, &changed, &[], None, &[], 0),
            None
        );
        s.release(id);
    }

    /// "queued cache: begin reserves the warm lookahead endpoint after
    /// releasing its restore" (`prompt_cache_queue_room_test.zig:94`).
    #[test]
    fn begin_reserves_the_warm_lookahead_endpoint_after_releasing_its_restore() {
        let mut f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules {
                min_prompt: 0,
                min_gap: 0,
                warm: Warm::On,
                lookahead: 1,
                ..Rules::default()
            },
            119,
        );
        let words = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
        f.pass(&mut s, &words[..12], &Plan::default());
        assert!(s.keep(&words, 12, std::ptr::null_mut(), &[], &[]));
        s.set_reservation_guard(Some(Guard::idle()));
        let plan = s.begin(&words, 20, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(plan.from, 12);
        assert_eq!(plan.marks, vec![19]);
        assert_eq!(s.held(), 0);
    }
}
