//! Snapshot eviction order, excluding entries borrowed by unfinished prompt
//! passes.
//!
//! Port of `zig/src/core/prompt_cache_policy.zig` (104 lines). The optional
//! `decayed_resume` eviction mode lives in `prompt_cache_decay.rs`.

use crate::prompt_cache::{Entry, Snapshots, Store};

/// `victim_but`'s order over every state.
///
/// Upstream: `prompt_cache_policy.zig:5  pub fn victimBut`.
pub fn victim_but<F: Snapshots>(
    s: &Store<F>,
    skip: Option<u64>,
    prompt: &[u32],
    born: u32,
) -> Option<usize> {
    victim_in(s, skip, prompt, born, false)
}

/// `victim_but`'s order over every state, or with `own_only` over the
/// prompt's own conversation's states alone.
///
/// Upstream: `prompt_cache_policy.zig:10  pub fn victimIn`.
pub fn victim_in<F: Snapshots>(
    s: &Store<F>,
    skip: Option<u64>,
    prompt: &[u32],
    born: u32,
    own_only: bool,
) -> Option<usize> {
    let native = main_in(s, skip, prompt, born, own_only)?;
    Some(if s.eviction == crate::prompt_cache_decay::Policy::DecayedResume {
        crate::prompt_cache_decay::victim(s, skip, prompt, born, own_only, native)
    } else {
        native
    })
}

/// Upstream: `prompt_cache_policy.zig:18  pub fn victimMain`.
pub fn victim_main<F: Snapshots>(
    s: &Store<F>,
    skip: Option<u64>,
    prompt: &[u32],
    born: u32,
) -> Option<usize> {
    main_in(s, skip, prompt, born, false)
}

/// Upstream: `prompt_cache_policy.zig:22  fn mainIn`.
fn main_in<F: Snapshots>(
    s: &Store<F>,
    skip: Option<u64>,
    prompt: &[u32],
    born: u32,
    own_only: bool,
) -> Option<usize> {
    let mut best: Option<usize> = None;
    // A superseded ladder checkpoint: after every other redundant copy,
    // before any newest state.
    let mut rung: Option<usize> = None;
    let mut oldest: Option<usize> = None;
    let mut oldest_rewind = false;
    for (i, e) in s.entries.iter().enumerate() {
        // One prefix compare an entry: the superseded scan and the oldest
        // scan share it.
        if e.borrowers > 0 || Some(e.id) == skip {
            continue;
        }
        if let Some(g) = s.reservation_guard.as_ref()
            && g.protects(s, e)
        {
            continue;
        }
        if own_only && !own(e, skip, prompt) {
            continue;
        }
        let on = e.tokens.len() <= prompt.len() && prompt[..e.tokens.len()] == e.tokens[..];
        // The active rewind state goes last.
        let rewind = !e.expired && e.at == s.active_rewind_at && on;
        if e.borrowers == 0
            && Some(e.id) != skip
            && (oldest.is_none()
                || if rewind != oldest_rewind {
                    oldest_rewind
                } else {
                    e.used < s.entries[oldest.unwrap()].used
                })
        {
            oldest = Some(i);
            oldest_rewind = rewind;
        }
        if e.borrowers > 0 || e.shared || e.branched || Some(e.id) == skip || rewind {
            continue;
        }
        let now = (born > e.born || (born == e.born && !e.rewind))
            && prompt.len() > e.tokens.len()
            && on;
        if !now && !extended(s, e) {
            continue;
        }
        let pick = if e.intermediate { &mut rung } else { &mut best };
        if pick.is_none() || e.used < s.entries[pick.unwrap()].used {
            *pick = Some(i);
        }
    }
    best.or(rung).or(oldest)
}

/// A reservation may free redundant copies, but not a newest state just to
/// plan more copies.
///
/// Upstream: `prompt_cache_policy.zig:47  pub fn redundant`.
pub fn redundant<F: Snapshots>(s: &Store<F>, e: &Entry, prompt: &[u32], born: u32) -> bool {
    if e.expired {
        return true;
    }
    if e.shared || e.branched {
        return false;
    }
    let on = e.tokens.len() <= prompt.len() && prompt[..e.tokens.len()] == e.tokens[..];
    if e.at == s.active_rewind_at && on {
        return false;
    }
    let now = (born > e.born || (born == e.born && !e.rewind))
        && prompt.len() > e.tokens.len()
        && on;
    now || extended(s, e)
}

/// A state of the prompt's own conversation that may go: unborrowed, on its
/// token path, neither shared nor a branch.
///
/// Upstream: `prompt_cache_policy.zig:57  pub fn own`.
pub fn own(e: &Entry, skip: Option<u64>, prompt: &[u32]) -> bool {
    if e.borrowers > 0
        || Some(e.id) == skip
        || e.shared
        || e.branched
        || e.tokens.len() > prompt.len()
    {
        return false;
    }
    prompt[..e.tokens.len()] == e.tokens[..]
}

/// Only live continuations make a prefix a branch point or a superseded
/// state.
///
/// Upstream: `prompt_cache_policy.zig:63  pub fn extended`.
pub fn extended<F: Snapshots>(s: &Store<F>, e: &Entry) -> bool {
    if s.links_lost {
        return extended_scan(s, e);
    }
    for id in &e.ext {
        if let Some(o) = s.entries.iter().find(|o| o.id == *id)
            && !o.expired
            && (!e.rewind || o.born > e.born)
        {
            return true;
        }
    }
    false
}

/// A real later turn, excluding an endpoint's equal-born reply end, can
/// establish a branch.
///
/// Upstream: `prompt_cache_policy.zig:70  pub fn continuedLater`.
pub fn continued_later<F: Snapshots>(s: &Store<F>, e: &Entry) -> bool {
    if !s.links_lost {
        for id in &e.ext {
            if let Some(o) = s.entries.iter().find(|o| o.id == *id)
                && !o.expired
                && o.born > e.born
            {
                return true;
            }
        }
        return false;
    }
    for o in &s.entries {
        if !o.expired
            && o.born > e.born
            && o.tokens.len() > e.tokens.len()
            && o.tokens[..e.tokens.len()] == e.tokens[..]
        {
            return true;
        }
    }
    false
}

/// `extended` over every entry, for a store whose links an allocation
/// failure left incomplete.
///
/// Upstream: `prompt_cache_policy.zig:81  pub fn extendedScan`.
pub fn extended_scan<F: Snapshots>(s: &Store<F>, e: &Entry) -> bool {
    for o in &s.entries {
        if !o.expired
            && o.id != e.id
            && (o.born > e.born || (o.born == e.born && !e.rewind))
            && o.tokens.len() > e.tokens.len()
            && o.tokens[..e.tokens.len()] == e.tokens[..]
        {
            return true;
        }
    }
    false
}

/// A new entry linked to those it extends and those extending it, no
/// earlier born, including one request's reply end.
///
/// Upstream: `prompt_cache_policy.zig:88  pub fn link`. The port carries
/// extension ids instead of pointers; an allocation failure cannot leave
/// the links half-built here, but `Store::links_lost` still selects the
/// whole-store scan for parity with upstream's fault walk.
pub fn link<F: Snapshots>(s: &mut Store<F>, x_id: u64) {
    let Some(x) = s.entries.iter().find(|e| e.id == x_id) else {
        s.links_lost = true;
        return;
    };
    let mut adds: Vec<(u64, u64)> = Vec::new();
    for o in &s.entries {
        if o.id == x_id || o.tokens.len() == x.tokens.len() {
            continue;
        }
        let (short, long) = if o.tokens.len() < x.tokens.len() {
            (o, x)
        } else {
            (x, o)
        };
        if long.born < short.born
            || long.tokens[..short.tokens.len()] != short.tokens[..]
        {
            continue;
        }
        adds.push((short.id, long.id));
    }
    for (short_id, long_id) in adds {
        if let Some(short) = s.entries.iter_mut().find(|e| e.id == short_id) {
            short.ext.push(long_id);
        }
    }
}

/// An entry leaving the store leaves every link to it.
///
/// Upstream: `prompt_cache_policy.zig:100  pub fn unlink`.
pub fn unlink<F: Snapshots>(s: &mut Store<F>, x_id: u64) {
    for o in &mut s.entries {
        if let Some(i) = o.ext.iter().position(|id| *id == x_id) {
            o.ext.swap_remove(i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_cache::{Plan, Rules};
    use crate::prompt_cache_fake::Fake;
    use tensorfold_core::prompt_rules::Warm;

    fn put(f: &Fake, s: &mut Store<Fake>, words: &[u32], born: u32, at: u32) {
        let plan = Plan::default();
        let mut f = f.clone();
        f.pass(s, &words[..at as usize], &plan);
        assert!(s.keep_born(words, born, at, std::ptr::null_mut(), &[], &[]));
    }

    /// Upstream: "newest cache: equal-born reply links evict its redundant
    /// endpoint before an older conversation" (prompt_cache_newest_test.zig:40).
    #[test]
    fn equal_born_reply_links_evict_its_redundant_endpoint_before_an_older_conversation() {
        let f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules { warm: Warm::On, min_prompt: 0, ..Rules::default() },
            10000,
        );
        let other = [90u32, 91, 92, 93, 94, 95, 96, 97];
        let own = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
        put(&f, &mut s, &other, 8, 7);
        put(&f, &mut s, &own[..8], 8, 7);
        put(&f, &mut s, &own[..12], 8, 12);
        let victim = s.victim_but(None, &[], 0).expect("a victim");
        assert_eq!(s.entries[victim].tokens, own[..7]);
        s.set_links_lost(true);
        let victim = s.victim_but(None, &[], 0).expect("a victim");
        assert_eq!(s.entries[victim].tokens, own[..7]);
    }

    /// Upstream: "newest cache: a re-rendered reply does not pin its equal-born
    /// endpoint as a branch" (prompt_cache_newest_test.zig:86).
    #[test]
    fn a_re_rendered_reply_does_not_pin_its_equal_born_endpoint_as_a_branch() {
        for scan in [false, true] {
            let f = Fake::default();
            let mut s = Store::new(
                f.clone(),
                Rules { min_prompt: 0, ..Rules::default() },
                10000,
            );
            let words = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
            put(&f, &mut s, &words[..10], 10, 7);
            put(&f, &mut s, &words[..14], 10, 14);
            let endpoint = s.find(&words[..10], &[], &[]).expect("the endpoint");
            let mut next = words;
            next[10] = 99;
            s.set_links_lost(scan);
            s.resumed(endpoint, &next, true);
            assert!(!s.entry(endpoint).branched);
            assert!(redundant(&s, s.entry(endpoint), &[], 0));
        }
    }

    /// Upstream: "a superseded ladder checkpoint goes after other redundant
    /// copies but before any conversation's newest state"
    /// (prompt_cache_intermediate_test.zig:160).
    #[test]
    fn a_superseded_ladder_checkpoint_goes_after_other_redundant_copies_before_newest()
    {
        let f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules {
                min_prompt: 0,
                intermediate: 8,
                intermediate_most: 4,
                intermediate_min: 16,
                ..Rules::default()
            },
            1 << 20,
        );
        let other: Vec<u32> = (9000..9040).collect();
        let own: Vec<u32> = (1..41).collect();
        put(&f, &mut s, &other, 40, 36); // the other conversation's newest state, and the oldest
        put(&f, &mut s, &own, 40, 20); // a plain copy its own later states supersede
        put(&f, &mut s, &own, 40, 32); // a ladder position: 32 is 8 times 4
        put(&f, &mut s, &own, 40, 36); // this conversation's newest state
        let mut order = [0u32; 4];
        let mut from = [0u32; 4];
        for (at, first) in order.iter_mut().zip(from.iter_mut()) {
            let i = s.victim_but(None, &[], 0).expect("a victim");
            *at = s.entries[i].at;
            *first = s.entries[i].tokens[0];
            s.remove(i);
        }
        assert_eq!(order, [20, 32, 36, 36]);
        assert_eq!(from, [1, 1, 9000, 1]);
    }

    /// The port adds this walk: shared and branched states leave redundancy
    /// for the oldest fallback, own-only selection skips other conversations,
    /// and removal drops the departing entry's links.
    #[test]
    fn shared_and_branched_are_not_redundant_own_only_skips_others_and_remove_unlinks() {
        let f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules { min_prompt: 0, ..Rules::default() },
            1 << 20,
        );
        let a: Vec<u32> = (100..112).collect();
        let b: Vec<u32> = (200..212).collect();
        let c: Vec<u32> = (300..312).collect();
        put(&f, &mut s, &a, 12, 7);
        put(&f, &mut s, &b, 12, 7);
        put(&f, &mut s, &c, 12, 7);
        // Extend each conversation so each old state is redundant.
        put(&f, &mut s, &a, 12, 11);
        put(&f, &mut s, &b, 12, 11);
        put(&f, &mut s, &c, 12, 11);
        let shared_i = s.entries.iter().position(|e| e.tokens[0] == 100).unwrap();
        let branched_i = s.entries.iter().position(|e| e.tokens[0] == 200).unwrap();
        let own_i = s.entries.iter().position(|e| e.tokens[0] == 300).unwrap();
        s.entries[shared_i].shared = true;
        s.entries[branched_i].branched = true;
        assert!(!redundant(&s, &s.entries[shared_i], &[], 0));
        assert!(!redundant(&s, &s.entries[branched_i], &[], 0));
        assert!(redundant(&s, &s.entries[own_i], &[], 0));
        // The other conversations' redundant states are not this prompt's own.
        assert_eq!(victim_in(&s, None, &c, 0, true), Some(own_i));
        assert_eq!(victim_main(&s, None, &[], 0), victim_but(&s, None, &[], 0));
        // A departed entry leaves every extension link to it.
        let newer_i = s
            .entries
            .iter()
            .position(|e| e.tokens[0] == 300 && e.tokens.len() == 11)
            .unwrap();
        let gone = s.entries[newer_i].id;
        assert!(s.entries[own_i].ext.contains(&gone));
        s.remove(newer_i);
        assert!(s.entries.iter().all(|e| !e.ext.contains(&gone)));
    }
}
