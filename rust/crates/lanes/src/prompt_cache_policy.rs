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

    // ------------------------------------------------------------------
    // Extension-links-vs-scans walks: prompt_cache_scan_test.zig (2 walks)

    use tensorfold_core::contract::zig_random::Random;

    fn scan_rewound(s: &Store<Fake>, e: &Entry, prompt: &[u32]) -> bool {
        !e.expired
            && e.at == s.active_rewind_at
            && e.tokens.len() <= prompt.len()
            && e.tokens[..] == prompt[..e.tokens.len()]
    }

    fn scan_before(s: &Store<Fake>, e: &Entry, o: &Entry, prompt: &[u32]) -> bool {
        let e_rewind = scan_rewound(s, e, prompt);
        let o_rewind = scan_rewound(s, o, prompt);
        if e_rewind != o_rewind {
            o_rewind
        } else {
            e.used < o.used
        }
    }

    /// The victim as the scans chose it: every entry's prefix compared again
    /// in each pass, and in each pairwise order.
    /// Upstream: `prompt_cache_scan_test.zig:9  fn victimScan`.
    fn victim_scan(
        s: &Store<Fake>,
        skip: Option<u64>,
        prompt: &[u32],
        born: u32,
    ) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (i, e) in s.entries.iter().enumerate() {
            if e.borrowers > 0
                || e.shared
                || e.branched
                || Some(e.id) == skip
                || scan_rewound(s, e, prompt)
            {
                continue;
            }
            let now = (born > e.born || (born == e.born && !e.rewind))
                && prompt.len() > e.tokens.len()
                && prompt[..e.tokens.len()] == e.tokens[..];
            if (now || extended_scan(s, e))
                && (best.is_none() || e.used < s.entries[best.unwrap()].used)
            {
                best = Some(i);
            }
        }
        if best.is_some() {
            return best;
        }
        let mut oldest: Option<usize> = None;
        for (i, e) in s.entries.iter().enumerate() {
            if e.borrowers == 0
                && Some(e.id) != skip
                && (oldest.is_none()
                    || scan_before(s, e, &s.entries[oldest.unwrap()], prompt))
            {
                oldest = Some(i);
            }
        }
        oldest
    }

    /// A conversation tree: each prompt a stored one's prefix plus new
    /// tokens, so entries share long prefixes.
    /// Upstream: `prompt_cache_scan_test.zig:35  const Prompts`.
    struct Prompts {
        all: Vec<Vec<u32>>,
    }

    impl Prompts {
        fn next(&mut self, r: &mut Random) -> Vec<u32> {
            let from: Vec<u32> = if self.all.is_empty() || r.uint_less_than_u8(8) == 0 {
                Vec::new()
            } else {
                let x = &self.all[r.uint_less_than_usize(self.all.len())];
                let cut = r.uint_less_than_usize(x.len().min(40));
                x[..x.len() - cut].to_vec()
            };
            let mut out = from;
            let base = out.len();
            let add = 8 + r.uint_less_than_usize(120);
            out.resize(base + add, 0);
            for token in &mut out[base..] {
                *token = r.uint_less_than_u32(3); // a small vocabulary: prompts often agree by chance
            }
            self.all.push(out.clone());
            out
        }
    }

    fn scan_agree(s: &mut Store<Fake>, r: &mut Random, prompts: &Prompts) {
        for _ in 0..s.entries.len().min(8) {
            let idx = r.uint_less_than_usize(s.entries.len());
            let e = &s.entries[idx];
            assert_eq!(extended_scan(s, e), extended(s, e));
        }
        for _ in 0..4 {
            let pidx = r.uint_less_than_usize(prompts.all.len());
            let prompt = prompts.all[pidx].clone();
            let skip = if !s.entries.is_empty() && r.boolean() {
                let idx = r.uint_less_than_usize(s.entries.len());
                Some(s.entries[idx].id)
            } else {
                None
            };
            let born = r.uint_less_than_u32((prompt.len() + 2) as u32);
            let saved = s.active_rewind_at;
            if !s.entries.is_empty() && r.boolean() {
                let idx = r.uint_less_than_usize(s.entries.len());
                s.active_rewind_at = s.entries[idx].at;
            }
            assert_eq!(
                victim_scan(s, skip, &prompt, born),
                s.victim_but(skip, &prompt, born)
            );
            s.active_rewind_at = saved;
        }
    }

    fn scan_run(seed: u64, most: usize) -> u64 {
        let mut r = Random::new(seed);
        let f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules { lookahead: 1, min_prompt: 0, min_gap: 4, ..Rules::default() },
            1 << 40,
        );
        s.most = most;
        let mut prompts = Prompts { all: Vec::new() };
        for _ in 0..400 {
            let prompt = prompts.next(&mut r);
            match r.uint_less_than_u8(6) {
                0..=2 => {
                    // a pass keeps a few states, some born as a shorter request (a reply's end)
                    for _ in 0..1 + r.uint_less_than_usize(3) {
                        let at = 1 + r.uint_less_than_u32((prompt.len() - 1) as u32);
                        f.0.borrow_mut().at = at;
                        let born = if r.boolean() { prompt.len() as u32 } else { at + 1 };
                        let _ = s.keep_born(&prompt, born, at, std::ptr::null_mut(), &[], &[]);
                    }
                }
                3 | 4 => {
                    // a lookup, resumed or failed
                    let history = r.uint_less_than_u32(prompt.len() as u32);
                    let rewind = r.uint_less_than_u32(prompt.len() as u32);
                    let l = s.lookup_rewind(
                        &prompt,
                        history,
                        rewind,
                        &[],
                        &[],
                        &[],
                    );
                    if let Some(id) = l.entry {
                        s.resumed(id, &prompt, r.uint_less_than_u8(5) != 0);
                    }
                }
                _ => {
                    // a state the family drops
                    if !s.entries.is_empty() {
                        let idx = r.uint_less_than_usize(s.entries.len());
                        let target = <Fake as crate::prompt_cache::Snapshots>::saved_ptr(
                            &s.entries[idx].saved,
                        ) as usize;
                        s.expired_ptr(target);
                        if r.boolean() {
                            s.collect_expired();
                        }
                    }
                }
            }
            scan_agree(&mut s, &mut r, &prompts);
        }
        s.counts.evicted
    }

    /// Upstream: "eviction with extension links picks every victim the
    /// whole-store scans picked" (`prompt_cache_scan_test.zig:106`).
    #[test]
    fn scan_eviction_with_extension_links_picks_every_victim_whole_store_scans_picked() {
        let mut evicted: u64 = 0;
        for seed in 0..24u64 {
            evicted += scan_run(seed, if seed % 4 == 3 { 200 } else { 24 });
        }
        assert!(evicted > 1000); // the stores were full: the choices were exercised
    }

    /// Upstream: "a state's tokens are its kept prompt's prefix, held once"
    /// (`prompt_cache_scan_test.zig:112`).
    #[test]
    fn scan_states_tokens_are_its_kept_prompts_prefix_held_once() {
        let f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules { lookahead: 1, min_prompt: 0, ..Rules::default() },
            1 << 20,
        );
        let prompt = [1u32, 2, 3, 4, 5, 6];
        f.0.borrow_mut().at = 3;
        assert!(s.keep(&prompt, 3, std::ptr::null_mut(), &[], &[]));
        let (id, tokens, last) = {
            let e = &s.entries[0];
            (e.id, e.tokens.clone(), e.last.clone())
        };
        assert_eq!(tokens, prompt[..4]);
        assert_eq!(last, prompt);
        // Labelled adaptation: Zig shares one allocation (`tokens.ptr == last.ptr`);
        // safe Rust keeps two owned Vecs with equal prefix contents.
        s.resumed(id, &[1, 2, 3, 4, 9], true);
        let e = &s.entries[0];
        assert_eq!(e.tokens, prompt[..4]);
        assert_eq!(e.last, [1, 2, 3, 4, 9]);
    }
}
