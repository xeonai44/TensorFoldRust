//! Why a reply stopped resuming: the lookup-time cause, read-only, after the
//! store's restore choice; unallocated.
//!
//! Port of `zig/src/core/prompt_cache_miss.zig` (165 lines): the cause codes,
//! the miss's facts and the fixed ring. The read-only `derive` follows once the
//! store keeps the position index, the ring and its image frame.

use crate::cache_modes::{self, Span};
use crate::prompt_cache::{Snapshots, Store};
use crate::stream::Image;
use tensorfold_core::wyhash::Wyhash;

/// The cause codes the issue names; `None` = nothing further was available to
/// resume.
///
/// Upstream: `prompt_cache_miss.zig:7  pub const Reason` (the store's own
/// miss reasons are the shorter record; this is the lookup's account).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reason {
    /// Nothing further was available to resume.
    #[default]
    None,
    Cold,
    TooShort,
    PromptChanged,
    ReplyChanged,
    ImageChanged,
    FrameChanged,
    RowsChanged,
    EndsInside,
    OffGrid,
    BetweenMarks,
    Evicted,
    Shed,
    Expired,
    Cleared,
    NotKept,
    RestoreFailed,
}

impl Reason {
    /// The status record's index (upstream `@backingInt(reason)`).
    pub fn index(self) -> usize {
        self as usize
    }
}

/// One miss's facts: N, what resumed, the tokens lost between them, the
/// message index at N; a token change's diverging tokens.
///
/// Upstream: `prompt_cache_miss.zig:28  pub const Miss`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Miss {
    pub reason: Reason,
    /// N: the longest the cache's states cover on this prompt's path.
    pub shared_len: u32,
    /// What this reply actually resumes.
    pub resumed_len: u32,
    /// N - resumed_len.
    pub lost: u32,
    /// The message index at N (starts).
    pub message: u32,
    /// The first divergent token (prompt_changed / reply_changed).
    pub at: u32,
    /// The kept token at `at`.
    pub kept: u32,
    /// The request token at `at`.
    pub request: u32,
}

/// The ring's slots: 64 a store, never allocated.
const SLOTS: usize = 64;

/// One removed state's identity and why it went.
///
/// Upstream: `prompt_cache_miss.zig:42  const Record`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Record {
    pub key: u64,
    pub at: u32,
    pub len: u32,
    pub cause: Reason,
    pub seq: u32,
}

/// Recently removed (or refused) states, a fixed ring: a later miss says
/// "evicted" not "cold".
///
/// Upstream: `prompt_cache_miss.zig:40  pub const Ring`.
#[derive(Clone, Debug)]
pub struct Ring {
    next: usize,
    written: u32,
    records: [Record; SLOTS],
}

impl Default for Ring {
    fn default() -> Ring {
        Ring { next: 0, written: 0, records: [Record::default(); SLOTS] }
    }
}

impl Ring {
    /// The identity of a token run: the shared Wyhash over its bytes.
    ///
    /// Upstream: `prompt_cache_miss.zig:47  pub fn keyOf`.
    pub fn key_of(tokens: &[u32]) -> u64 {
        let mut h = Wyhash::init(0);
        for t in tokens {
            h.update(&t.to_ne_bytes());
        }
        h.final_()
    }

    /// Notes a removed state; the oldest slot is overwritten.
    ///
    /// Upstream: `prompt_cache_miss.zig:51  pub fn note`.
    pub fn note(&mut self, tokens: &[u32], at: u32, cause: Reason) {
        if tokens.is_empty() {
            return;
        }
        self.written += 1;
        self.records[self.next] = Record {
            key: Self::key_of(tokens),
            at,
            len: tokens.len() as u32,
            cause,
            seq: self.written,
        };
        self.next = (self.next + 1) % SLOTS;
    }

    /// The longest record this prompt's path would have matched, or None.
    ///
    /// Upstream: `prompt_cache_miss.zig:59  pub fn held`.
    pub fn held(&self, prompt: &[u32]) -> Option<Record> {
        let mut best: Option<Record> = None;
        for rec in self.records {
            if rec.key == 0 || rec.len as usize > prompt.len() {
                continue;
            }
            if Self::key_of(&prompt[..rec.len as usize]) != rec.key {
                continue;
            }
            if best.is_none_or(|b| rec.len > b.len || (rec.len == b.len && rec.seq > b.seq)) {
                best = Some(rec);
            }
        }
        best
    }
}

/// The message index at `at`: the request's message starts already
/// consumed.
///
/// Upstream: `prompt_cache_miss.zig:71  fn messageAt`.
fn message_at(starts: &[u32], at: u32) -> u32 {
    let mut n: u32 = 0;
    for st in starts {
        if *st <= at {
            n += 1;
        } else {
            break;
        }
    }
    n
}

/// The last user message's start: before it, a change is the request's
/// prompt; after, the reply's rendering changed.
///
/// Upstream: `prompt_cache_miss.zig:162  fn lastUserStart`.
fn last_user_start(starts: &[u32], prompt_len: usize) -> u32 {
    starts.last().copied().unwrap_or(prompt_len as u32)
}

/// How many words two runs share from the start.
fn shared_words(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()))
}

impl<F: Snapshots> Store<F> {
    /// The miss (or the further-resume stop) for this lookup, derived
    /// read-only: the longest kept state on the prompt's path and the first
    /// check it fails, then the removed states the ring remembers.
    ///
    /// Upstream: `prompt_cache_miss.zig:80  pub fn derive` (the store's image
    /// query is an argument here).
    pub fn derive_miss(
        &self,
        prompt: &[u32],
        starts: &[u32],
        spans: &[Span],
        hit: Option<u64>,
        images: &[Image<'_>],
        frame: u32,
    ) -> Miss {
        let query = crate::cache_images::identities(images);
        self.derive_miss_ids(prompt, starts, spans, hit, &query, frame)
    }

    /// [`Store::derive_miss`] over the store's own scoped image identities
    /// (the lookup path, where the request's slice is already resolved).
    pub fn derive_miss_ids(
        &self,
        prompt: &[u32],
        starts: &[u32],
        spans: &[Span],
        hit: Option<u64>,
        query: &[crate::cache_images::Identity],
        frame: u32,
    ) -> Miss {
        if prompt.len() < self.rules.min_prompt as usize {
            return Miss { reason: Reason::TooShort, ..Miss::default() };
        }
        let resumed: u32 = hit.map_or(0, |id| self.entry(id).at); // the entry the store chose to restore
        // The longest kept state on this prompt's path, and the first check it fails (find's skips, in words).
        let mut n: u32 = 0;
        let mut cause: Option<Reason> = None;
        let (mut at, mut kept, mut request) = (0u32, 0u32, 0u32);
        for id in &self.by_position {
            let e = self.entry(*id); // longest first, as find walks them
            if e.expired {
                let common = e.tokens.len().min(prompt.len());
                if common == 0 {
                    continue;
                }
                if e.tokens[..common] == prompt[..common] {
                    if cause.is_none() {
                        cause = Some(Reason::Expired);
                        n = common as u32;
                    }
                    continue;
                }
                // A divergent expired prefix is a changed prompt or reply, not an exact match that expired.
            }
            if e.at as usize >= prompt.len()
                && e.tokens.starts_with(&prompt[..prompt.len().min(e.tokens.len())])
            {
                // the request ends inside this state, before its resume point
                cause = Some(Reason::EndsInside);
                n = prompt.len() as u32;
                break;
            }
            if e.tokens.len() > prompt.len() || e.at as usize >= prompt.len() {
                continue;
            }
            let lcp = shared_words(&e.tokens, prompt) as u32;
            if lcp == 0 {
                continue; // a foreign state: another conversation's path
            }
            if (lcp as usize) < e.tokens.len() && (lcp as usize) < prompt.len() {
                // the paths part here
                cause = Some(if lcp < e.at && (lcp as usize) < last_user_start(starts, prompt.len()) as usize {
                    Reason::PromptChanged // an earlier message's tokens differ from what this path kept
                } else {
                    Reason::ReplyChanged // the earlier reply's own tokens differ from the request's history
                });
                n = lcp;
                at = lcp;
                kept = e.tokens[lcp as usize];
                request = prompt[lcp as usize];
                break;
            }
            // the tokens match through the state's length: the exact-reuse checks decide
            if !self.usable(e.at, starts) {
                if self.rules.planned {
                    cause = Some(if starts.is_empty() { Reason::OffGrid } else { Reason::BetweenMarks });
                }
                n = e.at;
                break;
            }
            if !cache_modes::equal(&e.decode_spans, spans, e.at) {
                cause = Some(Reason::RowsChanged);
                n = e.at;
                break;
            }
            if !crate::cache_images::matches_ids(e, query, frame) {
                cause = Some(if frame != 0 { Reason::FrameChanged } else { Reason::ImageChanged });
                n = e.at;
                break;
            }
            // this state passes every check, so find() would have returned it (or a longer one did)
            if cause.is_none() && e.at > n {
                n = e.at;
            }
        }
        if cause.is_none()
            && let Some(rec) = self.ring.held(prompt)
            && rec.at > resumed
        {
            // a removed state is a miss only when it resumed further than this lookup
            cause = Some(rec.cause);
            n = rec.at;
        }
        let reason = cause.unwrap_or(if hit.is_some() { Reason::None } else { Reason::Cold });
        Miss {
            reason,
            shared_len: n,
            resumed_len: resumed,
            lost: n.saturating_sub(resumed),
            message: message_at(starts, n),
            at,
            kept,
            request,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The derive names the first check a kept path fails, or the hit.
    #[test]
    fn the_derive_names_the_parting_and_the_hit() {
        use crate::prompt_cache::{Rules, Store as CacheStore};
        use crate::prompt_cache_fake::Fake;
        let mut fake = Fake::default();
        let mut s = CacheStore::new(fake.clone(), Rules { lookahead: 1, min_prompt: 0, ..Rules::default() }, 1 << 20);
        let t1: Vec<u32> = vec![1, 2, 3, 4, 5, 9, 9];
        let p = s.begin(&t1, 5, &[], &[], std::ptr::null_mut(), &[]);
        fake.pass(&mut s, &t1, &p);
        // a prompt sharing four words then parting inside the kept state
        let parted: Vec<u32> = vec![1, 2, 3, 4, 8, 8, 8, 8];
        let m = s.derive_miss(&parted, &[], &[], None, &[], 0);
        assert_eq!(m.reason, Reason::PromptChanged);
        assert_eq!((m.shared_len, m.at, m.kept, m.request), (4, 4, 5, 8));
        // the same prompt with its lookahead resumes: a hit
        let longer: Vec<u32> = vec![1, 2, 3, 4, 5, 9, 7, 8];
        let hit = s.lookup_rewind(&longer, 6, 0, &[], &[], &[]).entry;
        assert!(hit.is_some());
        let m = s.derive_miss(&longer, &[], &[], hit, &[], 0);
        assert_eq!(m.reason, Reason::None);
        // nothing kept: cold; a short prompt: too short
        let m = s.derive_miss(&[9, 9, 9, 9], &[], &[], None, &[], 0);
        assert_eq!(m.reason, Reason::Cold);
        let mut short = s;
        short.rules.min_prompt = 8;
        assert_eq!(short.derive_miss(&[1, 2, 3], &[], &[], None, &[], 0).reason, Reason::TooShort);
    }

    /// A noted state is held by its exact prefix, the longest wins, the newer
    /// of equals, and the ring wraps.
    #[test]
    fn the_ring_holds_the_longest_newest_prefix_and_wraps() {
        let mut r = Ring::default();
        assert_eq!(r.held(&[]), None);
        r.note(&[], 0, Reason::Evicted); // an empty run is not recorded
        assert_eq!(r.written, 0);
        let prompt: Vec<u32> = (1..=80).collect();
        r.note(&prompt[..8], 8, Reason::Evicted);
        r.note(&prompt[..12], 12, Reason::Expired);
        r.note(&prompt[..12], 12, Reason::Cleared); // the newer of the equal lengths
        let held = r.held(&prompt).unwrap();
        assert_eq!((held.len, held.at, held.cause), (12, 12, Reason::Cleared));
        // a path that parts from the record holds nothing
        let mut other = prompt.clone();
        other[3] = 99;
        assert_eq!(r.held(&other), None);
        // the ring wraps, the oldest gone
        for i in 0..SLOTS {
            r.note(&prompt[..i + 1], i as u32, Reason::Shed);
        }
        assert_eq!(r.written, SLOTS as u32 + 3);
        assert_eq!(
            r.held(&prompt[..8]),
            Some(Record {
                key: Ring::key_of(&prompt[..8]),
                at: 7,
                len: 8,
                cause: Reason::Shed,
                seq: 11
            })
        );
    }

    // Mirrors `zig/src/core/prompt_cache_miss_test.zig` (14 walks): the miss
    // reasons through the real fake-backed Store, read-only and replies
    // unchanged.
    mod store_walks {
        use super::super::*;
        use crate::prompt_cache::{Plan, Rules, Store as CacheStore};
        use crate::prompt_cache_fake::Fake;

        fn tokens(n: usize, seed: u32) -> Vec<u32> {
            (0..n as u32).map(|i| seed + i).collect()
        }

        fn img(hash: u64) -> Image<'static> {
            Image {
                pixels: &[],
                gh: 2,
                gw: 2,
                at: 4,
                tokens: 1,
                content_size: None,
                hash,
            }
        }

        fn store_with(rules: Rules, budget: u64) -> (Fake, CacheStore<Fake>) {
            let fake = Fake::default();
            (fake.clone(), CacheStore::new(fake, rules, budget))
        }

        fn rules() -> Rules {
            Rules {
                planned: true,
                grid: 4,
                tail: true,
                min_prompt: 0,
                min_gap: 2,
                lookahead: 1,
                ..Rules::default()
            }
        }

        fn plan(s: &mut CacheStore<Fake>, prompt: &[u32]) -> Plan {
            s.begin(prompt, 0, &[], &[], std::ptr::null_mut(), &[])
        }

        /// Upstream `prompt_cache_miss_test.zig:26`.
        #[test]
        fn miss_reasons_names_table_matches_the_enum_in_order() {
            use crate::prompt_cache_miss::Reason;
            let names = [
                "none",
                "cold",
                "too_short",
                "prompt_changed",
                "reply_changed",
                "image_changed",
                "frame_changed",
                "rows_changed",
                "ends_inside",
                "off_grid",
                "between_marks",
                "evicted",
                "shed",
                "expired",
                "cleared",
                "not_kept",
                "restore_failed",
            ];
            assert_eq!(names, tensorfold_core::engine_status::MISS_REASON_NAMES);
            let reasons = [
                Reason::None,
                Reason::Cold,
                Reason::TooShort,
                Reason::PromptChanged,
                Reason::ReplyChanged,
                Reason::ImageChanged,
                Reason::FrameChanged,
                Reason::RowsChanged,
                Reason::EndsInside,
                Reason::OffGrid,
                Reason::BetweenMarks,
                Reason::Evicted,
                Reason::Shed,
                Reason::Expired,
                Reason::Cleared,
                Reason::NotKept,
                Reason::RestoreFailed,
            ];
            for (i, reason) in reasons.iter().enumerate() {
                assert_eq!(reason.index(), i);
            }
        }

        /// Upstream `prompt_cache_miss_test.zig:43`.
        #[test]
        fn miss_reasons_a_store_with_nothing_says_cold_and_a_short_prompt_says_too_short() {
            let (_f, mut store) = store_with(
                Rules {
                    min_prompt: 8,
                    ..rules()
                },
                1024,
            );
            let short = tokens(4, 1);
            let l = store.lookup(&short, 0, &[], &[], &[]);
            assert_eq!(l.miss.unwrap().reason, Reason::TooShort);
            let prompt = tokens(12, 1);
            let l2 = store.lookup(&prompt, 0, &[], &[], &[]);
            assert_eq!(l2.miss.unwrap().reason, Reason::Cold);
            assert_eq!(store.miss_counts[Reason::Cold.index()], 1);
        }

        /// Upstream `prompt_cache_miss_test.zig:72`.
        #[test]
        fn miss_reasons_a_token_change_before_the_last_user_start_is_prompt_changed_after_it_reply_changed() {
            let (mut f, mut store) = store_with(rules(), 1024);
            let prompt = tokens(12, 1);
            let p1 = plan(&mut store, &prompt);
            f.pass(&mut store, &prompt, &p1);
            let mut edited = tokens(12, 1);
            edited[3] = 999;
            let starts_user = [8u32];
            let l = store.lookup_user(&edited, 12, 0, 0, 0, &[], &starts_user, &[]);
            let m = l.miss.unwrap();
            assert_eq!(m.reason, Reason::PromptChanged);
            assert_eq!(m.at, 3);
            assert_eq!(m.kept, 4); // tokens are seed+i: position 3 held 4
            assert_eq!(m.request, 999);
            let mut edited2 = tokens(12, 1);
            edited2[8] = 777;
            let l2 = store.lookup_user(&edited2, 12, 0, 0, 0, &[], &starts_user, &[]);
            let m2 = l2.miss.unwrap();
            assert_eq!(m2.reason, Reason::ReplyChanged);
            assert_eq!(m2.at, 8);
        }

        /// Upstream `prompt_cache_miss_test.zig:87`.
        #[test]
        fn miss_reasons_a_request_ending_inside_a_longer_kept_state_says_ends_inside() {
            let (mut f, mut store) = store_with(rules(), 1024);
            let long = tokens(12, 5);
            let p1 = plan(&mut store, &long);
            f.pass(&mut store, &long, &p1);
            let l = store.lookup(&long[..6], 0, &[], &[], &[]);
            let m = l.miss.unwrap();
            assert_eq!(m.reason, Reason::EndsInside);
            assert_eq!(m.shared_len, 6);
        }

        /// Upstream `prompt_cache_miss_test.zig:105`.
        #[test]
        fn miss_reasons_decode_rows_the_kept_pass_did_not_prefill_say_rows_changed() {
            let (mut f, mut store) = store_with(rules(), 1024);
            let prompt = tokens(12, 7);
            let p1 = plan(&mut store, &prompt);
            f.pass(&mut store, &prompt, &p1);
            let spans = [[0u32, 12]];
            let other = [[2u32, 12]];
            let _ = store.keep(&prompt, 8, std::ptr::null_mut(), &[], &spans);
            let l = store.lookup(&prompt, 0, &[], &[], &other);
            assert_eq!(l.miss.unwrap().reason, Reason::RowsChanged);
        }

        /// Upstream `prompt_cache_miss_test.zig:138`.
        #[test]
        fn miss_reasons_a_state_gone_for_room_says_evicted_shed_says_shed_cleared_says_cleared() {
            let (mut f, mut store) = store_with(rules(), 150);
            let a_prompt = tokens(12, 11);
            let b_prompt = tokens(12, 211);
            let p1 = plan(&mut store, &a_prompt);
            f.pass(&mut store, &a_prompt, &p1);
            let p2 = plan(&mut store, &b_prompt); // a second keep under a tiny budget evicts the first
            f.pass(&mut store, &b_prompt, &p2);
            let l = store.lookup(&a_prompt, 0, &[], &[], &[]);
            assert_eq!(l.miss.unwrap().reason, Reason::Evicted);
            // shed: a kept state leaves under a zero watermark, and its own miss says so
            let pb = plan(&mut store, &b_prompt); // consumes lookup(a)'s reservation
            f.pass(&mut store, &b_prompt, &pb);
            let _ = crate::prompt_cache_shed::shed(&mut store, 0);
            let l2 = store.lookup(&b_prompt, 0, &[], &[], &[]);
            assert_eq!(l2.miss.unwrap().reason, Reason::Shed);
            // cleared: a weight change takes the last states, and the ring says cleared, not cold
            let c_prompt = tokens(12, 411);
            let pc3 = plan(&mut store, &c_prompt); // consumes lookup(b)'s reservation
            f.pass(&mut store, &c_prompt, &pc3);
            store.clear();
            let l3 = store.lookup(&c_prompt, 0, &[], &[], &[]);
            assert_eq!(l3.miss.unwrap().reason, Reason::Cleared);
        }

        /// Upstream `prompt_cache_miss_test.zig:174`.
        #[test]
        fn miss_reasons_a_refused_keep_says_not_kept_a_failed_restore_says_restore_failed_a_full_resume_says_none() {
            let (_f, mut store) = store_with(rules(), 0);
            let prompt = tokens(12, 21);
            let _ = store.keep(&prompt, 8, std::ptr::null_mut(), &[], &[]); // zero budget refuses the keep
            let l = store.lookup(&prompt, 0, &[], &[], &[]);
            assert_eq!(l.miss.unwrap().reason, Reason::NotKept);
            // a restore the family refused: the chosen state's failure is the reply's reason
            let mut b = Fake::default();
            b.0.borrow_mut().fail_restore = true;
            let mut store2 = CacheStore::new(b.clone(), rules(), 1024);
            let kept = tokens(12, 31);
            let p2 = plan(&mut store2, &kept);
            b.pass(&mut store2, &kept, &p2);
            let l2 = plan(&mut store2, &kept);
            assert_eq!(l2.from, 0);
            assert_eq!(l2.miss.unwrap().reason, Reason::RestoreFailed);
            // a resume with nothing further available says none
            let (mut c, mut store3) = store_with(rules(), 1024);
            let full = tokens(12, 41);
            let p3 = plan(&mut store3, &full);
            c.pass(&mut store3, &full, &p3);
            let l3 = plan(&mut store3, &full);
            assert_eq!(l3.from, 8);
            let m3 = l3.miss.unwrap();
            assert_eq!(m3.reason, Reason::None);
            assert_eq!(m3.resumed_len, 8);
        }

        /// Upstream `prompt_cache_miss_test.zig:194`.
        #[test]
        fn miss_reasons_the_field_is_diagnostics_only_lookups_marks_and_restores_unchanged() {
            let (mut f, mut store) = store_with(rules(), 1024);
            let prompt = tokens(12, 51);
            let p1 = plan(&mut store, &prompt);
            f.pass(&mut store, &prompt, &p1);
            let l1 = store.lookup(&prompt, 0, &[], &[], &[]);
            let l2 = store.lookup(&prompt, 0, &[], &[], &[]);
            assert_eq!(store.entry(l1.entry.unwrap()).at, store.entry(l2.entry.unwrap()).at);
            assert_eq!(store.entry(l2.entry.unwrap()).at, 8);
            assert_eq!(l1.miss.unwrap().reason, Reason::None);
            assert_eq!(l2.miss.unwrap().reason, Reason::None);
            assert_eq!(l1.miss.unwrap().shared_len, l2.miss.unwrap().shared_len);
        }

        /// Upstream `prompt_cache_miss_test.zig:211`.
        #[test]
        fn miss_reasons_a_hit_ignores_an_older_shorter_removed_prefix_on_the_same_path() {
            let (mut f, mut store) = store_with(rules(), 1024);
            let prompt = tokens(12, 61);
            let p1 = plan(&mut store, &prompt);
            f.pass(&mut store, &prompt, &p1); // a state at 8 resumes this prompt
            store.ring.note(&prompt[..4], 4, Reason::Evicted); // an older, shorter removed prefix
            let l = store.lookup(&prompt, 0, &[], &[], &[]);
            let m = l.miss.unwrap();
            assert_eq!(m.reason, Reason::None);
            assert_eq!(m.resumed_len, 8);
            assert_eq!(m.lost, 0);
        }

        /// Upstream `prompt_cache_miss_test.zig:225`.
        #[test]
        fn miss_reasons_a_kept_state_off_the_grid_says_off_grid() {
            let (f, mut store) = store_with(rules(), 1024);
            let prompt = tokens(12, 71);
            f.0.borrow_mut().at = 3;
            let _ = store.keep(&prompt, 3, std::ptr::null_mut(), &[], &[]); // off the 4-token grid
            let l = store.lookup(&prompt, 0, &[], &[], &[]);
            assert_eq!(l.miss.unwrap().reason, Reason::OffGrid);
        }

        /// Upstream `prompt_cache_miss_test.zig:240`.
        #[test]
        fn miss_reasons_a_kept_state_between_the_requests_marks_says_between_marks() {
            let (f, mut store) = store_with(rules(), 1024);
            let prompt = tokens(12, 73);
            f.0.borrow_mut().at = 3;
            let _ = store.keep(&prompt, 3, std::ptr::null_mut(), &[], &[]); // 3 is not one of the request's starts
            let starts = [4u32, 8];
            let l = store.lookup_user(&prompt, 12, 0, 0, 0, &[], &starts, &[]);
            assert_eq!(l.miss.unwrap().reason, Reason::BetweenMarks);
        }

        /// Upstream `prompt_cache_miss_test.zig:256`.
        #[test]
        fn miss_reasons_a_different_image_identity_says_image_changed() {
            let (f, mut store) = store_with(rules(), 1024);
            let prompt = tokens(12, 79);
            f.0.borrow_mut().at = 8;
            let kept = [img(7)];
            let other = [img(8)];
            let _ = store.keep_born_images(
                &prompt,
                12,
                8,
                std::ptr::null_mut(),
                &[],
                &[],
                &kept,
            );
            let l = store.lookup_user_images(&prompt, 12, 0, 0, 0, &[], &[], &[], &other);
            assert_eq!(l.miss.unwrap().reason, Reason::ImageChanged);
        }

        /// Upstream `prompt_cache_miss_test.zig:271`.
        #[test]
        fn miss_reasons_a_different_pre_image_frame_says_frame_changed() {
            let (f, mut store) = store_with(rules(), 1024);
            let prompt = tokens(12, 83);
            f.0.borrow_mut().at = 8;
            let image = [img(7)];
            let _ = store.keep_born_frame(
                &prompt,
                12,
                8,
                std::ptr::null_mut(),
                &[],
                &[],
                &image,
                1,
            );
            let l = store.lookup_user_frame(&prompt, 12, 0, 0, 0, &[], &[], &[], &image, 2);
            assert_eq!(l.miss.unwrap().reason, Reason::FrameChanged);
        }

        /// Upstream `prompt_cache_miss_test.zig:286`.
        #[test]
        fn miss_reasons_an_expired_kept_state_says_expired() {
            let (f, mut store) = store_with(rules(), 1024);
            let prompt = tokens(12, 89);
            f.0.borrow_mut().at = 8;
            let _ = store.keep(&prompt, 8, std::ptr::null_mut(), &[], &[]);
            let held = store.lookup(&prompt, 0, &[], &[], &[]);
            let held_id = held.entry.unwrap();
            // Keep the expired entry alive through both later lookups via
            // the same saved-state pointer seam upstream's `store.expired`
            // names (upstream holds the returned entry open).
            let saved_ptr = {
                let saved = &store.entries()[0].saved;
                <Fake as crate::prompt_cache::Snapshots>::saved_ptr(saved)
            };
            store.expired_ptr(saved_ptr as usize);
            let l = store.lookup(&prompt, 0, &[], &[], &[]);
            assert_eq!(l.miss.unwrap().reason, Reason::Expired);
            let foreign = tokens(12, 189);
            let unrelated = store.lookup(&foreign, 0, &[], &[], &[]);
            assert_eq!(unrelated.miss.unwrap().reason, Reason::Cold);
            let _ = held_id;
        }
    }
}
