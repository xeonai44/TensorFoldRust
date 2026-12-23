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
            if !crate::cache_images::matches(e, images, frame) {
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
}
