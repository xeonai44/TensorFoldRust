//! Why a reply stopped resuming: the lookup-time cause, read-only, after the
//! store's restore choice; unallocated.
//!
//! Port of `zig/src/core/prompt_cache_miss.zig` (165 lines): the cause codes,
//! the miss's facts and the fixed ring. The read-only `derive` follows once the
//! store keeps the position index, the ring and its image frame.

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

#[cfg(test)]
mod tests {
    use super::*;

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
