//! Paged-cache diagnostics read the chosen lookup afterward; fixed-size
//! history never changes reuse or eviction.
//!
//! Port of `zig/src/core/lanes/paged_why.zig` (182 lines): the removal record
//! and its key digest (the tree-coupled diagnose follows).

use crate::cache_images::Identity;
use crate::prompt_radix_tree::{Key, Ns};
use crate::why::Reason;
use tensorfold_core::wyhash::Wyhash;

/// The key digest's running hash, images folded in without repeating a neighbour.
struct Hash {
    h: Wyhash,
    last: Option<Identity>,
}

impl Hash {
    fn init(ns: Ns, n: usize) -> Hash {
        let mut h = Wyhash::init(0);
        h.update(&ns.namespace.to_ne_bytes());
        h.update(&ns.frame.to_ne_bytes());
        h.update(&[u8::from(ns.salt.is_some())]);
        if let Some(salt) = ns.salt {
            h.update(&salt.to_ne_bytes());
        }
        h.update(&(n as u64).to_ne_bytes());
        Hash { h, last: None }
    }

    fn image(&mut self, i: Identity) {
        if self.last == Some(i) {
            return;
        }
        let words =
            [u64::from(i.at), u64::from(i.tokens), u64::from(i.gh), u64::from(i.gw), i.hash];
        for w in words {
            self.h.update(&w.to_ne_bytes());
        }
        self.last = Some(i);
    }
}

/// The digest naming a prompt prefix of `n` words under a key.
fn digest(k: &Key<'_>, n: usize) -> u64 {
    let mut h = Hash::init(k.ns, n);
    for t in &k.tokens[..n] {
        h.h.update(&t.to_ne_bytes());
    }
    for i in k.images {
        if (i.at as usize) < n {
            h.image(*i);
        }
    }
    h.h.final_()
}

/// One remembered removal: the key digest, its word count, its position and
/// why.
///
/// Upstream: `paged_why.zig:41  pub const Rec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rec {
    pub key: u64,
    pub n: u32,
    pub at: u32,
    pub reason: Reason,
}

impl Default for Rec {
    fn default() -> Self {
        Rec { key: 0, n: 0, at: 0, reason: Reason::Cold }
    }
}

/// A removed entry's identity in the fixed history (a tree's `gone`).
///
/// Upstream: `paged_why.zig:40  pub const Gone`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gone {
    pub recs: [Rec; 64],
    pub next: u8,
}

impl Default for Gone {
    fn default() -> Self {
        Gone { recs: [Rec::default(); 64], next: 0 }
    }
}

impl Gone {
    /// Records a removal, renaming the same one.
    ///
    /// Upstream: `paged_why.zig:44  pub fn note`.
    pub fn note(&mut self, key: u64, n: usize, at: u32, reason: Reason) {
        if n == 0 || at == 0 {
            return;
        }
        for r in &mut self.recs {
            if r.key == key && r.n == n as u32 && r.at == at {
                r.reason = reason;
                return;
            }
        }
        self.recs[self.next as usize] = Rec { key, n: n as u32, at, reason };
        self.next = ((self.next as usize + 1) % self.recs.len()) as u8;
    }

    /// The deepest remembered removal past `from` that still prefixes `k`.
    ///
    /// Upstream: `paged_why.zig:54  pub fn match` (named for Rust's `match`).
    pub fn match_key(&self, k: &Key<'_>, from: u32) -> Option<Rec> {
        let mut best: Option<Rec> = None;
        for r in self.recs {
            if r.n == 0
                || r.n as usize > k.tokens.len()
                || r.at <= from
                || best.is_some_and(|b| r.at <= b.at)
            {
                continue;
            }
            if digest(k, r.n as usize) == r.key {
                best = Some(r);
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port adds this walk (upstream's rides the tree tests): a removal is
    /// remembered by its recomputed key, the same one renames, and the
    /// deepest past `from` wins.
    #[test]
    fn removals_are_remembered_renamed_and_matched_deepest() {
        let k = Key {
            tokens: &[1, 2, 3, 4, 5, 6, 7, 8],
            images: &[],
            ns: Ns::default(),
        };
        let key4 = digest(&k, 4);
        let key6 = digest(&k, 6);
        assert_ne!(key4, key6);
        let mut g = Gone::default();
        // position 0 is never recorded
        g.note(key4, 4, 0, Reason::Evicted);
        assert_eq!(g, Gone::default());
        g.note(key4, 4, 4, Reason::Evicted);
        g.note(key6, 6, 6, Reason::Expired);
        let hit = g.match_key(&k, 0).unwrap();
        assert_eq!((hit.at, hit.reason), (6, Reason::Expired));
        // past 6, only deeper removals count
        assert_eq!(g.match_key(&k, 6), None);
        // the same removal renames instead of taking a second slot
        g.note(key4, 4, 4, Reason::NotKept);
        assert_eq!(g.recs.iter().filter(|r| r.at == 4).count(), 1);
        let hit = g.match_key(&k, 0).unwrap();
        assert_eq!((hit.at, hit.reason), (6, Reason::Expired));
        // a key of another length never matches
        let short = Key { tokens: &[1, 2, 3], images: &[], ns: Ns::default() };
        // n=4 is past its three tokens, n=6 too: no removal prefixes it
        assert_eq!(g.match_key(&short, 0), None);
        // the ring wraps
        let mut g = Gone::default();
        for i in 1..=65u32 {
            g.note(u64::from(i), i as usize % 9 + 1, i, Reason::Cold);
        }
        assert_eq!(g.next, 1); // 65 notes put the next at 65 % 64
    }
}
