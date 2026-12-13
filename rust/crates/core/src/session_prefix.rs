//! Session entries by prefix: a trie over chained page digests, one node per
//! distinct run of full pages a tag.
//!
//! Partial port of `zig/src/sessions/prefix.zig` (594 lines): the digest
//! chain and entry identity (ADR-052); the `Index` trie follows.

use blake2::digest::consts::U16;
use blake2::{Blake2b, Digest as _};

/// A 128-bit page digest.
///
/// Upstream: `prefix.zig:5  pub const Digest`.
pub type Digest = [u8; 16];
/// The Blake2b hash with a 128-bit digest.
type Blake = Blake2b<U16>;
/// "No entry".
///
/// Upstream: `prefix.zig:6  pub const none`.
pub const NONE: u32 = u32::MAX;

/// Chained digests of the full pages of ids under a tag: `out[j]` determines
/// tag and `ids[0 .. page (j + 1)]`.
///
/// Upstream: `prefix.zig:10  pub fn chain`.
pub fn chain(tag: u32, ids: &[i32], page: u32, out: &mut [Digest]) {
    let mut prev = root(tag);
    for (j, o) in out.iter_mut().enumerate() {
        let at = j * page as usize;
        *o = step(&prev, &ids[at..][..page as usize]);
        prev = *o;
    }
}

/// The digest of a tag's empty prefix.
///
/// Upstream: `prefix.zig:19  pub fn root`.
pub fn root(tag: u32) -> Digest {
    let mut h = Blake::new();
    h.update(b"tf-sess-root");
    h.update(tag.to_ne_bytes());
    h.finalize().into()
}

/// The next page's digest.
///
/// Upstream: `prefix.zig:27  pub fn step`.
pub fn step(prev: &Digest, page_ids: &[i32]) -> Digest {
    let mut h = Blake::new();
    h.update(prev);
    for id in page_ids {
        h.update(id.to_ne_bytes());
    }
    h.finalize().into()
}

/// An entry's identity: its node's digest (tag and full pages), its length
/// and tail.
///
/// Upstream: `prefix.zig:35  pub fn entryKey`.
pub fn entry_key(node: &Digest, pos: u64, tail: &[i32]) -> Digest {
    let mut h = Blake::new();
    h.update(b"tf-sess-entry");
    h.update(node);
    h.update(pos.to_ne_bytes());
    for id in tail {
        h.update(id.to_ne_bytes());
    }
    h.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's trie walks cover these through `Index`; this one pins the
    /// chain and the entry identity.
    #[test]
    fn the_chain_follows_the_pages_and_the_entry_key_its_parts() {
        let tag = 7u32;
        let page = 4u32;
        let ids: Vec<i32> = (0..12).collect();
        let mut digests = [Digest::default(); 3];
        chain(tag, &ids, page, &mut digests);
        let mut prev = root(tag);
        for (j, want) in digests.iter().enumerate() {
            let got = step(&prev, &ids[j * page as usize..][..page as usize]);
            assert_eq!(got, *want);
            prev = got;
        }
        // A different tag starts another chain, and a different id steps elsewhere.
        let mut other = [Digest::default(); 3];
        chain(tag + 1, &ids, page, &mut other);
        assert_ne!(digests, other);
        assert_ne!(
            step(&root(tag), &[0, 1, 2, 4]),
            step(&root(tag), &[0, 1, 2, 3])
        );

        let node = digests[2];
        let key = entry_key(&node, 12, &[9, 8]);
        assert_eq!(key, entry_key(&node, 12, &[9, 8]));
        assert_ne!(key, entry_key(&node, 12, &[9, 7]));
        assert_ne!(key, entry_key(&node, 13, &[9, 8]));
        assert_ne!(key, entry_key(&digests[1], 12, &[9, 8]));
        assert_eq!(root(tag).len(), 16);
    }
}
