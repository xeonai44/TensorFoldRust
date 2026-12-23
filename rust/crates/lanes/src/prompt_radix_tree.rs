//! The paged prompt cache's tree: nodes are runs of whole pages keyed by
//! tokens, each may end in a family snapshot.
//!
//! Port of `zig/src/core/prompt_radix_tree.zig` (517 lines) and
//! `prompt_radix_tail.zig`: the key layer, the tail and the node/entry
//! records over the arena (ADR-072); the tree's walks follow.

use crate::cache_images::Identity;

/// A checkpoint's rows past its page edge: what it matches, and its partial
/// page as one held copy a prefix group.
///
/// Upstream: `prompt_radix_tail.zig:12  pub const Tail` (its make/free/handOut
/// waits on the tree).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tail {
    /// Rows past the edge (1 to a page less one).
    pub r: u32,
    /// The words past the edge: its `r` rows and the tree's `ahead` more.
    pub key: Vec<u32>,
    /// The images overlapping them, at prompt positions.
    pub images: Vec<Identity>,
    /// The Ns its rows were computed under.
    pub ns: Ns,
    /// Page-major like a node's: one held copy a prefix group, its first `r`
    /// rows valid; never written again.
    pub ids: Vec<u32>,
}

impl Tail {
    /// Whether `k` repeats this tail past `edge`: its words, the `ahead` more,
    /// its images and its Ns.
    ///
    /// Upstream: `prompt_radix_tail.zig:25  pub fn matches`.
    pub fn matches(&self, edge: usize, k: &Key<'_>) -> bool {
        if self.ns != k.ns || k.tokens.len() < edge + self.key.len() {
            return false;
        }
        if self.key != k.tokens[edge..][..self.key.len()] {
            return false;
        }
        same_images(&self.images, k.images, edge, edge + self.key.len())
    }
}

/// The state kept at a node's end.
///
/// Upstream: `prompt_radix_tree.zig:47  pub const Entry`.
#[derive(Default)]
pub struct Entry<'a> {
    /// The family's legacy snapshot; None when it declares none (its state is
    /// in `parts`).
    pub saved: Option<crate::prompt_cache::Saved>,
    /// The checkpoint groups' pages (C3), each id named in the tree's `holds`.
    pub parts: Vec<crate::prompt_radix_parts::Part<'a>>,
    pub bytes: u64,
    /// The length of the prompt that kept it: a later turn's is longer.
    pub born: u32,
    /// The store's clock at its last keep or resume.
    pub used: u64,
    /// The last prompt that kept or resumed it.
    pub last: Vec<u32>,
    /// Kept at a shared system block's cut: other conversations resume it, so
    /// its own never supersedes it.
    pub shared: bool,
    /// A later prompt resumed from it: it outlives the entries nobody has
    /// asked for.
    pub hit: bool,
    /// Resumed again after a later prompt kept a state below it: a turn
    /// several continuations share, never superseded.
    pub branched: bool,
    /// Its rows past its node's end (C4); None at the node's end.
    pub tail: Option<Tail>,
}



/// One run of whole pages, keyed by tokens, ending in an optional state.
///
/// Upstream: `prompt_radix_tree.zig:95  pub const Node` (its `*Node` links are
/// arena indices, ADR-072).
#[derive(Default)]
pub struct Node<'a> {
    pub parent: Option<u32>,
    /// Tokens up to the end of this node.
    pub end: u32,
    /// The tokens of this node's pages, a page's worth each, and the tree's
    /// `ahead` more past its last page.
    pub tokens: Vec<u32>,
    pub pages: Vec<u32>,
    /// The images overlapping its rows and `ahead` words, at prompt positions;
    /// empty for text.
    pub images: Vec<Identity>,
    /// The Ns its rows were computed under.
    pub ns: Ns,
    pub kids: Vec<u32>,
    pub entry: Option<Entry<'a>>,
    /// Entries past its end inside the next page (C4), each with its tail.
    pub tails: Vec<Entry<'a>>,
    pub used: u64,
    /// A keep or a restore in progress here: no eviction or prune takes this
    /// node, its entry or its path.
    pub pins: u32,
}


/// What rows depend on beyond their key and images: a tree never shares a page
/// between two of these.
///
/// Upstream: `prompt_radix_tree.zig:19  pub const Ns`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ns {
    pub namespace: u64,
    pub frame: u32,
    pub salt: Option<u64>,
}

/// What a walk matches: the words from the prompt's start, the images over
/// them in prompt order, and their Ns.
///
/// Upstream: `prompt_radix_tree.zig:22  pub const Key`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Key<'a> {
    pub tokens: &'a [u32],
    pub images: &'a [Identity],
    pub ns: Ns,
}

/// The images whose rows overlap [lo, hi), of a list in prompt order.
///
/// Upstream: `prompt_radix_tree.zig:29  pub fn overlapping`.
#[must_use]
pub fn overlapping(ids: &[Identity], lo: usize, hi: usize) -> &[Identity] {
    let mut a = 0;
    while a < ids.len() && (ids[a].at as usize) + ids[a].tokens as usize <= lo {
        a += 1;
    }
    let mut b = a;
    while b < ids.len() && (ids[b].at as usize) < hi {
        b += 1;
    }
    &ids[a..b]
}

/// Whether the same images, exactly, overlap [lo, hi) in both lists.
///
/// Upstream: `prompt_radix_tree.zig:38  pub fn sameImages`.
#[must_use]
pub fn same_images(x: &[Identity], y: &[Identity], lo: usize, hi: usize) -> bool {
    let a = overlapping(x, lo, hi);
    let b = overlapping(y, lo, hi);
    a == b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(at: u32, tokens: u32, hash: u64) -> Identity {
        Identity { at, tokens, gh: 2, gw: 2, hash }
    }

    /// The port adds this walk (upstream has none): only the images whose rows
    /// overlap a span count, and both lists must agree exactly.
    #[test]
    fn overlapping_keeps_only_the_rows_a_span_touches() {
        let ids = [image(0, 4, 1), image(10, 4, 2), image(30, 8, 3)];
        assert_eq!(overlapping(&ids, 0, 4), &ids[..1]);
        // an image ending exactly at lo does not overlap
        assert_eq!(overlapping(&ids, 4, 10), &[] as &[Identity]);
        // rows 10..14 touch the second
        assert_eq!(overlapping(&ids, 10, 14), &ids[1..2]);
        // a wide span takes several
        assert_eq!(overlapping(&ids, 0, 38), &ids[..]);
        assert!(same_images(&ids, &ids, 0, 38));
        // a list missing the images outside the span still agrees inside it
        let trimmed = [image(10, 4, 2)];
        assert!(same_images(&ids, &trimmed, 10, 14));
        let mut changed = ids;
        changed[1].hash += 1;
        assert!(!same_images(&ids, &changed, 0, 38));
        assert!(same_images(&ids, &changed, 0, 4)); // the changed image is not in the span
    }
    /// The port adds this walk for the tail: it matches a key repeating its
    /// words and images past the edge, and refuses a shorter key or another Ns.
    #[test]
    fn a_tail_matches_its_words_and_images_past_the_edge() {
        let tl = Tail {
            r: 2,
            key: vec![5, 6, 7],
            images: vec![image(5, 2, 1)],
            ns: Ns { namespace: 1, frame: 0, salt: None },
            ids: vec![9],
        };
        let k = Key {
            tokens: &[1, 2, 3, 4, 5, 6, 7, 8],
            images: &[image(5, 2, 1)],
            ns: tl.ns,
        };
        assert!(tl.matches(4, &k));
        // the words past the edge differ
        let mut other = k;
        other.tokens = &[1, 2, 3, 4, 5, 6, 9, 8];
        assert!(!tl.matches(4, &other));
        // a key too short for the edge and the tail
        let short = Key { tokens: &[1, 2, 3], images: &[], ns: tl.ns };
        assert!(!tl.matches(4, &short));
        // another Ns never matches
        let ns = Key { ns: Ns { salt: Some(2), ..tl.ns }, ..k };
        assert!(!tl.matches(4, &ns));
        // another image identity in the span never matches
        let img = Key { images: &[image(5, 2, 2)], ..k };
        assert!(!tl.matches(4, &img));
    }

}
