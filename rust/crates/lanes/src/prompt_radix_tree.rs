//! The paged prompt cache's tree: nodes are runs of whole pages keyed by
//! tokens, each may end in a family snapshot.
//!
//! Port of `zig/src/core/prompt_radix_tree.zig` (517 lines): this is the key
//! layer (the node and the tree over the page store follow).

use crate::cache_images::Identity;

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
}
