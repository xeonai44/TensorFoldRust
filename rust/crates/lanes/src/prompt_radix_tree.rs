//! The paged prompt cache's tree: nodes are runs of whole pages keyed by
//! tokens, each may end in a family snapshot.
//!
//! Port of `zig/src/core/prompt_radix_tree.zig` (517 lines) and
//! `prompt_radix_tail.zig`: the key layer, the tail and the node/entry
//! records over the arena (ADR-072); the tree's walks follow.

use crate::cache_images::Identity;
use crate::prompt_cache::{Counts, Pages, Snapshots};
use crate::prompt_radix_parts::Holds;
use crate::prompt_radix_why::Gone;
use crate::why::Reason;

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


/// The tree: its family and page store, the arena of nodes (ADR-072), the page
/// holds, the counters and the removal history.
///
/// Upstream: `prompt_radix_tree.zig:115  pub const Tree`.
pub struct Tree<'a> {
    pub family: &'a mut dyn Snapshots,
    pub pages: &'a mut dyn Pages,
    /// Tokens a page holds.
    pub page: usize,
    /// Prefix groups: page ids a logical page, page-major on each node
    /// (`pages[p * per + g]`).
    pub per: usize,
    /// Tokens past a page that its rows read (the family's lookahead): a page
    /// matches only when they match too.
    pub ahead: usize,
    /// The root's arena index.
    pub root: u32,
    pub clock: u64,
    /// The pages the tree holds, one pool reference each however many nodes
    /// name them.
    pub holds: Holds,
    /// Snapshots the tree holds.
    pub snaps: usize,
    pub counts: Counts,
    pub gone: Gone,
    pub removal_reason: Reason,
    /// The node arena and its free list.
    pub nodes: Vec<Node<'a>>,
    pub free_nodes: Vec<u32>,
}

impl<'a> Tree<'a> {
    /// A tree with its root and nothing else, over `family` and `pages`.
    ///
    /// Upstream: `prompt_radix_tree.zig:135  pub fn init`.
    pub fn init(
        family: &'a mut dyn Snapshots,
        pages: &'a mut dyn Pages,
        page: usize,
        ahead: usize,
        per: usize,
    ) -> Tree<'a> {
        let nodes = vec![Node::default()]; // the root
        Tree {
            family,
            pages,
            page,
            per,
            ahead,
            root: 0,
            clock: 0,
            holds: Holds::default(),
            snaps: 0,
            counts: Counts::default(),
            gone: Gone::default(),
            removal_reason: Reason::Evicted,
            nodes,
            free_nodes: Vec::new(),
        }
    }

    /// Logical pages of node `n`: its ids over the prefix groups.
    ///
    /// Upstream: `prompt_radix_tree.zig:142  pub fn npages`.
    pub fn npages(&self, n: u32) -> usize {
        self.nodes[n as usize].pages.len() / self.per
    }

    /// The kid of `n` whose first page `k` repeats from `at`: its words, the
    /// `ahead` more, its images and its Ns.
    ///
    /// Upstream: `prompt_radix_tree.zig:207  fn child`.
    fn child(&self, n: u32, k: &Key<'_>, at: usize) -> Option<u32> {
        let w = self.page + self.ahead;
        for &c in &self.nodes[n as usize].kids {
            let node = &self.nodes[c as usize];
            if node.ns != k.ns || node.tokens[..w] != k.tokens[at..][..w] {
                continue;
            }
            if same_images(&node.images, k.images, at, at + w) {
                return Some(c);
            }
        }
        None
    }

    /// Whole pages of `n` (from `at`) that `k` repeats, words, `ahead` more and
    /// images each, at most `most`.
    ///
    /// Upstream: `prompt_radix_tree.zig:216  fn common`.
    fn common(&self, n: u32, k: &Key<'_>, at: usize, most: usize) -> usize {
        let w = self.page + self.ahead;
        let node = &self.nodes[n as usize];
        let mut p = 0;
        while p < self.npages(n) && p < most {
            let lo = at + p * self.page;
            if node.tokens[p * self.page..][..w] != k.tokens[lo..][..w] {
                break;
            }
            if !same_images(&node.images, k.images, lo, lo + w) {
                break;
            }
            p += 1;
        }
        p
    }

    /// Logical pages of `tokens` (`np` whole pages and `ahead` more) the tree
    /// holds, their ids into `path` if any; the deepest node into `last`.
    ///
    /// Upstream: `prompt_radix_tree.zig:303  pub fn heldPrefix`.
    pub fn held_prefix(
        &self,
        k: &Key<'_>,
        np: usize,
        mut path: Option<&mut [u32]>,
        last: &mut Option<u32>,
    ) -> usize {
        let mut node = self.root;
        let mut pi: usize = 0;
        while pi < np {
            let Some(c) = self.child(node, k, pi * self.page) else {
                break;
            };
            let p = self.common(c, k, pi * self.page, np - pi);
            if let Some(out) = path.as_deref_mut() {
                out[pi * self.per..][..p * self.per]
                    .copy_from_slice(&self.nodes[c as usize].pages[..p * self.per]);
            }
            pi += p;
            node = c;
            if p < self.npages(c) {
                break;
            }
        }
        *last = if node == self.root { None } else { Some(node) };
        pi
    }



    /// Puts `tokens` (whole pages, `mine` the caller's ids page-major, `ahead`
    /// more) in the tree; `path` gets its ids.
    ///
    /// Upstream: `prompt_radix_tree.zig:341  pub fn insert`.
    pub fn insert(&mut self, k: &Key<'_>, mine: &[u32], path: &mut [u32]) -> u32 {
        let np = mine.len() / self.per;
        let mut node = self.root;
        let mut pi: usize = 0;
        while pi < np {
            let Some(c) = self.child(node, k, pi * self.page) else {
                let own_tokens = k.tokens[pi * self.page..].to_vec();
                let own_pages = mine[pi * self.per..].to_vec();
                let own_images = overlapping(k.images, pi * self.page, k.tokens.len()).to_vec();
                let end = (np * self.page) as u32;
                let leaf = self.nodes.len() as u32;
                // before the leaf is linked: what follows cannot fail
                self.holds
                    .reserve(own_pages.len())
                    .expect("the holds reserve before linking");
                self.nodes.push(Node {
                    parent: Some(node),
                    end,
                    tokens: own_tokens,
                    pages: own_pages,
                    images: own_images,
                    ns: k.ns,
                    ..Node::default()
                });
                self.nodes[node as usize].kids.push(leaf);
                for id in &self.nodes[leaf as usize].pages {
                    self.holds.share_assume_capacity(self.pages, *id);
                }
                path[pi * self.per..].copy_from_slice(&self.nodes[leaf as usize].pages);
                self.touch(leaf);
                return leaf;
            };
            let p = self.common(c, k, pi * self.page, np - pi);
            let up = if p < self.npages(c) { self.split(c, p) } else { c };
            path[pi * self.per..][..p * self.per]
                .copy_from_slice(&self.nodes[up as usize].pages[..p * self.per]);
            self.touch(up);
            node = up;
            pi += p;
        }
        node
    }


    /// Retains `pages` once more for the caller and marks `n` used.
    ///
    /// Upstream: `prompt_radix_tree.zig:290  fn hand`.
    fn hand(&mut self, n: u32, pages: &[u32], adopt: &mut Vec<u32>) {
        adopt.reserve(pages.len());
        for id in pages {
            self.pages.retain(*id);
            adopt.push(*id);
        }
        self.touch(n);
    }

    /// The node's pages retained once more for the caller; the node marked
    /// used.
    ///
    /// Upstream: `prompt_radix_tree.zig:292  pub fn holds`.
    pub fn holds(&mut self, n: u32, adopt: &mut Vec<u32>) {
        let pages = std::mem::take(&mut self.nodes[n as usize].pages);
        self.hand(n, &pages, adopt);
        self.nodes[n as usize].pages = pages;
    }

    /// Splits `c` after its first `p` pages: a node of those pages now stands
    /// above it.
    ///
    /// Upstream: `prompt_radix_tree.zig:375  fn split`.
    fn split(&mut self, c: u32, p: usize) -> u32 {
        let parent = self.nodes[c as usize].parent.expect("a split child has a parent");
        let cut = self.nodes[parent as usize].end + (p * self.page) as u32;
        let head_tokens = self.nodes[c as usize].tokens[..p * self.page + self.ahead].to_vec();
        let tail_tokens = self.nodes[c as usize].tokens[p * self.page..].to_vec();
        let head_pages = self.nodes[c as usize].pages[..p * self.per].to_vec();
        let tail_pages = self.nodes[c as usize].pages[p * self.per..].to_vec();
        // each side keeps the images over its rows and `ahead` words
        let head_images = overlapping(
            &self.nodes[c as usize].images,
            self.nodes[parent as usize].end as usize,
            cut as usize + self.ahead,
        )
        .to_vec();
        let tail_images = overlapping(
            &self.nodes[c as usize].images,
            cut as usize,
            self.nodes[c as usize].end as usize + self.ahead,
        )
        .to_vec();
        let (used, ns) = (self.nodes[c as usize].used, self.nodes[c as usize].ns);
        let up = self.nodes.len() as u32;
        self.nodes.push(Node {
            parent: Some(parent),
            end: cut,
            tokens: head_tokens,
            pages: head_pages,
            images: head_images,
            ns,
            used,
            ..Node::default()
        });
        self.nodes[up as usize].kids.push(c);
        let slot = self
            .nodes[parent as usize]
            .kids
            .iter()
            .position(|&x| x == c)
            .expect("the child is linked");
        self.nodes[parent as usize].kids[slot] = up;
        let tail = &mut self.nodes[c as usize];
        tail.tokens = tail_tokens;
        tail.pages = tail_pages;
        tail.images = tail_images;
        tail.parent = Some(up);
        up
    }

    /// Marks `n` used now.
    ///
    /// Upstream: `prompt_radix_tree.zig:193  pub fn touch`.
    pub fn touch(&mut self, n: u32) {
        self.clock += 1;
        self.nodes[n as usize].used = self.clock;
    }

    /// The pages of the path to `n`, each held once more for the caller; the
    /// nodes marked used.
    ///
    /// Upstream: `prompt_radix_tree.zig:325  pub fn take`.
    pub fn take(&mut self, n: u32, adopt: &mut Vec<u32>) {
        let mut path: Vec<u32> = Vec::new();
        let mut w = Some(n);
        while let Some(x) = w {
            if self.nodes[x as usize].parent.is_some() {
                path.push(x);
            }
            w = self.nodes[x as usize].parent;
        }
        adopt.reserve(n as usize / self.page * self.per);
        while let Some(x) = path.pop() {
            for id in &self.nodes[x as usize].pages {
                self.pages.retain(*id);
                adopt.push(*id);
            }
            self.touch(x);
        }
    }

    /// Pages of `k` (whole pages, then `ahead` words) the tree holds from the
    /// start.
    ///
    /// Upstream: `prompt_radix_tree.zig:319  pub fn have`.
    pub fn have(&self, k: &Key<'_>) -> usize {
        let mut last: Option<u32> = None;
        self.held_prefix(k, (k.tokens.len().saturating_sub(self.ahead)) / self.page, None, &mut last)
    }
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

    /// The port adds this walk for the tree's arena: it starts at a root and
    /// counts whole pages across the prefix groups.
    #[test]
    fn a_tree_starts_at_its_root_and_counts_whole_pages() {
        struct NoFamily;
        impl crate::prompt_cache::Snapshots for NoFamily {
            fn bytes(&self, _at: u32) -> u64 { unreachable!() }
            fn save(&mut self, _owner: *mut core::ffi::c_void, _at: u32) -> Result<crate::prompt_cache::Saved, crate::prompt_cache::StoreError> { unreachable!() }
            fn restore(&mut self, _owner: *mut core::ffi::c_void, _saved: &crate::prompt_cache::Saved) -> Result<(), crate::prompt_cache::StoreError> { unreachable!() }
            fn drop_saved(&mut self, _saved: crate::prompt_cache::Saved) { unreachable!() }
            fn saved_ptr(_saved: &crate::prompt_cache::Saved) -> *mut core::ffi::c_void { unreachable!() }
        }
        struct NoPages;
        impl crate::prompt_cache::Pages for NoPages {
            fn bytes(&self) -> u64 { unreachable!() }
            fn retain(&mut self, _id: u32) { unreachable!() }
            fn release(&mut self, _id: u32) { unreachable!() }
            fn holders(&self, _id: u32) -> u32 { unreachable!() }
            fn available(&self) -> usize { unreachable!() }
        }
        let mut fam = NoFamily;
        let mut pages = NoPages;
        let mut t = Tree::init(&mut fam, &mut pages, 256, 1, 2);
        assert_eq!((t.root, t.nodes.len()), (0, 1));
        assert_eq!(t.npages(0), 0);
        t.nodes[0].pages = vec![1, 2, 3, 4];
        assert_eq!(t.npages(0), 2); // four ids over two prefix groups
        assert_eq!(t.removal_reason, Reason::Evicted);
    }

    /// The port adds this walk for `heldPrefix`/`have`: a matching child's whole
    /// pages are held (their ids into the path), a parting key holds a prefix,
    /// and another Ns never matches.
    #[test]
    fn a_held_prefix_walks_the_matching_pages() {
        struct NoFamily;
        impl crate::prompt_cache::Snapshots for NoFamily {
            fn bytes(&self, _at: u32) -> u64 { unreachable!() }
            fn save(&mut self, _owner: *mut core::ffi::c_void, _at: u32) -> Result<crate::prompt_cache::Saved, crate::prompt_cache::StoreError> { unreachable!() }
            fn restore(&mut self, _owner: *mut core::ffi::c_void, _saved: &crate::prompt_cache::Saved) -> Result<(), crate::prompt_cache::StoreError> { unreachable!() }
            fn drop_saved(&mut self, _saved: crate::prompt_cache::Saved) { unreachable!() }
            fn saved_ptr(_saved: &crate::prompt_cache::Saved) -> *mut core::ffi::c_void { unreachable!() }
        }
        struct NoPages;
        impl crate::prompt_cache::Pages for NoPages {
            fn bytes(&self) -> u64 { unreachable!() }
            fn retain(&mut self, _id: u32) { unreachable!() }
            fn release(&mut self, _id: u32) { unreachable!() }
            fn holders(&self, _id: u32) -> u32 { unreachable!() }
            fn available(&self) -> usize { unreachable!() }
        }
        let mut fam = NoFamily;
        let mut pages = NoPages;
        let mut t = Tree::init(&mut fam, &mut pages, 4, 0, 1);
        t.nodes.push(Node {
            parent: Some(0),
            end: 8,
            tokens: vec![1, 2, 3, 4, 5, 6, 7, 8],
            pages: vec![10, 11],
            ..Node::default()
        });
        t.nodes[0].kids.push(1);
        let k = Key { tokens: &[1, 2, 3, 4, 5, 6, 7, 8, 9], images: &[], ns: Ns::default() };
        assert_eq!(t.have(&k), 2);
        let mut path = [0u32; 2];
        let mut last: Option<u32> = None;
        t.held_prefix(&k, 2, Some(&mut path), &mut last);
        assert_eq!(path, [10, 11]);
        assert_eq!(last, Some(1));
        // a key parting after one page holds one
        let k2 = Key { tokens: &[1, 2, 3, 4, 9, 9, 9, 9], images: &[], ns: Ns::default() };
        let mut last: Option<u32> = None;
        assert_eq!(t.held_prefix(&k2, 2, None, &mut last), 1);
        // another Ns never matches
        let k3 = Key { ns: Ns { salt: Some(1), ..Ns::default() }, ..k };
        let last: Option<u32> = None;
        assert_eq!(t.have(&k3), 0);
        assert_eq!(last, None);
    }

    /// The port adds this walk for `take`: only the path's non-root pages are
    /// retained into the caller's list, in root-to-leaf order, and the nodes
    /// are touched.
    #[test]
    fn take_retains_the_paths_pages_from_the_root_down() {
        use std::cell::Cell;
        use std::rc::Rc;
        struct NoFamily;
        impl crate::prompt_cache::Snapshots for NoFamily {
            fn bytes(&self, _at: u32) -> u64 { unreachable!() }
            fn save(&mut self, _owner: *mut core::ffi::c_void, _at: u32) -> Result<crate::prompt_cache::Saved, crate::prompt_cache::StoreError> { unreachable!() }
            fn restore(&mut self, _owner: *mut core::ffi::c_void, _saved: &crate::prompt_cache::Saved) -> Result<(), crate::prompt_cache::StoreError> { unreachable!() }
            fn drop_saved(&mut self, _saved: crate::prompt_cache::Saved) { unreachable!() }
            fn saved_ptr(_saved: &crate::prompt_cache::Saved) -> *mut core::ffi::c_void { unreachable!() }
        }
        #[derive(Clone, Default)]
        struct CountingPages {
            retained: Rc<Cell<u32>>,
        }
        impl crate::prompt_cache::Pages for CountingPages {
            fn bytes(&self) -> u64 { 0 }
            fn retain(&mut self, _id: u32) { self.retained.set(self.retained.get() + 1); }
            fn release(&mut self, _id: u32) {}
            fn holders(&self, _id: u32) -> u32 { 0 }
            fn available(&self) -> usize { 0 }
        }
        let mut fam = NoFamily;
        let mut pages = CountingPages::default();
        let count = Rc::clone(&pages.retained);
        let mut t = Tree::init(&mut fam, &mut pages, 4, 0, 1);
        t.nodes[0].pages = vec![1, 2, 3, 4];
        t.nodes.push(Node { parent: Some(0), end: 4, pages: vec![5, 6], ..Node::default() });
        t.nodes[0].kids.push(1);
        let mut adopt = Vec::new();
        t.take(1, &mut adopt);
        assert_eq!(adopt, [5, 6]); // the path's non-root pages only
        assert_eq!(count.get(), 2);
        assert_eq!(t.nodes[1].used, 1);
        // the root itself is excluded, and its pages are still retained
        adopt.clear();
        t.take(0, &mut adopt);
        assert!(adopt.is_empty());
    }

    /// The port adds this walk for insert/split: a whole insert owns its pages
    /// (shared into the holds), and a second key parting after one page splits
    /// the child so the head keeps that page.
    #[test]
    fn insert_owns_its_pages_and_a_parting_key_splits() {
        struct NoFamily;
        impl crate::prompt_cache::Snapshots for NoFamily {
            fn bytes(&self, _at: u32) -> u64 { unreachable!() }
            fn save(&mut self, _owner: *mut core::ffi::c_void, _at: u32) -> Result<crate::prompt_cache::Saved, crate::prompt_cache::StoreError> { unreachable!() }
            fn restore(&mut self, _owner: *mut core::ffi::c_void, _saved: &crate::prompt_cache::Saved) -> Result<(), crate::prompt_cache::StoreError> { unreachable!() }
            fn drop_saved(&mut self, _saved: crate::prompt_cache::Saved) { unreachable!() }
            fn saved_ptr(_saved: &crate::prompt_cache::Saved) -> *mut core::ffi::c_void { unreachable!() }
        }
        #[derive(Clone, Default)]
        struct CountingPages {
            retained: std::rc::Rc<std::cell::Cell<u32>>,
        }
        impl crate::prompt_cache::Pages for CountingPages {
            fn bytes(&self) -> u64 { 0 }
            fn retain(&mut self, _id: u32) { self.retained.set(self.retained.get() + 1); }
            fn release(&mut self, _id: u32) {}
            fn holders(&self, _id: u32) -> u32 { 0 }
            fn available(&self) -> usize { 0 }
        }
        let mut fam = NoFamily;
        let mut pages = CountingPages::default();
        let count = std::rc::Rc::clone(&pages.retained);
        let mut t = Tree::init(&mut fam, &mut pages, 4, 0, 1);
        let k = Key { tokens: &[1, 2, 3, 4, 5, 6, 7, 8], images: &[], ns: Ns::default() };
        let mut path = [0u32; 2];
        let leaf = t.insert(&k, &[10, 11], &mut path);
        assert_eq!(leaf, 1);
        assert_eq!(path, [10, 11]);
        assert_eq!(count.get(), 2); // one hold a page
        assert_eq!(t.npages(leaf), 2);
        // a key sharing page 0 then parting: split after one page
        let k2 = Key { tokens: &[1, 2, 3, 4, 9, 9, 9, 9], images: &[], ns: Ns::default() };
        let mut path2 = [0u32; 2];
        let got = t.insert(&k2, &[10, 12], &mut path2);
        assert_eq!(path2, [10, 12]); // the head keeps page 0, then a new leaf
        assert_eq!(t.nodes[leaf as usize].parent, Some(2));
        assert_eq!(t.nodes[leaf as usize].pages, [11]); // the tail keeps page 1
        assert_eq!(t.nodes[2].end, 4);
        assert_eq!(t.nodes[2].kids, [leaf, 3]);
        assert_eq!(t.nodes[3].pages, [12]);
        assert_eq!(got, 3);
        assert_eq!(count.get(), 3);
    }

    /// The port adds this walk for `holds`: a node's pages are retained into
    /// the caller's list and the node is touched, its own table unchanged.
    #[test]
    fn holds_retains_a_nodes_pages_and_keeps_them() {
        use std::cell::Cell;
        use std::rc::Rc;
        struct NoFamily;
        impl crate::prompt_cache::Snapshots for NoFamily {
            fn bytes(&self, _at: u32) -> u64 { unreachable!() }
            fn save(&mut self, _owner: *mut core::ffi::c_void, _at: u32) -> Result<crate::prompt_cache::Saved, crate::prompt_cache::StoreError> { unreachable!() }
            fn restore(&mut self, _owner: *mut core::ffi::c_void, _saved: &crate::prompt_cache::Saved) -> Result<(), crate::prompt_cache::StoreError> { unreachable!() }
            fn drop_saved(&mut self, _saved: crate::prompt_cache::Saved) { unreachable!() }
            fn saved_ptr(_saved: &crate::prompt_cache::Saved) -> *mut core::ffi::c_void { unreachable!() }
        }
        #[derive(Clone, Default)]
        struct CountingPages { retained: Rc<Cell<u32>> }
        impl crate::prompt_cache::Pages for CountingPages {
            fn bytes(&self) -> u64 { 0 }
            fn retain(&mut self, _id: u32) { self.retained.set(self.retained.get() + 1); }
            fn release(&mut self, _id: u32) {}
            fn holders(&self, _id: u32) -> u32 { 0 }
            fn available(&self) -> usize { 0 }
        }
        let mut fam = NoFamily;
        let mut pages = CountingPages::default();
        let count = Rc::clone(&pages.retained);
        let mut t = Tree::init(&mut fam, &mut pages, 4, 0, 1);
        t.nodes[0].pages = vec![1, 2];
        let mut adopt = Vec::new();
        t.holds(0, &mut adopt);
        assert_eq!(adopt, [1, 2]);
        assert_eq!(count.get(), 2);
        assert_eq!(t.nodes[0].pages, [1, 2]); // the table is unchanged
        assert_eq!(t.nodes[0].used, 1);
    }

}
