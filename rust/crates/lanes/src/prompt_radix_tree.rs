//! The paged prompt cache's tree: nodes are runs of whole pages keyed by
//! tokens, each may end in a family snapshot.
//!
//! Port of `zig/src/core/prompt_radix_tree.zig` (517 lines) and
//! `prompt_radix_tail.zig`: the key layer, the tail and the node/entry
//! records over the arena (ADR-072), its walks, and the arena's removals and
//! eviction; the `Radix` seam the session store drives it through is here
//! too (ADR-074, ADR-075).

use crate::cache_images::Identity;
use crate::prompt_cache::{Counts, Pages, Snapshots};
use crate::prompt_radix_parts::Holds;
use crate::prompt_radix_why::{Found, Gone, Hit};
use crate::why::Reason;
use tensorfold_core::prompt_radix::{Handed, KeepState, PageHit, Query, Radix, RadixCounts, RadixError, Retained, State};
use tensorfold_core::prompt_rules::Rules;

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
pub struct Entry {
    /// The family's legacy snapshot; None when it declares none (its state is
    /// in `parts`).
    pub saved: Option<crate::prompt_cache::Saved>,
    /// The checkpoint groups' pages (C3), each id named in the tree's `holds`.
    pub parts: Vec<crate::prompt_radix_parts::Part>,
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
pub struct Node {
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
    pub entry: Option<Entry>,
    /// Entries past its end inside the next page (C4), each with its tail.
    pub tails: Vec<Entry>,
    pub used: u64,
    /// A keep or a restore in progress here: no eviction or prune takes this
    /// node, its entry or its path.
    pub pins: u32,
}


/// What rows depend on beyond their key and images, and what a walk matches
/// (the words from the prompt's start, the images over them in prompt order,
/// and their Ns).
///
/// Upstream: `prompt_radix_tree.zig:19  pub const Ns` and `:22  pub const Key`
/// (in core's radix contract, since the session store names them too, ADR-074).
pub use tensorfold_core::prompt_radix::{Key, Ns};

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
pub struct Tree {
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
    pub nodes: Vec<Node>,
    pub free_nodes: Vec<u32>,
}

impl Tree {
    /// A tree with its root and nothing else, over `family` and `pages`.
    ///
    /// Upstream: `prompt_radix_tree.zig:135  pub fn init`.
    pub fn init(page: usize, ahead: usize, per: usize) -> Tree {
        let nodes = vec![Node::default()]; // the root
        Tree {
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
    pub fn insert(
        &mut self,
        k: &Key<'_>,
        mine: &[u32],
        path: &mut [u32],
        pages: &mut dyn Pages,
    ) -> u32 {
        let np = mine.len() / self.per;
        let mut node = self.root;
        let mut pi: usize = 0;
        while pi < np {
            let Some(c) = self.child(node, k, pi * self.page) else {
                let own_tokens = k.tokens[pi * self.page..].to_vec();
                let own_pages = mine[pi * self.per..].to_vec();
                let own_images = overlapping(k.images, pi * self.page, k.tokens.len()).to_vec();
                let end = (np * self.page) as u32;
                // before the leaf is linked: what follows cannot fail
                self.holds
                    .reserve(own_pages.len())
                    .expect("the holds reserve before linking");
                let leaf = self.alloc_node(Node {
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
                    self.holds.share_assume_capacity(pages, *id);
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
    fn hand(&mut self, n: u32, held: &[u32], adopt: &mut Vec<u32>, pages: &mut dyn Pages) {
        adopt.reserve(held.len());
        for id in held {
            pages.retain(*id);
            adopt.push(*id);
        }
        self.touch(n);
    }

    /// The node's pages retained once more for the caller; the node marked
    /// used.
    ///
    /// Upstream: `prompt_radix_tree.zig:292  pub fn holds`.
    pub fn holds(&mut self, n: u32, adopt: &mut Vec<u32>, pages: &mut dyn Pages) {
        let held = std::mem::take(&mut self.nodes[n as usize].pages);
        self.hand(n, &held, adopt, pages);
        self.nodes[n as usize].pages = held;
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
        let up = self.alloc_node(Node {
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
    pub fn take(&mut self, n: u32, adopt: &mut Vec<u32>, pages: &mut dyn Pages) {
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
                pages.retain(*id);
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

    /// A node index for `node`: one the arena freed, else the arena's end
    /// (ADR-072's free list).
    fn alloc_node(&mut self, node: Node) -> u32 {
        if let Some(i) = self.free_nodes.pop() {
            self.nodes[i as usize] = node;
            i
        } else {
            self.nodes.push(node);
            (self.nodes.len() - 1) as u32
        }
    }

    /// Distinct pages the tree holds: what its page limit counts.
    ///
    /// Upstream: `prompt_radix_tree.zig:176  pub fn heldPages`.
    pub fn held_pages(&self) -> usize {
        self.holds.count()
    }

    /// Every state and page the tree holds dropped, as on a new tree (between
    /// passes: nothing pinned).
    ///
    /// Upstream: `prompt_radix_tree.zig:146  pub fn deinit` and `:152  pub fn clear`.
    pub fn deinit(&mut self, pages: &mut dyn Pages, family: &mut dyn Snapshots) {
        self.clear(pages, family);
    }

    /// Upstream: `prompt_radix_tree.zig:152  pub fn clear`.
    pub fn clear(&mut self, pages: &mut dyn Pages, family: &mut dyn Snapshots) {
        let r = self.root;
        assert_eq!(self.nodes[r as usize].pins, 0, "nothing pinned between passes");
        let before = self.removal_reason;
        self.removal_reason = Reason::Cleared;
        self.remember_clear(r);
        self.removal_reason = before;
        let kids = std::mem::take(&mut self.nodes[r as usize].kids);
        for k in kids {
            self.drop_node(k, pages, family);
        }
        if let Some(e) = self.nodes[r as usize].entry.take() {
            self.drop_entry(e, pages, family);
        }
        let tails = std::mem::take(&mut self.nodes[r as usize].tails);
        for e in tails {
            self.drop_entry(e, pages, family);
        }
        self.counts.evicted += self.snaps as u64;
        self.snaps = 0;
    }

    /// Each state a clear drops recorded before it goes.
    ///
    /// Upstream: `prompt_radix_tree.zig:168  fn rememberClear`.
    fn remember_clear(&mut self, n: u32) {
        if self.nodes[n as usize].entry.is_some() {
            self.removed(&Found { node: n, tail: None }, Reason::Cleared);
        }
        for i in 0..self.nodes[n as usize].tails.len() {
            self.removed(&Found { node: n, tail: Some(i) }, Reason::Cleared);
        }
        if self.nodes[n as usize].parent.is_some() {
            self.pruned(n);
        }
        let kids = self.nodes[n as usize].kids.clone();
        for kid in kids {
            self.remember_clear(kid);
        }
    }

    /// Frees `n` and everything below it.
    ///
    /// Upstream: `prompt_radix_tree.zig:180  fn drop`.
    fn drop_node(&mut self, n: u32, pages: &mut dyn Pages, family: &mut dyn Snapshots) {
        let kids = std::mem::take(&mut self.nodes[n as usize].kids);
        for k in kids {
            self.drop_node(k, pages, family);
        }
        if let Some(e) = self.nodes[n as usize].entry.take() {
            self.drop_entry(e, pages, family);
        }
        let tails = std::mem::take(&mut self.nodes[n as usize].tails);
        for e in tails {
            self.drop_entry(e, pages, family);
        }
        let ids = std::mem::take(&mut self.nodes[n as usize].pages);
        for id in ids {
            self.holds.drop(pages, id);
        }
        self.nodes[n as usize] = Node::default();
        self.free_nodes.push(n);
    }

    /// Whether `k` repeats every word `n` holds, under its Ns and with its
    /// images (its parent's not checked).
    ///
    /// Upstream: `prompt_radix_tree.zig:199  pub fn repeats`.
    pub fn repeats(&self, n: u32, k: &Key<'_>) -> bool {
        let node = &self.nodes[n as usize];
        let start = match node.parent {
            Some(p) => self.nodes[p as usize].end as usize,
            None => 0,
        };
        if node.ns != k.ns || k.tokens.len() < start + node.tokens.len() {
            return false;
        }
        if node.tokens[..] != k.tokens[start..start + node.tokens.len()] {
            return false;
        }
        same_images(&node.images, k.images, start, start + node.tokens.len())
    }

    /// The deepest node with a state at a resume point (`ok(end)`) that `k`
    /// repeats up to `limit_at`.
    ///
    /// Upstream: `prompt_radix_tree.zig:229  pub fn deepest`.
    pub fn deepest(&self, k: &Key<'_>, limit_at: usize, ok: &dyn Fn(u32) -> bool) -> Option<u32> {
        let mut node = self.root;
        let mut at = 0usize;
        let mut best: Option<u32> = None;
        while at + self.page <= limit_at {
            let Some(c) = self.child(node, k, at) else { break };
            let p = self.common(c, k, at, (limit_at - at) / self.page);
            if p < self.npages(c) {
                break;
            }
            at += p * self.page;
            node = c;
            if self.nodes[c as usize].entry.is_some() && ok(self.nodes[c as usize].end) {
                best = Some(c);
            }
        }
        best
    }

    /// The deepest tail `k` repeats at a resume point at most `limit` rows in,
    /// on the root or a node it repeats whole.
    ///
    /// Upstream: `prompt_radix_tree.zig:245  pub fn deepestTail`.
    pub fn deepest_tail(&self, k: &Key<'_>, limit: usize, ok: &dyn Fn(u32) -> bool) -> Option<Found> {
        let mut node = self.root;
        let mut at = 0usize;
        let mut best: Option<Found> = None;
        loop {
            let end = self.nodes[node as usize].end;
            for (i, e) in self.nodes[node as usize].tails.iter().enumerate() {
                let Some(tl) = &e.tail else { continue };
                let pos = end + tl.r;
                if pos as usize > limit || !ok(pos) || !tl.matches(end as usize, k) {
                    continue;
                }
                if best.is_none_or(|b| pos > b.at(self)) {
                    best = Some(Found { node, tail: Some(i) });
                }
            }
            if at + self.page > limit {
                break;
            }
            let Some(c) = self.child(node, k, at) else { break };
            if self.common(c, k, at, (limit - at) / self.page) < self.npages(c) {
                break;
            }
            at = self.nodes[c as usize].end as usize;
            node = c;
        }
        best
    }

    /// The deepest page edge `k` repeats up to `limit_at`, inside a node too:
    /// where a page-only store resumes.
    ///
    /// Upstream: `prompt_radix_tree.zig:265  pub fn deepestPage`.
    pub fn deepest_page(&self, k: &Key<'_>, limit_at: usize, ok: &dyn Fn(u32) -> bool) -> Option<Hit> {
        let mut node = self.root;
        let mut at = 0usize;
        let mut best: Option<Hit> = None;
        while at + self.page <= limit_at {
            let Some(c) = self.child(node, k, at) else { break };
            let p = self.common(c, k, at, (limit_at - at) / self.page);
            if p == 0 {
                break;
            }
            let mut e = p; // the deepest of its matched page edges that is a resume point
            while e > 0 && !ok((at + e * self.page) as u32) {
                e -= 1;
            }
            if e > 0 {
                best = Some(Hit { node: c, pages: e });
            }
            if p < self.npages(c) {
                break;
            }
            at += p * self.page;
            node = c;
        }
        best
    }

    /// The ids of the path to `h`, each held once more for the caller; the
    /// nodes marked used.
    ///
    /// Upstream: `prompt_radix_tree.zig:284  pub fn takeTo`.
    pub fn take_to(&mut self, h: &Hit, adopt: &mut Vec<u32>, pages: &mut dyn Pages) {
        let mut path: Vec<u32> = Vec::new();
        let mut w = self.nodes[h.node as usize].parent;
        while let Some(x) = w {
            if self.nodes[x as usize].parent.is_some() {
                path.push(x);
            }
            w = self.nodes[x as usize].parent;
        }
        adopt.reserve(h.at(self) as usize / self.page * self.per);
        while let Some(x) = path.pop() {
            let held = std::mem::take(&mut self.nodes[x as usize].pages);
            self.hand(x, &held, adopt, pages);
            self.nodes[x as usize].pages = held;
        }
        let held = self.nodes[h.node as usize].pages[..h.pages * self.per].to_vec();
        self.hand(h.node, &held, adopt, pages);
    }

    /// An entry's snapshot, parts, tail and prompt go.
    ///
    /// Upstream: `prompt_radix_tree.zig:408  fn dropEntry`.
    fn drop_entry(&mut self, e: Entry, pages: &mut dyn Pages, family: &mut dyn Snapshots) {
        if let Some(saved) = e.saved {
            family.drop_saved(saved);
        }
        self.drop_parts(e.parts, pages);
        if let Some(tl) = e.tail {
            self.free_tail(tl, pages);
        }
    }

    /// Parts made by a keep go back: each id's name in `holds`, then the
    /// slices.
    ///
    /// Upstream: `prompt_radix_tree.zig:416  pub fn dropParts`.
    pub fn drop_parts(&mut self, ps: Vec<crate::prompt_radix_parts::Part>, pages: &mut dyn Pages) {
        self.drop_each(&ps, pages);
    }

    /// Each part's ids go back; the caller frees the parts themselves.
    ///
    /// Upstream: `prompt_radix_tree.zig:422  pub fn dropEach`.
    pub fn drop_each(&mut self, ps: &[crate::prompt_radix_parts::Part], pages: &mut dyn Pages) {
        for part in ps {
            for id in &part.ids {
                self.holds.drop(pages, *id);
            }
        }
    }

    /// Frees the state at `n`, and the nodes below nothing keeps.
    ///
    /// Upstream: `prompt_radix_tree.zig:430  pub fn evict`.
    pub fn evict(&mut self, n: u32, pages: &mut dyn Pages, family: &mut dyn Snapshots) {
        if self.nodes[n as usize].entry.is_none() {
            return;
        }
        assert_eq!(self.nodes[n as usize].pins, 0, "a keep or a restore in progress");
        let reason = self.removal_reason;
        self.removed(&Found { node: n, tail: None }, reason);
        let e = self.nodes[n as usize].entry.take().expect("a state to evict");
        self.drop_entry(e, pages, family);
        self.snaps -= 1;
        self.counts.evicted += 1;
        self.prune(n, pages, family);
    }

    /// Frees the state `f` names, and the nodes below nothing keeps.
    ///
    /// Upstream: `prompt_radix_tree.zig:442  pub fn evictAt`.
    pub fn evict_at(&mut self, f: &Found, pages: &mut dyn Pages, family: &mut dyn Snapshots) {
        let Some(i) = f.tail else {
            return self.evict(f.node, pages, family);
        };
        assert_eq!(self.nodes[f.node as usize].pins, 0, "a keep or a restore in progress");
        self.drop_tail(f.node, i, pages, family);
        self.prune(f.node, pages, family);
    }

    /// `evict_at` under `reason` for its recording.
    ///
    /// Upstream: `prompt_radix_tree.zig:448  pub fn evictAtReason`.
    pub fn evict_at_reason(
        &mut self,
        f: &Found,
        reason: Reason,
        pages: &mut dyn Pages,
        family: &mut dyn Snapshots,
    ) {
        let before = self.removal_reason;
        self.removal_reason = reason;
        self.evict_at(f, pages, family);
        self.removal_reason = before;
    }

    /// Upstream: `prompt_radix_tree.zig:455  fn dropTail`.
    fn drop_tail(&mut self, n: u32, i: usize, pages: &mut dyn Pages, family: &mut dyn Snapshots) {
        let reason = self.removal_reason;
        self.removed(&Found { node: n, tail: Some(i) }, reason);
        let e = self.nodes[n as usize].tails.remove(i);
        self.drop_entry(e, pages, family);
        self.snaps -= 1;
        self.counts.evicted += 1;
    }

    /// Removes `start` and its parents while they hold no state and have
    /// nothing below them.
    ///
    /// Upstream: `prompt_radix_tree.zig:463  pub fn prune`.
    pub fn prune(&mut self, start: u32, pages: &mut dyn Pages, family: &mut dyn Snapshots) {
        let mut n = start;
        while let Some(parent) = self.nodes[n as usize].parent {
            let node = &self.nodes[n as usize];
            if !node.kids.is_empty() || node.entry.is_some() || !node.tails.is_empty() || node.pins > 0 {
                return;
            }
            let slot = self.nodes[parent as usize]
                .kids
                .iter()
                .position(|&x| x == n)
                .expect("the child is linked");
            self.pruned(n);
            self.nodes[parent as usize].kids.swap_remove(slot);
            self.drop_node(n, pages, family);
            n = parent;
        }
    }

    /// Whether nothing but the tree holds the pages of `n`.
    ///
    /// Upstream: `prompt_radix_tree.zig:476  fn idle`.
    fn idle(&self, n: u32, pages: &dyn Pages) -> bool {
        self.nodes[n as usize]
            .pages
            .iter()
            .all(|id| pages.holders(*id) == 1)
    }

    /// Whether leaf `a` is less valuable than `b`: never resumed before
    /// resumed, then the less recently used.
    ///
    /// Upstream: `prompt_radix_tree.zig:482  fn lessValuable`.
    fn less_valuable(a: &Node, b: &Node) -> bool {
        let hit_a = a.entry.as_ref().is_some_and(|e| e.hit);
        let hit_b = b.entry.as_ref().is_some_and(|e| e.hit);
        if hit_a != hit_b {
            return !hit_a;
        }
        a.used < b.used
    }

    /// Upstream: `prompt_radix_tree.zig:489  fn weakestLeaf`.
    fn weakest_leaf(&self, n: u32, best: &mut Option<u32>, pages: &dyn Pages) {
        let node = &self.nodes[n as usize];
        // the root is a leaf only for its tails
        if (node.parent.is_some() || !node.tails.is_empty())
            && node.kids.is_empty()
            && node.pins == 0
            && self.idle(n, pages)
            && (best.is_none() || Self::less_valuable(node, &self.nodes[best.unwrap() as usize]))
        {
            *best = Some(n);
        }
        for &k in &node.kids {
            self.weakest_leaf(k, best, pages);
        }
    }

    /// Evicts the least valuable leaf nobody holds; false when there is none.
    ///
    /// Upstream: `prompt_radix_tree.zig:496  pub fn evictLeaf`.
    pub fn evict_leaf(&mut self, pages: &mut dyn Pages, family: &mut dyn Snapshots) -> bool {
        let mut best: Option<u32> = None;
        self.weakest_leaf(self.root, &mut best, pages);
        let Some(n) = best else { return false };
        while !self.nodes[n as usize].tails.is_empty() {
            let i = self.nodes[n as usize].tails.len() - 1;
            self.drop_tail(n, i, pages, family);
        }
        if self.nodes[n as usize].entry.is_some() {
            self.evict(n, pages, family);
        } else {
            self.prune(n, pages, family);
        }
        true
    }

    /// Bytes the tree holds: its pages and its snapshots.
    ///
    /// Upstream: `prompt_radix_tree.zig:506  pub fn held`.
    pub fn held(&self, pages: &dyn Pages) -> u64 {
        let mut n: u64 = self.held_pages() as u64 * pages.bytes();
        sum(&self.nodes, self.root, &mut n);
        n
    }
}

/// Upstream: `prompt_radix_tree.zig:512  fn sum`.
fn sum(nodes: &[Node], n: u32, out: &mut u64) {
    let node = &nodes[n as usize];
    if let Some(e) = &node.entry {
        *out += e.bytes;
    }
    for e in &node.tails {
        *out += e.bytes;
    }
    for &k in &node.kids {
        sum(nodes, k, out);
    }
}

/// The oldest state below `n`, with its use clock: an entry or a tail.
///
/// Upstream: `prompt_radix_flush.zig:42  fn visit`.
fn oldest(t: &Tree, n: u32) -> Option<(u64, State)> {
    let node = &t.nodes[n as usize];
    let mut best: Option<(u64, State)> = None;
    if let Some(e) = &node.entry {
        best = Some((e.used, State { node: n, tail: None, at: node.end }));
    }
    for (i, e) in node.tails.iter().enumerate() {
        let at = node.end + e.tail.as_ref().map_or(0, |tl| tl.r);
        if best.is_none_or(|(used, _)| e.used < used) {
            best = Some((e.used, State { node: n, tail: Some(i), at }));
        }
    }
    for &k in &node.kids {
        if let Some((used, state)) = oldest(t, k)
            && best.is_none_or(|(b, _)| used < b)
        {
            best = Some((used, state));
        }
    }
    best
}

/// The first node below the root holding no state and having no kids.
///
/// Upstream: `prompt_radix_flush.zig:48  fn empty`.
fn empty_node(nodes: &[Node], n: u32) -> Option<u32> {
    let node = &nodes[n as usize];
    for &k in &node.kids {
        if let Some(leaf) = empty_node(nodes, k) {
            return Some(leaf);
        }
    }
    if node.parent.is_some() && node.entry.is_none() && node.tails.is_empty() && node.kids.is_empty() {
        Some(n)
    } else {
        None
    }
}

/// The tree as the session store drives it (ADR-074): the tree beside the
/// family, the part declaration and the legacy flag it takes at each walk.
pub struct RadixTree {
    pub tree: Tree,
    pub family: Box<dyn Snapshots>,
    pub decl: crate::prompt_radix_make::Decl,
    /// A legacy snapshot beside the parts (the groups' flag).
    pub legacy: bool,
    /// Checkpoints inside a page (the groups' flag).
    pub tails: bool,
    /// No checkpoint at all (the groups' flag).
    pub page_only: bool,
}

impl RadixTree {
    /// A tree over `family` and `decl`, its root and nothing else.
    pub fn new(
        family: Box<dyn Snapshots>,
        decl: crate::prompt_radix_make::Decl,
        page: usize,
        ahead: usize,
        per: usize,
        legacy: bool,
    ) -> RadixTree {
        RadixTree { tree: Tree::init(page, ahead, per), family, decl, legacy, tails: false, page_only: false }
    }

    /// A tree opened over a family's groups under `rules`, checked as upstream
    /// opens it; `can_hold` is whether the pages take a store hold.
    ///
    /// Upstream: `prompt_radix.zig:143  pub fn initGroups`.
    ///
    /// # Errors
    /// [`GroupsError`] for rules a store cannot keep, unequal prefix rows, or
    /// parts and tails without hooks or holdable pages.
    pub fn groups(
        family: Box<dyn Snapshots>,
        hooks: Option<Box<dyn crate::prompt_radix_parts::PartHooks>>,
        page: usize,
        ahead: usize,
        groups: &crate::prompt_radix_parts::Groups<'_>,
        rules: Rules,
        can_hold: bool,
    ) -> Result<RadixTree, GroupsError> {
        use crate::prompt_radix_parts::Make;
        if rules.page == 0 || (rules.planned && (rules.grid == 0 || rules.grid % rules.page != 0)) {
            return Err(GroupsError::BadPromptRadixRules);
        }
        // one key a page for all prefix groups
        for rows in groups.prefix_rows {
            if *rows != rules.page {
                return Err(GroupsError::UnequalPrefixRows);
            }
        }
        if !groups.parts.is_empty() && hooks.is_none() {
            return Err(GroupsError::PartsNeedHooks);
        }
        if !groups.parts.is_empty() && !can_hold {
            return Err(GroupsError::PartsNeedHold); // copies the store holds
        }
        for spec in groups.parts {
            if spec.make == Make::Retained && spec.rows == 0 {
                return Err(GroupsError::RetainedRows);
            }
        }
        if groups.tails && hooks.is_none() {
            return Err(GroupsError::TailsNeedHooks); // copy_rows
        }
        if groups.tails && !can_hold {
            return Err(GroupsError::TailsNeedHold);
        }
        let decl = crate::prompt_radix_make::Decl { specs: groups.parts.to_vec(), hooks };
        Ok(RadixTree {
            tree: Tree::init(page, ahead, groups.prefix_count()),
            family,
            decl,
            legacy: groups.legacy,
            tails: groups.tails,
            page_only: groups.none(),
        })
    }
}

/// Why a store cannot open over its groups.
///
/// Upstream: `prompt_radix.zig:144-151  initGroups`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupsError {
    /// No page, or a planned grid that is no multiple of the page.
    BadPromptRadixRules,
    /// A prefix group of rows other than a page.
    UnequalPrefixRows,
    /// Checkpoint groups need the family's hooks.
    PartsNeedHooks,
    /// Checkpoint groups need pages the store can hold itself.
    PartsNeedHold,
    /// A retained group of zero rows.
    RetainedRows,
    /// Tails need the family's hooks.
    TailsNeedHooks,
    /// Tails need pages the store can hold itself.
    TailsNeedHold,
}

impl std::fmt::Display for GroupsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            GroupsError::BadPromptRadixRules => "BadPromptRadixRules",
            GroupsError::UnequalPrefixRows => "UnequalPrefixRows",
            GroupsError::PartsNeedHooks => "PartsNeedHooks",
            GroupsError::PartsNeedHold => "PartsNeedHold",
            GroupsError::RetainedRows => "RetainedRows",
            GroupsError::TailsNeedHooks => "TailsNeedHooks",
            GroupsError::TailsNeedHold => "TailsNeedHold",
        })
    }
}

impl std::error::Error for GroupsError {}

/// The core page contract as the tree's page trait.
pub(crate) struct PagesAdapter<'a>(pub(crate) &'a mut dyn tensorfold_core::prompt_radix::Pages);

impl Pages for PagesAdapter<'_> {
    fn bytes(&self) -> u64 {
        self.0.bytes()
    }
    fn retain(&mut self, id: u32) {
        self.0.retain(id);
    }
    fn release(&mut self, id: u32) {
        self.0.release(id);
    }
    fn holders(&self, id: u32) -> u32 {
        self.0.holders(id)
    }
    fn available(&self) -> usize {
        self.0.available()
    }
    fn hold(&mut self, out: &mut [u32]) -> bool {
        self.0.hold(out)
    }
}

impl RadixTree {
    /// The state-making half of a keep, the node pinned by the caller.
    ///
    /// Upstream: `prompt_radix.zig:524-551` (the tail, parts, snapshot, last
    /// prompt and entry of `keepPartsInner`).
    fn keep_state_pinned(
        &mut self,
        s: &KeepState<'_>,
        pages: &mut dyn Pages,
    ) -> Result<(), RadixError> {
        let node = s.node;
        let edge = self.tree.nodes[node as usize].end as usize;
        if s.tailed {
            self.tree.nodes[node as usize].tails.reserve(1);
        }
        let tl = if s.tailed {
            let first = self.decl.specs.len() as u32;
            let hooks = self.decl.hooks.as_mut().expect("tails need hooks");
            match self
                .tree
                .make_tail(hooks.as_mut(), s.owner, first, &s.full, edge, s.r, s.partial, pages)
            {
                Ok(t) => Some(t),
                Err(e) => {
                    return Err(match e {
                        crate::prompt_radix_tail::TailError::NoCachePages => RadixError::NoCachePages,
                        crate::prompt_radix_tail::TailError::Hook(e) => RadixError::Hook(e.to_string()),
                    });
                }
            }
        } else {
            None
        };
        let made = match self.decl.make(&mut self.tree, pages, s.owner, s.at, s.retained) {
            Ok(m) => m,
            Err(e) => {
                if let Some(t) = tl {
                    self.tree.free_tail(t, pages);
                }
                return Err(match e {
                    crate::prompt_radix_make::MakeError::NoCachePages => RadixError::NoCachePages,
                    crate::prompt_radix_make::MakeError::Hook(e) => RadixError::Hook(e.to_string()),
                });
            }
        };
        let saved = if self.legacy {
            match self.family.save(s.owner, s.at) {
                Ok(sv) => Some(sv),
                Err(_) => {
                    self.tree.drop_parts(made, pages);
                    if let Some(t) = tl {
                        self.tree.free_tail(t, pages);
                    }
                    return Err(RadixError::Family);
                }
            }
        } else {
            None
        };
        let bytes = if self.legacy { self.family.bytes(s.at) } else { 0 };
        let e = Entry {
            saved,
            parts: made,
            bytes,
            born: s.born,
            used: s.used,
            last: s.last.to_vec(),
            shared: s.shared,
            hit: false,
            branched: false,
            tail: tl,
        };
        if s.tailed {
            self.tree.nodes[node as usize].tails.push(e);
        } else {
            self.tree.nodes[node as usize].entry = Some(e);
        }
        self.tree.snaps += 1;
        self.tree.counts.kept += 1;
        Ok(())
    }

    /// The entry's own parts and tail back after a hand-out read them.
    fn put_state(&mut self, state: State, parts: Vec<crate::prompt_radix_parts::Part>, tail: Option<Tail>) {
        let n = &mut self.tree.nodes[state.node as usize];
        let e = match state.tail {
            Some(i) => &mut n.tails[i],
            None => n.entry.as_mut().expect("a found state has an entry"),
        };
        e.parts = parts;
        e.tail = tail;
    }

}

impl Radix for RadixTree {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn page(&self) -> usize {
        self.tree.page
    }

    fn per(&self) -> usize {
        self.tree.per
    }

    fn root(&self) -> u32 {
        self.tree.root
    }

    fn node_end(&self, n: u32) -> u32 {
        self.tree.nodes[n as usize].end
    }

    fn held_pages(&self) -> usize {
        self.tree.held_pages()
    }

    fn snaps(&self) -> usize {
        self.tree.snaps
    }

    fn tick(&mut self) -> u64 {
        self.tree.clock += 1;
        self.tree.clock
    }

    fn note_refused(&mut self) {
        self.tree.counts.refused += 1;
    }

    fn note_kept(&mut self) {
        self.tree.counts.kept += 1;
    }

    fn note_failed(&mut self) {
        self.tree.counts.failed += 1;
    }

    fn deepest(&self, k: Key<'_>, limit_at: usize, ok: &dyn Fn(u32) -> bool) -> Option<u32> {
        self.tree.deepest(&k, limit_at, ok)
    }

    fn deepest_tail(&self, k: Key<'_>, limit: usize, ok: &dyn Fn(u32) -> bool) -> Option<State> {
        let f = self.tree.deepest_tail(&k, limit, ok)?;
        Some(State { node: f.node, tail: f.tail, at: f.at(&self.tree) })
    }

    fn deepest_page(&self, k: Key<'_>, limit_at: usize, ok: &dyn Fn(u32) -> bool) -> Option<PageHit> {
        let h = self.tree.deepest_page(&k, limit_at, ok)?;
        Some(PageHit { node: h.node, pages: h.pages, at: h.at(&self.tree) })
    }

    fn have(&self, k: Key<'_>) -> usize {
        self.tree.have(&k)
    }

    fn plan_ids(&self, at: u32, pages: &dyn tensorfold_core::prompt_radix::Pages) -> usize {
        let adapter = PagesAdapterRef(pages);
        self.decl.plan_ids(&self.tree, at, &adapter)
    }

    fn held_prefix(
        &self,
        k: Key<'_>,
        np: usize,
        path: Option<&mut [u32]>,
        last: &mut Option<u32>,
    ) -> usize {
        self.tree.held_prefix(&k, np, path, last)
    }

    fn take_state(&mut self, node: u32, r: u32, k: Key<'_>, flagged: bool) -> bool {
        let clock = self.tree.clock;
        let end = self.tree.nodes[node as usize].end as usize;
        let found = {
            let n = &mut self.tree.nodes[node as usize];
            if r == 0 {
                n.entry.as_mut()
            } else {
                n.tails.iter_mut().find(|e| {
                    e.tail.as_ref().is_some_and(|tl| tl.r == r && tl.matches(end, &k))
                })
            }
        };
        let Some(e) = found else { return false };
        e.used = clock; // the same state again: no copy
        e.shared = e.shared || flagged;
        self.tree.touch(node);
        true
    }

    fn insert(
        &mut self,
        k: Key<'_>,
        mine: &[u32],
        path: &mut [u32],
        pages: &mut dyn tensorfold_core::prompt_radix::Pages,
    ) -> u32 {
        self.tree.insert(&k, mine, path, &mut PagesAdapter(pages))
    }

    fn fits(&self, at: u32, retained: &[Retained<'_>]) -> bool {
        self.decl.fits(at, retained)
    }

    fn ids(
        &self,
        at: u32,
        retained: &[Retained<'_>],
        pages: &dyn tensorfold_core::prompt_radix::Pages,
    ) -> usize {
        let adapter = PagesAdapterRef(pages);
        self.decl.ids(&self.tree, at, retained, &adapter)
    }

    fn prefix_group(&self) -> u32 {
        self.decl.specs.len() as u32
    }

    fn keep_state(
        &mut self,
        s: KeepState<'_>,
        pages: &mut dyn tensorfold_core::prompt_radix::Pages,
    ) -> Result<(), RadixError> {
        let node = s.node;
        self.tree.nodes[node as usize].pins += 1; // the parts' holds may reclaim: not this node, nor its path
        let mut adapter = PagesAdapter(pages);
        let out = self.keep_state_pinned(&s, &mut adapter);
        self.tree.nodes[node as usize].pins -= 1;
        out
    }

    fn evict_leaf(&mut self, pages: &mut dyn tensorfold_core::prompt_radix::Pages) -> bool {
        let mut adapter = PagesAdapter(pages);
        self.tree.evict_leaf(&mut adapter, self.family.as_mut())
    }

    fn evict_victim(
        &mut self,
        k: Key<'_>,
        skip: Option<u32>,
        pages: &mut dyn tensorfold_core::prompt_radix::Pages,
    ) -> bool {
        let Some(f) = crate::prompt_radix_evict::victim(&self.tree, &k, skip) else {
            return false;
        };
        let mut adapter = PagesAdapter(pages);
        self.tree.evict_at(&f, &mut adapter, self.family.as_mut());
        true
    }

    fn record_refused(&mut self, k: Key<'_>, n: usize, at: u32) {
        self.tree.refused(&k, n, at);
    }

    fn evict_part_victim(&mut self, pages: &mut dyn tensorfold_core::prompt_radix::Pages) -> bool {
        let mut adapter = PagesAdapter(pages);
        let Some(f) = crate::prompt_radix_evict::part_victim(&self.tree, &adapter) else {
            return false;
        };
        self.tree.evict_at(&f, &mut adapter, self.family.as_mut());
        true
    }

    fn evict_at_state(&mut self, state: State, pages: &mut dyn tensorfold_core::prompt_radix::Pages) {
        let f = Found { node: state.node, tail: state.tail };
        self.tree.evict_at(&f, &mut PagesAdapter(pages), self.family.as_mut());
    }

    fn clear(&mut self, pages: &mut dyn tensorfold_core::prompt_radix::Pages) {
        self.tree.clear(&mut PagesAdapter(pages), self.family.as_mut());
    }

    fn held_bytes(&self, pages: &dyn tensorfold_core::prompt_radix::Pages) -> u64 {
        self.tree.held(&PagesAdapterRef(pages))
    }

    fn oldest_state(&self) -> Option<State> {
        oldest(&self.tree, self.tree.root).map(|(_, state)| state)
    }

    fn counts(&self) -> RadixCounts {
        let c = self.tree.counts;
        RadixCounts {
            hits: c.hits,
            misses: c.misses,
            kept: c.kept,
            evicted: c.evicted,
            refused: c.refused,
            failed: c.failed,
        }
    }

    fn prune_empty(&mut self, pages: &mut dyn tensorfold_core::prompt_radix::Pages) {
        let mut adapter = PagesAdapter(pages);
        while let Some(n) = empty_node(&self.tree.nodes, self.tree.root) {
            self.tree.prune(n, &mut adapter, self.family.as_mut());
        }
    }

    fn diagnose(&self, q: &Query<'_>, from: u32, rules: Rules, tails: bool, on: bool) -> crate::why::Why {
        crate::prompt_radix_why::diagnose(&self.tree, q, from, rules, tails, on)
    }

    fn entry_last(&self, state: State) -> &[u32] {
        let n = &self.tree.nodes[state.node as usize];
        let e = match state.tail {
            Some(i) => &n.tails[i],
            None => n.entry.as_ref().expect("a found state has an entry"),
        };
        &e.last
    }

    fn pin(&mut self, node: u32) {
        self.tree.nodes[node as usize].pins += 1;
    }

    fn unpin(&mut self, node: u32) {
        self.tree.nodes[node as usize].pins -= 1;
    }

    fn take_to(
        &mut self,
        h: PageHit,
        adopt: &mut Vec<u32>,
        pages: &mut dyn tensorfold_core::prompt_radix::Pages,
    ) {
        let hit = Hit { node: h.node, pages: h.pages };
        self.tree.take_to(&hit, adopt, &mut PagesAdapter(pages));
    }

    fn restore(&mut self, state: State, owner: *mut core::ffi::c_void) -> Result<(), RadixError> {
        let node = state.node;
        self.tree.nodes[node as usize].pins += 1; // reclaim cannot evict its own source
        let saved_ok = {
            let n = &self.tree.nodes[node as usize];
            let e = match state.tail {
                Some(i) => &n.tails[i],
                None => n.entry.as_ref().expect("a found state has an entry"),
            };
            match &e.saved {
                Some(saved) => self.family.restore(owner, saved).is_ok(),
                None => true,
            }
        };
        let parts = {
            let n = &self.tree.nodes[node as usize];
            let e = match state.tail {
                Some(i) => &n.tails[i],
                None => n.entry.as_ref().expect("a found state has an entry"),
            };
            if saved_ok {
                self.decl.restore(owner, &e.parts)
            } else {
                Ok(())
            }
        };
        self.tree.nodes[node as usize].pins -= 1;
        if !saved_ok {
            return Err(RadixError::Family);
        }
        parts.map_err(|e| RadixError::Hook(e.to_string()))
    }

    fn hand(
        &mut self,
        state: State,
        adopt: &mut Vec<u32>,
        pages: &mut dyn tensorfold_core::prompt_radix::Pages,
    ) -> Result<Handed, RadixError> {
        let mut adapter = PagesAdapter(pages);
        let pages = &mut adapter;
        let had = adopt.len();
        self.tree.take(state.node, adopt, pages);
        let mut out = Handed { from: state.at, ..Handed::default() };
        let (parts, tail, tail_ids) = {
            let n = &mut self.tree.nodes[state.node as usize];
            let e = match state.tail {
                Some(i) => &mut n.tails[i],
                None => n.entry.as_mut().expect("a found state has an entry"),
            };
            let tail_ids = e.tail.as_ref().map_or(0, |t| t.ids.len());
            (std::mem::take(&mut e.parts), e.tail.take(), tail_ids)
        };
        if parts.is_empty() && tail.is_none() {
            return Ok(out);
        }
        let handed = self.decl.hand_out(state.at, &parts, tail_ids, pages);
        match handed {
            Ok((hparts, mut copies)) => {
                if let Some(tl) = &tail {
                    let first = self.decl.specs.len() as u32;
                    let index = self.tree.nodes[state.node as usize].end / self.tree.page as u32;
                    let start = copies.len() - tail_ids;
                    self.tree.hand_out_tail(tl, first, index, &mut copies[start..], pages);
                }
                self.put_state(state, parts, tail);
                out.parts = hparts;
                out.copies = copies;
                Ok(out)
            }
            Err(e) => {
                self.put_state(state, parts, tail);
                for id in &adopt[had..] {
                    pages.release(*id);
                }
                adopt.truncate(had);
                Err(match e {
                    crate::prompt_radix_make::MakeError::NoCachePages => RadixError::NoCachePages,
                    crate::prompt_radix_make::MakeError::Hook(e) => RadixError::Hook(e.to_string()),
                })
            }
        }
    }

    fn resume(
        &mut self,
        state: State,
        prompt: &[u32],
        ok: bool,
        pages: &mut dyn tensorfold_core::prompt_radix::Pages,
    ) {
        let node = state.node;
        if !ok {
            self.tree.counts.failed += 1;
            let f = Found { node, tail: state.tail };
            let mut adapter = PagesAdapter(pages);
            self.tree
                .evict_at_reason(&f, Reason::Expired, &mut adapter, self.family.as_mut());
            return;
        }
        self.tree.clock += 1;
        let clock = self.tree.clock;
        let f = Found { node, tail: state.tail };
        let born = {
            let n = &self.tree.nodes[node as usize];
            let e = match state.tail {
                Some(i) => &n.tails[i],
                None => n.entry.as_ref().expect("a found state has an entry"),
            };
            e.born
        };
        let superseded = crate::prompt_radix_evict::superseded_at(&self.tree, &f, born);
        {
            let n = &mut self.tree.nodes[node as usize];
            let e = match state.tail {
                Some(i) => &mut n.tails[i],
                None => n.entry.as_mut().expect("a found state has an entry"),
            };
            e.used = clock; // it is now the prompt's
            e.hit = true;
            e.branched = e.branched || superseded;
            e.last = prompt.to_vec();
        }
        self.tree.counts.hits += 1;
    }

    fn note_miss(&mut self) {
        self.tree.counts.misses += 1;
    }

    fn note_hit(&mut self) {
        self.tree.counts.hits += 1;
    }

    fn finish_copies(
        &mut self,
        owner: *mut core::ffi::c_void,
        copies: &[tensorfold_core::prompt_radix::Copy],
        pages: &mut dyn tensorfold_core::prompt_radix::Pages,
    ) {
        if copies.is_empty() {
            return;
        }
        let h = self.decl.hooks.as_mut().expect("copies need hooks");
        h.fence(owner); // the stream's copies out of the sources complete first
        for c in copies {
            pages.release(c.src);
        }
    }

    fn deinit(&mut self, pages: &mut dyn tensorfold_core::prompt_radix::Pages) {
        let mut adapter = PagesAdapter(pages);
        self.tree.deinit(&mut adapter, self.family.as_mut());
    }
}

/// The read-only core page contract as the tree's page trait.
struct PagesAdapterRef<'a>(&'a dyn tensorfold_core::prompt_radix::Pages);

impl Pages for PagesAdapterRef<'_> {
    fn bytes(&self) -> u64 {
        self.0.bytes()
    }
    fn retain(&mut self, _id: u32) {}
    fn release(&mut self, _id: u32) {}
    fn holders(&self, id: u32) -> u32 {
        self.0.holders(id)
    }
    fn available(&self) -> usize {
        self.0.available()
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
        let mut t = Tree::init(256, 1, 2);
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
        let mut t = Tree::init(4, 0, 1);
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
        let mut pages = CountingPages::default();
        let count = Rc::clone(&pages.retained);
        let mut t = Tree::init(4, 0, 1);
        t.nodes[0].pages = vec![1, 2, 3, 4];
        t.nodes.push(Node { parent: Some(0), end: 4, pages: vec![5, 6], ..Node::default() });
        t.nodes[0].kids.push(1);
        let mut adopt = Vec::new();
        t.take(1, &mut adopt, &mut pages);
        assert_eq!(adopt, [5, 6]); // the path's non-root pages only
        assert_eq!(count.get(), 2);
        assert_eq!(t.nodes[1].used, 1);
        // the root itself is excluded, and its pages are still retained
        adopt.clear();
        t.take(0, &mut adopt, &mut pages);
        assert!(adopt.is_empty());
    }

    /// The port adds this walk for insert/split: a whole insert owns its pages
    /// (shared into the holds), and a second key parting after one page splits
    /// the child so the head keeps that page.
    #[test]
    fn insert_owns_its_pages_and_a_parting_key_splits() {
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
        let mut pages = CountingPages::default();
        let count = std::rc::Rc::clone(&pages.retained);
        let mut t = Tree::init(4, 0, 1);
        let k = Key { tokens: &[1, 2, 3, 4, 5, 6, 7, 8], images: &[], ns: Ns::default() };
        let mut path = [0u32; 2];
        let leaf = t.insert(&k, &[10, 11], &mut path, &mut pages);
        assert_eq!(leaf, 1);
        assert_eq!(path, [10, 11]);
        assert_eq!(count.get(), 2); // one hold a page
        assert_eq!(t.npages(leaf), 2);
        // a key sharing page 0 then parting: split after one page
        let k2 = Key { tokens: &[1, 2, 3, 4, 9, 9, 9, 9], images: &[], ns: Ns::default() };
        let mut path2 = [0u32; 2];
        let got = t.insert(&k2, &[10, 12], &mut path2, &mut pages);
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
        #[derive(Clone, Default)]
        struct CountingPages { retained: Rc<Cell<u32>> }
        impl crate::prompt_cache::Pages for CountingPages {
            fn bytes(&self) -> u64 { 0 }
            fn retain(&mut self, _id: u32) { self.retained.set(self.retained.get() + 1); }
            fn release(&mut self, _id: u32) {}
            fn holders(&self, _id: u32) -> u32 { 0 }
            fn available(&self) -> usize { 0 }
        }
        let mut pages = CountingPages::default();
        let count = Rc::clone(&pages.retained);
        let mut t = Tree::init(4, 0, 1);
        t.nodes[0].pages = vec![1, 2];
        let mut adopt = Vec::new();
        t.holds(0, &mut adopt, &mut pages);
        assert_eq!(adopt, [1, 2]);
        assert_eq!(count.get(), 2);
        assert_eq!(t.nodes[0].pages, [1, 2]); // the table is unchanged
        assert_eq!(t.nodes[0].used, 1);
    }

    /// Pages with holder counts and a free list, as a pool's are.
    #[derive(Default)]
    struct Pool {
        refs: Vec<u32>,
        free: Vec<u32>,
    }

    impl Pool {
        fn new(n: usize) -> Pool {
            Pool { refs: vec![0; n], free: (0..n as u32).rev().collect() }
        }
        fn take(&mut self) -> u32 {
            let id = self.free.pop().unwrap();
            self.refs[id as usize] += 1;
            id
        }
    }

    impl tensorfold_core::prompt_radix::Pages for Pool {
        fn bytes(&self) -> u64 {
            10
        }
        fn retain(&mut self, id: u32) {
            self.refs[id as usize] += 1;
        }
        fn release(&mut self, id: u32) {
            self.refs[id as usize] -= 1;
        }
        fn holders(&self, id: u32) -> u32 {
            self.refs[id as usize]
        }
        fn available(&self) -> usize {
            self.free.len()
        }
        fn hold(&mut self, out: &mut [u32]) -> bool {
            if self.free.len() < out.len() {
                return false;
            }
            for o in out {
                *o = self.free.pop().unwrap();
                self.refs[*o as usize] = 1;
            }
            true
        }
    }

    impl crate::prompt_cache::Pages for Pool {
        fn bytes(&self) -> u64 {
            10
        }
        fn retain(&mut self, id: u32) {
            self.refs[id as usize] += 1;
        }
        fn release(&mut self, id: u32) {
            self.refs[id as usize] -= 1;
        }
        fn holders(&self, id: u32) -> u32 {
            self.refs[id as usize]
        }
        fn available(&self) -> usize {
            self.free.len()
        }
        fn hold(&mut self, out: &mut [u32]) -> bool {
            if self.free.len() < out.len() {
                return false;
            }
            for o in out {
                *o = self.free.pop().unwrap();
                self.refs[*o as usize] = 1;
            }
            true
        }
    }

    /// A family counting its live states.
    #[derive(Default)]
    struct Fam {
        live: u32,
    }

    impl crate::prompt_cache::Snapshots for Fam {
        fn bytes(&self, _at: u32) -> u64 {
            1
        }
        fn save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _at: u32,
        ) -> Result<crate::prompt_cache::Saved, crate::prompt_cache::StoreError> {
            self.live += 1;
            Ok(Box::new(0u8))
        }
        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &crate::prompt_cache::Saved,
        ) -> Result<(), crate::prompt_cache::StoreError> {
            Ok(())
        }
        fn drop_saved(&mut self, _saved: crate::prompt_cache::Saved) {
            self.live -= 1;
        }
        fn saved_ptr(
            _saved: &crate::prompt_cache::Saved,
        ) -> *mut core::ffi::c_void
        where
            Self: Sized,
        {
            std::ptr::null_mut()
        }
    }

    /// The tree's deepest entry, tail and page edge, each at a point its
    /// predicate accepts.
    #[test]
    fn the_deepest_walks_stop_at_their_predicates() {
        let mut t = Tree::init(4, 0, 1);
        let mut pages = Pool::new(16);
        let tokens: Vec<u32> = (0..24).collect();
        let k = Key { tokens: &tokens, images: &[], ns: Ns::default() };
        let mine = [pages.take(), pages.take(), pages.take()];
        let mut path = [0u32; 3];
        let leaf = t.insert(&k, &mine, &mut path, &mut pages);
        t.nodes[leaf as usize].entry = Some(Entry::default());
        // the state ends at 12: a multiple of 4 resumes, of 8 does not
        assert_eq!(t.deepest(&k, 20, &|at| at % 4 == 0), Some(leaf));
        assert_eq!(t.deepest(&k, 20, &|at| at % 8 == 0), None);
        // a page edge inside the node
        let hit = t.deepest_page(&k, 12, &|at| at % 8 == 0).unwrap();
        assert_eq!((hit.node, hit.pages), (leaf, 2));
        assert_eq!(hit.at(&t), 8);
        assert!(t.deepest_page(&k, 4, &|at| at % 8 == 0).is_none());
        // a tail two rows past the root's edge
        t.nodes[0].tails.push(Entry {
            tail: Some(Tail { r: 2, key: vec![0, 1], images: Vec::new(), ns: Ns::default(), ids: Vec::new() }),
            ..Entry::default()
        });
        let f = t.deepest_tail(&k, 5, &|at| at % 2 == 0).unwrap();
        assert_eq!(f.at(&t), 2);
        assert!(t.deepest_tail(&k, 5, &|at| at % 3 == 0).is_none());
    }

    /// A leaf's state evicted and the node below nothing pruned back into the
    /// arena's free list.
    #[test]
    fn evicting_a_leaf_frees_its_pages_state_and_node() {
        let mut t = Tree::init(4, 0, 1);
        let mut pages = Pool::new(16);
        let mut fam = Fam::default();
        let tokens: Vec<u32> = (0..8).collect();
        let k = Key { tokens: &tokens, images: &[], ns: Ns::default() };
        let mine = [pages.take(), pages.take()];
        let mut path = [0u32; 2];
        let leaf = t.insert(&k, &mine, &mut path, &mut pages);
        // the stream lets its own holds go: the tree's remain
        for id in mine {
            pages.refs[id as usize] -= 1;
        }
        t.nodes[leaf as usize].entry = Some(Entry {
            saved: Some(fam.save(std::ptr::null_mut(), 8).unwrap()),
            ..Entry::default()
        });
        t.snaps = 1;
        assert_eq!((t.snaps, t.held_pages(), fam.live), (1, 2, 1));
        assert!(t.evict_leaf(&mut pages, &mut fam));
        assert_eq!((t.snaps, t.held_pages(), fam.live), (0, 0, 0));
        assert!(t.nodes[0].kids.is_empty());
        assert_eq!(t.free_nodes, [leaf]);
        // nothing left to evict
        assert!(!t.evict_leaf(&mut pages, &mut fam));
        for id in mine {
            assert_eq!(pages.refs[id as usize], 0); // the tree's hold given back
        }
    }

    /// A hooks implementation that copies nothing.
    struct NoHooks;

    impl crate::prompt_radix_parts::PartHooks for NoHooks {
        fn bytes(&self, _group: u32, _at: u32) -> u64 {
            0
        }
        fn copy(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _group: u32,
            _at: u32,
            _dst: crate::prompt_radix_parts::Part,
        ) -> Result<(), crate::Error> {
            Ok(())
        }
        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _group: u32,
            _src: crate::prompt_radix_parts::Part,
        ) -> Result<(), crate::Error> {
            Ok(())
        }
        fn copy_rows(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _group: u32,
            _src: u32,
            _dst: u32,
            _rows: u32,
        ) -> Result<(), crate::Error> {
            Ok(())
        }
        fn fence(&mut self, _owner: *mut core::ffi::c_void) {}
    }

    /// The store opens only groups its rules can keep.
    #[test]
    fn opening_groups_checks_the_rules_parts_and_tails() {
        use crate::prompt_radix_parts::{Groups, Kind, Make, PartHooks, PartSpec};
        let rules = Rules { page: 4, ..Rules::default() };
        let plain = Groups::default();
        let open = |g: &Groups<'_>, hooks: Option<Box<dyn PartHooks>>, hold: bool, r: Rules| {
            RadixTree::groups(Box::new(Fam::default()), hooks, 4, 0, g, r, hold)
                .map(|t| (t.tree.per, t.page_only, t.tails))
        };
        assert_eq!(open(&plain, None, true, rules), Ok((1, false, false)));
        assert_eq!(open(&plain, None, true, Rules { page: 0, ..rules }).unwrap_err(), GroupsError::BadPromptRadixRules);
        assert_eq!(
            open(&plain, None, true, Rules { planned: true, grid: 0, ..rules }).unwrap_err(),
            GroupsError::BadPromptRadixRules
        );
        assert_eq!(
            open(&plain, None, true, Rules { planned: true, grid: 6, ..rules }).unwrap_err(),
            GroupsError::BadPromptRadixRules
        );
        assert!(open(&plain, None, true, Rules { planned: true, grid: 8, ..rules }).is_ok());
        // a prefix group of another width
        let rows = Groups { prefix_rows: &[4, 8], ..Groups::default() };
        assert_eq!(open(&rows, None, true, rules).unwrap_err(), GroupsError::UnequalPrefixRows);
        // parts need hooks and holdable pages
        let parts = [PartSpec { kind: Kind::State, make: Make::Copied, rows: 0 }];
        let with_parts = Groups { parts: &parts, legacy: false, ..Groups::default() };
        assert_eq!(open(&with_parts, None, true, rules).unwrap_err(), GroupsError::PartsNeedHooks);
        assert_eq!(
            open(&with_parts, Some(Box::new(NoHooks)), false, rules).unwrap_err(),
            GroupsError::PartsNeedHold
        );
        // a retained group of no rows
        let retained = [PartSpec { kind: Kind::Full, make: Make::Retained, rows: 0 }];
        let bad = Groups { parts: &retained, legacy: false, ..Groups::default() };
        assert_eq!(
            open(&bad, Some(Box::new(NoHooks)), true, rules).unwrap_err(),
            GroupsError::RetainedRows
        );
        // tails need hooks and holdable pages
        let tails = Groups { tails: true, ..Groups::default() };
        assert_eq!(open(&tails, None, true, rules).unwrap_err(), GroupsError::TailsNeedHooks);
        assert_eq!(
            open(&tails, Some(Box::new(NoHooks)), false, rules).unwrap_err(),
            GroupsError::TailsNeedHold
        );
        assert_eq!(open(&tails, Some(Box::new(NoHooks)), true, rules), Ok((1, false, true)));
        // no checkpoint at all: page-only, two prefix groups
        let page_only = Groups { prefix_rows: &[4, 4], legacy: false, ..Groups::default() };
        assert_eq!(open(&page_only, None, true, rules), Ok((2, true, false)));
    }

    /// A finished copy gives its source's hold back after the fence.
    #[test]
    fn finishing_a_copy_gives_its_sources_hold_back() {
        struct Hooks;
        impl crate::prompt_radix_parts::PartHooks for Hooks {
            fn bytes(&self, _group: u32, _at: u32) -> u64 {
                0
            }
            fn copy(
                &mut self,
                _owner: *mut core::ffi::c_void,
                _group: u32,
                _at: u32,
                _dst: crate::prompt_radix_parts::Part,
            ) -> Result<(), crate::Error> {
                Ok(())
            }
            fn restore(
                &mut self,
                _owner: *mut core::ffi::c_void,
                _group: u32,
                _src: crate::prompt_radix_parts::Part,
            ) -> Result<(), crate::Error> {
                Ok(())
            }
            fn copy_rows(
                &mut self,
                _owner: *mut core::ffi::c_void,
                _group: u32,
                _src: u32,
                _dst: u32,
                _rows: u32,
            ) -> Result<(), crate::Error> {
                Ok(())
            }
            fn fence(&mut self, _owner: *mut core::ffi::c_void) {}
        }
        let decl = crate::prompt_radix_make::Decl {
            specs: Vec::new(),
            hooks: Some(Box::new(Hooks)),
        };
        let mut t = RadixTree::new(Box::new(Fam::default()), decl, 4, 0, 1, true);
        let mut pages = Pool::new(4);
        let id = pages.take();
        assert_eq!(pages.refs[id as usize], 1);
        let copy = tensorfold_core::prompt_radix::Copy { group: 0, index: 0, src: id, rows: 1 };
        t.finish_copies(std::ptr::null_mut(), &[copy], &mut pages);
        assert_eq!(pages.refs[id as usize], 0);
    }

    /// A tail's make holds a page a prefix group and copies the partial rows;
    /// free gives them back.
    #[test]
    fn a_tails_make_holds_and_copies_then_free_gives_back() {
        #[derive(Default)]
        struct Hooks {
            copies: u32,
            fenced: u32,
        }
        impl crate::prompt_radix_parts::PartHooks for Hooks {
            fn bytes(&self, _group: u32, _at: u32) -> u64 {
                0
            }
            fn copy(
                &mut self,
                _owner: *mut core::ffi::c_void,
                _group: u32,
                _at: u32,
                _dst: crate::prompt_radix_parts::Part,
            ) -> Result<(), crate::Error> {
                Ok(())
            }
            fn restore(
                &mut self,
                _owner: *mut core::ffi::c_void,
                _group: u32,
                _src: crate::prompt_radix_parts::Part,
            ) -> Result<(), crate::Error> {
                Ok(())
            }
            fn copy_rows(
                &mut self,
                _owner: *mut core::ffi::c_void,
                _group: u32,
                _src: u32,
                _dst: u32,
                _rows: u32,
            ) -> Result<(), crate::Error> {
                self.copies += 1;
                Ok(())
            }
            fn fence(&mut self, _owner: *mut core::ffi::c_void) {
                self.fenced += 1;
            }
        }
        let mut t = Tree::init(4, 0, 1);
        let mut pages = Pool::new(8);
        let mut hooks = Hooks::default();
        let tokens: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
        let k = Key { tokens: &tokens, images: &[], ns: Ns::default() };
        let partial = [pages.take()];
        let tl = t
            .make_tail(&mut hooks, std::ptr::null_mut(), 0, &k, 4, 2, &partial, &mut pages)
            .unwrap();
        assert_eq!((tl.r, tl.key.clone()), (2, vec![5, 6]));
        assert_eq!(tl.ids.len(), 1);
        assert_eq!((hooks.copies, hooks.fenced), (1, 1));
        assert_eq!(t.holds.count(), 1);
        t.free_tail(tl, &mut pages);
        assert_eq!(t.holds.count(), 0);
    }
}
