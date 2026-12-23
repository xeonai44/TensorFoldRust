//! Paged-cache diagnostics read the chosen lookup afterward; fixed-size
//! history never changes reuse or eviction.
//!
//! Port of `zig/src/core/lanes/paged_why.zig` (182 lines): the removal record
//! and its key digest (the tree-coupled diagnose follows).

use crate::cache_images::Identity;
use crate::prompt_radix_tree::{Key, Node, Ns, Tree};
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


/// A state the tree holds: a node's entry at its end, or one of its tails.
///
/// Upstream: `prompt_radix_tree.zig:70  pub const Found`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Found {
    pub node: u32,
    pub tail: Option<usize>,
}

impl Found {
    /// The state's entry.
    ///
    /// Upstream: `prompt_radix_tree.zig:74  pub fn entry`.
    pub fn entry<'t, 'a>(&self, t: &'t Tree<'a>) -> &'t crate::prompt_radix_tree::Entry<'a> {
        let n = &t.nodes[self.node as usize];
        match self.tail {
            Some(i) => &n.tails[i],
            None => n.entry.as_ref().expect("a found state has an entry"),
        }
    }

    /// The tokens below the state.
    ///
    /// Upstream: `prompt_radix_tree.zig:79  pub fn at`.
    pub fn at(&self, t: &Tree<'_>) -> u32 {
        let n = &t.nodes[self.node as usize];
        n.end
            + match self.tail {
                Some(i) => n.tails[i].tail.as_ref().map_or(0, |tl| tl.r),
                None => 0,
            }
    }
}

/// A matched position: `pages` logical pages into `node` (1 to its count).
///
/// Upstream: `prompt_radix_tree.zig:85  pub const Hit`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hit {
    pub node: u32,
    pub pages: usize,
}

impl Hit {
    /// The tokens below the position.
    ///
    /// Upstream: `prompt_radix_tree.zig:90  pub fn at`.
    pub fn at(&self, t: &Tree<'_>) -> u32 {
        let n = &t.nodes[self.node as usize];
        n.end - ((t.npages(self.node) - self.pages) * t.page) as u32
    }
}

/// Folds a node's words (its own and its parents') into the hash, up to `end`.
///
/// Upstream: `paged_why.zig:62  fn words`.
fn words(h: &mut Hash, nodes: &[Node<'_>], n: u32, end: usize) {
    let node = &nodes[n as usize];
    let lo = match node.parent {
        Some(parent) => {
            words(h, nodes, parent, nodes[parent as usize].end as usize);
            nodes[parent as usize].end as usize
        }
        None => 0,
    };
    let count = node.tokens.len().min(end.saturating_sub(lo));
    for t in &node.tokens[..count] {
        h.h.update(&t.to_ne_bytes());
    }
}

/// Folds a node's images up to `end` into the hash.
///
/// Upstream: `paged_why.zig:70  fn images`.
fn images(h: &mut Hash, nodes: &[Node<'_>], n: u32, end: usize) {
    let node = &nodes[n as usize];
    if let Some(parent) = node.parent {
        images(h, nodes, parent, end);
    }
    for i in &node.images {
        if (i.at as usize) < end {
            h.image(*i);
        }
    }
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

impl Tree<'_> {
    /// Folds a pruned node's rows into the removal history under the tree's
    /// reason.
    ///
    /// Upstream: `paged_why.zig:85  pub fn pruned`.
    pub fn pruned(&mut self, n: u32) {
        let end = self.nodes[n as usize].end as usize + self.ahead;
        let ns = self.nodes[n as usize].ns;
        let mut h = Hash::init(ns, end);
        words(&mut h, &self.nodes, n, end);
        images(&mut h, &self.nodes, n, end);
        let at = self.nodes[n as usize].end;
        self.gone.note(h.h.final_(), end, at, self.removal_reason);
    }
}


impl Tree<'_> {
    /// Folds a removed state's rows into the removal history: the node's words
    /// (past its end only through a tail) and the tail's own rows and images.
    ///
    /// Upstream: `paged_why.zig:75  pub fn removed`.
    pub fn removed(&mut self, f: &Found, reason: Reason) {
        let at = f.at(self);
        let end = at as usize + self.ahead;
        let (ns, tail_words, tail_images) = {
            let e = f.entry(self);
            match &e.tail {
                Some(tl) => (tl.ns, tl.key.clone(), tl.images.clone()),
                None => (self.nodes[f.node as usize].ns, Vec::new(), Vec::new()),
            }
        };
        let mut h = Hash::init(ns, end);
        let node_end = self.nodes[f.node as usize].end as usize;
        words(
            &mut h,
            &self.nodes,
            f.node,
            if tail_words.is_empty() { end } else { node_end },
        );
        for w in &tail_words {
            h.h.update(&w.to_ne_bytes());
        }
        images(&mut h, &self.nodes, f.node, end);
        for i in &tail_images {
            if (i.at as usize) < end {
                h.image(*i);
            }
        }
        self.gone.note(h.h.final_(), end, at, reason);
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

    /// The port adds this walk: a pruned node records its whole row span, and
    /// the recorded removal matches the key rebuilt over those rows.
    #[test]
    fn a_pruned_node_records_and_matches() {
        use crate::prompt_cache::{Pages, Snapshots};
        struct NoFamily;
        impl Snapshots for NoFamily {
            fn bytes(&self, _at: u32) -> u64 { unreachable!() }
            fn save(&mut self, _owner: *mut core::ffi::c_void, _at: u32) -> Result<crate::prompt_cache::Saved, crate::prompt_cache::StoreError> { unreachable!() }
            fn restore(&mut self, _owner: *mut core::ffi::c_void, _saved: &crate::prompt_cache::Saved) -> Result<(), crate::prompt_cache::StoreError> { unreachable!() }
            fn drop_saved(&mut self, _saved: crate::prompt_cache::Saved) { unreachable!() }
            fn saved_ptr(_saved: &crate::prompt_cache::Saved) -> *mut core::ffi::c_void { unreachable!() }
        }
        struct NoPages;
        impl Pages for NoPages {
            fn bytes(&self) -> u64 { 0 }
            fn retain(&mut self, _id: u32) {}
            fn release(&mut self, _id: u32) {}
            fn holders(&self, _id: u32) -> u32 { 0 }
            fn available(&self) -> usize { 0 }
        }
        let mut fam = NoFamily;
        let mut pages = NoPages;
        let mut t = Tree::init(&mut fam, &mut pages, 4, 0, 1);
        t.nodes.push(Node { parent: Some(0), end: 8, tokens: vec![1, 2, 3, 4, 5, 6, 7, 8], pages: vec![10, 11], ..Node::default() });
        t.nodes[0].kids.push(1);
        t.removal_reason = Reason::Evicted;
        t.pruned(1);
        let rec = t.gone.recs[0];
        assert_eq!((rec.at, rec.n, rec.reason), (8, 8, Reason::Evicted));
        let k = Key { tokens: &[1, 2, 3, 4, 5, 6, 7, 8], images: &[], ns: Ns::default() };
        assert_eq!(t.gone.match_key(&k, 0).unwrap().at, 8);
        // a key that parts inside the node no longer matches
        let short = Key { tokens: &[1, 2, 3, 4], images: &[], ns: Ns::default() };
        assert_eq!(t.gone.match_key(&short, 0), None);
    }

    /// The port adds this walk: a removed state with a tail records the node's
    /// words plus the tail's, and the key rebuilt over both matches.
    #[test]
    fn a_removed_tail_state_records_and_matches() {
        use crate::prompt_cache::{Pages, Snapshots};
        use crate::prompt_radix_tree::{Entry, Tail};
        struct NoFamily;
        impl Snapshots for NoFamily {
            fn bytes(&self, _at: u32) -> u64 { unreachable!() }
            fn save(&mut self, _owner: *mut core::ffi::c_void, _at: u32) -> Result<crate::prompt_cache::Saved, crate::prompt_cache::StoreError> { unreachable!() }
            fn restore(&mut self, _owner: *mut core::ffi::c_void, _saved: &crate::prompt_cache::Saved) -> Result<(), crate::prompt_cache::StoreError> { unreachable!() }
            fn drop_saved(&mut self, _saved: crate::prompt_cache::Saved) { unreachable!() }
            fn saved_ptr(_saved: &crate::prompt_cache::Saved) -> *mut core::ffi::c_void { unreachable!() }
        }
        struct NoPages;
        impl Pages for NoPages {
            fn bytes(&self) -> u64 { 0 }
            fn retain(&mut self, _id: u32) {}
            fn release(&mut self, _id: u32) {}
            fn holders(&self, _id: u32) -> u32 { 0 }
            fn available(&self) -> usize { 0 }
        }
        let mut fam = NoFamily;
        let mut pages = NoPages;
        let mut t = Tree::init(&mut fam, &mut pages, 4, 0, 1);
        t.nodes.push(Node { parent: Some(0), end: 4, tokens: vec![1, 2, 3, 4], ..Node::default() });
        t.nodes[0].kids.push(1);
        t.nodes[1].tails.push(Entry {
            tail: Some(Tail { r: 2, key: vec![5, 6], images: Vec::new(), ns: Ns::default(), ids: Vec::new() }),
            ..Entry::default()
        });
        let f = Found { node: 1, tail: Some(0) };
        assert_eq!(f.at(&t), 6);
        t.removed(&f, Reason::Expired);
        let rec = t.gone.recs[0];
        assert_eq!((rec.at, rec.n, rec.reason), (6, 6, Reason::Expired));
        let k = Key { tokens: &[1, 2, 3, 4, 5, 6], images: &[], ns: Ns::default() };
        assert_eq!(t.gone.match_key(&k, 0).unwrap().at, 6);
        let no_tail = Key { tokens: &[1, 2, 3, 4, 9, 9], images: &[], ns: Ns::default() };
        assert_eq!(t.gone.match_key(&no_tail, 0), None);
    }

}
