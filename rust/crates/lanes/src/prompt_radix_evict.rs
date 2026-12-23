//! The radix store's eviction order: which kept state goes first, an entry at
//! a node's end or one of its tails.
//!
//! Port of `zig/src/core/prompt_radix_evict.zig` (118 lines).

use crate::cache_images::Identity;
use crate::prompt_cache::Pages;
use crate::prompt_radix_tree::{Entry, Key, Ns, Tail, Tree};
use crate::prompt_radix_why::Found;

/// Whether `x` is a less valuable state than `y`: one never resumed before one
/// that was, then the older.
///
/// Upstream: `prompt_radix_evict.zig:12  fn worse`.
fn worse(x: &Entry, y: &Entry) -> bool {
    if x.hit != y.hit {
        return !x.hit;
    }
    x.used < y.used
}

/// Whether `k` repeats every word `n` and its parents hold, with their images
/// and namespace: one conversation.
///
/// Upstream: `prompt_radix_evict.zig:18  fn extends`.
fn extends(t: &Tree, n: u32, k: &Key<'_>) -> bool {
    let Some(parent) = t.nodes[n as usize].parent else {
        return true;
    };
    t.repeats(n, k) && extends(t, parent, k)
}

/// Whether a later prompt kept a state below `n`.
///
/// Upstream: `prompt_radix_evict.zig:24  pub fn superseded`.
pub fn superseded(t: &Tree, n: u32, born: u32) -> bool {
    for &k in &t.nodes[n as usize].kids {
        let node = &t.nodes[k as usize];
        if node.entry.as_ref().is_some_and(|e| e.born > born) {
            return true;
        }
        if node.tails.iter().any(|e| e.born > born) {
            return true;
        }
        if superseded(t, k, born) {
            return true;
        }
    }
    false
}

/// Whether a later prompt kept a state past `f`: below its node, or for a tail
/// only where it repeats its key.
///
/// Upstream: `prompt_radix_evict.zig:34  pub fn supersededAt`.
pub fn superseded_at(t: &Tree, f: &Found, born: u32) -> bool {
    let n = &t.nodes[f.node as usize];
    let parent_end = n.parent.map_or(0, |p| t.nodes[p as usize].end);
    // the `ahead` words past its end (none at the root)
    let own = &n.tokens[(n.end - parent_end) as usize..];
    let Some(tl) = f.entry(t).tail.as_ref() else {
        for o in &n.tails {
            if o.born > born && o.tail.as_ref().is_some_and(|x| x.key.starts_with(own)) {
                return true; // inside the next page
            }
        }
        return superseded(t, f.node, born);
    };
    for o in &n.tails {
        if let Some(ot) = &o.tail
            && ot.r > tl.r
            && o.born > born
            && repeats(ot, n.end as usize, &tl.key, &tl.images, tl.ns)
        {
            return true;
        }
    }
    for &k in &n.kids {
        let kid = &t.nodes[k as usize];
        if !repeats(tl, n.end as usize, &kid.tokens, &kid.images, kid.ns) {
            continue;
        }
        if kid.entry.as_ref().is_some_and(|e| e.born > born) || superseded(t, k, born) {
            return true;
        }
        if kid.tails.iter().any(|o| o.born > born) {
            return true;
        }
    }
    false
}

/// Whether words from `at` (and their images and Ns) repeat tail `tl`'s key:
/// its rows and the `ahead` words past them.
///
/// Upstream: `prompt_radix_evict.zig:51  fn repeats`.
fn repeats(tl: &Tail, at: usize, words: &[u32], images: &[Identity], ns: Ns) -> bool {
    if ns != tl.ns || !words.starts_with(&tl.key) {
        return false;
    }
    crate::prompt_radix_tree::same_images(images, &tl.images, at, at + tl.key.len())
}

/// Each state of `n` in order, its end's entry first, then its tails.
///
/// Upstream: `prompt_radix_evict.zig:57  fn each`.
fn each(t: &Tree, n: u32, f: &mut impl FnMut(Found)) {
    if t.nodes[n as usize].entry.is_some() {
        f(Found { node: n, tail: None });
    }
    for i in 0..t.nodes[n as usize].tails.len() {
        f(Found { node: n, tail: Some(i) });
    }
}

/// The states a pick has seen.
struct Pick<'a> {
    k: Key<'a>,
    moved: Option<Found>,
    oldest: Option<Found>,
}

impl Pick<'_> {
    /// One state weighed: a state its conversation moved past goes first; a
    /// shared cut or a branch point only as the least valuable.
    ///
    /// Upstream: `prompt_radix_evict.zig:67  fn consider`.
    fn consider(&mut self, t: &Tree, f: Found) {
        let e = f.entry(t);
        let prompt = self.k.tokens;
        // a tail: its own words too
        let along = match &e.tail {
            Some(tl) => tl.matches(t.nodes[f.node as usize].end as usize, &self.k),
            None => true,
        };
        let gone = !e.shared
            && !e.branched
            && ((prompt.len() > e.born as usize
                && prompt.len() > f.at(t) as usize
                && along
                && extends(t, f.node, &self.k))
                || superseded_at(t, &f, e.born));
        if gone && (self.moved.is_none() || e.used < self.moved.unwrap().entry(t).used) {
            self.moved = Some(f);
        }
        if self.oldest.is_none() || worse(e, self.oldest.unwrap().entry(t)) {
            self.oldest = Some(f);
        }
    }
}

/// Upstream: `prompt_radix_evict.zig:78  fn pick`.
fn pick(t: &Tree, n: u32, p: &mut Pick<'_>, skip: Option<u32>) {
    if Some(n) != skip && t.nodes[n as usize].pins == 0 {
        each(t, n, &mut |f| p.consider(t, f));
    }
    for &kid in &t.nodes[n as usize].kids {
        pick(t, kid, p, skip);
    }
}

/// The state to free first, never at `skip`: one a later prompt extends (no
/// branch point), oldest first; else worst.
///
/// Upstream: `prompt_radix_evict.zig:84  pub fn victim`.
pub fn victim(t: &Tree, k: &Key<'_>, skip: Option<u32>) -> Option<Found> {
    let mut p = Pick { k: *k, moved: None, oldest: None };
    pick(t, t.root, &mut p, skip);
    p.moved.or(p.oldest)
}

/// Whether `e` has a part or tail page only the store holds.
///
/// Upstream: `prompt_radix_evict.zig:100  fn frees`.
fn frees(e: &Entry, pages: &dyn Pages) -> bool {
    for part in &e.parts {
        for id in &part.ids {
            if pages.holders(*id) == 1 {
                return true;
            }
        }
    }
    if let Some(tl) = &e.tail {
        for id in &tl.ids {
            if pages.holders(*id) == 1 {
                return true;
            }
        }
    }
    false
}

/// The least valuable state with a part or tail page only the store holds,
/// never a pinned one.
///
/// Upstream: `prompt_radix_evict.zig:114  pub fn partVictim`.
pub fn part_victim(t: &Tree, pages: &dyn Pages) -> Option<Found> {
    fn walk(t: &Tree, n: u32, best: &mut Option<Found>, pages: &dyn Pages) {
        if t.nodes[n as usize].pins == 0 {
            each(t, n, &mut |f| {
                let e = f.entry(t);
                if frees(e, pages) && (best.is_none() || worse(e, best.unwrap().entry(t))) {
                    *best = Some(f);
                }
            });
        }
        for &k in &t.nodes[n as usize].kids {
            walk(t, k, best, pages);
        }
    }
    let mut best: Option<Found> = None;
    walk(t, t.root, &mut best, pages);
    best
}
