//! Session entries by prefix: a trie over chained page digests, one node per
//! distinct run of full pages a tag.
//!
//! Port of `zig/src/sessions/prefix.zig` (593 lines): the digest chain and
//! entry identity (ADR-052), the `Index` trie, and the digest map's explicit
//! tombstone metadata (ADR-670).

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

/// Which entries a query may see.
///
/// Upstream: `prefix.zig:44  pub const Tier`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Ram,
    Any,
}

/// A session-prefix failure.
///
/// Upstream: the error sets of `prefix.zig`'s `Index`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    IdsNeeded,
    BadLength,
    NotInRam,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::IdsNeeded => "IdsNeeded",
            Error::BadLength => "BadLength",
            Error::NotInRam => "NotInRam",
        })
    }
}

impl std::error::Error for Error {}

/// One node of the trie: a distinct run of full pages.
///
/// Upstream: `prefix.zig:50  pub const Node`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    pub digest: Digest,
    pub parent: u32,
    pub depth: u32,
    pub first_child: u32,
    pub next_sib: u32,
    pub prev_sib: u32,
    pub first_entry: u32,
    /// Entries in the subtree (this node's included): all, and those in RAM.
    pub sub_all: u32,
    pub sub_ram: u32,
    /// RAM entries at this node itself.
    pub own_ram: u32,
    /// The tokens of the page leading into this node, while `sub_ram > 0`.
    pub tokens: Option<Vec<i32>>,
}

/// One stored entry.
///
/// Upstream: `prefix.zig:67  pub const Entry`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry<X> {
    pub key: Digest,
    pub tag: u32,
    pub pos: u64,
    pub node: u32,
    pub tail: Vec<i32>,
    pub ram: bool,
    pub next_at: u32,
    pub prev_at: u32,
    pub live: bool,
    pub extra: X,
}

/// An entry inserted, or the one already there with the same key.
///
/// Upstream: `prefix.zig:81  pub const Placed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placed {
    pub id: u32,
    pub new: bool,
}

/// What `look` reports beside the entry: `shared` the stored depth, `inside`
/// a kept entry holds the prompt.
///
/// Upstream: `prefix.zig:318  pub const Look`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Look {
    pub best: Option<u32>,
    pub shared: u32,
    pub inside: bool,
}

/// The digest-to-node map with explicit slot metadata.
///
/// Upstream: `prefix.zig:86  by_digest: std.AutoHashMapUnmanaged(Digest, u32)`
/// and `prefix.zig:326  fn dropped`. Zig's map keeps tombstoned metadata
/// slots until its explicit rehash (`dropped`), so a tenth of the table stays
/// free; `std::collections::HashMap` hides that metadata, so this wrapper
/// keeps the same 80 % load-factor slot ledger and 10 % tombstone rehash
/// threshold over the standard map.
#[derive(Debug, Default)]
pub struct DigestMap {
    map: std::collections::HashMap<Digest, u32>,
    /// Total metadata slots (doubled on growth; tombstone rehash keeps them).
    slots: usize,
    /// Removed-key tombstones still occupying the slot ledger.
    dead: usize,
}

impl DigestMap {
    /// Starting metadata slots, matching a small power-of-two Zig table.
    const INITIAL_SLOTS: usize = 8;
    /// Zig `AutoHashMap`'s default `max_load_percentage`.
    const LOAD_PERCENT: usize = 80;

    fn load_limit(slots: usize) -> usize {
        slots * Self::LOAD_PERCENT / 100
    }

    /// An empty map.
    ///
    /// Upstream: `prefix.zig:86  by_digest = .empty`.
    pub fn new() -> DigestMap {
        DigestMap::default()
    }

    /// Live keys in the map.
    ///
    /// Upstream: `by_digest.count()`.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether no key is stored.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Metadata slots (`std.AutoHashMap.metadata.len`).
    ///
    /// Upstream: `by_digest.capacity()` in `prefix.zig:525`.
    pub fn capacity(&self) -> usize {
        self.slots
    }

    /// Tombstoned slots since the last rehash.
    ///
    /// Upstream: `by_digest.dead` (`prefix.zig:90`).
    pub fn dead(&self) -> usize {
        self.dead
    }

    /// Slots neither live nor tombstoned.
    ///
    /// Upstream: the free metadata slots counted by `prefix.zig:525`.
    pub fn free_slots(&self) -> usize {
        self.slots - self.map.len() - self.dead
    }

    /// Make room for one new key: grow the table (clearing tombstones) when
    /// the 80 % load limit or the physical slot ledger is full.
    fn reserve_one(&mut self) {
        if self.slots == 0 {
            self.slots = Self::INITIAL_SLOTS;
            return;
        }
        if self.map.len() + 1 > Self::load_limit(self.slots)
            || self.map.len() + self.dead + 1 > self.slots
        {
            self.slots *= 2;
            self.dead = 0;
        }
    }

    /// The value for `key`.
    ///
    /// Upstream: `by_digest.get(key)`.
    pub fn get(&self, key: &Digest) -> Option<&u32> {
        self.map.get(key)
    }

    /// Whether `key` has a live slot.
    ///
    /// Upstream: `by_digest.contains(key)`.
    pub fn contains_key(&self, key: &Digest) -> bool {
        self.map.contains_key(key)
    }

    /// Store `key -> value`, returning the previous value if the key was live.
    ///
    /// Upstream: `by_digest.putAssumeCapacity(key, value)` after
    /// `ensureUnusedCapacity(1)`.
    pub fn insert(&mut self, key: Digest, value: u32) -> Option<u32> {
        if let Some(slot) = self.map.get_mut(&key) {
            return Some(std::mem::replace(slot, value));
        }
        self.reserve_one();
        self.map.insert(key, value)
    }

    /// Remove `key`, leaving a tombstone slot until `dropped` rehashes.
    ///
    /// Upstream: `by_digest.remove(key)`.
    pub fn remove(&mut self, key: &Digest) -> bool {
        if self.map.remove(key).is_some() {
            self.dead += 1;
            true
        } else {
            false
        }
    }

    /// Rebuild the map once tombstones reach a tenth of the table, keeping a
    /// tenth of the slots free.
    ///
    /// Upstream: `prefix.zig:326  fn dropped`.
    pub fn dropped(&mut self) {
        if (self.dead as u64) * 10 < self.capacity() as u64 {
            return;
        }
        self.rehash();
    }

    /// Drop tombstones by rebuilding the standard map with the same keys.
    fn rehash(&mut self) {
        let mut fresh = std::collections::HashMap::with_capacity(self.map.len());
        for (key, value) in self.map.drain() {
            fresh.insert(key, value);
        }
        self.map = fresh;
        self.dead = 0;
    }
}

/// The prefix index over chained page digests.
///
/// Upstream: `prefix.zig:46  pub fn Index(comptime Extra: type)`.
#[derive(Debug)]
pub struct Index<X> {
    pub page: u32,
    pub nodes: Vec<Node>,
    pub free_nodes: Vec<u32>,
    pub by_digest: DigestMap,
    pub entries: Vec<Entry<X>>,
    pub free_entries: Vec<u32>,
    pub by_key: std::collections::HashMap<Digest, u32>,
    /// Page-sized token blocks, reused.
    pub blocks: Vec<Vec<i32>>,
}

impl<X> Index<X> {
    /// An empty index of `page`-sized pages.
    ///
    /// Upstream: `prefix.zig:95  pub fn init`.
    pub fn new(page: u32) -> Index<X> {
        Index {
            page,
            nodes: Vec::new(),
            free_nodes: Vec::new(),
            by_digest: DigestMap::new(),
            entries: Vec::new(),
            free_entries: Vec::new(),
            by_key: std::collections::HashMap::new(),
            blocks: Vec::new(),
        }
    }

    /// The entry at `e`.
    ///
    /// Upstream: `prefix.zig:113  pub fn get`.
    pub fn entry(&self, e: u32) -> &Entry<X> {
        &self.entries[e as usize]
    }

    /// The node at `n`.
    ///
    /// Upstream: `prefix.zig:117  pub fn node`.
    pub fn node(&self, n: u32) -> &Node {
        &self.nodes[n as usize]
    }

    /// The entry a key names.
    ///
    /// Upstream: `prefix.zig:121  pub fn lookup`.
    pub fn lookup(&self, key: &Digest) -> Option<u32> {
        self.by_key.get(key).copied()
    }

    /// Whether an id is in range.
    ///
    /// Upstream: `prefix.zig:125  pub fn has`.
    pub fn has(&self, id: u32) -> bool {
        (id as usize) < self.entries.len()
    }

    /// Whether the entry at `id` is live, at `pos`, with `key`.
    ///
    /// Upstream: `prefix.zig:129  pub fn holds`.
    pub fn holds(&self, id: u32, pos: u64, key: &Digest) -> bool {
        if !self.has(id) {
            return false;
        }
        let e = &self.entries[id as usize];
        e.live && e.pos == pos && e.key == *key
    }

    /// A node under `parent`, reusing a free slot.
    ///
    /// Upstream: `prefix.zig:135  fn newNode`. The rollback capacity dance is
    /// gone: a `Vec` push cannot fail.
    fn new_node(&mut self, digest: Digest, parent: u32, depth: u32) -> u32 {
        let id = match self.free_nodes.pop() {
            Some(i) => i,
            None => {
                self.nodes.push(Node {
                    digest,
                    parent,
                    depth,
                    first_child: NONE,
                    next_sib: NONE,
                    prev_sib: NONE,
                    first_entry: NONE,
                    sub_all: 0,
                    sub_ram: 0,
                    own_ram: 0,
                    tokens: None,
                });
                (self.nodes.len() - 1) as u32
            }
        };
        self.nodes[id as usize] = Node {
            digest,
            parent,
            depth,
            first_child: NONE,
            next_sib: NONE,
            prev_sib: NONE,
            first_entry: NONE,
            sub_all: 0,
            sub_ram: 0,
            own_ram: 0,
            tokens: None,
        };
        self.by_digest.insert(digest, id);
        if parent != NONE {
            let first_child = self.nodes[parent as usize].first_child;
            self.nodes[id as usize].next_sib = first_child;
            if first_child != NONE {
                self.nodes[first_child as usize].prev_sib = id;
            }
            self.nodes[parent as usize].first_child = id;
        }
        id
    }

    /// A token block, from the reused ones.
    ///
    /// Upstream: `prefix.zig:157  fn takeBlock`.
    fn take_block(&mut self) -> Vec<i32> {
        self.blocks
            .pop()
            .unwrap_or_else(|| vec![0; self.page as usize])
    }

    /// Adds an entry for `ids` (a chain: its full pages' digests), or returns
    /// the one with the same key.
    ///
    /// Upstream: `prefix.zig:163  pub fn insert`.
    pub fn insert(
        &mut self,
        tag: u32,
        ids: &[i32],
        digests: &[Digest],
        ram: bool,
        extra: X,
    ) -> Placed {
        let full = (ids.len() / self.page as usize) as u32;
        assert!(digests.len() >= full as usize);
        let r = root(tag);
        let mut n = match self.by_digest.get(&r) {
            Some(&n) => n,
            None => self.new_node(r, NONE, 0),
        };
        for (j, &d) in digests.iter().take(full as usize).enumerate() {
            n = match self.by_digest.get(&d) {
                Some(&n) => n,
                None => self.new_node(d, n, (j + 1) as u32),
            };
        }
        let r2 = self.place(
            tag,
            n,
            ids.len() as u64,
            &ids[full as usize * self.page as usize..],
            extra,
        );
        if r2.new && ram {
            self.set_ram(r2.id, true, Some(ids))
                .expect("a fresh entry takes its ids");
        }
        r2
    }

    /// Adds a disk entry continuing from node `anchor` (`NONE`: the tag's
    /// root); `suffix`: tokens `[depth x page, pos)`.
    ///
    /// Upstream: `prefix.zig:180  pub fn insertFrom`.
    pub fn insert_from(&mut self, tag: u32, anchor: u32, suffix: &[i32], extra: X) -> Placed {
        let mut n = if anchor != NONE {
            anchor
        } else {
            let r = root(tag);
            match self.by_digest.get(&r) {
                Some(&n) => n,
                None => self.new_node(r, NONE, 0),
            }
        };
        let d0 = self.nodes[n as usize].depth;
        let full = (suffix.len() / self.page as usize) as u32;
        for j in 0..full as usize {
            let d = step(
                &self.nodes[n as usize].digest,
                &suffix[j * self.page as usize..][..self.page as usize],
            );
            n = match self.by_digest.get(&d) {
                Some(&n) => n,
                None => self.new_node(d, n, d0 + j as u32 + 1),
            };
        }
        self.place(
            tag,
            n,
            u64::from(d0) * u64::from(self.page) + suffix.len() as u64,
            &suffix[full as usize * self.page as usize..],
            extra,
        )
    }

    /// The node at `depth` on an entry's path (its first `depth` full pages).
    ///
    /// Upstream: `prefix.zig:196  pub fn nodeAt`.
    pub fn node_at(&self, id: u32, depth: u32) -> Option<u32> {
        let mut n = self.entries[id as usize].node;
        while n != NONE && self.nodes[n as usize].depth > depth {
            n = self.nodes[n as usize].parent;
        }
        if n != NONE && self.nodes[n as usize].depth == depth {
            Some(n)
        } else {
            None
        }
    }

    /// Adds an entry at node `n`.
    ///
    /// Upstream: `prefix.zig:202  fn place`.
    fn place(&mut self, tag: u32, n: u32, pos: u64, tail_ids: &[i32], extra: X) -> Placed {
        let key = entry_key(&self.nodes[n as usize].digest, pos, tail_ids);
        if let Some(&e) = self.by_key.get(&key) {
            return Placed { id: e, new: false };
        }
        let first_entry = self.nodes[n as usize].first_entry;
        let value = Entry {
            key,
            tag,
            pos,
            node: n,
            tail: tail_ids.to_vec(),
            ram: false,
            next_at: first_entry,
            prev_at: NONE,
            live: true,
            extra,
        };
        let id = match self.free_entries.pop() {
            Some(i) => {
                self.entries[i as usize] = value;
                i
            }
            None => {
                self.entries.push(value);
                (self.entries.len() - 1) as u32
            }
        };
        self.by_key.insert(key, id);
        if first_entry != NONE {
            self.entries[first_entry as usize].prev_at = id;
        }
        self.nodes[n as usize].first_entry = id;
        self.add_path(n, 1, 0);
        Placed { id, new: true }
    }

    /// Adds deltas to a node's subtree counts and its ancestors'.
    ///
    /// Upstream: `prefix.zig:226  fn addPath`.
    fn add_path(&mut self, from: u32, d_all: i32, d_ram: i32) {
        let mut n = from;
        while n != NONE {
            let nd = &mut self.nodes[n as usize];
            nd.sub_all = (i64::from(nd.sub_all) + i64::from(d_all)) as u32;
            nd.sub_ram = (i64::from(nd.sub_ram) + i64::from(d_ram)) as u32;
            n = nd.parent;
        }
    }

    /// Moves an entry in or out of RAM; going in needs its ids (to keep its
    /// path's tokens).
    ///
    /// Upstream: `prefix.zig:237  pub fn setRam`.
    ///
    /// # Errors
    /// Going into RAM without ids.
    pub fn set_ram(&mut self, id: u32, ram: bool, ids: Option<&[i32]>) -> Result<(), Error> {
        if self.entries[id as usize].ram == ram {
            return Ok(());
        }
        if ram {
            let all = ids.ok_or(Error::IdsNeeded)?;
            let node = self.entries[id as usize].node;
            let mut pending: Vec<(u32, Vec<i32>)> = Vec::new();
            let mut n = node;
            while n != NONE && self.nodes[n as usize].depth > 0 {
                let (depth, has_tokens, parent) = {
                    let nd = &self.nodes[n as usize];
                    (nd.depth as usize, nd.tokens.is_some(), nd.parent)
                };
                if !has_tokens {
                    let mut block = self.take_block();
                    block.copy_from_slice(
                        &all[(depth - 1) * self.page as usize..][..self.page as usize],
                    );
                    pending.push((n, block));
                }
                n = parent;
            }
            for (node, block) in pending {
                self.nodes[node as usize].tokens = Some(block);
            }
        }
        self.entries[id as usize].ram = ram;
        let node = self.entries[id as usize].node;
        if ram {
            self.nodes[node as usize].own_ram += 1;
        } else {
            self.nodes[node as usize].own_ram -= 1;
        }
        self.add_path(node, 0, if ram { 1 } else { -1 });
        if !ram {
            self.drop_tokens(node);
        }
        Ok(())
    }

    /// Drops a path's tokens once no RAM entry needs them.
    ///
    /// Upstream: `prefix.zig:274  fn dropTokens`.
    fn drop_tokens(&mut self, from: u32) {
        let mut n = from;
        while n != NONE {
            let parent = self.nodes[n as usize].parent;
            if self.nodes[n as usize].sub_ram > 0 {
                return;
            }
            if let Some(t) = self.nodes[n as usize].tokens.take() {
                self.blocks.push(t);
            }
            n = parent;
        }
    }

    /// Removes an entry and the nodes no entry needs any more.
    ///
    /// Upstream: `prefix.zig:290  pub fn remove`.
    pub fn remove(&mut self, id: u32) {
        let _ = self.set_ram(id, false, None);
        let (node, prev, next, key) = {
            let e = &self.entries[id as usize];
            (e.node, e.prev_at, e.next_at, e.key)
        };
        if prev != NONE {
            self.entries[prev as usize].next_at = next;
        } else {
            self.nodes[node as usize].first_entry = next;
        }
        if next != NONE {
            self.entries[next as usize].prev_at = prev;
        }
        self.by_key.remove(&key);
        self.entries[id as usize].live = false;
        self.free_entries.push(id);
        self.add_path(node, -1, 0);
        self.prune(node);
    }

    /// Drops empty nodes up the path.
    ///
    /// Upstream: `prefix.zig:305  fn prune`.
    fn prune(&mut self, from: u32) {
        let mut m = from;
        while m != NONE && self.nodes[m as usize].sub_all == 0 {
            let digest = self.nodes[m as usize].digest;
            let Some(&held) = self.by_digest.get(&digest) else {
                break;
            };
            if held != m {
                break;
            }
            if let Some(block) = self.nodes[m as usize].tokens.take() {
                self.blocks.push(block);
            }
            let (parent, prev_sib, next_sib) = {
                let nd = &self.nodes[m as usize];
                (nd.parent, nd.prev_sib, nd.next_sib)
            };
            if parent != NONE {
                if prev_sib != NONE {
                    self.nodes[prev_sib as usize].next_sib = next_sib;
                } else {
                    self.nodes[parent as usize].first_child = next_sib;
                }
                if next_sib != NONE {
                    self.nodes[next_sib as usize].prev_sib = prev_sib;
                }
            }
            if self.by_digest.remove(&digest) {
                self.by_digest.dropped();
            }
            self.free_nodes.push(m);
            m = parent;
        }
    }

    /// The longest entry of `tag` whose ids strictly prefix `prompt` (RAM
    /// first on a tie); `digests`: the prompt's chain.
    ///
    /// Upstream: `prefix.zig:321  pub fn find`.
    pub fn find(&self, tag: u32, prompt: &[i32], digests: &[Digest], tier: Tier) -> Option<u32> {
        self.look(tag, prompt, digests, tier).best
    }

    /// `find`, plus how far the prompt shares a stored path, for a reply's
    /// miss reason.
    ///
    /// Upstream: `prefix.zig:326  pub fn look`.
    pub fn look(&self, tag: u32, prompt: &[i32], digests: &[Digest], tier: Tier) -> Look {
        let full = (prompt.len() / self.page as usize) as u32;
        let mut out = Look::default();
        let Some(&r) = self.by_digest.get(&root(tag)) else {
            return out;
        };
        // The deepest node on the prompt's path: each prefix of an entry's
        // path has a node, so binary search.
        let mut lo: u32 = 0;
        let mut hi: u32 = full;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if self.by_digest.contains_key(&digests[mid as usize - 1]) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        out.shared = lo * self.page;
        let mut n = if lo == 0 {
            r
        } else {
            *self
                .by_digest
                .get(&digests[lo as usize - 1])
                .expect("a path node")
        };
        while n != NONE {
            let nd = &self.nodes[n as usize];
            let parent = nd.parent;
            if nd.sub_all == 0 || (tier == Tier::Ram && nd.own_ram == 0) {
                n = parent;
                continue;
            }
            let mut best: u32 = NONE;
            let mut e = nd.first_entry;
            while e != NONE {
                let en = &self.entries[e as usize];
                let next = en.next_at;
                if tier == Tier::Ram && !en.ram {
                    e = next;
                    continue;
                }
                let at = en.pos as usize - en.tail.len();
                if en.pos >= prompt.len() as u64 {
                    // The prompt ends inside this entry when it matches to
                    // the prompt's last token.
                    if at <= prompt.len()
                        && prompt.len() - at <= en.tail.len()
                        && en.tail[..prompt.len() - at] == prompt[at..]
                    {
                        out.inside = true;
                    }
                    e = next;
                    continue;
                }
                // The tokens into its tail the prompt shares before they part.
                let mut c: usize = 0;
                while c < en.tail.len() && en.tail[c] == prompt[at + c] {
                    c += 1;
                }
                out.shared = out.shared.max((at + c) as u32);
                if c < en.tail.len() {
                    e = next;
                    continue;
                }
                if best == NONE
                    || en.pos > self.entries[best as usize].pos
                    || (en.pos == self.entries[best as usize].pos && en.ram)
                {
                    best = e;
                }
                e = next;
            }
            if best != NONE {
                out.best = Some(best);
                return out;
            }
            n = parent;
        }
        out
    }

    /// A newer entry of `id`'s chain holds every position it does (tier
    /// `Ram`: in RAM), so `id` need not be written.
    ///
    /// Upstream: `prefix.zig:369  pub fn covered`.
    pub fn covered(&self, id: u32, tier: Tier) -> bool {
        let e = &self.entries[id as usize];
        let nd = &self.nodes[e.node as usize];
        let mut f = nd.first_entry;
        while f != NONE {
            let o = &self.entries[f as usize];
            if f != id
                && !(tier == Tier::Ram && !o.ram)
                && o.pos > e.pos
                && o.tail.starts_with(&e.tail)
            {
                return true;
            }
            f = o.next_at;
        }
        let mut c = nd.first_child;
        while c != NONE {
            let ch = &self.nodes[c as usize];
            let n = if tier == Tier::Ram {
                ch.sub_ram
            } else {
                ch.sub_all
            };
            if n != 0 {
                if e.tail.is_empty() {
                    return true;
                }
                if let Some(t) = &ch.tokens {
                    if t.starts_with(&e.tail) {
                        return true;
                    }
                }
            }
            c = ch.next_sib;
        }
        false
    }

    /// How many RAM entries extend a RAM entry (longer, same tag, its ids
    /// their prefix): branch points have more.
    ///
    /// Upstream: `prefix.zig:390  pub fn extensions`.
    pub fn extensions(&self, id: u32) -> u32 {
        let e = &self.entries[id as usize];
        let nd = &self.nodes[e.node as usize];
        let mut n: u32 = 0;
        let mut f = nd.first_entry;
        while f != NONE {
            let o = &self.entries[f as usize];
            if f != id && o.ram && o.pos > e.pos && o.tail.starts_with(&e.tail) {
                n += 1;
            }
            f = o.next_at;
        }
        let mut c = nd.first_child;
        while c != NONE {
            let ch = &self.nodes[c as usize];
            if ch.sub_ram != 0 {
                if let Some(t) = &ch.tokens {
                    if t.starts_with(&e.tail) {
                        n += ch.sub_ram;
                    }
                }
            }
            c = ch.next_sib;
        }
        n
    }

    /// A RAM entry no other RAM entry extends: a chat's newest state.
    ///
    /// Upstream: `prefix.zig:409  pub fn isLeaf`.
    pub fn is_leaf(&self, id: u32) -> bool {
        self.entries[id as usize].ram && !self.covered(id, Tier::Ram)
    }

    /// A RAM leaf's older turns (the RAM entries it extends) into `out`;
    /// returns the chat's recency (newest `used`).
    ///
    /// Upstream: `prefix.zig:414  pub fn members`.
    pub fn members(&self, leaf: u32, out: &mut Vec<u32>, used: impl Fn(&X) -> u64) -> u64 {
        let l = &self.entries[leaf as usize];
        let mut recency = used(&l.extra);
        let leaf_pos = l.pos;
        // The path's node under n: its tokens are the page an entry at n
        // must prefix.
        let mut below: u32 = NONE;
        let mut n = l.node;
        while n != NONE {
            let nd = &self.nodes[n as usize];
            if nd.own_ram > 0 {
                let page_ids: &[i32] = if below == NONE {
                    &self.entries[leaf as usize].tail
                } else {
                    self.nodes[below as usize]
                        .tokens
                        .as_deref()
                        .expect("a RAM path's tokens")
                };
                let mut f = nd.first_entry;
                while f != NONE {
                    let o = &self.entries[f as usize];
                    if f != leaf && o.ram && o.pos < leaf_pos && page_ids.starts_with(&o.tail) {
                        out.push(f);
                        recency = recency.max(used(&o.extra));
                    }
                    f = o.next_at;
                }
            }
            below = n;
            n = nd.parent;
        }
        recency
    }

    /// A RAM entry's ids, rebuilt from its path's pages and tail, into `out`
    /// (len = pos).
    ///
    /// Upstream: `prefix.zig:439  pub fn idsOf`.
    ///
    /// # Errors
    /// The output length is not the entry's position, or a path page is not
    /// in RAM.
    pub fn ids_of(&self, id: u32, out: &mut [i32]) -> Result<(), Error> {
        let e = &self.entries[id as usize];
        if out.len() != e.pos as usize {
            return Err(Error::BadLength);
        }
        let at = e.pos as usize - e.tail.len();
        out[at..].copy_from_slice(&e.tail);
        let mut n = e.node;
        while n != NONE && self.nodes[n as usize].depth > 0 {
            let nd = &self.nodes[n as usize];
            let Some(t) = &nd.tokens else {
                return Err(Error::NotInRam);
            };
            let from = (nd.depth as usize - 1) * self.page as usize;
            out[from..][..self.page as usize].copy_from_slice(t);
            n = nd.parent;
        }
        Ok(())
    }
}

#[cfg(test)]
mod index_tests {
    use super::*;

    type T = Index<u64>;

    fn used_of(e: &u64) -> u64 {
        *e
    }

    fn seq(n: usize, salt: i32) -> Vec<i32> {
        (0..n).map(|i| (i % 997) as i32 * 3 + salt).collect()
    }

    fn add(x: &mut T, tag: u32, ids: &[i32], ram: bool, used: u64) -> u32 {
        let mut d = [Digest::default(); 64];
        chain(tag, ids, x.page, &mut d[..ids.len() / x.page as usize]);
        x.insert(tag, ids, &d[..ids.len() / x.page as usize], ram, used)
            .id
    }

    /// Upstream: `prefix.zig:472  test "longest strict prefix, ties, tags and
    /// coverage"`. The allocation-failure walks have no Rust counterpart
    /// (allocation aborts) and are noted in the map.
    #[test]
    fn longest_strict_prefix_ties_tags_and_coverage() {
        let mut x: T = T::new(16);
        let chat = seq(200, 0);
        let t1 = add(&mut x, 7, &chat[..40], true, 1); // a prompt's replay point
        let t2 = add(&mut x, 7, &chat[..72], true, 2); // a turn's end
        let t3 = add(&mut x, 7, &chat[..128], false, 3); // on disk only, page aligned
        let _ = add(&mut x, 8, &chat[..100], true, 4); // another tag
        let mut d = [Digest::default(); 16];
        chain(7, &chat[..40], 16, &mut d[..2]);
        let again = x.insert(7, &chat[..40], &d[..2], true, 9);
        assert!(again.id == t1 && !again.new);
        chain(7, &chat[..150], 16, &mut d[..9]);
        assert_eq!(x.find(7, &chat[..150], &d[..9], Tier::Any), Some(t3));
        assert_eq!(x.find(7, &chat[..150], &d[..9], Tier::Ram), Some(t2));
        // Strict: 128 is not a prefix of 128.
        assert_eq!(x.find(7, &chat[..128], &d[..8], Tier::Any), Some(t2));
        chain(7, &chat[..72], 16, &mut d[..4]);
        assert_eq!(x.find(7, &chat[..72], &d[..4], Tier::Any), Some(t1));
        let mut other = chat[..150].to_vec();
        other[50] = -1; // diverges inside t2's tail page: t1 still prefixes it
        chain(7, &other, 16, &mut d[..9]);
        assert_eq!(x.find(7, &other, &d[..9], Tier::Any), Some(t1));
        // t3 extends t2 on disk only: its page's tokens are gone, so a tail
        // there is undecided.
        assert!(
            x.covered(t1, Tier::Ram)
                && !x.covered(t2, Tier::Any)
                && !x.covered(t2, Tier::Ram)
                && !x.covered(t3, Tier::Any)
        );
        // Page aligned: any deeper entry covers it.
        let t4 = add(&mut x, 7, &chat[..64], false, 5);
        assert!(x.covered(t4, Tier::Any) && x.covered(t4, Tier::Ram));
        x.remove(t4);
        assert!(x.is_leaf(t2) && !x.is_leaf(t1));
        assert_eq!(x.extensions(t1), 1);
        assert_eq!(x.extensions(t2), 0);
        let mut m: Vec<u32> = Vec::new();
        assert_eq!(x.members(t2, &mut m, used_of), 2);
        assert_eq!(m, [t1]);
        let mut ids = vec![0i32; 72];
        x.ids_of(t2, &mut ids).expect("in RAM");
        assert_eq!(ids, chat[..72]);
        // Going to disk drops the path's tokens once no RAM entry needs them;
        // removal prunes the nodes.
        x.set_ram(t2, false, None).expect("to disk");
        x.set_ram(t1, false, None).expect("to disk");
        assert_eq!(x.ids_of(t2, &mut ids), Err(Error::NotInRam));
        x.remove(t3);
        x.remove(t2);
        x.remove(t1);
        chain(7, &chat[..150], 16, &mut d[..9]);
        assert_eq!(x.find(7, &chat[..150], &d[..9], Tier::Any), None);
        // Tag 8's root + its 6 full pages.
        assert_eq!(x.by_digest.len(), 1 + 6);
    }

    /// Upstream: `prefix.zig:525  test "a long run of turns saved and dropped
    /// leaves the page map free slots"`. Mirror over the explicit
    /// `DigestMap` slot ledger (a labelled adaptation: `std::collections::HashMap`
    /// hides Zig's metadata array).
    #[test]
    fn a_long_run_of_turns_saved_and_dropped_leaves_the_page_map_free_slots() {
        use crate::contract::zig_random::Random;

        let mut x: T = T::new(16);
        let mut live: Vec<u32> = Vec::new();
        let mut rng = Random::new(5);
        for i in 0..3000 {
            // A chat's turn (its own pages), the oldest dropped once eight are
            // kept: nodes come and go.
            let ids = seq(16 * 60, i);
            let keep = 16 * (1 + rng.uint_less_than_usize(60));
            live.push(add(&mut x, 7, &ids[..keep], true, i as u64));
            if live.len() > 8 {
                let oldest = live.remove(0);
                x.remove(oldest);
            }
            if x.by_digest.capacity() == 0 {
                continue;
            }
            let free = x.by_digest.free_slots();
            assert!(free * 10 >= x.by_digest.capacity());
        }
    }

    /// Port-added: the digest map's slot ledger grows at the 80 % load limit,
    /// replaces keys without spending a slot, and rehashes tombstones at a
    /// tenth of capacity while preserving live lookups.
    #[test]
    fn digest_map_tracks_growth_tombstones_and_rehash() {
        let mut m = DigestMap::new();
        assert_eq!(m.capacity(), 0);
        for i in 0..6u32 {
            let key = root(i);
            assert_eq!(m.insert(key, i), None);
        }
        assert_eq!(
            (m.len(), m.capacity(), m.dead(), m.free_slots()),
            (6, 8, 0, 2)
        );
        // Replacing a live key takes no new slot or growth.
        assert_eq!(m.insert(root(3), 30), Some(3));
        assert_eq!((m.len(), m.capacity(), m.free_slots()), (6, 8, 2));
        // The seventh live key crosses the 80 % load limit.
        assert_eq!(m.insert(root(6), 6), None);
        assert_eq!((m.len(), m.capacity(), m.free_slots()), (7, 16, 9));
        assert_eq!(m.get(&root(3)), Some(&30));
        // A missing key leaves no tombstone.
        assert!(!m.remove(&root(99)));
        assert_eq!(m.dead(), 0);
        // Removing until dead reaches a tenth of capacity rehashes and resets.
        assert!(m.remove(&root(0)));
        assert_eq!((m.len(), m.dead(), m.free_slots()), (6, 1, 9));
        m.dropped();
        assert_eq!(m.dead(), 1);
        assert!(m.remove(&root(1)));
        assert_eq!((m.len(), m.dead()), (5, 2));
        m.dropped();
        assert_eq!(
            (m.len(), m.capacity(), m.dead(), m.free_slots()),
            (5, 16, 0, 11)
        );
        for i in 2..7u32 {
            let want = if i == 3 { 30 } else { i };
            assert_eq!(m.get(&root(i)), Some(&want));
        }
        for gone in 0..2u32 {
            assert_eq!(m.get(&root(gone)), None);
        }
        // Pruning an index routes digest removals through `dropped`.
        let mut x: T = T::new(16);
        let chat = seq(200, 0);
        for _ in 0..40 {
            let id = add(&mut x, 7, &chat[..32], false, 1);
            x.remove(id);
        }
        assert_eq!(x.by_digest.len(), 0);
        assert!(x.by_digest.free_slots() * 10 >= x.by_digest.capacity());
    }
}
