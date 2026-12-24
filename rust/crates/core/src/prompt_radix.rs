//! The prompt cache's radix contract: the key a walk matches, the pages it
//! touches, and the seam the session store drives its tree through (ADR-074).
//!
//! Port of the shared declarations of `zig/src/core/prompt_radix.zig`,
//! `prompt_radix_tree.zig` and `prompt_radix_query.zig`. The paged tree itself
//! lives in `tensorfold-lanes` (ADR-071, ADR-074) and implements [`Radix`];
//! this module owns only what the core-side store must name.

use crate::kv_pool;
use crate::prompt_rules::Rules;
use crate::session_pool::Book;
use crate::wyhash::Wyhash;
use std::ffi::c_void;

/// An image's exact identity: its position, rows, patch grid and content hash.
///
/// Upstream: `cache_images.zig:8  pub const Identity`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Identity {
    pub at: u32,
    pub tokens: u32,
    pub gh: u32,
    pub gw: u32,
    pub hash: u64,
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

/// What a pass asks the store about: the words the tree compares, and what
/// reuse must also match.
///
/// Upstream: `prompt_radix.zig:87  pub const Query`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Query<'a> {
    /// The tree's words: the request's cache key, one word a model row.
    pub key: &'a [u32],
    /// The prompt's length; a key of another length reuses nothing.
    pub prompt_len: u32,
    /// The exact identities of the request's images, in prompt order.
    pub images: &'a [Identity],
    /// The request's image frame.
    pub frame: u32,
    /// The request's exact cache salt, not just its transformed key words.
    pub salt: Option<u64>,
    /// What the rows depend on beyond key, images and frame.
    pub namespace: u64,
    pub starts: &'a [u32],
    /// Rows this pass prefills; None: the prompt's length.
    pub prefilled: Option<u32>,
}

impl<'a> Query<'a> {
    /// A query of `key` alone, as long as its prompt.
    ///
    /// Upstream: `prompt_radix.zig:105  pub fn of`.
    pub fn of(key: &'a [u32]) -> Query<'a> {
        Query { key, prompt_len: key.len() as u32, ..Query::default() }
    }

    /// Upstream: `prompt_radix.zig:108  pub fn salted`.
    pub fn salted(key: &'a [u32], salt: Option<u64>) -> Query<'a> {
        Query { salt, ..Query::of(key) }
    }

    /// What the tree matches of this query: its first `len` words, its images,
    /// and its namespace and frame.
    ///
    /// Upstream: `prompt_radix.zig:190  fn keyOf`.
    pub fn key_of(&self, len: usize) -> Key<'_> {
        Key {
            tokens: &self.key[..len],
            images: self.images,
            ns: Ns { namespace: self.namespace, frame: self.frame, salt: self.salt },
        }
    }
}

/// Whether the key names the prompt's rows one word each: otherwise nothing is
/// reused or kept.
///
/// Upstream: `prompt_radix_query.zig:10  pub fn keyed`.
pub fn keyed(q: &Query<'_>) -> bool {
    q.key.len() == q.prompt_len as usize
}

/// The chunk start at or before `w`: a planned store's request starts if
/// given, else its grid; unplanned, `w`.
///
/// Upstream: `prompt_radix_query.zig:15  pub fn startAt`.
pub fn start_at(r: Rules, q: &Query<'_>, w: u32) -> u32 {
    if !r.planned {
        return w;
    }
    if !q.starts.is_empty() {
        return floor_start(q.starts, w);
    }
    w - w % r.grid
}

/// The chunk start at or before `at` (0 when none).
///
/// Upstream: `prompt_cuts.zig:5  fn floorStart`.
fn floor_start(starts: &[u32], at: u32) -> u32 {
    let mut best: u32 = 0;
    for &p in starts {
        if p <= at && p > best {
            best = p;
        }
    }
    best
}

/// Whether a pass may cut and resume at `at`: a page edge on the request's
/// chunk schedule.
///
/// Upstream: `prompt_radix_query.zig:22  pub fn usable`.
pub fn usable(r: Rules, q: &Query<'_>, at: u32) -> bool {
    at > 0 && at % r.page == 0 && start_at(r, q, at) == at
}

/// The mark a wanted position `w` gives: its chunk start on a page edge, or
/// none when that is no start.
///
/// Upstream: `prompt_radix_query.zig:27  pub fn markAt`.
pub fn mark_at(r: Rules, q: &Query<'_>, w: u32) -> Option<u32> {
    let start = start_at(r, q, w);
    let m = start - start % r.page;
    if m > 0 && usable(r, q, m) { Some(m) } else { None }
}

/// A keep's input for one retained group: its pages from logical index
/// `base`, the last partial if rows fall short.
///
/// Upstream: `prompt_radix_parts.zig:41  pub const Retained`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Retained<'a> {
    pub base: u32,
    pub ids: &'a [u32],
}

/// A matched state: a node's entry at its end, or one of its tails, and the
/// tokens below it.
///
/// Upstream: `prompt_radix_tree.zig:70  pub const Found`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub node: u32,
    pub tail: Option<usize>,
    pub at: u32,
}

/// A matched page position: `pages` logical pages into `node`, and the tokens
/// below it.
///
/// Upstream: `prompt_radix_tree.zig:85  pub const Hit`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageHit {
    pub node: u32,
    pub pages: usize,
    pub at: u32,
}

/// A held page's rows [0, rows) into the stream's page `index` of `group`
/// (parts first, then the prefix groups).
///
/// Upstream: `prompt_radix_parts.zig:44  pub const Copy`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Copy {
    pub group: u32,
    pub index: u32,
    pub src: u32,
    pub rows: u32,
}

/// A resumed checkpoint group's whole pages, held for the stream.
///
/// Upstream: `prompt_radix_parts.zig:41  Retained` as the plan's own copy.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeldPart {
    pub base: u32,
    pub ids: Vec<u32>,
}

/// Where a pass resumes and the marks it keeps states at.
///
/// Upstream: `prompt_radix.zig:64  pub const Plan`.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub from: u32,
    pub why: crate::why::Why,
    /// The marks kept, sorted.
    pub marks: Vec<u32>,
    /// Each retained group's whole pages, held once for the stream.
    pub parts: Vec<HeldPart>,
    /// Partial pages to copy into the stream's promise.
    pub copies: Vec<Copy>,
}

/// What a resumed state handed the stream: where it comes from, its retained
/// parts and its copies.
///
/// Upstream: `prompt_radix.zig:293  fn hand`.
#[derive(Clone, Debug, Default)]
pub struct Handed {
    pub from: u32,
    pub parts: Vec<HeldPart>,
    pub copies: Vec<Copy>,
}

/// The tree's counters as a report reads them.
///
/// Upstream: `prompt_cache.zig:82  pub const Counts`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RadixCounts {
    pub hits: u64,
    pub misses: u64,
    pub kept: u64,
    pub evicted: u64,
    pub refused: u64,
    pub failed: u64,
}

/// What a `clear` dropped: the states and the bytes of their pages and
/// snapshots.
///
/// Upstream: `prompt_radix_flush.zig:8  pub const Cleared`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cleared {
    pub states: usize,
    pub bytes: u64,
}

/// Why a flush could not retain: a page-only store keeps no entries.
///
/// Upstream: `prompt_radix_flush.zig:20  error{UnsupportedRetain}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnsupportedRetain;

impl std::fmt::Display for UnsupportedRetain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnsupportedRetain")
    }
}

impl std::error::Error for UnsupportedRetain {}

/// What a keep reports: whether the mark holds a state, and how many leading
/// ids the stream swaps for the store's.
///
/// Upstream: `prompt_radix.zig:117  pub const Kept`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Kept {
    pub held: bool,
    pub shared: usize,
}

/// The pages a tree walk touches: the pool's contract (`prompt_radix.zig:35
/// pagesOf`).
pub trait Pages {
    /// Bytes of one page, over every layer.
    fn bytes(&self) -> u64;
    /// One more name of the page.
    fn retain(&mut self, id: u32);
    /// One name fewer.
    fn release(&mut self, id: u32);
    /// How many hold the page: the store counts as one.
    fn holders(&self, id: u32) -> u32;
    /// Pages free and not promised to a stream.
    fn available(&self) -> usize;
    /// `out.len` free pages the store holds itself; false: none.
    fn hold(&mut self, out: &mut [u32]) -> bool;
    /// Whether this owner has a free-page hold of its own (upstream's non-null
    /// `hold` vtable slot). Default: none, like the session pool's book.
    fn holdable(&self) -> bool {
        false
    }
}

/// The core KV pool is the tree's page owner.
///
/// Upstream: `kv_pool.zig:229  (prompt_radix.pagesOf: its Pages)`.
impl Pages for kv_pool::Pool {
    fn bytes(&self) -> u64 {
        self.page_bytes
    }
    fn retain(&mut self, id: u32) {
        kv_pool::Pool::retain(self, id);
    }
    fn release(&mut self, id: u32) {
        kv_pool::Pool::release(self, id);
    }
    fn holders(&self, id: u32) -> u32 {
        kv_pool::Pool::holders(self, id)
    }
    fn available(&self) -> usize {
        kv_pool::Pool::available(self)
    }
    fn hold(&mut self, out: &mut [u32]) -> bool {
        kv_pool::Pool::hold(self, out)
    }
    fn holdable(&self) -> bool {
        true
    }
}

/// The session pool's book as the tree's page owner: it holds and frees pages
/// but has no free-page hold of its own.
pub struct BookPages<'a> {
    pub book: &'a mut Book,
    /// Bytes of one page (the layout's).
    pub page_bytes: u64,
}

impl Pages for BookPages<'_> {
    fn bytes(&self) -> u64 {
        self.page_bytes
    }
    fn retain(&mut self, id: u32) {
        self.book.share(&[id]);
    }
    fn release(&mut self, id: u32) {
        self.book.drop(&[id]).expect("a held page is dropped once");
    }
    fn holders(&self, id: u32) -> u32 {
        u32::from(self.book.holders(id))
    }
    fn available(&self) -> usize {
        self.book.available() as usize
    }
    fn hold(&mut self, _out: &mut [u32]) -> bool {
        false
    }
}

/// A KV pool shared between a family's streams and the store's tree.
///
/// Upstream shares the pool by raw pointer (`cuda_prompt_pages.zig:39`); the
/// port's single-threaded owner shares it by `Rc<RefCell<_>>`.
pub struct SharedPool(pub std::rc::Rc<std::cell::RefCell<kv_pool::Pool>>);

impl SharedPool {
    pub fn new(pool: std::rc::Rc<std::cell::RefCell<kv_pool::Pool>>) -> SharedPool {
        SharedPool(pool)
    }
}

impl Pages for SharedPool {
    fn bytes(&self) -> u64 {
        self.0.borrow().page_bytes
    }
    fn retain(&mut self, id: u32) {
        self.0.borrow_mut().retain(id);
    }
    fn release(&mut self, id: u32) {
        self.0.borrow_mut().release(id);
    }
    fn holders(&self, id: u32) -> u32 {
        self.0.borrow().holders(id)
    }
    fn available(&self) -> usize {
        self.0.borrow().available()
    }
    fn hold(&mut self, out: &mut [u32]) -> bool {
        self.0.borrow_mut().hold(out)
    }
    fn holdable(&self) -> bool {
        true
    }
}

/// The pool book read-only: the counts and bytes a flush reads.
pub struct BookPagesRef<'a> {
    pub book: &'a Book,
    pub page_bytes: u64,
}

impl Pages for BookPagesRef<'_> {
    fn bytes(&self) -> u64 {
        self.page_bytes
    }
    fn retain(&mut self, _id: u32) {
        unreachable!("read-only pages never take a hold")
    }
    fn release(&mut self, _id: u32) {
        unreachable!("read-only pages never give one back")
    }
    fn holders(&self, id: u32) -> u32 {
        u32::from(self.book.holders(id))
    }
    fn available(&self) -> usize {
        self.book.available() as usize
    }
    fn hold(&mut self, _out: &mut [u32]) -> bool {
        false
    }
}

/// What a keep hands the tree to publish one state.
///
/// Upstream: the tail of `prompt_radix.zig:479  fn keepPartsInner`.
pub struct KeepState<'a> {
    /// The node the pages were inserted at.
    pub node: u32,
    pub owner: *mut c_void,
    pub at: u32,
    pub retained: &'a [Retained<'a>],
    /// The key through the state and its lookahead.
    pub full: Key<'a>,
    /// Rows past the node's end (0: the entry at the end).
    pub r: u32,
    /// The partial page's rows, one id a prefix group.
    pub partial: &'a [u32],
    /// The length of the prompt that kept it.
    pub born: u32,
    /// The store's clock at this keep.
    pub used: u64,
    /// The prompt that kept it.
    pub last: &'a [u32],
    /// Kept at a shared block's cut.
    pub shared: bool,
    /// A tail is kept beside the node's end.
    pub tailed: bool,
}

/// Why a keep's state could not be published.
#[derive(Debug)]
pub enum RadixError {
    /// The pool gave no free pages.
    NoCachePages,
    /// The family's save refused.
    Family,
    /// A family copy refused.
    Hook(String),
}

impl std::fmt::Display for RadixError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RadixError::NoCachePages => f.write_str("NoCachePages"),
            RadixError::Family => f.write_str("CopyFailed"),
            RadixError::Hook(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for RadixError {}

/// The tree's surface the session store drives (ADR-074): exactly what its
/// keep and limits call.
pub trait Radix {
    /// The concrete tree, for the page-disk tier's checked import/export
    /// (upstream's `s.tree` accesses in `prompt_page_disk.zig`). A safe seam:
    /// only the lanes tree implements this contract today.
    fn as_any(&self) -> &dyn std::any::Any;
    /// The concrete tree, mutable.
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
    /// Tokens a page holds.
    fn page(&self) -> usize;
    /// Prefix groups: page ids a logical page.
    fn per(&self) -> usize;
    /// The root's arena index.
    fn root(&self) -> u32;
    /// A node's end position.
    fn node_end(&self, n: u32) -> u32;
    /// Distinct pages the tree holds.
    fn held_pages(&self) -> usize;
    /// Snapshots the tree holds.
    fn snaps(&self) -> usize;
    /// The tree's clock ticked once.
    fn tick(&mut self) -> u64;
    /// One refused keep counted.
    fn note_refused(&mut self);
    /// One kept state counted.
    fn note_kept(&mut self);
    /// One failed keep counted.
    fn note_failed(&mut self);
    /// The deepest node with a state at a resume point (`ok`) that `k`
    /// repeats up to `limit_at`.
    fn deepest(&self, k: Key<'_>, limit_at: usize, ok: &dyn Fn(u32) -> bool) -> Option<u32>;
    /// The deepest tail `k` repeats at a resume point at most `limit` rows in.
    fn deepest_tail(&self, k: Key<'_>, limit: usize, ok: &dyn Fn(u32) -> bool) -> Option<State>;
    /// The deepest page edge `k` repeats up to `limit_at`, inside a node too.
    fn deepest_page(&self, k: Key<'_>, limit_at: usize, ok: &dyn Fn(u32) -> bool) -> Option<PageHit>;
    /// Pages of `k` (whole pages, then `ahead` words) the tree holds from the
    /// start.
    fn have(&self, k: Key<'_>) -> usize;
    /// Ids a keep at `at` adds that a plan knows before the keep.
    fn plan_ids(&self, at: u32, pages: &dyn Pages) -> usize;
    /// The longest held page prefix, its ids into `path`; the deepest node.
    fn held_prefix(
        &self,
        k: Key<'_>,
        np: usize,
        path: Option<&mut [u32]>,
        last: &mut Option<u32>,
    ) -> usize;
    /// The state at `node` `r` rows past its end that `k` repeats, marked used
    /// and shared; whether there was one.
    fn take_state(&mut self, node: u32, r: u32, k: Key<'_>, flagged: bool) -> bool;
    /// Puts the pages in; `path` gets its ids; the node.
    fn insert(&mut self, k: Key<'_>, mine: &[u32], path: &mut [u32], pages: &mut dyn Pages) -> u32;
    /// Whether `retained` gives each group its pages through `at`.
    fn fits(&self, at: u32, retained: &[Retained<'_>]) -> bool;
    /// Ids a keep at `at` adds to the holds.
    fn ids(&self, at: u32, retained: &[Retained<'_>], pages: &dyn Pages) -> usize;
    /// The prefix group a tail's copies start at.
    fn prefix_group(&self) -> u32;
    /// Publishes one state: its tail, parts and family snapshot.
    fn keep_state(&mut self, s: KeepState<'_>, pages: &mut dyn Pages) -> Result<(), RadixError>;
    /// Evicts the least valuable leaf nobody holds; false when there is none.
    fn evict_leaf(&mut self, pages: &mut dyn Pages) -> bool;
    /// Evicts the first state to free for `k`, never at `skip`; false when none.
    fn evict_victim(&mut self, k: Key<'_>, skip: Option<u32>, pages: &mut dyn Pages) -> bool;
    /// A refused cut recorded in the removal history.
    fn record_refused(&mut self, k: Key<'_>, n: usize, at: u32);
    /// Evicts the least valuable state with a part or tail page only the store
    /// holds; false when none.
    fn evict_part_victim(&mut self, pages: &mut dyn Pages) -> bool;
    /// Evicts the named state.
    fn evict_at_state(&mut self, state: State, pages: &mut dyn Pages);
    /// Every state and page dropped, as on a new tree.
    fn clear(&mut self, pages: &mut dyn Pages);
    /// Bytes the tree holds: its pages and its snapshots.
    fn held_bytes(&self, pages: &dyn Pages) -> u64;
    /// The state with the smallest use clock, entry or tail.
    fn oldest_state(&self) -> Option<State>;
    /// The tree's counters.
    fn counts(&self) -> RadixCounts;
    /// Nodes below the root that hold no state and have no kids, pruned.
    fn prune_empty(&mut self, pages: &mut dyn Pages);
    /// The account of a lookup that resumed at `from`: the longest shared
    /// prefix and why it resumed no deeper.
    fn diagnose(&self, q: &Query<'_>, from: u32, rules: Rules, tails: bool, on: bool) -> crate::why::Why;
    /// The last prompt of the state's entry.
    fn entry_last(&self, state: State) -> &[u32];
    /// A node pinned while a restore or a keep works on it.
    fn pin(&mut self, node: u32);
    fn unpin(&mut self, node: u32);
    /// The ids of the path to `h`, each held once more for the caller.
    fn take_to(&mut self, h: PageHit, adopt: &mut Vec<u32>, pages: &mut dyn Pages);
    /// The state's snapshot and parts restored into `owner`, the node pinned.
    fn restore(&mut self, state: State, owner: *mut c_void) -> Result<(), RadixError>;
    /// The state's path adopted and its retained parts and copies handed out.
    fn hand(
        &mut self,
        state: State,
        adopt: &mut Vec<u32>,
        pages: &mut dyn Pages,
    ) -> Result<Handed, RadixError>;
    /// The state resumed (or its restore failed and it was dropped).
    fn resume(&mut self, state: State, prompt: &[u32], ok: bool, pages: &mut dyn Pages);
    /// One miss and one hit counted.
    fn note_miss(&mut self);
    fn note_hit(&mut self);
    /// The stream's copies out of a state's sources are done: their holds go
    /// back.
    fn finish_copies(&mut self, owner: *mut c_void, copies: &[Copy], pages: &mut dyn Pages);
    /// Every state and page given back (the store's own deinit).
    fn deinit(&mut self, pages: &mut dyn Pages);
}

/// A cut's identity: its words, and its namespace, frame and images, so one
/// identity never flags another's state.
///
/// Upstream: `prompt_radix_bookkeeping.zig:3  pub fn sharedKey`.
pub fn shared_key(k: &Key<'_>) -> u64 {
    let mut h = Wyhash::init(0);
    for t in k.tokens {
        h.update(&t.to_ne_bytes());
    }
    // text in the default Ns hashes as before
    if k.ns.namespace != 0 || k.ns.frame != 0 || k.ns.salt.is_some() || !k.images.is_empty() {
        h.update(&k.ns.namespace.to_ne_bytes());
        h.update(&k.ns.frame.to_ne_bytes());
        if let Some(salt) = k.ns.salt {
            h.update(&salt.to_ne_bytes());
        }
        for i in k.images {
            if (i.at as usize) < k.tokens.len() {
                let words = [u64::from(i.at), u64::from(i.tokens), u64::from(i.gh), u64::from(i.gw), i.hash];
                for w in words {
                    h.update(&w.to_ne_bytes());
                }
            }
        }
    }
    h.final_()
}
