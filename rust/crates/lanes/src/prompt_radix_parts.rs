//! The radix store's manifest (C3, #2444): a family's cache groups, a
//! checkpoint's parts, and one hold a page.
//!
//! Port of `zig/src/core/prompt_radix_parts.zig` (117 lines).

use crate::prompt_cache::Pages;
use std::collections::HashMap;
use std::collections::TryReserveError;

/// What a cache group holds; the core pool's kinds (`kv_groups.zig`), named
/// here for the store.
///
/// Upstream: `prompt_radix_parts.zig:7  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Full,
    Window,
    State,
    Draft,
}

/// How a checkpoint group's part is made: the stream's own read-only pages, or
/// store-held pages its bytes go to.
///
/// Upstream: `prompt_radix_parts.zig:10  pub const Make`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Make {
    Retained,
    Copied,
}

/// A checkpoint group: its kind, how its part is made, and (retained) its rows
/// a page.
///
/// Upstream: `prompt_radix_parts.zig:13  pub const PartSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartSpec {
    pub kind: Kind,
    pub make: Make,
    pub rows: u32,
}
/// A family's cache groups as its store sees them, declared once when the
/// store opens.
///
/// Upstream: `prompt_radix_parts.zig:16  pub const Groups`.
#[derive(Clone, Copy, Debug)]
pub struct Groups<'a> {
    /// Rows a page of each prefix group; empty: one prefix group of the
    /// store's page.
    pub prefix_rows: &'a [u32],
    /// The checkpoint groups, in order.
    pub parts: &'a [PartSpec],
    /// A legacy snapshot (the family's `Snapshots`) beside the parts.
    pub legacy: bool,
    /// Checkpoints inside a page (C4): each keeps that page's rows as a held
    /// copy (needs `copy_rows` and `Pages::hold`).
    pub tails: bool,
}

impl Default for Groups<'_> {
    /// Upstream's field defaults (prompt_radix_parts.zig:16): a legacy
    /// snapshot, no parts or tails.
    fn default() -> Self {
        Groups { prefix_rows: &[], parts: &[], legacy: true, tails: false }
    }
}

impl Groups<'_> {
    /// Prefix groups: page ids a logical page on the tree's path.
    ///
    /// Upstream: `prompt_radix_parts.zig:27  pub fn prefixCount`.
    pub fn prefix_count(&self) -> usize {
        self.prefix_rows.len().max(1)
    }

    /// No checkpoint at all (pure full attention): any matched page edge
    /// resumes.
    ///
    /// Upstream: `prompt_radix_parts.zig:32  pub fn none`.
    pub fn none(&self) -> bool {
        self.parts.is_empty() && !self.legacy
    }
}

/// One checkpoint group's pages in one entry; page `i` sits at logical index
/// `base + i` in the group's table.
///
/// Upstream: `prompt_radix_parts.zig:38  pub const Part` (its `ids` are the
/// entry's own, freed with it: the port's `Vec`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub base: u32,
    pub ids: Vec<u32>,
    pub bytes: u64,
}

/// A keep's input for one retained group: its pages from logical index
/// `base`, the last partial if rows fall short.
///
/// Upstream: `prompt_radix_parts.zig:41  pub const Retained` (in core's radix
/// contract, since the session store names it too, ADR-074).
pub use tensorfold_core::prompt_radix::Retained;

/// A held page's rows [0, rows) into the stream's page `index` of `group`
/// (parts first, then the prefix groups).
///
/// Upstream: `prompt_radix_parts.zig:44  pub const Copy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copy {
    pub group: u32,
    pub index: u32,
    pub src: u32,
    pub rows: u32,
}

/// What the store asks a family that declares parts: the bytes, and the device
/// copies (each on the owner's stream).
///
/// Upstream: `prompt_radix_parts.zig:47  pub const PartHooks` (a pointer and
/// its vtable; `owner` is the lane core's stream, opaque as there).
pub trait PartHooks {
    /// A copied part's bytes at `at` tokens.
    fn bytes(&self, group: u32, at: u32) -> u64;
    /// The owner's live bytes of `group` after `at` tokens into the held pages
    /// of `dst`.
    fn copy(
        &mut self,
        owner: *mut core::ffi::c_void,
        group: u32,
        at: u32,
        dst: Part,
    ) -> Result<(), crate::Error>;
    /// The held pages of `src` into the owner's live `group` (the next prompt
    /// chunk starts at its position).
    fn restore(
        &mut self,
        owner: *mut core::ffi::c_void,
        group: u32,
        src: Part,
    ) -> Result<(), crate::Error>;
    /// Rows [0, rows) of every layer of `group` (numbered as in [`Copy`]) from
    /// page `src` into page `dst`.
    fn copy_rows(
        &mut self,
        owner: *mut core::ffi::c_void,
        group: u32,
        src: u32,
        dst: u32,
        rows: u32,
    ) -> Result<(), crate::Error>;
    /// Every copy queued for `owner` has completed, on every rank that runs
    /// it.
    fn fence(&mut self, owner: *mut core::ffi::c_void);
}

/// The store's references: one pool reference a page, however many nodes and
/// entries name it.
///
/// Upstream: `prompt_radix_parts.zig:66  pub const Holds`.
#[derive(Debug, Default)]
pub struct Holds {
    counts: HashMap<u32, u32>,
}

impl Holds {
    /// Room for `n` more pages, so the registrations after it cannot fail.
    ///
    /// Upstream: `prompt_radix_parts.zig:74  pub fn reserve`.
    ///
    /// # Errors
    /// The map's allocation refusal.
    pub fn reserve(&mut self, n: usize) -> Result<(), TryReserveError> {
        self.counts.try_reserve(n)
    }

    /// The store names a page a stream holds: its first name takes one pool
    /// reference.
    ///
    /// Upstream: `prompt_radix_parts.zig:79  pub fn shareAssumeCapacity`.
    pub fn share_assume_capacity(&mut self, pages: &mut dyn Pages, id: u32) {
        match self.counts.entry(id) {
            std::collections::hash_map::Entry::Occupied(mut o) => *o.get_mut() += 1,
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(1);
                pages.retain(id);
            }
        }
    }

    /// The store names a page it took itself (`Pages::hold`): that hold is its
    /// pool reference.
    ///
    /// Upstream: `prompt_radix_parts.zig:90  pub fn adoptHeldAssumeCapacity`.
    pub fn adopt_held_assume_capacity(&mut self, id: u32) {
        let old = self.counts.insert(id, 1);
        debug_assert!(old.is_none(), "a page just held is new to the store");
    }

    /// One name fewer; the last gives the pool reference back.
    ///
    /// Upstream: `prompt_radix_parts.zig:97  pub fn drop`.
    pub fn drop(&mut self, pages: &mut dyn Pages, id: u32) {
        let left = {
            let Some(slot) = self.counts.get_mut(&id) else {
                panic!("prompt cache: page {id} dropped while not held");
            };
            *slot -= 1;
            *slot
        };
        if left > 0 {
            return;
        }
        self.counts.remove(&id);
        pages.release(id);
    }

    /// Upstream: `prompt_radix_parts.zig:105  pub fn contains`.
    pub fn contains(&self, id: u32) -> bool {
        self.counts.contains_key(&id)
    }

    /// Distinct pages the store holds: what its page limit counts.
    ///
    /// Upstream: `prompt_radix_parts.zig:110  pub fn count`.
    pub fn count(&self) -> usize {
        self.counts.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pages whose holders are counted, as a pool's are.
    #[derive(Default)]
    struct Refs {
        refs: [u32; 8],
        calls: u32,
    }

    impl Pages for Refs {
        fn bytes(&self) -> u64 {
            1
        }
        fn retain(&mut self, id: u32) {
            self.refs[id as usize] += 1;
            self.calls += 1;
        }
        fn release(&mut self, id: u32) {
            self.refs[id as usize] -= 1;
            self.calls += 1;
        }
        fn holders(&self, id: u32) -> u32 {
            self.refs[id as usize]
        }
        fn available(&self) -> usize {
            0
        }
    }

    /// Mirrors `prompt_radix_parts_test.zig:33`: a page named twice holds one
    /// reference, given back on its last drop.
    #[test]
    fn a_page_named_twice_holds_one_reference_given_back_on_its_last_drop() {
        let mut r = Refs::default();
        r.refs[3] = 1; // a stream's page
        let mut h = Holds::default();
        h.reserve(2).unwrap();
        h.share_assume_capacity(&mut r, 3);
        h.share_assume_capacity(&mut r, 3); // a second entry names it
        assert_eq!(r.refs[3], 2);
        assert_eq!(h.count(), 1);
        h.drop(&mut r, 3);
        assert_eq!(r.refs[3], 2); // still named once
        h.drop(&mut r, 3);
        assert_eq!(r.refs[3], 1);
        assert_eq!(h.count(), 0);
        assert_eq!(r.calls, 2); // one retain, one release
    }

    /// Mirrors `prompt_radix_parts_test.zig:53`: a page the store held itself
    /// is its reference, released once.
    #[test]
    fn a_page_the_store_held_itself_is_its_reference_released_once() {
        let mut r = Refs::default();
        r.refs[5] = 1; // Pages::hold's reference
        let mut h = Holds::default();
        h.reserve(1).unwrap();
        h.adopt_held_assume_capacity(5);
        assert!(h.contains(5));
        assert_eq!(r.refs[5], 1); // no retain
        h.drop(&mut r, 5);
        assert_eq!(r.refs[5], 0);
    }

    /// Mirrors `prompt_radix_parts_test.zig:65`: one prefix group by default,
    /// a page-only store has no checkpoint.
    #[test]
    fn a_familys_groups_one_prefix_group_by_default_a_page_only_store_has_no_checkpoint() {
        let d = Groups::default();
        assert_eq!(d.prefix_count(), 1);
        assert!(!d.none());
        let two = Groups { prefix_rows: &[4, 4], legacy: false, ..Groups::default() };
        assert_eq!(two.prefix_count(), 2);
        assert!(two.none());
        let state = Groups {
            parts: &[PartSpec { kind: Kind::State, make: Make::Copied, rows: 0 }],
            legacy: false,
            ..Groups::default()
        };
        assert!(!state.none());
    }
}
