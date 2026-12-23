//! What the session store asks of its paged radix tree (ADRs 074-075).
//!
//! Port of the `s.tree` calls in `zig/src/core/prompt_radix.zig`'s
//! `keep`/`keepPartsInner` -- the surface the Store drives. `tensorfold-lanes`
//! implements it for its tree.

use crate::session_pagestore::PageStore;

/// A tree counter the store bumps.
///
/// Upstream: the `t.counts` fields of `prompt_radix.zig`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Count {
    Kept,
    Refused,
    Failed,
}

/// The store's view of its paged radix tree (ADR-074).
///
/// Upstream: the `s.tree` calls of `prompt_radix.zig:469` `keep` and
/// `:479` `keepPartsInner`.
pub trait Radix {
    /// The family page store the tree holds pages in.
    fn pages(&mut self) -> &mut dyn PageStore;
    /// The root's node id.
    fn root(&self) -> u32;
    /// The longest held page prefix of `tokens` (`np` whole pages), its ids
    /// into `path` when given; the deepest node into `last`.
    fn held_prefix(
        &mut self,
        tokens: &[u32],
        np: usize,
        path: Option<&mut [u32]>,
        last: &mut Option<u32>,
    ) -> usize;
    /// Puts `mine` (page-major) under `tokens`, its ids into `path`; the
    /// deepest node.
    fn insert(&mut self, tokens: &[u32], mine: &[u32], path: &mut [u32]) -> u32;
    /// Marks a node used now.
    fn touch(&mut self, n: u32);
    /// The pages the tree holds.
    fn held_pages(&self) -> usize;
    /// The snapshots the tree holds.
    fn snaps(&self) -> usize;
    /// One more snapshot counted.
    fn add_snap(&mut self);
    /// A counter bumped.
    fn count(&mut self, which: Count, by: i64);
    /// Evicts the state at pool page `id`.
    fn evict_at(&mut self, id: u32);
    /// Evicts one leaf; false when none.
    fn evict_leaf(&mut self) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session_pagestore::Error;

    #[derive(Default)]
    struct NoPages;

    impl PageStore for NoPages {
        fn read(&mut self, _fam: u32, _pages: &[u32], _dst: &mut [u8]) -> Result<(), Error> {
            Ok(())
        }
        fn write(&mut self, _fam: u32, _pages: &[u32], _src: &[u8]) -> Result<(), Error> {
            Ok(())
        }
        fn copy_page(&mut self, _fam: u32, _src: u32, _dst: u32) -> Result<(), Error> {
            Ok(())
        }
        fn fence(&mut self) -> Result<u64, Error> {
            Ok(0)
        }
        fn wait_fence(&mut self, _token: u64) -> Result<(), Error> {
            Ok(())
        }
        fn publish(&mut self) -> Result<(), Error> {
            Ok(())
        }
    }

    #[derive(Default)]
    struct Fake {
        pages: NoPages,
        touched: Vec<u32>,
        snaps: usize,
        counts: [i64; 3],
    }

    impl Radix for Fake {
        fn pages(&mut self) -> &mut dyn PageStore {
            &mut self.pages
        }
        fn root(&self) -> u32 {
            0
        }
        fn held_prefix(
            &mut self,
            _tokens: &[u32],
            _np: usize,
            _path: Option<&mut [u32]>,
            last: &mut Option<u32>,
        ) -> usize {
            *last = None;
            0
        }
        fn insert(&mut self, _tokens: &[u32], _mine: &[u32], _path: &mut [u32]) -> u32 {
            1
        }
        fn touch(&mut self, n: u32) {
            self.touched.push(n);
        }
        fn held_pages(&self) -> usize {
            0
        }
        fn snaps(&self) -> usize {
            self.snaps
        }
        fn add_snap(&mut self) {
            self.snaps += 1;
        }
        fn count(&mut self, which: Count, by: i64) {
            self.counts[which as usize] += by;
        }
        fn evict_at(&mut self, _id: u32) {}
        fn evict_leaf(&mut self) -> bool {
            false
        }
    }

    /// The port adds this walk: the seam is object-safe and a store drives it
    /// through the box.
    #[test]
    fn the_seam_is_object_safe_and_counts() {
        let mut r: Box<dyn Radix> = Box::new(Fake::default());
        let mut last = None;
        assert_eq!(r.held_prefix(&[1, 2, 3, 4], 1, None, &mut last), 0);
        assert_eq!(r.root(), 0);
        r.touch(3);
        r.add_snap();
        r.count(Count::Kept, 1);
        r.count(Count::Refused, 2);
        assert_eq!(r.snaps(), 1);
        assert_eq!(r.held_pages(), 0);
        assert!(!r.evict_leaf());
        let mut path = [0u32; 1];
        assert_eq!(r.insert(&[1, 2, 3, 4], &[7], &mut path), 1);
        assert_eq!(r.pages().fence(), Ok(0));
    }
}
