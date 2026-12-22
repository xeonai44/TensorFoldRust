//! Where a restore puts rows: per family, the family-tensor page of each of
//! the slot's logical pages.
//!
//! Port of `zig/src/sessions/disk_pages.zig` (30 lines).

use crate::session_pagestore::PageStore;
use crate::session_pool::{span, Family, MAX_WORLD};

/// Where a restore puts rows: per family, the family-tensor page of each of the
/// slot's logical pages.
///
/// Upstream: `disk_pages.zig:6  pub const ReadSink` (its `store` value is the
/// port's trait object).
pub struct ReadSink<'a> {
    pub store: &'a mut dyn PageStore,
    pub families: &'a [Family<'a>],
    pub page: u32,
    pub world: u32,
    pub rank: u32,
    /// Per family: family-tensor pages for logical pages [0, npages).
    pub pages: &'a [&'a [u32]],
}

/// Owned (this rank's) logical pages of family f in [first, k): the file's index
/// of logical page k.
///
/// Upstream: `disk_pages.zig:18  pub fn ownedIn`.
#[must_use]
pub fn owned_in(f: Family<'_>, sink: &ReadSink<'_>, first: u32, k: u32) -> u32 {
    if !(f.split && sink.world > 1) {
        return k - first;
    }
    let mut by = [0u32; MAX_WORLD];
    span(first, k, sink.world, &mut by);
    by[sink.rank as usize]
}

/// The logical page of a family's j-th stored page of a file that starts at
/// first.
///
/// Upstream: `disk_pages.zig:26  pub fn logicalOf`.
#[must_use]
pub fn logical_of(f: Family<'_>, sink: &ReadSink<'_>, first: u32, j: u32) -> u32 {
    if !(f.split && sink.world > 1) {
        return first + j;
    }
    let w = sink.world;
    // the first owned logical page at or after first
    let r0 = first + (sink.rank + w - first % w) % w;
    r0 + j * w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session_pagestore::Error;

    struct NoStore;

    impl PageStore for NoStore {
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

    /// The port adds this walk (upstream's rides the unported disk tests): a
    /// split family keeps only this rank's pages; an unsplit one keeps every
    /// page.
    #[test]
    fn a_split_family_keeps_this_ranks_pages_only() {
        let fams = [
            Family { name: "comp", ratio: 2, row_bytes: 8, split: true },
            Family { name: "ik", ratio: 2, row_bytes: 4, split: false },
        ];
        let mut store = NoStore;
        let sink = ReadSink {
            store: &mut store,
            families: &fams,
            page: 256,
            world: 4,
            rank: 2,
            pages: &[],
        };
        // world 4, rank 2: pages 2 and 6 of [0, 8)
        assert_eq!(owned_in(fams[0], &sink, 0, 8), 2);
        assert_eq!(owned_in(fams[1], &sink, 0, 8), 8);
        assert_eq!(logical_of(fams[0], &sink, 0, 0), 2);
        assert_eq!(logical_of(fams[0], &sink, 0, 1), 6);
        assert_eq!(logical_of(fams[0], &sink, 3, 0), 6);
        assert_eq!(logical_of(fams[1], &sink, 5, 0), 5);
        // a single-rank pool is every page for both
        let one = ReadSink { world: 1, rank: 0, ..sink };
        assert_eq!(owned_in(fams[0], &one, 3, 7), 4);
        assert_eq!(logical_of(fams[0], &one, 3, 4), 7);
    }
}
