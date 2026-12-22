//! Split-rank eviction uses logical bytes; physical file sizes remain
//! available for disk headroom reporting.
//!
//! Port of `zig/src/sessions/disk_charge.zig` (21 lines).

use crate::session_disk::WriteSrc;
use crate::session_format::Head;

/// Why a reconciled file's charge could not be read.
///
/// Upstream: `error.MissingLogicalCharge`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingLogicalCharge,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MissingLogicalCharge")
    }
}

impl std::error::Error for Error {}

/// The logical bytes a park charges: the tokens' ids, the measured bounded
/// state, and each family's pages (split families a rank's share); the
/// physical size when no rank splits.
///
/// Upstream: `disk_charge.zig:6  pub fn charge`.
#[must_use]
pub fn charge(src: &WriteSrc<'_>, world: u32, physical: u64) -> u64 {
    if world <= 1 {
        return physical;
    }
    let mut bytes: u64 = src.ids.len() as u64 * 4 + src.measure;
    for f in src.families {
        let pages: u64 = u64::from(src.npages - src.first_page);
        bytes += pages * f.page_bytes(src.page)
            / u64::from(if f.split { world } else { 1 });
    }
    bytes
}

/// Logical bytes charged to a reconciled file on restart: matches the park
/// that wrote it.
///
/// Upstream: `disk_charge.zig:17  pub fn chargeHead`.
///
/// # Errors
/// [`Error::MissingLogicalCharge`] when a split world's file recorded none.
pub fn charge_head(head: &Head, physical: u64) -> Result<u64, Error> {
    if head.world <= 1 {
        return Ok(if head.charge > 0 { head.charge } else { physical });
    }
    if head.charge == 0 {
        return Err(Error::MissingLogicalCharge);
    }
    Ok(head.charge)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session_disk::Blob;
    use crate::session_pagestore::{Error as StoreError, PageStore};
    use crate::session_pool::Family;

    struct NoStore;

    impl PageStore for NoStore {
        fn read(&mut self, _fam: u32, _pages: &[u32], _dst: &mut [u8]) -> Result<(), StoreError> {
            Ok(())
        }
        fn write(&mut self, _fam: u32, _pages: &[u32], _src: &[u8]) -> Result<(), StoreError> {
            Ok(())
        }
        fn copy_page(&mut self, _fam: u32, _src: u32, _dst: u32) -> Result<(), StoreError> {
            Ok(())
        }
        fn fence(&mut self) -> Result<u64, StoreError> {
            Ok(0)
        }
        fn wait_fence(&mut self, _token: u64) -> Result<(), StoreError> {
            Ok(())
        }
        fn publish(&mut self) -> Result<(), StoreError> {
            Ok(())
        }
    }

    /// The port adds this walk (upstream has none): split families charge a
    /// rank's share, and a split file without a recorded charge refuses.
    #[test]
    fn split_families_charge_a_ranks_share_and_the_head_keeps_its_record() {
        let fams = [
            Family { name: "comp", ratio: 2, row_bytes: 584, split: true },
            Family { name: "ik", ratio: 2, row_bytes: 132, split: false },
        ];
        let page: u32 = 256;
        let page_bytes = |f: &Family| f.page_bytes(page);
        let mut store = NoStore;
        let src = WriteSrc {
            key: [0; 16],
            base: None,
            tag: 0,
            kind: 0,
            page,
            pos: 0,
            first_page: 2,
            npages: 6,
            ids: &[1, 2, 3],
            store: &mut store,
            fence: 0,
            families: &fams,
            pages: &[],
            blobs: &[Blob { name: "taps", bytes: &[0; 4] }],
            measure: 100,
        };
        assert_eq!(charge(&src, 1, 4096), 4096);
        let want = 3 * 4 + 100 + 4 * page_bytes(&fams[0]) / 2 + 4 * page_bytes(&fams[1]);
        assert_eq!(charge(&src, 2, 4096), want);
        let head = Head { world: 1, charge: 0, ..Head::default() };
        assert_eq!(charge_head(&head, 4096), Ok(4096));
        let kept = Head { world: 1, charge: 1234, ..Head::default() };
        assert_eq!(charge_head(&kept, 4096), Ok(1234));
        let split = Head { world: 2, charge: 0, ..Head::default() };
        assert_eq!(charge_head(&split, 4096), Err(Error::MissingLogicalCharge));
        let split = Head { world: 2, charge: 999, ..Head::default() };
        assert_eq!(charge_head(&split, 4096), Ok(999));
    }
}
