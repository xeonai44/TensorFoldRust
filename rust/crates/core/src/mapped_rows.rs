//! Rows a lookup will read from a mapped table, advised to the OS first
//! (MADV_WILLNEED) so their page-ins overlap.
//!
//! Port of `zig/src/core/mapped_rows.zig` (62 lines). The kernel call is the
//! platform layer's, injected as `Advise` like `flashnext`'s `host_pages`,
//! because the port keeps `unsafe` out of this module.

/// One run of whole pages, [lo, hi) as addresses.
///
/// Upstream: `mapped_rows.zig:6  pub const Range`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub lo: usize,
    pub hi: usize,
}

/// The page size the rows are rounded to (Zig's `std.heap.pageSize`): 16 KiB
/// on Apple Silicon, 4 KiB elsewhere.
#[cfg(target_os = "macos")]
pub const PAGE: usize = 16 * 1024;
#[cfg(not(target_os = "macos"))]
pub const PAGE: usize = 4096;

/// Whether this platform can advise at all (macOS and Linux upstream).
///
/// Upstream: `mapped_rows.zig:17  willNeed`'s platform check.
pub const CAN_ADVISE: bool = cfg!(any(target_os = "macos", target_os = "linux"));

/// The call that gives the advice over one range: the kernel's `madvise` by
/// default (the platform layer supplies it), a test's recorder in its place.
///
/// Upstream: `mapped_rows.zig:10  pub const Advise`.
pub struct Advise<'a> {
    pub call: &'a dyn Fn(usize, usize),
}

/// The pages of the rows a window will read: collected before the first
/// read, then advised once each in address order.
///
/// Upstream: `mapped_rows.zig:23  pub const Ahead`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ahead {
    pub ranges: Vec<Range>,
}

impl Ahead {
    /// Adds the whole pages holding `row`, bytes of a mapped tensor.
    ///
    /// Upstream: `mapped_rows.zig:30  pub fn add`.
    pub fn add(&mut self, row: &[u8]) {
        if row.is_empty() {
            return;
        }
        let at = row.as_ptr() as usize;
        self.ranges.push(Range {
            lo: at & !(PAGE - 1),
            hi: (at + row.len() + PAGE - 1) & !(PAGE - 1),
        });
    }

    /// The added pages as sorted runs, overlapping and touching runs joined:
    /// every page once.
    ///
    /// Upstream: `mapped_rows.zig:38  pub fn merged`.
    pub fn merged(&mut self) -> &[Range] {
        self.ranges.sort_by_key(|r| r.lo);
        let mut n = 0;
        for i in 0..self.ranges.len() {
            let r = self.ranges[i];
            if n > 0 && r.lo <= self.ranges[n - 1].hi {
                self.ranges[n - 1].hi = self.ranges[n - 1].hi.max(r.hi);
                continue;
            }
            self.ranges[n] = r;
            n += 1;
        }
        self.ranges.truncate(n);
        &self.ranges
    }

    /// Advises every page added since the last send, then forgets them.
    ///
    /// Upstream: `mapped_rows.zig:55  pub fn send`.
    pub fn send(&mut self, advise: &Advise<'_>) {
        for r in self.merged() {
            (advise.call)(r.lo, r.hi - r.lo);
        }
        self.ranges.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// Upstream has no walk; this one pins the page rounding, the run joining
    /// and that a send forgets.
    #[test]
    fn rows_merge_into_page_runs_and_send_once() {
        let data = vec![0u8; 3 * PAGE + 128];
        let base = data.as_ptr() as usize & !(PAGE - 1);
        let mut ahead = Ahead::default();
        ahead.add(&[]);
        assert!(ahead.ranges.is_empty());
        ahead.add(&data[10..20]);
        ahead.add(&data[12..40]);
        ahead.add(&data[PAGE + 1..PAGE + 2]);
        ahead.add(&data[3 * PAGE..3 * PAGE + 64]);
        let merged = ahead.merged().to_vec();
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].lo, base);
        assert_eq!(merged[0].hi, base + 2 * PAGE);
        assert_eq!(merged[1].lo, base + 3 * PAGE);
        assert_eq!(merged[1].hi, base + 4 * PAGE);

        let calls = RefCell::new(Vec::new());
        let advise = Advise {
            call: &|lo, len| calls.borrow_mut().push((lo, len)),
        };
        ahead.send(&advise);
        assert_eq!(*calls.borrow(), [(base, 2 * PAGE), (base + 3 * PAGE, PAGE)]);
        assert!(ahead.ranges.is_empty());
    }
}
