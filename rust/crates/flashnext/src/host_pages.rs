//! Host pages a row gather copies from: read in once each, so a cold gather's
//! faults are in flight together.
//!
//! Port of `zig/src/families/flashnext/host_pages.zig` (230 lines). The
//! kernel's `madvise` is an injected hook (the port's platform seam), so the
//! page-set arithmetic and the fallback policy are fully walked.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// MADV_POPULATE_READ (Linux 5.14+): map the pages read now
/// (host_pages.zig:7).
pub const POPULATE_READ: u32 = 22;
/// MADV_WILLNEED.
pub const WILLNEED: u32 = 3;
/// EINVAL.
pub const EINVAL: i32 = 22;

/// The page size the set counts in (Zig's `std.heap.pageSize`): 16 KiB on
/// Apple Silicon, 4 KiB elsewhere.
#[cfg(target_os = "macos")]
pub const PAGE: usize = 16 * 1024;
#[cfg(not(target_os = "macos"))]
pub const PAGE: usize = 4096;

/// One advice call's outcome (the raw `madvise` return).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Advised {
    Ok,
    Errno(i32),
}

/// The advice a warm makes: the kernel's `madvise` supplied by the platform
/// layer, or a test's stand-in for the same calls (host_pages.zig:10).
pub type Advise = Rc<dyn Fn(usize, usize, u32) -> Advised>;

/// Pages the set tracks at most: 2 MiB of bits, a 64 GiB table at 4 KiB
/// pages (host_pages.zig:20).
pub const MAX_PAGES: usize = 1 << 24;

/// One mapped array a gather reads, and the bit its first page holds
/// (host_pages.zig:23).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub base: usize,
    pub end: usize,
    pub first: u64,
}

/// Reads a gather's pages in before it copies them; a page asked for once
/// stays seen, so warm gathers make no call (host_pages.zig:26).
pub struct Warmer {
    /// The arrays the gather reads, in the order it warms them.
    pub regions: Vec<Region>,
    /// One bit a page of every region together.
    bits: Vec<AtomicUsize>,
    /// Only EINVAL switches it to MADV_WILLNEED for good.
    populate: Cell<bool>,
    /// The spans hold more than the cap: nothing is tracked, every gather
    /// asks for its pages.
    pub over: bool,
    /// The advice a warm makes.
    pub advise: Advise,
}

impl Warmer {
    /// Room for every page of `spans` (the arrays a gather reads).
    pub fn init(spans: &[&[u8]], advise: Advise) -> Warmer {
        Warmer::init_with(spans, MAX_PAGES, advise)
    }

    /// `init` over a table of up to `cap` pages: one past it keeps no bits
    /// and asks for every page each gather (host_pages.zig:45).
    pub fn init_with(spans: &[&[u8]], cap: usize, advise: Advise) -> Warmer {
        let mut w = Warmer {
            regions: Vec::with_capacity(spans.len()),
            bits: Vec::new(),
            populate: Cell::new(true),
            over: false,
            advise,
        };
        let mut pages: u64 = 0;
        for s in spans {
            let base = (s.as_ptr() as usize) & !(PAGE - 1);
            let end = s.as_ptr() as usize + s.len();
            w.regions.push(Region {
                base,
                end,
                first: pages,
            });
            pages += (end.div_ceil(PAGE) - base / PAGE) as u64;
        }
        // a table too large to track is still warmed: its rows are read
        // through the sizes, not the set
        if pages > cap as u64 {
            w.over = true;
            return w;
        }
        let words = (pages as usize).div_ceil(usize::BITS as usize);
        w.bits = (0..words).map(|_| AtomicUsize::new(0)).collect();
        w
    }

    /// `bytes`, part of region `i`, read in; an untracked set asks for every
    /// page again (host_pages.zig:75).
    pub fn warm(&mut self, i: usize, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let r = self.regions[i];
        let at = bytes.as_ptr() as usize;
        if at < r.base || at + bytes.len() > r.end {
            return;
        }
        let lo = r.first as usize + (at - r.base) / PAGE;
        let hi = r.first as usize + (at - r.base + bytes.len()).div_ceil(PAGE);
        if self.over {
            self.ask(r, lo, hi);
            return;
        }
        // one call each run of not-yet-asked pages
        let mut run: Option<usize> = None;
        for n in lo..hi {
            if !self.seen(n) {
                if run.is_none() {
                    run = Some(n);
                }
                continue;
            }
            if let Some(from) = run {
                self.ask(r, from, n);
            }
            run = None;
        }
        if let Some(from) = run {
            self.ask(r, from, hi);
        }
    }

    /// Whether page `n` was asked for before (a read only)
    /// (host_pages.zig:102).
    pub fn seen(&self, n: usize) -> bool {
        if self.over {
            return false;
        }
        let word = usize::BITS as usize;
        (self.bits[n / word].load(Ordering::Relaxed) >> (n % word)) & 1 != 0
    }

    /// Whether `bytes`, part of region `i`, holds a page no gather asked for
    /// yet (host_pages.zig:108).
    pub fn cold(&mut self, i: usize, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        if self.over {
            return true;
        }
        let r = self.regions[i];
        let at = bytes.as_ptr() as usize;
        if at < r.base || at + bytes.len() > r.end {
            return false;
        }
        let lo = r.first as usize + (at - r.base) / PAGE;
        let hi = r.first as usize + (at - r.base + bytes.len()).div_ceil(PAGE);
        (lo..hi).any(|n| !self.seen(n))
    }

    /// Pages `[lo, hi)` of `r`, as one call over their bytes
    /// (host_pages.zig:121).
    fn ask(&self, r: Region, lo: usize, hi: usize) {
        let word = usize::BITS as usize;
        if !self.over {
            for n in lo..hi {
                let bit = 1usize << (n % word);
                let _ = self.bits[n / word].fetch_or(bit, Ordering::AcqRel);
            }
        }
        let at = r.base + (lo - r.first as usize) * PAGE;
        let len = (hi - lo) * PAGE;
        if self.populate.get() {
            match (self.advise)(at, len, POPULATE_READ) {
                Advised::Ok => return,
                // only EINVAL is a kernel without the advice: another error
                // passes, and the bytes are read either way
                Advised::Errno(EINVAL) => self.populate.set(false),
                Advised::Errno(_) => return,
            }
        }
        let _ = (self.advise)(at, len, WILLNEED);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Page-aligned bytes, the size the tests give them.
    #[cfg(target_os = "macos")]
    #[repr(align(16384))]
    struct Aligned([u8; 4 * PAGE]);
    #[cfg(not(target_os = "macos"))]
    #[repr(align(4096))]
    struct Aligned([u8; 4 * PAGE]);

    fn counting(fail: Option<i32>) -> (Advise, Rc<Cell<u32>>) {
        let calls = Rc::new(Cell::new(0u32));
        let c = calls.clone();
        let hook: Advise = Rc::new(move |_, _, _| {
            c.set(c.get() + 1);
            match fail {
                Some(e) => Advised::Errno(e),
                None => Advised::Ok,
            }
        });
        (hook, calls)
    }

    /// Upstream's first walk (host_pages.zig:150): a region's pages are asked
    /// for once and the bytes are unchanged.
    #[test]
    fn a_regions_pages_are_asked_for_once() {
        let mut bytes = Aligned([0u8; 4 * PAGE]);
        for (i, b) in bytes.0.iter_mut().enumerate() {
            *b = (i * 11 + 5) as u8;
        }
        let want = bytes.0[..256].to_vec();
        let (hook, calls) = counting(None);
        let mut w = Warmer::init(&[&bytes.0, &bytes.0[0..0]], hook);
        assert_eq!(w.bits.len(), 1);
        let hot = &bytes.0[1..2 * PAGE - 7];
        w.warm(0, hot);
        assert_eq!(calls.get(), 1);
        for word in &w.bits {
            assert_eq!(word.load(Ordering::Acquire), 3);
        }
        w.warm(0, hot);
        w.warm(0, &hot[3..]);
        w.warm(1, b"not this region");
        w.warm(0, &[]);
        assert_eq!(calls.get(), 1);
        for word in &w.bits {
            assert_eq!(word.load(Ordering::Acquire), 3);
        }
        assert_eq!(want, bytes.0[..256]);
    }

    /// Upstream's second walk (host_pages.zig:176): only EINVAL takes the
    /// WILLNEED path for good, and a failure asks for no page twice.
    #[test]
    fn only_einval_switches_to_willneed() {
        let mut bytes = Aligned([0u8; 4 * PAGE]);
        for (i, b) in bytes.0.iter_mut().enumerate() {
            *b = (i * 17 + 1) as u8;
        }
        for fail in [Some(11), Some(EINVAL)] {
            let want = bytes.0.to_vec();
            let (hook, calls) = counting(fail);
            let mut w = Warmer::init(&[&bytes.0], hook);
            w.warm(0, &bytes.0[..PAGE]);
            w.warm(0, &bytes.0[PAGE..2 * PAGE]);
            w.warm(0, &bytes.0[PAGE..2 * PAGE]);
            if fail == Some(11) {
                // each fresh page still asks for its advice
                assert_eq!(calls.get(), 2);
            } else {
                // the first page took the advice and the fallback; later
                // pages the fallback alone
                assert_eq!(calls.get(), 3);
                assert!(!w.populate.get());
            }
            assert_eq!(want, bytes.0);
        }
    }

    /// Upstream's third walk (host_pages.zig:205): a range off its region's
    /// bytes is left alone.
    #[test]
    fn a_range_off_its_region_is_left_alone() {
        let other = [7u8; 64];
        let (hook, _) = counting(None);
        let mut w = Warmer::init(&[&other[0..16]], hook);
        w.warm(0, &other[0..64]);
        for word in &w.bits {
            assert_eq!(word.load(Ordering::Acquire), 0);
        }
    }

    /// Upstream's fourth walk (host_pages.zig:214): a set past its cap keeps
    /// no bits, every range is warm-gathering, and the bytes survive.
    #[test]
    fn a_set_past_its_cap_keeps_no_bits() {
        let mut bytes = Aligned([0u8; 4 * PAGE]);
        for (i, b) in bytes.0.iter_mut().enumerate() {
            *b = (i * 13 + 3) as u8;
        }
        let want = bytes.0[..64].to_vec();
        let (hook, _) = counting(None);
        let mut w = Warmer::init_with(&[&bytes.0], 3, hook);
        assert!(w.over);
        assert_eq!(w.bits.len(), 0);
        assert!(w.cold(0, &bytes.0[..16]));
        w.warm(0, &bytes.0[..16]);
        assert!(w.cold(0, &bytes.0[..16]));
        assert_eq!(want, bytes.0[..64]);
    }
}
