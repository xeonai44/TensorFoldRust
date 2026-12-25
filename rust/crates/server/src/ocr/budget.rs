//! A request's page budget and image-encode budget (docs/api.md OCR: Pages
//! and budgets).
//!
//! Port of `zig/src/server/ocr/budget.zig` (64 lines).

use super::types::{Class, Fault, Faulted, StepError};

/// The most images one request may encode.
///
/// Upstream: `budget.zig:6  pub const max_count`.
pub const MAX_COUNT: u32 = 256;
/// The encoded bytes every request may hold, and what each selected page adds.
///
/// Upstream: `budget.zig:8  pub const base_bytes`.
pub const BASE_BYTES: u64 = 16 << 20;
/// Upstream: `budget.zig:9  pub const page_bytes`.
pub const PAGE_BYTES: u64 = 2 << 20;
/// Encoded pixels may reach this many times the request's page pixels.
///
/// Upstream: `budget.zig:11  pub const pixel_factor`.
pub const PIXEL_FACTOR: u64 = 4;
/// The unreadable-page reason for any encode limit.
///
/// Upstream: `budget.zig:13  pub const over_message`.
pub const OVER_MESSAGE: &str = "too many image regions";

/// Pages a request may still read: images count 1 each, PDF pages as
/// selected.
///
/// Upstream: `budget.zig:16  pub const Pages`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pages {
    pub left: u32,
}

impl Pages {
    /// `TENSORFOLD_MAX_PDF_PAGES` (default and ceiling 16);
    /// `--vision-max-images` does not apply.
    ///
    /// Upstream: `budget.zig:20  pub fn init`.
    pub fn init() -> Pages {
        Pages {
            left: crate::pdf::max_pages_limit(0),
        }
    }

    /// Takes `n` pages; false, and nothing taken, when fewer than `n` are
    /// left.
    ///
    /// Upstream: `budget.zig:25  pub fn take`.
    pub fn take(&mut self, n: u32) -> bool {
        if n > self.left {
            return false;
        }
        self.left -= n;
        true
    }
}

/// The crops and visualisations a request has encoded, against its limits.
///
/// Upstream: `budget.zig:33  pub const Encodes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Encodes {
    pub count: u32,
    pub pixels: u64,
    pub bytes: u64,
    pub limit_pixels: u64,
    pub max_bytes: u64,
}

impl Encodes {
    /// The budget of a request of `pages` pages holding `page_pixels`
    /// pixels in all.
    ///
    /// Upstream: `budget.zig:41  pub fn init`.
    pub fn init(page_pixels: u64, pages: usize) -> Encodes {
        Encodes {
            count: 0,
            pixels: 0,
            bytes: 0,
            limit_pixels: page_pixels.saturating_mul(PIXEL_FACTOR),
            max_bytes: BASE_BYTES.saturating_add((pages as u64).saturating_mul(PAGE_BYTES)),
        }
    }

    /// Reserves one `w` x `h` encode; faults unreadable when it would pass
    /// the count or pixel limit.
    ///
    /// Upstream: `budget.zig:46  pub fn before`.
    ///
    /// # Errors
    /// [`StepError::Faulted`] with `fault` filled.
    pub fn before(&mut self, fault: &mut Fault, w: u32, h: u32) -> Result<(), StepError> {
        let px = u64::from(w) * u64::from(h);
        if self.count + 1 > MAX_COUNT || self.pixels.saturating_add(px) > self.limit_pixels {
            return over(fault);
        }
        self.count += 1;
        self.pixels += px;
        Ok(())
    }

    /// Counts one finished encode of `bytes_len` bytes; faults unreadable
    /// once the total passes `max_bytes`.
    ///
    /// Upstream: `budget.zig:57  pub fn after`.
    ///
    /// # Errors
    /// [`StepError::Faulted`] with `fault` filled.
    pub fn after(&mut self, fault: &mut Fault, bytes_len: usize) -> Result<(), StepError> {
        self.bytes += bytes_len as u64;
        if self.bytes > self.max_bytes {
            return over(fault);
        }
        Ok(())
    }
}

fn over(fault: &mut Fault) -> Result<(), StepError> {
    fault.class = Class::Unreadable;
    fault.message = OVER_MESSAGE.to_string();
    fault.loc.clear();
    fault.retry_after = None;
    Err(StepError::Faulted(Faulted))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_default_to_at_most_16_and_take_only_what_is_left() {
        // upstream budget_test.zig:10
        let p = Pages::init();
        assert!(p.left >= 1 && p.left <= 16);
        let mut q = Pages { left: 3 };
        assert!(q.take(2));
        assert!(!q.take(2));
        assert_eq!(q.left, 1);
        assert!(q.take(1));
        assert!(!q.take(1));
    }

    #[test]
    fn the_257th_encode_faults_before_it_runs() {
        // upstream budget_test.zig:22
        let mut fault = Fault::default();
        let mut e = Encodes::init(1 << 30, 1);
        for _ in 0..256 {
            e.before(&mut fault, 1, 1).unwrap();
        }
        assert!(matches!(
            e.before(&mut fault, 1, 1),
            Err(StepError::Faulted(Faulted))
        ));
        assert_eq!(fault.class, Class::Unreadable);
        assert_eq!(fault.message, "too many image regions");
        assert_eq!(e.count, 256);
    }

    #[test]
    fn encoded_pixels_stop_at_4x_the_requests_page_pixels() {
        // upstream budget_test.zig:36
        let mut fault = Fault::default();
        let mut e = Encodes::init(100 * 100, 1);
        assert_eq!(e.limit_pixels, 40_000);
        e.before(&mut fault, 100, 300).unwrap();
        e.before(&mut fault, 100, 100).unwrap();
        assert!(matches!(
            e.before(&mut fault, 1, 1),
            Err(StepError::Faulted(Faulted))
        ));
        assert_eq!(fault.class, Class::Unreadable);
        assert_eq!(e.pixels, 40_000);
        assert_eq!(e.count, 2);
    }

    #[test]
    fn encoded_bytes_fault_after_the_encode_that_passes_16_mib_and_2_mib_a_page() {
        // upstream budget_test.zig:49
        for (pages, max_bytes) in [(1usize, 18u64 << 20), (16, 48 << 20)] {
            let mut fault = Fault::default();
            let mut e = Encodes::init(1 << 30, pages);
            assert_eq!(e.max_bytes, max_bytes);
            e.after(&mut fault, (max_bytes - 1) as usize).unwrap();
            e.after(&mut fault, 1).unwrap();
            assert!(matches!(
                e.after(&mut fault, 1),
                Err(StepError::Faulted(Faulted))
            ));
            assert_eq!(fault.class, Class::Unreadable);
            assert_eq!(fault.message, "too many image regions");
        }
    }
}
