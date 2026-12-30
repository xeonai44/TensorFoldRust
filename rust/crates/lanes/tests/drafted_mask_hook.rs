//! Drafted's first masked draw: the target's hook where it has one, and none
//! where it has none.
//!
//! Port of `zig/src/core/lanes/drafted_mask_hook_test.zig` (43 lines; 1 walk).
//! Labelled adaptation: Zig copies the target's vtable and toggles slots; Rust
//! traits express optional slots as `has_*` capability queries, so a `Shaped`
//! delegating backend flips `has_first_masked`/`has_fill_step`/
//! `has_cancel_prefill`/`has_features` and the wrapper's `first_rows`.

mod harness;

use tensorfold_lanes::backend::{
    Backend, DraftRequest, Feed, Verified, Window,
};
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::stream::Stream;
use tensorfold_lanes::Error;

/// The fake target with the optional slots' presence flags chosen by the walk.
struct Shaped {
    inner: Fake,
    masks: bool,
    steps: bool,
    cancels: bool,
}

impl Backend for Shaped {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.inner.prefill(s)
    }
    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        self.inner.first(s, position)
    }
    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        self.inner.queue(s, feed, position)
    }
    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.inner.read(handle)
    }
    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        self.inner.verify(windows, out)
    }
    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.inner.keep(windows, paths)
    }
    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.inner.draft(requests)
    }
    fn release(&mut self, s: *mut Stream<'_>) {
        self.inner.release(s)
    }
    fn has_features(&self) -> bool {
        self.inner.has_features()
    }
    fn reports_fill(&self) -> bool {
        self.inner.reports_fill()
    }
    fn has_first_masked(&self) -> bool {
        self.masks
    }
    fn has_fill_step(&self) -> bool {
        self.steps
    }
    fn has_cancel_prefill(&self) -> bool {
        self.cancels
    }
}

/// Upstream: `drafted_mask_hook_test.zig:17  test "drafted mask hook: the
/// wrapped first_masked is null exactly where the target's is, in every vtable
/// shape"`.
#[test]
fn drafted_mask_hook_the_wrapped_first_masked_is_null_exactly_where_the_targets_is_in_every_shape() {
    for shape in 0..8usize {
        for masks in [false, true] {
            let steps = shape & 1 != 0;
            let cancels = shape & 2 != 0;
            let rows = shape & 4 != 0;
            let shaped = Shaped {
                inner: Fake::new(),
                masks,
                steps,
                cancels,
            };
            let head = harness::FakeDrafter::default();
            let mut wrapped = Drafted::init(Box::new(shaped), Box::new(head)).unwrap();
            wrapped.first_rows = rows;
            assert_eq!(masks, wrapped.has_first_masked()); // a null hook stays null: no false grammar offer
            assert_eq!(steps, wrapped.has_fill_step()); // every other shape flag as before
            assert_eq!(steps, wrapped.reports_fill());
            assert_eq!(cancels, wrapped.has_cancel_prefill());
            assert_eq!(rows, wrapped.has_first_row());
        }
    }
}
