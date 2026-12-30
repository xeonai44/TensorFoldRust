#![allow(dead_code)]

//! Host-test seams shared by the ported lanes pricing/planning suites
//! (`granted_reservation_test.zig`, `shared_head_price_test.zig`,
//! `shared_price_8_test.zig`, `shared_warmup_test.zig`).
//!
//! `HookedFake` is the safe stand-in for upstream's vtable-copy wrappers over
//! `fake.Fake`: it forwards every `Backend` method to a shared `Fake` and lets
//! a single test intercept `draft`, inspect `verify` after the fake counted
//! its rows, or supply the optional `probabilities` slot. Also provides the
//! `noCopy` probe and a default `Plan` builder for the walks.

use std::cell::RefCell;
use std::rc::Rc;

use tensorfold_lanes::Error;
use tensorfold_lanes::backend::{
    Backend, DecideError, DraftRequest, Features, Feed, Piece, PoolStats, SwapHandle, Verified,
    Window,
};
use tensorfold_lanes::depth::{Probe, Who};
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::stream::Stream;
use tensorfold_lanes::windows::{Kind, Plan};

/// Upstream's `noCopy` probe callback: never a copy ahead.
///
/// # Safety
/// The probe callback contract (`depth::Probe`): `ptr` is the caller's opaque
/// context and `who` a live Who for the call; this probe reads neither.
pub unsafe fn no_copy(_ptr: *mut core::ffi::c_void, _who: *mut Who) -> bool {
    false
}

/// A probe using [`no_copy`] with no context.
pub fn no_copy_probe() -> Probe {
    Probe {
        ptr: std::ptr::null_mut(),
        copy: no_copy,
    }
}

/// A default `Plan` for a stream at `position` with `kind`.
pub fn plan<'s>(stream: *mut Stream<'s>, position: u64, kind: Kind) -> Plan<'s> {
    Plan {
        stream,
        position,
        kind,
        held: 0,
        cost_probe_rows: None,
        probe_rows: None,
        tokens: &[],
        forced: &[],
        parents: None,
        branch_from: 0,
        tried: false,
        recalled: false,
        lanes: None,
        masks: &[],
        context_copy: false,
        copy_trusted: true,
        deferred_copy: &[],
        grammar_from: 0,
        graft_recalled: &[],
    }
}

/// `verify` observer called after the fake ran the windows: `(windows, last_rows)`.
pub type VerifyAfterHook = Box<dyn for<'a> FnMut(&[Window<'a>], usize)>;
/// `draft` override that performs the inner draft itself (`(inner, requests)`).
pub type DraftOverride =
    Box<dyn for<'a, 'b> FnMut(&Rc<RefCell<Fake>>, &[DraftRequest<'a, 'b>]) -> Result<(), Error>>;
/// Optional `probabilities` slice override.
pub type ProbabilitiesOverride =
    Box<dyn for<'a> FnMut(*mut Stream<'a>, &mut [f64]) -> Result<bool, Error>>;

/// A fake target over shared state with optional test hooks (upstream copies
/// the fake's vtable and patches individual slots).
pub struct HookedFake {
    pub inner: Rc<RefCell<Fake>>,
    pub verify_after: Option<VerifyAfterHook>,
    pub draft_hook: Option<DraftOverride>,
    pub probabilities: Option<ProbabilitiesOverride>,
}

impl HookedFake {
    /// A wrapper around a fresh fake.
    pub fn new() -> HookedFake {
        HookedFake {
            inner: Rc::new(RefCell::new(Fake::new())),
            verify_after: None,
            draft_hook: None,
            probabilities: None,
        }
    }

    /// A wrapper around an existing shared fake.
    pub fn with_fake(fake: Rc<RefCell<Fake>>) -> HookedFake {
        HookedFake {
            inner: fake,
            verify_after: None,
            draft_hook: None,
            probabilities: None,
        }
    }
}

impl Backend for HookedFake {
    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        match &mut self.draft_hook {
            Some(hook) => hook(&self.inner, requests),
            None => self.inner.borrow_mut().draft(requests),
        }
    }
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.inner.borrow_mut().prefill(s)
    }

    fn first_masked(
        &mut self,
        s: *mut Stream<'_>,
        position: u64,
        mask: &[u32],
    ) -> Result<u64, Error> {
        self.inner.borrow_mut().first_masked(s, position, mask)
    }

    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.inner.borrow_mut().read(handle)
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.inner.borrow_mut().keep(windows, paths)
    }

    fn proposal_draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.inner.borrow_mut().proposal_draft(requests)
    }

    fn clear_proposals(&mut self, s: *mut Stream<'_>) {
        self.inner.borrow_mut().clear_proposals(s);
    }

    fn reports_fill(&self) -> bool {
        self.inner.borrow().reports_fill()
    }

    fn first_before_draft(&self) -> bool {
        self.inner.borrow().first_before_draft()
    }

    fn defer_lone_draft(&self) -> bool {
        self.inner.borrow().defer_lone_draft()
    }

    fn keep_full_lone(&self) -> bool {
        self.inner.borrow().keep_full_lone()
    }

    fn penalties(&self) -> bool {
        self.inner.borrow().penalties()
    }

    fn warm_images(&self) -> bool {
        self.inner.borrow().warm_images()
    }

    fn has_prepare_features(&self) -> bool {
        self.inner.borrow().has_prepare_features()
    }

    fn has_features(&self) -> bool {
        self.inner.borrow().has_features()
    }

    fn has_cancel_prefill(&self) -> bool {
        self.inner.borrow().has_cancel_prefill()
    }

    fn has_prefill_many(&self) -> bool {
        self.inner.borrow().has_prefill_many()
    }

    fn has_proposal_draft(&self) -> bool {
        self.inner.borrow().has_proposal_draft()
    }

    fn has_unspeculate(&self) -> bool {
        self.inner.borrow().has_unspeculate()
    }

    fn has_probabilities(&self) -> bool {
        self.probabilities.is_some() || self.inner.borrow().has_probabilities()
    }

    fn has_tree(&self) -> bool {
        self.inner.borrow().has_tree()
    }

    fn has_alternatives(&self) -> bool {
        self.inner.borrow().has_alternatives()
    }

    fn has_first_row(&self) -> bool {
        self.inner.borrow().has_first_row()
    }

    fn has_first_masked(&self) -> bool {
        self.inner.borrow().has_first_masked()
    }

    fn has_held(&self) -> bool {
        self.inner.borrow().has_held()
    }

    fn has_fill_step(&self) -> bool {
        self.inner.borrow().has_fill_step()
    }

    fn chunk_invariant(&self) -> bool {
        self.inner.borrow().chunk_invariant()
    }

    fn unspeculate(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.inner.borrow_mut().unspeculate(s)
    }

    fn probabilities(&mut self, s: *mut Stream<'_>, out: &mut [f64]) -> Result<bool, Error> {
        match &mut self.probabilities {
            Some(hook) => hook(s, out),
            None => self.inner.borrow_mut().probabilities(s, out),
        }
    }

    fn tree(&mut self, s: *mut Stream<'_>) -> Result<Option<tensorfold_lanes::Held>, Error> {
        self.inner.borrow_mut().tree(s)
    }

    fn alternatives(
        &mut self,
        s: *mut Stream<'_>,
        out: &mut [tensorfold_lanes::backend::Alternative],
    ) -> Result<usize, Error> {
        self.inner.borrow_mut().alternatives(s, out)
    }

    fn prepare_features(&mut self, taps: &[u32]) -> Result<(), Error> {
        self.inner.borrow_mut().prepare_features(taps)
    }

    fn features(
        &mut self,
        s: *mut Stream<'_>,
        taps: &[u32],
        start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        self.inner.borrow_mut().features(s, taps, start, count)
    }

    fn first_row(&mut self, s: *mut Stream<'_>) -> Result<tensorfold_engine::LogprobRow, Error> {
        self.inner.borrow_mut().first_row(s)
    }

    fn has_grow(&self) -> bool {
        self.inner.borrow().has_grow()
    }

    fn has_pieces_run(&self) -> bool {
        self.inner.borrow().has_pieces_run()
    }

    fn has_finals(&self) -> bool {
        self.inner.borrow().has_finals()
    }

    fn has_pieces(&self) -> bool {
        self.inner.borrow().has_pieces()
    }

    fn has_join(&self) -> bool {
        self.inner.borrow().has_join()
    }

    fn begin(&mut self, s: *mut Stream<'_>) -> Result<tensorfold_lanes::backend::Begun, Error> {
        self.inner.borrow_mut().begin(s)
    }

    fn piece(&mut self, s: *mut Stream<'_>, start: u64, end: u64, save: bool) -> Result<(), Error> {
        self.inner.borrow_mut().piece(s, start, end, save)
    }

    fn finish(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.inner.borrow_mut().finish(s)
    }

    fn join(&mut self, s: *mut Stream<'_>) -> Result<bool, Error> {
        self.inner.borrow_mut().join(s)
    }

    fn pieces(&mut self, list: &[Piece<'_>]) -> Result<(), Error> {
        self.inner.borrow_mut().pieces(list)
    }

    fn finals(&mut self, streams: &[*mut Stream<'_>]) -> Result<(), Error> {
        self.inner.borrow_mut().finals(streams)
    }

    fn has_preemption(&self) -> bool {
        self.inner.borrow().has_preemption()
    }

    fn pool_stats(&mut self) -> PoolStats {
        self.inner.borrow_mut().pool_stats()
    }

    fn stream_pages(&mut self, s: *mut Stream<'_>) -> u32 {
        self.inner.borrow_mut().stream_pages(s)
    }

    fn evict_lane(&mut self, s: *mut Stream<'_>) -> Result<SwapHandle, Error> {
        self.inner.borrow_mut().evict_lane(s)
    }

    fn restore_lane(&mut self, s: *mut Stream<'_>, swap: SwapHandle) -> Result<(), Error> {
        self.inner.borrow_mut().restore_lane(s, swap)
    }

    fn drop_swap(&mut self, swap: SwapHandle) {
        self.inner.borrow_mut().drop_swap(swap);
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        self.inner.borrow_mut().release(s);
    }

    fn prefill_step(&mut self, s: *mut Stream<'_>, max_rows: u32) -> Result<Option<bool>, Error> {
        self.inner.borrow_mut().prefill_step(s, max_rows)
    }

    fn cancel_prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.inner.borrow_mut().cancel_prefill(s)
    }

    fn prefill_many(&mut self, ss: &[*mut Stream<'_>]) -> Result<bool, Error> {
        self.inner.borrow_mut().prefill_many(ss)
    }

    fn many_rows(&self) -> u32 {
        self.inner.borrow().many_rows()
    }

    fn grow(&mut self, w: Window<'_>) -> bool {
        self.inner.borrow_mut().grow(w)
    }

    fn held(&mut self, s: *mut Stream<'_>) -> Result<bool, Error> {
        self.inner.borrow_mut().held(s)
    }

    fn held_drafts(&mut self, s: *mut Stream<'_>, out: &mut [&mut [u32]]) -> Result<bool, Error> {
        self.inner.borrow_mut().held_drafts(s, out)
    }

    fn prompt_held(&mut self, s: *mut Stream<'_>) -> Option<u64> {
        self.inner.borrow_mut().prompt_held(s)
    }

    fn embedding(&mut self, s: *mut Stream<'_>, out: &mut [f32]) -> Result<(), Error> {
        self.inner.borrow_mut().embedding(s, out)
    }

    fn has_embedding(&self) -> bool {
        self.inner.borrow().has_embedding()
    }

    fn readout_finish(&mut self, s: *mut Stream<'_>, out: &mut [u16]) -> Result<(), Error> {
        self.inner.borrow_mut().readout_finish(s, out)
    }

    fn has_readout_finish(&self) -> bool {
        self.inner.borrow().has_readout_finish()
    }

    fn score(
        &mut self,
        prompt: &[u32],
        labels: &[u32],
        logits: &mut [f64],
        mass: bool,
    ) -> Result<f64, Error> {
        self.inner.borrow_mut().score(prompt, labels, logits, mass)
    }

    fn decide(
        &mut self,
        trunk: &[u32],
        branches: &[&[u32]],
        counts: &[usize],
        labels: &[u32],
        logits: &mut [f64],
    ) -> Result<(), DecideError> {
        self.inner
            .borrow_mut()
            .decide(trunk, branches, counts, labels, logits)
    }

    fn has_score(&self) -> bool {
        self.inner.borrow().has_score()
    }

    fn has_decide(&self) -> bool {
        self.inner.borrow().has_decide()
    }

    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        self.inner.borrow_mut().first(s, position)
    }

    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        self.inner.borrow_mut().queue(s, feed, position)
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        self.inner.borrow_mut().verify(windows, out)?;
        let rows = self.inner.borrow().last_rows;
        if let Some(hook) = &mut self.verify_after {
            hook(windows, rows);
        }
        Ok(())
    }
}

pub mod plan_before;
