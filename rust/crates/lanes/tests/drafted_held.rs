//! Drafted.verify with held_on_target: windows of drafting streams reach the
//! target with Window.held as asked.
//!
//! Port of `zig/src/core/lanes/drafted_held_test.zig` (78 lines; 1 walk).
//! Labelled adaptations: the fake target and drafter share `Rc<RefCell<_>>`
//! state instead of raw `*Fake`; `adopt` seeds the wrapper lane (`rows=true`)
//! because upstream's direct `x.lanes.put` is private here, and
//! `set_lane_for_test` sets the filler as upstream's `x.lanes.getPtr(s).filler`
//! assignment does. The wrapper's lane seeding calls the fake drafter's `open`
//! (a no-op counted nowhere), whereas upstream only inserted the map entry.

use std::cell::RefCell;
use std::rc::Rc;

use tensorfold_engine::LogprobRow;
use tensorfold_lanes::backend::{Backend, DraftRequest, Feed, Verified, Window};
use tensorfold_lanes::drafted::{Drafted, DraftedLaneTest};
use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::Error;

#[derive(Default)]
struct TargetState {
    seen: u32,
    tokens: [u32; 4],
}

struct HeldTarget(Rc<RefCell<TargetState>>);

impl Backend for HeldTarget {
    fn prefill(&mut self, _s: *mut Stream<'_>) -> Result<(), Error> {
        Err(Error::Backend("Unused".into()))
    }
    fn first(&mut self, _s: *mut Stream<'_>, _position: u64) -> Result<u64, Error> {
        Err(Error::Backend("Unused".into()))
    }
    fn queue(
        &mut self,
        _s: *mut Stream<'_>,
        _feed: Feed,
        _position: u64,
    ) -> Result<u64, Error> {
        Err(Error::Backend("Unused".into()))
    }
    fn read(&mut self, _handle: u64) -> Result<u32, Error> {
        Err(Error::Backend("Unused".into()))
    }
    fn verify(
        &mut self,
        windows: &[Window<'_>],
        _out: &mut [Verified<'_>],
    ) -> Result<(), Error> {
        let mut f = self.0.borrow_mut();
        f.seen = windows[0].held;
        f.tokens[..windows[0].tokens.len()].copy_from_slice(windows[0].tokens);
        Ok(())
    }
    fn keep(&mut self, _w: &[Window<'_>], _paths: &[&[u32]]) -> Result<(), Error> {
        Ok(())
    }
    fn draft(&mut self, _r: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        Ok(())
    }
    fn release(&mut self, _s: *mut Stream<'_>) {}
}

#[derive(Default)]
struct DrafterState {
    readbacks: u32,
}

struct HeldDrafter(Rc<RefCell<DrafterState>>);

impl Drafter for HeldDrafter {
    fn taps(&self) -> &[u32] {
        &[]
    }
    fn facts(&self) -> Facts<'_> {
        Facts {
            depth: 3,
            step_ms: 0.0,
            prior: &[],
            stream_bytes: 0,
            ..Facts::default()
        }
    }
    fn open(&mut self, _s: *mut Stream<'_>) -> Result<(), Error> {
        Ok(())
    }
    fn absorb(&mut self, _items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        Err(Error::Backend("Unused".into()))
    }
    fn hold(&mut self, _items: &[Hold<'_, '_>]) -> Result<(), Error> {
        Err(Error::Backend("Unused".into()))
    }
    fn hold_legacy(&mut self, _items: &[Hold<'_, '_>]) -> Result<(), Error> {
        Err(Error::Backend("Unused".into()))
    }
    fn held(
        &mut self,
        _streams: &[*mut Stream<'_>],
        out: &mut [&mut [u32]],
    ) -> Result<(), Error> {
        self.0.borrow_mut().readbacks += 1;
        for o in out {
            o.fill(5);
        }
        Ok(())
    }
    fn release(&mut self, _s: *mut Stream<'_>) {}
}

/// Upstream: `drafted_held_test.zig:55  test "held_on_target passes held
/// windows through, and a stream with fillers still gets host tokens"`.
#[test]
fn held_on_target_passes_held_windows_through_and_a_stream_with_fillers_still_gets_host_tokens() {
    let target_state = Rc::new(RefCell::new(TargetState::default()));
    let drafter_state = Rc::new(RefCell::new(DrafterState::default()));
    let target = HeldTarget(target_state.clone());
    let drafter = HeldDrafter(drafter_state.clone());
    let mut x = Drafted::init(Box::new(target), Box::new(drafter)).unwrap();
    x.held_on_target = true;
    let positions = [1u64, 2, 3, 4];
    let no_tokens: [u32; 0] = [];
    let mut s = Stream::init(Spec::new("s", &[1, 2], 8));
    let sptr = &mut s as *mut Stream<'_>;
    // the wrapper lane with rows=true (upstream's `x.lanes.put`)
    x.adopt(sptr).unwrap();
    let w = [Window {
        stream: sptr,
        pending: 9,
        masks: &[],
        held: 3,
        tokens: &no_tokens,
        parents: None,
        positions: &positions,
        early: false,
    }];
    let mut sampled = [0u32; 4];
    let mut drafts = [0u32; 3];
    let mut no_rows: [LogprobRow; 0] = [];
    let mut o = [Verified {
        sampled: &mut sampled,
        drafts: &mut drafts,
        rows: &mut no_rows,
    }];
    x.verify(&w, &mut o).unwrap();
    assert_eq!(3, target_state.borrow().seen);
    assert_eq!(0, drafter_state.borrow().readbacks);
    // fillers: the pending token as host tokens, no readback
    assert!(x.set_lane_for_test(
        sptr,
        DraftedLaneTest {
            rows: true,
            filler: 3,
            ..DraftedLaneTest::default()
        }
    ));
    x.verify(&w, &mut o).unwrap();
    assert_eq!(0, target_state.borrow().seen);
    assert_eq!(&[9, 9, 9], &target_state.borrow().tokens[..3]);
    // off: the drafter's drafts as host tokens
    x.held_on_target = false;
    x.verify(&w, &mut o).unwrap();
    assert_eq!(1, drafter_state.borrow().readbacks);
    assert_eq!(&[5, 5, 5], &target_state.borrow().tokens[..3]);
}
