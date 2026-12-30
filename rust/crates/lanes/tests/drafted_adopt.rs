//! Drafted.adopt: a stream another driver decoded joins the drafter's streams,
//! and its next draft absorbs and holds.
//!
//! Port of `zig/src/core/lanes/drafted_adopt_test.zig` (149 lines; 3 walks).
//! Labelled adaptations: the fake target and drafter are separate trait
//! objects sharing `Rc<RefCell<Counts>>`; the lane map is reached through the
//! doc-hidden `lane_for_test`/`set_lane_for_test` seam; upstream's internal
//! scratch assertion `x.firsts.items[0] == 9` (`:115`) has no externally
//! observable Rust analogue (the port's `firsts` scratch is local to
//! `draft_requests`), so the walk asserts the restored stream reads its first
//! token without absorbs/holds and leaves the filler lane; `Stream.rebuilt`
//! and `Drafted::pass_from` were added to mirror `:127`'s reach walk.

use std::cell::RefCell;
use std::rc::Rc;

use tensorfold_lanes::backend::{
    Backend, DraftRequest, Dtype, Features, Feed, Space, Verified, Window,
};
use tensorfold_lanes::drafted::{Drafted, DraftedLaneTest};
use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::Error;

const KEPT_FOLLOW: [u32; 2] = [3, 4];
const KEPT_ROWS: [u32; 2] = [0, 1];

#[derive(Default)]
struct Counts {
    opens: u32,
    absorbs: u32,
    offered: u32,
    holds: u32,
    reach: u32,
    fresh_only: bool,
}

struct FakeTarget {
    rows: [u32; 16],
}

impl Backend for FakeTarget {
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
        _w: &[Window<'_>],
        _out: &mut [Verified<'_>],
    ) -> Result<(), Error> {
        Ok(())
    }
    fn keep(&mut self, _w: &[Window<'_>], _paths: &[&[u32]]) -> Result<(), Error> {
        Ok(())
    }
    fn draft(&mut self, _r: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        Ok(())
    }
    fn release(&mut self, _s: *mut Stream<'_>) {}
    fn features(
        &mut self,
        _s: *mut Stream<'_>,
        _taps: &[u32],
        _start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        Ok(Features {
            buffer: self.rows.as_ptr() as u64,
            offset: 0,
            rows: count,
            row_bytes: 4,
            space: Space::Host,
            dtype: Dtype::U32,
            device: 0,
            ready: None,
            normalized: None,
        })
    }
}

struct FakeDrafter(Rc<RefCell<Counts>>);

impl Drafter for FakeDrafter {
    fn taps(&self) -> &[u32] {
        &[]
    }
    fn facts(&self) -> Facts<'_> {
        Facts {
            depth: 3,
            step_ms: 0.0,
            prior: &[],
            stream_bytes: 0,
            prompt_reach: self.0.borrow().reach,
            ..Facts::default()
        }
    }
    fn fresh_only(&self) -> bool {
        self.0.borrow().fresh_only
    }
    fn open(&mut self, _s: *mut Stream<'_>) -> Result<(), Error> {
        self.0.borrow_mut().opens += 1;
        Ok(())
    }
    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        let mut c = self.0.borrow_mut();
        c.absorbs += 1;
        for it in items {
            c.offered += it.offered;
        }
        Ok(())
    }
    fn hold(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        self.0.borrow_mut().holds += items.len() as u32;
        Ok(())
    }
    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        self.hold(items)
    }
    fn held(
        &mut self,
        _streams: &[*mut Stream<'_>],
        _out: &mut [&mut [u32]],
    ) -> Result<(), Error> {
        Ok(())
    }
    fn release(&mut self, _s: *mut Stream<'_>) {}
}

fn wrapped(
    counts: &Rc<RefCell<Counts>>,
    fresh_only: bool,
    reach: u32,
) -> Drafted<'static> {
    {
        let mut c = counts.borrow_mut();
        c.fresh_only = fresh_only;
        c.reach = reach;
    }
    let target = FakeTarget { rows: [1; 16] };
    Drafted::init(Box::new(target), Box::new(FakeDrafter(counts.clone()))).unwrap()
}

/// The next round's request for `s`: two kept rows after `start`, three drafts.
fn kept<'s>(s: *mut Stream<'s>, start: u64) -> DraftRequest<'static, 's> {
    DraftRequest {
        stream: s,
        follow: &KEPT_FOLLOW,
        first: None,
        rows: Some(&KEPT_ROWS),
        start,
        position: start + 3,
        depth: 3,
        early: false,
        lanes: None,
        ranks: false,
        plan: None,
    }
}

fn restored_first<'s>(s: *mut Stream<'s>, value: u32) -> DraftRequest<'static, 's> {
    DraftRequest {
        stream: s,
        follow: &[],
        first: Some(Feed::Value(value)),
        rows: None,
        start: 8,
        position: 9,
        depth: 3,
        early: false,
        lanes: None,
        ranks: false,
        plan: None,
    }
}

/// Upstream: `drafted_adopt_test.zig:66  test "Drafted.adopt opens a missing
/// stream, resets a present one, and the next draft absorbs and holds"`.
#[test]
fn drafted_adopt_opens_a_missing_stream_resets_a_present_one_and_the_next_draft_absorbs_and_holds() {
    let counts = Rc::new(RefCell::new(Counts::default()));
    let mut x = wrapped(&counts, false, 0);
    let prompt = [5u32, 6, 7, 8, 9, 10, 11, 12];
    let mut s = Stream::init(Spec::new("s", &prompt, 8));
    let sptr = &mut s as *mut Stream<'_>;
    x.adopt(sptr).unwrap(); // missing: the drafter opens it
    assert_eq!(1, counts.borrow().opens);
    x.draft(&[kept(sptr, 8)]).unwrap();
    assert_eq!(1, counts.borrow().absorbs);
    assert_eq!(1, counts.borrow().holds);
    // present, with a past round's state left: adopt resets it without a second open
    assert!(x.set_lane_for_test(
        sptr,
        DraftedLaneTest {
            rows: false,
            filler: 2,
            tree_first: Some(7),
            offered: 5,
            stepped: Some(3),
        }
    ));
    x.adopt(sptr).unwrap();
    assert_eq!(1, counts.borrow().opens);
    assert_eq!(
        DraftedLaneTest {
            rows: true,
            ..DraftedLaneTest::default()
        },
        x.lane_for_test(sptr).unwrap()
    );
    x.draft(&[kept(sptr, 10)]).unwrap();
    assert_eq!(2, counts.borrow().absorbs);
    assert_eq!(0, counts.borrow().offered);
    assert_eq!(2, counts.borrow().holds);
    // a prompt restored whole has no row to absorb: adopted, the drafter still
    // holds instead of fillers
    let mut w = Stream::init(Spec::new("w", &prompt, 8));
    let wptr = &mut w as *mut Stream<'_>;
    w.cached = prompt.len() as u32;
    x.adopt(wptr).unwrap();
    x.draft(&[restored_first(wptr, 9)]).unwrap();
    assert_eq!(2, counts.borrow().opens);
    assert_eq!(2, counts.borrow().absorbs);
    assert_eq!(3, counts.borrow().holds);
    assert_eq!(0, x.lane_for_test(wptr).unwrap().filler);
}

/// Upstream: `drafted_adopt_test.zig:102  test "a fresh_only drafter: a restored
/// stream reads its first token, absorbs nothing, holds nothing; a fresh one
/// holds"`.
#[test]
fn drafted_adopt_a_fresh_only_drafter_restored_reads_first_absorbs_nothing_fresh_holds() {
    let counts = Rc::new(RefCell::new(Counts::default()));
    let mut x = wrapped(&counts, true, 0);
    let prompt = [5u32, 6, 7, 8, 9, 10, 11, 12];
    let mut w = Stream::init(Spec::new("w", &prompt, 8));
    let wptr = &mut w as *mut Stream<'_>;
    w.cached = prompt.len() as u32;
    x.adopt(wptr).unwrap();
    x.draft(&[restored_first(wptr, 9)]).unwrap();
    // `x.firsts.items[0] == 9` is internal scratch in Zig; see module docs.
    x.draft(&[kept(wptr, 8)]).unwrap();
    assert_eq!(0, counts.borrow().absorbs + counts.borrow().holds);
    assert_eq!(3, x.lane_for_test(wptr).unwrap().filler);
    let mut s = Stream::init(Spec::new("s", &prompt, 8));
    let sptr = &mut s as *mut Stream<'_>;
    x.adopt(sptr).unwrap();
    x.draft(&[kept(sptr, 8)]).unwrap();
    assert_eq!(1, counts.borrow().absorbs);
    assert_eq!(1, counts.borrow().holds);
}

/// Upstream: `drafted_adopt_test.zig:127  test "a fresh_only drafter with a
/// reach: a restore before it, or one inside it the pass rebuilt, drafts; else
/// fillers"`.
#[test]
fn drafted_adopt_a_fresh_only_drafter_with_a_reach_drafts_or_fills_by_restore_position() {
    let counts = Rc::new(RefCell::new(Counts::default()));
    let mut x = wrapped(&counts, true, 8);
    let mut prompt = [0u32; 16];
    for (i, t) in prompt.iter_mut().enumerate() {
        *t = 5 + i as u32;
    }
    let rebuilt = [None, None, Some(0u32), Some(7u32)];
    for (idx, (&cached, &from)) in [7u32, 8, 8, 8].iter().zip(rebuilt.iter()).enumerate() {
        let holds = [1u32, 0, 1, 1][idx];
        counts.borrow_mut().holds = 0;
        let mut s = Stream::init(Spec::new("s", &prompt, 8));
        let sptr = &mut s as *mut Stream<'_>;
        s.cached = cached;
        s.rebuilt = from;
        x.adopt(sptr).unwrap();
        x.draft(&[kept(sptr, 16)]).unwrap();
        assert_eq!(holds, counts.borrow().holds);
        assert_eq!(
            if holds == 0 { 3 } else { 0 },
            x.lane_for_test(sptr).unwrap().filler
        );
        x.release(sptr);
    }
}
