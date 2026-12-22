//! The drafted harness's fake drafter, walked on its own.

mod harness;

use tensorfold_lanes::backend::{Backend, Dtype, Features, Space};
use tensorfold_lanes::drafter::{Absorb, Drafter, Hold};
use tensorfold_lanes::stream::{Spec, Stream};

/// A u32 feature view over `data`.
fn features(data: &[u32]) -> Features {
    Features {
        space: Space::Host,
        dtype: Dtype::U32,
        buffer: data.as_ptr() as u64,
        offset: 0,
        rows: data.len() as u32,
        row_bytes: 4,
        device: 0,
        ready: None,
    }
}

/// The fake drafter opens a stream once, rebuilds its history from an absorb,
/// drafts after it, and hands the drafts back (drafted_test.zig:19).
#[test]
fn the_fake_drafter_opens_once_absorbs_and_holds() {
    let mut s = Stream::init(Spec::new("s", &[1, 2, 3], 8));
    let mut d = harness::FakeDrafter::default();
    {
        let dr: &mut dyn Drafter = &mut d;
        dr.open(&mut s).unwrap();
        assert!(dr.open(&mut s).is_err()); // opened twice
        assert_eq!(dr.taps(), [44, 47, 49]);
        assert_eq!(dr.facts().depth, 6);
        let data = [10u32, 11, 12];
        let follow = [11u32, 12, 7];
        let mut a = Absorb::new(&mut s, features(&data), 0, &follow);
        a.prompt = true;
        dr.absorb(&[a]).unwrap();
        dr.hold(&[Hold::new(&mut s, 99, 4, 2)]).unwrap();
        let mut got = [0u32; 2];
        let mut out: [&mut [u32]; 1] = [&mut got];
        dr.held(&[&mut s], &mut out).unwrap();
        assert_eq!(
            got[0],
            tensorfold_lanes::fake::next(&[10, 11, 12, 99], None, 4)
        );
        dr.release(&mut s);
    }
    assert_eq!(
        (d.opens, d.absorbs, d.holds, d.helds, d.releases),
        (2, 1, 1, 1, 1)
    );
    assert_eq!((d.rows, d.prompt_rows, d.live_rows), (3, 3, 0));
    assert_eq!(d.first_start, Some(0));
    assert_eq!(d.widest_hold, 1);
}

/// A feature of another dtype is refused, a hold with nothing absorbed is
/// refused, and a failure knob injects its error (drafted_test.zig:68-140).
#[test]
fn the_fake_drafter_refuses_bad_shapes_and_holds_from_nothing() {
    let mut s = Stream::init(Spec::new("s", &[1], 4));
    let mut d = harness::FakeDrafter::with_fail(harness::Fail::Open);
    {
        let dr: &mut dyn Drafter = &mut d;
        assert!(dr.open(&mut s).is_err());
    }
    let mut d = harness::FakeDrafter::default();
    let dr: &mut dyn Drafter = &mut d;
    dr.open(&mut s).unwrap();
    let data = [1u32, 2];
    let mut bad = features(&data);
    bad.dtype = Dtype::F32;
    let follow = [0u32, 2];
    assert!(dr.absorb(&[Absorb::new(&mut s, bad, 2, &follow)]).is_err());
    // nothing absorbed: the hold's position has no row behind it
    assert!(dr.hold(&[Hold::new(&mut s, 5, 1, 1)]).is_err());
}

/// The strict target holds only the rows a forward made valid, refuses a read
/// past them (counting it) and refuses unprepared taps (drafted_test.zig:144).
#[test]
fn the_strict_target_holds_only_its_valid_rows() {
    use tensorfold_lanes::backend::Backend;
    let mut target = harness::Strict::new();
    target.prepare_features(&[1, 2]).unwrap();
    let mut s = Stream::init(Spec::new("s", &[1, 2, 3, 4], 8));
    target.prefill(&mut s).unwrap();
    let from = u64::from(s.cached);
    let held = s.prompt_len as u32 - s.cached;
    let f = target.features(&mut s, &[1, 2], from, held.min(2)).unwrap();
    assert_eq!(f.rows, held.min(2));
    assert_eq!(
        (f.space, f.dtype, f.row_bytes),
        (Space::Host, Dtype::U32, 4)
    );
    assert!(target.features(&mut s, &[1, 2], from, held + 1).is_err());
    assert_eq!(target.refused, 1);
    assert!(target.features(&mut s, &[9], from, 1).is_err());
}

/// A whole-restore stream reaches the wrapper and reads its first token.
#[test]
fn a_whole_restore_streams_the_long_prompt() {
    let mut r = harness::Restored::new();
    let n = harness::LONG.len() as u64;
    let handle = r.wrapped.first(&mut *r.s, n).unwrap();
    let t = r.wrapped.read(handle).unwrap();
    assert!(t < tensorfold_lanes::fake::VOCAB);
}
