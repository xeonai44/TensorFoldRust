//! Walk `kv_tier.digest`: two ranks whose unflushed pages differ must not share
//! a lockstep digest, and equal states must agree.
//!
//! Mirrors `zig/src/core/kv_tier_digest_test.zig` (37 lines, 1 walk). Test-only:
//! `kv_tier::Tier::digest` and the lease/tier transitions are already ported.
//! Labelled adaptation: the upstream fixed host buffers become owned `Vec<u8>`
//! stores (the port's `Tier::init` owns its host pages).

use crate::kv_tier::{Lease, Tier};

/// Mirrors `kv_tier_digest_test.zig:5` test "ranks holding different dirty pages
/// are told apart by the digest".
#[test]
fn ranks_holding_different_dirty_pages_are_told_apart_by_the_digest() {
    let mut a = Tier::init(vec![0u8; 32], 4, 8).unwrap();
    let mut b = Tier::init(vec![0u8; 32], 4, 8).unwrap();
    let mut la = Lease::default();
    let mut lb = Lease::default();
    a.reserve(&mut la, 4, 2).unwrap();
    a.cover(&mut la, 4, None).unwrap();
    b.reserve(&mut lb, 4, 2).unwrap();
    b.cover(&mut lb, 4, None).unwrap();
    let ids = la.pages.ids.clone();
    assert_eq!(ids, lb.pages.ids);
    for i in [1u32, 2] {
        let _ = a.pin(&mut la, ids[i as usize]).unwrap();
        let _ = b.pin(&mut lb, ids[i as usize]).unwrap();
    }
    assert_eq!(a.digest(), b.digest());
    // a's rows are not in its store; b's still are
    a.mark_dirty(&la, ids[1]).unwrap();
    assert_ne!(a.digest(), b.digest());
    // both hold one unflushed page, a different one
    b.mark_dirty(&lb, ids[2]).unwrap();
    assert_ne!(a.digest(), b.digest());
    b.sync(ids[2]);
    a.sync(ids[1]);
    assert_eq!(a.digest(), b.digest());
    a.finish(&mut la);
    b.finish(&mut lb);
}
