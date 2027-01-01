//! Mirrored host walk from `zig/src/families/deepseek_v41/review_session_test.zig:100`:
//! "real Store residency totals physical snapshot allocations for several
//! entries".
//!
//! Labelled adaptations:
//! - The store is core `session_store::Store` over `session_pool::Pool`; the
//!   upstream `HostPool` only feeds restore page copies, which this residency
//!   walk never performs, so the port's store owns its pool without a page
//!   store attached.
//! - `sg.Sessions.Snap` is [`crate::session_snapshot::Snap`] wrapped in
//!   [`crate::session_policy::ParkedSnap`] so the store's `Bounded::nbytes`
//!   reports `size_of::<Snap>() + bytes.len()` exactly as `Snap.bounded`.
//! - The fixture synthesizes ids and bytes in memory; no fixture file is read.

use tensorfold_core::session_pool::{Family, Layout, Pool};
use tensorfold_core::session_store::{Policy, Store};

use crate::session_codec::MAX_NGRAM;
use crate::session_policy::ParkedSnap;
use crate::session_snapshot::Snap;

const FAMS: [Family<'static>; 1] = [Family {
    name: "kv",
    ratio: 1,
    row_bytes: 8,
    split: false,
}];

/// Mirrors `review_session_test.zig:100 test "Completion ownership: real
/// Store residency totals physical snapshot allocations for several entries"`:
/// three saved snapshots accumulate their physical bounded size in
/// `bounded_total`; trimming RAM to the newest snapshot's size evicts the two
/// older entries and leaves `ram_count == 1` with `bounded_total` equal to
/// the newest snapshot's physical bytes.
#[test]
fn real_store_residency_totals_physical_snapshot_allocations_for_several_entries() {
    let layout = Layout {
        families: &FAMS,
        page: 8,
    };
    let mut pool = Pool::init(layout, 128, 1, 0).expect("pool");
    let live = pool.new_slot(8).expect("slot");
    let mut store = Store::new(
        pool,
        Policy {
            ram_bytes: 1 << 20,
            skip_covered: false,
            ..Policy::default()
        },
    );
    let mut total: u64 = 0;
    let mut last: u32 = 0;
    let mut last_bytes: u64 = 0;
    for i in 0..3usize {
        store.pool.ensure(live, 1).expect("ensure");
        let snap = Snap {
            bytes: vec![0u8; 32 * (i + 1)],
            pos: 1,
            tail: [0u32; MAX_NGRAM],
            tail_len: 0,
            stash: crate::session_codec::Stash::default(),
            ds_rows: 0,
            measure: 1,
        };
        let bytes = std::mem::size_of::<Snap>() as u64 + snap.bytes.len() as u64;
        let ids = [i as i32 + 1];
        last = store
            .save(
                live,
                Box::new(ParkedSnap::bounded(snap, Vec::new())),
                &ids,
                1,
                0,
            )
            .expect("save")
            .expect("new entry");
        store.pool.release_all(live).expect("release");
        total += bytes;
        last_bytes = bytes;
        assert_eq!(store.bounded_total, total, "entry {i}");
    }
    store.policy.ram_bytes = last_bytes;
    store.trim_ram(last).expect("trim");
    assert_eq!(store.ram_count, 1);
    assert_eq!(store.bounded_total, last_bytes);
}
