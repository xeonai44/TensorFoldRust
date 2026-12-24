//! Startup scale measurements over real hashed state files.
//!
//! Port of `zig/src/core/rows_startup_scale_test.zig` (35 lines).
//!
//! Upstream wraps `Rows.open` in its `Peak` allocator to record the live and
//! peak metadata bytes while opening a 1000/10000/100000-state corpus. Rust's
//! `Rows::open` has no allocator seam (it allocates through the global
//! allocator), so the `live_bytes`/`peak_bytes` assertions and columns have no
//! direct port. This walk keeps the observable contract: seeding real state
//! files, opening them after the seed and timing the open, the loaded state
//! count, each sampled state read back and restored into the fake (which checks
//! the restored image against a fresh pass), and every kept state released
//! (`Fake`'s `live` back to zero) after the store deinitializes.
//!
//! The upstream counts (including the 100000-state corpus) are kept: in a
//! debug build the seed of that corpus dominates the walk's runtime.

use crate::prompt_cache::Snapshots;
use crate::rows_io::now_ns;
use crate::rows_read;
use crate::rows_scale_fixture::Fixture;
use crate::rows_store::Rows;

/// Upstream: `rows_startup_scale_test.zig:8`.
#[test]
fn restore_scale_startup_1000_10000_100000_states_has_measured_metadata_memory() {
    for count in [1000usize, 10000, 100000] {
        let mut x = Fixture::init(&format!("startup-{count}"));
        let preparing = now_ns();
        x.seed(count);
        let seeded = now_ns();
        let mut f = x.f.clone();
        let mut r = Rows::open(&mut f, x.options()).unwrap();
        let elapsed = now_ns() - seeded;
        assert_eq!(count, r.states.len());
        // Rust's `Rows::open` has no allocator seam, so upstream's live_bytes
        // and peak_bytes cannot be observed here. The state count, restore
        // equality and the fake's live count returning to zero below stand in
        // for the memory contract.
        println!(
            "RESTORE_STARTUP states={count} ns={elapsed} fixture_ns={} tokens_per_state=65 position=64",
            seeded - preparing
        );
        for i in [0, count / 2, count - 1] {
            f.with(|inner| inner.prompt = r.states[i].tokens.clone());
            let saved = rows_read::read(&mut r, &mut f, i).unwrap();
            f.restore(std::ptr::null_mut(), &saved).unwrap();
            f.drop_saved(saved);
            assert!(f.0.borrow().restored_ok);
        }
        r.deinit();
        assert_eq!(0, f.0.borrow().live);
        drop(r);
        assert_eq!(0, x.f.0.borrow().live);
        x.close();
    }
}
