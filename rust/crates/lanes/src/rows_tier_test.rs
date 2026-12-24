//! Opt-in row tiers against the real queue, files and family restore fixture.
//!
//! Port of `zig/src/core/rows_tier_test.zig` (77 lines).

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, MutexGuard};

    use crate::prompt_cache::Snapshots;
    use crate::rows_async_fixture::{self as fixture, Fixture};
    use crate::rows_store::Spill;

    static TEST_LOCK: Mutex<()> = Mutex::new(());
    static FREE_BYTES: AtomicU64 = AtomicU64::new(1 << 20);

    fn available() -> Option<u64> {
        Some(FREE_BYTES.load(Ordering::Relaxed))
    }

    fn lock() -> MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Mirrors `rows_tier_test.zig:14`.
    #[test]
    fn only_the_second_sight_queues_and_writes_the_same_page_key() {
        let _g = lock();
        let mut x = Fixture::open("second-sight", Spill::Finish, false, 1 << 20).unwrap();
        x.rows_mut().second_sight.set_enabled(true);
        let p = fixture::prompt(71);
        x.keep(&p, 900);
        assert_eq!(0, x.rows().queue.len());
        assert_eq!(0, x.rows().states.len());
        assert_eq!(0, fixture::files(&x.rows().dir, ".st"));
        x.keep(&p, 900);
        x.keep(&p, 900);
        x.idle(1).unwrap();
        x.settle().unwrap();
        assert_eq!(1, x.rows().counts.writes);
        assert_eq!(1, x.rows().states.len());
        assert_eq!(1, fixture::files(&x.rows().dir, ".st"));
        let saved = {
            let r = x.store.disk.as_mut().unwrap();
            crate::rows_read::read(r, &mut x.family, 0).unwrap()
        };
        x.family.restore(std::ptr::null_mut(), &saved).unwrap();
        assert!(x.family.0.borrow().restored_ok);
        x.family.drop_saved(saved);
        x.close();
    }

    /// Mirrors `rows_tier_test.zig:36`.
    #[test]
    fn ram_restore_is_byte_identical_and_performs_no_second_ssd_read() {
        let _g = lock();
        let mut x = Fixture::open("ram-read-cache", Spill::Finish, true, 1 << 20).unwrap();
        x.rows_mut().read_cache.configure_test(64, available);
        let p = fixture::prompt(72);
        x.keep(&p, 900);
        x.idle(1).unwrap();
        let first = {
            let r = x.store.disk.as_mut().unwrap();
            crate::rows_read::read(r, &mut x.family, 0).unwrap()
        };
        x.family.restore(std::ptr::null_mut(), &first).unwrap();
        assert!(x.family.0.borrow().restored_ok);
        x.family.drop_saved(first);
        assert!(x.rows().counts.read > 0);
        assert!(x.rows().read_cache.count() > 0);
        let disk_bytes = x.rows().counts.read;
        let second = {
            let r = x.store.disk.as_mut().unwrap();
            crate::rows_read::read(r, &mut x.family, 0).unwrap()
        };
        x.family.restore(std::ptr::null_mut(), &second).unwrap();
        assert!(x.family.0.borrow().restored_ok);
        x.family.drop_saved(second);
        assert_eq!(disk_bytes, x.rows().counts.read);
        x.close();
    }

    /// Mirrors `rows_tier_test.zig:58`.
    #[test]
    fn the_free_memory_floor_drops_cached_real_page_payloads() {
        let _g = lock();
        FREE_BYTES.store(1 << 20, Ordering::Relaxed);
        let mut x = Fixture::open("ram-read-floor", Spill::Finish, true, 1 << 20).unwrap();
        x.rows_mut().read_cache.configure_test(64, available);
        let p = fixture::prompt(73);
        x.keep(&p, 900);
        x.idle(1).unwrap();
        let first = {
            let r = x.store.disk.as_mut().unwrap();
            crate::rows_read::read(r, &mut x.family, 0).unwrap()
        };
        x.family.drop_saved(first);
        assert!(x.rows().read_cache.count() > 0);
        FREE_BYTES.store(63, Ordering::Relaxed);
        x.rows_mut().read_cache.enforce();
        assert_eq!(0, x.rows().read_cache.count());
        let second = {
            let r = x.store.disk.as_mut().unwrap();
            crate::rows_read::read(r, &mut x.family, 0).unwrap()
        };
        x.family.restore(std::ptr::null_mut(), &second).unwrap();
        assert!(x.family.0.borrow().restored_ok);
        x.family.drop_saved(second);
        FREE_BYTES.store(1 << 20, Ordering::Relaxed);
        x.close();
    }
}
