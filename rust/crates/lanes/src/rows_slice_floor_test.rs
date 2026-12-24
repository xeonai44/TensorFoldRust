//! Floor checks precede sliced eviction and count existing write reservations
//! once.
//!
//! Port of `zig/src/core/rows_slice_floor_test.zig` (98 lines).

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::prompt_cache::Store;
    use crate::rows_async_fixture::{Fixture, Gate, files, prompt};
    use crate::rows_slice;
    use crate::rows_store::Spill;
    use crate::rows_io;

    fn keep_queued(x: &mut Fixture, tokens: &[u32], at: u32) {
        x.family.with(|f| {
            f.prompt = tokens.to_vec();
            f.at = at;
        });
        let (starts, spans) = {
            let f = x.family.0.borrow();
            (f.starts.clone(), f.spans.clone())
        };
        assert!(x.store.keep(tokens, at, std::ptr::null_mut(), &starts, &spans));
    }

    /// Mirrors `rows_slice_floor_test.zig:17`.
    #[test]
    fn a_floor_refusal_or_retry_wait_preserves_disk_states_before_making_room() {
        fn none(_: &str) -> Option<u64> {
            Some(0)
        }
        fn full(_: &str) -> Option<u64> {
            Some(u64::MAX)
        }
        fn clock() -> Option<u64> {
            Some(100)
        }
        for waiting in [false, true] {
            let mut x = Fixture::open("slice-floor", Spill::Off, false, 1 << 20).unwrap();
            let tokens = prompt(229);
            x.keep(&tokens, 300);
            x.idle(1).unwrap();
            let first = x.rows().states[0].name;
            {
                let r = x.rows_mut();
                r.cap = r.held() + 1;
                r.admission.set_free(if waiting { full } else { none });
                r.admission.set_clock(clock);
                r.admission.set_retry_at(if waiting { 101 } else { 0 });
            }
            keep_queued(&mut x, &tokens, 900);
            let _ = x.store.rows_step(0);
            let r = x.rows();
            assert_eq!(0, r.counts.evicted);
            assert_eq!(1, r.states.len());
            assert_eq!(first, r.states[0].name);
            assert_eq!(1, r.counts.skipped);
            assert!(r.sliced.active.is_none());
            assert_eq!(0, r.admission.reserved);
            assert_eq!(0, files(&r.dir, ".part"));
            x.close();
        }
    }

    static FREE: AtomicU64 = AtomicU64::new(0);

    fn free(_: &str) -> Option<u64> {
        Some(FREE.load(Ordering::Relaxed))
    }

    /// Mirrors `rows_slice_floor_test.zig:52`.
    #[test]
    fn a_pending_write_is_reserved_once_when_the_next_save_fits_the_free_disk_floor() {
        let mut x = Fixture::open("slice-floor-reserved", Spill::Off, false, 1 << 20).unwrap();
        let hold = Arc::new(Gate::default());
        x.rows_mut().file_io = hold.io();
        let tokens = prompt(230);
        keep_queued(&mut x, &tokens, 300);
        assert!(x.store.rows_step(0));
        Gate::wait(&hold.entered).unwrap();
        let mut steps: usize = 0;
        while x.rows().sliced.active.is_some() {
            assert!(steps < 16);
            assert!(x.store.rows_step(0));
            steps += 1;
        }
        let worker = x.rows().worker.clone().unwrap();
        let reserved = x.rows().admission.reserved;
        assert!(reserved > 0);
        assert_eq!(reserved, worker.reserved());
        keep_queued(&mut x, &tokens, 900);
        let mut prepared = {
            let Store { disk, entries, family, .. } = &mut x.store;
            let rows = disk.as_mut().expect("the rows tier");
            let q = rows.queue.pop().expect("the queued save");
            let e = entries.iter().find(|e| e.id == q.entry).expect("entry");
            let prepared = crate::rows_write_sync::prepare(rows, family, e, q)
                .unwrap()
                .expect("prepared");
            let mut promised = rows_io::Promised::default();
            worker.promised(&mut promised);
            let metadata = 4
                * (3
                    + e.tokens.len()
                    + 2 * e.decode_spans.len()
                    + prepared.starts.len()) as u64;
            let mut count: usize = 0;
            let bytes = rows_slice::new_bytes(rows, &promised, &prepared, metadata, &mut count);
            FREE.store(rows.admission.floor + reserved + bytes, Ordering::Relaxed);
            rows.admission.set_free(free);
            rows_slice::start(rows, family, e, &prepared).unwrap();
            assert!(rows.sliced.active.is_some());
            assert_eq!(reserved + bytes, rows.admission.reserved);
            prepared
        };
        hold.release.store(true, Ordering::Release);
        x.idle(2).unwrap();
        {
            let r = x.rows();
            assert_eq!(0, r.counts.skipped);
            assert_eq!(0, r.counts.evicted);
            assert_eq!(0, files(&r.dir, ".part"));
        }
        crate::rows_write_sync::abort(x.rows_mut(), &mut prepared);
        x.close();
    }
}
