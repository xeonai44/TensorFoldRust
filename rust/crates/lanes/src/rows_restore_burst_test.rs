//! Retained staging under restore bursts: bytes, read slots, failure
//! notification, exact fallback and full release.
//!
//! Port of `zig/src/core/rows_restore_burst_test.zig` (93 lines).

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::prompt_cache::Snapshots;
    use crate::rows_io::{nap, now_ns};
    use crate::rows_prefetch::{self, Limits, Read};
    use crate::rows_scale_fixture::Fixture;
    use crate::rows_store::{Error, Rows};
    use tensorfold_core::rows_file;

    struct Counts {
        reads: usize,
        charged: u64,
        allocated: u64,
        settled: usize,
    }

    fn counts(f: &rows_prefetch::Prefetch) -> Counts {
        let s = f.snapshot();
        Counts {
            reads: s.held_reads,
            charged: s.held_bytes,
            allocated: s.allocated,
            settled: s.settled,
        }
    }

    fn wait(f: &rows_prefetch::Prefetch, n: usize) -> Counts {
        let deadline = now_ns() + 30_000_000_000;
        loop {
            let c = counts(f);
            if c.settled == n {
                return c;
            }
            assert!(now_ns() < deadline, "RestoreWaiterStranded");
            nap();
        }
    }

    fn fail(_: &rows_prefetch::Prefetch, _: &Read) -> Result<(Vec<u8>, u64), Error> {
        Err(Error::RowsRead)
    }

    /// Mirrors `rows_restore_burst_test.zig:42`.
    #[test]
    fn bursts_bound_allocated_staging_and_failures_wake_every_admitted_read() {
        for fails in [false, true] {
            for slots in [0usize, 2, 8] {
                let mut x = Fixture::init(&format!("burst-{slots}-{fails}"));
                x.seed(32);
                let opts = x.options();
                let mut r = Rows::open(&mut x.f, opts).unwrap();
                x.f.with(|f| f.prompt = r.states[0].tokens.clone());
                let saved = crate::rows_read::read(&mut r, &mut x.f, 0).unwrap();
                x.f.drop_saved(saved);
                let cap = if slots == 8 {
                    3 * rows_file::ALIGNMENT as u64
                } else {
                    16 << 30
                };
                let expected = if slots == 8 { 3 } else { slots };
                let f = rows_prefetch::make(
                    &mut r,
                    Limits {
                        reads: slots,
                        bytes: cap,
                        ..Limits::default()
                    },
                )
                .expect("a prefetcher");
                let signal = Arc::new(AtomicUsize::new(0));
                {
                    let s = signal.clone();
                    f.set_notify(Arc::new(move || {
                        s.fetch_add(1, Ordering::AcqRel);
                    }));
                }
                if fails {
                    f.set_reader(Some(fail));
                }
                let mut peak: u64 = 0;
                for _ in 0..8 {
                    let mut names = Vec::new();
                    for i in 0..32 {
                        if let Some(name) = f.start(&mut r, &mut x.f, i) {
                            names.push(name);
                        }
                    }
                    let made = names.len();
                    assert_eq!(expected, made);
                    let c = wait(&f, made);
                    assert_eq!(made, c.reads);
                    assert_eq!(made as u64 * rows_file::ALIGNMENT as u64, c.allocated);
                    assert!(c.allocated <= c.charged && c.charged <= cap);
                    peak = peak.max(c.allocated + r.stage.len() as u64);
                    for name in &names {
                        assert!(!f.pending(*name));
                    }
                    if made > 0 {
                        let i = r.find(names[0]).unwrap();
                        x.f.with(|f| f.prompt = r.states[i].tokens.clone());
                        let restored = crate::rows_read::read(&mut r, &mut x.f, i).unwrap();
                        x.f.restore(std::ptr::null_mut(), &restored).unwrap();
                        x.f.drop_saved(restored);
                        assert!(x.f.0.borrow().restored_ok);
                    }
                    for name in &names {
                        f.forget(*name);
                    }
                    assert_eq!(0, counts(&f).reads);
                    assert_eq!(0, counts(&f).charged);
                }
                assert_eq!(
                    (expected as u64 + 1) * rows_file::ALIGNMENT as u64,
                    peak
                );
                f.stop();
                assert_eq!(
                    expected * 8,
                    signal.load(Ordering::Acquire)
                );
                let c = f.snapshot().counts;
                assert_eq!(c.made, c.freed);
                assert_eq!(
                    if fails { expected as u64 * 8 } else { 0 },
                    c.failed
                );
                assert_eq!(0, x.f.0.borrow().live);
                drop(r);
                x.close();
            }
        }
    }


}
