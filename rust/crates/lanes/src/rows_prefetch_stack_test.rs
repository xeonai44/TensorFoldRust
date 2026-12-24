//! Read-ahead and write-behind share publication rules while keeping
//! independent I/O workers.
//!
//! Port of `zig/src/core/rows_prefetch_stack_test.zig` (145 lines): all three
//! walks, driven on the test thread over the shared rows async fixture.

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    use crate::lane_host::LaneHost;
    use crate::lane_host_fetch;
    use crate::prompt_cache::{CacheStore, Lookup, Snapshots};
    use crate::rows_async_fixture::{self as fixture, Fixture, Gate, Mode};
    use crate::rows_fake::Kept;
    use crate::rows_io::{nap, now_ns};
    use crate::rows_prefetch::{self, Limits};
    use crate::rows_read;
    use crate::rows_store::Spill;
    use crate::rows_test_wait as waits;
    use crate::cache_modes::Span;
    use tensorfold_core::rows_chain::Name;
    use tensorfold_engine::Request;

    /// The test fixture store behind `LaneHost.cache`'s `Box<dyn CacheStore>`.
    /// The fixture family uses `Rc<RefCell<..>>`; these walks never start the
    /// host's engine thread, so every borrow stays on the test thread.
    struct SharedFixture(Rc<RefCell<Fixture>>);

    // Safety: constructed and dropped only on the test thread; `LaneHost::start`
    // is never called in these walks, and nothing else clones this wrapper.
    unsafe impl Send for SharedFixture {}

    impl CacheStore for SharedFixture {
        fn lookup_rewind(
            &mut self,
            prompt: &[u32],
            history_len: u32,
            rewind_len: u32,
            shared: &[u32],
            starts: &[u32],
        ) -> Lookup {
            let mut x = self.0.borrow_mut();
            x.store.lookup_rewind(
                prompt,
                history_len,
                rewind_len,
                shared,
                starts,
                &[],
            )
        }

        fn keep(
            &mut self,
            prompt: &[u32],
            at: u32,
            owner: *mut core::ffi::c_void,
            starts: &[u32],
        ) -> bool {
            let mut x = self.0.borrow_mut();
            x.store.keep(prompt, at, owner, starts, &[])
        }

        fn resumed(&mut self, id: u64, prompt: &[u32], ok: bool) {
            self.0.borrow_mut().store.resumed(id, prompt, ok);
        }

        fn saved_ptr(&mut self, id: u64) -> *mut core::ffi::c_void {
            let x = self.0.borrow();
            let e = x
                .store
                .entries
                .iter()
                .find(|e| e.id == id)
                .expect("the looked-up entry");
            <crate::rows_fake::Fake as Snapshots>::saved_ptr(&e.saved)
        }

        fn entry_at(&self, id: u64) -> u32 {
            let x = self.0.borrow();
            x.store
                .entries
                .iter()
                .find(|e| e.id == id)
                .expect("the looked-up entry")
                .at
        }

        fn clear(&mut self) {
            self.0.borrow_mut().store.clear();
        }

        fn counts_kept(&self) -> u64 {
            self.0.borrow().store.counts.kept
        }

        fn fetch_disk_present(&self) -> bool {
            self.0.borrow().store.fetch_disk_present()
        }

        fn fetch_sweep(&mut self, named: &dyn Fn(Name) -> bool) {
            self.0.borrow_mut().store.fetch_sweep_ops(named);
        }

        fn fetch_ensure(
            &mut self,
            notify: rows_prefetch::Notify,
        ) -> Option<Arc<rows_prefetch::Prefetch>> {
            self.0.borrow_mut().store.fetch_ensure_ops(notify)
        }

        fn fetch_reap(&mut self) {
            self.0.borrow_mut().store.fetch_reap_ops();
        }

        fn fetch_writing(
            &mut self,
            prompt: &[u32],
            starts: &[u32],
            spans: &[Span],
        ) -> Option<Name> {
            self.0
                .borrow_mut()
                .store
                .fetch_writing_ops(prompt, starts, spans)
        }

        fn fetch_start(
            &mut self,
            f: &rows_prefetch::Prefetch,
            prompt: &[u32],
            starts: &[u32],
            spans: &[Span],
        ) -> Option<Name> {
            self.0
                .borrow_mut()
                .store
                .fetch_start_ops(f, prompt, starts, spans)
        }

        fn fetch_worker_names(&self, name: Name) -> bool {
            self.0.borrow().store.fetch_worker_names_ops(name)
        }

        fn fetch_prefetch(&self) -> Option<Arc<rows_prefetch::Prefetch>> {
            self.0.borrow().store.fetch_prefetch_ops()
        }

        fn rows_step(&mut self, budget_ns: i128) -> bool {
            self.0.borrow_mut().store.rows_step(budget_ns)
        }

        fn rows_drain(&mut self, deadline: i128) -> usize {
            self.0.borrow_mut().store.rows_drain(deadline)
        }
    }

    fn job_held(host: &LaneHost, job: &Arc<std::sync::Mutex<crate::lane_host::Job>>) -> bool {
        let j = job.lock().unwrap();
        lane_host_fetch::held(host, &j)
    }

    fn job_name(
        job: &Arc<std::sync::Mutex<crate::lane_host::Job>>,
    ) -> Option<Name> {
        job.lock().unwrap().fetch.name
    }

    /// Mirrors `rows_prefetch_stack_test.zig:12`: a queued write publishes before
    /// the next request reads its exact image ahead.
    #[test]
    fn a_queued_write_publishes_before_the_next_request_reads_its_exact_image_ahead() {
        let x = Rc::new(RefCell::new(
            Fixture::open("fetch-queued", Spill::Evicted, false, 1 << 20).unwrap(),
        ));
        let gate = Gate::new(Mode::Good, false, true);
        struct Release<'a>(&'a Gate);
        impl Drop for Release<'_> {
            fn drop(&mut self) {
                self.0.release.store(true, Ordering::Release);
            }
        }
        let _release = Release(&gate);
        x.borrow_mut().rows_mut().file_io = gate.io();
        let first = fixture::prompt(1);
        x.borrow_mut().keep(&first, 900);
        x.borrow_mut().store.remove(0);
        Gate::wait(&gate.entered).unwrap();
        let next = fixture::prompt(2);
        x.borrow_mut().keep(&next, 900);
        let expected = {
            let xb = x.borrow();
            let kept = xb.store.entries[0]
                .saved
                .downcast_ref::<Kept>()
                .expect("the kept state");
            kept.img.borrow().clone()
        };
        x.borrow_mut().store.remove(0);
        assert_eq!(2, x.borrow().rows().worker.as_ref().unwrap().pending());
        let host = LaneHost::test_host(2)
            .with_cache(Box::new(SharedFixture(Rc::clone(&x))));
        let next_static: &'static [u32] = Box::leak(next.to_vec().into_boxed_slice());
        let request = Box::new(Request {
            prompt: next_static,
            max_tokens: 1,
            ..Request::default()
        });
        let job = host.test_job(1, request);
        host.test_push_admitted(&job);
        host.test_push_queued(&job);
        let f = {
            let mut xb = x.borrow_mut();
            rows_prefetch::make(
                xb.rows_mut(),
                Limits {
                    reads: 1,
                    ..Limits::default()
                },
            )
            .expect("a prefetcher")
        };
        lane_host_fetch::queue(&host);
        assert!(job_held(&host, &job));
        assert_eq!(0, f.snapshot().counts.made);
        assert_eq!(0, fixture::files(&x.borrow().rows().dir, ".st"));
        gate.release.store(true, Ordering::Release);
        let end = waits::deadline();
        while job_name(&job).is_none() || job_held(&host, &job) {
            assert!(now_ns() < end, "PrefetchTimedOut");
            lane_host_fetch::queue(&host);
            nap();
        }
        let name = job_name(&job).unwrap();
        {
            let mut xb = x.borrow_mut();
            let Fixture { family, store, .. } = &mut *xb;
            let idx = store.disk.as_ref().unwrap().find(name).expect("the state");
            let saved = {
                let r = store.disk.as_mut().unwrap();
                rows_read::read(r, family, idx).expect("the disk state reads back")
            };
            assert_eq!(
                expected,
                *saved.downcast_ref::<Kept>().expect("a kept image").img.borrow()
            );
            let restore = Snapshots::restore(family, std::ptr::null_mut(), &saved);
            assert!(restore.is_ok(), "the state restores");
            assert!(family.0.borrow().restored_ok);
            Snapshots::drop_saved(family, saved);
        }
        assert_eq!(1, f.snapshot().counts.used);
        assert_eq!(2, x.borrow().rows().counts.writes);
        drop(host);
        f.stop();
        x.borrow_mut().close();
    }

    static STOP_ENTERED: AtomicBool = AtomicBool::new(false);
    static STOP_RELEASE: AtomicBool = AtomicBool::new(false);

    fn hold_reader(
        _: &rows_prefetch::Prefetch,
        _: &rows_prefetch::Read,
    ) -> Result<(Vec<u8>, u64), crate::rows_store::Error> {
        STOP_ENTERED.store(true, Ordering::Release);
        while !STOP_RELEASE.load(Ordering::Acquire) {
            nap();
        }
        Ok((Vec::new(), 0))
    }

    /// Mirrors `rows_prefetch_stack_test.zig:64`: closing the store does not
    /// join a blocked read past its deadline.
    #[test]
    fn closing_the_store_does_not_join_a_blocked_read_past_its_deadline() {
        let mut x =
            Fixture::open("fetch-stop", Spill::Evicted, false, 1 << 20).unwrap();
        let tokens = fixture::prompt(3);
        x.keep(&tokens, 900);
        x.store.remove(0);
        x.settle().unwrap();
        assert_eq!(1, x.rows().states.len());
        let f = {
            let Fixture { family, store, .. } = &mut x;
            let disk = store.disk.as_mut().unwrap();
            let f = rows_prefetch::make(
                disk,
                Limits {
                    reads: 1,
                    ..Limits::default()
                },
            )
            .expect("a prefetcher");
            let _ = family;
            f
        };
        STOP_ENTERED.store(false, Ordering::Release);
        STOP_RELEASE.store(false, Ordering::Release);
        f.set_reader(Some(hold_reader));
        {
            let Fixture { family, store, .. } = &mut x;
            let disk = store.disk.as_mut().unwrap();
            assert!(f.start(disk, family, 0).is_some());
        }
        Gate::wait(&STOP_ENTERED).unwrap();
        let thread = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(250));
            STOP_RELEASE.store(true, Ordering::Release);
        });
        struct ReleaseGuard;
        impl Drop for ReleaseGuard {
            fn drop(&mut self) {
                STOP_RELEASE.store(true, Ordering::Release);
            }
        }
        let _guard = ReleaseGuard;
        let start = now_ns();
        crate::rows_write::stop(x.rows_mut(), start + 20 * 1_000_000);
        assert!(now_ns() - start < 150 * 1_000_000);
        assert_eq!(1, f.snapshot().counts.cancelled);
        assert_eq!(1, f.snapshot().held_reads);
        x.rows_mut().fetch = None;
        f.destroy(); // the reader is still blocked after the store releases its last reference
        thread.join().unwrap();
        x.close();
    }

    /// Mirrors `rows_prefetch_stack_test.zig:105`: a failed or late staged write
    /// releases its request without reading private files.
    #[test]
    fn a_failed_or_late_staged_write_releases_its_request_without_reading_private_files() {
        for late in [false, true] {
            let x = Rc::new(RefCell::new(
                Fixture::open("fetch-fallback", Spill::Evicted, false, 1 << 20).unwrap(),
            ));
            let gate = Gate::new(Mode::Full, false, true);
            struct Release<'a>(&'a Gate);
            impl Drop for Release<'_> {
                fn drop(&mut self) {
                    self.0.release.store(true, Ordering::Release);
                }
            }
            let _release = Release(&gate);
            x.borrow_mut().rows_mut().file_io = gate.io();
            let tokens = fixture::prompt(4);
            x.borrow_mut().keep(&tokens, 900);
            x.borrow_mut().store.remove(0);
            Gate::wait(&gate.entered).unwrap();
            let host = LaneHost::test_host(2)
                .with_cache(Box::new(SharedFixture(Rc::clone(&x))));
            let tokens_static: &'static [u32] =
                Box::leak(tokens.to_vec().into_boxed_slice());
            let request = Box::new(Request {
                prompt: tokens_static,
                max_tokens: 1,
                ..Request::default()
            });
            let job = host.test_job(1, request);
            host.test_push_admitted(&job);
            host.test_push_queued(&job);
            let f = {
                let mut xb = x.borrow_mut();
                rows_prefetch::make(
                    xb.rows_mut(),
                    Limits {
                        reads: 1,
                        wait_ns: if late { 0 } else { 1_000_000_000 },
                        ..Limits::default()
                    },
                )
                .expect("a prefetcher")
            };
            lane_host_fetch::queue(&host);
            assert_eq!(!late, job_held(&host, &job));
            if late {
                lane_host_fetch::queue(&host);
            } else {
                gate.release.store(true, Ordering::Release);
                x.borrow_mut().settle().unwrap();
                lane_host_fetch::queue(&host);
            }
            let (looked, held) = {
                let j = job.lock().unwrap();
                (j.fetch.looked, lane_host_fetch::held(&host, &j))
            };
            assert!(looked && !held);
            assert_eq!(0, f.snapshot().counts.made);
            assert_eq!(0, x.borrow().rows().states.len());
            gate.release.store(true, Ordering::Release);
            x.borrow_mut().settle().unwrap();
            f.stop();
            drop(host);
            x.borrow_mut().close();
        }
    }
}
