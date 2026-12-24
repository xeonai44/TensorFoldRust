//! Borrowed keeps retain live rows across permit waits and stream images
//! larger than the whole permit.
//!
//! Port of `zig/src/core/rows_borrowed_test.zig` (241 lines).

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use crate::prompt_cache::Store;
    use crate::prompt_cache::Snapshots;
    use crate::rows_async_fixture::{self as fixture, Fixture, Gate, Mode};
    use crate::rows_fake::{Fake, Kept, fresh};
    use crate::rows_slice;
    use crate::rows_store::Spill;
    use crate::rows_test_wait as waits;
    use tensorfold_core::prompt_cache_note::{Heard, SINK};

    fn transient(x: &Fixture) {
        x.family.with(|f| f.transient_from = Some(0));
    }

    fn restored(x: &mut Fixture, tokens: &[u32], at: u32) {
        let n = x.store.entries.len();
        for i in 0..n {
            let ptr = {
                let k = x.store.entries[i]
                    .saved
                    .downcast_ref::<Kept>()
                    .expect("the fake's state");
                k.img.borrow_mut().fill(0xa5);
                Fake::saved_ptr(&x.store.entries[i].saved) as usize
            };
            x.store.expired_ptr(ptr);
        }
        x.store.collect_expired();
        waits::published(&mut x.store).unwrap();
        let best = {
            let r = x.rows();
            r.best(tokens, &[], &[], 0).expect("MissingNewest")
        };
        assert_eq!(at, x.rows().states[best].at);
        x.family.with(|f| f.gathers = Some(0));
        let plan = x.store.begin(tokens, 0, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(at, plan.from);
        let mut fam = x.family.clone();
        let _ = fam.pass(&mut x.store, &plan);
        assert!(x.family.0.borrow().restored_ok);
        assert_eq!(fresh(tokens), x.family.0.borrow().sum);
    }

    fn release_after(gate: Arc<Gate>, ms: u64) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(ms));
            gate.release.store(true, Ordering::Release);
        })
    }

    /// Mirrors `rows_borrowed_test.zig:75`.
    #[test]
    fn a_newest_keep_waits_for_the_earlier_write_and_restores_after_its_rows_expire() {
        for oversized in [false, true] {
            for spill in [Spill::Off, Spill::Finish, Spill::Evicted] {
                let mut x = Fixture::open("borrowed-busy", spill, false, 1 << 20).unwrap();
                transient(&x);
                let hold = Arc::new(Gate::default());
                x.rows_mut().file_io = hold.io();
                let tokens = fixture::prompt(73);
                x.keep(&tokens, 900);
                Gate::wait(&hold.entered).unwrap();
                let used = x.rows().worker.as_ref().unwrap().bytes();
                // One image fills the permit; a shared prefix can stage later,
                // while a cold image needs the fallback.
                let limit = used;
                x.rows().worker.as_ref().unwrap().set_limit(limit);
                let next = if oversized { fixture::prompt(76) } else { tokens };
                let heard = Rc::new(RefCell::new(Heard::default()));
                SINK.with(|s| *s.borrow_mut() = Some(heard.clone()));
                let releaser = release_after(hold.clone(), 2000);
                x.keep(&next, 1000);
                releaser.join().unwrap();
                SINK.with(|s| *s.borrow_mut() = None);
                let text = heard.borrow().text().to_string();
                let reason = if oversized { "StagingFull" } else { "StagingBusy" };
                assert_eq!(1, text.matches(reason).count(), "{text}");
                assert!(text.contains("1000 borrowed tokens"), "{text}");
                let action = if oversized {
                    "streaming bounded pieces"
                } else {
                    "waiting for staging permit"
                };
                assert!(text.contains(action), "{text}");
                assert_eq!(0, x.rows().counts.skipped);
                assert_eq!(oversized, !x.rows().stage.is_empty());
                restored(&mut x, &next, 1000);
                assert_eq!(2, x.rows().counts.writes);
                assert_eq!(limit, x.rows().worker.as_ref().unwrap().limit());
                x.close();
            }
        }
    }

    /// Mirrors `rows_borrowed_test.zig:114`.
    #[test]
    fn an_image_larger_than_the_whole_permit_streams_before_expiry() {
        for sync in [false, true] {
            for spill in [Spill::Off, Spill::Finish, Spill::Evicted] {
                let mut x = Fixture::open("borrowed-big", spill, sync, 1024).unwrap();
                transient(&x);
                let tokens: Vec<u32> = (0..2200).map(|i| i + 74).collect();
                x.keep(&tokens, 2000);
                assert_eq!(1024, x.rows().staging_bytes);
                assert_eq!(0, x.rows().counts.skipped);
                assert_eq!(1, x.rows().counts.writes);
                // The fallback owns a piece, never a permit-sized arena of the
                // complete image.
                assert!(x.rows().stage.len() < x.store.entries[0].bytes as usize);
                // Its retained `stage` scratch is outside the staging permits.
                assert!(x.rows().stage.len() >= 1 << 14);
                let hb = {
                    let Store { disk, family, .. } = &mut x.store;
                    rows_slice::host_bytes(disk.as_ref().unwrap(), family)
                };
                if let Some(w) = x.rows().worker.as_ref() {
                    assert_eq!(0, w.bytes());
                    assert!(w.bytes() <= hb);
                }
                restored(&mut x, &tokens, 2000);
                x.close();
            }
        }
    }

    /// Mirrors `rows_borrowed_test.zig:139`.
    #[test]
    fn the_startup_ceiling_names_the_whole_image_allowance_a_spill_off_borrow_still_stages_in() {
        let mut x = Fixture::sized("borrowed-ceiling", Spill::Off, false, 6000, 1100).unwrap();
        transient(&x);
        let allowance = rows_slice::eviction_allowance(x.rows());
        assert!(allowance > x.rows().staging_bytes);
        let hb = {
            let Store { disk, family, .. } = &mut x.store;
            rows_slice::host_bytes(disk.as_ref().unwrap(), family)
        };
        assert_eq!(x.rows().staging_bytes + allowance, hb);
        let plan = {
            let Store { disk, family, .. } = &mut x.store;
            rows_slice::format_host_plan(disk.as_ref().unwrap(), family)
        };
        assert!(plan.contains("borrowed whole images"), "{plan}");
        assert!(
            plan.contains("one file over the sliced cap may go alone in its pool"),
            "{plan}"
        );
        let hold = Arc::new(Gate::default());
        x.rows_mut().file_io = hold.io();
        let tokens = fixture::prompt(221);
        x.keep(&tokens, 1000);
        Gate::wait(&hold.entered).unwrap();
        // A borrowed keep stages its whole image past the sliced cap, and the
        // ceiling the plan names covers it.
        let held = x.rows().worker.as_ref().unwrap().bytes();
        assert!(held > x.rows().staging_bytes);
        assert!(x.rows().staging_bytes + held <= hb);
        hold.release.store(true, Ordering::Release);
        x.idle(1).unwrap();
        assert_eq!(0, x.rows().counts.skipped);
        assert_eq!(1, x.rows().states.len());
        x.close();
    }

    /// Mirrors `rows_borrowed_test.zig:168`.
    #[test]
    fn a_nontransient_family_still_defers_an_eviction_only_save() {
        let mut x = Fixture::open("borrowed-ordinary", Spill::Evicted, false, 1 << 20).unwrap();
        let tokens = fixture::prompt(75);
        x.keep(&tokens, 1000);
        assert_eq!(1, x.rows().queue.len());
        assert_eq!(0, x.family.0.borrow().gathered);
        assert!(x.rows().worker.is_none());
        x.store.remove(0);
        x.settle().unwrap();
        assert_eq!(1, x.rows().counts.writes);
        x.close();
    }

    fn tick() -> Option<u64> {
        Some(100)
    }

    fn free_disk(_: &str) -> Option<u64> {
        Some(1 << 30)
    }

    /// Mirrors `rows_borrowed_test.zig:210`.
    #[test]
    fn a_same_name_keep_waits_for_the_older_write_instead_of_losing_its_save() {
        let hold = Arc::new(Gate::new(Mode::FirstFails, false, true));
        let mut x = Fixture::open("borrowed-same-name", Spill::Off, false, 1 << 20).unwrap();
        transient(&x);
        {
            let r = x.rows_mut();
            r.admission.set_clock(tick);
            r.admission.set_free(free_disk);
            r.file_io = hold.io();
        }
        let tokens = fixture::prompt(77);
        x.keep(&tokens, 1000); // A stages a whole image and holds in its first append
        Gate::wait(&hold.entered).unwrap();
        x.store.remove(0); // A leaves RAM; its write in flight will fail after release
        let heard = Rc::new(RefCell::new(Heard::default()));
        SINK.with(|s| *s.borrow_mut() = Some(heard.clone()));
        let releaser = release_after(hold.clone(), 2000);
        x.keep(&tokens, 1000);
        releaser.join().unwrap();
        SINK.with(|s| *s.borrow_mut() = None);
        let text = heard.borrow().text().to_string();
        assert!(text.contains("waiting for the earlier write"), "{text}");
        // The older write fails; the retry is refused by the brake it armed,
        // and the refusal is recorded.
        let r = x.rows();
        assert_eq!(1, r.counts.failed);
        assert_eq!(1, r.counts.skipped);
        assert_eq!("NoSpaceLeft", r.failures.records[0].as_ref().unwrap().err);
        assert_eq!(
            "UnderFreeDiskFloor",
            r.failures.records[1].as_ref().unwrap().err
        );
        assert_eq!(0, r.admission.reserved);
        assert_eq!(0, fixture::files(&r.dir, ".part"));
        x.close();
    }

}
