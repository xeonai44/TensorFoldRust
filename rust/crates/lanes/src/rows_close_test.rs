//! Close-time spill uses the eviction image, capacity rules and bounded
//! writer with RAM snapshots still alive.
//!
//! Port of `zig/src/core/rows_close_test.zig` (165 lines): all walks,
//! including the blocked spill-only flush deadline walk through the file-IO
//! `Gate`.

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use crate::prompt_cache::{Snapshots, Store};
    use crate::rows_async_fixture::{self as fixture, Fixture};
    use crate::rows_fake::Fake;
    use crate::rows_store::{Options, Rows, Spill};
    use crate::rows_test_wait as waits;

    fn drain(x: &mut Fixture) -> usize {
        x.store.rows_drain(waits::deadline())
    }

    /// Mirrors `rows_close_test.zig:12`.
    #[test]
    fn spill_only_flushes_more_than_eight_ram_states_newest_first_without_ordinary_idle_writes() {
        let mut x = Fixture::open("close-order", Spill::Evicted, false, 1 << 20).unwrap();
        let mut tokens = [[0u32; 1100]; 12];
        for (i, p) in tokens.iter_mut().enumerate() {
            *p = fixture::prompt(100 + i as u32);
        }
        for p in &tokens {
            x.keep(p, 600);
        }
        assert!(!x.store.rows_pending() && !x.store.rows_ready());
        assert!(!x.store.rows_step(crate::rows_slice::IDLE_SLICE_NS));
        assert_eq!(0, x.rows().states.len());
        assert_eq!(0, drain(&mut x));
        assert_eq!(12, x.rows().states.len());
        assert_eq!(0, x.rows().counts.skipped);
        for (i, s) in x.rows().states.iter().enumerate() {
            assert_eq!(s.tokens.as_slice(), &tokens[11 - i][..601]);
        }
        x.close();
    }

    /// Mirrors `rows_close_test.zig:28`.
    #[test]
    fn planned_snapshots_have_eviction_file_bytes_and_restore_the_same_image() {
        let mut closed =
            Fixture::open("close-bytes", Spill::Evicted, false, 1 << 20).unwrap();
        let mut evicted =
            Fixture::open("close-eviction", Spill::Evicted, false, 1 << 20).unwrap();
        let tokens = fixture::prompt(120);
        for x in [&mut closed, &mut evicted] {
            x.family.with(|f| {
                f.planned = true;
                f.starts = vec![0, 256, 512, 768, 900];
                f.spans = vec![[400, 450]];
            });
            x.store.rules.planned = true;
            x.rows_mut().keying.planned = true;
            x.keep(&tokens, 900);
        }
        evicted.store.remove(0);
        evicted.settle().unwrap();
        assert_eq!(0, drain(&mut closed));
        assert_eq!(1, closed.rows().states.len());
        let name = closed.rows().states[0].name;
        let state = format!(
            "{}.st",
            std::str::from_utf8(&tensorfold_core::rows_chain::hex(&name)).unwrap()
        );
        assert_eq!(
            fixture::digest(&evicted.rows().dir, &state).unwrap(),
            fixture::digest(&closed.rows().dir, &state).unwrap()
        );
        let stems: Vec<_> = closed.rows().blocks.keys().copied().collect();
        for stem in stems {
            let block = format!(
                "{}.blk",
                std::str::from_utf8(&tensorfold_core::rows_chain::hex(&stem)).unwrap()
            );
            assert_eq!(
                fixture::digest(&evicted.rows().dir, &block).unwrap(),
                fixture::digest(&closed.rows().dir, &block).unwrap()
            );
        }
        let saved = {
            let Store { disk, family, .. } = &mut closed.store;
            crate::rows_read::read(disk.as_mut().unwrap(), family, 0).unwrap()
        };
        closed.family.restore(std::ptr::null_mut(), &saved).unwrap();
        closed.family.drop_saved(saved);
        assert!(closed.family.0.borrow().restored_ok);
        closed.close();
        evicted.close();
    }

    /// Mirrors `rows_close_test.zig:62`.
    #[test]
    fn the_cap_keeps_the_newest_ram_state_instead_of_replacing_it_with_an_older_flush() {
        for spill in [Spill::Evicted, Spill::Finish] {
            for synchronous in [false, true] {
                capped(spill, synchronous);
            }
        }
    }

    /// Upstream: `rows_close_test.zig:69  fn capped`.
    fn capped(spill: Spill, synchronous: bool) {
        let mut x = Fixture::open("close-cap", spill, synchronous, 1 << 20).unwrap();
        let old = fixture::prompt(130);
        x.keep(&old, 600);
        x.store.remove(0);
        x.settle().unwrap();
        let held = x.rows().held();
        x.rows_mut().cap = held;
        let middle = fixture::prompt(131);
        let newest = fixture::prompt(132);
        for p in [&middle, &newest] {
            x.family.with(|f| f.prompt = p.to_vec());
            let (starts, spans) = {
                let f = x.family.0.borrow();
                (f.starts.clone(), f.spans.clone())
            };
            assert!(x.store.keep(
                p,
                600,
                std::ptr::null_mut(),
                &starts,
                &spans
            ));
        }
        let _ = drain(&mut x);
        assert!(x.rows().held() <= x.rows().cap);
        assert_eq!(1, x.rows().states.len());
        assert!(x.rows().best(&newest, &[], &[], 0).is_some());
        assert!(x.rows().best(&middle, &[], &[], 0).is_none());
        assert!(x.rows().best(&old, &[], &[], 0).is_none());
        let cap = x.rows().cap;
        let root = x.root.clone();
        {
            let mut f2 = Fake::default();
            let reopened = Rows::open(
                &mut f2,
                Options {
                    root,
                    identity: 7,
                    cap,
                    daily: 1 << 30,
                    floor: 0,
                    lookahead: 1,
                    spill: Spill::Evicted,
                    cadence: Some(crate::rows_cadence::Policy::default()),
                    ..Options::default()
                },
            )
            .unwrap();
            assert!(reopened.held() <= cap);
            assert_eq!(1, reopened.states.len());
            assert!(reopened.best(&newest, &[], &[], 0).is_some());
        }
        x.close();
    }

    /// Mirrors `rows_close_test.zig:96`.
    #[test]
    fn finishing_an_earlier_eviction_leaves_cap_space_available_to_the_newer_ram_conversation() {
        let mut x = Fixture::open("close-pending", Spill::Evicted, false, 1 << 20).unwrap();
        let old = fixture::prompt(135);
        x.keep(&old, 600);
        x.store.remove(0);
        let w = x.rows().worker.clone().unwrap();
        let end = waits::deadline();
        while !w.ready() && crate::rows_io::now_ns() < end {
            crate::rows_io::nap();
        }
        assert!(w.ready());
        let reserved = w.reserved();
        x.rows_mut().cap = reserved;
        let newest = fixture::prompt(136);
        x.keep(&newest, 600);
        assert_eq!(0, x.rows().states.len());
        assert_eq!(0, drain(&mut x));
        assert_eq!(1, x.rows().states.len());
        assert!(x.rows().best(&newest, &[], &[], 0).is_some());
        assert!(x.rows().held() <= x.rows().cap);
        x.close();
    }

    /// Mirrors `rows_close_test.zig:116`.
    #[test]
    fn a_blocked_spill_only_flush_cannot_hold_shutdown_past_its_deadline() {
        let mut x = Fixture::open("close-deadline", Spill::Evicted, false, 1 << 20).unwrap();
        let gate = fixture::Gate::default();
        x.rows_mut().file_io = gate.io();
        let tokens = fixture::prompt(140);
        x.keep(&tokens, 600);
        x.store.remove(0);
        fixture::Gate::wait(&gate.entered).unwrap();
        let next = fixture::prompt(141);
        x.keep(&next, 600);
        let left = x.store.rows_drain(crate::rows_io::now_ns());
        assert!(!gate.left.load(Ordering::Acquire));
        gate.release.store(true, Ordering::Release);
        fixture::Gate::wait(&gate.left).unwrap();
        assert_eq!(2, left);
        assert!(x.rows().stopped && x.rows().worker.is_none());
        assert_eq!(0, x.rows().states.len());
        assert_eq!(0, x.rows().admission.reserved);
        x.close();
    }

    /// Mirrors `rows_close_test.zig:138`.
    #[test]
    fn an_expired_deadline_starts_no_spill_work() {
        let mut x = Fixture::open("close-expired", Spill::Evicted, false, 1 << 20).unwrap();
        let tokens = fixture::prompt(150);
        x.keep(&tokens, 600);
        assert_eq!(
            1,
            x.store.rows_drain(crate::rows_io::now_ns())
        );
        assert!(x.rows().worker.is_none());
        assert_eq!(0, fixture::files(&x.rows().dir, ".st"));
        x.close();
    }

    /// Mirrors `rows_close_test.zig:148`.
    #[test]
    fn without_spill_the_learned_state_queue_and_eviction_behavior_are_unchanged() {
        let mut x = Fixture::open("close-off", Spill::Off, false, 1 << 20).unwrap();
        let old = fixture::prompt(160);
        x.family.with(|f| {
            f.prompt = old.to_vec();
            f.at = 600;
        });
        assert!(x.store.keep(
            &old,
            600,
            std::ptr::null_mut(),
            &[],
            &[]
        ));
        x.store.remove(0);
        assert!(x.rows().worker.is_none() && x.rows().queue.is_empty());
        let kept = fixture::prompt(161);
        x.family.with(|f| f.prompt = kept.to_vec());
        assert!(x.store.keep(
            &kept,
            600,
            std::ptr::null_mut(),
            &[],
            &[]
        ));
        assert!(x.store.rows_pending());
        assert_eq!(0, drain(&mut x));
        assert_eq!(1, x.rows().states.len());
        assert!(x.rows().best(&kept, &[], &[], 0).is_some());
        assert!(x.rows().best(&old, &[], &[], 0).is_none());
        x.close();
    }
}
