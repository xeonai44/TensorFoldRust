//! Spill-store safety tests: a state over the cap is refused before anything
//! goes for it; the free-disk floor refuses before cap eviction; age expiry
//! keeps unknown/future timestamps and other builds' directories.
//!
//! Port of `zig/src/core/rows_spill_safety_test.zig` (210 lines).

#[cfg(test)]
mod tests {
    use crate::prompt_cache::{Rules, Store};
    use crate::rows_expiry;
    use crate::rows_fake::Fake;
    use crate::rows_store::{self, Options, Spill};
    use crate::rows_test_wait as waits;
    use tensorfold_core::rows_chain;
    use tensorfold_core::rows_file;

    fn rules() -> Rules {
        Rules {
            lookahead: 1,
            min_gap: 1,
            min_prompt: 0,
            ..Rules::default()
        }
    }

    fn root_for(tag: &str, sync: bool) -> String {
        let root = std::env::temp_dir().join(format!(
            "tf-neon-s11-{tag}-{sync}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        root.to_string_lossy().into_owned()
    }

    /// A store over the fake family, two states of `tokens` kept (at 300 and
    /// 600) and written.
    struct Rig {
        f: Fake,
        store: Store<Fake>,
        root: String,
        tokens: Vec<u32>,
    }

    impl Rig {
        fn open(tag: &str, sync: bool, cap: u64) -> Rig {
            let root = root_for(tag, sync);
            let tokens: Vec<u32> = (1..=1200).collect();
            let f = Fake::default();
            f.with(|x| x.prompt = tokens.clone());
            let mut store = Store::new(f.clone(), rules(), 1 << 30);
            rows_store::attach(
                &mut store,
                Options {
                    root: root.clone(),
                    identity: 7,
                    cap,
                    daily: 1 << 40,
                    floor: 0,
                    lookahead: 1,
                    spill: Spill::Off,
                    sync_writes: sync,
                    cadence: Some(crate::rows_cadence::Policy::default()),
                    ..Options::default()
                },
            )
            .unwrap();
            Rig {
                f,
                store,
                root,
                tokens,
            }
        }

        fn keep(&mut self, at: u32) {
            self.f.with(|x| x.at = at);
            assert!(self.store.keep(
                &self.tokens,
                at,
                std::ptr::null_mut(),
                &[],
                &[]
            ));
            waits::published(&mut self.store).unwrap();
        }

        fn room(&mut self, bytes: u64) -> bool {
            let Rig { f, store, .. } = self;
            store.disk.as_mut().unwrap().room(f, bytes)
        }

        fn expire(&mut self, force: bool) {
            let Rig { f, store, .. } = self;
            rows_expiry::expire(store.disk.as_mut().unwrap(), f, force);
        }

        fn close(mut self) {
            self.store.clear();
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    fn exists(p: &str) -> bool {
        std::path::Path::new(p).exists()
    }

    fn no_space(_: &str) -> Option<u64> {
        Some(0)
    }

    /// Mirrors `rows_spill_safety_test.zig:56`.
    #[test]
    fn a_state_over_the_cap_is_refused_before_anything_on_disk_goes_for_it() {
        for sync in [true, false] {
            let mut x = Rig::open("cap", sync, 1 << 30);
            x.keep(300);
            let before = x.store.disk.as_ref().unwrap().states.len();
            assert!(before >= 1);
            let cap = x.store.disk.as_ref().unwrap().cap;
            assert!(!x.room(cap + 1));
            assert_eq!(before, x.store.disk.as_ref().unwrap().states.len());
            assert_eq!(0, x.store.disk.as_ref().unwrap().counts.evicted);
            x.close();
        }
    }

    /// Mirrors `rows_spill_safety_test.zig:70`.
    #[test]
    fn the_free_disk_floor_refuses_a_write_before_the_cap_evicts_a_state_for_it() {
        for sync in [true, false] {
            let mut x = Rig::open("floor", sync, 1 << 30);
            x.keep(300);
            let (held, first) = {
                let r = x.store.disk.as_ref().unwrap();
                (r.held(), r.states[0].name)
            };
            // a cap the next state can only meet by evicting the first, and
            // no free disk at all
            let r = x.store.disk.as_mut().unwrap();
            r.cap = held + 1;
            r.admission.set_free(no_space);
            x.f.with(|f| f.at = 900);
            assert!(x.store.keep(
                &x.tokens,
                900,
                std::ptr::null_mut(),
                &[],
                &[]
            ));
            let _ = waits::published(&mut x.store);
            let r = x.store.disk.as_ref().unwrap();
            assert_eq!(0, r.counts.evicted);
            assert!(r.states.iter().any(|st| st.name == first)); // first state stays on disk
            x.close();
        }
    }

    /// Mirrors `rows_spill_safety_test.zig:91`.
    #[test]
    fn states_past_spill_max_age_are_forgotten_and_newer_ones_stay() {
        let mut x = Rig::open("age", true, 1 << 30);
        x.keep(300);
        x.keep(600);
        assert!(x.store.disk.as_ref().unwrap().states.len() >= 2);
        for st in &x.store.disk.as_ref().unwrap().states {
            assert!(st.written_s.unwrap_or(0) > 0); // stamped when written
        }
        let old = x.store.disk.as_ref().unwrap().states[0].name;
        let n = x.store.disk.as_ref().unwrap().states.len();
        {
            let wall = rows_expiry::wall_seconds().expect("the wall clock");
            let r = x.store.disk.as_mut().unwrap();
            r.max_age_s = 3600;
            r.states[0].written_s = Some(wall - 7200); // written two hours ago
        }
        x.expire(true);
        let r = x.store.disk.as_ref().unwrap();
        assert_eq!(n - 1, r.states.len());
        assert!(r.states.iter().all(|st| st.name != old));
        let hex = rows_chain::hex(&old);
        let stem = std::str::from_utf8(&hex).unwrap();
        let p = rows_file::path(&r.dir, stem, ".st", false);
        assert!(!exists(&p));
        x.close();
    }

    /// Mirrors `rows_spill_safety_test.zig:113`.
    #[test]
    fn forgetting_leaves_other_builds_files_alone() {
        let mut x = Rig::open("forget", true, 1 << 30);
        x.keep(300);
        // an older build's set beside this one's
        let other = format!("{}/0123456789abcdef", x.root);
        std::fs::create_dir(&other).unwrap();
        let f = format!("{other}/00112233445566778899aabbccddeeff.st");
        std::fs::write(&f, b"prompt").unwrap();
        let held = x.store.disk.as_ref().unwrap().held();
        assert_eq!(held, x.store.disk.as_mut().unwrap().forget_all());
        assert_eq!(0, x.store.disk.as_ref().unwrap().states.len());
        assert!(exists(&f));
        x.close();
    }

    /// Mirrors `rows_spill_safety_test.zig:134`.
    #[test]
    fn a_failed_timestamp_read_has_no_timestamp() {
        let x = Rig::open("missing-mtime", true, 1 << 30);
        let missing = format!("{}/missing", x.root);
        assert_eq!(None, rows_expiry::modified(&missing, true));
        x.close();
    }

    /// Mirrors `rows_spill_safety_test.zig:144`.
    #[test]
    fn a_state_without_a_timestamp_survives_age_expiry() {
        let mut x = Rig::open("unknown-age", true, 1 << 30);
        x.keep(300);
        assert_eq!(1, x.store.disk.as_ref().unwrap().states.len());
        {
            let r = x.store.disk.as_mut().unwrap();
            r.states[0].written_s = None;
            r.max_age_s = 3600;
        }
        x.expire(true);
        let r = x.store.disk.as_ref().unwrap();
        assert_eq!(1, r.states.len());
        assert_eq!(None, r.states[0].written_s);
        x.close();
    }

    /// Mirrors `rows_spill_safety_test.zig:157`.
    #[test]
    fn a_future_timestamp_is_kept_and_reports_an_invalid_clock() {
        let mut x = Rig::open("future-age", true, 1 << 30);
        x.keep(300);
        {
            let wall = rows_expiry::wall_seconds().expect("the wall clock");
            let r = x.store.disk.as_mut().unwrap();
            r.states[0].written_s = Some(wall + 3600);
            r.max_age_s = 1;
        }
        x.expire(true);
        let r = x.store.disk.as_ref().unwrap();
        assert_eq!(1, r.states.len());
        assert!(r.expiry_clock_warned);
        x.close();
    }

    /// Mirrors `rows_spill_safety_test.zig:169`.
    #[test]
    fn automatic_age_expiry_leaves_other_builds_directories_alone() {
        use std::time::{Duration, SystemTime};
        let mut x = Rig::open("other-build-age", true, 1 << 30);
        let other = format!("{}/0123456789abcdef", x.root);
        std::fs::create_dir(&other).unwrap();
        let past = 946684800i64; // 2000-01-01, older than the one-second retention limit
        let dir = std::fs::File::open(&other).unwrap();
        dir.set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(past as u64))
            .unwrap();
        assert_eq!(Some(past), rows_expiry::modified(&other, true));
        x.store.disk.as_mut().unwrap().max_age_s = 1;
        x.expire(true);
        assert_eq!(Some(past), rows_expiry::modified(&other, true));
        x.close();
    }

    /// Mirrors `rows_spill_safety_test.zig:199`.
    #[test]
    fn a_clock_near_the_epoch_skips_age_expiry_and_warns() {
        let mut x = Rig::open("epoch-age", true, 1 << 30);
        x.keep(300);
        {
            let r = x.store.disk.as_mut().unwrap();
            r.states[0].written_s = Some(2);
            r.max_age_s = 3600;
        }
        {
            let Rig { f, store, .. } = &mut x;
            rows_expiry::expire_at(store.disk.as_mut().unwrap(), f, 30);
        }
        let r = x.store.disk.as_ref().unwrap();
        assert_eq!(1, r.states.len());
        assert!(r.expiry_clock_warned);
        x.close();
    }
}
