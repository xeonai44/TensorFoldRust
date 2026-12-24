//! Mutable backend rows are captured while readable, before allocation-free
//! expiry reclaims their location.
//!
//! Port of `zig/src/core/rows_expiry_test.zig` (142 lines): the expiry spill
//! walks are mirrored; the failing-allocator walk is not (Rust has no failing
//! allocator seam) and the allocation-free expiry assertion in the first walk
//! is reduced to the invariant that expiry gathers nothing.

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use crate::prompt_cache::{Rules, Snapshots, Store};
    use crate::rows_fake::{Fake, Kept, fresh};
    use crate::rows_store::{self, Options, Spill};
    use tensorfold_core::prompt_cache_note::{Heard, SINK};

    fn root(tag: &str) -> String {
        let dir = std::env::temp_dir().join(format!("tf-expiry-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.to_string_lossy().into_owned()
    }

    fn rules() -> Rules {
        Rules {
            lookahead: 1,
            min_prompt: 0,
            min_gap: 1,
            ..Rules::default()
        }
    }

    fn open(f: &Fake, root: &str, identity: u64, spill: Spill, sync: bool) -> Store<Fake> {
        let mut s = Store::new(f.clone(), rules(), 1 << 30);
        rows_store::attach(
            &mut s,
            Options {
                root: root.to_string(),
                identity,
                cap: 1 << 30,
                floor: 0,
                daily: 1 << 30,
                lookahead: 1,
                spill,
                sync_writes: sync,
                cadence: Some(crate::rows_cadence::Policy::default()),
                ..Options::default()
            },
        )
        .unwrap();
        s
    }

    /// The expiry spill walk for one writer/spill mode.
    ///
    /// Upstream: `rows_expiry_test.zig:17  fn run`.
    fn run(sync: bool, spill: Spill) {
        let tag = format!(
            "{}-{sync}",
            match spill {
                Spill::Off => "off",
                Spill::Evicted => "evicted",
                Spill::Finish => "finish",
            }
        );
        let dir = root(&tag);
        let f = Fake::default();
        f.with(|x| x.transient_from = Some(900));
        let mut store = open(&f, &dir, 7, spill, sync);
        let tokens: Vec<u32> = (1..=1200).collect();
        f.with(|x| {
            x.prompt = tokens.clone();
            x.at = 600;
        });
        assert!(store.keep(&tokens, 600, std::ptr::null_mut(), &[], &[]));
        if spill == Spill::Off {
            crate::rows_test_wait::published(&mut store).unwrap();
        }
        store.remove(0); // the old depth reaches disk through ordinary eviction
        crate::rows_test_wait::published(&mut store).unwrap();
        // No new LRU eviction occurs: only the family invalidates the next state.
        f.with(|x| x.at = 900);
        assert!(store.keep(&tokens, 900, std::ptr::null_mut(), &[], &[]));
        let saved_ptr = Fake::saved_ptr(&store.entries[0].saved) as usize;
        let before = f.0.borrow().gathered;
        store.expired_ptr(saved_ptr);
        assert_eq!(before, f.0.borrow().gathered);
        {
            let k = store.entries[0]
                .saved
                .downcast_ref::<Kept>()
                .expect("the fake's saved state");
            k.img.borrow_mut().fill(0xa5); // the shared pool reused its rows
        }
        store.collect_expired();
        crate::rows_test_wait::published(&mut store).unwrap();
        assert_eq!(2, store.disk.as_ref().unwrap().counts.writes);
        let idx = store
            .disk
            .as_ref()
            .unwrap()
            .best(&tokens, &[], &[], 0)
            .expect("the 900 state on disk");
        assert_eq!(900, store.disk.as_ref().unwrap().states[idx].at);
        f.with(|x| x.gathers = Some(0)); // a recall must use the disk's staged bytes
        let plan = store.begin(&tokens, 0, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(900, plan.from);
        let mut fam = f.clone();
        let _ = fam.pass(&mut store, &plan);
        assert!(f.0.borrow().restored_ok);
        assert_eq!(fresh(&tokens), f.0.borrow().sum);
        // A deterministic target's next tokens depend on all prompt rows.
        let mut resumed = f.0.borrow().sum;
        let mut fresh_sum = fresh(&tokens);
        for _ in 0..32 {
            let got: u32 = resumed as u32 ^ (resumed >> 32) as u32;
            let want: u32 = fresh_sum as u32 ^ (fresh_sum >> 32) as u32;
            assert_eq!(want, got);
            resumed = resumed.wrapping_mul(31).wrapping_add(u64::from(got));
            fresh_sum = fresh_sum.wrapping_mul(31).wrapping_add(u64::from(want));
        }
        store.clear();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_expiry_test.zig:61`.
    #[test]
    fn the_latest_family_expired_depth_restores_its_complete_image_and_fresh_reply() {
        for sync in [true, false] {
            for spill in [Spill::Evicted, Spill::Finish, Spill::Off] {
                run(sync, spill);
            }
        }
    }

    /// Mirrors `rows_expiry_test.zig:66`.
    #[test]
    fn an_unreadable_image_reports_one_refusal_before_allocation_free_expiry() {
        for sync in [true, false] {
            let dir = root(&format!("fail-{sync}"));
            let f = Fake::default();
            f.with(|x| {
                x.transient_from = Some(900);
                x.gathers = Some(0);
            });
            let mut store = open(&f, &dir, 17 + u64::from(sync), Spill::Evicted, sync);
            let heard = Rc::new(RefCell::new(Heard::default()));
            SINK.with(|s| *s.borrow_mut() = Some(heard.clone()));
            let tokens = vec![7u32; 1000];
            f.with(|x| {
                x.prompt = tokens.clone();
                x.at = 900;
            });
            assert!(store.keep(&tokens, 900, std::ptr::null_mut(), &[], &[]));
            let saved_ptr = Fake::saved_ptr(&store.entries[0].saved) as usize;
            store.expired_ptr(saved_ptr);
            store.collect_expired();
            SINK.with(|s| *s.borrow_mut() = None);
            let text = heard.borrow().text().to_string();
            assert_eq!(1, text.matches("900 tokens").count(), "{text}");
            assert!(text.contains("GatherFailed"), "{text}");
            assert_eq!(0, store.disk.as_ref().unwrap().states.len());
            store.clear();
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
