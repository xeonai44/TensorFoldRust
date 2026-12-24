//! An OverCap skip says why: the sums under --learn-gib, and the other
//! identity the sweep could not size or remove.
//!
//! Port of `zig/src/core/rows_over_test.zig` (94 lines).

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use crate::prompt_cache::{Rules, Snapshots, Store};
    use crate::rows_fake::Fake;
    use crate::rows_io::now_ns;
    use crate::rows_slice::IDLE_SLICE_NS;
    use crate::rows_store::{Options, attach};
    use tensorfold_core::prompt_cache_note::{Heard, SINK};

    const OTHER: &str = "0123456789abcdef";

    fn hear() -> Rc<RefCell<Heard>> {
        let heard = Rc::new(RefCell::new(Heard::default()));
        SINK.with(|s| *s.borrow_mut() = Some(heard.clone()));
        heard
    }

    fn stop_hearing() {
        SINK.with(|s| *s.borrow_mut() = None);
    }

    /// A save of 1,400 tokens beside an other identity of 128 MiB (sparse)
    /// under a 64 MiB cap; what the log heard.
    ///
    /// Upstream: `rows_over_test.zig:11  fn save`.
    fn save(root: &str, heard: &Rc<RefCell<Heard>>, sync: bool) -> Store<Fake> {
        let prompt: Vec<u32> = (0..1500).map(|i| 13 + i * 7).collect();
        let f = Fake::default();
        f.with(|x| {
            x.prompt = prompt.clone();
            x.at = 1400;
        });
        let mut store = Store::new(
            f,
            Rules {
                min_prompt: 0,
                min_gap: 1,
                lookahead: 1,
                ..Rules::default()
            },
            1 << 30,
        );
        attach(
            &mut store,
            Options {
                sync_writes: sync,
                root: root.to_string(),
                identity: 6193,
                cap: 64 << 20,
                floor: 0,
                daily: 1 << 30,
                lookahead: 1,
                reclaim_others: true,
                cadence: Some(crate::rows_cadence::Policy::default()),
                ..Options::default()
            },
        )
        .unwrap();
        SINK.with(|s| *s.borrow_mut() = Some(heard.clone()));
        assert!(store.keep(
            &prompt,
            1400,
            std::ptr::null_mut(),
            &[],
            &[]
        ));
        while store.rows_step(IDLE_SLICE_NS) {}
        stop_hearing();
        let r = store.disk.as_ref().unwrap();
        assert_eq!(0, r.states.len());
        assert_eq!(1, r.counts.skipped);
        store
    }

    fn root(tag: &str) -> String {
        let root = std::env::temp_dir().join(format!(
            "tf-rows-over-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root.to_string_lossy().into_owned()
    }

    /// A 128 MiB sparse blob under the other identity's directory.
    ///
    /// Upstream: `rows_over_test.zig:33  fn sibling`.
    fn sibling(root: &str) {
        let dir = format!("{root}/{OTHER}");
        std::fs::create_dir_all(&dir).unwrap();
        let file = std::fs::File::create(format!("{dir}/blob")).unwrap();
        file.set_len(128 << 20).unwrap();
    }

    fn cleanup(root: &str) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(
                format!("{root}/{OTHER}"),
                std::fs::Permissions::from_mode(0o700),
            );
        }
        let _ = std::fs::remove_dir_all(root);
    }

    /// Mirrors `rows_over_test.zig:39`.
    #[test]
    fn the_skip_names_the_sums_and_the_other_identity_the_sweep_could_not_remove() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            // SAFETY: geteuid reads the process credential and touches no
            // memory; upstream skips the read-only-directory walk as root
            // (root unlinks in a read-only directory).
            if unsafe { libc::geteuid() } == 0 {
                return;
            }
            let root = root("unlink");
            sibling(&root);
            std::fs::set_permissions(
                format!("{root}/{OTHER}"),
                std::fs::Permissions::from_mode(0o500),
            )
            .unwrap();
            for sync in [true, false] {
                let heard = hear();
                let store = save(&root, &heard, sync);
                stop_hearing();
                let h = heard.borrow();
                let text = h.text();
                assert!(
                    text.contains(
                        " (OverCap: 128 MiB in other identities, 0 MiB of this one's and "
                    ),
                    "{text}"
                );
                assert!(
                    text.contains(&format!(
                        " MiB new are over the 64 MiB cap; other identity {OTHER} was not removed (LearnedUnlink); this identity has no state of its own left to evict)\n"
                    )),
                    "{text}"
                );
                let r = store.disk.as_ref().unwrap();
                assert!(r.over.refused.is_some() && r.over.empty);
            }
            cleanup(&root);
        }
    }

    /// Mirrors `rows_over_test.zig:65`.
    #[test]
    fn the_skip_names_the_other_identity_that_could_not_be_sized() {
        let root = root("unsized");
        sibling(&root);
        std::fs::create_dir_all(format!("{root}/{OTHER}/parts")).unwrap();
        for sync in [true, false] {
            let heard = hear();
            let _store = save(&root, &heard, sync);
            stop_hearing();
            let h = heard.borrow();
            let text = h.text();
            let want = format!(
                " (OverCap: the other identities under the root could not be sized: {OTHER} (LearnedDirectoryType))\n"
            );
            assert!(text.ends_with(&want), "{text}");
        }
        cleanup(&root);
    }

    /// Mirrors `rows_over_test.zig:80`.
    #[test]
    fn a_save_larger_than_the_cap_alone_still_names_the_sums_it_was_weighed_against() {
        let root = root("larger");
        sibling(&root);
        let prompt = [13u32, 20];
        let mut f = Fake::default();
        f.with(|x| {
            x.prompt = prompt.to_vec();
            x.at = 2;
        });
        let r = crate::rows_store::Rows::open(
            &mut f,
            Options {
                root: root.clone(),
                identity: 6193,
                cap: 64 << 20,
                floor: 0,
                daily: 1 << 30,
                lookahead: 1,
                reclaim_others: true,
                cadence: Some(crate::rows_cadence::Policy::default()),
                ..Options::default()
            },
        )
        .unwrap();
        let mut r = r;
        assert!(!r.room(&mut f, r.cap + (1 << 20)));
        assert_eq!(
            "128 MiB in other identities, 0 MiB of this one's and 65 MiB new are over the 64 MiB cap",
            r.over.format()
        );
        assert!(now_ns() > 0);
        let _ = Snapshots::bytes(&f, 1);
        drop(r);
        cleanup(&root);
    }
}
