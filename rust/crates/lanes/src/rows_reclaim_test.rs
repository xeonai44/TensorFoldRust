//! Sibling identity directories under --learn-gib: off the cap by default,
//! counted and swept with reclaim_others.
//!
//! Port of `zig/src/core/rows_reclaim_test.zig` (94 lines).

#[cfg(test)]
mod tests {
    use crate::prompt_cache::{Rules, Store};
    use crate::rows_fake::Fake;
    use crate::rows_store::{self, Options};

    fn root_for(tag: &str) -> String {
        let root = std::env::temp_dir().join(format!(
            "tf-reclaim-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        root.to_string_lossy().into_owned()
    }

    fn exists(p: &str) -> bool {
        std::path::Path::new(p).is_dir()
    }

    /// A sibling identity directory under `root`, holding one file of `n`
    /// bytes.
    ///
    /// Upstream: `rows_reclaim_test.zig:20  fn sibling`.
    fn sibling(root: &str, n: usize) -> String {
        let dir = format!("{root}/0123456789abcdef");
        std::fs::create_dir(&dir).unwrap();
        let file = format!("{dir}/held.bin");
        let mut f = std::fs::File::create(&file).unwrap();
        use std::io::Write;
        let zeros = [0u8; 256];
        let mut left = n;
        while left > 0 {
            let take = left.min(zeros.len());
            f.write_all(&zeros[..take]).unwrap();
            left -= take;
        }
        dir
    }

    /// A store over the fake family at identity 7 under a fresh root.
    ///
    /// Upstream: `rows_reclaim_test.zig:39  const Rig`.
    struct Rig {
        family: Fake,
        store: Store<Fake>,
        root: String,
    }

    impl Rig {
        fn open(tag: &str, cap: u64, reclaim: bool) -> Rig {
            let root = root_for(tag);
            let family = Fake::default();
            let tokens: Vec<u32> = (1..=1200).collect();
            family.with(|f| f.prompt = tokens);
            let mut store = Store::new(
                family.clone(),
                Rules {
                    lookahead: 1,
                    min_gap: 1,
                    min_prompt: 0,
                    ..Rules::default()
                },
                1 << 30,
            );
            rows_store::attach(
                &mut store,
                Options {
                    root: root.clone(),
                    identity: 7,
                    cap,
                    daily: 1 << 40,
                    floor: 0,
                    lookahead: 1,
                    spill: rows_store::Spill::Off,
                    sync_writes: true,
                    reclaim_others: reclaim,
                    cadence: Some(crate::rows_cadence::Policy::default()),
                    ..Options::default()
                },
            )
            .unwrap();
            Rig {
                family,
                store,
                root,
            }
        }

        fn room(&mut self, bytes: u64) -> bool {
            let Rig {
                family, store, ..
            } = self;
            store
                .disk
                .as_mut()
                .unwrap()
                .room(family, bytes)
        }

        fn close(mut self) {
            self.store.clear();
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    /// Mirrors `rows_reclaim_test.zig:67`.
    #[test]
    fn a_sibling_identitys_bytes_no_longer_charge_the_cap_by_default() {
        let mut x = Rig::open("default", 100, false);
        let other = sibling(&x.root, 200); // twice the cap under a retired identity
        assert!(x.room(100)); // fresh store's own directory is empty: the cap is its own
        assert!(exists(&other)); // and the sibling is never swept
        x.close();
    }

    /// Mirrors `rows_reclaim_test.zig:77`.
    #[test]
    fn with_reclaim_the_sibling_counts_against_the_cap_and_goes_for_room() {
        let mut x = Rig::open("reclaim", 100, true);
        let other = sibling(&x.root, 200);
        assert!(x.room(50)); // 50 + sibling's 200 over the 100 cap: the sibling is swept
        assert!(!exists(&other));
        x.close();
    }

    /// Mirrors `rows_reclaim_test.zig:86`.
    #[test]
    fn with_reclaim_a_sibling_it_cannot_size_refuses_the_write_rather_than_evicting_itself() {
        let mut x = Rig::open("unsized", 100, true);
        let other = sibling(&x.root, 200);
        let parts = format!("{other}/parts");
        std::fs::create_dir(&parts).unwrap(); // a directory inside: not a state file
        assert!(!x.room(1)); // sizing fails, so nothing fits and nothing is removed
        assert!(exists(&other));
        std::fs::remove_dir(&parts).unwrap();
        x.close();
    }
}
