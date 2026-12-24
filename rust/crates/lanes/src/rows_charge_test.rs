//! A family can save a small resident record yet need a whole image when
//! restoring from disk.
//!
//! Port of `zig/src/core/rows_charge_test.zig` (72 lines).

#[cfg(test)]
mod tests {
    use crate::prompt_cache::{Rules, Snapshots, Store};
    use crate::rows_fake::{Fake, Kept, fresh};
    use crate::rows_io::now_ns;
    use crate::rows_store::{self, Options, Spill};

    fn rules() -> Rules {
        Rules {
            min_prompt: 0,
            min_gap: 1,
            lookahead: 1,
            ..Rules::default()
        }
    }

    fn options(root: &str) -> Options {
        Options {
            sync_writes: true,
            root: root.to_string(),
            identity: 1572,
            cap: 1 << 26,
            floor: 0,
            daily: 1 << 28,
            lookahead: 1,
            spill: Spill::Off,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        }
    }

    fn seed(root: &str, prompt: &[u32]) {
        let f = Fake::default();
        f.with(|x| {
            x.prompt = prompt.to_vec();
            x.at = 1400;
        });
        let mut s = Store::new(f.clone(), rules(), 1 << 30);
        rows_store::attach(&mut s, options(root)).unwrap();
        assert!(s.keep(prompt, 1400, std::ptr::null_mut(), &[], &[]));
        let left = s.rows_drain(now_ns() + 3_000_000_000);
        assert_eq!(0, left);
        assert_eq!(1, s.disk.as_ref().unwrap().states.len());
    }

    /// Mirrors `rows_charge_test.zig:34`.
    #[test]
    fn actual_blank_size_gates_selection_before_allocation_and_is_charged_until_eviction() {
        let dir = std::env::temp_dir().join(format!("tf-charge-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let dir_s = dir.to_string_lossy().into_owned();
        let prompt: Vec<u32> = (0..1500).map(|i| 13 + i * 7).collect();
        seed(&dir_s, &prompt);
        let needed = Snapshots::bytes(&Fake::default(), 1400);
        for tight in [true, false] {
            let f = Fake::default();
            f.with(|x| {
                x.prompt = prompt.clone();
                x.small_bytes = Some(16);
                x.actual_charged = true;
                x.blank_bytes_actual = true;
            });
            let budget = if tight { needed - 1 } else { needed };
            let mut s = Store::new(f.clone(), rules(), budget);
            rows_store::attach(&mut s, options(&dir_s)).unwrap();
            let chosen = crate::rows_select::choose(&mut s, &prompt, &[], &[], None);
            assert_eq!(!tight, chosen.restore.is_some());
            let plan = s.begin(&prompt, 0, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(if tight { 0 } else { 1400 }, plan.from);
            assert_eq!(if tight { 0 } else { 1 }, f.0.borrow().blanks);
            assert_eq!(if tight { 0 } else { needed }, s.held);
            if !tight {
                let entry = &s.entries[0];
                let actual = entry
                    .saved
                    .downcast_ref::<Kept>()
                    .map(|k| k.img.borrow().len() as u64)
                    .expect("the fake's state");
                assert_eq!(actual, entry.bytes);
                let mut fam = f.clone();
                let sum = fam.pass(&mut s, &plan);
                assert_eq!(fresh(&prompt), sum);
                assert!(f.0.borrow().restored_ok);
                s.remove(0);
                assert_eq!(0, f.0.borrow().live);
                assert_eq!(0, s.held);
            }
            s.clear();
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
