//! The rows store's end-to-end walks over the prompt-cache store and the
//! host-memory fake family (mirroring `rows_test.zig`'s first three).

#[cfg(test)]
mod tests {
    use crate::rows_store::{attach, Options};
    use crate::prompt_cache::{Rules, Store};
    use crate::rows_fake::{Fake, fresh};
    use std::path::PathBuf;

    fn rules() -> Rules {
        Rules { lookahead: 1, min_prompt: 0, min_gap: 1, ..Rules::default() }
    }

    fn options(root: &str) -> Options {
        Options {
            root: root.to_string(),
            identity: 7,
            cap: 1 << 34,
            floor: 0,
            daily: 1 << 40,
            lookahead: 1,
            sync_writes: true,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        }
    }

    fn root(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "tf-rows-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    fn prompt(head: u32, c: u32, n: u32) -> Vec<u32> {
        (0..head + n)
            .map(|i| {
                if i < head {
                    1000 + (i * 7 % 997)
                } else {
                    50_000 + c * 10_000 + i
                }
            })
            .collect()
    }

    fn open(root: &str) -> (Fake, Store<Fake>) {
        let family = Fake::default();
        let mut store = Store::new(family.clone(), rules(), 1 << 30);
        attach(&mut store, options(root)).unwrap();
        (family, store)
    }

    fn request(
        family: &Fake,
        store: &mut Store<Fake>,
        p: &[u32],
        history: u32,
    ) -> (u32, u64) {
        family.with(|f| f.prompt = p.to_vec());
        let plan = store.begin(p, history, &[], &[], std::ptr::null_mut(), &[]);
        let mut fam = family.clone();
        let sum = fam.pass(store, &plan);
        (plan.from, sum)
    }

    /// Mirrors `rows_test.zig:40`: a conversation's states outlive the server;
    /// a restart resumes from disk, equal to a fresh pass.
    #[test]
    fn a_conversations_states_outlive_the_server_and_a_restart_resumes_equal() {
        let dir = root("restart");
        let dir_s = dir.to_str().unwrap();
        let turn1 = prompt(0, 1, 1500);
        {
            let (family, mut store) = open(dir_s);
            let (_, sum) = request(&family, &mut store, &turn1, 1400);
            assert_eq!(sum, fresh(&turn1));
            assert!(store.rows_pending());
            let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
            let r = store.disk.as_ref().unwrap();
            assert_eq!(r.states.len(), 1);
            // 1400 tokens: 5 blocks of 256, and the ring's 1024..1280
            assert_eq!(r.blocks.len(), 6);
        }
        let (family, mut store) = open(dir_s);
        {
            let r = store.disk.as_ref().unwrap();
            assert_eq!(r.states.len(), 1);
        }
        let mut turn2 = turn1[..1401].to_vec();
        turn2.extend_from_slice(&[9, 8, 7, 6]);
        let (from, sum) = request(&family, &mut store, &turn2, 1404);
        assert_eq!(from, 1400);
        assert!(family.0.borrow().restored_ok);
        assert_eq!(sum, fresh(&turn2));
        assert_eq!(store.disk.as_ref().unwrap().counts.reads, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_test.zig:79`: a disk read takes a snapshot slot; with
    /// every slot held it frees one first, with none it reads nothing.
    #[test]
    fn a_disk_read_takes_a_snapshot_slot() {
        let dir = root("slots");
        let dir_s = dir.to_str().unwrap();
        let turn1 = prompt(0, 1, 1500);
        {
            let (family, mut store) = open(dir_s);
            let _ = request(&family, &mut store, &turn1, 1400);
            let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
        }
        let mut turn2 = turn1[..1401].to_vec();
        turn2.extend_from_slice(&[9, 8, 7, 6]);
        for most in [0usize, 1] {
            let family = Fake::default();
            family.with(|f| f.slots = Some(most));
            let mut store = Store::new(family.clone(), rules(), 1 << 30);
            attach(&mut store, options(dir_s)).unwrap();
            store.most = most;
            if most == 1 {
                let other = prompt(0, 2, 1200);
                let _ = request(&family, &mut store, &other, 1100);
                assert_eq!(store.entries.len(), 1);
            }
            let (from, sum) = request(&family, &mut store, &turn2, 1404);
            assert_eq!(from, if most == 0 { 0 } else { 1400 });
            assert_eq!(sum, fresh(&turn2));
            assert_eq!(store.disk.as_ref().unwrap().counts.reads, most as u64);
            assert!(store.entries.len() <= most);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_test.zig:119`: ten conversations with one head store its
    /// blocks once.
    #[test]
    fn ten_conversations_with_one_head_store_its_blocks_once() {
        let dir = root("head");
        let dir_s = dir.to_str().unwrap();
        let (family, mut store) = open(dir_s);
        for c in 0..10u32 {
            let p = prompt(2048, c, 600);
            let _ = request(&family, &mut store, &p, 2600);
            let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
        }
        let r = store.disk.as_ref().unwrap();
        assert_eq!(r.states.len(), 10);
        // the head's 7 once (its 8th reads token 2048), each tail's 3 and 2 of
        // its ring
        assert_eq!(r.blocks.len(), 7 + 10 * 5);
        let named: u64 = r.states.iter().map(|st| st.rows).sum();
        let stored: u64 = r.blocks.values().map(|b| b.bytes).sum();
        assert!(stored * 2 < named); // the head written once, named ten times
        let _ = std::fs::remove_dir_all(&dir);
    }
}
