//! Paired-store learned-disk walks: peer refusal backoff, peer fault
//! rollback, and under-cap victim planning before either half persists.
//!
//! Port of the two remaining paired walks of
//! `zig/src/core/prompt_cache_learn_test.zig` (290 lines, 8 walks): `:209`
//! "actual Store learn writes neither half on peer refusal, backs off, and
//! removes both halves after a peer fault" and `:256` "under-cap disk
//! pressure selects the same LRU victim before either half is persisted".
//! The other six walks are already mirrored in `prompt_cache.rs` tests and
//! `learned_fault_walks.rs`. Test-only. Labelled adaptations: unique temp
//! roots replace `/tmp/tf-pair-*`; the disk free/clock/release hooks are
//! module statics reset at each walk (upstream nests them as `Disk`
//! structs); the paired Fake's `disk_release` is a plain fn pointer.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::learned_disk::Admission;
use crate::prompt_cache::{Rules, Store};
use crate::prompt_cache_fake::Fake;
use crate::prompt_imprint::{Imprint, key_of};

struct TempRoot {
    path: String,
}

impl TempRoot {
    fn new(tag: &str) -> TempRoot {
        let path = std::env::temp_dir().join(format!("tf-learn-peer-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        TempRoot {
            path: path.to_string_lossy().into_owned(),
        }
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

static SPACE: AtomicU64 = AtomicU64::new(0);
static TICK: AtomicU64 = AtomicU64::new(100);

fn disk_free(_: &str) -> Option<u64> {
    Some(SPACE.load(Ordering::Relaxed))
}

fn disk_clock() -> Option<u64> {
    Some(TICK.load(Ordering::Relaxed))
}

fn disk_release() {
    SPACE.fetch_add(16, Ordering::Relaxed);
}

/// Mirrors `prompt_cache_learn_test.zig:209` "actual Store learn writes
/// neither half on peer refusal, backs off, and removes both halves after a
/// peer fault".
#[test]
fn actual_store_learn_writes_neither_half_on_peer_refusal_backs_off_and_removes_both_halves_after_a_peer_fault()
 {
    SPACE.store(10000, Ordering::Relaxed);
    TICK.store(100, Ordering::Relaxed);
    let root = TempRoot::new("refuse");
    let mut im = Imprint::open(&root.path, 51, 1 << 20).expect("the imprint opens");
    im.admission = Admission::with_readers(disk_free, disk_clock);
    im.admission.floor = 100;
    let fake = Fake::default().paired();
    {
        let mut f = fake.0.borrow_mut();
        f.at = 5;
        f.disk_need_bytes = 1;
    }
    let mut s = Store::new(
        fake.clone(),
        Rules {
            lookahead: 1,
            min_prompt: 0,
            min_gap: 1,
            ..Rules::default()
        },
        1 << 20,
    )
    .with_imprint(im);
    let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let _ = s.lookup(&prompt, 7, &[5], &[], &[]);
    for _ in 0..32 {
        assert!(s.keep(&prompt, 5, std::ptr::null_mut(), &[], &[]));
    }
    assert_eq!(fake.0.borrow().writes, 0);
    assert_eq!(fake.0.borrow().disk_peer_writes, 0);
    assert_eq!(fake.0.borrow().disk_queries, 1);
    TICK.fetch_add(100, Ordering::Relaxed);
    {
        let mut f = fake.0.borrow_mut();
        f.disk_need_bytes = 0;
        f.disk_fail_peer = true;
    }
    assert!(s.keep(&prompt, 5, std::ptr::null_mut(), &[], &[]));
    assert_eq!(fake.0.borrow().writes, 1);
    assert_eq!(fake.0.borrow().disk_peer_writes, 1);
    assert!(!fake.0.borrow().disk_reserved);
    assert_eq!(fake.0.borrow().disk_finishes, 1);
    let im = s.imprint().unwrap();
    let key = key_of(&prompt[..6]);
    assert!(!im.has(key));
    assert_eq!(im.admission.reserved, 0);
    assert!(!std::path::Path::new(&format!("{}/{key:016x}.bin", im.dir)).exists());
}

/// Mirrors `prompt_cache_learn_test.zig:256` "under-cap disk pressure
/// selects the same LRU victim before either half is persisted".
#[test]
fn under_cap_disk_pressure_selects_the_same_lru_victim_before_either_half_is_persisted() {
    let root = TempRoot::new("victim");
    let mut im = Imprint::open(&root.path, 52, 1 << 20).expect("the imprint opens");
    let victim = key_of(&[1, 2]);
    im.add(victim, 1, &[1, 2], &[], 16).unwrap();
    let victim_path = format!("{}/{victim:016x}.bin", im.dir);
    {
        let f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&victim_path)
            .expect("the victim payload");
        f.set_len(16).expect("the victim size");
    }
    im.admission = Admission::with_readers(disk_free, disk_clock);
    im.admission.floor = 100;
    let prompt = [7u32, 7, 7, 7, 7, 7, 9, 10];
    let scratch = im.index_scratch_bytes().unwrap();
    SPACE.store(100 + 105 + 256 + 24 + scratch - 8, Ordering::Relaxed);
    TICK.store(100, Ordering::Relaxed);
    let fake = Fake::default().paired();
    {
        let mut f = fake.0.borrow_mut();
        f.at = 5;
        f.disk_need_bytes = 8;
        f.disk_release = Some(disk_release);
    }
    let mut s = Store::new(
        fake.clone(),
        Rules {
            lookahead: 1,
            min_prompt: 0,
            min_gap: 1,
            ..Rules::default()
        },
        1 << 20,
    )
    .with_imprint(im);
    let _ = s.lookup(&prompt, 7, &[5], &[], &[]);
    assert!(s.keep(&prompt, 5, std::ptr::null_mut(), &[], &[]));
    assert_eq!(fake.0.borrow().disk_forgets, 1);
    assert!(!s.imprint().unwrap().has(victim));
    assert_eq!(fake.0.borrow().writes, 1);
    assert_eq!(fake.0.borrow().disk_peer_writes, 1);
    assert!(!fake.0.borrow().disk_reserved);
}
