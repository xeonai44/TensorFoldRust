//! Recall store's unlink-failure and disk-floor walks: a left chunk file
//! keeps nothing in memory and blocks writes until it goes; a refusal behind
//! the free-space floor writes no ids and retries once space returns.
//!
//! Port of the last two walks of `zig/src/core/lanes/recall_store_test.zig`
//! (`:208` and `:235`; the other six already live in `recall_store.rs`).
//! Labelled adaptations: the store's private fields (`added`, `held`,
//! `failed`, `file`) are read through the public `stats()` snapshot, and the
//! inode check `file == -1` has no public Rust analogue and is omitted; the
//! disk read/injectable clock use `learned_disk::Admission::with_readers`
//! with test-local `AtomicU64` statics instead of Zig's module-level globals.

use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::learned_disk::Admission;
use crate::recall_store::{EmptyError, Identity, Options, Store};

const VOCAB: u32 = 5000;

fn identity(seed: u8, name: &str) -> Identity {
    Identity {
        digest: [seed; 32],
        vocab: VOCAB,
        name: name.to_string(),
    }
}

struct Dir {
    path: String,
}

impl Dir {
    fn init() -> Dir {
        static N: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "tf-recall-walks-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        Dir {
            path: root.join("recall").to_string_lossy().into_owned(),
        }
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(Path::new(&self.path).parent().unwrap());
    }
}

fn open(d: &Dir, id: Identity, cap: u64) -> Store {
    let mut s = Store::open(
        id,
        Options {
            dir: d.path.clone(),
            cap_bytes: cap,
            read_only: false,
        },
    )
    .expect("the record opens");
    s.admission.floor = 0;
    s
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn ids(n: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng(seed);
    (0..n)
        .map(|_| (rng.next() % u64::from(VOCAB)) as u32)
        .collect()
}

/// Upstream: `recall_store_test.zig:208` test "an empty that cannot remove a
/// chunk file says which, keeps nothing in memory, adds nothing until one
/// succeeds".
#[test]
fn an_empty_that_cannot_remove_a_chunk_file_says_which_keeps_nothing_and_adds_nothing_until_one_succeeds()
 {
    let d = Dir::init();
    let mut s = open(&d, identity(8, "m"), 64 << 20);
    let a = ids(300, 12);
    s.read_prompt(&a, 0);
    // A directory that names a chunk file: no unlink removes it.
    let stuck = Path::new(&d.path).join(format!("{:016x}.ids", 0xffu64));
    std::fs::create_dir(&stuck).expect("the stuck directory");
    let keep = stuck.join("x");
    std::fs::create_dir(&keep).expect("the inner directory");
    assert_eq!(s.empty(), Err(EmptyError::Unlinked));
    assert!(s.why().contains("00000000000000ff.ids"), "{}", s.why());
    let st = s.stats();
    assert_eq!(st.ids, 0);
    assert_eq!(st.added, 0);
    assert_eq!(st.held, 0);
    assert!(st.left);
    s.read_prompt(&a, 0);
    assert_eq!(s.stats().added, 0); // nothing goes in while a file is left
    std::fs::remove_dir(&keep).expect("inner removed");
    std::fs::remove_dir(&stuck).expect("stuck removed");
    s.empty().expect("empty now succeeds");
    assert!(!s.stats().left);
    s.read_prompt(&a, 0);
    assert_eq!(s.stats().added, 300);
}

/// Upstream: `recall_store_test.zig:235` test "a disk-floor refusal writes no
/// ids, then retries when space returns".
#[test]
fn a_disk_floor_refusal_writes_no_ids_then_retries_when_space_returns() {
    static SPACE: AtomicU64 = AtomicU64::new(0);
    fn free(_: &str) -> Option<u64> {
        Some(SPACE.load(Ordering::Relaxed))
    }
    fn clock() -> Option<u64> {
        Some(100)
    }
    let d = Dir::init();
    // Directly opened so the default 4 GiB floor stays armed.
    let mut s = Store::open(
        identity(9, "m"),
        Options {
            dir: d.path.clone(),
            cap_bytes: 64 << 20,
            read_only: false,
        },
    )
    .expect("the record opens");
    s.admission = Admission::with_readers(free, clock);
    assert_eq!(s.admission.floor, 4u64 << 30);
    SPACE.store(s.admission.floor - 1, Ordering::Relaxed);
    let prompt = ids(300, 13);
    s.read_prompt(&prompt, 0);
    let st = s.stats();
    assert_eq!(st.added, 0);
    assert_eq!(st.ids, 0);
    assert_eq!(s.admission.failures_count(), 1);
    assert!(st.writes); // the request's store is not failed, only refused
    s.read_prompt(&prompt, 0);
    assert_eq!(s.admission.failures_count(), 1);
    SPACE.store(u64::MAX, Ordering::Relaxed);
    s.read_prompt(&prompt, 0);
    let st = s.stats();
    assert_eq!(st.added, 300);
    assert_eq!(st.ids, 301);
    assert_eq!(s.admission.failures_count(), 0);
    assert_eq!(s.admission.reserved, 0);
}
