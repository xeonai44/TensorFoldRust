//! Memory pressure: the prompt cache's shedding and hold under the governor,
//! with the ported walks from `zig/src/core/memory_pressure_test.zig` and
//! `zig/src/core/memory_pressure_linux_test.zig` that need the lanes cache.

use crate::prompt_cache::{Rules, Store};
use crate::prompt_cache_fake::{fresh, Fake};
use crate::prompt_cache_shed::shed;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tensorfold_core::memory_pressure::{self as mp, Governor, Level, Source};

const C1: [u32; 5] = [1, 1, 1, 1, 9];
const C1_NEXT: [u32; 8] = [1, 1, 1, 1, 9, 5, 5, 9];
const C2: [u32; 7] = [2, 2, 2, 2, 2, 2, 9];
const C3: [u32; 9] = [3, 3, 3, 3, 3, 3, 3, 3, 9];
const C3_NEXT: [u32; 11] = [3, 3, 3, 3, 3, 3, 3, 3, 9, 4, 9];

fn ats(s: &Store<Fake>) -> Vec<u32> {
    let mut out: Vec<u32> = s.entries().iter().map(|e| e.at).collect();
    out.sort_unstable();
    out
}

/// Upstream: `memory_pressure_test.zig:105  test "memory pressure: the prompt
/// cache sheds to its watermark least valuable first, never a borrowed
/// state"`.
#[test]
fn the_prompt_cache_sheds_to_its_watermark_least_valuable_first_never_a_borrowed_state() {
    let fake = Fake::default();
    let mut f = fake.clone();
    let mut s = Store::new(
        fake,
        Rules {
            min_prompt: 0,
            ..Rules::default()
        },
        1 << 20,
    );
    let p = s.begin(&C1, 4, &[], &[], std::ptr::null_mut(), &[]);
    f.pass(&mut s, &C1, &p);
    let p = s.begin(&C2, 6, &[], &[], std::ptr::null_mut(), &[]);
    f.pass(&mut s, &C2, &p);
    let p = s.begin(&C3, 8, &[], &[], std::ptr::null_mut(), &[]);
    f.pass(&mut s, &C3, &p);
    let p = s.begin(&C1_NEXT, 7, &[], &[], std::ptr::null_mut(), &[]);
    f.pass(&mut s, &C1_NEXT, &p);
    assert_eq!(ats(&s), [4, 6, 7, 8]);
    let at_watermark = s.held();
    assert!(!shed(&mut s, at_watermark)); // at the watermark: nothing goes
    // c3's next turn borrows its state at 8
    let l = s.lookup(&C3_NEXT, 9, &[], &[], &[]);
    while shed(&mut s, 220) {}
    // c1 at 4 (moved past), then c2 (oldest)
    assert_eq!(ats(&s), [7, 8]);
    assert_eq!(s.held(), 107 + 108);
    while shed(&mut s, 0) {}
    // the borrowed state stays past the watermark
    assert_eq!(ats(&s), [8]);
    assert_eq!(s.counts.evicted, 3);
    assert_eq!(f.0.borrow().live, 1);
    let id = l.entry.expect("the borrowed entry");
    s.resumed(id, &C3_NEXT, true);
    assert!(shed(&mut s, 0)); // returned: it may go now
    assert_eq!(s.entries().len(), 0);
    assert_eq!(f.0.borrow().live, 0);
}

/// Upstream: `memory_pressure_test.zig:132  test "memory pressure: spare
/// storage past the watermark is trimmed after the states"`.
#[test]
fn spare_storage_past_the_watermark_is_trimmed_after_the_states() {
    let f = Fake::default();
    {
        let mut inner = f.0.borrow_mut();
        inner.pooled = true;
        inner.spare_bytes = 1000;
    }
    let mut s = Store::new(
        f.clone(),
        Rules {
            min_prompt: 0,
            ..Rules::default()
        },
        1 << 20,
    );
    f.0.borrow_mut().at = 4;
    assert!(s.keep(&C1, 4, std::ptr::null_mut(), &[], &[]));
    assert_eq!(s.held(), 94);
    assert_eq!(s.spare(), 906);
    // the state fits: only the spare past what it leaves goes
    assert!(!shed(&mut s, 500));
    assert_eq!(s.spare(), 406);
    assert_eq!(s.entries().len(), 1);
    // the state goes, and the storage it gave back as spare with it
    assert!(shed(&mut s, 0));
    assert_eq!(s.held(), 0);
    assert_eq!(s.spare(), 0);
}

/// Upstream: `memory_pressure_test.zig:149  test "memory pressure: a held
/// store keeps nothing new and plans no marks, yet still resumes exactly"`.
#[test]
fn a_held_store_keeps_nothing_new_and_plans_no_marks_yet_still_resumes_exactly() {
    let fake = Fake::default();
    let mut f = fake.clone();
    let mut s = Store::new(
        fake,
        Rules {
            min_prompt: 0,
            ..Rules::default()
        },
        1 << 20,
    );
    let p = s.begin(&C1, 4, &[], &[], std::ptr::null_mut(), &[]);
    f.pass(&mut s, &C1, &p);
    s.hold = true;
    let p = s.begin(&C1_NEXT, 7, &[], &[], std::ptr::null_mut(), &[]);
    assert_eq!(p.from, 4); // a kept state is still resumed
    assert_eq!(p.marks.len(), 0);
    assert_eq!(fresh(&C1_NEXT), f.pass(&mut s, &C1_NEXT, &p));
    f.0.borrow_mut().at = 7;
    // a keep the pass asks for anyway is refused
    assert!(!s.keep(&C1_NEXT, 7, std::ptr::null_mut(), &[], &[]));
    assert_eq!(s.entries().len(), 1);
    assert_eq!(s.counts.kept, 1);
    s.hold = false;
    let q = s.begin(&C2, 6, &[], &[], std::ptr::null_mut(), &[]);
    assert_eq!(q.marks, [6]);
    assert_eq!(fresh(&C2), f.pass(&mut s, &C2, &q));
    assert_eq!(s.entries().len(), 2);
}

// ----------------------------------------------------------------------
// The Linux pressure walk that acts on the prompt cache
// (memory_pressure_linux_test.zig:123)

const QUIET: &str = "some avg10=0.00 avg60=0 avg300=0 total=0\nfull avg10=0.00 avg60=0 avg300=0 total=0\n";
const HEALTHY: &str = "MemTotal: 1000000 kB\nMemFree: 1 kB\nMemAvailable: 400000 kB\nCached: 500000 kB\n";

static NEXT_ROOT: AtomicUsize = AtomicUsize::new(0);

/// A unique temporary proc root, removed on drop.
struct TempRoot {
    path: PathBuf,
}

impl TempRoot {
    fn new(name: &str) -> TempRoot {
        let n = NEXT_ROOT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tf-lanes-memory-pressure-{}-{}-{name}",
            std::process::id(),
            n
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("temp root");
        TempRoot {
            path: std::fs::canonicalize(path).expect("real root"),
        }
    }

    fn root(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn plant(root: &Path, p: &str, m: &str) {
    std::fs::create_dir_all(root.join("pressure")).expect("pressure dir");
    std::fs::write(root.join("pressure/memory"), p).expect("pressure/memory");
    std::fs::write(root.join("meminfo"), m).expect("meminfo");
}

struct Files {
    root: PathBuf,
    reads: AtomicUsize,
}

impl Files {
    fn read(&self) -> Option<Level> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        let reading = tensorfold_core::memory_pressure_linux::read_at(&self.root)?;
        Some(mp::of_kernel(reading.level()))
    }
}

/// Upstream: `memory_pressure_linux_test.zig:123  test "memory pressure:
/// planted Linux pressure sheds optional state, protects borrowed state,
/// recovers without flapping"`.
#[test]
#[cfg(not(windows))]
fn planted_linux_pressure_sheds_optional_state_protects_borrowed_state_recovers_without_flapping() {
    const MS_NS: i128 = 1_000_000;
    const S_NS: i128 = 1_000_000_000;

    let tmp = TempRoot::new("shed");
    let root = tmp.root();
    let files = Arc::new(Files {
        root: root.to_path_buf(),
        reads: AtomicUsize::new(0),
    });
    let f = files.clone();
    let mut g = Governor {
        source: Source::from_fn(move || f.read()),
        ..Governor::default()
    };
    let fake = Fake::default();
    let mut f = fake.clone();
    let mut store = Store::new(
        fake,
        Rules {
            min_prompt: 0,
            ..Rules::default()
        },
        1 << 20,
    );
    let one: [u32; 5] = [1, 1, 1, 1, 9];
    let two: [u32; 9] = [2, 2, 2, 2, 2, 2, 2, 2, 9];
    let next: [u32; 11] = [2, 2, 2, 2, 2, 2, 2, 2, 9, 4, 9];
    let p = store.begin(&one, 4, &[], &[], std::ptr::null_mut(), &[]);
    f.pass(&mut store, &one, &p);
    let p = store.begin(&two, 8, &[], &[], std::ptr::null_mut(), &[]);
    f.pass(&mut store, &two, &p);
    let borrowed = store.lookup(&next, 9, &[], &[], &[]);
    let borrowed_id = borrowed.entry.expect("the borrowed entry");
    store.budget = store.held();
    plant(root, QUIET, HEALTHY);
    assert!(g.poll(0).is_none());
    plant(root, "some avg10=10\nfull avg10=0\n", HEALTHY);
    assert!(g.poll(100 * MS_NS).is_none());
    assert_eq!(files.reads.load(Ordering::Relaxed), 1);
    assert_eq!(g.poll(250 * MS_NS).expect("warning change").to, Level::Warning);
    plant(root, "some avg10=10\nfull avg10=10\n", HEALTHY);
    assert_eq!(
        g.poll(500 * MS_NS).expect("critical change").to,
        Level::Critical
    );
    store.hold = g.level != Level::Normal;
    let held = store.held();
    let watermark = g.mark(store.budget);
    while shed(&mut store, watermark) {}
    assert!(store.held() < held);
    assert_eq!(store.entries().len(), 1);
    assert!(!shed(&mut store, 0));
    let resumed_plan = store.begin(&next, 9, &[], &[], std::ptr::null_mut(), &[]);
    let resumed = f.pass(&mut store, &next, &resumed_plan);
    assert_eq!(fresh(&next), resumed);
    store.resumed(borrowed_id, &next, true);
    plant(root, QUIET, HEALTHY);
    assert!(g.poll(S_NS).is_none());
    plant(root, "some avg10=10\nfull avg10=10\n", HEALTHY);
    assert!(g.poll(2 * S_NS).is_none());
    plant(root, QUIET, HEALTHY);
    assert!(g.poll(3 * S_NS).is_none());
    assert!(g.poll(7 * S_NS).is_none());
    assert_eq!(g.poll(8 * S_NS).expect("normal change").to, Level::Normal);
    store.hold = g.level != Level::Normal;
    assert!(!store.hold);
}
