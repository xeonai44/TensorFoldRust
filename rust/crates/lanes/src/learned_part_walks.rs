//! Startup temporary-name cleanup, orphan pressure and symlink ownership
//! walks over the learned-state imprint.
//!
//! Port of `zig/src/core/learned_part_test.zig` (169 lines, 5 walks).
//! Test-only: `prompt_imprint`, `learned_dirs`, `learned_disk` and
//! `prompt_learn` are already ported. Labelled adaptations: a unique temp
//! root under the system temp dir replaces `/tmp/tf-learn-part-*`; the
//! owned `Store<Fake>` carries the `Imprint` by value (upstream shares a
//! pointer across a fresh store per helper call), so the live-store walks
//! open a fresh store/imprint pair per step; the Fake's `at`/`sum` are set
//! through its `Rc<RefCell<FakeInner>>`; symlink walks are Unix-only like
//! upstream's Windows skips.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::learned_disk::Admission;
use crate::prompt_cache::{Rules, Store};
use crate::prompt_cache_fake::Fake;
use crate::prompt_imprint::{Imprint, key_of};

fn disk_free(_: &str) -> Option<u64> {
    Some(1 << 30)
}

fn disk_clock() -> Option<u64> {
    Some(100)
}

fn admission() -> Admission {
    let mut a = Admission::with_readers(disk_free, disk_clock);
    a.floor = 0;
    a
}

fn rules() -> Rules {
    Rules {
        min_prompt: 0,
        min_gap: 1,
        lookahead: 1,
        ..Rules::default()
    }
}

fn scratch(tag: &str) -> TempRoot {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "tf-learn-part-{tag}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&path);
    TempRoot {
        path: path.to_string_lossy().into_owned(),
    }
}

struct TempRoot {
    path: String,
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn put(dir: &str, name: &str, count: usize) {
    let path = Path::new(dir).join(name);
    let f = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)
        .expect("the scratch file");
    f.set_len(count as u64).expect("the scratch size");
}

fn exists(dir: &str, name: &str) -> bool {
    std::fs::symlink_metadata(Path::new(dir).join(name)).is_ok()
}

fn prefix_sum(tokens: &[u32]) -> u64 {
    let mut sum: u64 = 0;
    for &t in tokens {
        sum = sum.wrapping_mul(31).wrapping_add(t as u64);
    }
    sum
}

fn open_store(root: &str, id: u64, cap: u64) -> (Fake, Store<Fake>) {
    let mut im = Imprint::open(root, id, cap).expect("the imprint opens");
    im.admission = admission();
    let fake = Fake::default().learned();
    let s = Store::new(fake.clone(), rules(), 1 << 20).with_imprint(im);
    (fake, s)
}

/// Upstream `learnOne` (`learned_fault_test.zig:29`): one store learns a
/// prompt's first six tokens under its imprint.
fn learn_one(s: &mut Store<Fake>, fake: &Fake, prompt: &[u32]) {
    {
        let mut f = fake.0.borrow_mut();
        f.at = 5;
        f.sum = prefix_sum(&prompt[..5]);
    }
    let _ = s.lookup(prompt, 7, &[5], &[], &[]);
    assert!(s.keep(prompt, 5, std::ptr::null_mut(), &[], &[]));
    assert!(s.imprint().unwrap().has(key_of(&prompt[..6])));
    assert_eq!(fake.0.borrow().writes, 1);
}

/// Upstream `recallOne` (`learned_fault_test.zig:49`): a fresh store
/// resumes the learned cut at 5, its saved sum the prompt's prefix sum.
fn recall_one(root: &str, id: u64, cap: u64, prompt: &[u32]) {
    let im = Imprint::open(root, id, cap).expect("the imprint opens");
    let fake = Fake::default().learned();
    let mut s = Store::new(fake.clone(), rules(), 1 << 20).with_imprint(im);
    let plan = s.begin(prompt, 7, &[5], &[], std::ptr::null_mut(), &[]);
    assert_eq!(plan.from, 5);
    assert_eq!(fake.0.borrow().at, 5);
    assert_eq!(fake.0.borrow().sum, prefix_sum(&prompt[..5]));
}

/// Mirrors `learned_part_test.zig:24` "startup drops only regular owned
/// temporary names before counting every identity".
#[test]
fn startup_drops_only_regular_owned_temporary_names_before_counting_every_identity() {
    let root = scratch("names");
    let owned = [
        "index.part",
        "00000000000000af.bin.part",
        "00000000000000af.r0.bin.part",
        "00000000000000af.r1.bin.part",
        "pending.part",
        "used.part",
    ];
    let foreign = [
        "notes.part",
        "00000000000000af.bin.part.bak",
        "00000000000000af.r2.bin.part",
        "00000000000000BF.bin.part",
        "0000000000000af.bin.part",
        "000000000000000af.bin.part",
        "state.bin",
    ];
    for id in 1..3u64 {
        let im = Imprint::open(&root.path, id, 1 << 20).expect("the imprint opens");
        for name in owned {
            put(&im.dir, name, 4096);
        }
        for name in foreign {
            put(&im.dir, name, 1);
        }
    }
    put(&root.path, "clock.part", 8);
    put(&root.path, "notes.part", 1);
    let im = Imprint::open_reclaiming(&root.path, 2, 1 << 20, true).expect("the imprint opens");
    for id in 1..3u64 {
        let dir = format!("{}/{:016x}", root.path, id);
        for name in owned {
            assert!(!exists(&dir, name), "{name} is dropped");
        }
        for name in foreign {
            assert!(exists(&dir, name), "{name} stays");
        }
    }
    assert!(!exists(&root.path, "clock.part"));
    assert!(exists(&root.path, "notes.part"));
    assert_eq!(im.others, 15);
}

/// Mirrors `learned_part_test.zig:52` "orphan temporary pressure cannot
/// evict an older valid learned state".
#[test]
fn orphan_temporary_pressure_cannot_evict_an_older_valid_learned_state() {
    let root = scratch("cap");
    let first = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let second = [11u32, 12, 13, 14, 15, 16, 17, 18];
    let later = [21u32, 22, 23, 24, 25, 26, 27, 28];
    for id in 1..3u64 {
        let (fake, mut s) = open_store(&root.path, id, 1 << 20);
        learn_one(&mut s, &fake, if id == 1 { &first } else { &second });
    }
    let old_dir = format!("{}/0000000000000001", root.path);
    put(&old_dir, "index.part", 4096);
    put(&old_dir, "00000000000000af.bin.part", 4096);
    {
        let (fake, mut s) = open_store(&root.path, 2, 900);
        learn_one(&mut s, &fake, &later);
        assert!(s.imprint().unwrap().has(key_of(&second[..6])));
    }
    {
        let im = Imprint::open(&root.path, 1, 900).expect("the imprint opens");
        assert!(im.has(key_of(&first[..6])));
    }
    recall_one(&root.path, 1, 900, &first);
    recall_one(&root.path, 2, 900, &second);
    recall_one(&root.path, 2, 900, &later);
}

/// Mirrors `learned_part_test.zig:87` "owned-name links and directories
/// stay untouched and foreign directories are not traversed".
#[cfg(unix)]
#[test]
fn owned_name_links_and_directories_stay_untouched_and_foreign_directories_are_not_traversed() {
    use std::os::unix::fs::symlink;
    let root = scratch("types");
    let im = Imprint::open(&root.path, 1, 1 << 20).expect("the imprint opens");
    put(&root.path, "target", 7);
    let target = format!("{}/target", root.path);
    let link = format!("{}/00000000000000af.bin.part", im.dir);
    symlink(&target, &link).expect("the link is made");
    let dir = format!("{}/index.part", im.dir);
    std::fs::create_dir(&dir).expect("the directory is made");
    let foreign = format!("{}/foreign", root.path);
    std::fs::create_dir(&foreign).expect("the foreign directory is made");
    put(&foreign, "index.part", 3);
    let reopened = Imprint::open(&root.path, 1, 1 << 20).expect("the imprint reopens");
    assert_eq!(
        std::fs::read_link(&link).expect("the link stays a link"),
        Path::new(&target)
    );
    assert!(Path::new(&dir).is_dir());
    assert!(exists(&root.path, "target"));
    assert!(exists(&foreign, "index.part"));
    drop(reopened);
    let _ = std::fs::remove_file(&link);
    let _ = std::fs::remove_dir(&dir);
    let _ = std::fs::remove_file(format!("{foreign}/index.part"));
    let _ = std::fs::remove_dir(&foreign);
}

/// Mirrors `learned_part_test.zig:126` "an identity-directory symlink
/// refuses open and preserves foreign payloads".
#[cfg(unix)]
#[test]
fn an_identity_directory_symlink_refuses_open_and_preserves_foreign_payloads() {
    use std::os::unix::fs::symlink;
    let root = scratch("identity-link");
    {
        let _seeded = Imprint::open(&root.path, 0, 1 << 20).expect("the imprint opens");
    }
    let target = format!("{}/foreign", root.path);
    std::fs::create_dir(&target).expect("the foreign directory is made");
    put(&target, "00000000000000af.bin", 7);
    let link = format!("{}/0000000000000001", root.path);
    symlink(&target, &link).expect("the identity link is made");
    assert_eq!(
        Imprint::open(&root.path, 1, 1 << 20).err(),
        Some(crate::prompt_imprint::ImprintError::Read)
    );
    assert!(exists(&target, "00000000000000af.bin"));
    assert!(!exists(&target, "used"));
    let _ = std::fs::remove_file(&link);
}

/// Mirrors `learned_part_test.zig:149` "an explicitly configured root
/// alias still cleans only its real identity children".
#[cfg(unix)]
#[test]
fn an_explicitly_configured_root_alias_still_cleans_only_real_identity_children() {
    use std::os::unix::fs::symlink;
    let root = scratch("root-target");
    {
        let seeded = Imprint::open(&root.path, 1, 1 << 20).expect("the imprint opens");
        put(&seeded.dir, "index.part", 4096);
    }
    let alias = format!(
        "{}/tf-learn-root-alias-{}-{}",
        std::env::temp_dir().to_string_lossy(),
        std::process::id(),
        NEXT_ALIAS.fetch_add(1, Ordering::Relaxed)
    );
    let _ = std::fs::remove_file(&alias);
    symlink(&root.path, &alias).expect("the root alias is made");
    let reopened =
        Imprint::open(&alias, 1, 1 << 20).expect("the imprint reopens through the alias");
    assert!(!exists(&reopened.dir, "index.part"));
    let _ = std::fs::remove_file(&alias);
}

static NEXT_ALIAS: AtomicU64 = AtomicU64::new(0);
