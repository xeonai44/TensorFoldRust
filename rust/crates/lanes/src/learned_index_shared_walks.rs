//! Servers sharing a learned root keep each other's states; an index this
//! build cannot read refuses by name.
//!
//! Port of `zig/src/core/learned_index_shared_test.zig` (174 lines, 4
//! walks). Test-only. Labelled adaptations: a unique temp root under the
//! system temp dir replaces `/tmp/tf-learn-shared-*`; the second server's
//! thread is joined from a handle captured by the Fake's `after_write`
//! hook instead of stored in a `Second` struct; the live writer's lock is
//! the port's `folder_lock` lease (`learned_dirs::lock_identity`) instead
//! of a raw `flock` fd; the waiter's release thread moves the lease and
//! releases it after 100 ms as upstream's `Releaser` does.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::learned_dirs;
use crate::learned_disk::Admission;
use crate::prompt_cache::{Rules, Store};
use crate::prompt_cache_fake::Fake;
use crate::prompt_imprint::{Imprint, ImprintError, key_of};

type OpenHandle = JoinHandle<Result<Imprint, ImprintError>>;

fn disk_free(_: &str) -> Option<u64> {
    Some(1 << 30)
}

fn disk_clock() -> Option<u64> {
    Some(100)
}

fn scratch(tag: &str) -> TempRoot {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "tf-learn-shared-{tag}-{}-{}",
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

fn exists(file: &Path) -> bool {
    std::fs::symlink_metadata(file).is_ok()
}

fn put(dir: &Path, name: &str, bytes: &[u8]) {
    std::fs::write(dir.join(name), bytes).expect("the scratch file");
}

/// Mirrors `learned_index_shared_test.zig:39` "a second server opening one
/// identity mid-learn keeps the first server's payload and sees its record".
#[test]
fn a_second_server_opening_one_identity_mid_learn_keeps_the_first_servers_payload_and_sees_its_record()
 {
    let root = scratch("writers");
    let mut im = Imprint::open(&root.path, 1, 1 << 20).expect("the imprint opens");
    im.admission = Admission::with_readers(disk_free, disk_clock);
    im.admission.floor = 0;
    let fake = Fake::default().learned();
    fake.0.borrow_mut().at = 5;
    let handle_slot: Arc<Mutex<Option<OpenHandle>>> = Arc::new(Mutex::new(None));
    {
        let slot = Arc::clone(&handle_slot);
        let path = root.path.clone();
        fake.0.borrow_mut().after_write = Some(Box::new(move || {
            let root = path.clone();
            let handle = std::thread::spawn(move || Imprint::open(&root, 1, 1 << 20));
            // Long enough for an unlocked open to sweep the payload.
            std::thread::sleep(Duration::from_millis(50));
            *slot.lock().unwrap() = Some(handle);
        }));
    }
    let rules = Rules {
        min_prompt: 0,
        min_gap: 1,
        lookahead: 1,
        ..Rules::default()
    };
    let mut s = Store::new(fake.clone(), rules, 1 << 20).with_imprint(im);
    let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let _ = s.lookup(&prompt, 7, &[5], &[], &[]);
    assert!(s.keep(&prompt, 5, std::ptr::null_mut(), &[], &[]));
    let handle = handle_slot
        .lock()
        .unwrap()
        .take()
        .expect("the hook spawned the second server");
    let second = handle
        .join()
        .expect("the second server joins")
        .expect("the second server opens");
    let key = key_of(&prompt[..6]);
    assert!(s.imprint().unwrap().has(key));
    let dir = s.imprint().unwrap().dir.clone();
    assert!(exists(&Path::new(&dir).join(format!("{key:016x}.bin"))));
    assert!(second.has(key));
}

/// Mirrors `learned_index_shared_test.zig:75` "an index in another format
/// version refuses open by name and keeps every file".
#[test]
fn an_index_in_another_format_version_refuses_open_by_name_and_keeps_every_file() {
    let root = scratch("version");
    let dir = {
        let im = Imprint::open(&root.path, 1, 1 << 20).expect("the imprint opens");
        im.dir.clone()
    };
    let head: [u32; 10] = [0x494d_5052, 3, 0, 0, 1, 1, 0, 1, 0, 7];
    let mut bytes = Vec::with_capacity(40);
    for w in head {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    put(Path::new(&dir), "index", &bytes);
    let payload = Path::new(&dir).join("00000000000000af.bin");
    put(Path::new(&dir), "00000000000000af.bin", b"kept");
    assert_eq!(
        Imprint::open(&root.path, 1, 1 << 20).err(),
        Some(ImprintError::Version)
    );
    assert!(exists(&payload));
    assert_eq!(
        std::fs::metadata(Path::new(&dir).join("index"))
            .expect("the index stays")
            .len(),
        40
    );
}

/// Mirrors `learned_index_shared_test.zig:112` "a cap eviction by another
/// identity's server keeps an identity a live server is learning into".
#[test]
fn a_cap_eviction_by_another_identitys_server_keeps_an_identity_a_live_server_is_learning_into() {
    let root = scratch("evict");
    let live = Imprint::open(&root.path, 2, 1 << 20).expect("the imprint opens");
    let payload = Path::new(&live.dir).join("00000000000000af.bin");
    put(Path::new(&live.dir), "00000000000000af.bin", b"kept");
    let held = learned_dirs::lock_identity(&live.dir, false)
        .expect("the lock takes")
        .expect("the lock is free");
    let err = learned_dirs::remove_other(&root.path, "-", 2)
        .expect_err("the live server refuses removal");
    assert_eq!(err.to_string(), "LearnedBusy");
    assert!(exists(&payload));
    held.release();
}

/// Mirrors `learned_index_shared_test.zig:143` "an open waits for another
/// server's learn, and refuses by name once that writer holds it past the
/// wait".
#[test]
fn an_open_waits_for_another_servers_learn_and_refuses_by_name_once_that_writer_holds_it_past_the_wait()
 {
    let root = scratch("wait");
    let dir = {
        let first = Imprint::open(&root.path, 4, 1 << 20).expect("the imprint opens");
        first.dir.clone()
    };
    let payload = Path::new(&dir).join("00000000000000af.bin");
    put(Path::new(&dir), "00000000000000af.bin", b"kept");
    let held = learned_dirs::lock_identity(&dir, false)
        .expect("the lock takes")
        .expect("the lock is free");
    assert_eq!(
        Imprint::open_within(&root.path, 4, 1 << 20, 150, false).err(),
        Some(ImprintError::Busy)
    );
    assert!(exists(&payload));
    let t = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(100));
        held.release();
    });
    let m = Imprint::open_within(&root.path, 4, 1 << 20, 5_000, false)
        .expect("the open goes on once the lock is free");
    drop(m);
    t.join().expect("the releaser joins");
}
