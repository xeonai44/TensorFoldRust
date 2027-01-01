//! A salted state never reaches disk, and a salted lookup never reads a plain
//! disk state; plain ones restore as before.
//!
//! Mirrors `zig/src/core/cache_salt_disk_test.zig` (62 lines, 1 walk). Test-only:
//! `cache_salt_key`, the prompt-cache store and the rows disk tier are already
//! ported. Labelled adaptations: a unique temp root per process replaces
//! `tmp.dir`; the rows writer is advanced through `Store::rows_step` (the port
//! keeps the disk tier on the store); `salted` comes from
//! `tensorfold_core::cache_salt_key`.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use tensorfold_core::cache_salt_key::salted;

use crate::prompt_cache::{Rules, Store};
use crate::rows_fake::{Fake, Inner, fresh};
use crate::rows_slice::IDLE_SLICE_NS;
use crate::rows_store::{Options, Rows};

fn root(tag: &str) -> String {
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "tf-cache-salt-{}-{}-{}",
        std::process::id(),
        tag,
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir.to_string_lossy().into_owned()
}

fn options(root: &str) -> Options {
    Options {
        sync_writes: true,
        root: root.to_string(),
        identity: 853,
        cap: 1 << 26,
        floor: 0,
        daily: 1 << 28,
        lookahead: 1,
        ..Options::default()
    }
}

fn rules() -> Rules {
    Rules {
        min_prompt: 0,
        min_gap: 1,
        lookahead: 1,
        ..Rules::default()
    }
}

fn fake(prompt: &[u32]) -> Fake {
    Fake(Rc::new(RefCell::new(Inner {
        prompt: prompt.to_vec(),
        ..Inner::default()
    })))
}

/// Mirrors `cache_salt_disk_test.zig:15` test "the disk store keeps salted and
/// plain apart: a salted state is not written, a salted lookup reads no plain one".
#[test]
fn the_disk_store_keeps_salted_and_plain_apart() {
    let root = root("disk");
    let mut prompt = [0u32; 3000];
    for (i, token) in prompt.iter_mut().enumerate() {
        *token = (29 + i % 983) as u32;
    }
    let key = salted(&prompt, 0x5a17).unwrap();
    {
        let mut f = fake(&prompt);
        let r = Rows::open(&mut f, options(&root)).unwrap();
        let mut s = Store::new(f.clone(), rules(), 1 << 30);
        s.disk = Some(r);
        f.0.borrow_mut().at = 2000;
        assert!(s.keep(&prompt, 2000, std::ptr::null_mut(), &[], &[]));
        while s.rows_step(IDLE_SLICE_NS) {}
        f.0.borrow_mut().prompt = key.clone();
        f.0.borrow_mut().at = 2500;
        // kept in RAM like any state
        assert!(s.keep(&key, 2500, std::ptr::null_mut(), &[], &[]));
        while s.rows_step(IDLE_SLICE_NS) {}
        let r = s.disk.as_ref().unwrap();
        assert_eq!(r.states.len(), 1, "only the plain state went to disk");
        assert_eq!(r.states[0].at, 2000);
        for &w in &r.states[0].tokens {
            assert_eq!(w & 0x8000_0000, 0, "no salted word, nor the salt, on disk");
        }
    }
    // a new store over the same folder: the plain prompt restores from disk,
    // the salted key reads nothing
    let mut f = fake(&prompt);
    let r = Rows::open(&mut f, options(&root)).unwrap();
    let mut s = Store::new(f.clone(), rules(), 1 << 30);
    s.disk = Some(r);
    let plain = s.begin(&prompt, 2900, &[], &[], std::ptr::null_mut(), &[]);
    assert_eq!(plain.from, 2000);
    assert_eq!(fresh(&prompt), f.pass(&mut s, &plain));
    let reads = s.disk.as_ref().unwrap().counts.reads;
    for e in &mut s.entries {
        e.expired = true;
    }
    s.collect_expired();
    f.0.borrow_mut().prompt = key.clone();
    let salted_plan = s.begin(&key, 2900, &[], &[], std::ptr::null_mut(), &[]);
    assert_eq!(salted_plan.from, 0, "the whole prompt prefilled");
    assert_eq!(fresh(&key), f.pass(&mut s, &salted_plan));
    assert_eq!(
        reads,
        s.disk.as_ref().unwrap().counts.reads,
        "no disk read for it"
    );
    drop(s);
    let _ = std::fs::remove_dir_all(&root);
}
