//! The remaining learned-disk fault walks: torn/versioned index repair and
//! the paired peer's reserve-ack and rollback faults.
//!
//! Port of the unmirrored walks of `zig/src/core/learned_fault_test.zig`
//! (455 lines, 15 walks): `:71` torn header/payload reopen, `:100` invalid
//! records vs unknown versions, `:138` live torn-index repair on add, `:164`
//! invalid add geometry, `:180` live unknown-version suffix refusal, `:196`
//! short future-version prefixes, `:372` uncertain reserve ACK and `:394`
//! failed peer rollback. The null-clock, other-identity cap, index
//! replacement, unlink, disk-admission, missing-half and used-stamp walks
//! are already mirrored in `prompt_learn.rs`, `prompt_imprint.rs`,
//! `learned_dirs.rs` and `learned_disk.rs`. Test-only. Labelled adaptations:
//! unique temp roots replace `/tmp/tf-learn-fault-*`; the live-index repair
//! walks keep one `Store`/`Imprint` across two distinct prompts (upstream
//! creates a fresh Store over the same Imprint pointer per helper call), so
//! the Fake's write count is cumulative; file byte/offset checks use
//! `std::fs` reads where upstream calls `indexScratchBytes`/`readAt` on the
//! live Imprint.

use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::learned_disk::Admission;
use crate::prompt_cache::{Rules, Store};
use crate::prompt_cache_fake::Fake;
use crate::prompt_imprint::{Imprint, ImprintError, key_of};

const PROMPT: [u32; 8] = [7, 7, 7, 7, 7, 7, 9, 10];
const FIRST: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
const LATER: [u32; 8] = [11, 12, 13, 14, 15, 16, 17, 18];

fn disk_free(_: &str) -> Option<u64> {
    Some(1 << 30)
}

fn disk_clock() -> Option<u64> {
    Some(100)
}

fn scratch(tag: &str) -> TempRoot {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "tf-learn-fault-{tag}-{}-{}",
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

fn put(dir: &Path, name: &str, count: usize) {
    let f = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(dir.join(name))
        .expect("the scratch file");
    f.set_len(count as u64).expect("the scratch size");
}

fn append_index(dir: &Path, bytes: &[u8]) {
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(dir.join("index"))
        .expect("the index opens");
    f.write_all(bytes).expect("the index appends");
}

fn words_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn prefix_sum(tokens: &[u32]) -> u64 {
    let mut sum: u64 = 0;
    for &t in tokens {
        sum = sum.wrapping_mul(31).wrapping_add(t as u64);
    }
    sum
}

fn rules() -> Rules {
    Rules {
        min_prompt: 0,
        min_gap: 1,
        lookahead: 1,
        ..Rules::default()
    }
}

fn admission() -> Admission {
    let mut a = Admission::with_readers(disk_free, disk_clock);
    a.floor = 0;
    a
}

fn learn_on(s: &mut Store<Fake>, fake: &Fake, prompt: &[u32], expected_writes: usize) {
    {
        let mut f = fake.0.borrow_mut();
        f.at = 5;
        f.sum = prefix_sum(&prompt[..5]);
    }
    let _ = s.lookup(prompt, 7, &[5], &[], &[]);
    assert!(s.keep(prompt, 5, std::ptr::null_mut(), &[], &[]));
    assert!(s.imprint().unwrap().has(key_of(&prompt[..6])));
    assert_eq!(fake.0.borrow().writes, expected_writes);
}

fn learn_fresh(root: &str, prompt: &[u32]) {
    let mut im = Imprint::open(root, 1, 1 << 20).expect("the imprint opens");
    im.admission = admission();
    let fake = Fake::default().learned();
    let mut s = Store::new(fake.clone(), rules(), 1 << 20).with_imprint(im);
    learn_on(&mut s, &fake, prompt, 1);
}

fn recall_fresh(root: &str, prompt: &[u32]) {
    let im = Imprint::open(root, 1, 1 << 20).expect("the imprint opens");
    let fake = Fake::default().learned();
    let mut s = Store::new(fake.clone(), rules(), 1 << 20).with_imprint(im);
    let plan = s.begin(prompt, 7, &[5], &[], std::ptr::null_mut(), &[]);
    assert_eq!(plan.from, 5);
    assert_eq!(fake.0.borrow().at, 5);
    assert_eq!(fake.0.borrow().sum, prefix_sum(&prompt[..5]));
}

/// Mirrors `learned_fault_test.zig:71` "learning after a torn index header
/// or payload survives another reopen with both states".
#[test]
fn learning_after_a_torn_index_header_or_payload_survives_another_reopen_with_both_states() {
    let record = [0x494d_5052u32, 2, 99, 0, 1, 2, 0, 100, 0, 31, 32];
    let bytes = words_bytes(&record);
    for cut in [1usize, 35, 36, 37, 43] {
        let root = scratch(&format!("torn-{cut}"));
        let dir = Path::new(&root.path).join("0000000000000001");
        learn_fresh(&root.path, &FIRST);
        append_index(&dir, &bytes[..cut]);
        learn_fresh(&root.path, &LATER);
        let im = Imprint::open(&root.path, 1, 1 << 20).expect("the imprint reopens");
        assert_eq!(im.metas.len(), 2);
        drop(im);
        recall_fresh(&root.path, &FIRST);
        recall_fresh(&root.path, &LATER);
    }
}

/// Mirrors `learned_fault_test.zig:100` "invalid complete records salvage
/// the valid prefix but unknown versions remain untouched".
#[test]
fn invalid_complete_records_salvage_the_valid_prefix_but_unknown_versions_remain_untouched() {
    for bad in [0u32, 3, (1 << 22) + 1] {
        let root = scratch(&format!("corrupt-{bad}"));
        let dir = Path::new(&root.path).join("0000000000000001");
        learn_fresh(&root.path, &FIRST);
        let mut record = [0x494d_5052u32, 2, 99, 0, 1, 2, 0, 100, 0, 31, 32];
        if bad == 0 {
            record[0] = 0;
        } else if bad == 3 {
            record[1] = 3;
        } else {
            record[5] = bad;
        }
        let bytes = words_bytes(&record);
        append_index(&dir, &bytes);
        if bad != 3 {
            let repaired = Imprint::open(&root.path, 1, 1 << 20).expect("the imprint reopens");
            assert_eq!(repaired.metas.len(), 1);
            assert_eq!(repaired.index_scratch_bytes().unwrap(), 60);
            drop(repaired);
            recall_fresh(&root.path, &FIRST);
            continue;
        }
        assert_eq!(
            Imprint::open(&root.path, 1, 1 << 20).err(),
            Some(ImprintError::Version)
        );
        let index = std::fs::read(dir.join("index")).expect("the index reads");
        assert_eq!(index.len(), 104);
        assert_eq!(&index[60..104], &bytes[..]);
    }
}

/// Mirrors `learned_fault_test.zig:138` "add repairs a live torn index
/// before appending without requiring a caller reopen".
#[test]
fn add_repairs_a_live_torn_index_before_appending_without_requiring_a_caller_reopen() {
    let record = [0x494d_5052u32, 2, 99, 0, 1, 2, 0, 100, 0, 31, 32];
    let bytes = words_bytes(&record);
    for cut in [1usize, 35, 36, 37, 43] {
        let root = scratch(&format!("live-{cut}"));
        let mut im = Imprint::open(&root.path, 1, 1 << 20).expect("the imprint opens");
        im.admission = admission();
        let fake = Fake::default().learned();
        let mut s = Store::new(fake.clone(), rules(), 1 << 20).with_imprint(im);
        learn_on(&mut s, &fake, &FIRST, 1);
        let dir = s.imprint().unwrap().dir.clone();
        append_index(Path::new(&dir), &bytes[..cut]);
        learn_on(&mut s, &fake, &LATER, 2);
        assert_eq!(s.imprint().unwrap().index_scratch_bytes().unwrap(), 120);
        drop(s);
        let reopened = Imprint::open(&root.path, 1, 1 << 20).expect("the imprint reopens");
        assert_eq!(reopened.metas.len(), 2);
        drop(reopened);
        recall_fresh(&root.path, &FIRST);
        recall_fresh(&root.path, &LATER);
    }
}

/// Mirrors `learned_fault_test.zig:164` "add rejects invalid token keys and
/// geometry before writing an index".
#[test]
fn add_rejects_invalid_token_keys_and_geometry_before_writing_an_index() {
    let root = scratch("invalid-add");
    let mut im = Imprint::open(&root.path, 1, 1 << 20).expect("the imprint opens");
    let key = key_of(&[1, 2]);
    assert_eq!(
        im.add(key ^ 1, 1, &[1, 2], &[], 100).err(),
        Some(ImprintError::Write)
    );
    assert_eq!(
        im.add(key, 0, &[1, 2], &[], 100).err(),
        Some(ImprintError::Write)
    );
    assert_eq!(
        im.add(key, 3, &[1, 2], &[], 100).err(),
        Some(ImprintError::Write)
    );
    assert_eq!(
        im.add(key, 1, &[1, 2], &[2, 1], 100).err(),
        Some(ImprintError::Write)
    );
    assert_eq!(im.index_scratch_bytes().unwrap(), 0);
    assert_eq!(im.metas.len(), 0);
}

/// Mirrors `learned_fault_test.zig:180` "a live unknown-version suffix
/// refuses add without publishing a new record".
#[test]
fn a_live_unknown_version_suffix_refuses_add_without_publishing_a_new_record() {
    let root = scratch("live-version");
    learn_fresh(&root.path, &FIRST);
    let mut im = Imprint::open(&root.path, 1, 1 << 20).expect("the imprint opens");
    let dir = im.dir.clone();
    let future = [0x494d_5052u32, 3, 99, 0, 1, 2, 0, 100, 0];
    append_index(Path::new(&dir), &words_bytes(&future));
    assert_eq!(
        im.add(key_of(&[31, 32]), 1, &[31, 32], &[], 100).err(),
        Some(ImprintError::Version)
    );
    assert_eq!(im.index_scratch_bytes().unwrap(), 96);
    assert_eq!(im.metas.len(), 1);
}

/// Mirrors `learned_fault_test.zig:196` "short future-version prefixes
/// preserve index bytes and payloads on open and live add".
#[test]
fn short_future_version_prefixes_preserve_index_bytes_and_payloads_on_open_and_live_add() {
    let future = [0x494d_5052u32, 3, 99, 0, 1, 2, 0, 100, 0];
    let bytes = words_bytes(&future);
    for prefix in [false, true] {
        for live in [false, true] {
            for cut in 8usize..36 {
                let root = scratch(&format!("future-{prefix}-{live}-{cut}"));
                if prefix {
                    learn_fresh(&root.path, &FIRST);
                }
                let mut im = Imprint::open(&root.path, 1, 1 << 20).expect("the imprint opens");
                let dir = im.dir.clone();
                append_index(Path::new(&dir), &bytes[..cut]);
                let len = (if prefix { 60 } else { 0 }) + cut;
                let expected = std::fs::read(Path::new(&dir).join("index")).unwrap();
                put(Path::new(&dir), "00000000000000af.bin", 7);
                if live {
                    assert_eq!(
                        im.add(key_of(&[31, 32]), 1, &[31, 32], &[], 100).err(),
                        Some(ImprintError::Version)
                    );
                } else {
                    assert_eq!(
                        Imprint::open(&root.path, 1, 1 << 20).err(),
                        Some(ImprintError::Version)
                    );
                }
                assert_eq!(im.index_scratch_bytes().unwrap(), len as u64);
                let actual = std::fs::read(Path::new(&dir).join("index")).unwrap();
                assert_eq!(&actual[..len], &expected[..len]);
                assert!(Path::new(&dir).join("00000000000000af.bin").exists());
                if prefix {
                    assert!(
                        Path::new(&dir)
                            .join(format!("{:016x}.bin", key_of(&FIRST[..6])))
                            .exists()
                    );
                }
            }
        }
    }
}

/// Mirrors `learned_fault_test.zig:372` "uncertain reserve ACK reaches
/// Store rollback before any intent or half write".
#[test]
fn uncertain_reserve_ack_reaches_store_rollback_before_any_intent_or_half_write() {
    let root = scratch("ack");
    let mut im = Imprint::open(&root.path, 1, 1 << 20).expect("the imprint opens");
    im.admission = admission();
    let fake = Fake::default().paired();
    {
        let mut f = fake.0.borrow_mut();
        f.at = 5;
        f.disk_fail_reserve_ack = true;
    }
    let mut s = Store::new(fake.clone(), rules(), 1 << 20).with_imprint(im);
    let _ = s.lookup(&PROMPT, 7, &[5], &[], &[]);
    assert!(s.keep(&PROMPT, 5, std::ptr::null_mut(), &[], &[]));
    assert!(!fake.0.borrow().disk_reserved);
    assert_eq!(fake.0.borrow().disk_finishes, 1);
    assert_eq!(fake.0.borrow().writes, 0);
    assert!(s.imprint().unwrap().pending_write().unwrap().is_none());
}

/// Mirrors `learned_fault_test.zig:394` "failed rollback deletion survives
/// restart and recovers before cap admission" through the paired family's
/// peer write fault.
#[test]
fn failed_peer_rollback_deletion_survives_restart_and_recovers_before_cap_admission() {
    let root = scratch("pending");
    let key = key_of(&PROMPT[..6]);
    for round in 0..2usize {
        let mut im = Imprint::open(&root.path, 1, 400).expect("the imprint opens");
        im.admission = admission();
        let fake = Fake::default().paired();
        {
            let mut f = fake.0.borrow_mut();
            f.at = 5;
            f.disk_fail_peer = round == 0;
            f.disk_fail_delete = round == 0;
        }
        let mut s = Store::new(fake.clone(), rules(), 1 << 20).with_imprint(im);
        let _ = s.lookup(&PROMPT, 7, &[5], &[], &[]);
        assert!(s.keep(&PROMPT, 5, std::ptr::null_mut(), &[], &[]));
        assert_eq!(fake.0.borrow().writes, 1);
        let im = s.imprint().unwrap();
        if round == 0 {
            assert_eq!(im.pending_write().unwrap(), Some(key));
            assert!(!im.has(key));
        } else {
            assert!(im.pending_write().unwrap().is_none());
            assert!(im.has(key));
        }
        assert!(!fake.0.borrow().disk_reserved);
        assert_eq!(im.admission.reserved, 0);
    }
}
