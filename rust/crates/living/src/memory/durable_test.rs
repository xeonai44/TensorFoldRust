//! The bank's durable state: a compaction interrupted before its journal goes
//! replays nothing twice.
//!
//! Port of `zig/src/living/memory/durable_test.zig` (101 lines).

use super::bank_test::{taught_in, Mock, TempDir};
use super::bank::Bank;
use super::store;
use super::types::TeachChunkInput;

fn block(tmp: &TempDir, name: &str) {
    let path = std::path::Path::new(&tmp.path).join(name);
    std::fs::create_dir_all(&path).unwrap();
    std::fs::write(path.join("x"), b"x").unwrap();
}

fn unblock(tmp: &TempDir, name: &str) {
    let path = std::path::Path::new(&tmp.path).join(name);
    let _ = std::fs::remove_dir_all(path);
}

#[test]
fn bank_durable_a_crash_after_a_compactions_base_and_before_its_journal_delete_replays_no_unit_twice() {
    let tmp = TempDir::new("durable-crash");
    let mut b = taught_in(&tmp.path, true); // base written: the next unit goes to the journal
    let more = [40u32, 41, 42, 43];
    b.teach_chunk(TeachChunkInput {
        parent_id: 8,
        body_ids: &more,
        gate_ids: &more,
        is_small_fact: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    b.save().unwrap();
    let dir = std::path::Path::new(&tmp.path);
    std::fs::copy(
        dir.join(store::DELTA_FILE_NAME),
        dir.join("journal.kept"),
    )
    .unwrap();
    b.save_full().unwrap(); // the compaction: both units in the base, then the journal deleted
    std::fs::rename(
        dir.join("journal.kept"),
        dir.join(store::DELTA_FILE_NAME),
    )
    .unwrap(); // as if that delete never happened
    let mut back = Bank::new(&tmp.path, Box::new(Mock::new()));
    assert!(back.load_if_present().unwrap());
    assert_eq!(2, back.units.len());
}

#[test]
fn bank_durable_a_forget_whose_journal_write_fails_leaves_the_bank_as_it_was_and_one_that_succeeds_outlives_a_restart() {
    let tmp = TempDir::new("durable-forget");
    let mut b = taught_in(&tmp.path, true);
    block(&tmp, store::DELTA_FILE_NAME);
    assert!(b.forget_durable(7).is_err());
    assert_eq!(1, b.units.len()); // the reply said failure: the fact still answers
    unblock(&tmp, store::DELTA_FILE_NAME);
    assert_eq!(1, b.forget_durable(7).unwrap());
    assert_eq!(0, b.units.len());
    let mut back = Bank::new(&tmp.path, Box::new(Mock::new()));
    assert!(back.load_if_present().unwrap());
    assert!(!back.has_units()); // the deletion the reply reported is the one on disk
}

#[test]
fn bank_durable_a_compacting_forget_whose_base_write_fails_puts_back_every_unit_and_every_revived_belief() {
    let tmp = TempDir::new("durable-compact-forget");
    let mut b = taught_in(&tmp.path, false); // no base yet: a forget writes one whole
    let more = [40u32, 41, 42, 43];
    b.teach_chunk(TeachChunkInput {
        parent_id: 8,
        body_ids: &more,
        gate_ids: &more,
        is_small_fact: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    assert_eq!(1, b.supersede_parent(8, 7)); // 7 replaced 8: forgetting 7 revives 8
    let ids = [b.units[0].unit_id, b.units[1].unit_id];
    block(&tmp, store::FILE_NAME);
    assert!(b.forget_durable(7).is_err());
    assert_eq!(2, b.units.len());
    assert_eq!(ids, [b.units[0].unit_id, b.units[1].unit_id]);
    assert_eq!(7, b.units[1].gate.superseded_by);
    unblock(&tmp, store::FILE_NAME);
    assert_eq!(1, b.forget_durable(7).unwrap());
    assert_eq!(1, b.units.len());
    assert_eq!(0, b.units[0].gate.superseded_by);
}

#[test]
fn bank_durable_a_clear_whose_files_cannot_go_keeps_every_unit_and_says_so() {
    let tmp = TempDir::new("durable-clear");
    let mut b = taught_in(&tmp.path, true);
    block(&tmp, store::DELTA_FILE_NAME);
    assert!(b.clear_durable().is_err());
    assert_eq!(1, b.units.len());
    unblock(&tmp, store::DELTA_FILE_NAME);
    assert_eq!(1, b.clear_durable().unwrap());
    assert!(!b.has_units());
}
