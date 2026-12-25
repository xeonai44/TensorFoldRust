//! Lesson publication is one transaction across live units, replacement gates,
//! and durable frames.
//!
//! Port of `zig/src/living/memory/transaction_test.zig` (200 lines).

use super::bank::Bank;
use super::bank_test::{taught_in, Mock, TempDir};
use super::lesson::ConsolidateOutcome;
use super::store;
use super::types::TeachChunkInput;
use super::Error;
use std::path::Path;

const JOURNAL_BACKUP: &str = "living-weights.delta.saved";

fn routes(b: &mut Bank, ids: &[u32]) -> bool {
    match b.route_and_compose(ids).unwrap() {
        Some(snap) => {
            b.backend.drop_snap(snap);
            true
        }
        None => false,
    }
}

fn block_journal(tmp: &TempDir) {
    let dir = Path::new(&tmp.path);
    let delta = dir.join(store::DELTA_FILE_NAME);
    let backup = dir.join(JOURNAL_BACKUP);
    if delta.exists() {
        std::fs::rename(&delta, &backup).unwrap();
    }
    std::fs::create_dir_all(&delta).unwrap();
    std::fs::write(delta.join("x"), b"x").unwrap();
}

fn unblock_journal(tmp: &TempDir) {
    let dir = Path::new(&tmp.path);
    let delta = dir.join(store::DELTA_FILE_NAME);
    let backup = dir.join(JOURNAL_BACKUP);
    let _ = std::fs::remove_dir_all(&delta);
    if backup.exists() {
        std::fs::rename(&backup, &delta).unwrap();
    }
}

fn fail_directory_sync(_: &str) -> Result<(), store::Error> {
    Err(store::Error::AccessDenied)
}

#[test]
fn bank_lesson_a_failed_multi_unit_replacement_restores_live_state_and_leaves_reload_unchanged() {
    let tmp = TempDir::new("tx-failed-replace");
    let mut b = taught_in(&tmp.path, true);
    let old_ids = [40u32, 41, 42, 43];
    b.teach_chunk(TeachChunkInput {
        parent_id: 8,
        body_ids: &old_ids,
        gate_ids: &old_ids,
        is_small_fact: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    b.save().unwrap();
    assert_eq!(1, b.supersede_durable(8, 7).unwrap());
    let old_uid = [b.units[0].unit_id, b.units[1].unit_id];
    let old_version = b.version;
    let new_a = [50u32, 51, 52, 53];
    let new_b = [60u32, 61, 62, 63];
    b.teach_chunk(TeachChunkInput {
        parent_id: 9,
        body_ids: &new_a,
        gate_ids: &new_a,
        is_small_fact: true,
        staged: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    b.teach_chunk(TeachChunkInput {
        parent_id: 9,
        body_ids: &new_b,
        gate_ids: &new_b,
        is_small_fact: true,
        staged: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    let staged_next_uid = b.next_unit_id;
    let staged_next_epoch = b.next_epoch;

    block_journal(&tmp);
    assert!(b.commit_lesson(9, &[7], Some(8)).is_err());
    assert_eq!(2, b.units.len());
    assert_eq!(old_uid, [b.units[0].unit_id, b.units[1].unit_id]);
    assert_eq!(0, b.units[0].gate.superseded_by);
    assert_eq!(7, b.units[1].gate.superseded_by);
    assert_eq!(0, b.staged.len());
    assert_eq!(old_version, b.version);
    assert_eq!(staged_next_uid, b.next_unit_id);
    assert_eq!(staged_next_epoch, b.next_epoch);
    unblock_journal(&tmp);

    let mut back = Bank::new(&tmp.path, Box::new(Mock::new()));
    assert!(back.load_if_present().unwrap());
    assert_eq!(8, back.max_parent_id()); // no unit from the failed parent 9 was replayed
    assert_eq!(2, back.units.len());
    assert_eq!(old_uid, [back.units[0].unit_id, back.units[1].unit_id]);
    assert_eq!(7, back.units[1].gate.superseded_by);
}

#[test]
fn bank_lesson_directory_sync_failure_after_batch_rename_keeps_the_committed_replacement() {
    let tmp = TempDir::new("tx-post-rename");
    let mut b = taught_in(&tmp.path, true);
    let new_a = [50u32, 51, 52, 53];
    b.teach_chunk(TeachChunkInput {
        parent_id: 8,
        body_ids: &new_a,
        gate_ids: &new_a,
        is_small_fact: true,
        staged: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    b.teach_chunk(TeachChunkInput {
        parent_id: 8,
        body_ids: &new_a,
        gate_ids: &new_a,
        is_small_fact: true,
        staged: true,
        ..TeachChunkInput::default()
    })
    .unwrap();

    assert_eq!(
        2,
        b.commit_lesson_with_sync(8, &[7], None, &mut fail_directory_sync)
            .unwrap()
    );
    assert_eq!(2, b.units.len());
    for u in &b.units {
        assert_eq!(8, u.parent_id);
    }
    assert_eq!(b.unflushed_from, b.units.len());
    let ask = [50u32, 51, 52];
    assert!(routes(&mut b, &ask));

    let mut back = Bank::new(&tmp.path, Box::new(Mock::new()));
    assert!(back.load_if_present().unwrap());
    assert_eq!(2, back.units.len());
    for u in &back.units {
        assert_eq!(8, u.parent_id);
    }
    assert!(routes(&mut back, &ask));
}

#[test]
fn bank_consolidate_a_post_rename_sync_error_keeps_the_pruned_candidate_live_and_reloadable() {
    let tmp = TempDir::new("tx-consolidate");
    let mut b = taught_in(&tmp.path, true);
    let old_ids = [40u32, 41, 42, 43];
    b.teach_chunk(TeachChunkInput {
        parent_id: 8,
        body_ids: &old_ids,
        gate_ids: &old_ids,
        is_small_fact: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    b.save().unwrap();
    assert_eq!(1, b.supersede_durable(8, 7).unwrap());
    let mut outcome = ConsolidateOutcome::default();
    assert_eq!(
        Err(Error::AccessDenied),
        b.consolidate_with_sync(true, false, &mut fail_directory_sync, &mut outcome)
    );
    assert!(outcome.committed);
    assert_eq!(1, outcome.report.pruned_superseded);
    assert_eq!(1, b.units.len());
    assert_eq!(7, b.units[0].parent_id);

    let mut back = Bank::new(&tmp.path, Box::new(Mock::new()));
    assert!(back.load_if_present().unwrap());
    assert_eq!(1, back.units.len());
    assert_eq!(7, back.units[0].parent_id);
}

#[test]
fn bank_supersede_a_failed_non_standing_save_preserves_compacted_skill_ownership() {
    let tmp = TempDir::new("tx-skill");
    let mut b = taught_in(&tmp.path, true);
    let pol1 = [50u32, 51, 52];
    let pol2 = [53u32, 54, 55];
    b.teach_chunk(TeachChunkInput {
        parent_id: 10,
        body_ids: &pol1,
        gate_ids: &[],
        is_standing: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    b.teach_chunk(TeachChunkInput {
        parent_id: 11,
        body_ids: &pol2,
        gate_ids: &[],
        is_standing: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    b.consolidate(false, true).unwrap();
    assert_eq!(2, b.skill_rec.len());
    assert_eq!(2, b.skill_policy_count);

    let skill_values: Vec<f32> = b
        .skill_rec
        .iter()
        .flat_map(|layer| layer.delta.iter().copied())
        .collect();
    let old_gates: Vec<u32> = b.units.iter().map(|u| u.gate.superseded_by).collect();
    let old_version = b.version;
    let dir = Path::new(&tmp.path);
    let base = dir.join(store::FILE_NAME);
    let backup = dir.join("living-weights.safetensors.saved");
    std::fs::rename(&base, &backup).unwrap();
    std::fs::create_dir_all(&base).unwrap();
    std::fs::write(base.join("x"), b"x").unwrap();

    assert!(b.supersede_durable(7, 12).is_err());
    assert_eq!(3, b.units.len());
    for (u, old) in b.units.iter().zip(old_gates.iter()) {
        assert_eq!(*old, u.gate.superseded_by);
    }
    assert_eq!(old_version, b.version);
    assert_eq!(2, b.skill_rec.len());
    assert_eq!(2, b.skill_policy_count);
    let now_values: Vec<f32> = b
        .skill_rec
        .iter()
        .flat_map(|layer| layer.delta.iter().copied())
        .collect();
    assert_eq!(skill_values, now_values);
}

#[test]
fn port_added_transaction_staged_lesson_commits_once_and_discards_staged_entries() {
    let tmp = TempDir::new("tx-staged-commit");
    let mut b = taught_in(&tmp.path, false);
    let ids = [40u32, 41, 42, 43];
    b.teach_chunk(TeachChunkInput {
        parent_id: 8,
        body_ids: &ids,
        gate_ids: &ids,
        is_small_fact: true,
        staged: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    assert_eq!(1, b.staged.len());
    assert_eq!(1, b.commit_lesson(8, &[], None).unwrap());
    assert_eq!(2, b.units.len());
    assert_eq!(0, b.staged.len());
}
