//! Atomic live-state and persistence transactions for staged lessons and
//! sleep-time consolidation.
//!
//! Port of `zig/src/living/memory/lesson.zig` (530 lines).

use super::bank::Bank;
use super::compress::add_scaled;
use super::journal::{self, DeltaOp, DeltaFrame};
use super::save;
use super::store;
use super::types::{ConsolidateReport, RecLayerData};
use super::unit_store;
use super::Error;
use std::fs;

/// Upstream: `lesson.zig:331  pub const ConsolidateOutcome`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConsolidateOutcome {
    pub report: ConsolidateReport,
    pub committed: bool,
}

fn default_sync(path: &str) -> Result<(), store::Error> {
    store::sync_parent(path)
}

fn persisted_base_length(b: &Bank, path: &str) -> u64 {
    fs::metadata(path)
        .map(|m| m.len())
        .unwrap_or(b.last_bytes)
}

struct Snapshot {
    units: Vec<super::types::Unit>,
    skill: Vec<RecLayerData>,
    skill_pols: u32,
    version: u64,
    base_saved: bool,
    pending_deltas: u32,
    unflushed_from: usize,
    journal_gen: u64,
    last_bytes: u64,
}

impl Snapshot {
    fn take(b: &Bank) -> Snapshot {
        Snapshot {
            units: b.units.clone(),
            skill: b.skill_rec.clone(),
            skill_pols: b.skill_policy_count,
            version: b.version,
            base_saved: b.base_saved,
            pending_deltas: b.pending_deltas,
            unflushed_from: b.unflushed_from,
            journal_gen: b.journal_gen,
            last_bytes: b.last_bytes,
        }
    }

    fn restore(self, b: &mut Bank) {
        b.units = self.units;
        b.skill_rec = self.skill;
        b.skill_policy_count = self.skill_pols;
        b.version = self.version;
        b.base_saved = self.base_saved;
        b.pending_deltas = self.pending_deltas;
        b.unflushed_from = self.unflushed_from;
        b.journal_gen = self.journal_gen;
        b.last_bytes = self.last_bytes;
        b.rebuild_bridges();
    }
}

fn replace_live(
    b: &mut Bank,
    candidate_unflushed: &mut usize,
    parent_id: u32,
    skill_changed: &mut bool,
) -> Result<(), Error> {
    let mut changed = false;
    let mut i = 0usize;
    while i < b.units.len() {
        if b.units[i].parent_id == parent_id {
            *skill_changed = *skill_changed || b.units[i].gate.is_standing;
            b.units.remove(i);
            if i < *candidate_unflushed {
                *candidate_unflushed -= 1;
            }
            changed = true;
            continue;
        }
        if b.units[i].gate.superseded_by == parent_id {
            *skill_changed = *skill_changed || b.units[i].gate.is_standing;
            b.units[i].gate.superseded_by = 0;
            changed = true;
        }
        i += 1;
    }
    if changed {
        b.version = b.version.checked_add(1).ok_or(Error::VersionExhausted)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prepare_delta_frames(
    b: &Bank,
    added_ids: &[u32],
    replace_ids: &[u32],
    replace_effective: &[bool],
    superseded_pid: u32,
    supersede_effective: bool,
    new_parent_id: u32,
    frame_count: usize,
) -> Result<Vec<DeltaFrame>, Error> {
    let mut frames: Vec<DeltaFrame> = Vec::with_capacity(frame_count);
    for &uid in added_ids {
        let u = b
            .units
            .iter()
            .find(|u| u.unit_id == uid)
            .ok_or(Error::MissingLessonUnit)?;
        frames.push(DeltaFrame {
            op: DeltaOp::AddUnit,
            payload: unit_store::serialize_single_unit(b, u)?,
        });
    }
    for (&pid, &effective) in replace_ids.iter().zip(replace_effective.iter()) {
        if !effective {
            continue;
        }
        frames.push(DeltaFrame {
            op: DeltaOp::ForgetParent,
            payload: pid.to_le_bytes().to_vec(),
        });
    }
    if supersede_effective {
        let mut payload = Vec::with_capacity(8);
        payload.extend_from_slice(&superseded_pid.to_le_bytes());
        payload.extend_from_slice(&new_parent_id.to_le_bytes());
        frames.push(DeltaFrame {
            op: DeltaOp::SupersedeParent,
            payload,
        });
    }
    assert_eq!(frames.len(), frame_count);
    Ok(frames)
}

/// Publishes a staged lesson and every final tombstone in one atomic disk transaction.
///
/// Upstream: `lesson.zig:148  pub fn commitLesson`.
pub fn commit_lesson(
    b: &mut Bank,
    new_parent_id: u32,
    replace_ids: &[u32],
    superseded_id: Option<u32>,
) -> Result<u32, Error> {
    commit_lesson_with_sync(b, new_parent_id, replace_ids, superseded_id, &mut default_sync)
}

/// `commitLesson` with the directory-sync hook injected.
///
/// Upstream: `lesson.zig:156  pub fn commitLessonWithSync`.
pub fn commit_lesson_with_sync<F>(
    b: &mut Bank,
    new_parent_id: u32,
    replace_ids: &[u32],
    superseded_id: Option<u32>,
    sync_dir: &mut F,
) -> Result<u32, Error>
where
    F: FnMut(&str) -> Result<(), store::Error>,
{
    let mut added_n = 0usize;
    let mut added_standing = false;
    for u in &b.staged {
        if u.parent_id == new_parent_id {
            added_n += 1;
            added_standing = added_standing || u.gate.is_standing;
        }
    }
    if added_n == 0 {
        return Ok(0);
    }

    let mut replace_effective = vec![false; replace_ids.len()];
    let mut replacement_frames = 0usize;
    for (ri, &pid) in replace_ids.iter().enumerate() {
        let mut effective = pid == new_parent_id;
        for u in &b.units {
            if u.parent_id == pid || u.gate.superseded_by == pid {
                effective = true;
                break;
            }
        }
        for &earlier in &replace_ids[..ri] {
            if earlier == pid {
                effective = false;
                break;
            }
        }
        replace_effective[ri] = effective;
        replacement_frames += usize::from(effective);
    }
    let mut supersede_effective = false;
    let superseded_pid = superseded_id.unwrap_or(0);
    if let Some(id) = superseded_id {
        if id != 0 && id != new_parent_id {
            supersede_effective = true;
            for (&pid, &effective) in replace_ids.iter().zip(replace_effective.iter()) {
                if effective && pid == superseded_pid {
                    supersede_effective = false;
                    break;
                }
            }
            let mut found = false;
            for u in &b.units {
                if u.parent_id != superseded_pid {
                    continue;
                }
                let mut active = u.gate.superseded_by == 0;
                for (&pid, &effective) in replace_ids.iter().zip(replace_effective.iter()) {
                    if effective && u.gate.superseded_by == pid {
                        active = true;
                    }
                }
                if active {
                    found = true;
                    break;
                }
            }
            supersede_effective = supersede_effective && found;
        }
    }
    let frame_count = added_n
        .checked_add(replacement_frames + usize::from(supersede_effective))
        .ok_or(Error::Backend("OutOfMemory".into()))?;

    let old = Snapshot::take(b);
    let old_skill_empty = old.skill.is_empty();
    let mut candidate_unflushed = b.unflushed_from;
    let mut skill_changed = added_standing;

    // Move this lesson's staged units into the live set.
    let mut added_ids: Vec<u32> = Vec::with_capacity(added_n);
    let mut si = 0usize;
    while si < b.staged.len() {
        if b.staged[si].parent_id != new_parent_id {
            si += 1;
            continue;
        }
        let u = b.staged.remove(si);
        added_ids.push(u.unit_id);
        b.units.push(u);
    }
    assert_eq!(added_ids.len(), added_n);

    if b.version == u64::MAX {
        old.restore(b);
        return Err(Error::VersionExhausted);
    }
    b.version += 1;

    for (&pid, &effective) in replace_ids.iter().zip(replace_effective.iter()) {
        if !effective {
            continue;
        }
        if let Err(e) = replace_live(b, &mut candidate_unflushed, pid, &mut skill_changed) {
            old.restore(b);
            return Err(e);
        }
    }
    if supersede_effective {
        let mut changed = false;
        for u in &mut b.units {
            if u.parent_id != superseded_pid || u.gate.superseded_by != 0 {
                continue;
            }
            skill_changed = skill_changed || u.gate.is_standing;
            u.gate.superseded_by = new_parent_id;
            changed = true;
        }
        if changed {
            if b.version == u64::MAX {
                old.restore(b);
                return Err(Error::VersionExhausted);
            }
            b.version += 1;
        }
    }
    if skill_changed {
        b.free_skill_rec();
    }
    b.rebuild_bridges();

    let final_pending = match b.pending_deltas.checked_add(frame_count as u32) {
        Some(v) => v,
        None => {
            old.restore(b);
            return Err(Error::TooManyRecords);
        }
    };
    let use_delta = b.calibrated
        && !b.units.is_empty()
        && b.base_saved
        && candidate_unflushed + added_n == b.units.len()
        && b.skill_rec.is_empty()
        && old_skill_empty
        && final_pending <= 16;
    let path = b.file_path();
    let dpath = b.delta_path();
    if use_delta {
        let frames = match prepare_delta_frames(
            b,
            &added_ids,
            replace_ids,
            &replace_effective,
            superseded_pid,
            supersede_effective,
            new_parent_id,
            frame_count,
        ) {
            Ok(f) => f,
            Err(e) => {
                old.restore(b);
                return Err(e);
            }
        };
        let mut appended = journal::AppendResult::default();
        if let Err(e) = journal::append_delta_frames_with_sync(
            &dpath,
            b.journal_gen,
            &frames,
            &mut appended,
            sync_dir,
        ) {
            if !appended.committed {
                old.restore(b);
                return Err(Error::from(e));
            }
        }
        b.unflushed_from = b.units.len();
        b.pending_deltas = final_pending;
        let base_len = persisted_base_length(b, &path);
        b.last_bytes = base_len.checked_add(appended.end).unwrap_or(b.last_bytes);
    } else {
        let mut published = false;
        if let Err(e) = save::save_full_with_sync(b, sync_dir, &mut published) {
            if !published {
                old.restore(b);
                return Err(e);
            }
        }
    }
    // snapshot dropped: the committed live state stays
    drop(old);
    Ok(added_n as u32)
}

struct BuiltSkill {
    skill: Vec<RecLayerData>,
    count: u32,
}

fn build_skill(b: &Bank) -> BuiltSkill {
    let arch = b.backend.arch();
    if arch.num_rec == 0 {
        return BuiltSkill {
            skill: Vec::new(),
            count: 0,
        };
    }
    let count = b
        .units
        .iter()
        .filter(|u| u.gate.is_active() && u.gate.is_standing && u.rec.len() == arch.num_rec)
        .count();
    if count == 0 {
        return BuiltSkill {
            skill: Vec::new(),
            count: 0,
        };
    }
    let w_each = 1.0 / (count as f32).sqrt();
    let mut rec = Vec::with_capacity(arch.num_rec);
    for r in 0..arch.num_rec {
        let mut acc = vec![0f32; arch.rec_heads * arch.rec_rows * arch.rec_cols];
        for u in &b.units {
            if u.gate.is_active() && u.gate.is_standing && u.rec.len() == arch.num_rec {
                add_scaled(&u.rec[r].delta, w_each, &mut acc);
            }
        }
        rec.push(RecLayerData {
            delta: acc,
            conv: Vec::new(),
        });
    }
    BuiltSkill {
        skill: rec,
        count: count as u32,
    }
}

/// Consolidates into a candidate, restoring all owned state if its full base cannot be published.
///
/// Upstream: `lesson.zig:415  pub fn consolidateWithSync`.
pub fn consolidate_with_sync<F>(
    b: &mut Bank,
    prune_superseded: bool,
    compact_policies: bool,
    sync_dir: &mut F,
    outcome: &mut ConsolidateOutcome,
) -> Result<(), Error>
where
    F: FnMut(&str) -> Result<(), store::Error>,
{
    outcome.report = ConsolidateReport {
        compacted_deltas: b.pending_deltas,
        ..ConsolidateReport::default()
    };
    outcome.committed = false;
    let committed_version = b
        .version
        .checked_add(1)
        .ok_or(Error::VersionExhausted)?;
    let old = Snapshot::take(b);
    let old_pending = b.pending_deltas;
    let built = if compact_policies {
        build_skill(b)
    } else {
        BuiltSkill {
            skill: Vec::new(),
            count: 0,
        }
    };
    let mut removed = 0usize;
    let mut i = 0usize;
    while i < b.units.len() {
        if prune_superseded && b.units[i].gate.superseded_by != 0 {
            b.units.remove(i);
            removed += 1;
            if i < b.unflushed_from {
                b.unflushed_from -= 1;
            }
            continue;
        }
        i += 1;
    }
    b.skill_rec = built.skill;
    b.skill_policy_count = built.count;
    b.rebuild_bridges();

    let mut published = false;
    let mut commit_error: Option<Error> = None;
    if let Err(e) = save::save_full_with_sync(b, sync_dir, &mut published) {
        if !published {
            old.restore(b);
            return Err(e);
        }
        commit_error = Some(e);
    }
    outcome.committed = published;
    b.version = committed_version;
    outcome.report = ConsolidateReport {
        units: b.active_unit_count(),
        pruned_superseded: removed as u32,
        consolidated_policies: built.count,
        compacted_deltas: old_pending,
        clusters: b.cluster_index.n_clusters as u32,
        bytes: b.last_bytes,
    };
    // snapshot dropped: committed state remains
    drop(old);
    if let Some(e) = commit_error {
        return Err(e);
    }
    Ok(())
}

/// Upstream: `bank.zig:307  pub fn consolidate`.
pub fn consolidate(
    b: &mut Bank,
    prune_superseded: bool,
    compact_policies: bool,
) -> Result<ConsolidateReport, Error> {
    let mut outcome = ConsolidateOutcome::default();
    consolidate_with_sync(
        b,
        prune_superseded,
        compact_policies,
        &mut default_sync,
        &mut outcome,
    )?;
    Ok(outcome.report)
}
