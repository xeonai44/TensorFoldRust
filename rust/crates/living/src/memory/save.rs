//! Living-memory bank persistence writes: delta journal frames, tombstones,
//! durable forget/clear and full saves.
//!
//! Port of `zig/src/living/memory/save.zig` (449 lines).

use super::bank::Bank;
use super::journal::{self, DeltaOp};
use super::store::{self, DType, MetaKV, TensorSpec};
use super::types::ArchSpec;
use super::unit_store::{self, OwnedTensor};
use super::Error;
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

static QUARANTINE_SERIAL: AtomicU64 = AtomicU64::new(0);

fn default_sync(path: &str) -> Result<(), store::Error> {
    store::sync_parent(path)
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn persisted_base_length(b: &Bank, path: &str) -> u64 {
    fs::metadata(path).map(|m| m.len()).unwrap_or(b.last_bytes)
}

/// Appends only new units to `living-weights.delta` if a base exists and < 16
/// frames are pending; else `saveFull`.
///
/// Upstream: `save.zig:10  pub fn save`.
pub fn save(b: &mut Bank) -> Result<u64, Error> {
    save_with_sync(b, &mut default_sync)
}

/// `save` with the directory-sync hook injected.
///
/// Upstream: `save.zig:14  pub fn saveWithSync`.
pub fn save_with_sync<F>(b: &mut Bank, sync_dir: &mut F) -> Result<u64, Error>
where
    F: FnMut(&str) -> Result<(), store::Error>,
{
    b.last_persist_committed = false;
    if b.calibrated
        && !b.units.is_empty()
        && b.base_saved
        && b.unflushed_from == b.units.len()
        && b.skill_rec.is_empty()
    {
        return Ok(b.last_bytes);
    }
    if b.base_saved
        && b.pending_deltas < 16
        && b.unflushed_from < b.units.len()
        && b.skill_rec.is_empty()
    {
        let dpath = b.delta_path();
        let path = b.file_path();
        let mut delta_total: u64 = 0;
        let mut commit_error: Option<Error> = None;
        while b.unflushed_from < b.units.len() {
            b.last_persist_committed = false;
            let blob = unit_store::serialize_single_unit(b, &b.units[b.unflushed_from])?;
            let mut appended = journal::AppendResult::default();
            if let Err(e) = journal::append_delta_frame_with_sync(
                &dpath,
                b.journal_gen,
                DeltaOp::AddUnit,
                &blob,
                &mut appended,
                sync_dir,
            ) {
                if !appended.committed {
                    return Err(Error::from(e));
                }
                commit_error = Some(Error::from(e));
            }
            delta_total = appended.end;
            b.unflushed_from += 1;
            b.last_persist_committed = appended.committed;
            b.pending_deltas += 1;
            if commit_error.is_some() {
                break;
            }
        }
        let base_len = persisted_base_length(b, &path);
        b.last_bytes = base_len.saturating_add(delta_total);
        if let Some(e) = commit_error {
            return Err(e);
        }
        return Ok(b.last_bytes);
    }
    let mut published = false;
    save_full_with_sync(b, sync_dir, &mut published)
}

/// Appends a tombstone frame (forget or supersede), or compacts if no base,
/// threshold reached or bank empty.
///
/// Upstream: `save.zig:55  pub fn persistTombstone`.
pub fn persist_tombstone(b: &mut Bank, op: DeltaOp, pid_a: u32, pid_b: u32) -> Result<u64, Error> {
    let mut committed = false;
    persist_tombstone_with_sync(b, op, pid_a, pid_b, &mut default_sync, &mut committed)
}

fn persist_tombstone_with_sync<F>(
    b: &mut Bank,
    op: DeltaOp,
    pid_a: u32,
    pid_b: u32,
    sync_dir: &mut F,
    committed: &mut bool,
) -> Result<u64, Error>
where
    F: FnMut(&str) -> Result<(), store::Error>,
{
    b.last_persist_committed = false;
    *committed = false;
    if !b.calibrated || b.units.is_empty() {
        return save_full_with_sync(b, sync_dir, committed);
    }
    if b.base_saved
        && b.pending_deltas < 16
        && b.unflushed_from == b.units.len()
        && b.skill_rec.is_empty()
    {
        let dpath = b.delta_path();
        let path = b.file_path();
        let mut buf = [0u8; 8];
        buf[0..4].copy_from_slice(&pid_a.to_le_bytes());
        buf[4..8].copy_from_slice(&pid_b.to_le_bytes());
        let payload: &[u8] = if op == DeltaOp::SupersedeParent {
            &buf[0..8]
        } else {
            &buf[0..4]
        };
        let mut appended = journal::AppendResult::default();
        b.last_persist_committed = false;
        let mut commit_error: Option<Error> = None;
        if let Err(e) = journal::append_delta_frame_with_sync(
            &dpath,
            b.journal_gen,
            op,
            payload,
            &mut appended,
            sync_dir,
        ) {
            if !appended.committed {
                return Err(Error::from(e));
            }
            commit_error = Some(Error::from(e));
        }
        *committed = appended.committed;
        b.last_persist_committed = appended.committed;
        b.pending_deltas += 1;
        let base_len = persisted_base_length(b, &path);
        b.last_bytes = base_len.saturating_add(appended.end);
        if let Some(e) = commit_error {
            return Err(e);
        }
        return Ok(b.last_bytes);
    }
    save_full_with_sync(b, sync_dir, committed)
}

/// Forgets `parent_id`'s units durably, appending a tombstone when a base exists.
///
/// Upstream: `save.zig:103  pub fn forgetDurable`.
pub fn forget_durable(b: &mut Bank, parent_id: u32) -> Result<u32, Error> {
    forget_durable_with_sync(b, parent_id, &mut default_sync)
}

fn forget_durable_with_sync<F>(
    b: &mut Bank,
    parent_id: u32,
    sync_dir: &mut F,
) -> Result<u32, Error>
where
    F: FnMut(&str) -> Result<(), store::Error>,
{
    let mut taken_n = 0usize;
    let mut revived_n = 0usize;
    for u in &b.units {
        if u.parent_id == parent_id {
            taken_n += 1;
        } else if u.gate.superseded_by == parent_id {
            revived_n += 1;
        }
    }
    if taken_n == 0 && revived_n == 0 {
        return Ok(0);
    }
    if b.calibrated
        && b.base_saved
        && b.pending_deltas < 16
        && b.unflushed_from == b.units.len()
        && b.skill_rec.is_empty()
    {
        let mut committed = false;
        let mut commit_error: Option<Error> = None;
        if let Err(e) = persist_tombstone_with_sync(
            b,
            DeltaOp::ForgetParent,
            parent_id,
            0,
            sync_dir,
            &mut committed,
        ) {
            if !committed {
                return Err(e);
            }
            commit_error = Some(e);
        }
        let removed = b.forget_parent(parent_id);
        if let Some(e) = commit_error {
            return Err(e);
        }
        return Ok(removed);
    }
    let old_units = b.units.clone();
    let old_staged = b.staged.clone();
    let old_version = b.version;
    let old_skill = b.skill_rec.clone();
    let old_policy_count = b.skill_policy_count;
    let old_unflushed = b.unflushed_from;
    let mut standing = false;
    let mut at = 0usize;
    let mut i = 0usize;
    let mut taken = 0usize;
    while i < b.units.len() {
        let u = &mut b.units[i];
        if u.parent_id == parent_id {
            standing = standing || u.gate.is_standing;
            b.units.remove(i);
            if i < b.unflushed_from {
                b.unflushed_from -= 1;
            }
            taken += 1;
            at += 1;
            continue;
        }
        if u.gate.superseded_by == parent_id {
            standing = standing || u.gate.is_standing;
            u.gate.superseded_by = 0;
        }
        i += 1;
        at += 1;
    }
    let _ = at;
    let _ = old_staged;
    if standing {
        b.free_skill_rec();
    }
    if taken > 0 || revived_n > 0 {
        if b.version == u64::MAX {
            b.units = old_units;
            b.skill_rec = old_skill;
            b.skill_policy_count = old_policy_count;
            b.unflushed_from = old_unflushed;
            b.rebuild_bridges();
            return Err(Error::VersionExhausted);
        }
        b.version += 1;
    }
    let mut published = false;
    let mut commit_error: Option<Error> = None;
    if let Err(e) = save_full_with_sync(b, sync_dir, &mut published) {
        if !published {
            b.units = old_units;
            b.skill_rec = old_skill;
            b.skill_policy_count = old_policy_count;
            b.unflushed_from = old_unflushed;
            b.version = old_version;
            b.rebuild_bridges();
            return Err(e);
        }
        commit_error = Some(e);
    }
    b.rebuild_bridges();
    if let Some(e) = commit_error {
        return Err(e);
    }
    Ok(taken as u32)
}

/// Marks a replacement only when its tombstone or compacted base is durable;
/// pre-publication errors restore every flag.
///
/// Upstream: `save.zig:170  pub fn supersedeDurable`.
pub fn supersede_durable(
    b: &mut Bank,
    old_parent_id: u32,
    new_parent_id: u32,
) -> Result<u32, Error> {
    if old_parent_id == 0 || new_parent_id == 0 || old_parent_id == new_parent_id {
        return Ok(0);
    }
    let mut affected = 0u32;
    let mut standing = false;
    for u in &b.units {
        if u.parent_id == old_parent_id && u.gate.superseded_by == 0 {
            affected += 1;
            standing = standing || u.gate.is_standing;
        }
    }
    if affected == 0 {
        return Ok(0);
    }
    if b.calibrated
        && b.base_saved
        && b.pending_deltas < 16
        && b.unflushed_from == b.units.len()
        && b.skill_rec.is_empty()
    {
        let mut committed = false;
        let mut commit_error: Option<Error> = None;
        if let Err(e) = persist_tombstone_with_sync(
            b,
            DeltaOp::SupersedeParent,
            old_parent_id,
            new_parent_id,
            &mut default_sync,
            &mut committed,
        ) {
            if !committed {
                return Err(e);
            }
            commit_error = Some(e);
        }
        let changed = b.supersede_parent(old_parent_id, new_parent_id);
        if let Some(e) = commit_error {
            return Err(e);
        }
        return Ok(changed);
    }
    let old_units = b.units.clone();
    let old_version = b.version;
    let old_skill = b.skill_rec.clone();
    let old_policy_count = b.skill_policy_count;
    if standing {
        b.free_skill_rec();
    }
    if b.version == u64::MAX {
        b.units = old_units;
        b.skill_rec = old_skill;
        b.skill_policy_count = old_policy_count;
        return Err(Error::VersionExhausted);
    }
    let changed = b.supersede_parent(old_parent_id, new_parent_id);
    let mut published = false;
    let mut commit_error: Option<Error> = None;
    if let Err(e) = save_full_with_sync(b, &mut default_sync, &mut published) {
        if !published {
            b.units = old_units;
            b.skill_rec = old_skill;
            b.skill_policy_count = old_policy_count;
            b.version = old_version;
            b.rebuild_bridges();
            return Err(e);
        }
        commit_error = Some(e);
    }
    if let Some(e) = commit_error {
        return Err(e);
    }
    Ok(changed)
}

fn detach_for_clear(path: &str, quarantine: &str) -> Result<bool, Error> {
    let st = match fs::symlink_metadata(path) {
        Ok(st) => st,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(Error::Backend(e.to_string())),
    };
    if st.file_type().is_dir() {
        return Err(Error::IsDir);
    }
    fs::rename(path, quarantine).map_err(|e| Error::Backend(e.to_string()))?;
    Ok(true)
}

fn clear_files_with_sync<F>(
    path: &str,
    dpath: &str,
    sync_dir: &mut F,
    committed: &mut bool,
) -> Result<(), Error>
where
    F: FnMut(&str) -> Result<(), store::Error>,
{
    *committed = false;
    let nonce = QUARANTINE_SERIAL.fetch_add(1, Ordering::Relaxed);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let qpath = format!("{path}.clear-{stamp:x}-{nonce:x}");
    let qdpath = format!("{dpath}.clear-{stamp:x}-{nonce:x}");
    let base_detached = detach_for_clear(path, &qpath)?;
    if let Err(e) = detach_for_clear(dpath, &qdpath) {
        if base_detached {
            if let Err(restore_error) = fs::rename(&qpath, path) {
                return Err(Error::Backend(restore_error.to_string()));
            }
        }
        return Err(e);
    }
    *committed = true;
    // Both public names are detached now; stale private quarantine files cannot replay as bank state.
    let _ = fs::remove_file(&qpath);
    let _ = fs::remove_file(&qdpath);
    sync_dir(path).map_err(Error::from)?;
    Ok(())
}

/// Removes the bank's files as one detach transaction before changing its live units.
///
/// Upstream: `save.zig:236  pub fn clearDurable`.
pub fn clear_durable(b: &mut Bank) -> Result<u32, Error> {
    b.last_persist_committed = false;
    let path = b.file_path();
    let dpath = b.delta_path();
    let mut committed = false;
    let mut commit_error: Option<Error> = None;
    if let Err(e) = clear_files_with_sync(&path, &dpath, &mut default_sync, &mut committed) {
        if !committed {
            return Err(e);
        }
        commit_error = Some(e);
    }
    b.last_persist_committed = committed;
    let removed = b.units.len() as u32;
    b.units.clear();
    b.free_skill_rec();
    finish_empty_save(b);
    b.rebuild_bridges();
    b.version += 1;
    if let Some(e) = commit_error {
        return Err(e);
    }
    Ok(removed)
}

fn finish_empty_save(b: &mut Bank) {
    b.last_bytes = 0;
    b.base_saved = false;
    b.pending_deltas = 0;
    b.unflushed_from = 0;
}

fn finish_full_save(b: &mut Bank, dpath: &str, nbytes: u64) {
    b.journal_gen += 1; // the old journal's frames are in this base: if its delete fails, it is never replayed
    let _ = fs::remove_file(dpath);
    b.base_saved = true;
    b.pending_deltas = 0;
    b.unflushed_from = b.units.len();
    b.last_bytes = nbytes;
}

/// Atomically writes the bank to `living-weights.safetensors` (`tf-living-memory-v8`) and removes the journal.
///
/// Upstream: `save.zig:277  pub fn saveFull`.
pub fn save_full(b: &mut Bank) -> Result<u64, Error> {
    let mut published = false;
    save_full_with_sync(b, &mut default_sync, &mut published)
}

/// `saveFull` with the directory-sync hook and publication flag.
///
/// Upstream: `save.zig:282  pub fn saveFullWithSync`.
pub fn save_full_with_sync<F>(
    b: &mut Bank,
    sync_dir: &mut F,
    published: &mut bool,
) -> Result<u64, Error>
where
    F: FnMut(&str) -> Result<(), store::Error>,
{
    b.last_persist_committed = false;
    *published = false;
    let path = b.file_path();
    let dpath = b.delta_path();
    if !b.calibrated || b.units.is_empty() {
        let mut committed = false;
        let mut commit_error: Option<Error> = None;
        if let Err(e) = clear_files_with_sync(&path, &dpath, sync_dir, &mut committed) {
            if !committed {
                return Err(e);
            }
            commit_error = Some(e);
        }
        *published = committed;
        b.last_persist_committed = committed;
        finish_empty_save(b);
        if let Some(e) = commit_error {
            return Err(e);
        }
        return Ok(0);
    }
    let arch: ArchSpec = b.backend.arch();
    let wl = b.w_lex.as_ref().ok_or(Error::BankNotCalibrated)?;
    let ws = b.w_sem.as_ref().ok_or(Error::BankNotCalibrated)?;
    let pref = b.prefix_state.as_ref().ok_or(Error::BankNotCalibrated)?;
    let _ = pref;

    // Build structural unit metadata JSON (NO raw text anywhere!)
    let mut unit_meta = String::from("[");
    for (i, u) in b.units.iter().enumerate() {
        if i > 0 {
            unit_meta.push(',');
        }
        unit_meta.push_str(&unit_store::unit_metadata_json(arch, u));
    }
    unit_meta.push(']');

    let skill_rk: u16 = u16::from(b.skill_rec.len() == arch.num_rec && arch.num_rec > 0);
    let floor_lex = format!("{}", wl.norm_floor.to_bits());
    let floor_sem = format!("{}", ws.norm_floor.to_bits());
    let hidden_s = arch.hidden.to_string();
    let num_attn_s = arch.num_attn.to_string();
    let num_rec_s = arch.num_rec.to_string();
    let layer_lex_s = arch.layer_lex.to_string();
    let layer_sem_s = arch.layer_sem.to_string();
    let prefix_len_s = b.prefix_ids.len().to_string();
    let lex_k_s = wl.k_pcs.to_string();
    let lex_cal_s = wl.n_cal.to_string();
    let sem_k_s = ws.k_pcs.to_string();
    let sem_cal_s = ws.n_cal.to_string();
    let next_uid_s = b.next_unit_id.to_string();
    let next_epoch_s = b.next_epoch.to_string();
    let journal_gen_s = (b.journal_gen + 1).to_string();
    let skill_rk_s = skill_rk.to_string();
    let skill_pols_s = b.skill_policy_count.to_string();
    let arch_sig = arch.signature();
    let family_name = arch.family.name();
    let meta = [
        MetaKV { key: "format", value: store::FORMAT_TAG },
        MetaKV { key: "family", value: family_name },
        MetaKV { key: "arch", value: &arch_sig },
        MetaKV { key: "hidden", value: &hidden_s },
        MetaKV { key: "num_attn", value: &num_attn_s },
        MetaKV { key: "num_rec", value: &num_rec_s },
        MetaKV { key: "layer_lex", value: &layer_lex_s },
        MetaKV { key: "layer_sem", value: &layer_sem_s },
        MetaKV { key: "prefix_len", value: &prefix_len_s },
        MetaKV { key: "lex_k", value: &lex_k_s },
        MetaKV { key: "lex_cal", value: &lex_cal_s },
        MetaKV { key: "lex_floor_bits", value: &floor_lex },
        MetaKV { key: "sem_k", value: &sem_k_s },
        MetaKV { key: "sem_cal", value: &sem_cal_s },
        MetaKV { key: "sem_floor_bits", value: &floor_sem },
        MetaKV { key: "next_uid", value: &next_uid_s },
        MetaKV { key: "next_epoch", value: &next_epoch_s },
        MetaKV { key: "journal_gen", value: &journal_gen_s },
        MetaKV { key: "skill_rk", value: &skill_rk_s },
        MetaKV { key: "skill_pols", value: &skill_pols_s },
        MetaKV { key: "units", value: &unit_meta },
    ];

    let prefix_bytes = u32_bytes(&b.prefix_ids);
    let suffix_bytes = u32_bytes(&b.suffix_ids);
    let prefix_shape = [b.prefix_ids.len()];
    let suffix_shape = [b.suffix_ids.len()];
    let mut owned: Vec<OwnedTensor> = Vec::new();

    // Whiteners: mean, basis and calibration tokens, all F32 as computed
    let wl_mean = f32_bytes(&wl.mean);
    let wl_basis = f32_bytes(&wl.basis);
    let wl_cal = f32_bytes(&wl.cal_tokens);
    let ws_mean = f32_bytes(&ws.mean);
    let ws_basis = f32_bytes(&ws.basis);
    let ws_cal = f32_bytes(&ws.cal_tokens);
    let w_fixed: Vec<(String, Vec<usize>, &[u8])> = vec![
        ("w.lex.mean".to_string(), vec![arch.hidden], &wl_mean),
        (
            "w.lex.basis".to_string(),
            vec![wl.k_pcs, arch.hidden],
            &wl_basis,
        ),
        (
            "w.lex.cal".to_string(),
            vec![wl.n_cal, arch.hidden],
            &wl_cal,
        ),
        ("w.sem.mean".to_string(), vec![arch.hidden], &ws_mean),
        (
            "w.sem.basis".to_string(),
            vec![ws.k_pcs, arch.hidden],
            &ws_basis,
        ),
        (
            "w.sem.cal".to_string(),
            vec![ws.n_cal, arch.hidden],
            &ws_cal,
        ),
    ];

    let mut skill_bytes: Vec<Vec<u8>> = Vec::new();
    if skill_rk > 0 {
        for rl in b.skill_rec.iter().take(arch.num_rec) {
            skill_bytes.push(f32_bytes(&rl.delta));
        }
    }

    // Memory units
    for (ui, u) in b.units.iter().enumerate() {
        unit_store::append_unit_tensors(&mut owned, arch, u, ui);
    }

    let mut tensors: Vec<TensorSpec<'_>> = vec![
        TensorSpec {
            name: "frame.prefix_ids",
            dtype: DType::U32,
            shape: &prefix_shape,
            bytes: &prefix_bytes,
        },
        TensorSpec {
            name: "frame.suffix_ids",
            dtype: DType::U32,
            shape: &suffix_shape,
            bytes: &suffix_bytes,
        },
    ];
    for (name, shape, bytes) in &w_fixed {
        tensors.push(TensorSpec {
            name,
            dtype: DType::F32,
            shape,
            bytes,
        });
    }
    let mut skill_names: Vec<String> = Vec::new();
    for r in 0..skill_bytes.len() {
        skill_names.push(format!("sk.rc.{r}.d"));
    }
    let skill_shape = [arch.rec_heads, arch.rec_rows, arch.rec_cols];
    for (r, bytes) in skill_bytes.iter().enumerate() {
        tensors.push(TensorSpec {
            name: &skill_names[r],
            dtype: DType::F32,
            shape: &skill_shape,
            bytes,
        });
    }
    for t in &owned {
        tensors.push(TensorSpec {
            name: &t.name,
            dtype: t.dtype,
            shape: &t.shape,
            bytes: &t.bytes,
        });
    }

    let mut written = store::AtomicWriteResult::default();
    if let Err(e) = store::write_file_atomic_with_sync(
        &path,
        &meta,
        &tensors,
        &mut written,
        sync_dir,
    ) {
        if !written.published {
            return Err(Error::from(e));
        }
        *published = true;
        b.last_persist_committed = true;
        finish_full_save(b, &dpath, written.bytes);
        return Err(Error::from(e));
    }
    *published = true;
    b.last_persist_committed = true;
    finish_full_save(b, &dpath, written.bytes);
    Ok(written.bytes)
}

