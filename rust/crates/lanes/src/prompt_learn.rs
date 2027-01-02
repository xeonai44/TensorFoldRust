//! --learn: a shared cut's kept state written to disk above the free-disk
//! floor and within the cap, on every rank.
//!
//! Port of `zig/src/core/prompt_learn.zig` (146 lines): the whole flow —
//! the identity hold, pending cleanup, payload arithmetic, the victim plan
//! across this identity's states and the others' trees, the optional
//! peer-rank hooks, the reserve, the journal, the write, the index, and
//! the bounded backoff on every refusal.

use crate::learned_dirs;
use crate::learned_plan::{self, Candidate, Need};
use crate::prompt_cache::{Snapshots, Store, StoreError};
use crate::prompt_imprint::{self, HoldState};

impl<F: Snapshots> Store<F> {
    /// A shared cut's state written to disk once (--learn): later
    /// sessions read it back, after a restart too. Upstream: `learn`
    /// (prompt_learn.zig:10).
    pub fn learn(&mut self, entry: u64, starts: &[u32]) {
        if self.imprint.is_none() {
            return;
        }
        let Some(index) = self.entries.iter().position(|e| e.id == entry) else {
            return;
        };
        if !self.entries[index].decode_spans.is_empty() {
            // Learned states are prompt arithmetic only: their key holds
            // no span map
            return;
        }
        if !self.family.writes_learned() {
            return;
        }
        if self.entries[index].image_frame != 0
            || !self.entries[index].images.is_empty()
            || !crate::cache_images::disk_safe(&self.entries[index].tokens)
        {
            return;
        }
        let (dir, root, cap) = {
            let im = self.imprint.as_ref().unwrap();
            (im.dir.clone(), im.root.clone(), im.cap)
        };
        let tokens = self.entries[index].tokens.clone();
        let at = self.entries[index].at;
        let bytes = self.entries[index].bytes;
        let key = prompt_imprint::key_of(&tokens);
        if self
            .imprint
            .as_ref()
            .is_some_and(|im| im.admission.waiting(&dir))
        {
            return;
        }
        let took = match self.imprint.as_mut().unwrap().try_hold() {
            HoldState::Busy => return,
            HoldState::Took => true,
            HoldState::Held => false,
        };
        let run = |this: &mut Self| {
            if this.finish_pending().is_err() {
                this.imprint.as_mut().unwrap().admission.refuse(&dir);
                return;
            }
            let (has_key, total) = {
                let im = this.imprint.as_ref().unwrap();
                (im.has(key), im.total())
            };
            if has_key || bytes > cap {
                return;
            }
            let payload_bytes =
                bytes.saturating_add(256 + (tokens.len() + starts.len()) as u64 * 4);
            let scratch = match this.imprint.as_ref().unwrap().index_scratch_bytes() {
                Ok(n) => n,
                // Upstream: the index unreadable stops the write outright
                Err(_) => return,
            };
            let disk_bytes = payload_bytes.saturating_add(scratch);
            if this
                .imprint
                .as_ref()
                .is_some_and(|im| im.admission.waiting(&dir))
            {
                return;
            }
            let local_need = match this
                .imprint
                .as_ref()
                .unwrap()
                .admission
                .shortfall(&dir, disk_bytes)
            {
                Some(n) => n,
                None => {
                    this.imprint.as_mut().unwrap().admission.refuse(&dir);
                    return;
                }
            };
            let extra = disk_bytes.saturating_sub(bytes);
            let peer_need = {
                let Store { family, entries, .. } = this;
                match family.peer_need(&entries[index].saved, extra) {
                    None => 0,
                    Some(Ok(n)) => n,
                    Some(Err(_)) => {
                        this.imprint.as_mut().unwrap().admission.refuse(&dir);
                        return;
                    }
                }
            };
            if peer_need == u64::MAX {
                this.imprint.as_mut().unwrap().admission.refuse(&dir);
                return;
            }
            let reclaim = this.imprint.as_ref().unwrap().reclaim_others;
            let others = if reclaim {
                match this.other_candidates() {
                    Ok(o) => o,
                    Err(()) => {
                        this.imprint.as_mut().unwrap().admission.refuse(&dir);
                        return;
                    }
                }
            } else {
                Vec::new()
            };
            let own_dir_bytes = match learned_dirs::bytes(&dir) {
                Ok(n) => n,
                Err(_) => return,
            };
            let other_bytes = if reclaim {
                match learned_dirs::total_others(&root, &dir) {
                    Ok(n) => n,
                    Err(_) => return,
                }
            } else {
                0
            };
            let used = total.max(own_dir_bytes).saturating_add(other_bytes);
            let cap_need = used.saturating_add(payload_bytes).saturating_sub(cap);
            let metas: Vec<(u64, u64, u64)> = {
                let im = this.imprint.as_ref().unwrap();
                im.metas.iter().map(|m| (m.key, m.bytes, m.used)).collect()
            };
            let mut candidates: Vec<Candidate> = Vec::with_capacity(metas.len() + others.len());
            for (i, (meta_key, meta_bytes, meta_used)) in metas.iter().enumerate() {
                let peer = match this.family.peer_reclaim(&dir, *meta_key) {
                    None => 0,
                    Some(Ok(n)) => n,
                    Some(Err(_)) => {
                        this.imprint.as_mut().unwrap().admission.refuse(&dir);
                        return;
                    }
                };
                let local = match this.family.reclaim(&dir, *meta_key) {
                    Some(Ok(n)) => n,
                    Some(Err(_)) => return,
                    None => 0,
                };
                candidates.push(Candidate {
                    key: i as u64,
                    local,
                    peer,
                    cap: *meta_bytes,
                    used: meta_used.saturating_add(1 << 63),
                });
            }
            for (i, other) in others.iter().enumerate() {
                candidates.push(Candidate {
                    key: (metas.len() + i) as u64,
                    local: other.local,
                    peer: other.peer,
                    cap: other.local,
                    used: other.used,
                });
            }
            let current_count = metas.len();
            let victims = match learned_plan::choose(
                &candidates,
                Need {
                    local: local_need,
                    peer: peer_need,
                    cap: cap_need,
                },
            ) {
                Some(v) => v,
                None => {
                    this.imprint.as_mut().unwrap().admission.refuse(&dir);
                    learning_paused(this.imprint.as_ref().unwrap().admission.floor);
                    return;
                }
            };
            let keys: Vec<u64> = victims
                .iter()
                .map(|&victim| {
                    if (victim as usize) < current_count {
                        metas[victim as usize].0
                    } else {
                        others[victim as usize - current_count].id
                    }
                })
                .collect();
            for (victim, victim_key) in victims.iter().zip(keys.iter()) {
                if (*victim as usize) < current_count {
                    if this.unlearn_checked(*victim_key).is_err() {
                        this.imprint.as_mut().unwrap().admission.refuse(&dir);
                        return;
                    }
                } else {
                    let peer_removed = {
                        let Store { family, .. } = this;
                        family.peer_other_remove(*victim_key)
                    };
                    if matches!(peer_removed, Some(Err(_))) {
                        this.imprint.as_mut().unwrap().admission.refuse(&dir);
                        return;
                    }
                    if learned_dirs::remove_other(&root, &dir, *victim_key).is_err() {
                        this.imprint.as_mut().unwrap().admission.refuse(&dir);
                        return;
                    }
                }
            }
            if reclaim {
                match learned_dirs::total_others(&root, &dir) {
                    Ok(n) => this.imprint.as_mut().unwrap().others = n,
                    Err(_) => return,
                }
            }
            match this
                .imprint
                .as_mut()
                .unwrap()
                .admission
                .reserve(&dir, disk_bytes)
            {
                crate::learned_disk::Result_::Quiet => return,
                crate::learned_disk::Result_::Refused => {
                    learning_paused(this.imprint.as_ref().unwrap().admission.floor);
                    return;
                }
                crate::learned_disk::Result_::Ready => {}
            }
            let peer_reserved = {
                let Store { family, entries, .. } = this;
                match family.peer_reserve(&entries[index].saved, key, extra) {
                    None => Ok(()),
                    Some(r) => r,
                }
            };
            if peer_reserved.is_err() {
                let finished = {
                    let Store { family, .. } = this;
                    family.peer_finish(key, false)
                };
                if matches!(finished, Some(Err(_))) {
                    note(format_args!(
                        "finishing peer disk admission failed (WriteFailed)"
                    ));
                }
                this.imprint
                    .as_mut()
                    .unwrap()
                    .admission
                    .finish(&dir, disk_bytes, false);
                return;
            }
            let success =
                this.learn_write(entry, key, at, &tokens, starts, bytes, &dir, disk_bytes);
            let finished = {
                let Store { family, .. } = this;
                family.peer_finish(key, success)
            };
            if matches!(finished, Some(Err(_))) {
                note(format_args!(
                    "finishing peer disk admission failed (WriteFailed)"
                ));
            }
            this.imprint
                .as_mut()
                .unwrap()
                .admission
                .finish(&dir, disk_bytes, success);
        };
        run(self);
        if took {
            self.imprint.as_mut().unwrap().unlock();
        }
    }

    /// The write itself, under the reservation: the journal, the family's
    /// files, the index, the journal cleared. Upstream: `learn`'s second
    /// half (prompt_learn.zig:108-122).
    #[allow(clippy::too_many_arguments)]
    fn learn_write(
        &mut self,
        entry: u64,
        key: u64,
        at: u32,
        tokens: &[u32],
        starts: &[u32],
        bytes: u64,
        dir: &str,
        _disk_bytes: u64,
    ) -> bool {
        let Some(index) = self.entries.iter().position(|e| e.id == entry) else {
            return false;
        };
        if self.imprint.as_ref().unwrap().begin_write(key).is_err() {
            return false;
        }
        // The family's write, over the entry's saved state
        let written = {
            let family = &mut self.family;
            let saved = &self.entries[index].saved;
            family.write(saved, dir, key)
        };
        let Some(written) = written else {
            // The family keeps nothing on disk after all: the journal
            // clears and the reservation finishes
            let _ = self.finish_pending();
            return false;
        };
        if let Err(problem) = written {
            if self.finish_pending().is_err() {
                note(format_args!("learned cleanup remains pending"));
            }
            note(format_args!(
                "learning {} tokens failed ({}); retry delayed",
                at, problem
            ));
            return false;
        }
        if let Err(problem) = self
            .imprint
            .as_mut()
            .unwrap()
            .add(key, at, tokens, starts, bytes)
        {
            if self.finish_pending().is_err() {
                note(format_args!("learned cleanup remains pending"));
            }
            note(format_args!(
                "indexing {} learned tokens failed ({}); retry delayed",
                at, problem
            ));
            return false;
        }
        if self.imprint.as_ref().unwrap().clear_pending().is_err() {
            return false;
        }
        // Upstream guards this information line with `!is_test` (and its
        // standalone log level is warn), so the test sink keeps only warnings.
        if !cfg!(test) {
            tensorfold_core::prompt_cache_note::note(format_args!("learned {} tokens to disk", at));
        }
        true
    }

    /// A planned stop: a learned write left half made is settled now, not at
    /// the next learn. Upstream: `prompt_learn.zig:125  pub fn settle`.
    pub fn settle_imprint(&mut self) {
        let Some(im) = self.imprint.as_mut() else {
            return;
        };
        let took = match im.try_hold() {
            HoldState::Busy => return,
            HoldState::Took => true,
            HoldState::Held => false,
        };
        if self.finish_pending().is_err() {
            note(format_args!("learned cleanup remains pending"));
        }
        if took {
            self.imprint.as_mut().unwrap().unlock();
        }
    }

    /// Learned state `key` forgotten: its files (the family's), then its
    /// index record. Upstream: `unlearn` (prompt_learn.zig:127).
    pub fn unlearn(&mut self, key: u64) {
        let Some(im) = self.imprint.as_mut() else {
            return;
        };
        let took = match im.try_hold() {
            HoldState::Busy => return,
            HoldState::Took => true,
            HoldState::Held => false,
        };
        if let Err(problem) = self.unlearn_checked(key) {
            note(format_args!(
                "forgetting a learned state failed ({problem})"
            ));
        }
        if took {
            self.imprint.as_mut().unwrap().unlock();
        }
    }

    /// Upstream: `unlearnChecked` (prompt_learn.zig:130).
    fn unlearn_checked(&mut self, key: u64) -> Result<(), StoreError> {
        let dir = self
            .imprint
            .as_ref()
            .map(|im| im.dir.clone())
            .unwrap_or_default();
        match self.family.forget_checked(&dir, key) {
            Some(result) => result?,
            None => self.family.forget(&dir, key),
        }
        self.imprint
            .as_mut()
            .unwrap()
            .remove(key)
            .map_err(|_| StoreError::DeleteFailed)
    }

    /// The crash journal's cleanup: a pending write whose key the index
    /// never gained removes its half-written files. Upstream:
    /// `finishPending` (prompt_learn.zig:134).
    fn finish_pending(&mut self) -> Result<(), ()> {
        let im = self.imprint.as_ref().ok_or(())?;
        let dir = im.dir.clone();
        let key = im.pending_write().map_err(|_| ())?;
        let Some(key) = key else {
            return Ok(());
        };
        if !self.imprint.as_ref().unwrap().has(key) {
            match self.family.forget_checked(&dir, key) {
                Some(Ok(())) => {}
                // An unchecked cleanup refuses (prompt_learn.zig:139's
                // UncheckedLearnedCleanup)
                _ => return Err(()),
            }
        }
        self.imprint
            .as_mut()
            .unwrap()
            .clear_pending()
            .map_err(|_| ())
    }

    /// The other identities as plan candidates. Upstream:
    /// `otherCandidates` (prompt_learn.zig:142) — the peer's other rank
    /// walks beside the directories.
    fn other_candidates(&mut self) -> Result<Vec<Other>, ()> {
        let im = self.imprint.as_ref().ok_or(())?;
        let root = im.root.clone();
        let dir = im.dir.clone();
        let mut out = Vec::new();
        let mut cursor: Option<u64> = None;
        loop {
            let local = learned_dirs::next(&root, &dir, cursor).map_err(|_| ())?;
            let peer = match self.family.peer_other_next(cursor) {
                None => None,
                Some(Ok(p)) => p,
                Some(Err(_)) => return Err(()),
            };
            let id = match (local, peer) {
                (Some(l), Some(p)) => l.min(p),
                (Some(l), None) => l,
                (None, Some(p)) => p,
                (None, None) => break,
            };
            let own_bytes = learned_dirs::other_bytes(&root, &dir, id).map_err(|_| ())?;
            let peer_bytes = match self.family.peer_other_bytes(id) {
                None => 0,
                Some(Ok(n)) => n,
                Some(Err(_)) => return Err(()),
            };
            let peer_used = match self.family.peer_other_used(id) {
                None => 0,
                Some(Ok(n)) => n,
                Some(Err(_)) => return Err(()),
            };
            let used = learned_dirs::used(&root, id)
                .map_err(|_| ())?
                .max(peer_used);
            out.push(Other {
                id,
                local: own_bytes,
                peer: peer_bytes,
                used,
            });
            cursor = Some(id);
        }
        Ok(out)
    }
}


struct Other {
    id: u64,
    local: u64,
    peer: u64,
    used: u64,
}

/// Upstream: `learningPaused` (prompt_learn.zig:124).
fn learning_paused(floor: u64) {
    note(format_args!(
        "learning paused: free disk cannot preserve the {} MiB floor",
        floor >> 20
    ));
}

/// A line on the engine's log: unit tests hear it through the prompt-cache
/// note sink (as `prompt_cache.rs`), release builds log it with the
/// "prompt cache: " prefix. Upstream: `pc.note` (prompt_cache.zig:509 /
/// prompt_cache_note.zig:20).
pub(crate) fn note(args: std::fmt::Arguments<'_>) {
    #[cfg(test)]
    {
        tensorfold_core::prompt_cache_note::hear(args);
    }
    #[cfg(not(test))]
    {
        tensorfold_core::prompt_cache_note::note(args);
    }
}

#[cfg(test)]
mod tests {
    //! The learned-disk fault suite (learned_fault_test.zig), the
    //! single-rank cases: the null clock, the cap-planned sweep, the
    //! missing half's reclaim, the pending crash's recovery, the torn
    //! used stamps. The index-repair, peer reserve-ACK and paired rollback
    //! walks are in `learned_fault_walks.rs`; unlink/admission live in the
    //! disk module's own tests.

    use super::*;
    use crate::prompt_cache::Rules;
    use crate::prompt_cache_fake::Fake;
    use crate::prompt_imprint::Imprint;
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TICK: AtomicU64 = AtomicU64::new(100);
    thread_local! {
        static NULL_CLOCK: Cell<bool> = const { Cell::new(false) };
    }

    fn disk_clock() -> Option<u64> {
        (!NULL_CLOCK.with(Cell::get)).then(|| TICK.load(Ordering::Relaxed))
    }
    fn disk_free(_: &str) -> Option<u64> {
        Some(1 << 30)
    }

    fn scratch(suffix: &str) -> String {
        let path =
            std::env::temp_dir().join(format!("tf-learn-fault-{suffix}-{}", std::process::id()));
        path.to_str().unwrap().to_string()
    }

    fn rm_tree(root: &str) {
        // The tests' scratch trees: two levels, the identity files first
        let Ok(entries) = std::fs::read_dir(root) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if std::fs::remove_file(&path).is_ok() {
                continue;
            }
            if let Ok(inner) = std::fs::read_dir(&path) {
                for f in inner.flatten() {
                    let _ = std::fs::remove_file(f.path());
                }
            }
            let _ = std::fs::remove_dir(&path);
        }
        let _ = std::fs::remove_dir(root);
    }

    fn put(dir: &str, name: &str, count: usize) {
        let path = std::path::Path::new(dir).join(name);
        let f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .expect("the scratch file");
        f.set_len(count as u64).expect("the scratch size");
    }

    /// One store over the disk-slot fake (standing at the keep's mark,
    /// upstream's `.{ .at = 5 }`), its imprint under `root`.
    fn learned_store(
        root: &str,
        identity: u64,
        cap: u64,
        fake: &Fake,
        floor: u64,
        free: fn(&str) -> Option<u64>,
    ) -> Store<Fake> {
        fake.0.borrow_mut().at = 5;
        let mut im =
            Imprint::open_reclaiming(root, identity, cap, true).expect("the imprint opens");
        im.admission = crate::learned_disk::Admission::with_readers(free, disk_clock);
        im.admission.floor = floor;
        Store::new(
            fake.clone(),
            Rules {
                min_prompt: 0,
                min_gap: 1,
                lookahead: 1,
                ..Default::default()
            },
            1 << 20,
        )
        .with_imprint(im)
    }

    const PROMPT: [u32; 8] = [7, 7, 7, 7, 7, 7, 9, 10];

    /// Upstream's `clock` case (learned_fault_test.zig:36): a null clock
    /// cannot authorize eviction or either half of a write.
    #[test]
    fn a_null_clock_cannot_authorize_eviction_or_either_half_of_a_write() {
        let root = scratch("clock");
        let fake = Fake::default().learned();
        let mut s = learned_store(&root, 1, 440, &fake, 0, disk_free);
        {
            let im = s.imprint_mut().unwrap();
            im.add(crate::prompt_imprint::key_of(&[1, 2]), 1, &[1, 2], &[], 105)
                .unwrap();
        }
        NULL_CLOCK.with(|c| c.set(true));
        let _ = s.lookup(&PROMPT, 7, &[5], &[], &[]);
        assert!(s.keep(&PROMPT, 5, std::ptr::null_mut(), &[], &[]));
        NULL_CLOCK.with(|c| c.set(false));
        assert!(
            s.imprint()
                .unwrap()
                .has(crate::prompt_imprint::key_of(&[1, 2]))
        );
        assert_eq!(fake.0.borrow().disk_forgets, 0);
        assert_eq!(fake.0.borrow().writes, 0);
        rm_tree(&root);
    }

    /// Upstream's `others` case (learned_fault_test.zig:80): other-identity
    /// cap pressure is planned before a current-identity write.
    #[test]
    fn other_identity_cap_pressure_is_planned_before_a_current_identity_write() {
        let root = scratch("others");
        {
            let old = Imprint::open(&root, 1, 1 << 20).unwrap();
            put(&old.dir, "state.bin", 300);
        }
        let fake = Fake::default().learned();
        let mut s = learned_store(&root, 2, 440, &fake, 0, disk_free);
        assert_eq!(s.imprint().unwrap().others, 308);
        let _ = s.lookup(&PROMPT, 7, &[5], &[], &[]);
        assert!(s.keep(&PROMPT, 5, std::ptr::null_mut(), &[], &[]));
        assert_eq!(
            learned_dirs::other_bytes(&root, &s.imprint().unwrap().dir, 1).unwrap(),
            0,
            "the other identity swept"
        );
        assert_eq!(fake.0.borrow().writes, 1);
        assert!(
            s.imprint()
                .unwrap()
                .has(crate::prompt_imprint::key_of(&PROMPT[..6]))
        );
        rm_tree(&root);
    }

    /// Upstream's `missing` case (learned_fault_test.zig:133): a missing
    /// indexed half cannot promise physical reclaim or destroy a valid
    /// victim.
    #[test]
    fn a_missing_indexed_half_cannot_promise_physical_reclaim() {
        static AVAILABLE: AtomicU64 = AtomicU64::new(0);
        fn space_free(_: &str) -> Option<u64> {
            Some(AVAILABLE.load(Ordering::Relaxed))
        }
        let root = scratch("missing");
        let fake = Fake::default().learned();
        let mut s = learned_store(&root, 1, 1 << 20, &fake, 100, space_free);
        {
            let im = s.imprint_mut().unwrap();
            let k1 = crate::prompt_imprint::key_of(&[1, 2]);
            let k2 = crate::prompt_imprint::key_of(&[3, 4]);
            im.add(k1, 1, &[1, 2], &[], 100).unwrap();
            im.add(k2, 1, &[3, 4], &[], 100).unwrap();
            put(&im.dir, &format!("{k2:016x}.bin"), 100);
        }
        let scratch_bytes = s.imprint().unwrap().index_scratch_bytes().unwrap();
        AVAILABLE.store(
            100 + 105 + 256 + 24 + scratch_bytes - 150,
            Ordering::Relaxed,
        );
        let _ = s.lookup(&PROMPT, 7, &[5], &[], &[]);
        assert!(s.keep(&PROMPT, 5, std::ptr::null_mut(), &[], &[]));
        let im = s.imprint().unwrap();
        let k1 = crate::prompt_imprint::key_of(&[1, 2]);
        let k2 = crate::prompt_imprint::key_of(&[3, 4]);
        assert!(im.has(k1) && im.has(k2));
        assert_eq!(fake.0.borrow().disk_forgets, 0);
        assert_eq!(fake.0.borrow().writes, 0);
        assert_eq!(
            crate::prompt_cache::single_reclaim(&im.dir, k2).unwrap(),
            100
        );
        rm_tree(&root);
    }

    /// Upstream's `pending` case (learned_fault_test.zig:185): a failed
    /// rollback deletion survives a restart and recovers before cap
    /// admission. (Upstream drives the failure through the peer write;
    /// the port's single-rank equivalent is the family's own failed write
    /// with a failed checked deletion.)
    #[test]
    fn a_failed_rollback_deletion_survives_restart_and_recovers() {
        let root = scratch("pending");
        let key = crate::prompt_imprint::key_of(&PROMPT[..6]);
        for round in 0..2 {
            let fail = round == 0;
            let fake = Fake::default().learned();
            fake.0.borrow_mut().fail_write = fail;
            fake.0.borrow_mut().fail_delete = fail;
            let mut s = learned_store(&root, 1, 400, &fake, 0, disk_free);
            let _ = s.lookup(&PROMPT, 7, &[5], &[], &[]);
            assert!(s.keep(&PROMPT, 5, std::ptr::null_mut(), &[], &[]));
            assert_eq!(fake.0.borrow().writes, 1);
            let im = s.imprint().unwrap();
            if round == 0 {
                // The write failed, the cleanup failed too: the journal
                // stands, the index never gained the key
                assert_eq!(im.pending_write().unwrap(), Some(key));
                assert!(!im.has(key));
            } else {
                // The restart recovered: the journal cleared before the
                // cap admission, the write went through
                assert_eq!(im.pending_write().unwrap(), None);
                assert!(im.has(key));
            }
            assert_eq!(im.admission.reserved, 0);
        }
        rm_tree(&root);
    }

    /// Upstream's `used` case (learned_fault_test.zig:213): the store
    /// learns after old zero-byte and torn used stamps under cap
    /// pressure — a torn recency hint reads oldest, never invalid.
    #[test]
    fn the_store_learns_after_old_zero_byte_and_torn_used_stamps() {
        for length in 0..8 {
            let root = scratch(&format!("used-{length}"));
            {
                let old = Imprint::open(&root, 1, 1 << 20).unwrap();
                put(&old.dir, "state.bin", 300);
                put(&old.dir, "used", length);
            }
            let fake = Fake::default().learned();
            let mut s = learned_store(&root, 2, 440, &fake, 0, disk_free);
            let _ = s.lookup(&PROMPT, 7, &[5], &[], &[]);
            assert!(s.keep(&PROMPT, 5, std::ptr::null_mut(), &[], &[]));
            assert_eq!(fake.0.borrow().writes, 1, "length {length}");
            assert!(
                s.imprint()
                    .unwrap()
                    .has(crate::prompt_imprint::key_of(&PROMPT[..6])),
                "length {length}"
            );
            assert_eq!(
                learned_dirs::other_bytes(&root, &s.imprint().unwrap().dir, 1).unwrap(),
                0,
                "length {length}"
            );
            rm_tree(&root);
        }
    }

    /// Mirrors `zig/src/learned_warning_test.zig:57` (95-line standalone
    /// `main`): a floor-short learn warns once and arms the admission
    /// backoff; the next keep stays quiet under the same space; a grown
    /// disk recovers with one learned state and no failures; and a
    /// reserve refusal on the fourth free-space read warns too (the
    /// cumulative second warning) without writing, forgetting or
    /// reserving anything.
    ///
    /// Labelled adaptations: upstream captures `std.log.warn` from its
    /// standalone `logFn` (which sees the "prompt cache: " prefix); the
    /// port's unit test hears the unprefixed line through
    /// `prompt_cache_note`'s thread-local sink, and core's release
    /// `note` adds that prefix. The root is a unique pre-cleaned temp
    /// directory; module atomics stand in for upstream's `Disk` statics.
    #[test]
    fn learning_paused_warnings_back_off_and_recover_after_a_reserve_refusal() {
        use crate::learned_disk::Admission;
        use crate::prompt_imprint::Imprint;
        use std::cell::RefCell;
        use std::rc::Rc;
        use std::sync::atomic::AtomicUsize;
        use tensorfold_core::prompt_cache_note::{Heard, SINK};

        static SPACE: AtomicU64 = AtomicU64::new(1 << 20);
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        static DROP_AT: AtomicUsize = AtomicUsize::new(0);

        fn disk_free(_: &str) -> Option<u64> {
            let calls = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
            let drop_at = DROP_AT.load(Ordering::Relaxed);
            if drop_at != 0 && calls == drop_at {
                Some(0)
            } else {
                Some(SPACE.load(Ordering::Relaxed))
            }
        }
        fn disk_clock() -> Option<u64> {
            Some(100)
        }
        fn attempt(s: &mut Store<Fake>, f: &Fake, first: u32) {
            let prompt = [first, 7, 7, 7, 7, 7, 9, 10];
            f.0.borrow_mut().at = 5;
            let _ = s.lookup(&prompt, 7, &[5], &[], &[]);
            assert!(
                s.keep(&prompt, 5, std::ptr::null_mut(), &[], &[]),
                "KeepFailed"
            );
        }
        fn expected_warnings(heard: &Rc<RefCell<Heard>>, n: usize) {
            let text = heard.borrow().text().to_string();
            let lines: Vec<&str> = text.lines().collect();
            assert_eq!(
                lines.len(),
                n,
                "learning-paused warning count: expected {n}, found {}: {text:?}",
                lines.len()
            );
            let expected = "learning paused: free disk cannot preserve the 100 MiB floor";
            for line in lines {
                assert_eq!(line, expected, "WarningText");
            }
        }

        struct SinkGuard;
        impl Drop for SinkGuard {
            fn drop(&mut self) {
                SINK.with(|s| *s.borrow_mut() = None);
            }
        }

        let root = scratch("warning");
        let _ = std::fs::remove_dir_all(&root);
        let heard = Rc::new(RefCell::new(Heard::default()));
        SINK.with(|s| *s.borrow_mut() = Some(heard.clone()));
        let _sink = SinkGuard;
        let rules = Rules {
            lookahead: 1,
            min_prompt: 0,
            min_gap: 1,
            ..Rules::default()
        };
        SPACE.store(1 << 20, Ordering::Relaxed);
        DROP_AT.store(0, Ordering::Relaxed);
        CALLS.store(0, Ordering::Relaxed);
        {
            let mut im = Imprint::open(&root, 1, 1 << 20).expect("the imprint opens");
            im.admission = Admission::with_readers(disk_free, disk_clock);
            im.admission.floor = 100 << 20;
            let fake = Fake::default().learned();
            let mut s = Store::new(fake.clone(), rules, 1 << 20).with_imprint(im);
            attempt(&mut s, &fake, 7);
            expected_warnings(&heard, 1);
            assert_eq!(fake.0.borrow().writes, 0, "RefusalChangedState");
            assert_eq!(fake.0.borrow().disk_forgets, 0, "RefusalChangedState");
            assert_eq!(
                s.imprint().unwrap().admission.failures_count(),
                1,
                "RefusalChangedState"
            );
            attempt(&mut s, &fake, 8);
            expected_warnings(&heard, 1);
            assert_eq!(fake.0.borrow().writes, 0, "BackoffChangedState");
            assert_eq!(fake.0.borrow().disk_forgets, 0, "BackoffChangedState");
            assert_eq!(
                s.imprint().unwrap().admission.failures_count(),
                1,
                "BackoffChangedState"
            );
            SPACE.store(1 << 30, Ordering::Relaxed);
            attempt(&mut s, &fake, 9);
            expected_warnings(&heard, 1);
            assert_eq!(fake.0.borrow().writes, 1, "LearningDidNotRecover");
            assert_eq!(s.imprint().unwrap().metas.len(), 1, "LearningDidNotRecover");
            assert_eq!(
                s.imprint().unwrap().admission.failures_count(),
                0,
                "LearningDidNotRecover"
            );
            assert_eq!(
                s.imprint().unwrap().admission.reserved,
                0,
                "LearningDidNotRecover"
            );
        }
        {
            CALLS.store(0, Ordering::Relaxed);
            DROP_AT.store(4, Ordering::Relaxed);
            let mut im = Imprint::open(&root, 2, 1 << 20).expect("the imprint opens");
            im.admission = Admission::with_readers(disk_free, disk_clock);
            im.admission.floor = 100 << 20;
            let fake = Fake::default().learned();
            let mut s = Store::new(fake.clone(), rules, 1 << 20).with_imprint(im);
            attempt(&mut s, &fake, 10);
            expected_warnings(&heard, 2);
            assert_eq!(fake.0.borrow().writes, 0, "ReserveRefusalChangedState");
            assert_eq!(
                fake.0.borrow().disk_forgets,
                0,
                "ReserveRefusalChangedState"
            );
            assert_eq!(
                s.imprint().unwrap().metas.len(),
                0,
                "ReserveRefusalChangedState"
            );
            assert_eq!(
                s.imprint().unwrap().admission.reserved,
                0,
                "ReserveRefusalChangedState"
            );
        }
        rm_tree(&root);
    }
}
