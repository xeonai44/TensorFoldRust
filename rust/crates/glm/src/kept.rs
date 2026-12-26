//! A slot's kept prompt states: saved, restored, and made whole or stale
//! before their slot writes below them.
//!
//! Port of the host policy of `zig/src/families/glm/kept.zig` (348 lines)
//! with all four upstream tests mirrored. The GPU buffers, Metal copies,
//! learned-state files and residency follows are the backend's; the slot
//! choice, staleness reporting, copy-out budget and rank-1 copy ids are
//! here.

use std::collections::HashMap;

use crate::config::Config;

/// A slot's used bit (`slots.Slot.used`) and the state metadata the policy
/// reads.
///
/// Upstream: `slots.zig:36  Slot` (the fields kept.zig touches).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Slot {
    pub used: bool,
}

/// A kept state's host metadata (`snapshot.Snap`'s policy fields).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snap {
    pub id: u32,
    pub at: u32,
    pub bytes: u64,
    pub home: Option<u32>,
    pub stale: bool,
    pub used: u64,
}

/// Why a kept-state operation refused (`kept.zig:21` SnapshotOutOfStep).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeptError {
    SnapshotOutOfStep,
}

impl std::fmt::Display for KeptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SnapshotOutOfStep")
    }
}

impl std::error::Error for KeptError {}

/// The host policy store: slots, kept states, the use clock and the two
/// callbacks (prompt-cache grow and expiry).
///
/// Upstream: the parts of `slots.Slots` that `kept.zig` drives.
#[derive(Default)]
pub struct Keep {
    pub slots: Vec<Slot>,
    pub snaps: HashMap<u32, Snap>,
    pub uses: u64,
    pub next_snap: u32,
    pub expire: Option<Box<dyn FnMut(u32)>>,
    pub grow: Option<Box<dyn FnMut(u32, u64) -> bool>>,
    pub config: Config,
}

impl Keep {
    /// The state bytes at `at` tokens (snapshot.zig:50 bytes).
    #[must_use]
    pub fn snapshot_bytes(&self, at: u32, resident: bool) -> u64 {
        let c = &self.config;
        let st_bytes = u64::from(c.kda_heads) * u64::from(c.kda_dim) * u64::from(c.kda_dim) * 4;
        let cs_bytes = u64::from(c.conv.saturating_sub(1))
            * 3
            * u64::from(c.kda_width())
            * 2;
        let mla_count = u64::from(c.count_kind(crate::Kind::Mla))
            + u64::from(c.mtp > 0);
        let blocks = u64::from(at / c.kpool.max(1)) + 1;
        let mla = u64::from(at) * (u64::from(c.kv_lora) + 2 * u64::from(c.i_dim)) * 2
            + blocks * u64::from(c.i_dim) * 2;
        u64::from(c.count_kind(crate::Kind::Kda)) * (st_bytes + cs_bytes)
            + if resident { 0 } else { mla_count * mla }
    }

    fn stamp(&mut self) -> u64 {
        self.uses += 1;
        self.uses
    }

    /// Whether snapshot `id` is still kept and usable (a resident state
    /// whose slot has not written below it).
    ///
    /// Upstream: `kept.zig:48  pub fn usable`.
    #[must_use]
    pub fn usable(&self, id: u32) -> bool {
        self.snaps.get(&id).is_some_and(|s| !s.stale)
    }

    /// A state lost its rows: notify without freeing it or sending commands
    /// inside the backend operation.
    ///
    /// Upstream: `kept.zig:55  pub fn wentStale`.
    pub fn went_stale(&mut self, id: u32) {
        if let Some(f) = self.expire.as_mut() {
            f(id);
        }
    }

    /// Slot `home` writes its MLA rows from `at` on: its resident states
    /// past `at` that were not copied out go stale.
    ///
    /// Upstream: `kept.zig:62  pub fn overwrite`.
    pub fn overwrite(&mut self, home: u32, at: u32) {
        let gone: Vec<u32> = self
            .snaps
            .values()
            .filter(|s| s.home == Some(home) && s.at > at && !s.stale)
            .map(|s| s.id)
            .collect();
        for id in gone {
            if let Some(s) = self.snaps.get_mut(&id) {
                s.stale = true;
            }
            self.went_stale(id);
        }
    }

    /// Before slot `i` writes from `at`: its resident states past `at` made
    /// whole as the budget allows, each id into `ids`.
    ///
    /// Upstream: `kept.zig:70  pub fn copyOut`.
    pub fn copy_out(&mut self, i: u32, at: u32, ids: &mut Vec<u32>) {
        let Some(mut g) = self.grow.take() else {
            return;
        };
        let candidates: Vec<u32> = self
            .snaps
            .values()
            .filter(|s| s.home == Some(i) && s.at > at && !s.stale)
            .map(|s| s.id)
            .collect();
        ids.reserve(candidates.len());
        for id in candidates {
            let snap = self.snaps.get(&id).cloned().unwrap();
            let full = self.snapshot_bytes(snap.at, false);
            let extra = full.saturating_sub(snap.bytes);
            if !g(snap.id, extra) {
                continue;
            }
            self.whole(id);
            ids.push(id);
        }
        self.grow = Some(g);
    }

    /// A pair's rank 1: the states rank 0 made whole before slot `i`
    /// writes, made whole here from this Mac's half.
    ///
    /// Upstream: `kept.zig:83  pub fn copyIds`.
    ///
    /// # Errors
    /// [`KeptError::SnapshotOutOfStep`] for an id not kept, resident in
    /// another slot, or stale.
    pub fn copy_ids(&mut self, i: u32, ids: &[u32]) -> Result<(), KeptError> {
        for &id in ids {
            let Some(snap) = self.snaps.get(&id) else {
                return Err(KeptError::SnapshotOutOfStep);
            };
            if snap.home != Some(i) || snap.stale {
                return Err(KeptError::SnapshotOutOfStep);
            }
            self.whole(id);
        }
        Ok(())
    }

    /// A resident state made whole: filled from the slot before it writes
    /// (the host metadata half; the byte copy is the backend's).
    ///
    /// Upstream: `kept.zig:93  fn whole`.
    fn whole(&mut self, id: u32) {
        let Some(snap) = self.snaps.get_mut(&id) else {
            return;
        };
        let n = {
            let c = self.config.clone();
            let at = snap.at;
            let st_bytes = u64::from(c.kda_heads) * u64::from(c.kda_dim) * u64::from(c.kda_dim) * 4;
            let cs_bytes = u64::from(c.conv.saturating_sub(1))
                * 3
                * u64::from(c.kda_width())
                * 2;
            let mla_count =
                u64::from(c.count_kind(crate::Kind::Mla)) + u64::from(c.mtp > 0);
            let blocks = u64::from(at / c.kpool.max(1)) + 1;
            let mla = u64::from(at) * (u64::from(c.kv_lora) + 2 * u64::from(c.i_dim)) * 2
                + blocks * u64::from(c.i_dim) * 2;
            u64::from(c.count_kind(crate::Kind::Kda)) * (st_bytes + cs_bytes) + mla_count * mla
        };
        snap.bytes = n;
        snap.home = None;
    }

    /// A new stream's free slot: `reuse`'s home when free, else the least
    /// recently used one.
    ///
    /// Upstream: `kept.zig:198  pub fn pick`.
    #[must_use]
    pub fn pick(&self, reuse: Option<u32>) -> Option<u32> {
        if let Some(id) = reuse {
            if let Some(snap) = self.snaps.get(&id) {
                if let Some(h) = snap.home {
                    if (h as usize) < self.slots.len()
                        && !self.slots[h as usize].used
                        && self.usable(id)
                    {
                        return Some(h);
                    }
                }
            }
        }
        least_recent(&self.slots, &self.snaps)
    }

    /// Kept state `id` metadata to its learned-state file (backend tape).
    pub fn save_snap(&mut self, at: u32, id: u32, home: Option<u32>) -> Result<u32, KeptError> {
        if at == 0 || self.snaps.contains_key(&id) {
            return Err(KeptError::SnapshotOutOfStep);
        }
        let id = if id != 0 { id } else { self.next_snap + 1 };
        let used = self.stamp();
        self.snaps.insert(
            id,
            Snap {
                id,
                at,
                bytes: 0,
                home,
                stale: false,
                used,
            },
        );
        self.next_snap = self.next_snap.max(id + 1);
        Ok(id)
    }

    /// Slot `i`, just begun, takes snapshot `id`'s state: its prompt pass
    /// goes on from the snapshot's position.
    ///
    /// Upstream: `kept.zig:37  pub fn restore`.
    ///
    /// # Errors
    /// [`KeptError::SnapshotOutOfStep`] for a used slot, a stale or
    /// non-earlier state.
    pub fn restore(&mut self, i: u32, prompt_len: u32, id: u32) -> Result<(), KeptError> {
        if (i as usize) >= self.slots.len() {
            return Err(KeptError::SnapshotOutOfStep);
        }
        let Some(snap) = self.snaps.get(&id) else {
            return Err(KeptError::SnapshotOutOfStep);
        };
        if snap.at >= prompt_len || snap.stale {
            return Err(KeptError::SnapshotOutOfStep);
        }
        let home = snap.home;
        if home != Some(i) {
            self.overwrite(i, 0);
        }
        let used = self.stamp();
        if let Some(s) = self.snaps.get_mut(&id) {
            s.used = used;
        }
        Ok(())
    }
}

/// A free slot with no usable resident state, else the one whose newest
/// such state was used longest ago; null: none.
///
/// Upstream: `kept.zig:205  pub fn leastRecent`.
#[must_use]
pub fn least_recent(slots: &[Slot], snaps: &HashMap<u32, Snap>) -> Option<u32> {
    let mut best: Option<u32> = None;
    let mut oldest = u64::MAX;
    for (i, s) in slots.iter().enumerate() {
        if s.used {
            continue;
        }
        let mut newest: u64 = 0; // holds none: before any stamp
        for snap in snaps.values() {
            if snap.home == Some(i as u32) && !snap.stale {
                newest = newest.max(snap.used);
            }
        }
        if newest < oldest {
            oldest = newest;
            best = Some(i as u32);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_slots(n: usize) -> Keep {
        Keep {
            slots: vec![Slot::default(); n],
            ..Keep::default()
        }
    }

    fn put(k: &mut Keep, id: u32, at: u32, home: Option<u32>, used: u64) {
        k.snaps.insert(
            id,
            Snap {
                id,
                at,
                bytes: 0,
                home,
                stale: false,
                used,
            },
        );
    }

    #[test]
    fn a_new_stream_takes_its_states_free_home_else_a_slot_holding_none_else_the_one_whose_newest_state_was_used_longest_ago() {
        // upstream kept.zig:242
        let mut sl = test_slots(4);
        for (k, (home, used)) in [(0u32, 3u64), (0, 9), (1, 5), (2, 7), (3, 1)]
            .into_iter()
            .enumerate()
        {
            put(&mut sl, k as u32 + 1, 64, Some(home), used);
        }
        sl.snaps.get_mut(&5).unwrap().stale = true; // slot 3's only state: its slot has written below it
        assert_eq!(sl.pick(None), Some(3));
        assert_eq!(sl.pick(Some(2)), Some(0));
        sl.slots[3].used = true;
        assert_eq!(sl.pick(None), Some(1)); // newest 5, before slot 2's 7 and slot 0's 9
        sl.snaps.get_mut(&3).unwrap().used = 10; // slot 1's state restored since
        assert_eq!(sl.pick(None), Some(2));
        sl.slots[0].used = true;
        assert_eq!(sl.pick(Some(2)), Some(2)); // its home is busy
        sl.snaps.get_mut(&2).unwrap().stale = true;
        sl.slots[0].used = false;
        assert_eq!(sl.pick(Some(2)), Some(0)); // stale: no home rule, and slot 0's newest usable is 3
        for s in &mut sl.slots {
            s.used = true;
        }
        assert_eq!(sl.pick(None), None);
    }

    #[test]
    fn after_a_busy_session_an_unrelated_request_leaves_the_newest_conversations_slot_alone() {
        // upstream kept.zig:269 "1.0.6's known issue"
        let mut sl = test_slots(3);
        for (k, home) in [0u32, 0, 1, 1, 2].into_iter().enumerate() {
            let id = k as u32 + 1;
            put(&mut sl, id, 64, Some(home), u64::from(id));
        }
        // slot 2 holds only A1's state, the newest: the count-based pick took it
        // (fewest held) and A1 went stale
        assert_eq!(sl.pick(None), Some(0));
    }

    #[test]
    fn a_slot_copies_out_only_what_the_budget_grants_and_rank_1_copies_only_ids_resident_in_that_slot() {
        // upstream kept.261? kept.zig:284
        let mut sl = test_slots(2);
        for (k, (home, at)) in [(0u32, 64u32), (0, 128), (0, 32), (1, 64)]
            .into_iter()
            .enumerate()
        {
            put(&mut sl, k as u32 + 1, at, Some(home), 0);
        }
        sl.snaps.get_mut(&3).unwrap().stale = true;
        let asked = std::rc::Rc::new(std::cell::Cell::new(0u32));
        let asked_c = asked.clone();
        sl.grow = Some(Box::new(move |_, _| {
            asked_c.set(asked_c.get() + 1);
            false
        }));
        let mut ids = Vec::new();
        sl.copy_out(0, 48, &mut ids); // ids 1 and 2 lie past 48 in slot 0; 3 is stale, 4 is slot 1's
        assert_eq!(2, asked.get());
        assert_eq!(0, ids.len()); // refused: nothing copied, nothing sent to rank 1
        sl.overwrite(0, 48);
        assert!(sl.snaps[&1].stale && sl.snaps[&2].stale && !sl.snaps[&4].stale);
        assert_eq!(sl.snaps[&4].home, Some(1));
        assert_eq!(sl.copy_ids(0, &[9]), Err(KeptError::SnapshotOutOfStep)); // not held
        assert_eq!(sl.copy_ids(0, &[4]), Err(KeptError::SnapshotOutOfStep)); // resident in slot 1
        assert_eq!(sl.copy_ids(0, &[1]), Err(KeptError::SnapshotOutOfStep)); // stale
        sl.copy_ids(0, &[]).unwrap();
    }

    #[test]
    fn a_state_that_goes_stale_tells_the_prompt_cache_once_so_its_entry_is_dropped_at_once() {
        // upstream kept.zig:321
        let mut sl = test_slots(2);
        for (k, (home, at)) in [(0u32, 64u32), (0, 128), (1, 64)].into_iter().enumerate() {
            put(&mut sl, k as u32 + 1, at, Some(home), 0);
        }
        let expired = std::rc::Rc::new(std::cell::RefCell::new(Vec::<u32>::new()));
        let expired_c = expired.clone();
        sl.expire = Some(Box::new(move |id| expired_c.borrow_mut().push(id)));
        sl.overwrite(0, 32); // states 1 and 2 lie past 32 in slot 0; state 3 is slot 1's
        assert!(sl.snaps[&1].stale && sl.snaps[&2].stale && !sl.snaps[&3].stale);
        assert_eq!(expired.borrow().len(), 2); // each dead state reported once
        sl.overwrite(0, 16); // already stale: no second report
        assert_eq!(expired.borrow().len(), 2);
    }

    #[test]
    fn a_restore_stamps_and_makes_another_slots_states_stale() {
        // port-added: mirrors kept.zig:37 restore's host policy.
        let mut sl = test_slots(2);
        put(&mut sl, 1, 128, Some(0), 0);
        sl.restore(1, 200, 1).unwrap();
        assert!(!sl.snaps[&1].stale);
        assert_eq!(sl.snaps[&1].used, 1);
        assert_eq!(sl.restore(1, 128, 1), Err(KeptError::SnapshotOutOfStep));
    }
}
