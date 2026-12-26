//! GLM expiry host policy: snapshot ownership, held-prefix placement,
//! relocation-before-borrowed-eviction, deferred destruction while a backend
//! operation is critical, and the prompt-cache/resumed counters.
//!
//! Port of the host-testable logic exercised by `zig/src/families/glm/expiry_test.zig`
//! (277 lines) over `pool.zig`'s `placeWith`/`reserveWith`/`overwrite` and
//! `kept.zig`'s stale reporting. Metal buffer copies and the peer-control
//! transport are seams here: `pool_move::prefix` performs the real byte moves
//! on host buffers, and deferred drops are queued until `collect_expired`.

use std::collections::HashMap;

use crate::pool_move::{self, Block, Geometry};

/// A stream's span of the pool, in blocks of 256 tokens.
///
/// Upstream: `pool.zig:10  pub const Region`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub start: u32,
    pub blocks: u32,
}

/// A pool slot: whether a stream owns it and its region.
///
/// Upstream: `slots.zig:36` slot's `used`/`region` fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Slot {
    pub used: bool,
    pub region: Option<Region>,
}

/// The shared pool's geometry (`pool.Pool`'s blocks and kpool).
///
/// Upstream: `pool.zig:14  pub const Pool`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pool {
    pub blocks: u32,
    pub kpool: u32,
}

/// One pool block's tokens.
///
/// Upstream: `pool.zig:18  pub const block`.
pub const POOL_BLOCK: u32 = 256;

impl Pool {
    /// The tokens a region of `n` blocks holds: its last pooling block keeps
    /// the cache's extra pooled entry.
    ///
    /// Upstream: `pool.zig:21  pub fn tokens`.
    #[must_use]
    pub fn tokens(&self, n: u32) -> u32 {
        n * POOL_BLOCK - self.kpool
    }

    /// The blocks `tokens` take.
    ///
    /// Upstream: `pool.zig:26  fn need`.
    #[must_use]
    pub fn need(&self, tokens: u32) -> u32 {
        (tokens + self.kpool).div_ceil(POOL_BLOCK)
    }

    /// The most tokens one stream's caches hold (`pool.capacity`).
    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.tokens(self.blocks)
    }
}

/// A kept prompt state's pool metadata.
///
/// Upstream: `snapshot.zig:11  pub const Snap` (the host policy fields).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub id: u32,
    pub at: u32,
    pub held: Option<[u32; 2]>,
    pub stale: bool,
    pub home: Option<u32>,
    pub bytes: u64,
}

/// The prompt cache's hit/failure/eviction counters.
///
/// Upstream: `prompt_cache.Store.counts`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub hits: u64,
    pub evicted: u64,
    pub failed: u64,
}

/// Why a snapshot relocation refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveError {
    PoolMoveNotDrained,
}

impl std::fmt::Display for MoveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PoolMoveNotDrained")
    }
}

impl std::error::Error for MoveError {}

/// Why a reservation refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReserveError {
    SlotOutOfStep,
    ContextFull,
    PoolFull,
    PoolMoveNotDrained,
}

impl std::fmt::Display for ReserveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ReserveError::SlotOutOfStep => "SlotOutOfStep",
            ReserveError::ContextFull => "ContextFull",
            ReserveError::PoolFull => "PoolFull",
            ReserveError::PoolMoveNotDrained => "PoolMoveNotDrained",
        })
    }
}

impl std::error::Error for ReserveError {}

/// What a critical operation deferred so destruction never happens inside a
/// backend call (`early_drop` catches a violation).
#[derive(Clone, Copy, Debug)]
struct DeferredDrop {
    at: u32,
    evicted: bool,
}

/// The host prompt-cache and kept-state store.
///
/// Upstream: the parts of `slots.Slots.snaps`, `kept.zig` and
/// `core/prompt_cache.zig`'s `Store` the expiry policy drives.
#[derive(Clone, Debug, Default)]
pub struct Store {
    pub snapshots: HashMap<u32, Snapshot>,
    next_id: u32,
    pub held: u64,
    pub counts: Counts,
    pub drops: usize,
    pub early_drop: bool,
    pub critical: bool,
    pending: Vec<DeferredDrop>,
}

impl Store {
    /// Keep a state at `at` (its pass stands there), `home`: resident slot.
    ///
    /// Upstream: `kept.zig:17  pub fn save` (metadata half).
    pub fn keep(&mut self, at: u32, home: Option<u32>, held: Option<[u32; 2]>) -> u32 {
        self.next_id += 1;
        let id = self.next_id;
        self.snapshots.insert(
            id,
            Snapshot {
                id,
                at,
                held,
                stale: false,
                home,
                bytes: 1,
            },
        );
        self.held += u64::from(at);
        id
    }

    /// An ID's snapshot if it is still kept and usable.
    #[must_use]
    pub fn find(&self, id: u32) -> Option<&Snapshot> {
        self.snapshots.get(&id)
    }

    /// Whether `snap` is still kept and usable (a resident state whose slot
    /// has not written below it).
    ///
    /// Upstream: `kept.zig:48  pub fn usable`.
    #[must_use]
    pub fn usable(&self, id: u32) -> bool {
        self.snapshots.get(&id).is_some_and(|s| !s.stale)
    }

    fn finish_drop(&mut self, at: u32, evicted: bool) {
        if self.critical {
            self.early_drop = true;
        }
        self.drops += 1;
        self.held = self.held.saturating_sub(u64::from(at));
        if evicted {
            self.counts.evicted += 1;
        } else {
            self.counts.failed += 1;
        }
    }

    /// A state went stale/evicted: remove it from lookups at once, but defer
    /// its destruction while a backend operation is critical.
    ///
    /// Upstream: `kept.zig:55  pub fn wentStale` + `prompt_cache.Store.expired`.
    pub fn expire_evicted(&mut self, id: u32) {
        let Some(snap) = self.snapshots.remove(&id) else {
            return;
        };
        of_expire(self, snap.at, true);
    }

    /// A restore failed: drop it, counting a failure rather than an eviction.
    pub fn expire_failed(&mut self, id: u32) {
        let Some(snap) = self.snapshots.remove(&id) else {
            return;
        };
        of_expire(self, snap.at, false);
    }

    /// Report a restore result (`ok`: hit, else failed).
    ///
    /// Upstream: `prompt_cache.zig  Store.resumed`.
    pub fn resumed(&mut self, id: u32, ok: bool) {
        if ok {
            self.counts.hits += 1;
        } else {
            self.expire_failed(id);
        }
    }

    /// Drop every state deferred while critical.
    ///
    /// Upstream: `prompt_cache.zig  Store.collectExpired`.
    pub fn collect_expired(&mut self) {
        let pending = std::mem::take(&mut self.pending);
        for d in pending {
            self.finish_drop(d.at, d.evicted);
        }
    }

    fn find_except(&self, slots: &[Slot], pool: &Pool, n: u32, held: bool, own: Option<u32>) -> Option<u32> {
        let mut at: u32 = 0;
        while at + n <= pool.blocks {
            let mut next: Option<u32> = None;
            for s in slots {
                if let Some(r) = s.region {
                    if r.start < at + n && at < r.start + r.blocks {
                        next = Some(next.map_or(r.start + r.blocks, |e| e.max(r.start + r.blocks)));
                    }
                }
            }
            if held {
                for snap in self.snapshots.values() {
                    if Some(snap.id) == own {
                        continue;
                    }
                    if let Some(h) = snap.held {
                        if h[0] < at + n && at < h[0] + h[1] {
                            next = Some(next.map_or(h[0] + h[1], |e| e.max(h[0] + h[1])));
                        }
                    }
                }
            }
            match next {
                Some(end) => at = end,
                None => return Some(at),
            }
        }
        None
    }

    fn clear_at(&self, slots: &[Slot], pool: &Pool, at: u32, n: u32, own: Option<u32>) -> bool {
        if at + n > pool.blocks {
            return false;
        }
        for s in slots {
            if let Some(r) = s.region {
                if r.start < at + n && at < r.start + r.blocks {
                    return false;
                }
            }
        }
        for snap in self.snapshots.values() {
            if Some(snap.id) == own {
                continue;
            }
            if let Some(h) = snap.held {
                if h[0] < at + n && at < h[0] + h[1] {
                    return false;
                }
            }
        }
        true
    }

    fn oldest(
        &self,
        spare: Option<u32>,
        allow_spare: bool,
        allow_borrowed: bool,
        borrowed: &mut impl FnMut(u32) -> bool,
    ) -> Option<u32> {
        let mut best: Option<&Snapshot> = None;
        for snap in self.snapshots.values() {
            if snap.held.is_none() {
                continue;
            }
            if !allow_spare && Some(snap.id) == spare {
                continue;
            }
            if !allow_borrowed && borrowed(snap.id) {
                continue;
            }
            let take = match best {
                None => true,
                Some(b) => first_snap(snap, b, spare),
            };
            if take {
                best = Some(snap);
            }
        }
        best.map(|s| s.id)
    }

    fn evict_held(
        &mut self,
        slots: &[Slot],
        pool: &Pool,
        spare: Option<u32>,
        allow_spare: bool,
        allow_borrowed: bool,
        borrowed: &mut impl FnMut(u32) -> bool,
    ) -> bool {
        let _ = (slots, pool);
        let Some(id) = self.oldest(spare, allow_spare, allow_borrowed, borrowed) else {
            return false;
        };
        self.expire_evicted(id);
        true
    }

    /// Where `n` blocks go: on `from`'s held prefix (restored in place) if
    /// nothing else is there, else the first free run; other held prefixes go
    /// first, the selected one is relocated, and borrowed restores are evicted
    /// last.
    ///
    /// Upstream: `pool.zig:95  fn placeWith`.
    ///
    /// # Errors
    /// [`ReserveError::PoolMoveNotDrained`] or [`ReserveError::PoolFull`].
    pub fn place_with(
        &mut self,
        slots: &[Slot],
        pool: &Pool,
        n: u32,
        from: Option<u32>,
        mover: &mut impl FnMut(&Snapshot, u32) -> Result<(), MoveError>,
        borrowed: &mut impl FnMut(u32) -> bool,
    ) -> Result<u32, ReserveError> {
        loop {
            if let Some(f) = from.and_then(|id| self.find(id)) {
                if let Some(h) = f.held {
                    if self.clear_at(slots, pool, h[0], n, Some(f.id)) {
                        return Ok(h[0]);
                    }
                }
            }
            if let Some(at) = self.find_except(slots, pool, n, true, None) {
                return Ok(at);
            }
            if self.evict_held(slots, pool, from, false, false, borrowed) {
                continue;
            }
            if let Some(f) = from.and_then(|id| self.find(id)).cloned() {
                if !f.stale && f.held.is_some() {
                    if let Some(at) = self.find_except(slots, pool, n, true, Some(f.id)) {
                        mover(&f, at).map_err(|_| ReserveError::PoolMoveNotDrained)?;
                        if let Some(s) = self.snapshots.get_mut(&f.id) {
                            if let Some(h) = s.held.as_mut() {
                                h[0] = at;
                            }
                        }
                        return Ok(at);
                    }
                }
            }
            if self.evict_held(slots, pool, from, false, true, borrowed) {
                continue;
            }
            if !self.evict_held(slots, pool, from, true, true, borrowed) {
                return Err(ReserveError::PoolFull);
            }
        }
    }

    /// Slot `i`'s region for `tokens` of caches before its stream begins
    /// (`from`: a held prefix it restores).
    ///
    /// Upstream: `pool.zig:83  pub fn reserveWith`.
    ///
    /// # Errors
    /// [`ReserveError`] for slot state, context size, pool exhaustion or a
    /// failed relocation.
    #[allow(clippy::too_many_arguments)] // upstream pool.zig:83 reserveWith shape
    pub fn reserve_with(
        &mut self,
        slots: &mut [Slot],
        pool: &Pool,
        i: u32,
        tokens: u32,
        from: Option<u32>,
        mover: &mut impl FnMut(&Snapshot, u32) -> Result<(), MoveError>,
        borrowed: &mut impl FnMut(u32) -> bool,
    ) -> Result<(), ReserveError> {
        if i as usize >= slots.len() {
            return Err(ReserveError::SlotOutOfStep);
        }
        if slots[i as usize].used || slots[i as usize].region.is_some() {
            return Err(ReserveError::SlotOutOfStep);
        }
        if tokens > pool.capacity() {
            return Err(ReserveError::ContextFull);
        }
        let n = pool.need(tokens);
        let start = self.place_with(slots, pool, n, from, mover, borrowed)?;
        slots[i as usize].region = Some(Region { start, blocks: n });
        Ok(())
    }
}

fn of_expire(store: &mut Store, at: u32, evicted: bool) {
    if store.critical {
        store.pending.push(DeferredDrop { at, evicted });
    } else {
        store.finish_drop(at, evicted);
    }
}

/// Eviction order: every held prefix before `spare`, then the older id first.
///
/// Upstream: `pool.zig:150  fn first`.
fn first_snap(a: &Snapshot, b: &Snapshot, spare: Option<u32>) -> bool {
    let a_last = spare == Some(a.id);
    let b_last = spare == Some(b.id);
    if a_last != b_last {
        b_last
    } else {
        a.id < b.id
    }
}

/// Slot `i` writes its MLA rows from `at` on: its resident states past `at`
/// that were not copied out go stale (reported once).
///
/// Upstream: `kept.zig:62  pub fn overwrite`.
pub fn overwrite(store: &mut Store, home: u32, at: u32) {
    let gone: Vec<u32> = store
        .snapshots
        .values()
        .filter(|s| s.home == Some(home) && s.at > at && !s.stale)
        .map(|s| s.id)
        .collect();
    for id in gone {
        store.expire_evicted(id);
    }
}

/// The geometry of the bytes a relocation moves (the config fields
/// `pool_move.Geometry` reads).
#[must_use]
pub fn move_geometry(kv_lora: usize, i_dim: usize, kpool: usize) -> Geometry {
    Geometry {
        kv_lora,
        i_dim,
        kpool,
    }
}

/// Move a held prefix's rows in every block from its old start to `to` (the
/// host bytes half of `pool.Mover.move`).
///
/// Upstream: `pool.zig:118  const Mover` -> `pool_move.prefix`.
pub fn relocate_prefix(g: &Geometry, blocks: &mut [Block<'_>], snap: &Snapshot, to: u32) {
    let Some(h) = snap.held else {
        return;
    };
    pool_move::prefix(g, blocks, h[0], to, snap.at);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glm_expiry_a_failed_relocation_keeps_its_selected_restore_borrow_alive_until_reported() {
        // upstream expiry_test.zig:70
        let mut store = Store::default();
        let pool = Pool {
            blocks: 16,
            kpool: 4,
        };
        let snap = store.keep(1500, None, Some([2, 6]));
        let mut slots = [Slot::default(), Slot::default()];
        slots[1].region = Some(Region {
            start: 12,
            blocks: 4,
        });
        store.critical = true;
        let mut mover = |_s: &Snapshot, _at: u32| Err(MoveError::PoolMoveNotDrained);
        let out = store.reserve_with(&mut slots, &pool, 0, 3000, Some(snap), &mut mover, &mut |_| false);
        assert_eq!(Err(ReserveError::PoolMoveNotDrained), out);
        store.critical = false;
        let s = store.find(snap).unwrap();
        assert!(!s.stale && s.held.is_some());
        assert_eq!(None, slots[0].region);
        assert_eq!(Some(1500), store.find(snap).map(|s| s.at));
        assert_eq!(0, store.drops);
        assert_eq!(1500, store.held);
        store.resumed(snap, false);
        assert_eq!(1, store.drops);
        assert!(!store.early_drop);
        assert_eq!(0, store.held);
        assert_eq!(0, store.counts.evicted);
        assert_eq!(1, store.counts.failed);
        assert!(store.find(snap).is_none());
    }

    #[test]
    fn glm_expiry_multiple_overwritten_snapshots_do_not_drop_inside_the_backend_operation() {
        // upstream expiry_test.zig:100
        let mut store = Store::default();
        let s1 = store.keep(64, Some(0), None);
        let s2 = store.keep(128, Some(0), None);
        store.critical = true;
        overwrite(&mut store, 0, 32);
        overwrite(&mut store, 0, 16);
        assert_eq!(0, store.drops);
        assert!(store.find(s1).is_none() && store.find(s2).is_none());
        store.critical = false;
        store.collect_expired();
        assert_eq!(2, store.drops);
        assert_eq!(2, store.counts.evicted);
        assert_eq!(0, store.snapshots.len());
        assert!(!store.early_drop);
    }

    #[test]
    fn glm_expiry_a_long_continuing_turn_relocates_its_own_prefix_instead_of_evicting_it() {
        // upstream expiry_test.zig:122 (host metadata and byte move; the
        // prompt-cache lookup detail is simplified to the snapshot's own id)
        for case in [
            (99180u32, None, 101398u32, 99409u32, 440u32),
            (107824, Some(107418), 113214, 109844, 400),
            (187000, None, 188000, 187001, 100),
        ] {
            let (at, old, len, previous, start) = case;
            let pool = Pool {
                blocks: 1024,
                kpool: 4,
            };
            assert!(start + (previous + 49152 + 17 + 4).div_ceil(256) <= 1024);
            assert!(start + (len + 49152 + 17 + 4).div_ceil(256) > 1024);
            let mut store = Store::default();
            let blocks = (at + 4).div_ceil(256);
            if let Some(old_at) = old {
                let _ = store.keep(old_at, None, Some([start, blocks]));
            }
            let own = store.keep(at, None, Some([start, blocks]));
            let g = move_geometry(3, 2, 4);
            let mut buffers: [Vec<u8>; 4] = std::array::from_fn(|k| {
                vec![0u8; 262_144 * if k == 0 { 6 } else { 4 }]
            });
            for (k, bytes) in buffers.iter_mut().enumerate() {
                let stride: usize = if k == 0 { 6 } else { 4 };
                let divisor: usize = if k == 3 { 4 } else { 1 };
                bytes.fill(0xab);
                let rows = at as usize / divisor + usize::from(k == 3);
                let off: usize = start as usize * 256 / divisor * stride;
                for (j, b) in bytes[off..off + rows * stride].iter_mut().enumerate() {
                    *b = ((j * 17) ^ (j >> 8) ^ (j >> 16) ^ k) as u8;
                }
            }
            {
                let [b0, b1, b2, b3] = &mut buffers;
                let mut one = [Block {
                    keys: b0.as_mut_slice(),
                    ik: b1.as_mut_slice(),
                    ig: b2.as_mut_slice(),
                    pool: b3.as_mut_slice(),
                }];
                let mut mover = |s: &Snapshot, to: u32| {
                    relocate_prefix(&g, &mut one, s, to);
                    Ok(())
                };
                let mut slots = [Slot::default()];
                store
                    .reserve_with(
                        &mut slots,
                        &pool,
                        0,
                        len + 49152 + 17,
                        Some(own),
                        &mut mover,
                        &mut |_| false,
                    )
                    .unwrap();
                assert!(store.usable(own));
                let s = store.find(own).unwrap();
                assert_eq!(Some([0, blocks]), s.held);
                assert_eq!(Some(0), slots[0].region.map(|r| r.start));
            }
            for (k, bytes) in buffers.iter_mut().enumerate() {
                let stride: usize = if k == 0 { 6 } else { 4 };
                let divisor: usize = if k == 3 { 4 } else { 1 };
                let rows = len as usize / divisor + usize::from(k == 3);
                let restored = at as usize / divisor + usize::from(k == 3);
                for (j, &b) in bytes[..restored * stride].iter().enumerate() {
                    assert_eq!(
                        ((j * 17) ^ (j >> 8) ^ (j >> 16) ^ k) as u8,
                        b
                    );
                }
                for (j, b) in bytes[restored * stride..rows * stride].iter_mut().enumerate() {
                    let j = j + restored * stride;
                    *b = ((j * 17) ^ (j >> 8) ^ (j >> 16) ^ k) as u8;
                }
                for (j, &b) in bytes[..rows * stride].iter().enumerate() {
                    assert_eq!(
                        ((j * 17) ^ (j >> 8) ^ (j >> 16) ^ k) as u8,
                        b
                    );
                }
            }
            store.resumed(own, true);
            assert_eq!(1, store.counts.hits);
            assert_eq!(0, store.counts.failed);
        }
    }

    #[test]
    fn glm_expiry_peer_drops_wait_until_a_mirrored_chunk_can_finish() {
        // upstream expiry_test.zig:203 (host deferral policy; the peer
        // thread's Control exchange is a transport gap)
        let mut store = Store::default();
        let s1 = store.keep(64, Some(0), None);
        let s2 = store.keep(128, Some(0), None);
        store.critical = true;
        overwrite(&mut store, 0, 32);
        assert_eq!(0, store.drops);
        store.critical = false;
        store.collect_expired();
        assert_eq!(2, store.drops);
        assert!(!store.early_drop);
        assert!(store.find(s1).is_none() && store.find(s2).is_none());
        // peer drop commands follow the snapshots' ids in order (1 then 2)
        assert_eq!([1, 2], [s1, s2]);
    }
}
