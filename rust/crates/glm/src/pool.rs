//! One Mac's streams share the engine's MLA cache, a contiguous region
//! each; kept prefixes hold blocks until needed.
//!
//! Port of the host pool policy in `zig/src/families/glm/pool.zig` (337
//! lines) with all seven upstream tests mirrored. The GPU buffer views,
//! flush/event waits and the shared-memory prefix byte copy are the
//! backend seam (`mover`); [`crate::pool_move`] and [`crate::expiry`] hold
//! the byte-move geometry and the deferred-drop policy.

use std::collections::HashMap;

use crate::expiry::{MoveError, Pool, Region, ReserveError};

/// A kept state's pool metadata (`snapshot.Snap`'s host fields).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snap {
    pub id: u32,
    pub at: u32,
    pub held: Option<[u32; 2]>,
    pub stale: bool,
    pub home: Option<u32>,
}

/// The host pool policy: slots' regions and kept states.
///
/// Upstream: the parts of `slots.Slots` that `pool.zig` drives.
#[derive(Clone, Debug, Default)]
pub struct PoolState {
    pub slots: Vec<Option<Region>>,
    pub snaps: HashMap<u32, Snap>,
    pub pool: Option<Pool>,
}

/// The first free run of `n` blocks, or null; `held`: blocks kept prompt
/// states hold count as taken.
///
/// Upstream: `pool.zig:70  fn findRun`.
fn find_run(sl: &PoolState, n: u32, held: bool) -> Option<u32> {
    find_except(sl, n, held, None)
}

/// Upstream: `pool.zig:74  fn findExcept`.
pub fn find_except(sl: &PoolState, n: u32, held: bool, own: Option<u32>) -> Option<u32> {
    let p = sl.pool?;
    let mut at: u32 = 0;
    while at + n <= p.blocks {
        let mut next: Option<u32> = None;
        for r in sl.slots.iter().flatten() {
            if r.start < at + n && at < r.start + r.blocks {
                next = Some(next.map_or(r.start + r.blocks, |e| e.max(r.start + r.blocks)));
            }
        }
        if held {
            for snap in sl.snaps.values() {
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

/// Whether a stream of `tokens` can take its region now (true without a
/// pool or if it never fits: prefill refuses it).
///
/// Upstream: `pool.zig:98  pub fn fits`.
#[must_use]
pub fn fits(sl: &PoolState, tokens: u32) -> bool {
    let Some(p) = sl.pool else { return true };
    if tokens > p.capacity() {
        return true;
    }
    find_run(sl, p.need(tokens), false).is_some()
}

/// Whether blocks [at, at + n) lie in the pool clear of every stream's
/// region and of every held prefix but `own`.
///
/// Upstream: `pool.zig:127  fn clearAt`.
fn clear_at(sl: &PoolState, at: u32, n: u32, own: Option<u32>) -> bool {
    let Some(p) = sl.pool else { return false };
    if at + n > p.blocks {
        return false;
    }
    for r in sl.slots.iter().flatten() {
        if r.start < at + n && at < r.start + r.blocks {
            return false;
        }
    }
    for snap in sl.snaps.values() {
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

/// Eviction order: every held prefix before `spare`, then the older id
/// first.
///
/// Upstream: `pool.zig:150  fn first`.
#[must_use]
pub fn first(a: &Snap, b: &Snap, spare: Option<u32>) -> bool {
    let a_last = spare == Some(a.id);
    let b_last = spare == Some(b.id);
    if a_last != b_last {
        b_last
    } else {
        a.id < b.id
    }
}

fn oldest(
    sl: &PoolState,
    spare: Option<u32>,
    allow_spare: bool,
    allow_borrowed: bool,
    borrowed: &mut dyn FnMut(u32) -> bool,
) -> Option<u32> {
    let mut best: Option<&Snap> = None;
    for snap in sl.snaps.values() {
        if snap.held.is_none() {
            continue;
        }
        if !allow_spare && Some(snap.id) == spare {
            continue;
        }
        if !allow_borrowed && borrowed(snap.id) {
            continue;
        }
        if best.is_none_or(|b| first(snap, b, spare)) {
            best = Some(snap);
        }
    }
    best.map(|s| s.id)
}

/// Evict only an eligible held state; selected-prefix relocation precedes
/// borrowed-state eviction.
///
/// Upstream: `pool.zig:137  fn evictHeld`.
fn evict_held(
    sl: &mut PoolState,
    spare: Option<u32>,
    allow_spare: bool,
    allow_borrowed: bool,
    borrowed: &mut dyn FnMut(u32) -> bool,
) -> bool {
    let Some(id) = oldest(sl, spare, allow_spare, allow_borrowed, borrowed) else {
        return false;
    };
    if let Some(snap) = sl.snaps.get_mut(&id) {
        snap.held = None;
        snap.stale = true;
    }
    true
}

/// Where `n` blocks go: on `from`'s held prefix (restored in place) if
/// nothing else is there, else the first free run; other held prefixes go
/// first, the selected one relocates, borrowed restores evict last.
///
/// Upstream: `pool.zig:95  fn placeWith`.
///
/// # Errors
/// [`ReserveError::PoolMoveNotDrained`] when the callback mover fails,
/// [`ReserveError::PoolFull`] when nothing can serve the pass.
pub fn place_with(
    sl: &mut PoolState,
    n: u32,
    from: Option<u32>,
    mover: &mut dyn FnMut(u32, u32) -> Result<(), MoveError>,
    borrowed: &mut dyn FnMut(u32) -> bool,
) -> Result<u32, ReserveError> {
    loop {
        if let Some(f) = from.and_then(|id| sl.snaps.get(&id)) {
            if let Some(h) = f.held {
                if clear_at(sl, h[0], n, Some(f.id)) {
                    return Ok(h[0]);
                }
            }
        }
        if let Some(at) = find_run(sl, n, true) {
            return Ok(at);
        }
        if evict_held(sl, from, false, false, borrowed) {
            continue;
        }
        if let Some(f) = from.and_then(|id| sl.snaps.get(&id)).cloned() {
            if !f.stale && f.held.is_some() {
                if let Some(at) = find_except(sl, n, true, Some(f.id)) {
                    mover(f.id, at).map_err(|_| ReserveError::PoolMoveNotDrained)?;
                    if let Some(s) = sl.snaps.get_mut(&f.id) {
                        if let Some(h) = s.held.as_mut() {
                            h[0] = at;
                        }
                    }
                    return Ok(at);
                }
            }
        }
        if evict_held(sl, from, false, true, borrowed) {
            continue;
        }
        if !evict_held(sl, from, true, true, borrowed) {
            return Err(ReserveError::PoolFull);
        }
    }
}

/// Slot `i`'s region for `tokens` of caches before its stream begins
/// (`from`: a held prefix it restores).
///
/// Upstream: `pool.zig:83  pub fn reserve`.
///
/// # Errors
/// As [`place_with`], and [`ReserveError::SlotOutOfStep`] /
/// [`ReserveError::ContextFull`].
pub fn reserve(
    sl: &mut PoolState,
    i: u32,
    tokens: u32,
    from: Option<u32>,
    mover: &mut dyn FnMut(u32, u32) -> Result<(), MoveError>,
    borrowed: &mut dyn FnMut(u32) -> bool,
) -> Result<(), ReserveError> {
    let Some(p) = sl.pool else { return Ok(()) };
    if (i as usize) >= sl.slots.len() || sl.slots[i as usize].is_some() {
        return Err(ReserveError::SlotOutOfStep);
    }
    if tokens > p.capacity() {
        return Err(ReserveError::ContextFull);
    }
    let n = p.need(tokens);
    let start = place_with(sl, n, from, mover, borrowed)?;
    sl.slots[i as usize] = Some(Region { start, blocks: n });
    Ok(())
}

/// Slot `i`'s stream left: its region goes back, except the blocks under
/// its resident prompt states' prefixes.
///
/// Upstream: `pool.zig:156  pub fn leave`.
pub fn leave(sl: &mut PoolState, i: u32) {
    let Some(r) = sl.slots.get_mut(i as usize).and_then(Option::take) else {
        return;
    };
    let Some(p) = sl.pool else { return };
    let mut top: u32 = 0;
    for snap in sl.snaps.values() {
        if snap.home == Some(i) && !snap.stale {
            top = top.max(snap.at);
        }
    }
    if top == 0 {
        return;
    }
    let kept = [r.start, r.blocks.min(p.need(top))];
    for snap in sl.snaps.values_mut() {
        if snap.home == Some(i) && !snap.stale {
            snap.home = None;
            snap.held = Some(kept);
        }
    }
}

/// A test snapshot (`home` absent unless the test sets it).
#[cfg(test)]
fn snap(id: u32, at: u32, held: Option<[u32; 2]>) -> Snap {
    Snap {
        id,
        at,
        held,
        stale: false,
        home: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pool(slots: usize, blocks: u32) -> PoolState {
        PoolState {
            slots: vec![None; slots],
            snaps: HashMap::new(),
            pool: Some(Pool {
                blocks,
                kpool: 4,
            }),
        }
    }

    fn metadata_mover() -> impl FnMut(u32, u32) -> Result<(), MoveError> {
        |_, _| Ok(())
    }

    #[test]
    fn glm_expiry_a_region_of_n_blocks_holds_n_blocks_less_the_pooled_entry() {
        // upstream pool.zig:221
        let p = Pool {
            blocks: 4096,
            kpool: 4,
        };
        assert_eq!(1_048_572, p.tokens(p.blocks));
        for t in [1u32, 252, 253, 508, 509, 6376, 1_048_572] {
            let n = p.need(t);
            assert!(p.tokens(n) >= t);
            assert!(n == 1 || p.tokens(n - 1) < t);
        }
    }

    #[test]
    fn glm_expiry_a_held_prefix_extends_in_place_after_other_prefixes_go_first() {
        // upstream pool.zig:247
        let mut sl = test_pool(2, 16);
        sl.snaps.insert(1, snap(1, 700, Some([9, 3])));
        sl.snaps.insert(2, snap(2, 1500, Some([2, 6])));
        let mut mover = metadata_mover();
        let mut borrowed = |_| false;
        assert_eq!(
            place_with(&mut sl, 9, Some(2), &mut mover, &mut borrowed),
            Ok(2)
        );
        assert!(sl.snaps[&1].stale && sl.snaps[&1].held.is_none());
        assert!(!sl.snaps[&2].stale && sl.snaps[&2].held.is_some());
    }

    #[test]
    fn glm_expiry_a_prefix_relocates_beside_a_running_stream_without_overwriting_it() {
        // upstream pool.zig:262
        let mut sl = test_pool(2, 16);
        sl.slots[1] = Some(Region {
            start: 12,
            blocks: 4,
        }); // a running stream
        sl.snaps.insert(2, snap(2, 1500, Some([2, 6])));
        let mut mover = metadata_mover();
        let mut borrowed = |_| false;
        assert_eq!(
            place_with(&mut sl, 12, Some(2), &mut mover, &mut borrowed),
            Ok(0)
        );
        assert!(!sl.snaps[&2].stale && sl.snaps[&2].held.unwrap()[0] == 0);
        assert_eq!(sl.slots[1].unwrap().start, 12);
        assert_eq!(
            place_with(&mut sl, 13, None, &mut mover, &mut borrowed),
            Err(ReserveError::PoolFull)
        );
    }

    #[test]
    fn glm_expiry_with_no_restore_held_prefixes_give_their_blocks_up_oldest_first() {
        // upstream pool.zig:277
        let mut sl = test_pool(2, 16);
        sl.snaps.insert(1, snap(1, 700, Some([8, 4])));
        sl.snaps.insert(2, snap(2, 700, Some([0, 4])));
        let mut mover = metadata_mover();
        let mut borrowed = |_| false;
        assert_eq!(
            place_with(&mut sl, 10, None, &mut mover, &mut borrowed),
            Ok(4)
        );
        assert!(sl.snaps[&1].stale && !sl.snaps[&2].stale);
    }

    #[test]
    fn glm_expiry_a_held_state_an_outstanding_lookup_still_restores_gives_its_blocks_up_last() {
        // upstream pool.zig:291
        let mut sl = test_pool(2, 16);
        sl.snaps.insert(1, snap(1, 700, Some([0, 4])));
        sl.snaps.insert(2, snap(2, 700, Some([8, 4])));
        let mut mover = metadata_mover();
        let mut borrowed = |id| id == 1;
        assert_eq!(
            place_with(&mut sl, 10, None, &mut mover, &mut borrowed),
            Ok(4)
        ); // [4, 14): the other prefix went first
        assert!(sl.snaps[&2].stale && !sl.snaps[&1].stale);
        assert_eq!(
            place_with(&mut sl, 4, None, &mut mover, &mut borrowed),
            Ok(4)
        ); // a run that fits past the borrowed prefix leaves it alone
        assert!(!sl.snaps[&1].stale);
    }

    #[test]
    fn glm_expiry_a_borrowed_states_blocks_still_free_when_nothing_else_can_serve_the_pass() {
        // upstream pool.zig:309
        let mut sl = test_pool(1, 16);
        sl.snaps.insert(1, snap(1, 700, Some([0, 12])));
        let mut mover = metadata_mover();
        let mut borrowed = |id| id == 1;
        assert_eq!(
            place_with(&mut sl, 12, None, &mut mover, &mut borrowed),
            Ok(0)
        ); // liveness: the borrowed state went last, not never
        assert!(sl.snaps[&1].stale);
    }

    #[test]
    fn glm_expiry_selected_prefix_relocates_before_evicting_another_outstanding_restore() {
        // upstream pool.zig:323
        let mut sl = test_pool(1, 16);
        sl.snaps.insert(1, snap(1, 700, Some([0, 4])));
        sl.snaps.insert(2, snap(2, 700, Some([9, 3])));
        let mut mover = metadata_mover();
        let mut borrowed = |id| id == 1;
        assert_eq!(
            place_with(&mut sl, 10, Some(2), &mut mover, &mut borrowed),
            Ok(4)
        );
        assert_eq!(sl.snaps[&2].held.unwrap()[0], 4);
        assert!(!sl.snaps[&2].stale && !sl.snaps[&1].stale);
    }
}
