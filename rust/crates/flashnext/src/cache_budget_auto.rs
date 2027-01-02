//! Automatic cache room must respect both the footprint and allocated pool
//! buffers.
//!
//! Port of `zig/src/native/flashnext_cache_budget.zig` (8 lines) over the
//! core `cache_budget::fit_under` rule and `memory_policy::MARGIN`.

use tensorfold_core::cache_budget::{self, GIB, Policy};
use tensorfold_core::memory_policy::MARGIN;

/// The automatic prompt-cache ceiling under `cap`, with `ready` already
/// committed and `allocated` pool buffers: the physical fit under the
/// footprint's room and the half-room/16 GiB ceiling, clamped by the room
/// left after the allocated buffers.
///
/// Upstream: `flashnext_cache_budget.zig:4  pub fn automatic`.
///
/// # Errors
/// [`cache_budget::CacheOverCap`] when the chosen budget passes the physical
/// room and cannot be overridden.
pub fn automatic(cap: u64, ready: u64, allocated: u64) -> Result<u64, cache_budget::CacheOverCap> {
    let room = cap.saturating_sub(ready).saturating_sub(MARGIN);
    let ceiling = room.min((16 * GIB).max(room / 2));
    let physical = cache_budget::fit_under(
        cap,
        ready,
        None,
        false,
        Policy {
            margin: MARGIN,
            ceiling,
        },
    )?
    .budget;
    Ok(physical.min(cap.saturating_sub(allocated).saturating_sub(MARGIN)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the physical ceiling, the allocated
    /// pool clamp, a tight room and saturating arithmetic.
    #[test]
    fn automatic_room_respects_the_ceiling_and_allocated_buffers() {
        let gib = GIB;
        // 64 GiB cap with 4 GiB ready: room is 58 GiB, ceiling 29 GiB, and no
        // allocated pool keeps that budget.
        assert_eq!(29 * gib, automatic(64 * gib, 4 * gib, 0).unwrap());
        // The allocated pool clamps the automatic budget below the physical
        // ceiling.
        assert_eq!(22 * gib, automatic(64 * gib, 4 * gib, 40 * gib).unwrap());
        // A room below 16 GiB keeps the whole room as its ceiling.
        assert_eq!(8 * gib, automatic(12 * gib, 2 * gib, 0).unwrap());
        // Ready past the cap saturates to zero instead of wrapping.
        assert_eq!(0, automatic(4 * gib, 8 * gib, 0).unwrap());
        // Allocated past the cap saturates the clamp to zero.
        assert_eq!(0, automatic(64 * gib, 0, 80 * gib).unwrap());
    }
}
