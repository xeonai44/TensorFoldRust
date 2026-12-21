//! Flash Next reserves prompt states before session sizing; startup uses this
//! same plan's named budgets.
//!
//! Port of `zig/src/native/flashnext_batch_budget.zig` (21 lines).

use tensorfold_core::cache_budget::GIB;

use crate::batch_meta::BatchMetaError;

/// The plan's reservation (flashnext_batch_budget.zig:5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reservation {
    pub cache: u64,
    pub reserved: u64,
    pub sessions: u64,
}

/// The queue's reservation: an explicit over-cap cache reserves nothing
/// (flashnext_batch_budget.zig:7).
#[must_use]
pub fn reserve(
    cap: u64,
    ready: u64,
    margin: u64,
    cache: u64,
    explicit: bool,
    over: bool,
) -> Reservation {
    let reserved = if over && explicit { 0 } else { cache };
    Reservation {
        cache,
        reserved,
        sessions: cap
            .saturating_sub(ready)
            .saturating_sub(margin)
            .saturating_sub(reserved),
    }
}

/// The room left after the sessions (flashnext_batch_budget.zig:12).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ready {
    pub cache: u64,
    pub room: u64,
    pub over_cap: bool,
}

/// The room after `allocated` and `margin`; over the cap is an error
/// (flashnext_batch_budget.zig:14).
///
/// # Errors
/// [`BatchMetaError::OverMemoryLimit`] past the cap or the reservation.
pub fn after_sessions(
    r: Reservation,
    cap: u64,
    allocated: u64,
    margin: u64,
) -> Result<Ready, BatchMetaError> {
    let room = cap.saturating_sub(allocated).saturating_sub(margin);
    if allocated > cap || margin > cap - allocated || r.reserved > room {
        return Err(BatchMetaError::OverMemoryLimit);
    }
    Ok(Ready {
        cache: r.cache,
        room,
        over_cap: r.cache > room,
    })
}

/// The startup line, one plan's named budgets
/// (flashnext_batch_budget.zig:19).
#[must_use]
pub fn startup(slots: u32, tokens: &str, r: Reservation, serial: bool, lone: bool) -> String {
    format!(
        "Flash Next: {slots} session slots ({tokens} tokens), session budget {:.1} GiB; prompt cache {:.1} GiB, shared target forwards, {}{}",
        r.sessions as f64 / GIB as f64,
        r.cache as f64 / GIB as f64,
        if serial {
            "serial MTP drafts"
        } else {
            "every stream's drafts in one command buffer"
        },
        if lone {
            "; a lone request on the engine's own rounds"
        } else {
            ""
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the reservation, the room checks
    /// and the startup line.
    #[test]
    fn the_reservation_the_room_and_the_line() {
        let cap = 8 * GIB;
        // an explicit over-cap cache reserves nothing
        let over = reserve(cap, GIB, GIB, 4 * GIB, true, true);
        assert_eq!(over.reserved, 0);
        assert_eq!(over.sessions, 6 * GIB);
        // otherwise the cache is reserved
        let r = reserve(cap, GIB, GIB, 4 * GIB, true, false);
        assert_eq!(r.reserved, 4 * GIB);
        assert_eq!(r.sessions, 2 * GIB);
        // an allocation past the cap, a margin past it, a reservation past the room
        assert_eq!(
            after_sessions(r, cap, cap + 1, 0).err(),
            Some(BatchMetaError::OverMemoryLimit)
        );
        assert_eq!(
            after_sessions(r, cap, cap, 1).err(),
            Some(BatchMetaError::OverMemoryLimit)
        );
        let full = reserve(cap, 0, 0, 8 * GIB, true, false);
        assert_eq!(
            after_sessions(full, cap, GIB, 0).err(),
            Some(BatchMetaError::OverMemoryLimit)
        );
        let ok = after_sessions(r, cap, 0, GIB).unwrap();
        assert_eq!(ok.room, 7 * GIB);
        assert!(!ok.over_cap);
        let line = startup(4, "8K", r, true, true);
        assert!(line.starts_with("Flash Next: 4 session slots (8K tokens), session budget 2.0 GiB; prompt cache 4.0 GiB"), "{line}");
        assert!(line.contains("serial MTP drafts"));
        assert!(line.ends_with("; a lone request on the engine's own rounds"));
    }
}
