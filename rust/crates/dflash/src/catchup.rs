//! The bounded incremental tap path; a larger backlog needs the existing
//! full-context flush.
//!
//! Port of `zig/src/families/dflash/catchup.zig` (16 lines).

/// One incremental tap range.
///
/// Upstream: `catchup.zig:3  pub const Range`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub slot: u32,
    pub rows: u32,
    pub first: u64,
    pub begin: u64,
}

/// The bounded incremental range for a tap backlog, or none when the backlog
/// needs the full-context flush: not ready, nothing new committed, a zero
/// window, more than 128 rows behind, a slot span past the window, or an end
/// older than the window's own reach.
///
/// Upstream: `catchup.zig:4  pub fn fresh`.
pub fn fresh(ready: bool, begin: u64, end: u64, committed: u64, window: u32) -> Option<Range> {
    if !ready || committed <= end || window == 0 {
        return None;
    }
    let behind = committed - end;
    let slot = (end % u64::from(window)) as u32;
    let reach = u64::from(window) - 1;
    if behind > 128
        || u64::from(slot) + behind > u64::from(window)
        || end < committed.saturating_sub(reach)
    {
        return None;
    }
    Some(Range {
        slot,
        rows: behind as u32,
        first: end,
        begin: begin.max(committed.saturating_sub(reach)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors catchup.zig:11: a long zero-grant tap backlog takes the flush
    /// instead of a 128-row absorb.
    #[test]
    fn a_long_tap_backlog_takes_the_flush() {
        assert_eq!(fresh(true, 0, 3, 131, 256).expect("range").rows, 128);
        assert_eq!(fresh(true, 0, 3, 132, 256), None);
        assert_eq!(fresh(true, 0, 240, 272, 256), None);
        assert_eq!(fresh(false, 0, 0, 3, 256), None);
    }
}
