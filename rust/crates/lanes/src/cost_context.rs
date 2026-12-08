//! Leave room for a full calibration sweep before a tight scratch context
//! needs another prefill.
//!
//! Port of `zig/src/core/lanes/cost_context.zig` (8 lines).

/// The prompt rows a scratch context admits, leaving the sweep's room
/// (upstream cost_context.zig:4 promptRows).
pub fn prompt_rows(capacity: usize, widest: usize, sweep: usize) -> usize {
    assert!(capacity > widest, "the capacity holds the widest run");
    let room = capacity - widest;
    192.min(room.saturating_sub(sweep.min(room - 1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_rows_leave_the_sweeps_room() {
        // upstream carries no test in the file; the walk pins the formula
        assert_eq!(prompt_rows(1000, 100, 50), 192);
        assert_eq!(prompt_rows(300, 100, 50), 150); // room 200, the sweep 50
        // a sweep wider than the room leaves one row
        assert_eq!(prompt_rows(120, 100, 500), 1);
    }
}
