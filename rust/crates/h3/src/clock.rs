//! The monotonic clock the h3 family reads.
//!
//! Port of `zig/src/families/h3/clock.zig` (7 lines). Upstream reads
//! `CLOCK_MONOTONIC`; Rust's `Instant` is the same clock, anchored at process
//! start, so only differences carry upstream's meaning.

use std::sync::LazyLock;
use std::time::Instant;

/// The process's monotonic anchor.
static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Seconds of the monotonic clock (clock.zig:3).
#[must_use]
pub fn seconds() -> f64 {
    START.elapsed().as_secs_f64()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The clock only moves forward (clock.zig:3).
    #[test]
    fn the_clock_does_not_go_backwards() {
        let first = seconds();
        let second = seconds();
        assert!(second >= first);
        assert!(second >= 0.0);
    }
}
