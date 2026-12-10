//! Monotonic time for a reply's timings, in nanoseconds and seconds.

use std::sync::OnceLock;

/// The process's monotonic base, so the nanoseconds are a clock's reading.
fn base() -> &'static std::time::Instant {
    static BASE: OnceLock<std::time::Instant> = OnceLock::new();
    BASE.get_or_init(std::time::Instant::now)
}

/// Nanoseconds on the monotonic clock (clock.zig:4 nowNs).
pub fn now_ns() -> i128 {
    base().elapsed().as_nanos() as i128
}

/// Nanoseconds as seconds (clock.zig:8 seconds).
pub fn seconds(ns: i128) -> f64 {
    ns as f64 / 1e9
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clock_is_monotonic_and_reads_in_seconds() {
        let a = now_ns();
        let b = now_ns();
        assert!(b >= a);
        assert_eq!(seconds(1_500_000_000), 1.5);
        assert_eq!(seconds(0), 0.0);
    }
}
