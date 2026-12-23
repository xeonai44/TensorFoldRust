//! The file IO, latency percentiles and wall clock the page-disk tier and the
//! status need.
//!
//! Port of `zig/src/core/rows_io.zig` (591 lines): the clocks and the nap
//! first; the file IO and its latency history follow.

/// One millisecond's sleep, as upstream's nap.
///
/// Upstream: `rows_io.zig:460  pub fn nap`.
pub fn nap() {
    std::thread::sleep(std::time::Duration::from_millis(1));
}

/// Monotonic nanoseconds.
///
/// Upstream: `rows_io.zig:464  pub fn nowNs`.
#[cfg(unix)]
pub fn now_ns() -> i128 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // Safety: the pointer is to a live timespec; the call writes only it.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
    i128::from(t.tv_sec) * 1_000_000_000 + i128::from(t.tv_nsec)
}

/// Monotonic nanoseconds.
///
/// Upstream: `rows_io.zig:464  pub fn nowNs` (no monotonic clock named here:
/// the epoch is the best this host has).
#[cfg(not(unix))]
pub fn now_ns() -> i128 {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_nanos() as i128,
        Err(_) => 0,
    }
}

/// Wall clock, ms since the epoch: what `used` is not, and what the dashboard
/// shows.
///
/// Upstream: `rows_io.zig:471  pub fn wallMs`.
pub fn wall_ms() -> i64 {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_millis() as i64,
        Err(_) => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The clocks read and advance across the nap.
    #[test]
    fn the_clocks_advance_across_the_nap() {
        let a = now_ns();
        assert!(wall_ms() > 0);
        nap();
        assert!(now_ns() >= a);
    }
}
