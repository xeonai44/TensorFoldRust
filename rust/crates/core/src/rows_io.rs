//! The file IO, latency percentiles and wall clock the page-disk tier and the
//! status need.
//!
//! Port of `zig/src/core/rows_io.zig` (591 lines): the clocks and the nap
//! first; the file IO and its latency history follow.

/// One file a job writes or reads: its trailer, payload, metadata, writer
/// and charge.
///
/// Upstream: `rows_io.zig:11  pub const File`.
pub struct File {
    pub trailer: crate::rows_file::Trailer,
    pub payload: Vec<u8>,
    pub meta: Vec<Vec<u8>>,
    pub writer: Option<crate::rows_file::Writer>,
    pub bytes: u64,
    pub charge: u64,
    /// The file's bytes are written and it can be taken.
    pub ready: std::sync::atomic::AtomicBool,
}

impl File {
    /// A file for `trailer`, nothing held yet.
    pub fn new(trailer: crate::rows_file::Trailer) -> File {
        File {
            trailer,
            payload: Vec::new(),
            meta: Vec::new(),
            writer: None,
            bytes: 0,
            charge: 0,
            ready: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

/// The stems of the blocks jobs in flight are writing.
///
/// Upstream: `rows_io.zig:70  pub const Promised`.
pub type Promised = std::collections::HashMap<crate::rows_chain::Stem, ()>;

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

    /// A file starts empty and unready, and a promised set names a stem once.
    #[test]
    fn a_file_starts_empty_and_a_promise_names_its_stem() {
        let f = File::new(crate::rows_file::Trailer::default());
        assert!(f.payload.is_empty() && f.meta.is_empty() && f.writer.is_none());
        assert!(!f.ready.load(std::sync::atomic::Ordering::Acquire));
        let mut promised = Promised::default();
        promised.insert([7; 16], ());
        assert!(promised.contains_key(&[7; 16]));
        assert!(!promised.contains_key(&[8; 16]));
    }

    /// The clocks read and advance across the nap.
    #[test]
    fn the_clocks_advance_across_the_nap() {
        let a = now_ns();
        assert!(wall_ms() > 0);
        nap();
        assert!(now_ns() >= a);
    }
}
