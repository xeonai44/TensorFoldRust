//! Video input helpers: videos.py's limits and Python's `f"{t:.1f} seconds"`.
//!
//! Port of `zig/src/server/videos.zig` (261 lines). The byte/decoder wiring
//! (`bytesOf`, `prepare`) needs libtfvideo and the engine video offer; the
//! limits and the exact group-time spelling are ported whole.

/// `videos.py`'s VideoLimits.
///
/// Upstream: `max_videos`..`total_s` (videos.zig:10).
pub const MAX_VIDEOS: usize = 2;
pub const MAX_BYTES: usize = 16 << 20;
pub const MAX_TOTAL_BYTES: usize = 20 << 20;
pub const MAX_SIDE: i64 = 8192;
pub const MAX_SECONDS: i64 = 3600;
pub const TIMEOUT_S: u64 = 20;
pub const TOTAL_S: u64 = 120;

/// A request's videos' shared budgets: bytes left and the downloads' deadline.
///
/// Upstream: `Budget` (videos.zig:20).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    pub used: usize,
}

/// A frame group's time as the processor writes it: Python's
/// `f"{t:.1f} seconds"` (one decimal, an exact tie to even).
///
/// Upstream: `seconds` (videos.zig:156).
pub fn seconds(t: f64) -> String {
    // t * 10 exactly from the double's bits, rounded once, ties to even
    let bits: u64 = t.abs().to_bits();
    let biased: i32 = (bits >> 52) as i32;
    let m: u64 = (bits & ((1u64 << 52) - 1)) | if biased == 0 { 0 } else { 1u64 << 52 };
    let e: i32 = (if biased == 0 { 1 } else { biased }) - 1075;
    let x = m * 10; // under 2^57
    let mut r: u64 = 0;
    if e >= 0 {
        r = x << e.min(6) as u32;
    } else if e > -64 {
        let s = (-e) as u32;
        let q = x >> s;
        let rem = x & ((1u64 << s) - 1);
        let half = 1u64 << (s - 1);
        r = q + u64::from(rem > half || (rem == half && q & 1 == 1));
    }
    format!("{}.{} seconds", r / 10, r % 10)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `videos.zig:176  test "group times as Python's f\"{t:.1f}
    /// seconds\""`.
    #[test]
    fn group_times_as_python_formats_them() {
        assert_eq!(seconds(0.25), "0.2 seconds");
        assert_eq!(seconds(0.75), "0.8 seconds");
        assert_eq!(seconds(149.3), "149.3 seconds");
        let cases: [(f64, &str); 10] = [
            (0.05, "0.1"),
            (0.15, "0.1"),
            (0.35, "0.3"),
            (0.45, "0.5"),
            (1.25, "1.2"),
            (0.95, "0.9"),
            (9.95, "9.9"),
            (99.95, "100.0"),
            (0.0, "0.0"),
            (3599.95, "3599.9"),
        ];
        for (t, want) in cases {
            assert_eq!(seconds(t), format!("{want} seconds"), "{t}");
        }
    }

    /// Port-added: the limits mirror videos.py.
    #[test]
    fn limits_match_upstream_constants() {
        assert_eq!(MAX_VIDEOS, 2);
        assert_eq!(MAX_BYTES, 16 << 20);
        assert_eq!(MAX_TOTAL_BYTES, 20 << 20);
        assert_eq!(MAX_SIDE, 8192);
        assert_eq!(MAX_SECONDS, 3600);
        assert_eq!(TIMEOUT_S, 20);
        assert_eq!(TOTAL_S, 120);
    }
}
