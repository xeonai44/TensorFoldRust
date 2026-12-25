//! TENSORFOLD_P2P_PROBE: one timed fixed-size NCCL all-gather after init,
//! reported as bus bandwidth (off by default).
//!
//! Port of `zig/src/cuda/p2p_probe.zig` (79 lines): the pure opt-in parse and
//! bandwidth formula. The timed stream/all-gather execution stays with the
//! recorded device walks.

/// Upstream: `p2p_probe.zig:8  pub const variable`.
pub const VARIABLE: &str = "TENSORFOLD_P2P_PROBE";
/// Upstream: `p2p_probe.zig:9  pub const bytes_per_rank`.
pub const BYTES_PER_RANK: usize = 32 << 20;

/// Set to anything but empty or 0. Every rank must agree: a rank that skips
/// it leaves the others in the gather.
///
/// Upstream: `p2p_probe.zig:15  pub fn wanted`.
pub fn wanted(value: Option<&str>) -> bool {
    let Some(text) = value else {
        return false;
    };
    let v = text.trim_matches(' ');
    !v.is_empty() && v != "0"
}

/// Upstream: `p2p_probe.zig:21  pub const Result`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Result {
    pub ms: f64,
    pub bus_gbps: f64,
}

/// nccl-tests' all-gather bus bandwidth: world * bytes gathered in `ms`,
/// times (world - 1) / world.
///
/// Upstream: `p2p_probe.zig:24  pub fn busGbps`.
pub fn bus_gbps(bytes: usize, world: usize, ms: f64) -> f64 {
    if ms <= 0.0 || world < 2 {
        return 0.0;
    }
    let w = world as f64;
    let total = bytes as f64 * w;
    total / (ms * 1e-3) * (w - 1.0) / w / 1e9
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors p2p_probe.zig:68: unset, empty and 0 are off; anything else is
    /// on.
    #[test]
    fn probe_unset_empty_and_0_are_off_anything_else_is_on() {
        assert!(!wanted(None));
        assert!(!wanted(Some("")));
        assert!(!wanted(Some("0")));
        assert!(wanted(Some("1")));
    }

    /// Mirrors p2p_probe.zig:76: bus bandwidth is nccl-tests' all-gather
    /// figure.
    #[test]
    fn probe_bus_bandwidth_is_nccl_tests_all_gather_figure() {
        // 2 ranks x 32 MiB gathered in 10 ms: 6.71 GB/s total, half of it crossing the bus
        assert!((bus_gbps(32 << 20, 2, 10.0) - 3.355).abs() < 0.001);
        assert_eq!(bus_gbps(32 << 20, 1, 10.0), 0.0);
    }
}
