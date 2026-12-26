//! The routed MoE plan's host arithmetic.
//!
//! Port of `zig/src/hip/moe.zig`'s pure planning formulas used by the MLX
//! registry (lines 44-122); the launches stay with the recorded device walks.

/// The average rows an expert of `experts` takes of `rows` tokens' `top_k`
/// routed slots, rounded up; 0 without experts.
///
/// Upstream: `moe.zig:118  pub fn expertRows`.
#[must_use]
pub fn expert_rows(rows: usize, top_k: usize, experts: usize) -> u32 {
    if experts == 0 {
        return 0;
    }
    (rows * top_k).div_ceil(experts) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added (upstream's `moe.zig` has no standalone test for the
    /// formula; `mlx_entries.zig` tests exercise it through the registry):
    /// rounds up and refuses a zero expert count.
    #[test]
    fn port_added_expert_rows_rounds_up() {
        assert_eq!(0, expert_rows(10, 8, 0));
        assert_eq!(1, expert_rows(1, 10, 512));
        assert_eq!(3, expert_rows(128, 10, 512));
        assert_eq!(80, expert_rows(4096, 10, 512));
        assert_eq!(64, expert_rows(2048, 8, 256));
        assert_eq!(65, expert_rows(2056, 8, 256));
    }
}
