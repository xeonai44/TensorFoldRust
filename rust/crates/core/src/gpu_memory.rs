//! Shared admission equation for optional CUDA instances and resource
//! qualification.
//!
//! Port of `zig/src/gpu_memory.zig` (5 lines).

/// Whether a `static_bytes` allocation plus a `dynamic` one fit in `limit`:
/// the static part is admitted first, and the dynamic part only against what
/// it leaves.
///
/// Upstream: `gpu_memory.zig:2  pub fn fits`.
pub fn fits(static_bytes: u32, dynamic: u32, limit: u32) -> bool {
    static_bytes <= limit && dynamic <= limit - static_bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the boundary, including the
    /// short-circuit that keeps the subtraction from underflowing.
    #[test]
    fn admission_is_the_static_then_dynamic_bound() {
        assert!(fits(0, 0, 0));
        assert!(fits(4, 6, 10));
        assert!(!fits(4, 7, 10));
        assert!(fits(10, 0, 10));
        assert!(!fits(11, 0, 10));
        assert!(!fits(u32::MAX, 0, 0));
        assert!(fits(0, u32::MAX, u32::MAX));
    }
}
