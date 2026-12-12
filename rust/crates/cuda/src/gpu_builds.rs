//! The CUDA SMs `zig build -Dgpu` builds a server for (`zig/build/product.zig`);
//! a refusal names only these.
//!
//! Port of `zig/src/cuda/gpu_builds.zig` (5 lines).

/// The built SMs as `10 * major + minor`, the way `Context.capability`
/// reports them.
///
/// Upstream: `gpu_builds.zig:4  pub const sms`.
pub const SMS: [u32; 6] = [80, 86, 89, 110, 120, 121];

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the list as sorted, unique
    /// capabilities in the major.minor notation the constant encodes.
    #[test]
    fn the_built_sms_are_sorted_unique_capabilities() {
        assert!(SMS.windows(2).all(|w| w[0] < w[1]), "{SMS:?}");
        assert_eq!(
            SMS.map(|sm| (sm / 10, sm % 10)),
            [(8, 0), (8, 6), (8, 9), (11, 0), (12, 0), (12, 1)]
        );
    }
}
