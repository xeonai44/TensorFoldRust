//! Qwen3.5 CUDA's warm-turn constants: the dense family and its MoE and
//! looped wrappers declare the wait and a usable end.
//!
//! Port of `zig/src/families/qwen3_5/cuda_native.zig:65-68`,
//! `cuda_native_moe.zig:36-38` and `cuda_native_loop.zig:35-36`, with the
//! walk of `cuda_warm_turns_test.zig` (11 lines).
//!
//! Labelled adaptation: the upstream modules are the unported CUDA native
//! entry points, so the constants live in a host module until those engine
//! surfaces are ported; the values and re-export relationships are exact.

/// Nanoseconds a reply's background warm pass waits for the next request
/// before its first chunk.
///
/// Upstream: `cuda_native.zig:65-66` `pub const warm_quiet`.
pub const WARM_QUIET_NS: u64 = 150 * 1_000_000;

/// Keep a warm pass's end only where a resume can use it.
///
/// Upstream: `cuda_native.zig:67-68` `pub const warm_usable`.
pub const WARM_USABLE: bool = true;

/// Upstream: `cuda_native.zig:66` / `:68` (the dense `qwen3_5` family).
pub mod dense {
    pub const WARM_QUIET_NS: u64 = super::WARM_QUIET_NS;
    pub const WARM_USABLE: bool = super::WARM_USABLE;
}

/// Upstream: `cuda_native_moe.zig:37-38` (the MoE wrapper re-exports dense).
pub mod moe {
    pub const WARM_QUIET_NS: u64 = super::dense::WARM_QUIET_NS;
    pub const WARM_USABLE: bool = super::dense::WARM_USABLE;
}

/// Upstream: `cuda_native_loop.zig:35-36` (the looped wrapper re-exports
/// dense).
pub mod native_loop {
    pub const WARM_QUIET_NS: u64 = super::dense::WARM_QUIET_NS;
    pub const WARM_USABLE: bool = super::dense::WARM_USABLE;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_warm_turns_test.zig:6-11` "Qwen warm turns: the dense
    /// family and its MoE wrapper share the wait and keep only usable ends".
    #[test]
    fn dense_and_moe_share_the_wait_and_keep_only_usable_ends() {
        assert_eq!(150 * 1_000_000, dense::WARM_QUIET_NS);
        const { assert!(dense::WARM_USABLE) };
        assert_eq!(150 * 1_000_000, moe::WARM_QUIET_NS);
        const { assert!(moe::WARM_USABLE) };
    }

    /// Port-added: the looped wrapper re-exports the dense constants, as
    /// `cuda_native_loop.zig:35-36` does.
    #[test]
    fn looped_wrapper_reexports_the_dense_warm_constants() {
        assert_eq!(dense::WARM_QUIET_NS, native_loop::WARM_QUIET_NS);
        assert_eq!(dense::WARM_USABLE, native_loop::WARM_USABLE);
    }
}
