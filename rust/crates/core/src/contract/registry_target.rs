//! Per-target admission for optional CUDA variants.
//!
//! Port of `zig/src/core/contract/registry_target.zig` (8 lines).

use super::limits::{Sm, Usage};
use super::registry_shared_attention::CudaRecord;

/// What one target says of a record.
///
/// Upstream: `registry_target.zig:3  pub const TargetDecision`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetDecision {
    Applicable,
    BelowMinimum,
    OptionalSharedLimit,
}

/// Whether a record applies on a target.
///
/// Upstream: `registry_target.zig:4  pub fn targetDecision`.
pub fn target_decision(r: &CudaRecord, t: &Sm, u: &Usage) -> TargetDecision {
    if t.sm < r.launch.min_sm {
        return TargetDecision::BelowMinimum;
    }
    if r.optional_shared && !crate::gpu_memory::fits(u.static_, r.launch.dynamic, t.smem_optin) {
        return TargetDecision::OptionalSharedLimit;
    }
    TargetDecision::Applicable
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::limits;

    /// Upstream has no walk; this one pins the minimum and the optional
    /// shared-memory check.
    #[test]
    fn the_target_decides_by_minimum_and_optional_shared() {
        let r = CudaRecord {
            launch: limits::CudaLaunch {
                min_sm: 90,
                ..limits::CudaLaunch::default()
            },
            ..CudaRecord::default()
        };
        let sm80 = limits::target(80).expect("sm_80");
        assert_eq!(
            target_decision(&r, &sm80, &Usage::default()),
            TargetDecision::BelowMinimum
        );
        let sm120 = limits::target(120).expect("sm_120");
        assert_eq!(
            target_decision(&r, &sm120, &Usage::default()),
            TargetDecision::Applicable
        );

        let shared = CudaRecord {
            launch: limits::CudaLaunch {
                dynamic: 1,
                ..limits::CudaLaunch::default()
            },
            optional_shared: true,
            ..CudaRecord::default()
        };
        let thor = limits::target(110).expect("sm_110");
        let full = Usage {
            static_: thor.smem_optin,
            ..Usage::default()
        };
        assert_eq!(
            target_decision(&shared, &thor, &full),
            TargetDecision::OptionalSharedLimit
        );
        let room = Usage {
            static_: thor.smem_optin - 1,
            ..Usage::default()
        };
        assert_eq!(
            target_decision(&shared, &thor, &room),
            TargetDecision::Applicable
        );
    }
}
