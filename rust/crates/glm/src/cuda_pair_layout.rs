//! Joint prompt-pair scratch ownership, separate from the regular
//! prompt-twin fields.
//!
//! Port of `zig/src/families/glm/cuda_pair_layout.zig` (23 lines). Zig's
//! comptime field reflection becomes explicit field access and a slot slice.

/// The joint twin's scratch slots.
///
/// Upstream: `cuda_pair_layout.zig:5  pub const joint_twin_at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JointTwinAt {
    pub wts: usize,
    pub eact: usize,
    pub ey: usize,
}

/// The one joint twin layout: weights, routed expert activation, expert out.
pub const JOINT_TWIN_AT: JointTwinAt = JointTwinAt {
    wts: 50,
    eact: 56,
    ey: 57,
};

impl JointTwinAt {
    /// Whether this layout owns size `i`.
    pub fn holds(&self, i: usize) -> bool {
        i == self.wts || i == self.eact || i == self.ey
    }
}

/// Whether a regular twin owns size `i`; joint mode additionally owns its
/// routed-expert temporaries.
///
/// Upstream: `cuda_pair_layout.zig:8  pub fn twinHolds`. The comptime field
/// names become the regular twin's slot slice.
pub fn twin_holds(twin_at: &[usize], i: usize, joint: bool) -> bool {
    twin_at.contains(&i) || (joint && JOINT_TWIN_AT.holds(i))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_pair_layout.zig:14  test "only joint twins own
    /// weights and routed expert temporaries"`.
    #[test]
    fn only_joint_twins_own_weights_and_routed_expert_temporaries() {
        let regular = [1, 70];
        assert!(!twin_holds(&regular, 50, false));
        assert!(!twin_holds(&regular, 56, false));
        assert!(!twin_holds(&regular, 57, false));
        assert!(twin_holds(&regular, 50, true));
        assert!(twin_holds(&regular, 56, true));
        assert!(twin_holds(&regular, 57, true));
        assert!(twin_holds(&regular, 70, false));
    }
}
