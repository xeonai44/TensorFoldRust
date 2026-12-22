//! The reduction contract an output still owes, and what the transport must
//! deliver before it can be resolved.
//!
//! Port of `zig/src/fabric/mesh/contract.zig` (33 lines).

use crate::mesh::Axis;

/// What an owed reduction is: disjoint rows, rank-folded partials, or canon's
/// tree.
///
/// Upstream: `contract.zig:6  pub const Contract`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Contract {
    /// One contributor per element.
    Disjoint,
    /// Partials added rank 0 first in FP32.
    RankFold,
    /// Canon's tree.
    CanonTree,
}

/// An output that is not complete yet: its sum over `axis`'s group under
/// `contract` is still to run.
///
/// Upstream: `contract.zig:9  pub const Owes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Owes {
    pub axis: Axis,
    pub contract: Contract,
}

/// What the transport moves before the family's epilogue resolves the output.
///
/// Upstream: `contract.zig:12  pub const Need`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Need {
    /// Every rank's partial, gathered in rank order; the family's fused kernel
    /// adds them rank 0 first.
    GatherPartials,
    /// Every rank's disjoint part, gathered in rank order; nothing is added.
    GatherDisjoint,
    /// Per-slice partials for `canon.reduce`.
    Slices,
}

/// The transport a still-owed output needs.
///
/// Upstream: `contract.zig:24  pub fn need`.
pub fn need(o: Owes) -> Need {
    match o.contract {
        Contract::RankFold => Need::GatherPartials,
        Contract::Disjoint => Need::GatherDisjoint,
        Contract::CanonTree => Need::Slices,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `contract.zig:29`: each contract names its transport.
    #[test]
    fn each_contract_names_its_transport() {
        let axis = Axis::Tensor;
        assert_eq!(need(Owes { axis, contract: Contract::RankFold }), Need::GatherPartials);
        assert_eq!(need(Owes { axis, contract: Contract::Disjoint }), Need::GatherDisjoint);
        assert_eq!(need(Owes { axis, contract: Contract::CanonTree }), Need::Slices);
    }
}
