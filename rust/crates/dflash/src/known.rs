//! The published DFlash-family drafters and the target family each one
//! serves.
//!
//! Port of `zig/src/families/dflash/known.zig` (57 lines).

use crate::config;

/// A published drafter checkpoint and the contract its target admits
/// (upstream `known.zig:6  pub const Spec`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    /// Hugging Face repository id.
    pub repository: &'static str,
    /// The engine family that admits this drafter.
    pub family: &'static str,
    /// Target layer outputs the drafter reads, in checkpoint order.
    pub taps: &'static [u32],
}

/// z-lab's drafter for Qwen3.8-27B, the runtime's first target
/// (upstream `known.zig:16  pub const qwen27`).
pub const QWEN27: Spec = Spec {
    repository: config::REPOSITORY,
    family: "qwen27",
    taps: &[
        config::TAP_IDS[0],
        config::TAP_IDS[1],
        config::TAP_IDS[2],
        config::TAP_IDS[3],
        config::TAP_IDS[4],
    ],
};

/// incoai's drafter for Ornith-1.5-122B (the flint target)
/// (upstream `known.zig:22  pub const flint`).
pub const FLINT: Spec = Spec {
    repository: "incoai/Ornith-1.5-122B-DFlash2",
    family: "flint",
    taps: &[
        config::FLINT_TAP_IDS[0],
        config::FLINT_TAP_IDS[1],
        config::FLINT_TAP_IDS[2],
        config::FLINT_TAP_IDS[3],
        config::FLINT_TAP_IDS[4],
    ],
};

/// incoai's drafter for Qwen3.8-Flash-Next (taps averaged over four streams)
/// (upstream `known.zig:28  pub const flashnext`).
pub const FLASHNEXT: Spec = Spec {
    repository: "incoai/Qwen3.8-Flash-Next-DFlash2",
    family: "flashnext",
    taps: &[
        config::FLASHNEXT_TAP_IDS[0],
        config::FLASHNEXT_TAP_IDS[1],
        config::FLASHNEXT_TAP_IDS[2],
        config::FLASHNEXT_TAP_IDS[3],
        config::FLASHNEXT_TAP_IDS[4],
    ],
};

/// Every drafter the runtime knows, one row per target family
/// (upstream `known.zig:35  pub const all`).
pub const ALL: [Spec; 3] = [QWEN27, FLINT, FLASHNEXT];

/// The drafter a family admits, or `None` when the family has none
/// (upstream `known.zig:38  pub fn forFamily`).
#[must_use]
pub fn for_family(family: &str) -> Option<Spec> {
    ALL.iter().copied().find(|s| s.family == family)
}

/// The drafter a repository id names, or `None` for an unpublished one
/// (upstream `known.zig:44  pub fn forRepository`).
#[must_use]
pub fn for_repository(repository: &str) -> Option<Spec> {
    ALL.iter().copied().find(|s| s.repository == repository)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `known.zig:49  test "known drafters resolve by family and repository and carry their taps"`.
    #[test]
    fn known_drafters_resolve_by_family_and_repository_and_carry_their_taps() {
        let q = for_family("qwen27").unwrap();
        assert_eq!("z-lab/Qwen3.8-27B-DFlash2", q.repository);
        assert_eq!(q.taps, [5, 19, 33, 47, 61]);
        let f = for_repository("incoai/Qwen3.8-Flash-Next-DFlash2").unwrap();
        assert_eq!("flashnext", f.family);
        assert_eq!(f.taps, [5, 15, 25, 35, 45]);
        assert_eq!(None, for_family("lfm2"));
    }
}
