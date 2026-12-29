//! Nemotron as Living Weights reads it: its family (`living/families.zig`)
//! and the layout its config gives.
//!
//! Port of `zig/src/families/nemotron/pocket_layout.zig` (14 lines).

use tensorfold_living::families::NEMOTRON_H;
use tensorfold_living::family::{Family, Layers, Layout};

use crate::config::{Config, Kind};

/// Upstream: `pocket_layout.zig:5  pub const family`.
pub const FAMILY: Family = NEMOTRON_H;

/// Every MoE layer's shared expert carries the pocket; all but the last
/// layer's learn.
///
/// Upstream: `pocket_layout.zig:8  pub fn layout`.
#[must_use]
pub fn layout(c: &Config) -> Layout {
    let mut moe = Layers::empty();
    for l in 0..c.layers {
        if c.kinds.get(l) == Some(&Kind::Moe) {
            moe.set(l);
        }
    }
    Layout::from_experts(c.hidden, c.shared_width, c.layers, moe)
}
