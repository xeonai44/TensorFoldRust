//! The learned change's shape on Nemotron: the shared constants
//! (`living/learn_shape.zig`) and where its blocks sit.

use crate::config::{Config, Kind};

pub const BLOCK: usize = 16;
pub const MAX_RANK: usize = 2048;
pub const MAX_BLOCKS: usize = MAX_RANK / BLOCK;
pub const SCALE: f32 = 10.0;
pub const AVOID_DIMS: usize = 192;
pub const CANDIDATES: usize = 64;
pub const HYPER: [f32; 4] = [3e-4, 0.9, 0.999, 1e-8];
pub const SETTLE: u64 = 60;
pub const A_NORM: f32 = 0.577;
pub const UNIT: f32 = A_NORM * A_NORM;

/// Adam's settings at a step: the rate halves every `SETTLE` steps, three
/// times at most (learn_shape.zig:17 `hyperAt`).
#[must_use]
pub fn hyper_at(step: u64) -> [f32; 4] {
    let mut h = HYPER;
    let shift = (step / SETTLE).min(3) as u32;
    h[0] /= (1u32 << shift) as f32;
    h
}

/// Layer i's output projection as the checkpoint names its module
/// (learn_shape.zig:31 `moduleName`).
#[must_use]
pub fn module_name(c: &Config, i: usize) -> String {
    let leaf = match c.kinds[i] {
        Kind::Moe => "shared_experts.down_proj",
        Kind::Mamba => "out_proj",
        Kind::Attention => "o_proj",
    };
    format!("backbone.layers.{i}.mixer.{leaf}")
}

/// Layer i's output projection's input width: what its change reads
/// (learn_shape.zig:40 `inWidth`).
#[must_use]
pub fn in_width(c: &Config, i: usize) -> usize {
    match c.kinds[i] {
        Kind::Moe => c.shared_width,
        Kind::Mamba => c.inner(),
        Kind::Attention => c.heads * c.head_dim,
    }
}

/// The widest site input over every layer (learn_shape.zig:49 `maxIn`).
#[must_use]
pub fn max_in(c: &Config) -> usize {
    (0..c.layers).map(|i| in_width(c, i)).max().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the lesson shape constants and Adam rate schedule match
    /// upstream's learn_shape.zig.
    #[test]
    fn port_added_learn_shape_constants_and_adam_schedule() {
        assert_eq!(16, BLOCK);
        assert_eq!(2048, MAX_RANK);
        assert_eq!(128, MAX_BLOCKS);
        assert_eq!(HYPER, hyper_at(0));
        assert_eq!(HYPER[0] / 2.0, hyper_at(60)[0]);
        assert_eq!(HYPER[0] / 4.0, hyper_at(120)[0]);
        assert_eq!(HYPER[0] / 8.0, hyper_at(180)[0]);
        assert_eq!(HYPER[0] / 8.0, hyper_at(600)[0]);
    }
}
