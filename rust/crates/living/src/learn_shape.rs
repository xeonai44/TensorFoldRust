//! The learned change's shape, shared by the Metal and CUDA learners:
//! blocks of ranks, their scale and gates.
//!
//! Port of `zig/src/living/learn_shape.zig` (25 lines).

/// Ranks a lesson adds at each layer.
///
/// Upstream: `learn_shape.zig:3  pub const block`.
pub const BLOCK: usize = 16;

/// A hundred and twenty-eight lessons' blocks; each layer's buffers grow
/// to it as lessons come.
///
/// Upstream: `learn_shape.zig:4  pub const max_rank`.
pub const MAX_RANK: usize = 2048;

/// Upstream: `learn_shape.zig:5  pub const max_blocks`.
pub const MAX_BLOCKS: usize = MAX_RANK / BLOCK;

/// Upstream: `learn_shape.zig:6  pub const scale`.
pub const SCALE: f32 = 10.0;

/// Directions sketched from the inputs a new block must leave alone.
///
/// Upstream: `learn_shape.zig:7  pub const avoid_dims`.
pub const AVOID_DIMS: usize = 192;

/// Directions sketched from the fact's inputs, among which a new block's
/// are chosen.
///
/// Upstream: `learn_shape.zig:8  pub const candidates`.
pub const CANDIDATES: usize = 64;

/// Adam's settings for a block's outputs (its gate keeps them off what
/// must stay): rate, moments' decays, epsilon.
///
/// Upstream: `learn_shape.zig:11  pub const hyper`.
pub const HYPER: [f32; 4] = [3e-4, 0.9, 0.999, 1e-8];

/// Steps after which the rate halves.
///
/// Upstream: `learn_shape.zig:19  pub const settle`.
pub const SETTLE: u64 = 60;

/// Adam's settings at step `step`: the rate halves every `SETTLE` steps,
/// three times at most, so later rounds refine.
///
/// Upstream: `learn_shape.zig:14  pub fn hyperAt`.
pub fn hyper_at(step: u64) -> [f32; 4] {
    let mut h = HYPER;
    let shift = (step / SETTLE).min(3) as u32;
    h[0] /= (1u32 << shift) as f32;
    h
}

/// Each new input direction's length, as MLX's LoRA draws its down factor's
/// columns (uniform within 1 / sqrt(in)).
///
/// Upstream: `learn_shape.zig:23  pub const a_norm`.
pub const A_NORM: f32 = 0.577;

/// A block's directions' squared length: a row's cosine with one is
/// (x . a) / sqrt(unit |x|^2).
///
/// Upstream: `learn_shape.zig:25  pub const unit`.
pub const UNIT: f32 = A_NORM * A_NORM;

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the halving schedule and its cap.
    #[test]
    fn the_rate_halves_three_times_at_most() {
        assert_eq!(hyper_at(0)[0], 3e-4);
        assert_eq!(hyper_at(59)[0], 3e-4);
        assert_eq!(hyper_at(60)[0], 3e-4 / 2.0);
        assert_eq!(hyper_at(120)[0], 3e-4 / 4.0);
        assert_eq!(hyper_at(180)[0], 3e-4 / 8.0);
        assert_eq!(hyper_at(600)[0], 3e-4 / 8.0);
        assert_eq!(&hyper_at(600)[1..], &HYPER[1..]);
        assert_eq!(MAX_BLOCKS, 128);
        assert_eq!(UNIT, A_NORM * A_NORM);
    }
}
