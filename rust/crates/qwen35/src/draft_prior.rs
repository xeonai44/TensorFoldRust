//! The qwen3_5 DFlash2 drafter's acceptance before a stream has its own, one
//! table for the CUDA and HIP engines.
//!
//! Port of `zig/src/families/qwen3_5/draft_prior.zig` (4 lines).

/// Acceptance by depth (1 to 15, a block of 16 but its pending row) on the
/// reference's chat text (draft_prior.zig:4).
pub const PRIOR: [f64; 15] = [
    0.75, 0.65, 0.58, 0.52, 0.47, 0.43, 0.4, 0.37, 0.35, 0.33, 0.31, 0.29, 0.28, 0.27, 0.26,
];

#[cfg(test)]
mod tests {
    use super::*;

    /// One probability a depth, falling with depth.
    #[test]
    fn the_prior_is_one_probability_a_depth_strictly_falling() {
        assert_eq!(PRIOR.len(), 15);
        assert!(PRIOR.iter().all(|p| (0.0..=1.0).contains(p)));
        assert!(PRIOR.windows(2).all(|w| w[0] > w[1]));
    }
}
