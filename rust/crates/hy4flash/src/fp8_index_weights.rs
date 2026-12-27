//! Replicated weights for Hy4-flash's compressed indexer: geometry and
//! head-scale constant.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/index_weights.zig` (123 lines). Device
//! loading (`Weights.load`/`deinit`) is a CUDA gap.

use crate::fp8_config::Config as Fp8Config;

/// Upstream: `index_weights.zig:13  pub const heads`.
pub const HEADS: usize = 16;
/// Upstream: `index_weights.zig:14  pub const dim`.
pub const DIM: usize = 128;
/// Upstream: `index_weights.zig:15  pub const ratio`.
pub const RATIO: usize = 4;
/// Upstream: `index_weights.zig:16  pub const groups`.
pub const GROUPS: usize = 512;
/// Upstream: `index_weights.zig:17  pub const rope`.
pub const ROPE: usize = 64;
/// Upstream: `index_weights.zig:18  pub const rope_pairs`.
pub const ROPE_PAIRS: usize = ROPE / 2;

/// Exact op-for-op match to `(16^-0.5 * 128^-0.5)` in
/// HYV4FlashCompressedIndexer.
///
/// Upstream: `index_weights.zig:21  pub const head_weight_scale`.
pub const HEAD_WEIGHT_SCALE: f32 = 0.022_097_087;

/// The indexer geometry refusal (upstream `error.IndexGeometry`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexGeometry;

impl std::fmt::Display for IndexGeometry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("IndexGeometry")
    }
}

impl std::error::Error for IndexGeometry {}

/// Refuses any indexer geometry outside 16 heads of 128, 4:1 pooling, 512
/// groups, 64 roped dims, and 64-aligned inputs.
///
/// Upstream: `index_weights.zig:24  pub fn geometry`.
///
/// # Errors
/// [`IndexGeometry`].
pub fn geometry(c: &Fp8Config) -> Result<(), IndexGeometry> {
    if c.index_heads != HEADS
        || c.index_dim != DIM
        || c.index_ratio != RATIO
        || c.index_groups != GROUPS
    {
        return Err(IndexGeometry);
    }
    if c.indexed.rope != ROPE
        || c.q_lora % tensorfold_cuda::qmmf::GROUP != 0
        || c.hidden % tensorfold_cuda::qmmf::GROUP != 0
    {
        return Err(IndexGeometry);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `index_weights.zig:101` "head_weight_scale matches (16 * 128)^-0.5
    /// to 0 bits".
    #[test]
    fn head_weight_scale_matches_16_128_to_0_bits() {
        assert_eq!(HEAD_WEIGHT_SCALE.to_bits(), 0x3cb5_04f3);
        assert_eq!(1.0 / 16.0f32.sqrt() / 128.0f32.sqrt(), HEAD_WEIGHT_SCALE);
    }

    /// Mirrors `index_weights.zig:105` "indexer geometry admits Hy4-flash and
    /// refuses mismatched head or ratio sizes".
    #[test]
    fn indexer_geometry_admits_hy4_flash_and_refuses_mismatched_head_or_ratio_sizes() {
        let mut c = Fp8Config {
            index_heads: HEADS,
            index_dim: DIM,
            index_ratio: RATIO,
            index_groups: GROUPS,
            indexed: crate::fp8_config::Heads {
                count: 32,
                nope: 192,
                rope: ROPE,
                v: 256,
                theta: 1e7,
            },
            q_lora: 1024,
            hidden: 3072,
            ..Fp8Config::default()
        };
        geometry(&c).expect("admits");
        c.index_heads = 32;
        assert_eq!(geometry(&c), Err(IndexGeometry));
        c.index_heads = HEADS;
        c.index_ratio = 8;
        assert_eq!(geometry(&c), Err(IndexGeometry));
        c.index_ratio = RATIO;
        c.q_lora = 1000;
        assert_eq!(geometry(&c), Err(IndexGeometry));
    }
}
