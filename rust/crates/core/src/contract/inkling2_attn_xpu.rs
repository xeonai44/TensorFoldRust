//! Xe2's chain for Inkling 2's float64 attention reference, and the clip's NaN rule of the card's fmin.
//!
//! Port of `zig/src/core/contract/inkling2_attn_xpu.zig` (22 lines).

use crate::contract::inkling2_attn_ref::{Chain, Fold};

/// Xe2's DPAS counted as CUDA's mma, over the baseline's chunks: 256 keys global, 128 sliding, folded in order.
///
/// Upstream: `inkling2_attn_xpu.zig:6  pub const chain`.
pub const CHAIN: Chain = Chain {
    dot: 8.0 * 17.0,
    tile: 4.0 * 17.0 + 1.0,
    unit: 1.0 / 8_388_608.0, // 2^-23
    fold: Fold {
        global_tiles: 4.0,
        global_subs: 0.0,
        global_chunk: 256,
        sliding_tiles: 2.0,
        sliding_chunks: 9.0,
    },
};

/// Upstream's spelling `chain`.
#[allow(non_upper_case_globals)]
pub const chain: Chain = CHAIN;

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `inkling2_attn_xpu.zig:15` test "the XPU chain folds 256-key global chunks".
    #[test]
    fn the_xpu_chain_folds_256_key_global_chunks() {
        assert_eq!(CHAIN.fold.global_chunk, 256);
    }

    /// Mirrors `inkling2_attn_xpu.zig:19` test "the prep model's f32 clip is `@min(thr / norm, 1)`:
    /// a NaN norm gives 1 there too, as OpenCL's fmin does".
    #[test]
    fn the_prep_model_f32_clip_maps_nan_norm_to_one() {
        let mut nan_norm: f32 = f32::NAN;
        nan_norm = 0.5 / nan_norm;
        assert_eq!(nan_norm.min(1.0), 1.0);
    }
}
