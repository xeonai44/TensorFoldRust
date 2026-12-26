//! Idol's denoiser tensors (fp32 as stored): the blocks' linears to fp16 at
//! load as idol-sdk does, the rest fp32.
//!
//! Port of `zig/src/families/idol/weights.zig` (292 lines). The pure host side
//! is ported here: the map scale, the [hi | lo | hi] fp16 split, the deferred
//! linear-weight predicate and the per-block byte size. Gap: the Metal
//! checkpoint loader (`Weights`, `load`, `block`, `repo`, `Halves`) is not
//! ported.

use crate::config::{FFN, HEAD_DIM, HIDDEN, LAYERS, REFINERS, REPO_HIDDEN};
use crate::octree::{f16_bits_to_f32, f32_to_f16_bits};

const H: usize = HIDDEN;

/// One RePo layer's map count: the noise and context refiners' maps, then
/// the joint blocks'.
///
/// Upstream: `weights.zig:16  const repos`.
pub const REPOS: usize = 2 * REFINERS + LAYERS;

/// One RePo layer's packed [hi | lo | hi] fp16 maps in bytes.
///
/// Upstream: `weights.zig:17  const map_bytes`.
pub const MAP_BYTES: usize = 2 * REPO_HIDDEN * 3 * H * 2;

/// The checkpoint alignment of kept tensors (`checkpoint_metal.zig:41
/// const alignment`).
pub const ALIGNMENT: usize = 256;

/// The blocks' linear layer names.
///
/// Upstream: `weights.zig:65  const linears`.
pub const LINEARS: [&str; 4] = ["attn.qkv", "attn.out", "mlp.mlp.0", "mlp.mlp.2"];

/// The blocks' linear weights stay in the file: load reads each once into its
/// fp16 copy.
///
/// Upstream: `weights.zig:68  fn later`.
#[must_use]
pub fn later(name: &str, rank: usize) -> bool {
    if rank != 2 {
        return false;
    }
    let owned = name.starts_with("blocks.")
        || name.starts_with("noise_refiner.")
        || name.starts_with("context_refiner.");
    owned && name.ends_with(".weight")
}

/// `std.math.ilogb` of a finite positive f32: the exponent of its binary
/// significand.
fn ilogb(v: f32) -> i32 {
    let bits = v.abs().to_bits();
    let e = ((bits >> 23) & 0xff) as i32;
    if e != 0 {
        return e - 127;
    }
    // subnormal: normalise the mantissa
    let mut m = bits & 0x7f_ffff;
    let mut exp = -126i32;
    while m & 0x80_0000 == 0 {
        m <<= 1;
        exp -= 1;
    }
    exp
}

/// The power of two that puts a map's largest magnitude in [2^13, 2^14), so
/// its fp16 halves keep their bits.
///
/// Upstream: `weights.zig:20  fn mapScale`.
#[must_use]
pub fn map_scale(gate: &[f32], content: &[f32]) -> f32 {
    let mut most: f32 = 0.0;
    for &v in gate {
        most = most.max(v.abs());
    }
    for &v in content {
        most = most.max(v.abs());
    }
    if most == 0.0 || !most.is_finite() {
        return 1.0;
    }
    let e = 13 - ilogb(most);
    if !(-126..=127).contains(&e) {
        return if e > 127 { f32::INFINITY } else { 0.0 };
    }
    f32::from_bits(((e + 127) as u32) << 23)
}

/// Row `n` of a map as [hi | lo | hi] fp16 (as bit patterns) of `scale` times
/// its values.
///
/// Upstream: `weights.zig:29  fn split`.
///
/// # Panics
/// When `src.len() != HIDDEN` or `dst.len() != 3 * HIDDEN`.
pub fn split(src: &[f32], scale: f32, dst: &mut [u16]) {
    assert_eq!(src.len(), H);
    assert_eq!(dst.len(), 3 * H);
    for (i, &v) in src.iter().enumerate() {
        let x = v * scale;
        let hi = f32_to_f16_bits(x);
        dst[i] = hi;
        dst[H + i] = f32_to_f16_bits(x - f16_bits_to_f32(hi));
        dst[2 * H + i] = hi;
    }
}

/// The bytes a transformer block's fp16 linears, biases and gammas take,
/// 256-aligned.
///
/// Upstream: `weights.zig:130  const per_block`.
pub const PER_BLOCK: usize = {
    let mut n: usize = 0;
    let sizes = [
        3 * H * H,
        3 * H,
        H * H,
        H,
        FFN * H,
        FFN,
        H * FFN,
        H,
    ];
    let mut i = 0;
    while i < sizes.len() {
        n += (sizes[i] * 2).div_ceil(ALIGNMENT) * ALIGNMENT;
        i += 1;
    }
    n
};

// The head dimension is part of the map geometry's contract upstream
// (`weights.zig:10`); keep it referenced so a config change is noticed here.
const _: () = assert!(HEAD_DIM == 64);

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors weights.zig:269: a map's split halves sum back to its scaled
    /// values within fp32's rounding.
    #[test]
    fn a_maps_split_halves_sum_back_to_its_scaled_values_within_fp32s_rounding() {
        let mut src = [0.0f32; H];
        let mut state: u64 = 3;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        };
        for v in &mut src {
            *v = 0.05 * next();
        }
        let scale = map_scale(&src, &src);
        assert!(scale >= 1.0);
        let mut dst = [0u16; 3 * H];
        split(&src, scale, &mut dst);
        for (i, &v) in src.iter().enumerate() {
            let back = (f16_bits_to_f32(dst[i]) + f16_bits_to_f32(dst[H + i])) / scale;
            assert!((back - v).abs() <= v.abs() * 1e-6 + 1e-12);
            assert_eq!(dst[i], dst[2 * H + i]);
        }
    }

    /// Mirrors weights.zig:284: the blocks' linear weights, and only they,
    /// stay in the file for their fp16 copies.
    #[test]
    fn the_blocks_linear_weights_and_only_they_stay_in_the_file_for_their_fp16_copies() {
        assert!(later("blocks.3.attn.qkv.weight", 2));
        assert!(later("context_refiner.1.mlp.mlp.2.weight", 2));
        assert!(!later("blocks.3.attn.qkv.bias", 1));
        assert!(!later("blocks.3.attn.q_norm.gamma", 2));
        assert!(!later("context_refiner.0.norm1.weight", 1));
        assert!(!later("repo_layers.0.gate_map.weight", 2));
        assert!(!later("cond_embedder.weight", 2));
    }
}
