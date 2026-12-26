//! Idol's decoders' tensors (fp32 as stored): the blocks' linears to fp16 at
//! load as idol-sdk does, the rest fp32.
//!
//! Port of `zig/src/families/idol/decoder_weights.zig` (240 lines). The Metal
//! `Checkpoint`, `Halves` staging writer, `Weights` buffer and `load` are
//! device-only and left out of this host crate; the retained-in-file rule and
//! fp16 layout sizes are host-testable.

use crate::decoder_config as dc;

/// Kept tensors pack at this alignment (upstream `checkpoint_metal.zig:41`).
pub const ALIGNMENT: usize = 256;

const H: usize = dc::HIDDEN as usize;
const F: usize = dc::FFN as usize;

/// The blocks' linear weights stay in their files: load reads each once into
/// its fp16 copy.
///
/// Upstream: `decoder_weights.zig:33  fn later`.
#[must_use]
pub fn later(name: &str, rank: usize) -> bool {
    if rank != 2 {
        return false;
    }
    let owned = name.starts_with("oct.blocks.") || name.starts_with("gs.blocks.");
    owned && name.ends_with(".weight")
}

const fn sized(parts: &[usize]) -> usize {
    let mut n = 0usize;
    let mut i = 0;
    while i < parts.len() {
        n += crate::align_const(parts[i] * 2, ALIGNMENT);
        i += 1;
    }
    n
}

const CROSS_HALVES: [usize; 6] = [
    H * H,
    H,
    2 * H * dc::CONTEXT_CHANNELS as usize,
    2 * H,
    H * H,
    H,
];
const MLP_HALVES: [usize; 4] = [F * H, F, H * F, H];
const SELF_HALVES: [usize; 4] = [3 * H * H, 3 * H, H * H, H];
/// Upstream: `decoder_weights.zig:122  const octree_bytes`.
pub const OCTREE_BYTES: usize = sized(&CROSS_HALVES) + sized(&MLP_HALVES);
/// Upstream: `decoder_weights.zig:123  const gaussian_bytes`.
pub const GAUSSIAN_BYTES: usize = sized(&CROSS_HALVES) + sized(&MLP_HALVES) + sized(&SELF_HALVES);
/// Upstream: `decoder_weights.zig:124  const fp16_bytes`.
pub const FP16_BYTES: usize =
    dc::OCTREE_BLOCKS as usize * OCTREE_BYTES + dc::GS_BLOCKS as usize * GAUSSIAN_BYTES;

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors decoder_weights.zig:233: the blocks' linear weights, and only
    /// they, stay in their files for their fp16 copies.
    #[test]
    fn the_blocks_linear_weights_and_only_they_stay_in_their_files_for_their_fp16_copies() {
        assert!(later("oct.blocks.3.cross_attn.to_kv.weight", 2));
        assert!(later("gs.blocks.15.self_attn.to_qkv.weight", 2));
        assert!(!later("gs.blocks.0.cross_attn.q_rms_norm.gamma", 2));
        assert!(!later("gs.blocks.0.norm2.weight", 1));
        assert!(!later("gs.input_layer.weight", 2));
        assert!(!later("oct.adaLN_modulation.1.weight", 2));
    }

    /// Port-added: the fp16 layout is whole 256-byte slots for both decoders'
    /// blocks.
    #[test]
    fn the_fp16_layout_is_whole_256_byte_slots_for_both_decoders_blocks() {
        const {
            assert!(OCTREE_BYTES % ALIGNMENT == 0);
            assert!(GAUSSIAN_BYTES % ALIGNMENT == 0);
            assert!(FP16_BYTES % ALIGNMENT == 0);
            assert!(
                dc::OCTREE_BLOCKS as usize * OCTREE_BYTES + dc::GS_BLOCKS as usize * GAUSSIAN_BYTES
                    == FP16_BYTES
            );
            assert!(GAUSSIAN_BYTES > OCTREE_BYTES);
        }
    }
}
