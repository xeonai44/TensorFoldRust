//! The checkpoint weights' host byte accounting before the device upload:
//! packed projection tiles, routed expert tables, the whole arena and the
//! staging buffer each projection is packed from.
//!
//! Port of the pure host sizing half of
//! `zig/src/families/qwen3_5/cuda_weights.zig` (lines 1-121 of 565: the
//! `packedBytes`/`rawBytes`/`routedBytes`/`total`/`totalWithoutEmbedding`/
//! `stageBytes` arithmetic). The engine arena upload, staging, packing,
//! checkpoint readers and device loaders stay with the unported CUDA engine.
//!
//! Labelled adaptations: `Affine4`/`AffineN` layout arithmetic is written
//! here from `zig/src/cuda/qlinear.zig:29-49` (`layout`/`servedBits`/
//! `rowBits`), and `Affine4Experts`/`Affine3Experts` byte formulas from
//! `zig/src/cuda/experts.zig:246-253` and `zig/src/cuda/experts3.zig:141-153`,
//! because the Rust cuda crate's host port does not carry those device
//! structs yet.

use crate::cuda_modelopt::{
    packed_bytes as modelopt_packed_bytes, raw_bytes as modelopt_raw_bytes,
};
use crate::cuda_modelopt_experts;
use crate::cuda_sm110::{Arith, DK, Geometry, HEAD_DIM, Slot, TAPS};
use crate::loop_weights::{self, aligned};

/// The width an MLX code of `bits` is served at (`qlinear.zig:52 servedBits`).
fn served_bits(bits: u8) -> u8 {
    if bits == 7 { 8 } else { bits }
}

/// The width the embed kernels read a row of `bits` codes at
/// (`qlinear.zig:57 rowBits`).
fn row_bits(bits: u8) -> u8 {
    if bits <= 4 { 4 } else { 8 }
}

/// `Affine4.layout` (`qlinear.zig:29`): rows padded to 128, then the words'
/// and scales'/biases' bytes.
fn affine4_layout(n: usize, k: usize) -> (usize, usize) {
    let npad = n.div_ceil(128) * 128;
    (npad * k / 2, k / 64 * npad * 2)
}

/// `AffineN.layout` (`qlinear.zig:45`): the same padding and tables at `bits`
/// codes a weight.
fn affine_n_layout(n: usize, k: usize, bits: u8) -> (usize, usize) {
    let npad = n.div_ceil(128) * 128;
    (npad * k * usize::from(bits) / 8, k / 64 * npad * 2)
}

/// `Affine4Experts.bytes` (`experts.zig:246`): `[E][n/32][k/64][288]` int32.
pub(crate) fn affine4_experts_bytes(count: usize, n: usize, k: usize) -> usize {
    count * (n / 32) * (k / 64) * 288 * 4
}

/// `Affine4Experts.pairBytes` (`experts.zig:251`): gate and up interleaved.
fn affine4_pair_bytes(count: usize, n: usize, k: usize) -> usize {
    2 * affine4_experts_bytes(count, n, k)
}

/// `Affine3Experts.bytes` (`experts3.zig:146`): `[E][n/32][k/64][224]` int32
/// (`words = 224`, `experts3.zig:35`).
pub(crate) fn affine3_experts_bytes(count: usize, n: usize, k: usize) -> usize {
    count * (n / 32) * (k / 64) * 224 * 4
}

/// `Affine3Experts.pairBytes` (`experts3.zig:151`).
fn affine3_pair_bytes(count: usize, n: usize, k: usize) -> usize {
    2 * affine3_experts_bytes(count, n, k)
}

/// The packed tiles' bytes of an n-by-k projection of `bits` codes
/// (`cuda_weights.zig:20 packedBytes`).
///
/// # Panics
/// Only through the ported callers of `modelopt::packed_bytes`; here no panic
/// for any `bits` (`0` bits yields zero words).
#[must_use]
pub fn packed_bytes(n: usize, k: usize, bits: u8) -> usize {
    if served_bits(bits) == 4 {
        let (words, scales) = affine4_layout(n, k);
        return aligned(words) + 2 * aligned(scales);
    }
    let (words, scales) = affine_n_layout(n, k, served_bits(bits));
    aligned(words) + 2 * aligned(scales)
}

/// The checkpoint's own bytes of an n-by-k projection of `bits` codes:
/// words, then its scales and biases (`cuda_weights.zig:31 rawBytes`).
#[must_use]
pub fn raw_bytes(n: usize, k: usize, bits: u8) -> usize {
    n * k * usize::from(bits) / 8 + 2 * (n * k / 64 * 2)
}

/// A slot's output and input widths (`cuda_weights.zig:38 shape`).
fn shape(g: &Geometry, slot: Slot) -> [usize; 2] {
    g.projection_shape(slot)
}

/// The slots layer `i` loads: a dense MLP's (routed experts load apart) and
/// its mixer's (`cuda_weights.zig:43 slots`).
fn slots(g: &Geometry, i: usize) -> &'static [Slot] {
    if g.moe() {
        return if g.linear[i] {
            &[Slot::Qkv, Slot::Z, Slot::A, Slot::B, Slot::Out]
        } else {
            &[Slot::Q, Slot::K, Slot::V, Slot::O]
        };
    }
    if g.linear[i] {
        &[
            Slot::Gate,
            Slot::Up,
            Slot::Down,
            Slot::Qkv,
            Slot::Z,
            Slot::A,
            Slot::B,
            Slot::Out,
        ]
    } else {
        &[
            Slot::Gate,
            Slot::Up,
            Slot::Down,
            Slot::Q,
            Slot::K,
            Slot::V,
            Slot::O,
        ]
    }
}

/// The token embedding as the embed kernels read it: MLX rows at the width it
/// is served (4 or 8 bits) (`cuda_weights.zig:51 embedBytes`).
fn embed_bytes(g: &Geometry) -> usize {
    aligned(g.vocab * g.hidden * usize::from(row_bits(g.bits.embed)) / 8)
        + 2 * aligned(g.vocab * g.hidden / 64 * 2)
}

/// A layer's routed experts' device bytes: pair table, down table, router rows
/// (3-bit: the shared tables apart) (`cuda_weights.zig:56 routedBytes`).
#[must_use]
pub fn routed_bytes(experts: usize, intermediate: usize, hidden: usize, bits: u8) -> usize {
    let rows = aligned((experts + 1) * hidden * 2);
    if bits == 3 {
        return aligned(affine3_pair_bytes(experts, intermediate, hidden))
            + aligned(affine3_experts_bytes(experts, hidden, intermediate))
            + aligned(affine4_pair_bytes(1, intermediate, hidden))
            + aligned(affine4_experts_bytes(1, hidden, intermediate))
            + rows;
    }
    aligned(affine4_pair_bytes(experts + 1, intermediate, hidden))
        + aligned(affine4_experts_bytes(experts + 1, hidden, intermediate))
        + rows
}

/// Experts a 3-bit pack takes at once: its widened words and their 4-bit
/// blocks sit in the stage beside the raw parts (`cuda_weights.zig:64`).
const CHUNK3: usize = crate::cuda_expert_pack::LIMIT;

/// The checkpoint's bytes of `count` experts' n-by-k 3-bit projection, then
/// the scratch a chunk of them packs through (`cuda_weights.zig:68 raw3Bytes`).
fn raw3_bytes(count: usize, n: usize, k: usize) -> usize {
    // Affine3Experts.scratchBytes (`experts3.zig:141`): widened words, then
    // their 4-bit blocks.
    let scratch = (CHUNK3 * n * k / 2, affine4_experts_bytes(CHUNK3, n, k));
    aligned(count * (n * k * 3 / 8 + 2 * (n * k / 64 * 2))) + aligned(scratch.0) + scratch.1
}

/// What `load` takes from the arena: every packed projection and vector, each
/// allocation aligned (`cuda_weights.zig:72 total`).
#[must_use]
pub fn total(g: &Geometry) -> usize {
    let mo = g.kinds.modelopt;
    let mut t: usize = 0;
    if g.embeds {
        t += if mo {
            aligned(g.vocab * g.hidden * 2)
        } else {
            embed_bytes(g)
        };
    }
    if g.heads {
        t += if mo {
            modelopt_packed_bytes(g.vocab, g.hidden, g.kinds.head)
        } else {
            packed_bytes(g.vocab, g.hidden, g.bits.head)
        };
    }
    if g.heads {
        t += aligned(g.hidden * 2); // the final norm
    }
    for i in g.first..g.first + g.layers {
        t += loop_weights::bytes(g, i);
        t += 2 * aligned(g.hidden * 2);
        if g.moe() {
            t += if mo {
                cuda_modelopt_experts::routed_bytes(g)
            } else {
                routed_bytes(g.experts, g.intermediate, g.hidden, g.expert_bits)
            };
        }
        for &slot in slots(g, i) {
            let nk = shape(g, slot);
            t += if mo {
                modelopt_packed_bytes(nk[0], nk[1], g.kinds.of(i, slot))
            } else {
                packed_bytes(nk[0], nk[1], g.bits.of(i, slot))
            };
        }
        if g.linear[i] {
            t += aligned(g.conv_width() * TAPS * 2)
                + aligned(DK * 2)
                + aligned(g.v_heads * 4)
                + aligned(g.v_heads * if g.arith == Arith::SenseNova { 4 } else { 2 });
        } else {
            t += 2 * aligned(HEAD_DIM * 2);
        }
    }
    t
}

/// The weights' device bytes when their token embedding rows live in mapped
/// host memory (`cuda_weights.zig:96 totalWithoutEmbedding`).
#[must_use]
pub fn total_without_embedding(g: &Geometry) -> usize {
    if !g.embeds {
        return total(g);
    }
    let embed = if g.kinds.modelopt {
        aligned(g.vocab * g.hidden * 2)
    } else {
        embed_bytes(g)
    };
    total(g) - embed
}

/// The largest projection's bytes as stored: the staging buffer the load packs
/// each one from (and widens through) (`cuda_weights.zig:103 stageBytes`).
#[must_use]
pub fn stage_bytes(g: &Geometry) -> usize {
    if g.kinds.modelopt {
        let mut raw = modelopt_raw_bytes(g.vocab, g.hidden, g.kinds.head);
        for i in g.first..g.first + g.layers {
            for &slot in slots(g, i) {
                let nk = shape(g, slot);
                raw = raw.max(modelopt_raw_bytes(nk[0], nk[1], g.kinds.of(i, slot)));
            }
        }
        return if g.moe() {
            raw.max(cuda_modelopt_experts::stage_bytes(g))
        } else {
            raw
        };
    }
    let mut most = if g.heads {
        raw_bytes(g.vocab, g.hidden, g.bits.head)
    } else {
        0
    };
    if g.embeds && row_bits(g.bits.embed) != g.bits.embed {
        most = most.max(raw_bytes(g.vocab, g.hidden, g.bits.embed));
    }
    for i in g.first..g.first + g.layers {
        for &slot in slots(g, i) {
            let nk = shape(g, slot);
            most = most.max(raw_bytes(nk[0], nk[1], g.bits.of(i, slot)));
        }
    }
    if g.moe() {
        most = most.max(
            raw_bytes(g.experts * g.intermediate, g.hidden, 4).max(raw_bytes(
                g.experts * g.hidden,
                g.intermediate,
                4,
            )),
        );
    }
    if g.moe() && g.expert_bits == 3 {
        most = most.max(
            raw3_bytes(g.experts, g.intermediate, g.hidden).max(raw3_bytes(
                g.experts,
                g.hidden,
                g.intermediate,
            )),
        );
    }
    most
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_sm110::{Kind, Kinds, Widths};

    /// Mirrors `cuda_weights.zig:452  test "a uniform 4-bit checkpoint keeps its sizes; other modules take their own width"`.
    #[test]
    fn a_uniform_4_bit_checkpoint_keeps_its_sizes_and_modules_take_their_own_width() {
        let mut linear = [false; 128];
        linear[0] = true;
        let mut g = Geometry {
            hidden: 2048,
            intermediate: 6144,
            layers: 2,
            vocab: 248320,
            k_heads: 16,
            v_heads: 16,
            q_heads: 8,
            kv_heads: 2,
            eps: 1e-6,
            tied: true,
            context: 4096,
            linear,
            ..Geometry::default()
        };
        let uniform = total(&g);
        assert_eq!(raw_bytes(g.vocab, g.hidden, 4), stage_bytes(&g));
        g.bits.proj[1][Slot::Down as usize] = 8;
        let nk = shape(&g, Slot::Down);
        assert_eq!(
            uniform - packed_bytes(nk[0], nk[1], 4) + packed_bytes(nk[0], nk[1], 8),
            total(&g)
        );
        g.bits.proj[1][Slot::Down as usize] = 3; // on 3-bit tiles: 3 bits a weight
        assert_eq!(
            uniform - packed_bytes(nk[0], nk[1], 4) + packed_bytes(nk[0], nk[1], 3),
            total(&g)
        );
        assert!(packed_bytes(nk[0], nk[1], 3) < packed_bytes(nk[0], nk[1], 4));
        g.bits.proj[1][Slot::Down as usize] = 4;
        g.bits.embed = 6;
        g.bits.head = 6;
        assert!(total(&g) > uniform);
        assert_eq!(raw_bytes(g.vocab, g.hidden, 6), stage_bytes(&g));
    }

    /// Mirrors `cuda_weights.zig:472  test "a mapped ModelOpt BF16 embedding subtracts exactly its aligned arena allocation"`.
    #[test]
    fn a_mapped_modelopt_bf16_embedding_subtracts_exactly_its_aligned_arena_allocation() {
        let mut g = Geometry {
            hidden: 64,
            intermediate: 128,
            layers: 0,
            vocab: 128,
            k_heads: 1,
            v_heads: 1,
            q_heads: 1,
            kv_heads: 1,
            eps: 1e-6,
            tied: false,
            context: 128,
            linear: [false; 128],
            kinds: Kinds {
                modelopt: true,
                head: Kind::Bf16,
                ..Kinds::default()
            },
            ..Geometry::default()
        };
        let with_embedding = total(&g);
        let embed_bytes = aligned(g.vocab * g.hidden * 2);
        assert_eq!(embed_bytes, with_embedding - total_without_embedding(&g));
        g.embeds = false;
        assert_eq!(total(&g), total_without_embedding(&g));
    }

    /// Mirrors `cuda_weights.zig:481  test "Qwen stage: a pipeline's stages load one engine's weights between them, the embedding and the head once"`.
    #[test]
    fn qwen_stage_weights_split_between_stages_embedding_and_head_once() {
        let mut linear = [false; 128];
        for (i, v) in linear.iter_mut().enumerate().take(8) {
            *v = i % 4 != 3;
        }
        let g = Geometry {
            hidden: 2048,
            intermediate: 6144,
            layers: 8,
            vocab: 248320,
            k_heads: 16,
            v_heads: 16,
            q_heads: 8,
            kv_heads: 2,
            eps: 1e-6,
            tied: true,
            context: 4096,
            linear,
            bits: Widths::default(),
            kinds: Kinds::default(),
            ..Geometry::default()
        };
        let a = g.stage(0, 3, true).unwrap();
        let b = g.stage(3, 8, false).unwrap();
        assert_eq!(total(&g), total(&a) + total(&b));
        assert_eq!(g.state_bytes(), a.state_bytes() + b.state_bytes());
        assert_eq!(
            g.kv_bytes(64, false),
            a.kv_bytes(64, false) + b.kv_bytes(64, false)
        );
        assert!(a.embeds && !b.embeds && !b.heads && b.model().layers == 8 && b.deltas() == 3);
        assert_eq!(
            g.stage(3, 9, false).map(|_| ()),
            Err(crate::Error::BadStageRange)
        );
        assert_eq!(
            b.stage(0, 1, false).map(|_| ()),
            Err(crate::Error::BadStageRange)
        );
    }

    /// Port-added: the expert table, 3-bit staging and routed helpers agree
    /// with the ModelOpt layer accounting and the raw bit sizes.
    #[test]
    fn routed_and_raw_expert_bytes_and_bit_widths() {
        // Affine4Experts.bytes/formula (experts.zig:246): 2 experts of 512x2048
        assert_eq!(affine4_experts_bytes(2, 512, 2048), 2 * 16 * 32 * 288 * 4);
        assert_eq!(
            affine4_pair_bytes(2, 512, 2048),
            2 * affine4_experts_bytes(2, 512, 2048)
        );
        assert_eq!(affine3_experts_bytes(2, 512, 2048), 2 * 16 * 32 * 224 * 4);
        assert_eq!(
            affine3_pair_bytes(2, 512, 2048),
            2 * affine3_experts_bytes(2, 512, 2048)
        );
        // rawBytes: 4-bit words plus BF16 scales and biases
        assert_eq!(
            raw_bytes(64, 128, 4),
            64 * 128 / 2 + 2 * (64 * 128 / 64 * 2)
        );
        assert_eq!(raw_bytes(64, 128, 8), 64 * 128 + 2 * (64 * 128 / 64 * 2));
        // routed devices: 4-bit (E+1 tables) and 3-bit (E tables + shared 4-bit)
        let rows = aligned((8 + 1) * 128 * 2);
        let r4 = aligned(affine4_pair_bytes(9, 256, 128))
            + aligned(affine4_experts_bytes(9, 128, 256))
            + rows;
        assert_eq!(routed_bytes(8, 256, 128, 4), r4);
        let r3 = aligned(affine3_pair_bytes(8, 256, 128))
            + aligned(affine3_experts_bytes(8, 128, 256))
            + aligned(affine4_pair_bytes(1, 256, 128))
            + aligned(affine4_experts_bytes(1, 128, 256))
            + rows;
        assert_eq!(routed_bytes(8, 256, 128, 3), r3);
        // raw3Bytes: the aligned raw projection plus chunk-32 scratch.
        let raw = aligned(2 * (64 * 128 * 3 / 8 + 2 * (64 * 128 / 64 * 2)))
            + aligned(32 * 64 * 128 / 2)
            + affine4_experts_bytes(32, 64, 128);
        assert_eq!(raw3_bytes(2, 64, 128), raw);
    }
}
