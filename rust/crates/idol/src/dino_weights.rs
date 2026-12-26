//! DINOv3 ViT-H+/16's tensors from timm's fp32 safetensors, each rounded to
//! bf16 at load as the SDK's dtype does.
//!
//! Port of `zig/src/families/idol/dino_weights.zig` (196 lines). The Metal
//! `Checkpoint`, staging buffer, threaded `Reader`/`Job` and `load` are
//! device-only and left out of this host crate; the bf16 layout arithmetic and
//! tensor descriptor tables are kept host-testable.

use crate::dino_config as cfg;

const W: usize = cfg::WIDTH;

/// Kept tensors pack at this alignment (upstream `checkpoint_metal.zig:41`).
pub const ALIGNMENT: usize = 256;

/// One tensor's place in the bf16 buffer: its name, the values it holds, and
/// where they go.
///
/// Upstream: `dino_weights.zig:36  const Part`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub name: String,
    pub shape: [usize; 2],
    pub at: usize,
}

/// Upstream: `dino_weights.zig:38  fn bytes`.
#[must_use]
pub const fn bytes(n: usize) -> usize {
    crate::align_const(n * 2, ALIGNMENT)
}

const fn sum_bytes(parts: &[usize]) -> usize {
    let mut n = 0usize;
    let mut i = 0;
    while i < parts.len() {
        n += bytes(parts[i]);
        i += 1;
    }
    n
}

/// Upstream: `dino_weights.zig:42  const per_block`.
pub const PER_BLOCK: usize = sum_bytes(&[
    3 * W * W,
    W * W,
    W,
    2 * cfg::FFN * W,
    2 * cfg::FFN,
    W * cfg::FFN,
    W,
    W,
    W,
    W,
    W,
    W,
    W,
]);

/// Upstream: `dino_weights.zig:47  const globals`.
pub const GLOBALS: usize =
    bytes(W * cfg::PATCH_K) + bytes(W) + bytes(cfg::PREFIX * W) + 2 * bytes(W) + bytes(3 * W);
/// Upstream: `dino_weights.zig:48  pub const total_bytes`.
pub const TOTAL_BYTES: usize = GLOBALS + cfg::LAYERS * PER_BLOCK;

/// The tensors outside the blocks, in `Reader.put`'s order.
///
/// Upstream: `dino_weights.zig:167  const head = [_]Part{ ... }`.
#[must_use]
pub fn head_parts() -> [Part; 6] {
    let patch = 0usize;
    let patch_b = bytes(W * cfg::PATCH_K);
    let prefix = patch_b + bytes(W);
    let norm = prefix + bytes(cfg::PREFIX * W);
    let norm_b = norm + bytes(W);
    [
        Part {
            name: "patch_embed.proj.weight".to_string(),
            shape: [W, cfg::PATCH_K],
            at: patch,
        },
        Part {
            name: "patch_embed.proj.bias".to_string(),
            shape: [W, 1],
            at: patch_b,
        },
        Part {
            name: "cls_token".to_string(),
            shape: [1, W],
            at: prefix,
        },
        Part {
            name: "reg_token".to_string(),
            shape: [1, (cfg::PREFIX - 1) * W],
            at: prefix + W * 2,
        },
        Part {
            name: "norm.weight".to_string(),
            shape: [W, 1],
            at: norm,
        },
        Part {
            name: "norm.bias".to_string(),
            shape: [W, 1],
            at: norm_b,
        },
    ]
}

/// Block `i`'s 15 tensors' parts at `base` (gate's rows then up's rows make
/// fc1).
///
/// Upstream: `dino_weights.zig:80  fn blockAt`'s descriptor `list`.
#[must_use]
pub fn block_parts(i: usize, base: usize) -> [Part; 15] {
    let qkv = base;
    let proj = qkv + bytes(3 * W * W);
    let proj_b = proj + bytes(W * W);
    let fc1 = proj_b + bytes(W);
    let fc1_b = fc1 + bytes(2 * cfg::FFN * W);
    let fc2 = fc1_b + bytes(2 * cfg::FFN);
    let fc2_b = fc2 + bytes(W * cfg::FFN);
    let norm1 = fc2_b + bytes(W);
    let norm1_b = norm1 + bytes(W);
    let norm2 = norm1_b + bytes(W);
    let norm2_b = norm2 + bytes(W);
    let gamma1 = norm2_b + bytes(W);
    let gamma2 = gamma1 + bytes(W);
    assert!(gamma2 + bytes(W) - base == PER_BLOCK);
    let part = |leaf: &str, shape: [usize; 2], at: usize| Part {
        name: format!("blocks.{i}.{leaf}"),
        shape,
        at,
    };
    [
        part("attn.qkv.weight", [3 * W, W], qkv),
        part("attn.proj.weight", [W, W], proj),
        part("attn.proj.bias", [W, 1], proj_b),
        part("mlp.fc1_g.weight", [cfg::FFN, W], fc1),
        part("mlp.fc1_x.weight", [cfg::FFN, W], fc1 + cfg::FFN * W * 2),
        part("mlp.fc1_g.bias", [cfg::FFN, 1], fc1_b),
        part("mlp.fc1_x.bias", [cfg::FFN, 1], fc1_b + cfg::FFN * 2),
        part("mlp.fc2.weight", [W, cfg::FFN], fc2),
        part("mlp.fc2.bias", [W, 1], fc2_b),
        part("norm1.weight", [W, 1], norm1),
        part("norm1.bias", [W, 1], norm1_b),
        part("norm2.weight", [W, 1], norm2),
        part("norm2.bias", [W, 1], norm2_b),
        part("gamma_1", [W, 1], gamma1),
        part("gamma_2", [W, 1], gamma2),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors dino_weights.zig:192: the bf16 layout: every part 256-aligned,
    /// the whole under one Metal buffer. Port-added: checks the descriptor
    /// tables fit those offsets.
    #[test]
    fn the_bf16_layout_every_part_256_aligned_the_whole_under_one_metal_buffer() {
        const {
            assert!(TOTAL_BYTES < (1usize << 31));
        }
        assert_eq!(0, PER_BLOCK % ALIGNMENT);
        assert_eq!(0, GLOBALS % ALIGNMENT);
        let head = head_parts();
        assert_eq!(6, head.len());
        for p in &head {
            assert_eq!(0, p.at % ALIGNMENT, "{}", p.name);
        }
        let blocks = block_parts(3, GLOBALS + 3 * PER_BLOCK);
        assert_eq!(15, blocks.len());
        assert_eq!("blocks.3.attn.qkv.weight", blocks[0].name);
        assert_eq!("blocks.3.gamma_2", blocks[14].name);
        assert_eq!(GLOBALS + 4 * PER_BLOCK, blocks[14].at + bytes(W));
        let expected: usize = head
            .iter()
            .map(|p| {
                let (a, b) = (p.shape[0], p.shape[1]);
                bytes(a * b)
            })
            .sum();
        assert_eq!(GLOBALS - bytes(3 * W), expected);
    }
}
