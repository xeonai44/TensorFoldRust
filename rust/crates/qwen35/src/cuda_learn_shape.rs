//! The shapes the CUDA learning path is built for: the family's parsed config
//! (`cuda_geometry.zig`), held to the dense 27B's.
//!
//! Port of `zig/src/families/qwen3_5/cuda_learn_shape.zig` (88 lines), including
//! its inline walk at `:71`.

use crate::cuda_sm110::{Geometry as OwnedGeometry, Rope};

/// Upstream: `cuda_learn_shape.zig:5  pub const vocab`.
pub const VOCAB: usize = 248_320;
/// A DeltaNet key or value head's width.
///
/// Upstream: `cuda_learn_shape.zig:6  pub const linear_dim`.
pub const LINEAR_DIM: usize = 128;
/// Upstream: `cuda_learn_shape.zig:7  pub const conv_taps`.
pub const CONV_TAPS: usize = 4;
/// Upstream: `cuda_learn_shape.zig:8  pub const head_dim`.
pub const HEAD_DIM: usize = 256;
/// Upstream: `cuda_learn_shape.zig:9  pub const rotary_dim`.
pub const ROTARY_DIM: u64 = 64;
/// Upstream: `cuda_learn_shape.zig:10  pub const eps: f32`.
pub const EPS: f32 = 1e-6;
/// Upstream: `cuda_learn_shape.zig:11  pub const theta: f32`.
pub const THETA: f32 = 10_000_000.0;

/// Whether layer `index` is a DeltaNet layer: every fourth is attention.
///
/// Upstream: `cuda_learn_shape.zig:13  pub fn linear`.
#[must_use]
pub fn linear(index: usize) -> bool {
    index % 4 != 3
}

/// The widths a forward sizes its buffers by.
///
/// Upstream: `cuda_learn_shape.zig:18  pub const Geometry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    /// DeltaNet key (and query) heads.
    pub linear_k_heads: usize,
    /// DeltaNet value heads, each key head serving a run of them.
    pub linear_v_heads: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
}

impl Geometry {
    /// The DeltaNet input projection's row: queries, keys, then values.
    ///
    /// Upstream: `cuda_learn_shape.zig:28  pub fn convDim`.
    #[must_use]
    pub fn conv_dim(&self) -> usize {
        (2 * self.linear_k_heads + self.linear_v_heads) * LINEAR_DIM
    }

    /// Upstream: `cuda_learn_shape.zig:32  pub fn kInner`.
    #[must_use]
    pub fn k_inner(&self) -> usize {
        self.linear_k_heads * LINEAR_DIM
    }

    /// Upstream: `cuda_learn_shape.zig:35  pub fn vInner`.
    #[must_use]
    pub fn v_inner(&self) -> usize {
        self.linear_v_heads * LINEAR_DIM
    }

    /// Upstream: `cuda_learn_shape.zig:38  pub fn qInner`.
    #[must_use]
    pub fn q_inner(&self) -> usize {
        self.query_heads * HEAD_DIM
    }

    /// Upstream: `cuda_learn_shape.zig:41  pub fn kvInner`.
    #[must_use]
    pub fn kv_inner(&self) -> usize {
        self.kv_heads * HEAD_DIM
    }

    /// The widest row an activation buffer holds: the recurrence's values or
    /// the attention's heads.
    ///
    /// Upstream: `cuda_learn_shape.zig:44  pub fn inner`.
    #[must_use]
    pub fn inner(&self) -> usize {
        self.v_inner().max(self.q_inner())
    }

    /// One layer's recurrent state (fp32).
    ///
    /// Upstream: `cuda_learn_shape.zig:48  pub fn deltaBytes`.
    #[must_use]
    pub fn delta_bytes(&self) -> usize {
        self.linear_v_heads * LINEAR_DIM * LINEAR_DIM * 4
    }

    /// One layer's conv window (bf16).
    ///
    /// Upstream: `cuda_learn_shape.zig:52  pub fn convBytes`.
    #[must_use]
    pub fn conv_bytes(&self) -> usize {
        (CONV_TAPS - 1) * self.conv_dim() * 2
    }
}

/// Qwen3.8-27B, the one checkpoint shape the CUDA engine serves.
///
/// Upstream: `cuda_learn_shape.zig:57  pub const the_27b`.
pub const THE_27B: Geometry = Geometry {
    hidden: 5120,
    intermediate: 17408,
    layers: 64,
    linear_k_heads: 16,
    linear_v_heads: 48,
    query_heads: 24,
    kv_heads: 4,
};

/// This backward is qualified for the dense 27B geometry alone; serving keeps
/// its wider registry.
///
/// Upstream: `cuda_learn_shape.zig:60  pub fn from`.
///
/// # Errors
/// [`crate::Error::UnsupportedLearningGeometry`] for a different geometry,
/// vocab or epsilon; [`crate::Error::UnsupportedLearningFormat`] for routed
/// experts or any non-affine-4 width; [`crate::Error::QwenYarnNoLearner`] for
/// YaRN, whose forward (not backward) the attention ropes.
pub fn from(g: &OwnedGeometry) -> Result<Geometry, crate::Error> {
    let out = Geometry {
        hidden: g.hidden,
        intermediate: g.intermediate,
        layers: g.layers,
        linear_k_heads: g.k_heads,
        linear_v_heads: g.v_heads,
        query_heads: g.q_heads,
        kv_heads: g.kv_heads,
    };
    if out != THE_27B || g.vocab != VOCAB || g.eps != EPS {
        return Err(crate::Error::UnsupportedLearningGeometry);
    }
    if (0..g.layers).any(|i| g.linear[i] != linear(i)) {
        return Err(crate::Error::UnsupportedLearningGeometry);
    }
    if g.moe() || g.bits.embed != 4 || g.bits.head != 4 {
        return Err(crate::Error::UnsupportedLearningFormat);
    }
    if g.rope != Rope::Plain {
        return Err(crate::Error::QwenYarnNoLearner);
    }
    for row in &g.bits.proj[..g.layers] {
        for &bits in row {
            if bits != 4 {
                return Err(crate::Error::UnsupportedLearningFormat);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_sm110::{Geometry as Owned, Rope, Slot, Widths, Yarn};

    /// Mirrors `cuda_learn_shape.zig:71  test "Dense learning: learning admits
    /// the dense affine4 layout and refuses mixed widths and routed experts"`.
    #[test]
    fn dense_learning_admits_the_dense_affine4_layout_and_refuses_mixed_widths_and_routed_experts()
    {
        let mut g = Owned {
            hidden: 5120,
            intermediate: 17408,
            layers: 64,
            vocab: VOCAB,
            k_heads: 16,
            v_heads: 48,
            q_heads: 24,
            kv_heads: 4,
            eps: EPS,
            tied: false,
            context: 4096,
            linear: [false; 128],
            bits: Widths::default(),
            ..Owned::default()
        };
        for i in 0..g.layers {
            g.linear[i] = linear(i);
        }
        assert_eq!(Ok(THE_27B), from(&g));
        for slot in [Slot::Gate, Slot::Up, Slot::Down, Slot::Qkv, Slot::O] {
            g.bits.proj[1][slot as usize] = 6;
            assert_eq!(Err(crate::Error::UnsupportedLearningFormat), from(&g));
            g.bits.proj[1][slot as usize] = 4;
        }
        g.bits.embed = 8;
        assert_eq!(Err(crate::Error::UnsupportedLearningFormat), from(&g));
        g.bits.embed = 4;
        g.rope = Rope::Yarn(Yarn {
            factor: 4.0,
            trained: 262_144,
            table: [0.0; 33],
        });
        assert_eq!(Err(crate::Error::QwenYarnNoLearner), from(&g));
        g.rope = Rope::Plain;
        g.experts = 256;
        assert_eq!(Err(crate::Error::UnsupportedLearningFormat), from(&g));
    }

    /// Port-added: the DeltaNet layer pattern, the 27B widths and the geometry
    /// refusal for a non-27B config.
    #[test]
    fn port_added_layer_pattern_widths_and_geometry_refusals() {
        let flags: Vec<bool> = (0..8).map(linear).collect();
        assert_eq!(flags, [true, true, true, false, true, true, true, false]);
        assert_eq!(10_240, THE_27B.conv_dim());
        assert_eq!(2048, THE_27B.k_inner());
        assert_eq!(6144, THE_27B.v_inner());
        assert_eq!(6144, THE_27B.q_inner());
        assert_eq!(1024, THE_27B.kv_inner());
        assert_eq!(6144, THE_27B.inner());
        assert_eq!(48 * 128 * 128 * 4, THE_27B.delta_bytes());
        assert_eq!(3 * 10_240 * 2, THE_27B.conv_bytes());

        let mut g = Owned {
            hidden: 5120,
            intermediate: 17408,
            layers: 64,
            vocab: VOCAB,
            k_heads: 16,
            v_heads: 48,
            q_heads: 24,
            kv_heads: 4,
            eps: EPS,
            tied: false,
            context: 4096,
            linear: [false; 128],
            bits: Widths::default(),
            ..Owned::default()
        };
        for i in 0..g.layers {
            g.linear[i] = linear(i);
        }
        g.hidden = 2048;
        assert_eq!(Err(crate::Error::UnsupportedLearningGeometry), from(&g));
        g.hidden = 5120;
        g.vocab = 1;
        assert_eq!(Err(crate::Error::UnsupportedLearningGeometry), from(&g));
        g.vocab = VOCAB;
        g.eps = 1e-5;
        assert_eq!(Err(crate::Error::UnsupportedLearningGeometry), from(&g));
        g.eps = EPS;
        g.linear[0] = false;
        assert_eq!(Err(crate::Error::UnsupportedLearningGeometry), from(&g));
    }
}
