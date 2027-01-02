//! SenseNova router ownership and text tensor selection.
//!
//! Port of `zig/src/families/qwen3_5/loop_weights.zig` (52 lines): the host
//! selection and byte rules, plus the checkpoint-backed FP32 router loader
//! over [`crate::table::Table`].

use tensorfold_safetensors::{DType, Tensor};

use crate::cuda_sm110::Geometry;
use crate::table::Table;

/// The four FP32 mHC router tensors' arena offsets (upstream
/// `loop_weights.zig:7  pub const Routers`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Routers {
    pub attn_weight: u64,
    pub attn_bias: u64,
    pub ffn_weight: u64,
    pub ffn_bias: u64,
}

/// Where a router load places its bytes: the engine or a drafter's arena
/// (upstream's `e.alloc` / `e.arena.upload` pair).
pub trait RouterArena {
    fn hidden(&self) -> usize;
    /// Reserve `bytes` in the arena and return their address/offset.
    ///
    /// # Errors
    /// The arena's own refusal.
    fn alloc(&mut self, bytes: usize) -> Result<u64, crate::Error>;
    /// Copy `bytes` to `at` in the arena.
    ///
    /// # Errors
    /// The arena's own refusal.
    fn upload(&mut self, at: u64, bytes: &[u8]) -> Result<(), crate::Error>;
}

/// 256-byte arena alignment (`cuda_scratch.zig:15  pub fn aligned`).
#[must_use]
pub fn aligned(n: usize) -> usize {
    (n + 255) & !255
}

/// Whether physical layer `i` owns a SenseNova mHC router.
///
/// Upstream: `loop_weights.zig:8  pub fn active`.
#[must_use]
pub fn active(g: &Geometry, i: usize) -> bool {
    let Some(c) = g.loop_ else {
        return false;
    };
    let Some(m) = c.mhc else {
        return false;
    };
    i >= m.start && i < m.end
}

/// Bytes of layer `i`'s mHC router weights, or 0 when inactive.
///
/// Upstream: `loop_weights.zig:14  pub fn bytes`.
#[must_use]
pub fn bytes(g: &Geometry, i: usize) -> usize {
    if !active(g, i) {
        return 0;
    }
    2 * (aligned(8 * 2 * g.hidden * 4) + aligned(8 * 4))
}

/// Whether the text loader reads tensor `name` from this geometry.
///
/// Upstream: `loop_weights.zig:30  pub fn loaded`.
/// Load physical layer `prefix`'s four FP32 mHC router tensors into `e`.
///
/// Upstream: `loop_weights.zig:22  pub fn load`.
///
/// # Errors
/// [`crate::Error::UnexpectedQwenTensor`] for a missing or wrongly shaped
/// tensor, or the arena's own refusal from [`RouterArena`].
pub fn load<E: RouterArena>(e: &mut E, ck: &Table, prefix: &str) -> Result<Routers, crate::Error> {
    let shape = [8, 2 * e.hidden()];
    Ok(Routers {
        attn_weight: put_router(e, ck, &format!("{prefix}mhc_attn.weight"), &shape)?,
        attn_bias: put_router(e, ck, &format!("{prefix}mhc_attn.bias"), &[8])?,
        ffn_weight: put_router(e, ck, &format!("{prefix}mhc_ffn.weight"), &shape)?,
        ffn_bias: put_router(e, ck, &format!("{prefix}mhc_ffn.bias"), &[8])?,
    })
}

fn put_router<E: RouterArena>(
    e: &mut E,
    ck: &Table,
    key: &str,
    shape: &[usize],
) -> Result<u64, crate::Error> {
    let t = ck
        .get(key)
        .map_err(|_| crate::Error::UnexpectedQwenTensor)?;
    if !t.is(DType::F32, shape) {
        return Err(crate::Error::UnexpectedQwenTensor);
    }
    let at = e.alloc(t.data.len())?;
    e.upload(at, t.data)?;
    Ok(at)
}

#[must_use]
pub fn loaded(g: &Geometry, name: &str) -> bool {
    if name == "lm_head.weight"
        || name == "model.language_model.embed_tokens.weight"
        || name == "model.language_model.norm.weight"
    {
        return true;
    }
    let Some(rest) = name.strip_prefix("model.language_model.layers.") else {
        return false;
    };
    let Some(dot) = rest.find('.') else {
        return false;
    };
    let Ok(i) = rest[..dot].parse::<usize>() else {
        return false;
    };
    if i >= g.layers {
        return false;
    }
    let suffix = &rest[dot + 1..];
    const COMMON: [&str; 5] = [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    ];
    const DELTA: [&str; 9] = [
        "linear_attn.A_log",
        "linear_attn.dt_bias",
        "linear_attn.conv1d.weight",
        "linear_attn.norm.weight",
        "linear_attn.in_proj_qkv.weight",
        "linear_attn.in_proj_z.weight",
        "linear_attn.in_proj_a.weight",
        "linear_attn.in_proj_b.weight",
        "linear_attn.out_proj.weight",
    ];
    const ATTN: [&str; 6] = [
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    ];
    const MHC: [&str; 4] = [
        "mhc_attn.weight",
        "mhc_attn.bias",
        "mhc_ffn.weight",
        "mhc_ffn.bias",
    ];
    if COMMON.contains(&suffix) {
        return true;
    }
    let mixer: &[&str] = if g.linear[i] { &DELTA } else { &ATTN };
    if mixer.contains(&suffix) {
        return true;
    }
    active(g, i) && MHC.contains(&suffix)
}

/// SenseNova's FP32 `dt_bias`, retained bit for bit.
///
/// Upstream: `loop_weights.zig:50  pub fn dtBiasBytes`.
///
/// # Errors
/// [`crate::Error::UnexpectedQwenTensor`] unless F32 `[n]`.
pub fn dt_bias_bytes<'a>(t: &'a Tensor<'a>, n: usize) -> Result<&'a [u8], crate::Error> {
    if t.dtype != DType::F32 || t.shape != [n] {
        return Err(crate::Error::UnexpectedQwenTensor);
    }
    Ok(t.data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_sm110::{Arith, Kinds, Rope, Widths};
    use crate::loop_config;

    fn geometry(loop_: Option<loop_config::Config>) -> Geometry {
        let mut linear = [false; 128];
        for (i, v) in linear.iter_mut().enumerate().take(32) {
            *v = i % 4 != 3;
        }
        Geometry {
            hidden: 4096,
            intermediate: 12288,
            layers: 32,
            vocab: 248320,
            k_heads: 16,
            v_heads: 32,
            q_heads: 16,
            kv_heads: 4,
            eps: 1e-6,
            tied: false,
            context: 262144,
            rope_plain: true,
            rope: Rope::Plain,
            linear,
            arith: Arith::Qwen,
            bits: Widths::default(),
            kinds: Kinds::default(),
            loop_,
            ..Geometry::default()
        }
    }

    /// Mirrors the tensor-name expectations of
    /// `loop_geometry_test.zig:95  test "SenseNova loop: geometry counts executions and keeps physical weights"`.
    #[test]
    fn text_selection_keeps_physical_weights_and_mhc_routers_only_inside_the_window() {
        let lp = loop_config::Config {
            start: 4,
            end: 28,
            count: 2,
            mhc: Some(loop_config::Mhc {
                start: 4,
                end: 28,
                streams: 2,
                iterations: 20,
                fixed_identity: false,
                pre_scale: 1.0,
            }),
        };
        let g = geometry(Some(lp));
        assert!(loaded(&g, "lm_head.weight"));
        assert!(loaded(&g, "model.language_model.layers.4.mhc_attn.weight"));
        assert!(!loaded(&g, "model.language_model.layers.3.mhc_attn.weight"));
        assert!(!loaded(&g, "model.language_model.loop_gate.logits"));
        assert!(!loaded(&g, "model.visual.blocks.0.weight"));
        assert!(!loaded(&g, "mtp.fc.weight"));
    }

    /// Mirrors the stored-bits expectation of
    /// `loop_geometry_test.zig:274  test "SenseNova loop: F32 delta bias retains stored bits"`.
    #[test]
    fn f32_delta_bias_retains_stored_bits() {
        let bits = [
            0x3f808000u32,
            0x3f818001,
            0xbf808001,
            0x3f807fff,
            0x3f808001,
        ];
        let mut bytes = Vec::new();
        for b in bits {
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        let shape = [5usize];
        let tensor = Tensor {
            dtype: DType::F32,
            shape: &shape,
            data: &bytes,
        };
        let stored = dt_bias_bytes(&tensor, bits.len()).expect("stored bits");
        assert_eq!(&bytes, stored);
        let wrong = Tensor {
            dtype: DType::BF16,
            ..tensor
        };
        assert_eq!(
            dt_bias_bytes(&wrong, bits.len()),
            Err(crate::Error::UnexpectedQwenTensor)
        );
        let short_shape = [4usize];
        let wrong = Tensor {
            shape: &short_shape,
            ..tensor
        };
        assert_eq!(
            dt_bias_bytes(&wrong, bits.len()),
            Err(crate::Error::UnexpectedQwenTensor)
        );
    }

    /// Mirrors `loop_weights.zig`'s router byte rule; port-added check of the
    /// aligned pair of router matrices.
    #[test]
    fn router_bytes_count_both_matrices_only_when_active() {
        let lp = loop_config::Config {
            start: 4,
            end: 28,
            count: 2,
            mhc: Some(loop_config::Mhc {
                start: 4,
                end: 28,
                streams: 2,
                iterations: 20,
                fixed_identity: false,
                pre_scale: 1.0,
            }),
        };
        let g = geometry(Some(lp));
        assert_eq!(0, bytes(&g, 3));
        let one = aligned(8 * 2 * 4096 * 4) + aligned(8 * 4);
        assert_eq!(2 * one, bytes(&g, 4));
        assert!(!active(&g, 28));
    }
}
