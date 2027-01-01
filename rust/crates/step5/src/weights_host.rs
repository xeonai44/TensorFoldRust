//! Step-5's checkpoint weight plan: expected tensor names, dtypes, element
//! counts and affine projections (host metadata and validation only).
//!
//! Port of the host half of `zig/src/families/step5/weights.zig` (156 lines):
//! `name`, `tensor` (its dtype and `count()` check), the affine `stack/n/k`
//! requirements, `mlp`'s three projections, the router's bf16 shape check and
//! the per-layer/MTP name walk of `load`. Checkpoint buffers, `route.pack`,
//! Metal `device.buffer` allocation and `mlx_affine.read` over device tensors
//! need a checkpoint/device and stay gaps.

use tensorfold_core::quant::mlx_affine::Want;
use tensorfold_safetensors::dtype::DType;

use crate::config::{self, Config, Kind, MAX_LAYERS};
use crate::vision_host::TensorInfo;

/// Step-5 weight-plan refusals.
///
/// Upstream: `weights.zig:47  error.UnexpectedStep5Tensor`,
/// `config.zig:78  error.UnsupportedStep5Experts` and a guarded layer index
/// (Labelled adaptation: upstream would index past `cfg.max_layers` and trap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightError {
    UnexpectedStep5Tensor,
    UnsupportedStep5Experts,
    BadStep5Config,
}

impl WeightError {
    /// The error's upstream name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            WeightError::UnexpectedStep5Tensor => "UnexpectedStep5Tensor",
            WeightError::UnsupportedStep5Experts => "UnsupportedStep5Experts",
            WeightError::BadStep5Config => "BadStep5Config",
        }
    }
}

impl std::fmt::Display for WeightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for WeightError {}

/// `a ++ b` (the 256-byte `name` buffer's concatenation).
///
/// Upstream: `weights.zig:37  fn name`.
#[must_use]
pub fn name(a: &str, b: &str) -> String {
    format!("{a}{b}")
}

/// One expected non-affine tensor: its full name, dtype and element count.
///
/// Upstream: `weights.zig:41  fn tensor`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorReq {
    pub name: String,
    pub dtype: DType,
    pub count: usize,
}

/// One expected MLX affine module: its full name and `[stack, n, k]` want.
///
/// Upstream: `weights.zig:53  fn affine`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffineReq {
    pub name: String,
    pub want: Want,
}

/// The checkpoint's expected tensors and affine modules in `load`'s order.
///
/// Upstream: `weights.zig:70  pub fn load`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WeightPlan {
    pub tensors: Vec<TensorReq>,
    pub affines: Vec<AffineReq>,
}

impl WeightPlan {
    /// The first tensor requirement named `name`.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&TensorReq> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// The first affine requirement named `name`.
    #[must_use]
    pub fn affine(&self, name: &str) -> Option<&AffineReq> {
        self.affines.iter().find(|t| t.name == name)
    }
}

/// `t` is `dtype` with `count` elements (`t.count()`), else
/// `UnexpectedStep5Tensor`. Labelled guard: a zero-count or overflowed shape
/// product refuses.
///
/// Upstream: `weights.zig:41  fn tensor`.
///
/// # Errors
/// [`WeightError::UnexpectedStep5Tensor`] when the dtype or element count
/// differs.
pub fn require_tensor(t: &TensorInfo, dtype: DType, count: usize) -> Result<(), WeightError> {
    let mut total: usize = 1;
    for &d in &t.shape {
        total = total
            .checked_mul(d)
            .ok_or(WeightError::UnexpectedStep5Tensor)?;
    }
    if t.dtype != dtype || total != count {
        return Err(WeightError::UnexpectedStep5Tensor);
    }
    Ok(())
}

struct Builder {
    plan: WeightPlan,
}

impl Builder {
    fn tensor(&mut self, name: &str, dtype: DType, count: usize) {
        self.plan.tensors.push(TensorReq {
            name: name.to_owned(),
            dtype,
            count,
        });
    }

    fn affine(&mut self, name: &str, stack: usize, n: usize, k: usize) {
        self.plan.affines.push(AffineReq {
            name: name.to_owned(),
            want: Want {
                stack,
                n,
                k,
                bits: None,
                group: None,
            },
        });
    }

    fn mlp(&mut self, prefix: &str, hidden: usize, inter: usize) {
        self.affine(&name(prefix, ".gate_proj"), 1, inter, hidden);
        self.affine(&name(prefix, ".up_proj"), 1, inter, hidden);
        self.affine(&name(prefix, ".down_proj"), 1, hidden, inter);
    }
}

/// The complete host weight plan of `load`: `cfg.validateExperts`, then the
/// top-level embed/head/norm, every decoder layer (`layers + mtp`) with its
/// dense/MoE MLP and full-layer sparse indexer, and each MTP layer's own
/// projections/norms/head.
///
/// Upstream: `weights.zig:70  pub fn load`.
///
/// # Errors
/// [`WeightError::UnsupportedStep5Experts`] from the config gate or
/// [`WeightError::BadStep5Config`] when the decoder stack exceeds the config's
/// layer table.
pub fn plan(c: &Config) -> Result<WeightPlan, WeightError> {
    config::validate_experts(c).map_err(|_| WeightError::UnsupportedStep5Experts)?;
    let total_layers = (c.layers as usize)
        .checked_add(c.mtp as usize)
        .ok_or(WeightError::BadStep5Config)?;
    if total_layers > MAX_LAYERS {
        return Err(WeightError::BadStep5Config);
    }
    let h = c.hidden as usize;
    let qn = (c.heads * c.head_dim) as usize;
    let kvn = c.kv_width() as usize;
    let e = c.experts as usize;
    let mut b = Builder {
        plan: WeightPlan::default(),
    };
    b.affine(&name("model.", "embed_tokens"), 1, c.vocab as usize, h);
    b.affine(&name("", "lm_head"), 1, c.vocab as usize, h);
    b.tensor(&name("model.", "norm.weight"), DType::F32, h);
    for i in 0..total_layers {
        let p = format!("model.layers.{i}.");
        let a = name(&p, "self_attn");
        let layer = &c.layer[i];
        b.tensor(&name(&p, "input_layernorm.weight"), DType::F32, h);
        b.tensor(&name(&p, "post_attention_layernorm.weight"), DType::F32, h);
        b.affine(&name(&a, ".q_proj"), 1, qn, h);
        b.affine(&name(&a, ".k_proj"), 1, kvn, h);
        b.affine(&name(&a, ".v_proj"), 1, kvn, h);
        b.affine(&name(&a, ".o_proj"), 1, h, qn);
        b.affine(&name(&a, ".g_proj"), 1, c.heads as usize, h);
        b.tensor(&name(&a, ".q_norm.weight"), DType::F32, c.head_dim as usize);
        b.tensor(&name(&a, ".k_norm.weight"), DType::F32, c.head_dim as usize);
        if layer.kind == Kind::Full {
            let x = (c.index_heads * c.proxy) as usize;
            let proxy = c.proxy as usize;
            b.affine(&name(&a, ".sparse_indexer_q"), 1, x, h);
            b.affine(&name(&a, ".sparse_indexer_k"), 1, proxy, h);
            b.affine(&name(&a, ".sparse_indexer_z"), 1, proxy, h);
            b.tensor(
                &name(&a, ".sparse_indexer_w.weight"),
                DType::F32,
                (c.index_heads as usize) * h,
            );
            b.tensor(
                &name(&a, ".sparse_indexer_q_norm.weight"),
                DType::F32,
                proxy,
            );
            b.tensor(
                &name(&a, ".sparse_indexer_k_norm.weight"),
                DType::F32,
                proxy,
            );
            b.tensor(&name(&a, ".sparse_indexer_k_norm.bias"), DType::F32, proxy);
        }
        if !layer.moe {
            let mp = name(&p, "mlp");
            b.mlp(&mp, h, c.intermediate as usize);
            continue;
        }
        let m = name(&p, "moe");
        b.tensor(
            &name(&m, ".gate.weight"),
            DType::BF16,
            e.checked_mul(h).ok_or(WeightError::UnexpectedStep5Tensor)?,
        );
        b.tensor(&name(&m, ".router_bias"), DType::F32, e);
        b.affine(&name(&m, ".gate_proj"), e, c.moe_intermediate as usize, h);
        b.affine(&name(&m, ".up_proj"), e, c.moe_intermediate as usize, h);
        b.affine(&name(&m, ".down_proj"), e, h, c.moe_intermediate as usize);
        let sp = name(&p, "share_expert");
        b.mlp(&sp, h, c.shared_intermediate as usize);
    }
    for k in 0..c.mtp as usize {
        let p = format!("model.layers.{}.", c.layers as usize + k);
        b.affine(&name(&p, "eh_proj"), 1, h, 2 * h);
        b.tensor(&name(&p, "enorm.weight"), DType::F32, h);
        b.tensor(&name(&p, "hnorm.weight"), DType::F32, h);
        b.tensor(
            &name(&p, "transformer.shared_head.norm.weight"),
            DType::F32,
            h,
        );
        b.affine(
            &name(&p, "transformer.shared_head.output"),
            1,
            c.vocab as usize,
            h,
        );
    }
    Ok(b.plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(dtype: DType, shape: &[usize]) -> TensorInfo {
        let mut bytes = dtype.size();
        for &d in shape {
            bytes *= d;
        }
        TensorInfo {
            dtype,
            shape: shape.to_vec(),
            bytes,
        }
    }

    fn small_config() -> Config {
        let mut c = Config {
            layers: 2,
            mtp: 1,
            ..Config::default()
        };
        c.layer[0].kind = Kind::Full;
        c.layer[0].moe = false;
        c.layer[1].kind = Kind::Sliding;
        c.layer[1].moe = true;
        c.layer[2] = crate::config::Layer::default();
        c
    }

    /// Port-added: `tensor` checks dtype and the element count only (not the
    /// shape order), refusing every dtype/count mismatch (`weights.zig:41`-`:50`).
    #[test]
    fn port_added_require_tensor_checks_dtype_and_count() {
        let t = info(DType::BF16, &[64, 32]);
        assert_eq!(require_tensor(&t, DType::BF16, 2048), Ok(()));
        assert_eq!(
            require_tensor(&t, DType::F32, 2048),
            Err(WeightError::UnexpectedStep5Tensor)
        );
        assert_eq!(
            require_tensor(&t, DType::BF16, 2047),
            Err(WeightError::UnexpectedStep5Tensor)
        );
        // `t.count()` ignores axis order: [32, 64] is also 2048 elements
        assert_eq!(
            require_tensor(&info(DType::BF16, &[32, 64]), DType::BF16, 2048),
            Ok(())
        );
        let overflowing = TensorInfo {
            dtype: DType::F32,
            shape: vec![usize::MAX, 2],
            bytes: 0,
        };
        assert_eq!(
            require_tensor(&overflowing, DType::F32, 0),
            Err(WeightError::UnexpectedStep5Tensor)
        );
        assert_eq!(name("model.", "embed_tokens"), "model.embed_tokens");
        assert_eq!(
            WeightError::UnexpectedStep5Tensor.name(),
            "UnexpectedStep5Tensor"
        );
    }

    /// Port-added: the plan reproduces `load`'s top-level tensors, each layer's
    /// attention/indexer/dense/MoE requirements and the MTP layer
    /// (`weights.zig:70`-`:155`).
    #[test]
    fn port_added_plan_lists_embed_head_layers_indexer_moe_and_mtp() {
        let c = small_config();
        let plan = plan(&c).expect("a valid small config");
        assert_eq!(plan.affines.len(), 34);
        assert_eq!(plan.tensors.len(), 22);
        assert_eq!(
            plan.affine("model.embed_tokens").map(|a| a.want),
            Some(Want {
                stack: 1,
                n: 128_896,
                k: 4096,
                bits: None,
                group: None
            })
        );
        assert_eq!(
            plan.affine("lm_head").map(|a| a.want.n),
            Some(c.vocab as usize)
        );
        assert_eq!(
            plan.tensor("model.norm.weight"),
            Some(&TensorReq {
                name: "model.norm.weight".to_owned(),
                dtype: DType::F32,
                count: 4096,
            })
        );
        // layer 0 is full: sparse indexer plus dense mlp
        assert_eq!(
            plan.affine("model.layers.0.self_attn.sparse_indexer_q")
                .map(|a| a.want),
            Some(Want {
                stack: 1,
                n: 16 * 256,
                k: 4096,
                bits: None,
                group: None
            })
        );
        assert_eq!(
            plan.affine("model.layers.0.self_attn.sparse_indexer_k")
                .map(|a| a.want.n),
            Some(256)
        );
        assert_eq!(
            plan.tensor("model.layers.0.self_attn.sparse_indexer_w.weight")
                .map(|t| t.count),
            Some(16 * 4096)
        );
        assert_eq!(
            plan.tensor("model.layers.0.self_attn.sparse_indexer_k_norm.bias")
                .map(|t| t.dtype),
            Some(DType::F32)
        );
        assert_eq!(
            plan.affine("model.layers.0.mlp.down_proj").map(|a| a.want),
            Some(Want {
                stack: 1,
                n: 4096,
                k: 13_824,
                bits: None,
                group: None
            })
        );
        // layer 1 is MoE: bf16 router weight, f32 bias, stacked experts, shared mlp
        assert_eq!(
            plan.tensor("model.layers.1.moe.gate.weight"),
            Some(&TensorReq {
                name: "model.layers.1.moe.gate.weight".to_owned(),
                dtype: DType::BF16,
                count: 352 * 4096,
            })
        );
        assert_eq!(
            plan.tensor("model.layers.1.moe.router_bias")
                .map(|t| t.count),
            Some(352)
        );
        assert_eq!(
            plan.affine("model.layers.1.moe.gate_proj").map(|a| a.want),
            Some(Want {
                stack: 352,
                n: 1536,
                k: 4096,
                bits: None,
                group: None
            })
        );
        assert_eq!(
            plan.affine("model.layers.1.moe.down_proj").map(|a| a.want),
            Some(Want {
                stack: 352,
                n: 4096,
                k: 1536,
                bits: None,
                group: None
            })
        );
        assert_eq!(
            plan.affine("model.layers.1.share_expert.up_proj")
                .map(|a| a.want),
            Some(Want {
                stack: 1,
                n: 1536,
                k: 4096,
                bits: None,
                group: None
            })
        );
        assert!(
            plan.tensor("model.layers.1.self_attn.sparse_indexer_w.weight")
                .is_none()
        );
        // the MTP layer's own head/norms are under the layer index past the stack
        assert_eq!(
            plan.affine("model.layers.2.eh_proj").map(|a| a.want),
            Some(Want {
                stack: 1,
                n: 4096,
                k: 8192,
                bits: None,
                group: None
            })
        );
        assert_eq!(
            plan.tensor("model.layers.2.transformer.shared_head.norm.weight")
                .map(|t| t.count),
            Some(4096)
        );
        assert_eq!(
            plan.affine("model.layers.2.transformer.shared_head.output")
                .map(|a| a.want.n),
            Some(128_896)
        );
        // layer 2 is also the MTP layer's decoder layer (dense sliding)
        assert!(plan.affine("model.layers.2.mlp.gate_proj").is_some());
    }

    /// Port-added: the plan runs `validateExperts` first and guards the layer
    /// table (`weights.zig:71`, Labelled layer-index guard).
    #[test]
    fn port_added_plan_refuses_bad_experts_and_layer_overflow() {
        let mut c = small_config();
        c.experts = 3;
        assert_eq!(plan(&c), Err(WeightError::UnsupportedStep5Experts));
        let mut c = small_config();
        c.layers = MAX_LAYERS as u32;
        c.mtp = 1;
        assert_eq!(plan(&c), Err(WeightError::BadStep5Config));
    }
}
