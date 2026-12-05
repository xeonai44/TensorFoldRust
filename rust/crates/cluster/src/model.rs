//! A model's shape from its config.json (text_config when nested): what
//! the planner and the memory budgets need.
//!
//! Port of `zig/src/cluster/model.zig` (272 lines). The JSON reading is
//! the port's `serde_json` where upstream hand-rolls std.json (the
//! established reference-implementation note); every field keeps the
//! same default when the config lacks it.

use serde_json::Value;

/// The attention kinds (upstream model.zig:4 Attention).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
    Gqa,
    Mla,
    Linear,
}

/// The layers one shape holds (upstream model.zig:6 max_layers).
pub const MAX_LAYERS: usize = 256;

/// A model's shape (upstream model.zig:8 Shape).
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    pub family: String,
    pub hidden: u64,
    pub layers: u32,
    pub vocab: u64,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub experts: u32,
    pub top_k: u32,
    pub moe_inter: u64,
    /// The routed experts' width: routed_expert_hidden_size for latent
    /// MoE, else the hidden size.
    pub latent: u64,
    pub shared: u32,
    pub first_dense: u32,
    pub inter: u64,
    pub q_lora: u64,
    pub kv_lora: u64,
    pub rope_dim: u32,
    pub nope_dim: u32,
    pub v_dim: u32,
    pub linear_heads: u32,
    pub linear_head_dim: u32,
    pub conv_kernel: u32,
    pub quant_group: u32,
    pub quant_bits: u32,
    /// DSA: each query attends to the indexer's top `index_topk` tokens;
    /// 0 means dense attention.
    pub index_topk: u32,
    pub index_heads: u32,
    pub index_dim: u32,
    pub mtp_layers: u32,
    pub max_context: u64,
    pub kinds: [Attention; MAX_LAYERS],
}

impl Default for Shape {
    /// Upstream's field defaults (every layer gqa).
    fn default() -> Shape {
        Shape {
            family: String::new(),
            hidden: 0,
            layers: 0,
            vocab: 0,
            heads: 0,
            kv_heads: 0,
            head_dim: 0,
            experts: 0,
            top_k: 0,
            moe_inter: 0,
            latent: 0,
            shared: 0,
            first_dense: 0,
            inter: 0,
            q_lora: 0,
            kv_lora: 0,
            rope_dim: 0,
            nope_dim: 0,
            v_dim: 0,
            linear_heads: 0,
            linear_head_dim: 0,
            conv_kernel: 0,
            quant_group: 0,
            quant_bits: 0,
            index_topk: 0,
            index_heads: 0,
            index_dim: 0,
            mtp_layers: 0,
            max_context: 0,
            kinds: [Attention::Gqa; MAX_LAYERS],
        }
    }
}

impl Shape {
    pub fn kind(&self, layer: u32) -> Attention {
        self.kinds[layer as usize]
    }

    pub fn moe(&self, layer: u32) -> bool {
        self.experts > 0 && layer >= self.first_dense
    }

    pub fn count(&self, k: Attention) -> u32 {
        self.kinds[..self.layers as usize]
            .iter()
            .filter(|x| **x == k)
            .count() as u32
    }

    /// KV bytes one token adds to one layer's cache (bf16);
    /// linear-attention layers keep a fixed state instead (upstream
    /// model.zig:57 kvPerToken).
    pub fn kv_per_token(&self, layer: u32) -> u64 {
        match self.kinds[layer as usize] {
            Attention::Mla => (self.kv_lora + self.rope_dim as u64) * 2,
            Attention::Gqa => 2 * self.kv_heads as u64 * self.head_dim as u64 * 2,
            Attention::Linear => 0,
        }
    }

    /// The DSA indexer's key bytes per token in one layer (bf16), beside
    /// the latent cache (upstream model.zig:66 indexPerToken).
    pub fn index_per_token(&self, layer: u32) -> u64 {
        if self.index_topk > 0 && self.kinds[layer as usize] == Attention::Mla {
            self.index_dim as u64 * 2
        } else {
            0
        }
    }

    /// Tokens of a stream's cache one query reads in one layer: all of
    /// them, or the indexer's top-k under DSA (upstream model.zig:71
    /// attended).
    pub fn attended(&self, context: u64) -> u64 {
        if self.index_topk > 0 {
            context.min(self.index_topk as u64)
        } else {
            context
        }
    }

    /// A stream's fixed state in one linear-attention layer: fp32
    /// per-head state plus the short convolutions' tails (upstream
    /// model.zig:76 statePerStream — the saturating subtraction keeps
    /// the kernel-1 case).
    pub fn state_per_stream(&self, layer: u32) -> u64 {
        if self.kinds[layer as usize] != Attention::Linear {
            return 0;
        }
        let width = self.linear_heads as u64 * self.linear_head_dim as u64;
        width * self.linear_head_dim as u64 * 4
            + 3 * width * (self.conv_kernel as u64).saturating_sub(1) * 2
    }
}

/// The config's failures (upstream model.zig:83 Error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelError {
    BadConfig,
}

/// Parse the fields the planner needs; unknown families still get their
/// dense and MoE shapes (upstream model.zig:86 fromConfig).
pub fn from_config(text: &str) -> Result<Shape, ModelError> {
    let root: Value = serde_json::from_str(text).map_err(|_| ModelError::BadConfig)?;
    if !root.is_object() {
        return Err(ModelError::BadConfig);
    }
    let nested = root.get("text_config").filter(|t| t.is_object());
    let c = nested.unwrap_or(&root);
    let o = c.as_object().expect("the config's object");
    let root_o = root.as_object().expect("the root's object");
    let mut s = Shape {
        family: str_of(o.get("model_type"))
            .or_else(|| str_of(root_o.get("model_type")))
            .unwrap_or_default()
            .to_string(),
        hidden: int_of(o, "hidden_size"),
        layers: int_of(o, "num_hidden_layers") as u32,
        vocab: int_of(o, "vocab_size"),
        heads: int_of(o, "num_attention_heads") as u32,
        experts: int_of(o, "num_experts").max(int_of(o, "n_routed_experts")) as u32,
        top_k: int_of(o, "num_experts_per_token").max(int_of(o, "num_experts_per_tok")) as u32,
        moe_inter: int_of(o, "moe_intermediate_size"),
        shared: int_of(o, "num_shared_experts").max(int_of(o, "n_shared_experts")) as u32,
        first_dense: int_of(o, "first_k_dense_replace") as u32,
        inter: int_of(o, "intermediate_size"),
        q_lora: int_of(o, "q_lora_rank"),
        kv_lora: int_of(o, "kv_lora_rank"),
        rope_dim: int_of(o, "qk_rope_head_dim") as u32,
        nope_dim: int_of(o, "qk_nope_head_dim") as u32,
        v_dim: int_of(o, "v_head_dim") as u32,
        mtp_layers: int_of(o, "num_nextn_predict_layers") as u32,
        max_context: int_of(o, "max_position_embeddings"),
        ..Shape::default()
    };
    if s.layers == 0 || s.layers as usize > MAX_LAYERS || s.hidden == 0 {
        return Err(ModelError::BadConfig);
    }
    s.kv_heads = int_of(o, "num_key_value_heads") as u32;
    if s.kv_heads == 0 {
        s.kv_heads = s.heads;
    }
    s.head_dim = int_of(o, "head_dim") as u32;
    if s.head_dim == 0 && s.heads > 0 {
        s.head_dim = (s.hidden / s.heads as u64) as u32;
    }
    s.latent = int_of(o, "routed_expert_hidden_size");
    if s.latent == 0 {
        s.latent = s.hidden;
    }
    let base = if s.kv_lora > 0 {
        Attention::Mla
    } else {
        Attention::Gqa
    };
    s.kinds[..s.layers as usize].fill(base);
    if let Some(l) = o.get("linear_attn_config").filter(|l| l.is_object()) {
        let lo = l.as_object().expect("the linear config's object");
        s.linear_heads = int_of(lo, "num_heads") as u32;
        s.linear_head_dim = int_of(lo, "head_dim") as u32;
        s.conv_kernel = int_of(lo, "short_conv_kernel_size") as u32;
        if let Some(ks) = lo.get("kda_layers").filter(|k| k.is_array()) {
            for k in ks.as_array().expect("the kda layers' array") {
                let Some(one) = uint_of(k) else {
                    continue;
                };
                if one >= 1 && one <= s.layers as u64 {
                    s.kinds[one as usize - 1] = Attention::Linear;
                }
            }
        }
    }
    s.index_topk = int_of(o, "index_topk") as u32;
    s.index_heads = int_of(o, "index_n_heads") as u32;
    s.index_dim = int_of(o, "index_head_dim") as u32;
    if let Some(q) = o.get("quantization_config").filter(|q| q.is_object()) {
        let qo = q.as_object().expect("the quantization config's object");
        s.quant_group = deep(q, &["config_groups", "group_0", "weights", "group_size"])
            .unwrap_or_else(|| int_of(qo, "group_size")) as u32;
        s.quant_bits = deep(q, &["config_groups", "group_0", "weights", "num_bits"])
            .unwrap_or_else(|| int_of(qo, "bits")) as u32;
        if str_of(qo.get("quant_method")).unwrap_or_default() == "fp8" {
            s.quant_bits = 8;
        }
        if let Some(b) = qo.get("weight_block_size").filter(|b| b.is_array()) {
            let items = b.as_array().expect("the block sizes' array");
            if !items.is_empty() {
                s.quant_group = uint_of(&items[0]).unwrap_or(0) as u32;
            }
        }
    }
    Ok(s)
}

fn deep(v: &Value, path: &[&str]) -> Option<u64> {
    let mut x = v;
    for k in path {
        x = x.get(k)?;
    }
    uint_of(x)
}

fn int_of(o: &serde_json::Map<String, Value>, key: &str) -> u64 {
    o.get(key).and_then(uint_of).unwrap_or(0)
}

fn uint_of(v: &Value) -> Option<u64> {
    match v {
        // the u64 range first (upstream's std.json hands sizes past
        // i64::MAX over as number strings, parsed the same way)
        Value::Number(n) => n.as_u64().or_else(|| n.as_i64().filter(|i| *i >= 0).map(|i| i as u64)),
        _ => None,
    }
}

fn str_of(v: Option<&Value>) -> Option<&str> {
    v.and_then(|x| x.as_str())
}

/// Kimi K3's shape as its config states it (moonshotai/Kimi-K3 at
/// f831ab66), for tests that run without the file (upstream model.zig:169
/// k3).
pub fn k3() -> Shape {
    let mut s = Shape {
        family: "kimi_linear".to_string(),
        hidden: 7168,
        layers: 93,
        vocab: 163840,
        heads: 96,
        kv_heads: 96,
        head_dim: 74,
        experts: 896,
        top_k: 16,
        moe_inter: 3072,
        latent: 3584,
        shared: 2,
        first_dense: 1,
        inter: 33792,
        q_lora: 1536,
        kv_lora: 512,
        rope_dim: 64,
        nope_dim: 128,
        v_dim: 128,
        linear_heads: 96,
        linear_head_dim: 128,
        conv_kernel: 4,
        quant_group: 32,
        quant_bits: 4,
        max_context: 1 << 20,
        ..Shape::default()
    };
    s.kinds[..93].fill(Attention::Linear);
    let mut layer = 3usize;
    while layer < 92 {
        s.kinds[layer] = Attention::Mla;
        layer += 4;
    }
    s.kinds[92] = Attention::Mla;
    s
}

/// GLM-5.3 (glm_moe_dsa, FP8) from the lead's figures; head dims, vocab
/// and indexer heads assumed as DeepSeek-V3.2's (upstream model.zig:205
/// glm53).
pub fn glm53() -> Shape {
    let mut s = Shape {
        family: "glm_moe_dsa".to_string(),
        hidden: 6144,
        layers: 78,
        vocab: 151552,
        heads: 64,
        kv_heads: 64,
        head_dim: 96,
        experts: 256,
        top_k: 8,
        moe_inter: 2048,
        latent: 6144,
        shared: 1,
        first_dense: 3,
        inter: 12288,
        q_lora: 2048,
        kv_lora: 512,
        rope_dim: 64,
        nope_dim: 192,
        v_dim: 256,
        quant_group: 128,
        quant_bits: 8,
        index_topk: 2048,
        index_heads: 32,
        index_dim: 128,
        mtp_layers: 1,
        max_context: 202752,
        ..Shape::default()
    };
    s.kinds[..78].fill(Attention::Mla);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kimi_k3s_literal_shape_69_kda_layers_24_mla_layers_latent_experts() {
        // upstream model.zig:238's test
        let s = k3();
        assert_eq!(s.count(Attention::Linear), 69);
        assert_eq!(s.count(Attention::Mla), 24);
        assert!(
            s.kind(0) == Attention::Linear
                && s.kind(3) == Attention::Mla
                && s.kind(91) == Attention::Mla
                && s.kind(92) == Attention::Mla
        );
        assert!(!s.moe(0) && s.moe(1));
        assert_eq!(s.kv_per_token(3), 1152);
        assert_eq!(
            s.state_per_stream(0),
            96 * 128 * 128 * 4 + 3 * 12288 * 3 * 2
        );
    }

    #[test]
    fn glm53_every_layer_mla_with_a_2048_token_indexer_75_moe_layers_one_mtp_layer() {
        // upstream model.zig:248's test
        let s = glm53();
        assert_eq!(s.count(Attention::Mla), 78);
        assert!(!s.moe(2) && s.moe(3));
        assert_eq!(s.kv_per_token(10), 1152);
        assert_eq!(s.index_per_token(10), 256);
        assert_eq!(s.attended(32768), 2048);
        assert_eq!(s.attended(1000), 1000);
        assert_eq!(k3().attended(32768), 32768);
    }

    #[test]
    fn a_config_parses_to_the_literal_shape() {
        // the parse's walk (upstream's fromConfig with the K3 config's
        // fields): text_config nesting, the linear_attn_config's kda
        // layers, the quantization config's group sizes
        let text = r#"{
            "model_type": "kimi_linear",
            "hidden_size": 7168,
            "num_hidden_layers": 93,
            "vocab_size": 163840,
            "num_attention_heads": 96,
            "num_key_value_heads": 96,
            "head_dim": 74,
            "num_experts": 896,
            "num_experts_per_tok": 16,
            "moe_intermediate_size": 3072,
            "routed_expert_hidden_size": 3584,
            "n_shared_experts": 2,
            "first_k_dense_replace": 1,
            "intermediate_size": 33792,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "qk_nope_head_dim": 128,
            "v_head_dim": 128,
            "linear_attn_config": {
                "num_heads": 96,
                "head_dim": 128,
                "short_conv_kernel_size": 4,
                "kda_layers": [1, 2, 4, 5]
            },
            "index_topk": 0,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [32, 128]
            },
            "max_position_embeddings": 1048576
        }"#;
        let got = from_config(text).unwrap();
        assert_eq!(got.family, "kimi_linear");
        assert_eq!(got.layers, 93);
        assert_eq!(got.hidden, 7168);
        assert_eq!(got.experts, 896);
        assert_eq!(got.top_k, 16);
        assert_eq!(got.latent, 3584);
        // the kda layers mark their slots linear, everything else mla
        // (kv_lora > 0)
        assert_eq!(got.kind(0), Attention::Linear);
        assert_eq!(got.kind(1), Attention::Linear);
        assert_eq!(got.kind(2), Attention::Mla);
        assert_eq!(got.kind(3), Attention::Linear);
        // fp8's bits, the block size's first dimension the group
        assert_eq!(got.quant_bits, 8);
        assert_eq!(got.quant_group, 32);
        // a broken config refuses
        assert_eq!(from_config("{}"), Err(ModelError::BadConfig));
        assert_eq!(from_config("not json"), Err(ModelError::BadConfig));
    }

    #[test]
    fn the_real_k3_config_parses_to_the_literal() {
        // upstream model.zig:259's test, gated on TF_K3_DIR
        let Ok(dir) = std::env::var("TF_K3_DIR") else {
            return;
        };
        let Ok(text) = std::fs::read_to_string(format!("{dir}/config.json")) else {
            return;
        };
        let mut got = from_config(&text).unwrap();
        let mut want = k3();
        assert_eq!(want.family, got.family);
        got.family = String::new();
        want.family = String::new();
        assert_eq!(want, got);
    }
}
