//! The Nemotron-H config.json fields the decode path needs, plus the shape
//! checks the kernels rely on.
//!
//! Port of `zig/src/families/nemotron/xpu_config.zig` (95 lines).

use serde::Deserialize;

/// A layer's block kind.
///
/// Upstream: `xpu_config.zig:5  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Mamba,
    Moe,
    Attention,
}

/// The decode-relevant config fields.
///
/// Upstream: `xpu_config.zig:7  pub const Config`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Config {
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub num_hidden_layers: u32,
    pub layers_block_type: Vec<String>,
    pub mamba_num_heads: u32,
    pub mamba_head_dim: u32,
    pub ssm_state_size: u32,
    pub n_groups: u32,
    pub conv_kernel: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub n_routed_experts: u32,
    pub num_experts_per_tok: u32,
    pub moe_intermediate_size: u32,
    pub moe_shared_expert_intermediate_size: u32,
    pub routed_scaling_factor: f32,
    pub norm_eps: f32,
    pub layer_norm_epsilon: f32,
    pub eos_token_id: Vec<u32>,
}

impl Config {
    /// Layer `layer`'s kind (an unknown name reads as attention, as upstream).
    ///
    /// Upstream: `xpu_config.zig:29  pub fn kind`.
    pub fn kind(&self, layer: usize) -> Kind {
        match self.layers_block_type[layer].as_str() {
            "mamba" => Kind::Mamba,
            "moe" => Kind::Moe,
            _ => Kind::Attention,
        }
    }

    /// The mamba head width.
    ///
    /// Upstream: `xpu_config.zig:36  pub fn xd`.
    pub fn xd(&self) -> u32 {
        self.mamba_num_heads * self.mamba_head_dim
    }

    /// The convolution width.
    ///
    /// Upstream: `xpu_config.zig:40  pub fn convDim`.
    pub fn conv_dim(&self) -> u32 {
        self.xd() + 2 * self.n_groups * self.ssm_state_size
    }

    /// The projection width.
    ///
    /// Upstream: `xpu_config.zig:44  pub fn projDim`.
    pub fn proj_dim(&self) -> u32 {
        self.xd() + self.conv_dim() + self.mamba_num_heads
    }

    /// The kernels hard-code head sizes and group layouts; refuse a checkpoint
    /// they were not verified for.
    ///
    /// Upstream: `xpu_config.zig:49  pub fn validate`.
    ///
    /// # Errors
    /// [`Error::UnsupportedConfig`] for another geometry or block name.
    pub fn validate(&self) -> Result<(), Error> {
        let ok = self.hidden_size == 2688
            && self.mamba_num_heads == 64
            && self.mamba_head_dim == 64
            && self.ssm_state_size == 128
            && self.n_groups == 8
            && self.conv_kernel == 4
            && self.num_attention_heads == 32
            && self.num_key_value_heads == 2
            && self.head_dim == 128
            && self.n_routed_experts == 128
            && self.num_experts_per_tok == 6
            && self.layers_block_type.len() == self.num_hidden_layers as usize;
        if !ok {
            return Err(Error::UnsupportedConfig);
        }
        for s in &self.layers_block_type {
            if !known(s) {
                return Err(Error::UnsupportedConfig);
            }
        }
        Ok(())
    }
}

/// The block names `kind` reads; any other name is refused, as the CUDA and
/// Metal parser's kindOf does.
///
/// Upstream: `xpu_config.zig:60  fn known`.
fn known(s: &str) -> bool {
    matches!(s, "mamba" | "moe" | "attention")
}

/// The config reader's refusals.
#[derive(Debug)]
pub enum Error {
    UnsupportedConfig,
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedConfig => f.write_str("UnsupportedConfig"),
            Error::Json(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

/// A config.json's bytes (unknown fields ignored, as upstream).
///
/// Upstream: `xpu_config.zig:64  pub fn parse`.
///
/// # Errors
/// The JSON's own error.
pub fn parse(bytes: &[u8]) -> Result<Config, Error> {
    Ok(serde_json::from_slice(bytes)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(names: Vec<String>) -> Config {
        Config {
            hidden_size: 2688,
            vocab_size: 1,
            num_hidden_layers: names.len() as u32,
            layers_block_type: names,
            mamba_num_heads: 64,
            mamba_head_dim: 64,
            ssm_state_size: 128,
            n_groups: 8,
            conv_kernel: 4,
            num_attention_heads: 32,
            num_key_value_heads: 2,
            head_dim: 128,
            n_routed_experts: 128,
            num_experts_per_tok: 6,
            moe_intermediate_size: 1,
            moe_shared_expert_intermediate_size: 1,
            routed_scaling_factor: 1.0,
            norm_eps: 1e-5,
            layer_norm_epsilon: 1e-5,
            eos_token_id: Vec::new(),
        }
    }

    /// Mirrors xpu_config.zig:68: validate refuses a block name kind would read
    /// as attention.
    #[test]
    fn validate_refuses_a_block_name_kind_would_read_as_attention() {
        let mut names = vec![
            "mamba".to_string(),
            "moe".to_string(),
            "attention".to_string(),
        ];
        let c = config(names.clone());
        c.validate().expect("the released names");
        names[2] = "mlp".to_string();
        let c = config(names);
        assert!(matches!(c.validate(), Err(Error::UnsupportedConfig)));
    }

    /// Upstream has no walk for the reader or the widths; this one pins them.
    #[test]
    fn the_reader_admits_the_document_and_the_widths_follow() {
        let doc = br#"{
            "hidden_size": 2688, "vocab_size": 131072, "num_hidden_layers": 3,
            "layers_block_type": ["mamba", "moe", "attention"],
            "mamba_num_heads": 64, "mamba_head_dim": 64, "ssm_state_size": 128,
            "n_groups": 8, "conv_kernel": 4, "num_attention_heads": 32,
            "num_key_value_heads": 2, "head_dim": 128, "n_routed_experts": 128,
            "num_experts_per_tok": 6, "moe_intermediate_size": 1856,
            "moe_shared_expert_intermediate_size": 3712,
            "routed_scaling_factor": 2.5, "norm_eps": 1e-5,
            "layer_norm_epsilon": 1e-5, "eos_token_id": [2, 96],
            "an_unknown_field": true
        }"#;
        let c = parse(doc).expect("the released document");
        assert_eq!(c.kind(0), Kind::Mamba);
        assert_eq!(c.kind(1), Kind::Moe);
        assert_eq!(c.kind(2), Kind::Attention);
        assert_eq!(c.xd(), 4096);
        assert_eq!(c.conv_dim(), 4096 + 2 * 8 * 128);
        assert_eq!(c.proj_dim(), 4096 + 6144 + 64);
        assert_eq!(c.eos_token_id, [2, 96]);
        c.validate().expect("the released geometry");
        assert!(matches!(parse(b"{}"), Err(Error::Json(_))));
    }
}
