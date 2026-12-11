//! Explicit FlashNext checkpoint geometries shared by admission and memory planning.
//!
//! Port of `zig/src/families/flashnext/shape.zig:1-336`.

use crate::config::{Config, Gate, Kind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Id {
    Flashnext125b,
    Qwen4_35b,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub id: Id,
    pub name: &'static str,
    pub hidden: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub vocab: usize,
    pub layers: usize,
    pub full_interval: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub mrope_section: [usize; 3],
    pub index_heads: usize,
    pub index_kv_heads: usize,
    pub index_dim: usize,
    pub index_budget: usize,
    pub index_ratio: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv: usize,
    pub experts: usize,
    pub topk: usize,
    pub expert_width: usize,
    pub shared_width: usize,
    pub ple_layer: usize,
    pub ple_conv: usize,
    pub ngram: usize,
    pub ngram_heads: usize,
    pub ngram_shards: usize,
    pub trained: usize,
    pub default_capacity: usize,
    pub yarn_factor: usize,
    pub eps: f32,
}

impl Shape {
    pub fn wide(self) -> usize {
        self.hidden * self.hc_count
    }
    pub fn full_layers(self) -> usize {
        self.layers / self.full_interval
    }
    pub fn linear_layers(self) -> usize {
        self.layers - self.full_layers()
    }
    pub fn is_linear_layer(self, layer: usize) -> bool {
        (layer + 1) % self.full_interval != 0
    }
    pub fn attn_width(self) -> usize {
        self.heads * self.head_dim
    }
    pub fn kv_width(self) -> usize {
        self.kv_heads * self.head_dim
    }
    pub fn key_width(self) -> usize {
        self.key_heads * self.key_dim
    }
    pub fn value_width(self) -> usize {
        self.value_heads * self.value_dim
    }
    pub fn conv_width(self) -> usize {
        2 * self.key_width() + self.value_width()
    }
    pub fn gdn_proj_width(self) -> usize {
        self.conv_width() + self.value_width() + 2 * self.value_heads
    }
    pub fn attn_proj_width(self) -> usize {
        2 * self.attn_width()
            + 2 * self.kv_width()
            + (self.index_heads + self.index_kv_heads) * self.index_dim
    }
    pub fn hc_down_width(self) -> usize {
        self.hc_lowrank + self.hc_count
    }

    pub fn ssp_tiles(self) -> usize {
        self.hidden / 256
    }

    pub fn router_rows(self) -> usize {
        self.experts + 1
    }

    pub fn expert_slots(self) -> usize {
        self.topk + 1
    }

    pub fn ngram_total_heads(self) -> usize {
        (self.ngram - 1) * self.ngram_heads
    }
    pub fn ngram_row_dim(self) -> usize {
        self.hidden / self.ngram_total_heads()
    }
    pub fn ple_kvp_width(self) -> usize {
        self.wide() + self.hidden
    }

    pub fn cs_row_bytes(self) -> usize {
        (self.conv - 1) * self.conv_width() * 2
    }
    pub fn so_row_bytes(self) -> usize {
        self.value_heads * self.value_dim * self.key_dim * 4
    }
    pub fn kv_layer_bytes_per_token(self) -> usize {
        self.kv_heads * self.head_dim * 2 * 2 + self.index_kv_heads * self.index_dim * 2
    }

    pub fn pooled_bytes_per_block(self) -> usize {
        self.index_kv_heads * self.index_dim * 2
    }

    pub fn attention_layer_count(self, has_mtp: bool) -> usize {
        self.full_layers() + usize::from(has_mtp)
    }

    pub fn total_expert_layers(self, has_mtp: bool) -> usize {
        self.layers + usize::from(has_mtp)
    }

    pub fn default_capacity(self) -> usize {
        self.default_capacity
    }

    pub fn max_context(self) -> usize {
        self.trained * self.yarn_factor + 64
    }
    pub fn allows_yarn(self) -> bool {
        self.yarn_factor > 1
    }
}

pub const FLASHNEXT_125B: Shape = Shape {
    id: Id::Flashnext125b,
    name: "flashnext-125b",
    hidden: 2560,
    hc_count: 4,
    hc_lowrank: 320,
    vocab: 248_320,
    layers: 48,
    full_interval: 4,
    heads: 24,
    kv_heads: 2,
    head_dim: 256,
    rotary_dim: 64,
    rope_theta: 10_000_000.0,
    mrope_section: [11, 11, 10],
    index_heads: 4,
    index_kv_heads: 1,
    index_dim: 128,
    index_budget: 2048,
    index_ratio: 4,
    key_heads: 16,
    value_heads: 48,
    key_dim: 128,
    value_dim: 128,
    conv: 4,
    experts: 512,
    topk: 10,
    expert_width: 640,
    shared_width: 640,
    ple_layer: 1,
    ple_conv: 4,
    ngram: 3,
    ngram_heads: 8,
    ngram_shards: 128,
    trained: 262_144,
    default_capacity: 262_144,
    yarn_factor: 4,
    eps: 1e-6,
};

pub const QWEN4_35B: Shape = Shape {
    id: Id::Qwen4_35b,
    name: "qwen4-35b-a3b",
    hidden: 2048,
    hc_count: 4,
    hc_lowrank: 256,
    vocab: 248_320,
    layers: 40,
    full_interval: 4,
    heads: 16,
    kv_heads: 2,
    head_dim: 256,
    rotary_dim: 64,
    rope_theta: 10_000_000.0,
    mrope_section: [11, 11, 10],
    index_heads: 4,
    index_kv_heads: 1,
    index_dim: 128,
    index_budget: 2048,
    index_ratio: 4,
    key_heads: 16,
    value_heads: 32,
    key_dim: 128,
    value_dim: 128,
    conv: 4,
    experts: 256,
    topk: 8,
    expert_width: 512,
    shared_width: 512,
    ple_layer: 1,
    ple_conv: 4,
    ngram: 3,
    ngram_heads: 8,
    ngram_shards: 128,
    trained: 1_048_576,
    default_capacity: 262_144,
    yarn_factor: 1,
    eps: 1e-6,
};

pub const ALL: [Shape; 2] = [FLASHNEXT_125B, QWEN4_35B];

/// First field where `config` diverges from `shape`, or `None` on a full match.
/// The shape a family id names (shape.zig:239 of).
pub fn of(id: Id) -> Shape {
    match id {
        Id::Flashnext125b => FLASHNEXT_125B,
        Id::Qwen4_35b => QWEN4_35B,
    }
}

pub fn first_mismatch(config: &Config, shape: Shape) -> Option<&'static str> {
    macro_rules! check {
        ($condition:expr, $name:literal) => {
            if $condition {
                return Some($name);
            }
        };
    }
    check!(config.hidden != shape.hidden, "hidden_size");
    check!(config.hc_count != shape.hc_count, "hc_count");
    check!(config.hc_lowrank != shape.hc_lowrank, "hc_lowrank");
    check!(config.vocab != shape.vocab, "vocab_size");
    check!(config.layers != shape.layers, "num_hidden_layers");
    check!(config.heads != shape.heads, "num_attention_heads");
    check!(config.kv_heads != shape.kv_heads, "num_key_value_heads");
    check!(config.head_dim != shape.head_dim, "head_dim");
    check!(
        config.rotary_dim != shape.rotary_dim,
        "partial_rotary_factor"
    );
    check!(config.rope_theta != shape.rope_theta, "rope_theta");
    check!(!config.mrope_interleaved, "mrope_interleaved");
    check!(config.mrope_section != shape.mrope_section, "mrope_section");
    check!(config.eps != shape.eps, "rms_norm_eps");
    check!(config.gate != Gate::Sigmoid, "output_gate_type");
    check!(config.key_heads != shape.key_heads, "linear_num_key_heads");
    check!(
        config.value_heads != shape.value_heads,
        "linear_num_value_heads"
    );
    check!(config.key_dim != shape.key_dim, "linear_key_head_dim");
    check!(config.value_dim != shape.value_dim, "linear_value_head_dim");
    check!(config.conv != shape.conv, "linear_conv_kernel_dim");
    check!(config.experts != shape.experts, "num_experts");
    check!(config.topk != shape.topk, "num_experts_per_tok");
    check!(
        config.expert_width != shape.expert_width,
        "moe_intermediate_size"
    );
    check!(
        config.shared_width != shape.shared_width,
        "shared_expert_intermediate_size"
    );
    check!(config.index_heads != shape.index_heads, "indexer_n_heads");
    check!(
        config.index_kv_heads != shape.index_kv_heads,
        "indexer_kv_heads"
    );
    check!(config.index_dim != shape.index_dim, "indexer_head_dim");
    check!(config.index_budget != shape.index_budget, "indexer_budget");
    check!(
        config.index_ratio != shape.index_ratio,
        "indexer_compress_ratio"
    );
    check!(
        config.ple_count != 1 || !config.ple[shape.ple_layer],
        "ple_layer_ids"
    );
    check!(config.ple_dim != shape.hidden, "ple_embed_dim");
    check!(config.ple_conv != shape.ple_conv, "ple_conv_kernel_size");
    check!(config.ngram != shape.ngram, "ngram_size");
    check!(config.ngram_heads != shape.ngram_heads, "heads_per_ngram");
    check!(
        config.ngram_shards != shape.ngram_shards,
        "split_ngram_parts"
    );
    check!(config.max_pos != shape.trained, "max_position_embeddings");
    for (i, kind) in config.kinds.iter().enumerate().take(shape.layers) {
        let want = if shape.is_linear_layer(i) {
            Kind::LinearAttention
        } else {
            Kind::SparseAttention
        };
        if *kind != want {
            return Some("layer_types");
        }
    }
    if config.mtp.layers > 1 {
        return Some("mtp_num_hidden_layers");
    }
    if config.mtp.layers == 1 {
        if config.mtp.kinds[0] != Kind::SparseAttention {
            return Some("mtp.layer_types");
        }
        if config.mtp.dedicated_embeddings {
            return Some("mtp_use_dedicated_embeddings");
        }
        if config.mtp.source_layer.is_some() {
            return Some("mtp.mtp_use_hidden_state_from_layer");
        }
        if config.mtp.rope_theta != shape.rope_theta {
            return Some("mtp.rope_theta");
        }
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnsupportedFlashShape;

impl std::fmt::Display for UnsupportedFlashShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("unsupported FlashNext checkpoint geometry")
    }
}
impl std::error::Error for UnsupportedFlashShape {}

pub fn match_config(config: &Config) -> Result<Shape, UnsupportedFlashShape> {
    ALL.into_iter()
        .find(|&shape| first_mismatch(config, shape).is_none())
        .ok_or(UnsupportedFlashShape)
}

pub fn nearest(config: &Config) -> Shape {
    if config.hidden == QWEN4_35B.hidden || config.layers == QWEN4_35B.layers {
        QWEN4_35B
    } else {
        FLASHNEXT_125B
    }
}

fn json_usize(object: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<usize> {
    let value = object.get(key)?.as_u64()?;
    usize::try_from(value).ok()
}

/// Pure JSON shape matcher for metadata-only planners (shape.zig:315).
pub fn from_text_json(
    text: &serde_json::Map<String, serde_json::Value>,
) -> Result<Shape, UnsupportedFlashShape> {
    let hidden = json_usize(text, "hidden_size").ok_or(UnsupportedFlashShape)?;
    let layers = json_usize(text, "num_hidden_layers").ok_or(UnsupportedFlashShape)?;
    let heads = json_usize(text, "num_attention_heads").ok_or(UnsupportedFlashShape)?;
    let kv_heads = json_usize(text, "num_key_value_heads").ok_or(UnsupportedFlashShape)?;
    let value_heads = json_usize(text, "linear_num_value_heads").ok_or(UnsupportedFlashShape)?;
    let experts = json_usize(text, "num_experts").ok_or(UnsupportedFlashShape)?;
    let topk = json_usize(text, "num_experts_per_tok").ok_or(UnsupportedFlashShape)?;
    let expert_width = json_usize(text, "moe_intermediate_size").ok_or(UnsupportedFlashShape)?;
    let shared_width =
        json_usize(text, "shared_expert_intermediate_size").ok_or(UnsupportedFlashShape)?;
    let hc_lowrank = json_usize(text, "hc_lowrank").unwrap_or(FLASHNEXT_125B.hc_lowrank);
    ALL.into_iter()
        .find(|shape| {
            hidden == shape.hidden
                && layers == shape.layers
                && heads == shape.heads
                && kv_heads == shape.kv_heads
                && value_heads == shape.value_heads
                && experts == shape.experts
                && topk == shape.topk
                && expert_width == shape.expert_width
                && shared_width == shape.shared_width
                && hc_lowrank == shape.hc_lowrank
        })
        .ok_or(UnsupportedFlashShape)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The derived widths and counts are the struct's arithmetic, and the id
    /// lookup returns the named shapes (shape.zig:48-155, 239).
    #[test]
    fn the_derived_widths_follow_the_geometry() {
        let s = QWEN4_35B;
        assert_eq!(s.hc_down_width(), s.hc_lowrank + s.hc_count);
        assert_eq!(s.ssp_tiles(), s.hidden / 256);
        assert_eq!(s.router_rows(), s.experts + 1);
        assert_eq!(s.expert_slots(), s.topk + 1);
        assert_eq!(s.ple_kvp_width(), s.wide() + s.hidden);
        assert_eq!(
            s.kv_layer_bytes_per_token(),
            s.kv_heads * s.head_dim * 2 * 2 + s.index_kv_heads * s.index_dim * 2
        );
        assert_eq!(
            s.pooled_bytes_per_block(),
            s.index_kv_heads * s.index_dim * 2
        );
        assert_eq!(s.attention_layer_count(false), s.full_layers());
        assert_eq!(s.attention_layer_count(true), s.full_layers() + 1);
        assert_eq!(s.total_expert_layers(false), s.layers);
        assert_eq!(s.total_expert_layers(true), s.layers + 1);
        assert_eq!(s.default_capacity(), QWEN4_35B.default_capacity);
        assert_eq!(of(Id::Qwen4_35b), QWEN4_35B);
        assert_eq!(of(Id::Flashnext125b), FLASHNEXT_125B);
    }
}
