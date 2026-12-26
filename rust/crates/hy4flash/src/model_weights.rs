//! Checkpoint-backed weights for the target graph and DFly2. GPU loaders
//! consume one layer at a time.
//!
//! Port of `zig/src/families/hy4_flash/model_weights.zig` (368 lines). The
//! checkpoint owns the mapped bytes; every host struct here borrows or owns
//! its cuts, and device uploads are left to the backend crates.

use std::borrow::Cow;

use tensorfold_core::quant::slice::{self, Rank, Sliced, Span};
use tensorfold_safetensors::{DType, Tensor};

use crate::config::{self, Attention as LayerKind, FeedForward};
use crate::engram;
use crate::engram_rows;
use crate::ihc;
use crate::loader::{self, Error as LoaderError, Loaded};
use crate::mla_weights as mla;
use crate::rank_weights::{self as ranks, Affine};
use crate::rope;

/// Prefix-scoped, checked views. The checkpoint owns these bytes
/// (upstream `model_weights.zig:18  const Reader`).
struct Reader<'a> {
    model: &'a Loaded,
    prefix: String,
}

impl<'a> Reader<'a> {
    fn tensor(
        &self,
        field: &str,
        format: DType,
        dims: &[usize],
    ) -> Result<Tensor<'a>, LoaderError> {
        if self.prefix.len() + field.len() > 160 {
            return Err(LoaderError::BadTensorName);
        }
        let key = format!("{}{}", self.prefix, field);
        let checkpoint: &'a tensorfold_core::checkpoint::Checkpoint = &self.model.checkpoint;
        Ok(checkpoint.expect(&key, format, dims)?)
    }

    fn affine(&self, field: &str, dims: &[usize]) -> Result<Affine<'a>, LoaderError> {
        if self.prefix.len() + field.len() > 128 {
            return Err(LoaderError::BadTensorName);
        }
        let key = format!("{}{}", self.prefix, field);
        ranks::affine(self.model, &key, dims)
    }

    fn bf16(&self, field: &str, dims: &[usize]) -> Result<Tensor<'a>, LoaderError> {
        self.tensor(field, DType::BF16, dims)
    }
}

/// Upstream: `model_weights.zig:37  pub const Head`.
pub struct Head<'a> {
    pub embedding: Affine<'a>,
    pub lm_head: Affine<'a>,
    pub norm: Tensor<'a>,
    pub merge: ihc::Weights<'a>,
}

impl<'a> Head<'a> {
    /// Upstream: `model_weights.zig:43  Head.read`.
    ///
    /// # Errors
    /// A checkpoint, affine, or hyper-connection refusal.
    pub fn read(model: &'a Loaded, rows: u32) -> Result<Head<'a>, LoaderError> {
        let t = &model.config.text_config;
        let r = Reader {
            model,
            prefix: String::new(),
        };
        let embedding = r.affine(
            "model.embed_tokens",
            &[t.vocab_size as usize, t.hidden_size as usize],
        )?;
        let lm_head = r.affine(
            "lm_head",
            &[t.vocab_size as usize, t.hidden_size as usize],
        )?;
        let norm = r.bf16("model.norm.weight", &[t.hidden_size as usize])?;
        Ok(Head {
            embedding,
            lm_head,
            norm,
            merge: ihc::Weights::read(model, ihc::Which::Head, rows)?,
        })
    }
}

/// Upstream: `model_weights.zig:57  fn Mlp`.
pub struct Mlp<M> {
    pub gate: M,
    pub up: M,
    pub down: M,
}

fn affine_mlp<'a>(
    r: &Reader<'a>,
    h: usize,
    inner: usize,
) -> Result<Mlp<Affine<'a>>, LoaderError> {
    Ok(Mlp {
        gate: r.affine("gate_proj", &[inner, h])?,
        up: r.affine("up_proj", &[inner, h])?,
        down: r.affine("down_proj", &[h, inner])?,
    })
}

fn draft_mlp<'a>(
    r: &Reader<'a>,
    h: usize,
    inner: usize,
) -> Result<Mlp<Tensor<'a>>, LoaderError> {
    Ok(Mlp {
        gate: r.bf16("gate_proj.weight", &[inner, h])?,
        up: r.bf16("up_proj.weight", &[inner, h])?,
        down: r.bf16("down_proj.weight", &[h, inner])?,
    })
}

/// Upstream: `model_weights.zig:78  pub const Index`.
pub struct Index<'a> {
    pub token_keys: Affine<'a>,
    pub token_norm: Tensor<'a>,
    pub query: Affine<'a>,
    pub head_weights: Affine<'a>,
    pub group_values: Tensor<'a>,
    pub group_gates: Tensor<'a>,
    pub group_bias: Tensor<'a>,
    pub group_norm: Tensor<'a>,
}

impl<'a> Index<'a> {
    fn read(r: Reader<'a>, t: &config::Text) -> Result<Index<'a>, LoaderError> {
        let width = t.compressed_indexer_head_dim as usize;
        let heads = t.compressed_indexer_num_attention_heads as usize;
        let hidden = t.hidden_size as usize;
        Ok(Index {
            token_keys: r.affine("token_key_projection", &[width, hidden])?,
            token_norm: r.bf16("token_key_norm.weight", &[width])?,
            query: r.affine(
                "query_projection",
                &[heads * width, t.q_lora_rank as usize],
            )?,
            head_weights: r.affine("head_weight_projection", &[heads, hidden])?,
            group_values: r.tensor("key_value_projection.weight", DType::F32, &[width, width])?,
            group_gates: r.tensor("key_gate_projection.weight", DType::F32, &[width, width])?,
            group_bias: r.tensor(
                "intra_group_ape",
                DType::F32,
                &[t.compressed_indexer_compress_ratio as usize, width],
            )?,
            group_norm: r.tensor("key_norm.weight", DType::F32, &[width])?,
        })
    }
}

/// Upstream: `model_weights.zig:101  pub const Routed`.
pub struct Routed<'a> {
    pub router: Tensor<'a>,
    pub correction: Tensor<'a>,
    pub down: Affine<'a>,
    pub up: Affine<'a>,
    pub experts: ranks::Experts<'a>,
    pub shared: Mlp<Affine<'a>>,
    pub norm: Tensor<'a>,
}

/// Upstream: `model_weights.zig:113  pub const Feed` (Zig's tagged union).
#[allow(clippy::large_enum_variant)]
pub enum Feed<'a> {
    Dense {
        projections: Mlp<Affine<'a>>,
        norm: Tensor<'a>,
    },
    Routed(Routed<'a>),
}

impl<'a> Feed<'a> {
    fn read(
        model: &'a Loaded,
        layer: u32,
        rank: Rank,
    ) -> Result<Feed<'a>, LoaderError> {
        let t = &model.config.text_config;
        let prefix = format!("model.layers.{layer}.mlp.");
        let r = Reader { model, prefix };
        let h = t.hidden_size as usize;
        if t.mlp_layer_types[layer as usize] == FeedForward::Dense {
            return Ok(Feed::Dense {
                projections: affine_mlp(&r, h, t.intermediate_size as usize)?,
                norm: r.bf16("post_fc2_norm.weight", &[h])?,
            });
        }
        let shared_prefix = format!("{}shared_experts.", r.prefix);
        let shared = Reader {
            model,
            prefix: shared_prefix,
        };
        let latent = t.routed_expert_hidden_size as usize;
        Ok(Feed::Routed(Routed {
            router: r.bf16(
                "gate.weight",
                &[t.n_routed_experts as usize, h],
            )?,
            correction: r.tensor(
                "gate.e_score_correction_bias",
                DType::F32,
                &[t.n_routed_experts as usize],
            )?,
            down: r.affine("routed_expert_down_proj", &[latent, h])?,
            up: r.affine("routed_expert_up_proj", &[h, latent])?,
            experts: ranks::Experts::load(model, layer, rank)?,
            shared: affine_mlp(
                &shared,
                h,
                t.moe_intermediate_size as usize * t.n_shared_experts as usize,
            )?,
            norm: r.bf16("combine_output_norm.weight", &[h])?,
        }))
    }
}

/// Upstream: `model_weights.zig:143  pub const Engram`.
pub struct Engram<'a> {
    pub table: engram_rows::Table<'a>,
    pub key: [Stream<'a>; ihc::STREAMS],
    pub lookup_norm: [Tensor<'a>; engram::COLUMNS],
    pub value: Affine<'a>,
    pub value_bias: Tensor<'a>,
    pub pre_gamma: Tensor<'a>,
}

pub struct Stream<'a> {
    pub key: Affine<'a>,
    pub bias: Tensor<'a>,
    pub key_norm: Tensor<'a>,
    pub query_norm: Tensor<'a>,
    pub residual_scale: Tensor<'a>,
}

impl<'a> Engram<'a> {
    /// Upstream: `model_weights.zig:151  Engram.read`.
    fn read(model: &'a Loaded, layer: u32) -> Result<Engram<'a>, LoaderError> {
        let t = &model.config.text_config;
        if t.hc_mult != ihc::STREAMS as u32 {
            return Err(LoaderError::Ihc(ihc::Error::BadHy4IhcShape));
        }
        let r = Reader {
            model,
            prefix: format!("model.layers.{layer}.engram_layer."),
        };
        let table = engram_rows::Table::open(model, layer + 1)?;
        let h = t.hidden_size as usize;
        let input = table.elements_per_token();
        let value = r.affine("value_proj", &[h, input])?;
        let value_bias = r.bf16("value_proj.bias", &[h])?;
        let pre_gamma = r.bf16("unified_pre_gamma", &[h])?;
        let mut lookup = Vec::with_capacity(engram::COLUMNS);
        for i in 0..engram::COLUMNS {
            lookup.push(r.bf16(
                &format!("lookup_per_head_norms.{i}.weight"),
                &[table.width],
            )?);
        }
        let lookup_norm: [Tensor<'a>; engram::COLUMNS] = lookup
            .try_into()
            .map_err(|_| LoaderError::BadTensorName)?;
        let mut keys = Vec::with_capacity(ihc::STREAMS);
        for i in 0..ihc::STREAMS {
            keys.push(Stream {
                key: r.affine(&format!("key_projs.{i}"), &[h, input])?,
                bias: r.bf16(&format!("key_projs.{i}.bias"), &[h])?,
                key_norm: r.bf16(&format!("norm_key.{i}.weight"), &[h])?,
                query_norm: r.bf16(&format!("norm_query.{i}.weight"), &[h])?,
                residual_scale: r.bf16(&format!("unified_per_hc_scales.{i}"), &[h])?,
            });
        }
        let key: [Stream<'a>; ihc::STREAMS] = keys
            .try_into()
            .map_err(|_| LoaderError::Ihc(ihc::Error::BadHy4IhcShape))?;
        Ok(Engram {
            table,
            key,
            lookup_norm,
            value,
            value_bias,
            pre_gamma,
        })
    }
}

fn sliced<'a>(t: Tensor<'a>) -> Sliced<'a> {
    Sliced {
        dtype: t.dtype,
        shape: t.shape.to_vec(),
        data: Cow::Borrowed(t.data),
    }
}

/// Upstream: `model_weights.zig:193  pub const TargetLayer`.
pub struct TargetLayer<'a> {
    pub project_query: Affine<'a>,
    pub project_kv: Affine<'a>,
    pub norm_query: Tensor<'a>,
    pub norm_kv: Tensor<'a>,
    pub attention: ranks::Attention<'a>,
    pub absorbed: mla::Weights,
    pub sinks: [f32; 64],
    pub position: rope::Parameters,
    pub index: Option<Index<'a>>,
    pub memory: Option<Engram<'a>>,
    pub attention_hc: ihc::Weights<'a>,
    pub attention_norm: Tensor<'a>,
    pub attention_output_norm: Tensor<'a>,
    pub mlp_hc: ihc::Weights<'a>,
    pub mlp_norm: Tensor<'a>,
    pub feed: Feed<'a>,
}

impl<'a> TargetLayer<'a> {
    /// Upstream: `model_weights.zig:215  TargetLayer.read`.
    ///
    /// # Errors
    /// A layer, checkpoint, rank, MLA, sink, indexer, Engram, or
    /// hyper-connection refusal.
    pub fn read(
        model: &'a Loaded,
        layer: u32,
        rank: Rank,
        rows: u32,
    ) -> Result<TargetLayer<'a>, LoaderError> {
        model.attention_target_layer(loader::Attention::Target, layer)?;
        let t = &model.config.text_config;
        let h = t.hidden_size as usize;
        let r = Reader {
            model,
            prefix: format!("model.layers.{layer}."),
        };
        let ix = Reader {
            model,
            prefix: format!("{}self_attn.compressed_indexer.", r.prefix),
        };
        let shape = t.head_shape(layer);
        let attention = ranks::Attention::load(model, layer, rank)?;
        let absorbed = mla::read(model, loader::Attention::Target, layer, attention.heads)?;
        let mut all_sinks = [0f32; 64];
        let _ = model.attention_sink(loader::Attention::Target, layer, &mut all_sinks)?;
        let mut packed_sinks = [0f32; 64];
        let first = attention.heads.first as usize;
        let count = attention.heads.count as usize;
        let sink = all_sinks
            .get(first..first + count)
            .ok_or(LoaderError::ShortAttentionSinkBuffer)?;
        packed_sinks[..count].copy_from_slice(sink);
        let kind = t.layer_types[layer as usize];
        let index = if kind == LayerKind::DeepseekSparseAttention {
            Some(Index::read(ix, t)?)
        } else {
            None
        };
        let memory = if t.engram_layer_ids.contains(&(layer + 1)) {
            Some(Engram::read(model, layer)?)
        } else {
            None
        };
        Ok(TargetLayer {
            project_query: r.affine("self_attn.q_a_proj", &[t.q_lora_rank as usize, h])?,
            project_kv: r.affine(
                "self_attn.kv_a_proj_with_mqa",
                &[t.kv_lora_rank as usize + shape.rotary as usize, h],
            )?,
            norm_query: r.bf16(
                "self_attn.q_a_layernorm.weight",
                &[t.q_lora_rank as usize],
            )?,
            norm_kv: r.bf16(
                "self_attn.kv_a_layernorm.weight",
                &[t.kv_lora_rank as usize],
            )?,
            attention,
            absorbed,
            sinks: packed_sinks,
            position: t.rotary(kind)?,
            index,
            memory,
            attention_hc: ihc::Weights::read(model, ihc::Which::Attention(layer), rows)?,
            attention_norm: r.bf16("input_layernorm.weight", &[h])?,
            attention_output_norm: r.bf16("self_attn.post_proj_norm.weight", &[h])?,
            mlp_hc: ihc::Weights::read(model, ihc::Which::FeedForward(layer), rows)?,
            mlp_norm: r.bf16("post_attention_layernorm.weight", &[h])?,
            feed: Feed::read(model, layer, rank)?,
        })
    }
}

/// Upstream: `model_weights.zig:266  pub const DraftHead`.
pub struct DraftHead<'a> {
    pub anchor_norm: Tensor<'a>,
    pub hidden_norm: Tensor<'a>,
    pub fusion: Tensor<'a>,
    pub fusion_gate: Tensor<'a>,
    pub norm: Tensor<'a>,
    pub correction_hidden_norm: Tensor<'a>,
    pub correction_embedding_norm: Tensor<'a>,
    pub correction: Mlp<Tensor<'a>>,
}

impl<'a> DraftHead<'a> {
    /// Upstream: `model_weights.zig:276  DraftHead.read`.
    ///
    /// # Errors
    /// A checkpoint refusal.
    pub fn read(model: &'a Loaded) -> Result<DraftHead<'a>, LoaderError> {
        let h = model.config.text_config.hidden_size as usize;
        let r = Reader {
            model,
            prefix: "model.dfly_layers.".to_owned(),
        };
        let correction = Reader {
            model,
            prefix: "model.dfly_layers.hidden_correction.".to_owned(),
        };
        Ok(DraftHead {
            anchor_norm: r.bf16("mtp_fusion.enorm.weight", &[h])?,
            hidden_norm: r.bf16("mtp_fusion.hnorm.weight", &[h])?,
            fusion: r.bf16("mtp_fusion.eh_proj.weight", &[h, h * 2])?,
            fusion_gate: r.bf16("mtp_fusion.gate", &[h])?,
            norm: r.bf16("final_norm.weight", &[h])?,
            correction_hidden_norm: correction.bf16("hidden_norm.weight", &[h])?,
            correction_embedding_norm: correction.bf16("embed_norm.weight", &[h])?,
            correction: Mlp {
                gate: correction.bf16("gate_proj.weight", &[h, h * 2])?,
                up: correction.bf16("up_proj.weight", &[h, h * 2])?,
                down: correction.bf16("down_proj.weight", &[h, h])?,
            },
        })
    }
}

/// Upstream: `model_weights.zig:300  pub const DraftLayer`.
pub struct DraftLayer<'a> {
    pub target_kv: u32,
    pub target_index: u32,
    pub heads: mla::HeadRange,
    pub input_norm: Tensor<'a>,
    pub query_low: Tensor<'a>,
    pub query_norm: Tensor<'a>,
    pub query_high: Sliced<'a>,
    pub kv_low: Tensor<'a>,
    pub kv_norm: Tensor<'a>,
    pub absorbed: mla::Weights,
    pub gate: Sliced<'a>,
    pub output: Sliced<'a>,
    pub owns_output: bool,
    pub output_norm: Tensor<'a>,
    pub sinks: [f32; 64],
    pub mlp_norm: Tensor<'a>,
    pub mlp: Mlp<Tensor<'a>>,
}

impl<'a> DraftLayer<'a> {
    /// Upstream: `model_weights.zig:319  DraftLayer.read`.
    ///
    /// # Errors
    /// A layer, rank, checkpoint, MLA, or sink refusal.
    pub fn read(
        model: &'a Loaded,
        layer: u32,
        rank: Rank,
    ) -> Result<DraftLayer<'a>, LoaderError> {
        let target = model.attention_target_layer(loader::Attention::Draft, layer)?;
        let config = &model.config;
        let t = &config.text_config;
        let s = t.head_shape(target);
        let range = ranks::Range::init(
            s.heads as usize,
            rank,
            "Hy4-flash DFly2 attention heads",
        )?;
        let heads = mla::HeadRange {
            first: range.first as u32,
            count: range.count as u32,
        };
        let values = s.heads as usize * s.value as usize;
        let query = (s.non_rotary + s.rotary) as usize;
        let value_start = range.first * s.value as usize;
        let value_end = value_start + range.count * s.value as usize;
        let h = t.hidden_size as usize;
        let r = Reader {
            model,
            prefix: format!("model.dfly_layers.{layer}."),
        };
        let ffn = Reader {
            model,
            prefix: format!("{}mlp.", r.prefix),
        };
        let inner = match config.dfly_intermediate_size {
            Some(v) => v as usize,
            None => t
                .hidden_size
                .checked_mul(3)
                .ok_or(LoaderError::Config(config::Error::Overflow))?
                as usize,
        };
        let o = r.bf16("self_attn.o_proj.weight", &[h, values])?;
        let (output, owns_output) = if rank.world == 1 {
            (sliced(o), false)
        } else {
            (slice::take_cols(&o, value_start, value_end), true)
        };
        let absorbed = mla::read(model, loader::Attention::Draft, layer, heads)?;
        let mut all_sinks = [0f32; 64];
        let _ = model.attention_sink(loader::Attention::Draft, layer, &mut all_sinks)?;
        let mut packed_sinks = [0f32; 64];
        let first = heads.first as usize;
        let count = heads.count as usize;
        let sink = all_sinks
            .get(first..first + count)
            .ok_or(LoaderError::ShortAttentionSinkBuffer)?;
        packed_sinks[..count].copy_from_slice(sink);
        let q = r.bf16(
            "self_attn.q_b_proj.weight",
            &[s.query_rows() as usize, t.q_lora_rank as usize],
        )?;
        let gate = r.bf16("self_attn.linear_gate.weight", &[values, h])?;
        let target_index = config
            .dfly_target_index_layer
            .get(layer as usize)
            .copied()
            .ok_or(LoaderError::Config(config::Error::BadDraftGeometry))?;
        Ok(DraftLayer {
            target_kv: target,
            target_index,
            heads,
            input_norm: r.bf16("input_layernorm.weight", &[h])?,
            query_low: r.bf16("self_attn.q_a_proj.weight", &[t.q_lora_rank as usize, h])?,
            query_norm: r.bf16(
                "self_attn.q_a_layernorm.weight",
                &[t.q_lora_rank as usize],
            )?,
            query_high: slice::take_rows(
                &q,
                &[Span {
                    from: range.first * query,
                    to: (range.first + range.count) * query,
                }],
            ),
            kv_low: r.bf16(
                "self_attn.kv_a_proj_with_mqa.weight",
                &[t.kv_lora_rank as usize + s.rotary as usize, h],
            )?,
            kv_norm: r.bf16(
                "self_attn.kv_a_layernorm.weight",
                &[t.kv_lora_rank as usize],
            )?,
            absorbed,
            gate: slice::take_rows(
                &gate,
                &[Span {
                    from: value_start,
                    to: value_end,
                }],
            ),
            output,
            owns_output,
            output_norm: r.bf16("self_attn.post_proj_norm.weight", &[h])?,
            sinks: packed_sinks,
            mlp_norm: r.bf16("post_attention_layernorm.weight", &[h])?,
            mlp: draft_mlp(&ffn, h, inner)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tensorfold_core::checkpoint::Checkpoint;
    use tensorfold_core::checkpoint_fixture::{self, Entry};

    const FIXTURE: &str = include_str!("../fixtures/config_fixture.json");

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-hy4-weights-{}-{}-{tag}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    /// Port-added: the reader joins prefixes, checks affine geometry, and
    /// builds the layout `Head` names (`model_weights.zig:18,37`).
    #[test]
    fn port_added_reader_prefixes_and_affine_layout_are_checked() {
        let dir = scratch("reader");
        let norm = vec![0u8; 3072 * 2];
        let words = vec![0u8; 2 * 8 * 4];
        let tables = vec![0u8; 4];
        let entries = [
            Entry {
                name: "model.norm.weight",
                dtype: "BF16",
                shape: &[3072],
                bytes: &norm,
            },
            Entry {
                name: "proj.weight",
                dtype: "U32",
                shape: &[2, 8],
                bytes: &words,
            },
            Entry {
                name: "proj.scales",
                dtype: "BF16",
                shape: &[2, 1],
                bytes: &tables,
            },
            Entry {
                name: "proj.biases",
                dtype: "BF16",
                shape: &[2, 1],
                bytes: &tables,
            },
        ];
        checkpoint_fixture::write(&dir.join("model.safetensors"), &entries).expect("write");
        let config = config::parse(FIXTURE.as_bytes()).expect("fixture config");
        let checkpoint = Checkpoint::open(&dir).expect("open");
        let loaded = Loaded {
            config,
            checkpoint,
            bits: 4,
        };
        let r = Reader {
            model: &loaded,
            prefix: "model.".to_owned(),
        };
        let norm = r.bf16("norm.weight", &[3072]).expect("prefixed norm");
        assert_eq!(norm.dtype, DType::BF16);
        let top = Reader {
            model: &loaded,
            prefix: String::new(),
        };
        let affine = top.affine("proj", &[2, 64]).expect("affine layout");
        let host = affine.host();
        assert_eq!(host.words.dtype, DType::U32);
        assert_eq!(host.words.shape, &[2, 8]);
        assert_eq!(host.scales.shape, &[2, 1]);
        assert_eq!(host.biases.shape, &[2, 1]);
        assert_eq!(host.bits, 4);
        assert_eq!(host.group, 64);
        assert!(matches!(
            top.affine("proj", &[2, 65]),
            Err(LoaderError::Rank(ranks::Error::BadHy4ProjectionWidth))
        ));
        assert!(matches!(
            r.bf16("norm.weight", &[3071]),
            Err(LoaderError::Checkpoint(_))
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: `DraftHead.read` names every DFly2 head tensor at the
    /// configured hidden width (`model_weights.zig:276`).
    #[test]
    fn port_added_draft_head_reads_the_named_layout() {
        let dir = scratch("draft-head");
        let mut config = config::parse(FIXTURE.as_bytes()).expect("fixture config");
        config.text_config.hidden_size = 4;
        let h = 4usize;
        let vec_h = vec![0u8; h * 2];
        let vec_2h = vec![0u8; h * h * 2 * 2];
        let vec_hh = vec![0u8; h * h * 2];
        let s_h = [h];
        let s_2h = [h, h * 2];
        let s_hh = [h, h];
        let entries: [(&str, &[usize], &[u8]); 10] = [
            ("model.dfly_layers.mtp_fusion.enorm.weight", &s_h, vec_h.as_slice()),
            ("model.dfly_layers.mtp_fusion.hnorm.weight", &s_h, vec_h.as_slice()),
            ("model.dfly_layers.mtp_fusion.eh_proj.weight", &s_2h, vec_2h.as_slice()),
            ("model.dfly_layers.mtp_fusion.gate", &s_h, vec_h.as_slice()),
            ("model.dfly_layers.final_norm.weight", &s_h, vec_h.as_slice()),
            ("model.dfly_layers.hidden_correction.hidden_norm.weight", &s_h, vec_h.as_slice()),
            ("model.dfly_layers.hidden_correction.embed_norm.weight", &s_h, vec_h.as_slice()),
            ("model.dfly_layers.hidden_correction.gate_proj.weight", &s_2h, vec_2h.as_slice()),
            ("model.dfly_layers.hidden_correction.up_proj.weight", &s_2h, vec_2h.as_slice()),
            ("model.dfly_layers.hidden_correction.down_proj.weight", &s_hh, vec_hh.as_slice()),
        ];
        let owned: Vec<(String, Vec<usize>, &[u8])> = entries
            .iter()
            .map(|(name, shape, bytes)| ((*name).to_owned(), shape.to_vec(), *bytes))
            .collect();
        let fixture: Vec<Entry<'_>> = owned
            .iter()
            .map(|(name, shape, bytes)| Entry {
                name,
                dtype: "BF16",
                shape,
                bytes,
            })
            .collect();
        checkpoint_fixture::write(&dir.join("model.safetensors"), &fixture).expect("write");
        let checkpoint = Checkpoint::open(&dir).expect("open");
        let loaded = Loaded {
            config,
            checkpoint,
            bits: 4,
        };
        let head = DraftHead::read(&loaded).expect("draft head");
        assert_eq!(head.fusion.shape, &[h, h * 2]);
        assert_eq!(head.correction.down.shape, &[h, h]);
        assert!(loader::refuse_leftovers(&loaded.checkpoint, LoaderError::UnusedHy4Tensors).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
