//! GLM's DFlash2 drafter graph: incoai's tensor names and shapes, borrowed
//! BF16 tensors and the target's embedding shape read elsewhere.
//!
//! Port of `zig/src/families/glm/metal_dflash_weights.zig` (166 lines,
//! including its four inline walks at `:126`, `:137`, `:147` and `:158`).
//! The graph loader is the shared [`tensorfold_dflash::weights`] graph over
//! `tensorfold_core::dflash_checkpoint`; this module adds GLM's embedding
//! record whose bytes belong to the target and whose shape alone is checked.
//! No Metal import or device call is involved.
//!
//! Labelled adaptations:
//! - [`names`] returns an owned `Vec<String>` in the shared port, so Zig's
//!   `freeNames` has no separate Rust function (the `Vec` drops itself).
//! - [`embed_binding`] returns an owned [`EmbedBinding`] carrying the
//!   `[vocab, hidden]` shape array (Zig's fixed `ck.Linear` shape array);
//!   [`EmbedBinding::linear`] lends it as core `dflash_checkpoint::Linear`.
//! - [`load`] mirrors GLM's own `load` (`c.check`, shared `inventory`,
//!   `embedShape`, then the borrowed BF16 layer/global tensor checks over
//!   core `dflash_checkpoint::shape`) using the shared `weights` types and
//!   helpers. It does not delegate to shared `weights::load`, whose dense
//!   `target` check also requires the embedding's bytes to match its shape;
//!   GLM's embedding record intentionally carries the shape alone.

use tensorfold_core::dflash_checkpoint::{self, DType, Linear, Source, Tensor};
use tensorfold_dflash::config::Config;
use tensorfold_dflash::weights;

pub use tensorfold_dflash::weights::{Graph, Inventory, Layer, names};

/// The graph's refused load (shared weights error set).
pub use tensorfold_dflash::weights::Error;

/// The graph's embedding record: GLM's backend reads the target's own affine,
/// so this carries the shape alone.
///
/// Upstream: `metal_dflash_weights.zig:15  pub fn embedBinding`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbedBinding {
    pub dtype: DType,
    pub shape: [usize; 2],
}

impl EmbedBinding {
    /// The record as core's embedding linear, with no bytes.
    #[must_use]
    pub fn linear(&self) -> Linear<'_> {
        Linear::Dense(Tensor {
            dtype: self.dtype,
            shape: &self.shape,
            data: &[],
        })
    }
}

/// The graph's embedding record: shape alone, BF16.
///
/// Upstream: `metal_dflash_weights.zig:15  pub fn embedBinding`.
#[must_use]
pub fn embed_binding(c: Config) -> EmbedBinding {
    EmbedBinding {
        dtype: DType::BF16,
        shape: [c.vocab as usize, c.hidden as usize],
    }
}

/// The embedding record names the target's table; its bytes belong to the
/// target, so only its shape is checked.
///
/// Upstream: `metal_dflash_weights.zig:49  fn embedShape`.
///
/// # Errors
/// [`Error::TargetBinding`] for a quantized record or a dense shape of
/// another rank, vocabulary or width.
pub fn embed_shape(p: &Linear<'_>, c: Config) -> Result<(), Error> {
    match p {
        Linear::Dense(t) => {
            if t.shape.len() != 2
                || t.shape[0] != c.vocab as usize
                || t.shape[1] != c.hidden as usize
            {
                return Err(Error::TargetBinding);
            }
            Ok(())
        }
        Linear::Quantized { .. } => Err(Error::TargetBinding),
    }
}

/// One tensor of BF16 and the declared shape.
///
/// Upstream: `metal_dflash_weights.zig:36  fn get`.
fn get<'a, S: Source + ?Sized>(
    src: &'a S,
    name: &str,
    dims: &[usize],
) -> Result<Tensor<'a>, Error> {
    let t = src.get(name)?;
    if t.dtype != DType::BF16 {
        return Err(Error::DraftNativeDType);
    }
    dflash_checkpoint::shape(&t, dims)?;
    Ok(t)
}

/// `layers.i.suffix` of the declared shape.
///
/// Upstream: `metal_dflash_weights.zig:43  fn layerTensor`.
fn layer_tensor<'a, S: Source + ?Sized>(
    src: &'a S,
    i: usize,
    suffix: &str,
    dims: &[usize],
) -> Result<Tensor<'a>, Error> {
    get(src, &format!("layers.{i}.{suffix}"), dims)
}

/// incoai's drafter graph from `source`, whose tensors are borrowed BF16
/// views of the drafter's checkpoint.
///
/// Upstream: `metal_dflash_weights.zig:59  pub fn load`.
///
/// # Errors
/// A shared config/inventory refusal, [`Error::TargetBinding`] for a
/// quantized or wrong-shape embedding record, or a tensor dtype/shape
/// refusal.
pub fn load<'a, S: Source + ?Sized>(
    source: Inventory<'a, S>,
    c: Config,
    embed: Linear<'a>,
) -> Result<Graph<'a>, Error> {
    c.check()?;
    weights::inventory(source.names, &c)?;
    embed_shape(&embed, c)?;
    let src = source.source;
    let mut layers = Vec::with_capacity(c.layers as usize);
    for i in 0..c.layers as usize {
        let hidden = c.hidden as usize;
        let q_width = c.q_width() as usize;
        let kv_width = c.kv_width() as usize;
        let dynamic_width = c.dynamic_width() as usize;
        layers.push(Layer {
            input_norm: layer_tensor(src, i, "input_layernorm.weight", &[hidden])?,
            post_norm: layer_tensor(src, i, "post_attention_layernorm.weight", &[hidden])?,
            attention: weights::Attention {
                q: layer_tensor(src, i, "self_attn.q_proj.weight", &[q_width, hidden])?,
                k: layer_tensor(src, i, "self_attn.k_proj.weight", &[kv_width, hidden])?,
                v: layer_tensor(src, i, "self_attn.v_proj.weight", &[kv_width, hidden])?,
                o: layer_tensor(src, i, "self_attn.o_proj.weight", &[hidden, q_width])?,
                q_norm: layer_tensor(src, i, "self_attn.q_norm.weight", &[c.head_dim as usize])?,
                k_norm: layer_tensor(src, i, "self_attn.k_norm.weight", &[c.head_dim as usize])?,
            },
            mlp: weights::Mlp {
                gate: layer_tensor(
                    src,
                    i,
                    "mlp.gate_proj.weight",
                    &[c.intermediate as usize, hidden],
                )?,
                up: layer_tensor(
                    src,
                    i,
                    "mlp.up_proj.weight",
                    &[c.intermediate as usize, hidden],
                )?,
                down: layer_tensor(
                    src,
                    i,
                    "mlp.down_proj.weight",
                    &[hidden, c.intermediate as usize],
                )?,
            },
            attention_conv: weights::Conv {
                projection: layer_tensor(
                    src,
                    i,
                    "attention_conv.kernel_projection.weight",
                    &[dynamic_width, hidden],
                )?,
                base: layer_tensor(src, i, "attention_conv.base_kernel", &[2, 2, hidden])?,
            },
            mlp_conv: weights::Conv {
                projection: layer_tensor(
                    src,
                    i,
                    "mlp_conv.kernel_projection.weight",
                    &[dynamic_width, hidden],
                )?,
                base: layer_tensor(src, i, "mlp_conv.base_kernel", &[2, 2, hidden])?,
            },
        });
    }
    Ok(Graph {
        config: c,
        layers,
        fusion: get(
            src,
            "fc.weight",
            &[c.hidden as usize, c.tap_width() as usize],
        )?,
        hidden_norm: get(src, "hidden_norm.weight", &[c.hidden as usize])?,
        norm: get(src, "norm.weight", &[c.hidden as usize])?,
        hidden_projection: get(
            src,
            "candidate_selector.hidden_projection.weight",
            &[c.rank as usize, c.hidden as usize],
        )?,
        predecessor: get(
            src,
            "candidate_selector.predecessor_codebook",
            &[c.vocab as usize, c.rank as usize],
        )?,
        successor: get(
            src,
            "candidate_selector.successor_codebook",
            &[c.vocab as usize, c.rank as usize],
        )?,
        embed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::dflash_affine::Spec;
    use tensorfold_core::dflash_checkpoint::Error as CheckpointError;

    fn toy() -> Config {
        Config {
            hidden: 64,
            intermediate: 128,
            vocab: 64,
            heads: 8,
            kv_heads: 4,
            head_dim: 8,
            mask: 63,
            window: 16,
            rank: 16,
            topk: 2,
            target_layers: 45,
            taps: crate::dflash_config::STOCK.taps,
            tap_count: 5,
            ..Config::default()
        }
    }

    struct TestTensor {
        dtype: DType,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    struct Store {
        keys: Vec<String>,
        tensors: Vec<TestTensor>,
        config: Config,
    }

    impl Store {
        fn init(c: Config) -> Store {
            let keys = names(&c);
            let mut tensors = Vec::with_capacity(keys.len());
            for name in &keys {
                let shape = dims(&c, name);
                let mut count: usize = 2;
                for n in &shape {
                    count = count.checked_mul(*n).expect("tiny tensor size");
                }
                tensors.push(TestTensor {
                    dtype: DType::BF16,
                    shape,
                    bytes: vec![0u8; count],
                });
            }
            Store {
                keys,
                tensors,
                config: c,
            }
        }

        fn graph<'a>(&'a self, embed: &'a EmbedBinding) -> Result<Graph<'a>, Error> {
            load(
                Inventory {
                    source: self,
                    names: &self.keys,
                },
                self.config,
                embed.linear(),
            )
        }
    }

    impl Source for Store {
        fn get(&self, name: &str) -> Result<Tensor<'_>, CheckpointError> {
            for (i, key) in self.keys.iter().enumerate() {
                if key == name {
                    let t = &self.tensors[i];
                    return Ok(Tensor {
                        dtype: t.dtype,
                        shape: &t.shape,
                        data: &t.bytes,
                    });
                }
            }
            Err(CheckpointError::MissingTensor)
        }
    }

    /// Upstream's toy tensor shapes (`metal_dflash_weights.zig:110`).
    fn dims(t: &Config, name: &str) -> Vec<usize> {
        if name == "fc.weight" {
            return vec![t.hidden as usize, t.tap_width() as usize];
        }
        if name == "candidate_selector.hidden_projection.weight" {
            return vec![t.rank as usize, t.hidden as usize];
        }
        if name.starts_with("candidate_selector.") {
            return vec![t.vocab as usize, t.rank as usize];
        }
        if name.ends_with("base_kernel") {
            return vec![2, 2, t.hidden as usize];
        }
        if name.ends_with("kernel_projection.weight") {
            return vec![t.dynamic_width() as usize, t.hidden as usize];
        }
        if name.ends_with("q_proj.weight") {
            return vec![t.q_width() as usize, t.hidden as usize];
        }
        if name.ends_with("k_proj.weight") || name.ends_with("v_proj.weight") {
            return vec![t.kv_width() as usize, t.hidden as usize];
        }
        if name.ends_with("o_proj.weight") {
            return vec![t.hidden as usize, t.q_width() as usize];
        }
        if name.ends_with("gate_proj.weight") || name.ends_with("up_proj.weight") {
            return vec![t.intermediate as usize, t.hidden as usize];
        }
        if name.ends_with("down_proj.weight") {
            return vec![t.hidden as usize, t.intermediate as usize];
        }
        if name.ends_with("q_norm.weight") || name.ends_with("k_norm.weight") {
            return vec![t.head_dim as usize];
        }
        vec![t.hidden as usize]
    }

    /// Mirrors `metal_dflash_weights.zig:126` test "incoai's names and shapes
    /// load as one borrowed BF16 graph".
    #[test]
    fn incoais_names_and_shapes_load_as_one_borrowed_bf16_graph() {
        let s = Store::init(toy());
        let embed = embed_binding(toy());
        let g = s.graph(&embed).unwrap();
        assert_eq!(81, s.keys.len());
        assert_eq!(s.tensors[0].bytes.as_ptr(), g.fusion.data.as_ptr());
        assert!(g.native_bytes().unwrap() > 0);
    }

    /// Mirrors `metal_dflash_weights.zig:137` test "a missing, duplicated or
    /// foreign tensor name is refused before any weight is read".
    #[test]
    fn a_missing_duplicated_or_foreign_tensor_name_is_refused_before_any_weight_is_read() {
        let mut s = Store::init(toy());
        let embed = embed_binding(toy());
        let previous = s.keys[0].clone();
        s.keys[0] = s.keys[1].clone();
        assert_eq!(Err(Error::DraftTensorCoverage), s.graph(&embed).map(|_| ()));
        s.keys[0] = previous;
    }

    /// Mirrors `metal_dflash_weights.zig:147` test "a tensor of another dtype
    /// or shape cannot be cast into the graph".
    #[test]
    fn a_tensor_of_another_dtype_or_shape_cannot_be_cast_into_the_graph() {
        let mut s = Store::init(toy());
        let embed = embed_binding(toy());
        s.tensors[0].dtype = DType::F16;
        assert_eq!(Err(Error::DraftNativeDType), s.graph(&embed).map(|_| ()));
        s.tensors[0].dtype = DType::BF16;
        s.tensors[0].shape[1] -= 1;
        assert_eq!(Err(Error::ProjectionShape), s.graph(&embed).map(|_| ()));
    }

    /// Mirrors `metal_dflash_weights.zig:158` test "an embedding record of
    /// another vocabulary or width is refused by the target binding".
    #[test]
    fn an_embedding_record_of_another_vocabulary_or_width_is_refused_by_the_target_binding() {
        let s = Store::init(toy());
        let mut wide = embed_binding(toy());
        wide.shape[0] += 1;
        assert_eq!(
            Err(Error::TargetBinding),
            load(
                Inventory {
                    source: &s,
                    names: &s.keys,
                },
                toy(),
                wide.linear(),
            )
            .map(|_| ())
        );
        let t = Tensor {
            dtype: DType::BF16,
            shape: &[1, 1],
            data: &[],
        };
        let quantized = Linear::Quantized {
            weight: t.clone(),
            scales: t.clone(),
            biases: t,
            format: Spec {
                bits: 4,
                group_size: 64,
            },
        };
        assert_eq!(
            Err(Error::TargetBinding),
            load(
                Inventory {
                    source: &s,
                    names: &s.keys,
                },
                toy(),
                quantized,
            )
            .map(|_| ())
        );
    }
}
