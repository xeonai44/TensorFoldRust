//! The joint schema head's tensors (`joint_head.safetensors`): every name with
//! its exact shape, in one walk.
//!
//! Port of `zig/src/core/joint_schema/tensors.zig` (192 lines).

use crate::joint_schema::config::Config;
use tensorfold_safetensors::{DType, Tensor};

/// One tensor's source: the mapped host Tensor, or a device address on the
/// GPU. Upstream: `tensors.zig:6  pub const Tensor`.
pub type TensorLeaf<'a> = Tensor<'a>;

/// The head's structures over a leaf type.
///
/// Upstream: `tensors.zig:9  pub fn LinearOf`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LinearOf<T> {
    pub weight: T,
    pub bias: Option<T>,
}

/// Upstream: `tensors.zig:12  pub fn NormOf`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NormOf<T> {
    pub weight: T,
    pub bias: T,
}

/// torch's MultiheadAttention: `in_proj` packs the q, k and v projections by
/// rows.
///
/// Upstream: `tensors.zig:16  pub fn AttentionOf`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AttentionOf<T> {
    pub in_weight: T,
    pub in_bias: T,
    pub out: LinearOf<T>,
}

/// Upstream: `tensors.zig:19  pub fn EvidenceOf`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EvidenceOf<T> {
    pub query_norm: NormOf<T>,
    pub memory_norm: NormOf<T>,
    pub attention: AttentionOf<T>,
    pub feedforward_norm: NormOf<T>,
    pub up: LinearOf<T>,
    pub down: LinearOf<T>,
}

/// nn.TransformerDecoderLayer, norm first: self-attention, cross-attention to
/// the memory, feed-forward.
///
/// Upstream: `tensors.zig:23  pub fn DecoderOf`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DecoderOf<T> {
    pub norm1: NormOf<T>,
    pub norm2: NormOf<T>,
    pub norm3: NormOf<T>,
    pub self_attn: AttentionOf<T>,
    pub cross_attn: AttentionOf<T>,
    pub up: LinearOf<T>,
    pub down: LinearOf<T>,
}

/// The whole head over a leaf type.
///
/// Upstream: `tensors.zig:27  pub fn WeightsOf`.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightsOf<T> {
    pub cfg: Config,
    pub hidden_norm: NormOf<T>,
    pub memory: T,
    pub question: T,
    pub option_question: T,
    pub global: T,
    pub option_context: T,
    pub option_lexical: T,
    pub type_embedding: T,
    pub evidence: Vec<EvidenceOf<T>>,
    pub option_summary_norm: NormOf<T>,
    pub layers: Vec<DecoderOf<T>>,
    pub field_norm: NormOf<T>,
    pub option_norm: NormOf<T>,
    pub scorer_up: LinearOf<T>,
    pub scorer_down: LinearOf<T>,
    pub prior_logit_scale: T,
    pub joint_logit_scale: T,
    pub residual_gate: T,
}

pub type Linear<'a> = LinearOf<Tensor<'a>>;
pub type Norm<'a> = NormOf<Tensor<'a>>;
pub type Attention<'a> = AttentionOf<Tensor<'a>>;
pub type Evidence<'a> = EvidenceOf<Tensor<'a>>;
pub type Decoder<'a> = DecoderOf<Tensor<'a>>;
pub type Weights<'a> = WeightsOf<Tensor<'a>>;

/// The head's tensor count: 22 outside the layers, 14 per evidence layer, 18
/// per decoder layer (122 for Clef-Flash).
///
/// Upstream: `tensors.zig:59  pub fn count`.
pub fn count(cfg: Config) -> usize {
    22 + 14 * cfg.routing_layers as usize + 18 * cfg.layers as usize
}

/// What a fill asks for: a full tensor name and its exact shape.
pub trait Source {
    type Item;
    type Error;
    fn take(&mut self, name: &str, shape: &[usize]) -> Result<Self::Item, Self::Error>;
}

/// Every tensor in the safetensors names, each asked of `src.take(name, shape)`.
///
/// Upstream: `tensors.zig:64  pub fn fill`.
///
/// # Errors
/// The source's own refusal.
pub fn fill<'a, S: Source<Item = Tensor<'a>>>(
    
    cfg: Config,
    src: &mut S,
) -> Result<Weights<'a>, S::Error> {
    fill_of(cfg, src)
}

/// `fill` over any leaf: `src.take(name, shape)`, in the safetensors names'
/// order.
///
/// Upstream: `tensors.zig:69  pub fn fillOf`.
///
/// # Errors
/// The source's own refusal.
pub fn fill_of<S: Source>(cfg: Config, src: &mut S) -> Result<WeightsOf<S::Item>, S::Error> {
    let h = cfg.hidden_size as usize;
    let w = cfg.width as usize;
    let f = cfg.feedforward as usize;
    let mut n = Names { src, prefix: String::new() };
    let hidden_norm = n.norm("hidden_norm", h)?;
    let memory = n.take("memory_projection.weight", &[w, h])?;
    let question = n.take("question_projection.weight", &[w, h])?;
    let option_question = n.take("option_question_projection.weight", &[w, h])?;
    let global = n.take("global_projection.weight", &[w, h])?;
    let option_context = n.take("option_context_projection.weight", &[w, h])?;
    let option_lexical = n.take("option_lexical_projection.weight", &[w, h])?;
    let type_embedding = n.take("type_embedding.weight", &[3, w])?;
    let mut evidence = Vec::with_capacity(cfg.routing_layers as usize);
    for i in 0..cfg.routing_layers as usize {
        n.at(format!("evidence_layers.{i}."));
        evidence.push(EvidenceOf {
            query_norm: n.norm("query_norm", w)?,
            memory_norm: n.norm("memory_norm", w)?,
            attention: n.attention("attention", w)?,
            feedforward_norm: n.norm("feedforward_norm", w)?,
            up: n.linear("feedforward.0", f, w)?,
            down: n.linear("feedforward.3", w, f)?,
        });
    }
    n.at(String::new());
    let option_summary_norm = n.norm("option_summary_norm", w)?;
    let mut layers = Vec::with_capacity(cfg.layers as usize);
    for i in 0..cfg.layers as usize {
        n.at(format!("layers.{i}."));
        layers.push(DecoderOf {
            norm1: n.norm("norm1", w)?,
            norm2: n.norm("norm2", w)?,
            norm3: n.norm("norm3", w)?,
            self_attn: n.attention("self_attn", w)?,
            cross_attn: n.attention("multihead_attn", w)?,
            up: n.linear("linear1", f, w)?,
            down: n.linear("linear2", w, f)?,
        });
    }
    n.at(String::new());
    let field_norm = n.norm("field_norm", w)?;
    let option_norm = n.norm("option_norm", w)?;
    let scorer_up = n.linear("residual_scorer.0", w, 4 * w)?;
    let scorer_down = n.linear("residual_scorer.3", 1, w)?;
    let prior_logit_scale = n.take("prior_logit_scale", &[])?;
    let joint_logit_scale = n.take("joint_logit_scale", &[])?;
    let residual_gate = n.take("residual_gate", &[])?;
    Ok(WeightsOf {
        cfg,
        hidden_norm,
        memory,
        question,
        option_question,
        global,
        option_context,
        option_lexical,
        type_embedding,
        evidence,
        option_summary_norm,
        layers,
        field_norm,
        option_norm,
        scorer_up,
        scorer_down,
        prior_logit_scale,
        joint_logit_scale,
        residual_gate,
    })
}

/// Full names under the current layer prefix, each handed to the source with
/// its shape.
///
/// Upstream: `tensors.zig:123  fn Names`.
struct Names<'s, S: Source> {
    src: &'s mut S,
    prefix: String,
}

impl<S: Source> Names<'_, S> {
    fn at(&mut self, prefix: String) {
        self.prefix = prefix;
    }

    fn take(&mut self, name: &str, shape: &[usize]) -> Result<S::Item, S::Error> {
        self.src.take(&format!("{}{name}", self.prefix), shape)
    }

    fn suffixed(&mut self, name: &str, suffix: &str, shape: &[usize]) -> Result<S::Item, S::Error> {
        self.take(&format!("{name}{suffix}"), shape)
    }

    fn norm(&mut self, name: &str, dim: usize) -> Result<NormOf<S::Item>, S::Error> {
        Ok(NormOf {
            weight: self.suffixed(name, ".weight", &[dim])?,
            bias: self.suffixed(name, ".bias", &[dim])?,
        })
    }

    fn linear(&mut self, name: &str, out: usize, r#in: usize) -> Result<LinearOf<S::Item>, S::Error> {
        Ok(LinearOf {
            weight: self.suffixed(name, ".weight", &[out, r#in])?,
            bias: Some(self.suffixed(name, ".bias", &[out])?),
        })
    }

    fn attention(&mut self, name: &str, w: usize) -> Result<AttentionOf<S::Item>, S::Error> {
        let out = format!("{name}.out_proj");
        Ok(AttentionOf {
            in_weight: self.suffixed(name, ".in_proj_weight", &[3 * w, w])?,
            in_bias: self.suffixed(name, ".in_proj_bias", &[3 * w])?,
            out: self.linear(&out, w, w)?,
        })
    }
}

/// A source that only lists: each name and shape appended, a zero-length
/// tensor returned.
///
/// Upstream: `tensors.zig:157  pub const Listing`.
#[derive(Debug, Default)]
pub struct Listing {
    pub names: Vec<String>,
    pub shapes: Vec<Vec<usize>>,
}

impl Source for Listing {
    type Item = Tensor<'static>;
    type Error = std::convert::Infallible;

    fn take(&mut self, name: &str, shape: &[usize]) -> Result<Tensor<'static>, Self::Error> {
        self.names.push(name.to_string());
        self.shapes.push(shape.to_vec());
        // The Tensor's shape borrows its source; the listing owns the shapes
        // for the test's life, so they are leaked to hand the leaf out.
        let shape: &'static [usize] = Box::leak(shape.to_vec().into_boxed_slice());
        Ok(Tensor { dtype: DType::BF16, shape, data: &[] })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// Mirrors `tensors.zig:171`: Clef-Flash's 122 names, unique, with the
    /// release's shapes.
    #[test]
    fn clef_flashs_122_names_are_unique_with_the_releases_shapes() {
        let mut l = Listing::default();
        let _ = fill(Config::CLEF_FLASH, &mut l).unwrap();
        assert_eq!(l.names.len(), 122);
        assert_eq!(count(Config::CLEF_FLASH), l.names.len());
        let mut seen: HashSet<&String> = HashSet::new();
        for n in &l.names {
            assert!(seen.insert(n), "duplicate {n}");
        }
        let spot: [(&str, &[usize]); 8] = [
            ("evidence_layers.1.attention.in_proj_weight", &[3072, 1024]),
            ("layers.3.multihead_attn.out_proj.bias", &[1024]),
            ("residual_scorer.0.weight", &[1024, 4096]),
            ("residual_scorer.3.bias", &[1]),
            ("evidence_layers.0.feedforward.3.weight", &[1024, 4096]),
            ("residual_gate", &[]),
            ("hidden_norm.bias", &[4096]),
            ("type_embedding.weight", &[3, 1024]),
        ];
        for (name, shape) in spot {
            let i = l
                .names
                .iter()
                .position(|n| n == name)
                .unwrap_or_else(|| panic!("no tensor {name}"));
            assert_eq!(l.shapes[i], shape, "for {name}");
        }
    }
}
