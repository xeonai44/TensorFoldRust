//! Exact partitions of Hy4-flash attention heads and routed experts.
//!
//! Port of `zig/src/families/hy4_flash/rank_weights.zig` (142 lines):
//! [`Range`], [`Affine`], [`Attention`], [`Experts`] and [`affine`].

use std::borrow::Cow;

use tensorfold_core::quant::mlx_dequant::Host;
use tensorfold_core::quant::slice::{self, Rank, Sliced, Span};
use tensorfold_safetensors::{DType, Tensor};

use crate::config::FeedForward;
use crate::loader::{Error as LoaderError, Loaded};
use crate::mla_weights::HeadRange;

const GROUP: usize = 64;

/// The module's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadHy4Rank,
    UnevenSplit,
    BadHy4ExpertLayer,
    BadHy4ProjectionWidth,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadHy4Rank => "BadHy4Rank",
            Error::UnevenSplit => "UnevenSplit",
            Error::BadHy4ExpertLayer => "BadHy4ExpertLayer",
            Error::BadHy4ProjectionWidth => "BadHy4ProjectionWidth",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl From<tensorfold_core::quant::slice::UnevenSplit> for Error {
    fn from(_: tensorfold_core::quant::slice::UnevenSplit) -> Self {
        Error::UnevenSplit
    }
}

/// Upstream: `rank_weights.zig:12  pub const Range`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub first: usize,
    pub count: usize,
}

impl Range {
    /// Upstream: `rank_weights.zig:17  Range.init`.
    ///
    /// # Errors
    /// [`Error::BadHy4Rank`] for a zero world, a rank past it or an empty
    /// whole, or the slice module's uneven-split refusal.
    pub fn init(whole: usize, rank: Rank, name: &str) -> Result<Range, Error> {
        if rank.world == 0 || rank.rank >= rank.world || whole == 0 {
            return Err(Error::BadHy4Rank);
        }
        let count = slice::even(whole, rank.world, name)?;
        Ok(Range {
            first: rank.rank * count,
            count,
        })
    }

    /// Upstream: `rank_weights.zig:24  Range.span`.
    #[must_use]
    pub fn span(self, width: usize) -> Span {
        Span {
            from: self.first * width,
            to: (self.first + self.count) * width,
        }
    }
}

/// An affine projection's three tensors as the checkpoint holds them, whole
/// or cut; the port's owned cut shape (upstream `core.quant.mlx.Host`).
#[derive(Clone, Debug)]
pub struct Affine<'a> {
    pub words: Sliced<'a>,
    pub scales: Sliced<'a>,
    pub biases: Sliced<'a>,
    pub bits: u8,
    pub group: u16,
}

fn sliced<'a>(t: Tensor<'a>) -> Sliced<'a> {
    Sliced {
        dtype: t.dtype,
        shape: t.shape.to_vec(),
        data: Cow::Borrowed(t.data),
    }
}

impl<'a> Affine<'a> {
    /// The host view borrowing this affine's stored bytes.
    #[must_use]
    pub fn host(&self) -> Host<'_> {
        Host {
            words: Tensor {
                dtype: self.words.dtype,
                shape: &self.words.shape,
                data: &self.words.data,
            },
            scales: Tensor {
                dtype: self.scales.dtype,
                shape: &self.scales.shape,
                data: &self.scales.data,
            },
            biases: Tensor {
                dtype: self.biases.dtype,
                shape: &self.biases.shape,
                data: &self.biases.data,
            },
            bits: self.bits,
            group: self.group,
        }
    }

    /// Wrap a core host projection as the crate's affine view.
    #[must_use]
    pub fn from_host(h: Host<'a>) -> Affine<'a> {
        Affine {
            words: sliced(h.words),
            scales: sliced(h.scales),
            biases: sliced(h.biases),
            bits: h.bits,
            group: h.group,
        }
    }
}

fn owned<'a>(s: Sliced<'_>) -> Sliced<'a> {
    Sliced {
        dtype: s.dtype,
        shape: s.shape,
        data: Cow::Owned(s.data.into_owned()),
    }
}

fn take_rows<'a>(p: &Affine<'a>, span: Span) -> Affine<'a> {
    let host = p.host();
    Affine {
        words: owned(slice::take_rows(&host.words, &[span])),
        scales: owned(slice::take_rows(&host.scales, &[span])),
        biases: owned(slice::take_rows(&host.biases, &[span])),
        bits: p.bits,
        group: p.group,
    }
}

fn take_cols<'a>(p: &Affine<'a>, cols: Span) -> Result<Affine<'a>, LoaderError> {
    let group = usize::from(p.group);
    if cols.from % group != 0 || cols.to % group != 0 {
        return Err(LoaderError::Rank(Error::BadHy4ProjectionWidth));
    }
    let host = p.host();
    let bits = usize::from(p.bits);
    Ok(Affine {
        words: owned(slice::take_cols(
            &host.words,
            cols.from * bits / 32,
            cols.to * bits / 32,
        )),
        scales: owned(slice::take_cols(
            &host.scales,
            cols.from / group,
            cols.to / group,
        )),
        biases: owned(slice::take_cols(
            &host.biases,
            cols.from / group,
            cols.to / group,
        )),
        bits: p.bits,
        group: p.group,
    })
}

/// Upstream: `rank_weights.zig:32  pub const Attention`.
#[derive(Clone, Debug)]
pub struct Attention<'a> {
    pub heads: HeadRange,
    pub query: Affine<'a>,
    pub gate: Affine<'a>,
    pub output: Affine<'a>,
    pub owns_output: bool,
}

impl<'a> Attention<'a> {
    /// Upstream: `rank_weights.zig:35  Attention.load`.
    ///
    /// # Errors
    /// [`Error::BadHy4Rank`], [`Error::UnevenSplit`],
    /// [`Error::BadHy4ProjectionWidth`], or a loader refusal.
    pub fn load(model: &'a Loaded, layer: u32, rank: Rank) -> Result<Attention<'a>, LoaderError> {
        model.attention_target_layer(crate::loader::Attention::Target, layer)?;
        let config = &model.config.text_config;
        let shape = config.head_shape(layer);
        let heads = Range::init(
            shape.heads as usize,
            rank,
            "Hy4-flash attention heads",
        )?;
        let query_stride = (shape.non_rotary + shape.rotary) as usize;
        let value_width = shape.value as usize;
        let prefix = format!("model.layers.{layer}.self_attn.");
        let query = affine(
            model,
            &format!("{prefix}q_b_proj"),
            &[
                shape.heads as usize * query_stride,
                config.q_lora_rank as usize,
            ],
        )?;
        let gate = affine(
            model,
            &format!("{prefix}linear_gate"),
            &[
                shape.heads as usize * value_width,
                config.hidden_size as usize,
            ],
        )?;
        let output = affine(
            model,
            &format!("{prefix}o_proj"),
            &[
                config.hidden_size as usize,
                shape.heads as usize * value_width,
            ],
        )?;
        let heads = HeadRange {
            first: heads.first as u32,
            count: heads.count as u32,
        };
        let range = Range {
            first: heads.first as usize,
            count: heads.count as usize,
        };
        Ok(Attention {
            heads,
            query: take_rows(&query, range.span(query_stride)),
            gate: take_rows(&gate, range.span(value_width)),
            output: if rank.world == 1 {
                output
            } else {
                take_cols(&output, range.span(value_width))?
            },
            owns_output: rank.world != 1,
        })
    }
}

/// Upstream: `rank_weights.zig:75  pub const Experts`.
#[derive(Clone, Debug)]
pub struct Experts<'a> {
    pub ids: Range,
    pub gate_up: Affine<'a>,
    pub down: Affine<'a>,
}

impl<'a> Experts<'a> {
    /// Upstream: `rank_weights.zig:78  Experts.load`.
    ///
    /// # Errors
    /// [`Error::BadHy4ExpertLayer`], [`Error::BadHy4Rank`],
    /// [`Error::UnevenSplit`], [`Error::BadHy4ProjectionWidth`], or a loader
    /// refusal.
    pub fn load(model: &'a Loaded, layer: u32, rank: Rank) -> Result<Experts<'a>, LoaderError> {
        model.attention_target_layer(crate::loader::Attention::Target, layer)?;
        let config = &model.config.text_config;
        if config.mlp_layer_types[layer as usize] != FeedForward::Sparse {
            return Err(LoaderError::Rank(Error::BadHy4ExpertLayer));
        }
        let total = config.n_routed_experts as usize;
        let width = config.moe_intermediate_size as usize;
        let latent = config.routed_expert_hidden_size as usize;
        let ids = Range::init(total, rank, "Hy4-flash routed experts")?;
        let prefix = format!("model.layers.{layer}.mlp.experts.");
        let gate_up = affine(
            model,
            &format!("{prefix}gate_up_proj"),
            &[total, width * 2, latent],
        )?;
        let down = affine(
            model,
            &format!("{prefix}down_proj"),
            &[total, latent, width],
        )?;
        Ok(Experts {
            ids,
            gate_up: take_rows(&gate_up, ids.span(1)),
            down: take_rows(&down, ids.span(1)),
        })
    }
}

/// Upstream: `rank_weights.zig:98  pub fn affine`.
///
/// # Errors
/// [`Error::BadHy4ProjectionWidth`] for a bad rank or width, or a checkpoint
/// refusal.
pub fn affine<'a>(
    model: &'a Loaded,
    key: &str,
    dims: &[usize],
) -> Result<Affine<'a>, LoaderError> {
    if dims.len() < 2 || dims.len() > 3 {
        return Err(LoaderError::Rank(Error::BadHy4ProjectionWidth));
    }
    let mut shape = [0usize; 3];
    shape[..dims.len()].copy_from_slice(dims);
    let k = dims[dims.len() - 1];
    if k == 0 || k % GROUP != 0 {
        return Err(LoaderError::Rank(Error::BadHy4ProjectionWidth));
    }
    let bits = usize::from(model.bits);
    shape[dims.len() - 1] = k
        .checked_mul(bits)
        .ok_or(LoaderError::Rank(Error::BadHy4ProjectionWidth))?
        / 32;
    let words = model
        .checkpoint
        .expect(&format!("{key}.weight"), DType::U32, &shape[..dims.len()])?;
    shape[dims.len() - 1] = k / GROUP;
    let scales = model
        .checkpoint
        .expect(&format!("{key}.scales"), DType::BF16, &shape[..dims.len()])?;
    let biases = model
        .checkpoint
        .expect(&format!("{key}.biases"), DType::BF16, &shape[..dims.len()])?;
    Ok(Affine::from_host(Host {
        words,
        scales,
        biases,
        bits: model.bits,
        group: GROUP as u16,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::quant::slice::{Rank, Span};

    /// Upstream: rank_weights.zig:136 "both rank cuts align attention and
    /// routed expert partitions".
    #[test]
    fn both_rank_cuts_align_attention_and_routed_expert_partitions() {
        assert_eq!(
            Range::init(32, Rank { rank: 1, world: 2 }, "sparse").unwrap(),
            Range {
                first: 16,
                count: 16
            }
        );
        assert_eq!(
            Range::init(64, Rank { rank: 0, world: 2 }, "sliding").unwrap(),
            Range {
                first: 0,
                count: 32
            }
        );
        let ids = Range::init(512, Rank { rank: 1, world: 2 }, "experts").unwrap();
        assert_eq!(
            ids.span(1),
            Span {
                from: 256,
                to: 512
            }
        );
        assert_eq!(
            Range::init(32, Rank { rank: 0, world: 0 }, "sparse"),
            Err(Error::BadHy4Rank)
        );
    }

    /// Port-added: a rank past the world and an uneven split are refused.
    #[test]
    fn port_added_range_refuses_bad_rank_and_uneven_split() {
        assert_eq!(
            Range::init(32, Rank { rank: 2, world: 2 }, "sparse"),
            Err(Error::BadHy4Rank)
        );
        assert_eq!(
            Range::init(5, Rank { rank: 0, world: 2 }, "sparse"),
            Err(Error::UnevenSplit)
        );
    }
}
