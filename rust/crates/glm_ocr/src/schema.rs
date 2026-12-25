//! Tensor admission for all 526 BF16 tensors, including the checkpoint's MTP block.
//!
//! Port of `zig/src/families/glm_ocr/schema.zig` (79 lines).

use std::collections::BTreeMap;

use tensorfold_safetensors::dtype::DType;

use crate::config as c;

pub const TEXT: &str = "model.language_model.";
pub const VISUAL: &str = "model.visual.";
pub const MTP: &str = "model.language_model.layers.16.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingGlmOcrTensor,
    BadGlmOcrTensor,
    UnexpectedGlmOcrTensor,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::MissingGlmOcrTensor => "MissingGlmOcrTensor",
            Error::BadGlmOcrTensor => "BadGlmOcrTensor",
            Error::UnexpectedGlmOcrTensor => "UnexpectedGlmOcrTensor",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub dtype: DType,
    pub shape: Vec<usize>,
}

pub trait Sink {
    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<(), Error>;
}

fn linear(
    sink: &mut impl Sink,
    stem: &str,
    sub: &str,
    shape: &[usize],
    bias: bool,
) -> Result<(), Error> {
    sink.tensor(&format!("{stem}{sub}.weight"), shape)?;
    if bias {
        sink.tensor(&format!("{stem}{sub}.bias"), &shape[..1])?;
    }
    Ok(())
}

/// Upstream: `schema.zig  pub fn each`.
pub fn each(sink: &mut impl Sink) -> Result<(), Error> {
    sink.tensor("lm_head.weight", &[c::VOCAB, c::HIDDEN as usize])?;
    sink.tensor(&format!("{TEXT}embed_tokens.weight"), &[c::VOCAB, c::HIDDEN as usize])?;
    sink.tensor(&format!("{TEXT}norm.weight"), &[c::HIDDEN as usize])?;
    for i in 0..c::LAYERS + 1 {
        let stem = format!("{TEXT}layers.{i}.");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "post_self_attn_layernorm",
            "post_mlp_layernorm",
        ] {
            linear(sink, &stem, norm, &[c::HIDDEN as usize], false)?;
        }
        linear(sink, &stem, "self_attn.q_proj", &[c::QUERY, c::HIDDEN as usize], false)?;
        linear(sink, &stem, "self_attn.k_proj", &[c::KV, c::HIDDEN as usize], false)?;
        linear(sink, &stem, "self_attn.v_proj", &[c::KV, c::HIDDEN as usize], false)?;
        linear(sink, &stem, "self_attn.o_proj", &[c::HIDDEN as usize, c::QUERY], false)?;
        linear(sink, &stem, "mlp.gate_up_proj", &[c::FFN * 2, c::HIDDEN as usize], false)?;
        linear(sink, &stem, "mlp.down_proj", &[c::HIDDEN as usize, c::FFN], false)?;
    }
    sink.tensor(&format!("{MTP}eh_proj.weight"), &[c::HIDDEN as usize, 2 * c::HIDDEN as usize])?;
    sink.tensor(&format!("{MTP}embed_tokens.weight"), &[c::VOCAB, c::HIDDEN as usize])?;
    sink.tensor(&format!("{MTP}enorm.weight"), &[c::HIDDEN as usize])?;
    sink.tensor(&format!("{MTP}hnorm.weight"), &[c::HIDDEN as usize])?;
    sink.tensor(&format!("{MTP}shared_head.head.weight"), &[c::VOCAB, c::HIDDEN as usize])?;
    sink.tensor(&format!("{MTP}shared_head.norm.weight"), &[c::HIDDEN as usize])?;
    linear(sink, VISUAL, "patch_embed.proj", &[c::VISION_HIDDEN, 3, c::TEMPORAL, c::PATCH, c::PATCH], true)?;
    linear(sink, VISUAL, "post_layernorm", &[c::VISION_HIDDEN], false)?;
    linear(sink, VISUAL, "downsample", &[c::HIDDEN as usize, c::VISION_HIDDEN, c::MERGE, c::MERGE], true)?;
    linear(sink, VISUAL, "merger.proj", &[c::HIDDEN as usize, c::HIDDEN as usize], false)?;
    linear(sink, VISUAL, "merger.post_projection_norm", &[c::HIDDEN as usize], true)?;
    linear(sink, VISUAL, "merger.gate_proj", &[c::FFN, c::HIDDEN as usize], false)?;
    linear(sink, VISUAL, "merger.up_proj", &[c::FFN, c::HIDDEN as usize], false)?;
    linear(sink, VISUAL, "merger.down_proj", &[c::HIDDEN as usize, c::FFN], false)?;
    for i in 0..c::VISION_LAYERS {
        let stem = format!("{VISUAL}blocks.{i}.");
        linear(sink, &stem, "norm1", &[c::VISION_HIDDEN], false)?;
        linear(sink, &stem, "norm2", &[c::VISION_HIDDEN], false)?;
        linear(sink, &stem, "attn.q_norm", &[c::VISION_HEAD_DIM], false)?;
        linear(sink, &stem, "attn.k_norm", &[c::VISION_HEAD_DIM], false)?;
        linear(sink, &stem, "attn.qkv", &[3 * c::VISION_HIDDEN, c::VISION_HIDDEN], true)?;
        linear(sink, &stem, "attn.proj", &[c::VISION_HIDDEN, c::VISION_HIDDEN], true)?;
        linear(sink, &stem, "mlp.gate_proj", &[c::VISION_FFN, c::VISION_HIDDEN], true)?;
        linear(sink, &stem, "mlp.up_proj", &[c::VISION_FFN, c::VISION_HIDDEN], true)?;
        linear(sink, &stem, "mlp.down_proj", &[c::VISION_HIDDEN, c::VISION_FFN], true)?;
    }
    Ok(())
}

pub struct Emitter(BTreeMap<String, Entry>);

impl Sink for Emitter {
    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<(), Error> {
        self.0.insert(
            name.to_string(),
            Entry {
                dtype: DType::BF16,
                shape: shape.to_vec(),
            },
        );
        Ok(())
    }
}

/// Port test helper: the complete BF16 header fixture.
#[must_use]
pub fn fixture() -> BTreeMap<String, Entry> {
    let mut e = Emitter(BTreeMap::new());
    each(&mut e).unwrap();
    e.0
}

struct Checker<'a> {
    header: &'a BTreeMap<String, Entry>,
    count: usize,
}

impl Sink for Checker<'_> {
    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<(), Error> {
        let t = self.header.get(name).ok_or(Error::MissingGlmOcrTensor)?;
        if t.dtype != DType::BF16 || t.shape.as_slice() != shape {
            return Err(Error::BadGlmOcrTensor);
        }
        self.count += 1;
        Ok(())
    }
}

/// Upstream: `schema.zig  pub fn validate`.
pub fn validate(header: &BTreeMap<String, Entry>) -> Result<(), Error> {
    let mut c = Checker { header, count: 0 };
    each(&mut c)?;
    if c.count != header.len() {
        return Err(Error::UnexpectedGlmOcrTensor);
    }
    Ok(())
}
