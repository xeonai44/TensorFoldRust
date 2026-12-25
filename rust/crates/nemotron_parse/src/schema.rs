//! Every tensor required by the pinned RADIO/mBART graph, before device allocation.
//!
//! Port of `zig/src/families/nemotron_parse/schema.zig` (89 lines).

use std::collections::BTreeMap;

use tensorfold_safetensors::dtype::DType;

use crate::config as c;

pub const RADIO: &str = "encoder.model_encoder.radio_model.";
pub const TOWER: &str = "encoder.model_encoder.radio_model.model.";
pub const PATCH_GENERATOR: &str = "encoder.model_encoder.radio_model.model.patch_generator.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingParseTensor,
    BadParseTensor,
    UnexpectedParseTensor,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::MissingParseTensor => "MissingParseTensor",
            Error::BadParseTensor => "BadParseTensor",
            Error::UnexpectedParseTensor => "UnexpectedParseTensor",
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

/// One expected tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

/// A sink the schema emits its expected tensors into.
pub trait Sink {
    fn tensor(&mut self, name: &str, dtype: DType, shape: &[usize]) -> Result<(), Error>;
}

fn norm(sink: &mut impl Sink, stem: &str, n: usize) -> Result<(), Error> {
    for end in ["weight", "bias"] {
        sink.tensor(&format!("{stem}.{end}"), DType::F32, &[n])?;
    }
    Ok(())
}

fn linear(sink: &mut impl Sink, stem: &str, shape: &[usize], n: usize) -> Result<(), Error> {
    sink.tensor(&format!("{stem}.weight"), DType::F32, shape)?;
    sink.tensor(&format!("{stem}.bias"), DType::F32, &[n])
}

fn sub_norm(sink: &mut impl Sink, stem: &str, sub: &str, n: usize) -> Result<(), Error> {
    norm(sink, &format!("{stem}.{sub}"), n)
}

fn sub_linear(
    sink: &mut impl Sink,
    stem: &str,
    sub: &str,
    n: usize,
    k: usize,
) -> Result<(), Error> {
    linear(sink, &format!("{stem}.{sub}"), &[n, k], n)
}

/// Emit the complete expected schema.
///
/// Upstream: `schema.zig  pub fn each`.
pub fn each(sink: &mut impl Sink) -> Result<(), Error> {
    sink.tensor(
        "decoder.embed_tokens.weight",
        DType::F32,
        &[c::VOCAB, c::HIDDEN as usize],
    )?;
    for stem in ["decoder.layer_norm", "decoder.layernorm_embedding"] {
        norm(sink, stem, c::HIDDEN as usize)?;
    }
    sink.tensor(
        &format!("{RADIO}summary_idxs"),
        DType::I64,
        &[2],
    )?;
    sink.tensor(
        &format!("{RADIO}input_conditioner.norm_mean"),
        DType::F32,
        &[3, 1, 1],
    )?;
    sink.tensor(
        &format!("{RADIO}input_conditioner.norm_std"),
        DType::F32,
        &[3, 1, 1],
    )?;
    sink.tensor(
        &format!("{PATCH_GENERATOR}cls_token.token"),
        DType::F32,
        &[c::VISION_PREFIX as usize, c::VISION_HIDDEN as usize],
    )?;
    sink.tensor(
        &format!("{PATCH_GENERATOR}embedder.weight"),
        DType::F32,
        &[c::VISION_HIDDEN as usize, 768],
    )?;
    sink.tensor(
        &format!("{PATCH_GENERATOR}pos_embed"),
        DType::F32,
        &[1, 128 * 128, c::VISION_HIDDEN as usize],
    )?;
    linear(sink, "encoder.conv1", &[c::HIDDEN as usize, c::VISION_HIDDEN as usize, 1], c::HIDDEN as usize)?;
    sink.tensor(
        "encoder.conv2.weight",
        DType::F32,
        &[c::HIDDEN as usize, c::HIDDEN as usize, 1, 4],
    )?;
    linear(
        sink,
        "encoder.sum_proj",
        &[c::HIDDEN as usize, c::VISION_HIDDEN as usize * 2],
        c::HIDDEN as usize,
    )?;
    for stem in ["encoder.layer_norm1", "encoder.layer_norm2", "encoder.layer_norm3"] {
        norm(sink, stem, c::HIDDEN as usize)?;
    }
    for i in 0..c::LAYERS as usize {
        let stem = format!("decoder.layers.{i}");
        sub_norm(sink, &stem, "self_attn_layer_norm", c::HIDDEN as usize)?;
        sub_norm(sink, &stem, "final_layer_norm", c::HIDDEN as usize)?;
        sub_linear(sink, &stem, "self_attn.q_proj", c::HIDDEN as usize, c::HIDDEN as usize)?;
        sub_linear(sink, &stem, "self_attn.k_proj", c::KV_HEADS as usize * c::HEAD_DIM, c::HIDDEN as usize)?;
        sub_linear(sink, &stem, "self_attn.v_proj", c::KV_HEADS as usize * c::HEAD_DIM, c::HIDDEN as usize)?;
        sub_linear(sink, &stem, "self_attn.out_proj", c::HIDDEN as usize, c::HIDDEN as usize)?;
        sub_linear(sink, &stem, "fc1", c::FFN as usize, c::HIDDEN as usize)?;
        sub_linear(sink, &stem, "fc2", c::HIDDEN as usize, c::FFN as usize)?;
    }
    sub_linear(sink, "decoder", "extra_heads.0", c::HIDDEN as usize, c::HIDDEN as usize)?;
    sub_linear(sink, "decoder", "extra_proj.0", c::HIDDEN as usize, c::HIDDEN as usize)?;
    for i in 0..c::VISION_LAYERS {
        let stem = format!("{TOWER}blocks.{i}");
        sub_norm(sink, &stem, "norm1", c::VISION_HIDDEN as usize)?;
        sub_norm(sink, &stem, "norm2", c::VISION_HIDDEN as usize)?;
        sub_linear(sink, &stem, "attn.qkv", 3 * c::VISION_HIDDEN as usize, c::VISION_HIDDEN as usize)?;
        sub_linear(sink, &stem, "attn.proj", c::VISION_HIDDEN as usize, c::VISION_HIDDEN as usize)?;
        sub_linear(sink, &stem, "mlp.fc1", c::VISION_FFN, c::VISION_HIDDEN as usize)?;
        sub_linear(sink, &stem, "mlp.fc2", c::VISION_HIDDEN as usize, c::VISION_FFN)?;
    }
    Ok(())
}

/// A map of header entries used as both the schema sink and checker.
#[derive(Default)]
pub struct Emitter {
    pub tensors: Vec<Tensor>,
}

impl Sink for Emitter {
    fn tensor(&mut self, name: &str, dtype: DType, shape: &[usize]) -> Result<(), Error> {
        self.tensors.push(Tensor {
            name: name.to_string(),
            dtype,
            shape: shape.to_vec(),
        });
        Ok(())
    }
}

struct Checker<'a> {
    header: &'a BTreeMap<String, Entry>,
    count: usize,
}

impl Sink for Checker<'_> {
    fn tensor(&mut self, name: &str, dtype: DType, shape: &[usize]) -> Result<(), Error> {
        let t = self.header.get(name).ok_or(Error::MissingParseTensor)?;
        if t.dtype != dtype || t.shape.as_slice() != shape {
            return Err(Error::BadParseTensor);
        }
        self.count += 1;
        Ok(())
    }
}

/// Upstream: `schema.zig  pub fn validate`.
pub fn validate(header: &BTreeMap<String, Entry>) -> Result<(), Error> {
    let mut checker = Checker { header, count: 0 };
    each(&mut checker)?;
    if checker.count != header.len() {
        return Err(Error::UnexpectedParseTensor);
    }
    Ok(())
}
