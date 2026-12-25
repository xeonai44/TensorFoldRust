//! LFM2 config.json: an `lfm2_vl` text_config and vision_config, or a
//! plain `lfm2` one, refused with every reason.
//!
//! Port of `zig/src/families/lfm2/config.zig` (500 lines).

use serde_json::{Map, Value};
use tensorfold_core::rope_config;

const MODEL: &str = "LiquidAI/d1-3B";
const OWN_MODEL_HELP: &str = "To run a model or checkpoint TensorFold has no recipe for, write one with the recipe book (https://github.com/ashhart/TensorFold/blob/main/docs/recipes/README.md: adding a family on a Mac, adding a CUDA family on NVIDIA GPUs), and read the runbook first (https://github.com/ashhart/TensorFold/blob/main/RUNBOOK.md).";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Conv,
    Attention,
}

/// The SigLIP2 tower and its projector.
#[derive(Clone, Debug, PartialEq)]
pub struct Vision {
    pub hidden: usize,
    pub ffn: usize,
    pub layers: usize,
    pub heads: usize,
    pub channels: usize,
    pub patch: usize,
    pub num_patches: usize,
    pub eps: f32,
    pub downsample: usize,
    pub projector_hidden: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: usize,
    pub ffn: usize,
    pub layers: Vec<Kind>,
    pub heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    pub taps: usize,
    pub eps: f32,
    pub theta: f32,
    pub vocab: usize,
    pub bos: u32,
    pub eos: u32,
    pub image_token: Option<u32>,
    pub vision: Option<Vision>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadLfm2Config,
    Io,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadLfm2Config => "BadLfm2Config",
            Error::Io => "Io",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0) != 0.0,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn either<'a>(
    o: &'a Map<String, Value>,
    first: &str,
    second: Option<&str>,
) -> Option<&'a Value> {
    if truthy(o.get(first)) {
        return o.get(first);
    }
    let key = second?;
    if truthy(o.get(key)) {
        o.get(key)
    } else {
        None
    }
}

fn int(v: Option<&Value>) -> Result<i64, Error> {
    if !truthy(v) {
        return Ok(0);
    }
    match v.unwrap() {
        Value::Number(n) => match n.as_i64() {
            Some(i) => Ok(i),
            None => n.as_f64().map(|f| f.trunc() as i64).ok_or(Error::BadLfm2Config),
        },
        Value::Bool(true) => Ok(1),
        Value::Bool(false) => Ok(0),
        _ => Err(Error::BadLfm2Config),
    }
}

fn size(v: Option<&Value>) -> Result<usize, Error> {
    let n = int(v)?;
    if n < 1 {
        return Err(Error::BadLfm2Config);
    }
    Ok(n as usize)
}

fn float(v: Option<&Value>) -> Result<f64, Error> {
    match v {
        Some(Value::Number(n)) => n.as_f64().ok_or(Error::BadLfm2Config),
        _ => Err(Error::BadLfm2Config),
    }
}

fn token(v: Option<&Value>) -> Result<u32, Error> {
    let Some(Value::Number(n)) = v else {
        return Err(Error::BadLfm2Config);
    };
    let Some(i) = n.as_i64() else {
        return Err(Error::BadLfm2Config);
    };
    u32::try_from(i).map_err(|_| Error::BadLfm2Config)
}

fn show(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

fn kind(v: &Value) -> Option<Kind> {
    match v.as_str()? {
        "conv" => Some(Kind::Conv),
        "full_attention" => Some(Kind::Attention),
        _ => None,
    }
}

fn known(v: &Value) -> bool {
    match v {
        Value::Array(items) => items.iter().all(|k| kind(k).is_some()),
        _ => false,
    }
}

fn object(v: Option<&Value>) -> Option<&Map<String, Value>> {
    v?.as_object()
}

fn quantization<'a>(
    root: &'a Map<String, Value>,
    nested: Option<&'a Map<String, Value>>,
) -> Option<&'a Map<String, Value>> {
    for source in [Some(root), nested].into_iter().flatten() {
        for key in ["quantization", "quantization_config"] {
            if let Some(block) = object(source.get(key)) {
                if !block.is_empty() {
                    return Some(block);
                }
            }
        }
    }
    None
}

fn quant_method(block: &Map<String, Value>) -> Option<String> {
    if let Some(m) = either(block, "quant_method", None) {
        return Some(show(m).to_ascii_lowercase());
    }
    block.get("bits")?;
    let mode = either(block, "mode", None)
        .map(|m| show(m).to_ascii_lowercase())
        .unwrap_or_else(|| "affine".to_string());
    if mode == "affine" {
        Some("mlx".to_string())
    } else {
        Some(format!("mlx-{mode}"))
    }
}

fn describe(block: &Map<String, Value>, method: &str) -> Result<String, Error> {
    if method == "mlx" {
        let group = match block.get("group_size") {
            Some(g) => int(Some(g))?,
            None => 64,
        };
        return Ok(format!(
            "MLX {}-bit, groups of {group}",
            int(block.get("bits"))?
        ));
    }
    let mut out = method.to_string();
    if let Some(algo) = either(block, "quant_algo", Some("format")) {
        out.push(' ');
        out.push_str(&show(algo));
    }
    if let Some(bits) = either(block, "bits", None) {
        out.push_str(&format!(" ({}-bit)", show(bits)));
    }
    Ok(out)
}

fn refusal(
    root: &Map<String, Value>,
    nested: Option<&Map<String, Value>>,
    text: &Map<String, Value>,
) -> Result<Option<String>, Error> {
    if let Some(block) = quantization(root, nested) {
        if let Some(method) = quant_method(block) {
            let d = describe(block, &method)?;
            return Ok(Some(format!(
                "LFM2 d1 runs the checkpoint's own bf16 weights ({MODEL}) and quantizes nothing at load; this checkpoint stores {d}. Serve the bf16 checkpoint it ships. {OWN_MODEL_HELP}"
            )));
        }
    }
    let dtype = either(text, "dtype", None)
        .or_else(|| either(root, "dtype", None))
        .cloned()
        .unwrap_or_else(|| Value::String("bfloat16".into()));
    let kinds = text.get("layer_types");
    let heads = int(text.get("num_attention_heads"))?;
    let kv_heads = int(text.get("num_key_value_heads"))?;
    let checks: [(&str, bool); 14] = [
        (
            "a dtype other than bfloat16",
            dtype.as_str() != Some("bfloat16"),
        ),
        ("no layer_types", !truthy(kinds)),
        (
            "a layer that is neither conv nor full_attention",
            truthy(kinds) && !known(kinds.unwrap()),
        ),
        ("a convolution bias", truthy(text.get("conv_bias"))),
        ("an attention bias", truthy(text.get("attention_bias"))),
        (
            "no SwiGLU block",
            matches!(text.get("block_use_swiglu"), Some(Value::Bool(false))),
        ),
        (
            "no short convolution (conv_L_cache)",
            int(text.get("conv_L_cache"))? < 1,
        ),
        (
            "no grouped attention",
            kv_heads < 1 || kv_heads > heads,
        ),
        (
            "a hidden size that is not a whole number of heads",
            heads == 0 || int(text.get("hidden_size"))? % heads != 0,
        ),
        ("no vocabulary", int(text.get("vocab_size"))? < 1),
        (
            "no MLP width (intermediate_size)",
            int(text.get("intermediate_size"))? < 1,
        ),
        (
            "no normalization epsilon",
            either(text, "norm_eps", Some("block_norm_eps")).is_none(),
        ),
        (
            "a rope_parameters.rope_type other than default (the kernels run plain RoPE)",
            rope_config::typed(rope(text)).is_some(),
        ),
        (
            "a rope_scaling (the kernels run plain RoPE)",
            rope_config::legacy(text),
        ),
    ];
    let bad: Vec<&str> = checks
        .iter()
        .filter(|(_, failed)| *failed)
        .map(|(what, _)| *what)
        .collect();
    if bad.is_empty() {
        return Ok(None);
    }
    Ok(Some(format!(
        "TensorFold's LFM2 kernels cover Liquid AI's d1 decision checkpoints ({MODEL}); this one has {}. {OWN_MODEL_HELP}",
        bad.join(", ")
    )))
}

fn rope(text: &Map<String, Value>) -> Option<&Map<String, Value>> {
    rope_config::params(text).ok().flatten()
}

fn theta(text: &Map<String, Value>) -> Result<f64, Error> {
    if truthy(text.get("rope_parameters")) {
        return float(rope_config::pick(
            rope(text),
            text,
            "rope_theta",
            rope_config::From::Params,
        ));
    }
    match rope_config::pick(None, text, "rope_theta", rope_config::From::Both) {
        Some(v) => float(Some(v)),
        None => Ok(1e6),
    }
}

fn ffn_width(text: &Map<String, Value>) -> Result<usize, Error> {
    let mut ffn = int(text.get("intermediate_size"))? as f64;
    if truthy(text.get("block_auto_adjust_ff_dim")) {
        ffn = (2.0 * ffn / 3.0).trunc();
        if let Some(m) = text.get("block_ffn_dim_multiplier") {
            if !m.is_null() {
                ffn = (float(Some(m))? * ffn).trunc();
            }
        }
        let multiple = size(text.get("block_multiple_of"))? as f64;
        ffn = multiple * (ffn / multiple).ceil();
    }
    if ffn.is_nan() || ffn < 1.0 {
        return Err(Error::BadLfm2Config);
    }
    Ok(ffn as usize)
}

fn vision(root: &Map<String, Value>, v: &Map<String, Value>) -> Result<Vision, Error> {
    Ok(Vision {
        hidden: size(v.get("hidden_size"))?,
        ffn: size(v.get("intermediate_size"))?,
        layers: size(v.get("num_hidden_layers"))?,
        heads: size(v.get("num_attention_heads"))?,
        channels: size(v.get("num_channels"))?,
        patch: size(v.get("patch_size"))?,
        num_patches: size(v.get("num_patches"))?,
        eps: float(v.get("layer_norm_eps"))? as f32,
        downsample: size(root.get("downsample_factor"))?,
        projector_hidden: size(root.get("projector_hidden_size"))?,
    })
}

impl Config {
    /// The config, or `None` with `problem` naming what the kernels cannot read.
    ///
    /// Upstream: `config.zig  pub fn parse`.
    pub fn parse(json_text: &str, problem: &mut String) -> Result<Option<Config>, Error> {
        let doc: Value = serde_json::from_str(json_text).map_err(|_| Error::BadLfm2Config)?;
        let Some(root) = doc.as_object() else {
            return Err(Error::BadLfm2Config);
        };
        let nested = object(root.get("text_config"));
        let text = nested.unwrap_or(root);
        if let Some(why) = refusal(root, nested, text)? {
            *problem = why;
            return Ok(None);
        }
        let hidden = size(text.get("hidden_size"))?;
        let heads = size(text.get("num_attention_heads"))?;
        let kinds = text
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or(Error::BadLfm2Config)?;
        let layers: Vec<Kind> = kinds
            .iter()
            .map(|k| kind(k).ok_or(Error::BadLfm2Config))
            .collect::<Result<_, _>>()?;
        let head_dim = text.get("head_dim");
        let dim = if truthy(head_dim) {
            size(head_dim)?
        } else {
            hidden / heads
        };
        let eps = float(either(text, "norm_eps", Some("block_norm_eps")))? as f32;
        let theta = theta(text)? as f32;
        Ok(Some(Config {
            hidden,
            ffn: ffn_width(text)?,
            layers,
            heads,
            kv_heads: size(text.get("num_key_value_heads"))?,
            dim,
            taps: size(text.get("conv_L_cache"))?,
            eps,
            theta,
            vocab: size(text.get("vocab_size"))?,
            bos: token(root.get("bos_token_id").or_else(|| text.get("bos_token_id")))?,
            eos: token(root.get("eos_token_id").or_else(|| text.get("eos_token_id")))?,
            image_token: match root.get("image_token_id") {
                Some(v) => Some(token(Some(v))?),
                None => None,
            },
            vision: match object(root.get("vision_config")) {
                Some(v) => Some(vision(root, v)?),
                None => None,
            },
        }))
    }

    /// `dir`'s config.json, as `parse` reads it.
    ///
    /// Upstream: `config.zig  pub fn load`.
    pub fn load(
        dir: &std::path::Path,
        problem: &mut String,
    ) -> Result<Option<Config>, Error> {
        let bytes = std::fs::read_to_string(dir.join("config.json")).map_err(|_| Error::Io)?;
        Config::parse(&bytes, problem)
    }
}

/// The d1 checkpoint's config.json as it ships.
pub const D1_CONFIG: &str = r#"{
  "architectures": [
    "Lfm2VlForConditionalGeneration"
  ],
  "auto_map": {
    "AutoModel": "modeling_d1.D1Model"
  },
  "bos_token_id": 124894,
  "do_image_splitting": true,
  "do_resize": true,
  "downsample_factor": 2,
  "dtype": "bfloat16",
  "encoder_patch_size": 16,
  "eos_token_id": 124900,
  "image_token_id": 124907,
  "max_image_tokens": 256,
  "max_num_patches": 1024,
  "max_pixels_tolerance": 2.0,
  "max_tiles": 10,
  "min_image_tokens": 64,
  "min_tiles": 2,
  "model_type": "lfm2_vl",
  "pad_token_id": 124893,
  "projector_bias": true,
  "projector_hidden_act": "gelu",
  "projector_hidden_size": 2048,
  "projector_use_layernorm": false,
  "text_config": {
    "architectures": [
      "Lfm2ForCausalLM"
    ],
    "block__name_mlp": "parallel_mlp_merged",
    "block_auto_adjust_ff_dim": false,
    "block_dim": 2048,
    "block_ffn_dim_multiplier": 1.0,
    "block_multiple_of": 256,
    "block_norm_eps": 1e-05,
    "block_use_swiglu": true,
    "bos_token_id": 124894,
    "conv_L_cache": 3,
    "conv_bias": false,
    "conv_dim": 2048,
    "dtype": "bfloat16",
    "eos_token_id": 124900,
    "full_attn_idxs": null,
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "intermediate_size": 10752,
    "layer_types": [
      "conv",
      "conv",
      "full_attention",
      "conv",
      "conv",
      "full_attention",
      "conv",
      "conv",
      "conv",
      "full_attention",
      "conv",
      "conv",
      "conv",
      "full_attention",
      "conv",
      "conv",
      "conv",
      "full_attention",
      "conv",
      "conv",
      "conv",
      "full_attention",
      "conv",
      "conv",
      "full_attention",
      "conv",
      "conv",
      "full_attention",
      "conv",
      "conv"
    ],
    "max_position_embeddings": 32768,
    "model_type": "lfm2",
    "norm_eps": 1e-05,
    "num_attention_heads": 32,
    "num_heads": 32,
    "num_hidden_layers": 30,
    "num_key_value_heads": 8,
    "output_softcap": 0.0,
    "pad_token_id": 124893,
    "rope_parameters": {
      "rope_theta": 1000000.0,
      "rope_type": "default"
    },
    "tie_word_embeddings": true,
    "use_cache": true,
    "use_pos_enc": true,
    "vocab_size": 128000
  },
  "tie_word_embeddings": true,
  "tile_size": 512,
  "transformers_version": "5.14.1",
  "use_image_special_tokens": true,
  "use_thumbnail": true,
  "vision_config": {
    "attention_dropout": 0.0,
    "dtype": "bfloat16",
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "layer_norm_eps": 1e-06,
    "model_type": "siglip2_vision_model",
    "num_attention_heads": 16,
    "num_channels": 3,
    "num_hidden_layers": 27,
    "num_patches": 256,
    "patch_size": 16,
    "vision_use_head": false
  }
}"#;
