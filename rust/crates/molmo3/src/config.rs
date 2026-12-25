//! Molmo3 `config.json`: the text, vision and adapter fields a host
//! admission reads; it does not advertise an engine.
//!
//! Port of `zig/src/families/molmo3/config.zig` (393 lines).

use serde_json::{Map, Value};

#[derive(Clone, Debug, PartialEq)]
pub struct Text {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub context: usize,
    pub eps: f64,
    pub theta: f64,
    pub eos: u32,
    pub pad: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Vision {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub channels: usize,
    pub patch: usize,
    pub image: usize,
    pub positions: usize,
    pub eps: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Adapter {
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub text_hidden: usize,
    pub pooling_positions: usize,
    pub feature_layers: [usize; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tokens {
    pub image_start: u32,
    pub image_end: u32,
    pub image_patch: u32,
    pub image_col: u32,
    pub low_res_image_start: u32,
    pub image_low_res: u32,
    pub frame_start: u32,
    pub frame_end: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pointing {
    pub point_query_dims: [usize; 3],
    pub subpatch_hidden: usize,
    pub subpatch_location: usize,
    pub subpatch_kernel: usize,
    pub patch_position_embedding: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub text: Text,
    pub vision: Vision,
    pub adapter: Adapter,
    pub tokens: Tokens,
    pub pointing: Pointing,
}

/// `allenai/Molmo3-4B` at Hub revision 59552be9728184f8ed4a852100119619032ee864,
/// the only geometry admitted.
pub const MOLMO3_4B: Config = Config {
    text: Text {
        layers: 36,
        hidden: 2560,
        heads: 32,
        kv_heads: 8,
        head_dim: 128,
        intermediate: 9728,
        vocab: 152064,
        context: 16384,
        eps: 1e-6,
        theta: 5e6,
        eos: 151645,
        pad: 151643,
    },
    vision: Vision {
        layers: 25,
        hidden: 1152,
        heads: 16,
        kv_heads: 16,
        head_dim: 72,
        intermediate: 4304,
        channels: 3,
        patch: 14,
        image: 378,
        positions: 729,
        eps: 1e-6,
    },
    adapter: Adapter {
        hidden: 1152,
        heads: 16,
        kv_heads: 16,
        head_dim: 72,
        intermediate: 9728,
        text_hidden: 2560,
        pooling_positions: 9,
        feature_layers: [24, 18],
    },
    tokens: Tokens {
        image_start: 151936,
        image_end: 151937,
        image_patch: 151938,
        image_col: 151939,
        low_res_image_start: 151940,
        image_low_res: 151942,
        frame_start: 151943,
        frame_end: 151944,
    },
    pointing: Pointing {
        point_query_dims: [512, 512, 32],
        subpatch_hidden: 512,
        subpatch_location: 4,
        subpatch_kernel: 3,
        patch_position_embedding: 512,
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedMolmo3Config,
    UnsupportedMolmo3Geometry,
    BadMolmo3Config,
    BadMolmo3Text,
    BadMolmo3Vision,
    BadMolmo3Adapter,
    BadMolmo3Tokens,
    Io,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::UnsupportedMolmo3Config => "UnsupportedMolmo3Config",
            Error::UnsupportedMolmo3Geometry => "UnsupportedMolmo3Geometry",
            Error::BadMolmo3Config => "BadMolmo3Config",
            Error::BadMolmo3Text => "BadMolmo3Text",
            Error::BadMolmo3Vision => "BadMolmo3Vision",
            Error::BadMolmo3Adapter => "BadMolmo3Adapter",
            Error::BadMolmo3Tokens => "BadMolmo3Tokens",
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

type Object = Map<String, Value>;

const TOP_KEYS: &[&str] = &[
    "adapter_config",
    "architectures",
    "auto_map",
    "center_patch_id",
    "corresponding_patch_id",
    "dtype",
    "frame_end_token_id",
    "frame_start_token_id",
    "image_col_id",
    "image_end_token_id",
    "image_low_res_id",
    "image_patch_id",
    "image_start_token_id",
    "initializer_range",
    "low_res_image_start_token_id",
    "mask_diffusion_steps",
    "model_type",
    "patch_position_embedding_size",
    "point_loc_id",
    "point_patch_id",
    "point_query_dims",
    "point_subpatch_id",
    "pointer_rope_theta",
    "seg_mask_id",
    "subpatch_conv_kernel",
    "subpatch_hidden_size",
    "subpatch_location_size",
    "text_config",
    "tie_word_embeddings",
    "transformers_version",
    "vision_config",
];

const TEXT_KEYS: &[&str] = &[
    "attention_bias",
    "attention_dropout",
    "eos_token_id",
    "head_dim",
    "hidden_act",
    "hidden_size",
    "initializer_range",
    "intermediate_size",
    "max_position_embeddings",
    "model_type",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "pad_token_id",
    "qk_norm_type",
    "rms_norm_eps",
    "rope_parameters",
    "tie_word_embeddings",
    "use_cache",
    "vocab_size",
];

const VISION_KEYS: &[&str] = &[
    "attention_bias",
    "attention_dropout",
    "head_dim",
    "hidden_act",
    "hidden_size",
    "image_size",
    "initializer_range",
    "intermediate_size",
    "layer_norm_eps",
    "model_type",
    "num_attention_heads",
    "num_channels",
    "num_hidden_layers",
    "num_key_value_heads",
    "num_position_embeddings",
    "patch_size",
];

const ADAPTER_KEYS: &[&str] = &[
    "attention_bias",
    "attention_dropout",
    "head_dim",
    "hidden_act",
    "hidden_size",
    "initializer_range",
    "intermediate_size",
    "mlp_bias",
    "model_type",
    "num_attention_heads",
    "num_key_value_heads",
    "num_pooling_positions",
    "text_hidden_size",
    "vision_feature_layer",
];

fn field<'a>(o: &'a Object, key: &str) -> Result<&'a Value, Error> {
    o.get(key).ok_or(Error::BadMolmo3Config)
}

fn only(o: &Object, keys: &[&str]) -> Result<(), Error> {
    for k in o.keys() {
        if !keys.contains(&k.as_str()) {
            return Err(Error::UnsupportedMolmo3Config);
        }
    }
    Ok(())
}

fn positive(v: &Value) -> Result<usize, Error> {
    let Some(n) = v.as_i64() else {
        return Err(Error::BadMolmo3Config);
    };
    if n < 1 {
        return Err(Error::BadMolmo3Config);
    }
    usize::try_from(n).map_err(|_| Error::BadMolmo3Config)
}

fn integer(o: &Object, key: &str) -> Result<usize, Error> {
    positive(field(o, key)?)
}

fn id(o: &Object, key: &str) -> Result<u32, Error> {
    let v = field(o, key)?;
    let Some(n) = v.as_i64() else {
        return Err(Error::BadMolmo3Config);
    };
    u32::try_from(n).map_err(|_| Error::BadMolmo3Config)
}

fn pair_from(o: &Object, key: &str, floor: i64) -> Result<[usize; 2], Error> {
    let v = field(o, key)?;
    let Some(items) = v.as_array() else {
        return Err(Error::UnsupportedMolmo3Geometry);
    };
    if items.len() != 2 {
        return Err(Error::UnsupportedMolmo3Geometry);
    }
    let mut out = [0usize; 2];
    for (slot, item) in out.iter_mut().zip(items) {
        let Some(n) = item.as_i64() else {
            return Err(Error::BadMolmo3Config);
        };
        if n < floor {
            return Err(Error::BadMolmo3Config);
        }
        *slot = usize::try_from(n).map_err(|_| Error::BadMolmo3Config)?;
    }
    Ok(out)
}

fn pair(o: &Object, key: &str) -> Result<[usize; 2], Error> {
    pair_from(o, key, 1)
}

fn string(o: &Object, key: &str, expected: &str) -> Result<(), Error> {
    if field(o, key)?.as_str() != Some(expected) {
        return Err(Error::UnsupportedMolmo3Config);
    }
    Ok(())
}

fn boolean(o: &Object, key: &str, expected: bool) -> Result<(), Error> {
    if field(o, key)?.as_bool() != Some(expected) {
        return Err(Error::UnsupportedMolmo3Config);
    }
    Ok(())
}

fn number(o: &Object, key: &str) -> Result<f64, Error> {
    match field(o, key)? {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                if i > 0 {
                    return Ok(i as f64);
                }
                return Err(Error::BadMolmo3Config);
            }
            match n.as_f64() {
                Some(f) if f.is_finite() && f > 0.0 => Ok(f),
                _ => Err(Error::BadMolmo3Config),
            }
        }
        _ => Err(Error::BadMolmo3Config),
    }
}

fn text(o: &Object) -> Result<Text, Error> {
    only(o, TEXT_KEYS)?;
    string(o, "model_type", "molmo3_text")?;
    string(o, "hidden_act", "silu")?;
    string(o, "qk_norm_type", "qwen3")?;
    boolean(o, "attention_bias", false)?;
    boolean(o, "tie_word_embeddings", false)?;
    let Some(rope) = field(o, "rope_parameters")?.as_object() else {
        return Err(Error::BadMolmo3Config);
    };
    only(rope, &["rope_theta", "rope_type"])?;
    string(rope, "rope_type", "default")?;
    Ok(Text {
        layers: integer(o, "num_hidden_layers")?,
        hidden: integer(o, "hidden_size")?,
        heads: integer(o, "num_attention_heads")?,
        kv_heads: integer(o, "num_key_value_heads")?,
        head_dim: integer(o, "head_dim")?,
        intermediate: integer(o, "intermediate_size")?,
        vocab: integer(o, "vocab_size")?,
        context: integer(o, "max_position_embeddings")?,
        eps: number(o, "rms_norm_eps")?,
        theta: number(rope, "rope_theta")?,
        eos: id(o, "eos_token_id")?,
        pad: id(o, "pad_token_id")?,
    })
}

fn vision(o: &Object) -> Result<Vision, Error> {
    only(o, VISION_KEYS)?;
    string(o, "model_type", "molmo3_vision")?;
    string(o, "hidden_act", "gelu_pytorch_tanh")?;
    boolean(o, "attention_bias", true)?;
    let size = pair(o, "image_size")?;
    if size[0] != size[1] {
        return Err(Error::UnsupportedMolmo3Geometry);
    }
    Ok(Vision {
        layers: integer(o, "num_hidden_layers")?,
        hidden: integer(o, "hidden_size")?,
        heads: integer(o, "num_attention_heads")?,
        kv_heads: integer(o, "num_key_value_heads")?,
        head_dim: integer(o, "head_dim")?,
        intermediate: integer(o, "intermediate_size")?,
        channels: integer(o, "num_channels")?,
        patch: integer(o, "patch_size")?,
        image: size[0],
        positions: integer(o, "num_position_embeddings")?,
        eps: number(o, "layer_norm_eps")?,
    })
}

fn adapter(o: &Object) -> Result<Adapter, Error> {
    only(o, ADAPTER_KEYS)?;
    string(o, "model_type", "molmo3_adapter")?;
    string(o, "hidden_act", "silu")?;
    boolean(o, "attention_bias", true)?;
    boolean(o, "mlp_bias", false)?;
    Ok(Adapter {
        hidden: integer(o, "hidden_size")?,
        heads: integer(o, "num_attention_heads")?,
        kv_heads: integer(o, "num_key_value_heads")?,
        head_dim: integer(o, "head_dim")?,
        intermediate: integer(o, "intermediate_size")?,
        text_hidden: integer(o, "text_hidden_size")?,
        pooling_positions: integer(o, "num_pooling_positions")?,
        feature_layers: pair_from(o, "vision_feature_layer", 0)?,
    })
}

fn tokens(o: &Object) -> Result<Tokens, Error> {
    Ok(Tokens {
        image_start: id(o, "image_start_token_id")?,
        image_end: id(o, "image_end_token_id")?,
        image_patch: id(o, "image_patch_id")?,
        image_col: id(o, "image_col_id")?,
        low_res_image_start: id(o, "low_res_image_start_token_id")?,
        image_low_res: id(o, "image_low_res_id")?,
        frame_start: id(o, "frame_start_token_id")?,
        frame_end: id(o, "frame_end_token_id")?,
    })
}

fn pointing(o: &Object) -> Result<Pointing, Error> {
    let dims = field(o, "point_query_dims")?;
    let Some(items) = dims.as_array() else {
        return Err(Error::BadMolmo3Config);
    };
    if items.len() != 3 {
        return Err(Error::BadMolmo3Config);
    }
    let mut q = [0usize; 3];
    for (slot, v) in q.iter_mut().zip(items) {
        *slot = positive(v)?;
    }
    Ok(Pointing {
        point_query_dims: q,
        subpatch_hidden: integer(o, "subpatch_hidden_size")?,
        subpatch_location: integer(o, "subpatch_location_size")?,
        subpatch_kernel: integer(o, "subpatch_conv_kernel")?,
        patch_position_embedding: integer(o, "patch_position_embedding_size")?,
    })
}

fn consistent(c: &Config) -> Result<(), Error> {
    let t = &c.text;
    let v = &c.vision;
    let ad = &c.adapter;
    if t.kv_heads == 0 || t.heads % t.kv_heads != 0 || t.head_dim % 2 != 0 {
        return Err(Error::BadMolmo3Text);
    }
    let vision_width = v
        .heads
        .checked_mul(v.head_dim)
        .ok_or(Error::BadMolmo3Vision)?;
    if vision_width != v.hidden || v.kv_heads == 0 || v.heads % v.kv_heads != 0 {
        return Err(Error::BadMolmo3Vision);
    }
    if v.patch == 0 || v.image % v.patch != 0 {
        return Err(Error::BadMolmo3Vision);
    }
    let side = v.image / v.patch;
    let vision_positions = side.checked_mul(side).ok_or(Error::BadMolmo3Vision)?;
    if vision_positions != v.positions {
        return Err(Error::BadMolmo3Vision);
    }
    let adapter_width = ad
        .heads
        .checked_mul(ad.head_dim)
        .ok_or(Error::BadMolmo3Adapter)?;
    if adapter_width != ad.hidden || ad.kv_heads == 0 || ad.heads % ad.kv_heads != 0 {
        return Err(Error::BadMolmo3Adapter);
    }
    if ad.text_hidden != t.hidden || ad.hidden != v.hidden {
        return Err(Error::BadMolmo3Adapter);
    }
    for layer in ad.feature_layers {
        if layer >= v.layers {
            return Err(Error::BadMolmo3Adapter);
        }
    }
    if ad.feature_layers[0] == ad.feature_layers[1] {
        return Err(Error::BadMolmo3Adapter);
    }
    if t.pad as usize >= t.vocab || t.eos as usize >= t.vocab {
        return Err(Error::BadMolmo3Text);
    }
    let k = &c.tokens;
    for id in [
        k.image_start,
        k.image_end,
        k.image_patch,
        k.image_col,
        k.low_res_image_start,
        k.image_low_res,
        k.frame_start,
        k.frame_end,
    ] {
        if id as usize >= t.vocab {
            return Err(Error::BadMolmo3Tokens);
        }
    }
    Ok(())
}

/// Reads `bytes` as a Molmo3 config, checks it is self-consistent, and admits
/// only the pinned 4B geometry.
///
/// Upstream: `config.zig  pub fn parse`.
pub fn parse(bytes: &str) -> Result<Config, Error> {
    let doc: Value = serde_json::from_str(bytes).map_err(|_| Error::BadMolmo3Config)?;
    let Some(root) = doc.as_object() else {
        return Err(Error::BadMolmo3Config);
    };
    only(root, TOP_KEYS)?;
    string(root, "model_type", "molmo3")?;
    string(root, "dtype", "float32")?;
    boolean(root, "tie_word_embeddings", false)?;
    let arch = field(root, "architectures")?;
    if !matches!(arch, Value::Array(a) if a.len() == 1 && a[0].as_str() == Some("Molmo3ForConditionalGeneration"))
    {
        return Err(Error::UnsupportedMolmo3Config);
    }
    let Some(text_cfg) = field(root, "text_config")?.as_object() else {
        return Err(Error::BadMolmo3Config);
    };
    let Some(vision_cfg) = field(root, "vision_config")?.as_object() else {
        return Err(Error::BadMolmo3Config);
    };
    let Some(adapter_cfg) = field(root, "adapter_config")?.as_object() else {
        return Err(Error::BadMolmo3Config);
    };
    let cfg = Config {
        text: text(text_cfg)?,
        vision: vision(vision_cfg)?,
        adapter: adapter(adapter_cfg)?,
        tokens: tokens(root)?,
        pointing: pointing(root)?,
    };
    consistent(&cfg)?;
    if cfg != MOLMO3_4B {
        return Err(Error::UnsupportedMolmo3Geometry);
    }
    Ok(cfg)
}

/// Reads `dir/config.json` and parses it.
///
/// Upstream: `config.zig  pub fn read`.
pub fn read(dir: &std::path::Path) -> Result<Config, Error> {
    let bytes = std::fs::read_to_string(dir.join("config.json")).map_err(|_| Error::Io)?;
    parse(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_rejects_dimensions_whose_products_overflow() {
        let mut bad = MOLMO3_4B;
        bad.vision.heads = usize::MAX;
        assert_eq!(consistent(&bad).unwrap_err(), Error::BadMolmo3Vision);
        let mut bad = MOLMO3_4B;
        bad.vision.image = usize::MAX - usize::MAX % bad.vision.patch;
        assert_eq!(consistent(&bad).unwrap_err(), Error::BadMolmo3Vision);
        let mut bad = MOLMO3_4B;
        bad.adapter.heads = usize::MAX;
        assert_eq!(consistent(&bad).unwrap_err(), Error::BadMolmo3Adapter);
    }
}
