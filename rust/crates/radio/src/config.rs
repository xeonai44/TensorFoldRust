//! A Nemotron Omni checkpoint's image side from config.json and preprocessor_config.json:
//! tower and projector.
//!
//! Port of `zig/src/families/radio/config.zig` (255 lines).

use serde_json::{Map, Value};

/// Why a config did not parse. The named refusals of the tower and projector are
/// returned as `Ok(None)` with the reason in the caller's problem string, as upstream.
/// Upstream: `config.zig:129  const .{ "model_type"... }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoVisionTower,
    BadConfig,
    BadVideoConfig,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::NoVisionTower => "NoVisionTower",
            Error::BadConfig => "BadConfig",
            Error::BadVideoConfig => "BadVideoConfig",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// The tower's width (`vit_hidden_size`).
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    /// `hidden * mlp_ratio`.
    pub ffn: usize,
    /// The tower's LayerNorms, its final one too.
    pub eps: f32,
    pub patch: usize,
    /// cls and register rows ahead of the patches (`num_cls_tokens + num_registers`).
    pub prefix: usize,
    /// The position table's side: `max_img_size / patch`.
    pub side: usize,
    pub projector_hidden: usize,
    pub text_hidden: usize,
    /// The tower's last LayerNorm (`vision_final_layernorm`): the language model has an MTP layer.
    pub final_norm: bool,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub min_patches: u32,
    pub max_patches: u32,
    pub max_model_len: u32,
    /// `img_context_token_id`.
    pub image_token: u32,
    /// Frames packed to a video patch (`video_temporal_patch_size`); 0: no video projection.
    pub video_temporal: usize,
    /// Patches a video frame is sized to (`video_target_num_patches`).
    pub video_target_patches: u32,
}

impl Config {
    /// 4 patches (2 x 2) to one token: downsample_ratio 0.5.
    pub const SHUFFLE: usize = 2;
    /// The projector's RMSNorm epsilon (the omni MLP's default; config.json does not carry it).
    pub const RMS_EPS: f32 = 1e-5;
    pub const CHANNELS: usize = 3;

    #[must_use]
    pub fn dim(&self) -> usize {
        self.hidden / self.heads
    }

    #[must_use]
    pub fn patch_width(&self) -> usize {
        Self::CHANNELS * self.patch * self.patch
    }

    /// A video patch: `video_temporal` frames' patches side by side.
    #[must_use]
    pub fn video_width(&self) -> usize {
        self.video_temporal * self.patch_width()
    }

    /// The config, or `None` with `problem` naming what the kernels cannot read;
    /// `Err(NoVisionTower)` without one.
    ///
    /// Upstream: `config.zig:57  pub fn parse`.
    pub fn parse(
        config_json: &str,
        preprocessor_json: Option<&str>,
        problem: &mut String,
    ) -> Result<Option<Config>, Error> {
        let doc: Value = serde_json::from_str(config_json).map_err(|_| Error::BadConfig)?;
        let root = doc.as_object().ok_or(Error::BadConfig)?;
        let v = root
            .get("vision_config")
            .and_then(Value::as_object)
            .ok_or(Error::NoVisionTower)?;
        let llm = match root.get("llm_config").and_then(Value::as_object) {
            Some(l) => l,
            None => root
                .get("text_config")
                .and_then(Value::as_object)
                .ok_or(Error::BadConfig)?,
        };
        if let Some(why) = refusal(root, v)? {
            *problem = why;
            return Ok(None);
        }
        let pre: Option<Map<String, Value>> = match preprocessor_json {
            Some(text) => serde_json::from_str(text)
                .ok()
                .and_then(|d: Value| d.as_object().cloned()),
            None => None,
        };
        let hidden = size(v.get("hidden_size"))?;
        let patch = size(v.get("patch_size"))?;
        let layers = size(v.get("num_hidden_layers"))?;
        let heads = size(v.get("num_attention_heads"))?;
        let ratio = float(v.get("mlp_ratio"))?;
        let eps = float(v.get("layer_norm_eps"))?;
        // every size the tower divides by or sizes buffers from, refused by name before it is used
        if hidden == 0 || patch == 0 || layers == 0 || heads == 0 || !(ratio > 0.0 && ratio <= 64.0) || !(eps > 0.0 && eps < 1.0) {
            *problem = "the tower's sizes are not positive (hidden, patch, layers, heads, mlp_ratio, eps)".to_string();
            return Ok(None);
        }
        let temporal = video_number(root.get("video_temporal_patch_size"), 0)?;
        if temporal != 0 && temporal != 2 {
            return Err(Error::BadVideoConfig);
        }
        let target = video_number(field(pre.as_ref(), v, "video_target_num_patches"), 1024)?;
        let patches = size(field(pre.as_ref(), v, "max_num_patches"))?;
        if target < 4
            || target > u32::MAX as usize
            || (temporal != 0 && target > patches / temporal)
        {
            return Err(Error::BadVideoConfig);
        }
        if patches > u32::MAX as usize {
            return Err(Error::BadVideoConfig);
        }
        let product = 3usize
            .checked_mul(temporal.max(1))
            .and_then(|x| x.checked_mul(patch))
            .and_then(|x| x.checked_mul(patch))
            .ok_or(Error::BadVideoConfig)?;
        let _ = product;
        let c = Config {
            hidden,
            layers,
            heads,
            ffn: (hidden as f64 * ratio) as usize,
            eps: eps as f32,
            patch,
            prefix: size(v.get("num_cls_tokens"))? + size(v.get("num_registers"))?,
            side: size(v.get("max_img_size"))? / patch,
            projector_hidden: size(root.get("projector_hidden_size"))?,
            text_hidden: size(llm.get("hidden_size"))?,
            final_norm: match llm.get("num_nextn_predict_layers") {
                Some(n) => size(Some(n))? > 0,
                None => false,
            },
            mean: triple(root.get("norm_mean").or_else(|| v.get("norm_mean")))?,
            std: triple(root.get("norm_std").or_else(|| v.get("norm_std")))?,
            min_patches: u32::try_from(size(field(pre.as_ref(), v, "min_num_patches"))?)
                .map_err(|_| Error::BadConfig)?,
            max_patches: u32::try_from(patches).map_err(|_| Error::BadConfig)?,
            max_model_len: match &pre {
                Some(p) => u32::try_from(size(p.get("max_model_len"))?).map_err(|_| Error::BadConfig)?,
                None => 16384,
            },
            image_token: u32::try_from(size(root.get("img_context_token_id"))?).map_err(|_| Error::BadConfig)?,
            video_temporal: temporal,
            video_target_patches: u32::try_from(target).map_err(|_| Error::BadVideoConfig)?,
        };
        let vit_hidden = size(root.get("vit_hidden_size"))?;
        if c.hidden != vit_hidden {
            *problem = "vit_hidden_size differs from the tower's hidden_size".to_string();
            return Ok(None);
        }
        if c.dim() * c.heads != c.hidden || (c.dim() != 72 && c.dim() != 80) {
            *problem = "the tower's head width is not 72 or 80".to_string();
            return Ok(None);
        }
        let max_img = size(v.get("max_img_size"))?;
        if c.side * patch != max_img || c.min_patches == 0 || c.max_patches < c.min_patches {
            *problem = "the processor's patch bounds are inconsistent".to_string();
            return Ok(None);
        }
        Ok(Some(c))
    }
}

/// The first reason the tower or projector is outside what the kernels compute, or `None`.
/// Upstream: `config.zig:128  fn refusal`.
fn refusal(root: &Map<String, Value>, v: &Map<String, Value>) -> Result<Option<String>, Error> {
    let wants = [
        ("model_type", v, "radio", "the vision tower is not RADIO"),
        ("hidden_act", v, "gelu", "the tower's activation is not exact GELU"),
        ("ps_version", root, "v2", "the pixel shuffle is not version 2"),
    ];
    for (key, obj, want, why) in wants {
        let got = obj.get(key);
        if !is_string(got, want) {
            return Ok(Some(why.to_string()));
        }
    }
    if truthy(v.get("use_swiglu_ffn")) {
        return Ok(Some("the tower's MLP is SwiGLU".to_string()));
    }
    if !truthy(v.get("qkv_bias")) {
        return Ok(Some("the tower's projection has no bias".to_string()));
    }
    if float(v.get("layerscale_value"))? != 1.0 {
        return Ok(Some("the tower's layer scale is not 1.0".to_string()));
    }
    let ratio = float(root.get("downsample_ratio"))?;
    if ratio != 0.5 {
        return Ok(Some(format!("downsample_ratio {ratio} (0.5 only)")));
    }
    if size(v.get("num_channels"))? != Config::CHANNELS {
        return Ok(Some("the tower does not read three channels".to_string()));
    }
    Ok(None)
}

/// The preprocessor's value, else the tower config's.
fn field<'a>(pre: Option<&'a Map<String, Value>>, v: &'a Map<String, Value>, name: &str) -> Option<&'a Value> {
    if let Some(p) = pre {
        if let Some(x) = p.get(name) {
            return Some(x);
        }
    }
    v.get(name)
}

fn is_string(v: Option<&Value>, expected: &str) -> bool {
    v.and_then(Value::as_str) == Some(expected)
}

fn truthy(v: Option<&Value>) -> bool {
    matches!(v, Some(Value::Bool(true)))
}

fn size(v: Option<&Value>) -> Result<usize, Error> {
    let x = v.ok_or(Error::BadConfig)?;
    let i = x.as_i64().ok_or(Error::BadConfig)?;
    usize::try_from(i).map_err(|_| Error::BadConfig)
}

fn float(v: Option<&Value>) -> Result<f64, Error> {
    let x = v.ok_or(Error::BadConfig)?;
    match x {
        Value::Number(n) => n.as_f64().ok_or(Error::BadConfig),
        _ => Err(Error::BadConfig),
    }
}

/// Three numbers as `torch.tensor` reads them: the JSON's double, then float32.
fn triple(v: Option<&Value>) -> Result<[f32; 3], Error> {
    let x = v.ok_or(Error::BadConfig)?;
    let items = x.as_array().ok_or(Error::BadConfig)?;
    if items.len() != 3 {
        return Err(Error::BadConfig);
    }
    let mut out = [0f32; 3];
    for (o, i) in out.iter_mut().zip(items) {
        *o = float(Some(i))? as f32;
    }
    Ok(out)
}

fn video_number(v: Option<&Value>, default: usize) -> Result<usize, Error> {
    let Some(x) = v else {
        return Ok(default);
    };
    let i = x.as_i64().ok_or(Error::BadVideoConfig)?;
    if i < 0 {
        return Err(Error::BadVideoConfig);
    }
    usize::try_from(i).map_err(|_| Error::BadVideoConfig)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = r#"{"downsample_ratio": 0.5, "img_context_token_id": 18, "norm_mean": [0.48145466, 0.4578275, 0.40821073],
 "norm_std": [0.26862954, 0.26130258, 0.27577711], "projector_hidden_size": 20480, "ps_version": "v2",
 "vit_hidden_size": 1280, "llm_config": {"hidden_size": 4096, "num_nextn_predict_layers": 1},
 "vision_config": {"model_type": "radio", "hidden_size": 1280, "num_hidden_layers": 32, "num_attention_heads": 16,
  "mlp_ratio": 4.0, "hidden_act": "gelu", "layer_norm_eps": 1e-06, "layerscale_value": 1.0, "qkv_bias": true,
  "use_swiglu_ffn": false, "patch_size": 16, "num_channels": 3, "num_cls_tokens": 3, "num_registers": 7,
  "max_img_size": 2048, "min_num_patches": 1024, "max_num_patches": 13312}}"#;

    /// Mirrors config.zig:169 "the public checkpoint's image side, and refusals by name".
    #[test]
    fn the_public_checkpoints_image_side_and_refusals_by_name() {
        let mut problem = String::new();
        let c = Config::parse(TEXT, Some("{\"max_model_len\": 16384}"), &mut problem)
            .unwrap()
            .unwrap();
        assert_eq!(c.dim(), 80);
        assert_eq!(c.ffn, 5120);
        assert_eq!(c.prefix, 10);
        assert_eq!(c.side, 128);
        assert_eq!(c.patch_width(), 768);
        assert!(c.final_norm);
        assert_eq!(c.max_patches, 13312);
        assert_eq!(c.mean[0], 0.48145466);
        let swapped = TEXT.replace("\"ps_version\": \"v2\"", "\"ps_version\": \"v1\"");
        let refused = Config::parse(&swapped, None, &mut problem).unwrap();
        assert!(refused.is_none());
        assert_eq!(problem, "the pixel shuffle is not version 2");
        for (from, to) in [
            ("\"patch_size\": 16", "\"patch_size\": 0"),
            ("\"num_attention_heads\": 16", "\"num_attention_heads\": 0"),
            ("\"mlp_ratio\": 4.0", "\"mlp_ratio\": -1.0"),
            ("\"layer_norm_eps\": 1e-06", "\"layer_norm_eps\": 0.0"),
        ] {
            let zero = TEXT.replace(from, to);
            let mut why = String::new();
            assert!(Config::parse(&zero, None, &mut why).unwrap().is_none());
            assert!(why.starts_with("the tower's sizes are not positive"));
        }
    }

    /// Mirrors config.zig:207 "the video side: the temporal patch size and the frame budget, none without one".
    #[test]
    fn the_video_side_temporal_patch_size_and_frame_budget() {
        let text = r#"{"downsample_ratio": 0.5, "img_context_token_id": 18, "norm_mean": [0.48145466, 0.4578275, 0.40821073],
 "norm_std": [0.26862954, 0.26130258, 0.27577711], "projector_hidden_size": 20480, "ps_version": "v2",
 "vit_hidden_size": 1280, "video_temporal_patch_size": 2, "llm_config": {"hidden_size": 4096},
 "vision_config": {"model_type": "radio", "hidden_size": 1280, "num_hidden_layers": 32, "num_attention_heads": 16,
  "mlp_ratio": 4.0, "hidden_act": "gelu", "layer_norm_eps": 1e-06, "layerscale_value": 1.0, "qkv_bias": true,
  "use_swiglu_ffn": false, "patch_size": 16, "num_channels": 3, "num_cls_tokens": 3, "num_registers": 7,
  "max_img_size": 2048, "min_num_patches": 1024, "max_num_patches": 13312}}"#;
        let mut problem = String::new();
        let c = Config::parse(
            text,
            Some("{\"video_target_num_patches\": 1024, \"max_model_len\": 16384}"),
            &mut problem,
        )
        .unwrap()
        .unwrap();
        assert_eq!(c.video_temporal, 2);
        assert_eq!(c.video_width(), 1536);
        assert_eq!(c.video_target_patches, 1024);
        let none = text.replace("\"video_temporal_patch_size\": 2, ", "");
        let d = Config::parse(&none, None, &mut problem).unwrap().unwrap();
        assert_eq!(d.video_temporal, 0);
    }

    const VIDEO_CONFIG: &str = include_str!("../fixtures/video_config.json");

    /// Mirrors config.zig:229 "video config refuses unsupported temporal and grid metadata before casts".
    #[test]
    fn video_config_refuses_unsupported_temporal_and_grid_metadata_before_casts() {
        for key in ["video_temporal_patch_size", "video_target_num_patches"] {
            let bad_values: &[&str] = if key == "video_temporal_patch_size" {
                &["-1", "1", "3", "9223372036854775807", "\"2\"", "null", "1.0"]
            } else {
                &["-1", "0", "3", "4294967296", "\"1024\"", "null", "1.0"]
            };
            for value in bad_values {
                let mut parsed: Value = serde_json::from_str(VIDEO_CONFIG).unwrap();
                let v: Value = serde_json::from_str(value).unwrap();
                if key == "video_temporal_patch_size" {
                    parsed.as_object_mut().unwrap().insert(key.to_string(), v);
                } else {
                    parsed["vision_config"]
                        .as_object_mut()
                        .unwrap()
                        .insert(key.to_string(), v);
                }
                let bytes = serde_json::to_string(&parsed).unwrap();
                let mut problem = String::new();
                assert_eq!(
                    Config::parse(&bytes, None, &mut problem),
                    Err(Error::BadVideoConfig),
                    "{key} = {value}"
                );
            }
        }
    }
}
