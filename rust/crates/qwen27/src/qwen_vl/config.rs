//! A Qwen-VL checkpoint's image settings: its tower's shape, the image
//! marker ids and the image processor's bounds.
//!
//! Port of `zig/src/core/qwen_vl/config.zig` (191 lines).

use serde_json::Value;
use std::fmt;

/// Upstream: `config.zig:4  pub const Error = error{ OutOfMemory, VisionConfig }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    VisionConfig,
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("VisionConfig")
    }
}

impl std::error::Error for ConfigError {}

/// Upstream: `config.zig:6  pub const Config`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub depth: u32,
    pub hidden: u32,
    pub heads: u32,
    pub intermediate: u32,
    pub out_hidden: u32,
    pub patch: u32,
    pub temporal: u32,
    pub merge: u32,
    pub positions: u32,
    pub image_token: u32,
    pub vision_start: u32,
    pub vision_end: u32,
    pub video_token: Option<u32>,
    pub min_pixels: u64,
    pub max_pixels: u64,
    pub rescale: f64,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub deepstack: [u32; MAX_DEEPSTACK],
    pub deepstack_len: u32,
}

/// Upstream: `config.zig:29  Config.max_deepstack`.
pub const MAX_DEEPSTACK: usize = 4;

impl Config {
    /// The DeepStack taps, in block order.
    pub fn taps(&self) -> &[u32] {
        &self.deepstack[..self.deepstack_len as usize]
    }

    /// Upstream: `config.zig:41  pub fn headDim`.
    pub fn head_dim(&self) -> u32 {
        self.hidden / self.heads
    }

    /// The checkpoint's picture geometry and normalization: torchvision's
    /// resize with fused mean/std (`config.zig:37  fn patches`).
    #[must_use]
    pub fn patches(&self) -> tensorfold_core::picture_patches::Patches {
        tensorfold_core::picture_patches::Patches {
            patch: self.patch,
            temporal: self.temporal,
            merge: self.merge,
            min_pixels: self.min_pixels,
            max_pixels: self.max_pixels,
            rescale: self.rescale,
            mean: self.mean,
            std: self.std,
            resize: tensorfold_core::picture_resample::Kind::Torch,
            fused: true,
        }
    }

    /// Upstream: `config.zig:46  pub fn patchWidth`.
    pub fn patch_width(&self) -> u32 {
        3 * self.temporal * self.patch * self.patch
    }

    /// Upstream: `config.zig:51  pub fn factor`.
    pub fn factor(&self) -> u32 {
        self.patch * self.merge
    }

    /// Upstream: `config.zig:56  pub fn side`.
    pub fn side(&self) -> u32 {
        (self.positions as f64).sqrt() as u32
    }

    /// Upstream: `config.zig:61  pub fn merged`.
    pub fn merged(&self) -> u32 {
        self.hidden * self.merge * self.merge
    }

    /// `config.json`'s vision_config and marker ids, then the image processor
    /// (preprocessor, then processor_config.json).
    ///
    /// Upstream: `config.zig:66  pub fn parse`.
    pub fn parse(
        config_json: &str,
        preprocessor_json: Option<&str>,
        processor_json: Option<&str>,
    ) -> Result<Option<Config>, ConfigError> {
        Self::parse_with(config_json, preprocessor_json, processor_json, false)
    }

    /// `parse`, with DeepStack taps read too.
    ///
    /// Upstream: `config.zig:71  pub fn parseDeepStack`.
    pub fn parse_deep_stack(
        config_json: &str,
        preprocessor_json: Option<&str>,
        processor_json: Option<&str>,
    ) -> Result<Option<Config>, ConfigError> {
        Self::parse_with(config_json, preprocessor_json, processor_json, true)
    }

    #[allow(clippy::excessive_precision)]
    fn parse_with(
        config_json: &str,
        preprocessor_json: Option<&str>,
        processor_json: Option<&str>,
        deep: bool,
    ) -> Result<Option<Config>, ConfigError> {
        let doc: Value =
            serde_json::from_str(config_json).map_err(|_| ConfigError::VisionConfig)?;
        let root = doc.as_object().ok_or(ConfigError::VisionConfig)?;
        let Some(vc) = root.get("vision_config") else {
            return Ok(None);
        };
        let Some(vc) = vc.as_object() else {
            return Ok(None);
        };
        let mut c = Config {
            depth: 0,
            hidden: 0,
            heads: 0,
            intermediate: 0,
            out_hidden: 0,
            patch: 0,
            temporal: 0,
            merge: 0,
            positions: 0,
            image_token: 0,
            vision_start: 0,
            vision_end: 0,
            video_token: None,
            min_pixels: 56 * 56,
            max_pixels: 28 * 28 * 1280,
            rescale: 1.0 / 255.0,
            mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            std: [0.268_629_54, 0.261_302_58, 0.275_777_11],
            deepstack: [0; MAX_DEEPSTACK],
            deepstack_len: 0,
        };
        c.depth = positive(vc.get("depth"))?;
        c.hidden = positive(vc.get("hidden_size"))?;
        c.heads = positive(vc.get("num_heads"))?;
        c.intermediate = positive(vc.get("intermediate_size"))?;
        c.out_hidden = positive(vc.get("out_hidden_size"))?;
        c.patch = positive(vc.get("patch_size"))?;
        c.temporal = positive(vc.get("temporal_patch_size"))?;
        c.merge = positive(vc.get("spatial_merge_size"))?;
        c.positions = positive(vc.get("num_position_embeddings"))?;
        c.image_token = positive(root.get("image_token_id"))?;
        c.vision_start = positive(root.get("vision_start_token_id"))?;
        c.vision_end = positive(root.get("vision_end_token_id"))?;
        if let Some(v) = root.get("video_token_id") {
            c.video_token = Some(positive(Some(v))?);
        }
        if let Some(v) = vc.get("in_channels") {
            if positive(Some(v))? != 3 {
                return Err(ConfigError::VisionConfig);
            }
        }
        let act = vc.get("hidden_act").ok_or(ConfigError::VisionConfig)?;
        if act.as_str() != Some("gelu_pytorch_tanh") {
            return Err(ConfigError::VisionConfig);
        }
        if let Some(d) = vc.get("deepstack_visual_indexes") {
            let arr = d.as_array().ok_or(ConfigError::VisionConfig)?;
            if (!deep && !arr.is_empty()) || arr.len() > MAX_DEEPSTACK {
                return Err(ConfigError::VisionConfig);
            }
            let mut prev = 0u32;
            for (i, v) in arr.iter().enumerate() {
                let n = v.as_i64().ok_or(ConfigError::VisionConfig)?;
                if n < 0 || n >= c.depth as i64 {
                    return Err(ConfigError::VisionConfig);
                }
                let at = n as u32;
                if i > 0 && at <= prev {
                    return Err(ConfigError::VisionConfig);
                }
                c.deepstack[i] = at;
                prev = at;
            }
            c.deepstack_len = arr.len() as u32;
        }
        let s = c.side();
        if s * s != c.positions
            || s < 2
            || c.hidden % c.heads != 0
            || c.head_dim() % 4 != 0
        {
            return Err(ConfigError::VisionConfig);
        }
        for (i, text) in [preprocessor_json, processor_json].into_iter().enumerate() {
            if let Some(t) = text {
                let p: Value = serde_json::from_str(t).map_err(|_| ConfigError::VisionConfig)?;
                let po = p.as_object().ok_or(ConfigError::VisionConfig)?;
                let ip = if i == 0 {
                    po
                } else {
                    match po.get("image_processor") {
                        Some(v) => v.as_object().ok_or(ConfigError::VisionConfig)?,
                        None => continue,
                    }
                };
                c.processor(ip)?;
            }
        }
        if c.min_pixels > c.max_pixels || c.rescale <= 0.0 {
            return Err(ConfigError::VisionConfig);
        }
        Ok(Some(c))
    }

    /// One processor object's fields over the defaults; its patch geometry
    /// must be the tower's.
    fn processor(&mut self, o: &serde_json::Map<String, Value>) -> Result<(), ConfigError> {
        if let Some(v) = o.get("patch_size") {
            if positive(Some(v))? != self.patch {
                return Err(ConfigError::VisionConfig);
            }
        }
        if let Some(v) = o.get("temporal_patch_size") {
            if positive(Some(v))? != self.temporal {
                return Err(ConfigError::VisionConfig);
            }
        }
        if let Some(v) = o.get("merge_size") {
            if positive(Some(v))? != self.merge {
                return Err(ConfigError::VisionConfig);
            }
        }
        if let Some(size) = o.get("size").and_then(|v| v.as_object()) {
            if let Some(v) = size.get("shortest_edge") {
                self.min_pixels = positive(Some(v))? as u64;
            }
            if let Some(v) = size.get("longest_edge") {
                self.max_pixels = positive(Some(v))? as u64;
            }
        }
        if let Some(v) = o.get("min_pixels") {
            self.min_pixels = positive(Some(v))? as u64;
        }
        if let Some(v) = o.get("max_pixels") {
            self.max_pixels = positive(Some(v))? as u64;
        }
        if let Some(v) = o.get("rescale_factor") {
            self.rescale = number(v).ok_or(ConfigError::VisionConfig)?;
        }
        for (key, dst) in [("image_mean", &mut self.mean), ("image_std", &mut self.std)] {
            if let Some(v) = o.get(key) {
                let arr = v.as_array().ok_or(ConfigError::VisionConfig)?;
                if arr.len() != 3 {
                    return Err(ConfigError::VisionConfig);
                }
                for (i, x) in arr.iter().enumerate() {
                    dst[i] = number(x).ok_or(ConfigError::VisionConfig)? as f32;
                }
            }
        }
        for x in self.std {
            if x == 0.0 {
                return Err(ConfigError::VisionConfig);
            }
        }
        Ok(())
    }
}

fn positive(v: Option<&Value>) -> Result<u32, ConfigError> {
    let x = v.ok_or(ConfigError::VisionConfig)?;
    let n = x.as_u64().ok_or(ConfigError::VisionConfig)?;
    if n == 0 || n > u32::MAX as u64 {
        return Err(ConfigError::VisionConfig);
    }
    Ok(n as u32)
}

fn number(v: &Value) -> Option<f64> {
    v.as_f64()
}

/// The 27B's own files, trimmed: its vision_config, marker ids and image processor.
///
/// Upstream: `config.zig:148  pub const sample_config`.
pub const SAMPLE_CONFIG: &str = r#"{"image_token_id": 248056, "video_token_id": 248057, "vision_start_token_id": 248053, "vision_end_token_id": 248054,
 "vision_config": {"deepstack_visual_indexes": [], "depth": 27, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152,
  "in_channels": 3, "intermediate_size": 4304, "num_heads": 16, "num_position_embeddings": 2304, "out_hidden_size": 5120,
  "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2}}"#;
pub const SAMPLE_PREPROCESSOR: &str = r#"{"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "temporal_patch_size": 2,
 "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}"#;
pub const SAMPLE_PROCESSOR: &str = r#"{"image_processor": {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "max_pixels": 16777216,
 "merge_size": 2, "min_pixels": 65536, "patch_size": 16, "rescale_factor": 0.00392156862745098, "temporal_patch_size": 2}}"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `config.zig:163  test "the 27B's files parse to its tower, markers and pixel bounds"`.
    #[test]
    fn the_27b_files_parse_to_its_tower_markers_and_pixel_bounds() {
        let c = Config::parse(
            SAMPLE_CONFIG,
            Some(SAMPLE_PREPROCESSOR),
            Some(SAMPLE_PROCESSOR),
        )
        .expect("parse")
        .expect("some");
        assert_eq!(27, c.depth);
        assert_eq!(72, c.head_dim());
        assert_eq!(1536, c.patch_width());
        let p = c.patches();
        assert_eq!(tensorfold_core::picture_resample::Kind::Torch, p.resize);
        assert!(p.fused);
        assert_eq!(48, c.side());
        assert_eq!(4608, c.merged());
        assert_eq!(5120, c.out_hidden);
        assert_eq!(248056, c.image_token);
        assert_eq!(65536, c.min_pixels);
        assert_eq!(16777216, c.max_pixels);
        assert_eq!(1.0 / 255.0, c.rescale);
        assert_eq!([0.5f32; 3], c.mean);
        assert!(Config::parse(r#"{"model_type": "qwen3_5"}"#, None, None)
            .expect("parse")
            .is_none());
    }

    /// Upstream: `config.zig:185  test "a tower these kernels do not read is refused"`.
    #[test]
    fn a_tower_these_kernels_do_not_read_is_refused() {
        let swaps = [
            ("\"deepstack_visual_indexes\": []", "\"deepstack_visual_indexes\": [8]"),
            ("gelu_pytorch_tanh", "silu"),
            ("\"num_position_embeddings\": 2304", "\"num_position_embeddings\": 2300"),
            ("\"num_heads\": 16", "\"num_heads\": 0"),
        ];
        for (from, to) in swaps {
            let text = SAMPLE_CONFIG.replace(from, to);
            assert_eq!(
                Err(ConfigError::VisionConfig),
                Config::parse(&text, None, None).map(|_| ())
            );
        }
        let other_patch = SAMPLE_PREPROCESSOR.replace("\"patch_size\": 16", "\"patch_size\": 14");
        assert_eq!(
            Err(ConfigError::VisionConfig),
            Config::parse(SAMPLE_CONFIG, Some(&other_patch), None).map(|_| ())
        );
    }

    /// Upstream: `config.zig:203  test "DeepStack taps: the opt-in reads Qwen3-VL's [8, 16, 24], parse still refuses them, bad lists are refused"`.
    #[test]
    fn deepstack_taps_opt_in_and_bad_lists_refused() {
        let deep = SAMPLE_CONFIG.replace(
            "\"deepstack_visual_indexes\": []",
            "\"deepstack_visual_indexes\": [8, 16, 24]",
        );
        let c = Config::parse_deep_stack(&deep, Some(SAMPLE_PREPROCESSOR), None)
            .expect("parse")
            .expect("some");
        assert_eq!(&[8, 16, 24], c.taps());
        assert_eq!(65536, c.min_pixels);
        assert!(Config::parse(&deep, None, None).is_err());
        let plain = Config::parse_deep_stack(SAMPLE_CONFIG, Some(SAMPLE_PREPROCESSOR), None)
            .expect("parse")
            .expect("some");
        assert!(plain.taps().is_empty());
        assert_eq!(
            Config::parse(SAMPLE_CONFIG, Some(SAMPLE_PREPROCESSOR), None)
                .expect("parse")
                .expect("some"),
            plain
        );
        let absent = SAMPLE_CONFIG.replace("\"deepstack_visual_indexes\": [], ", "");
        assert!(Config::parse_deep_stack(&absent, None, None)
            .expect("parse")
            .expect("some")
            .taps()
            .is_empty());
        for list in [
            "[16, 8]", "[8, 8]", "[27]", "[-1]", "[1, 2, 3, 4, 5]", "[8.0]", "8", "[\"8\"]",
        ] {
            let text = SAMPLE_CONFIG.replace("[]", list);
            assert!(
                Config::parse_deep_stack(&text, None, None).is_err(),
                "list {list}"
            );
        }
        let four = SAMPLE_CONFIG.replace("[]", "[0, 1, 2, 26]");
        assert_eq!(
            &[0, 1, 2, 26],
            Config::parse_deep_stack(&four, None, None)
                .expect("parse")
                .expect("some")
                .taps()
        );
    }
}
