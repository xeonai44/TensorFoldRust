//! GLM-5.3-Flash's image tower: its shape and config reading, Metal-free
//! (every backend's image.zig reads it).
//!
//! Port of `zig/src/families/glm/vision_config.zig` (83 lines).

use serde_json::{Map, Value};

// The tower this file reads; `Config::parse` refuses a checkpoint whose
// vision_config differs.
pub const HIDDEN: u32 = 1024;
pub const HEADS: u32 = 16;
pub const HEAD_DIM: u32 = 64;
pub const DEPTH: u32 = 24;
pub const MLP_INTER: u32 = 4096;
/// The language model's width.
pub const OUT_HIDDEN: u32 = 4096;
pub const MERGER_INTER: u32 = 10240;
pub const PATCH: u32 = 14;
pub const TEMPORAL: u32 = 2;
pub const MERGE: u32 = 2;
/// A patch's values, channel by frame by row by column.
pub const PATCH_WIDTH: u32 = 3 * TEMPORAL * PATCH * PATCH; // 1176
pub const PATCHES_PER_TOKEN: u32 = MERGE * MERGE;

/// --vision's limits: image tokens a prompt may hold in all (scratch and rows
/// are sized for them), and images.
///
/// Upstream: `vision_config.zig:19  pub const Limits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub image_tokens: u32,
    pub max_images: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            image_tokens: 4096,
            max_images: 4,
        }
    }
}

/// The tower's admitted shape and processor settings.
///
/// Upstream: `vision_config.zig:21  pub const Config`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub eps: f32,
    /// swiglu_limit.
    pub limit: f32,
    pub image_token: u32,
    pub image_start: u32,
    pub image_end: u32,
    /// video_start_token_id, video_token_id, video_end_token_id: the
    /// checkpoint reads videos.
    pub video: Option<[u32; 3]>,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub min_tokens: u32,
    pub max_tokens: u32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            eps: 1e-5,
            limit: 10.0,
            image_token: 0,
            image_start: 0,
            image_end: 0,
            video: None,
            mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            // upstream's last two literals are 0.26130258 and 0.27577711; these
            // are their shortest f32 forms
            std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
            min_tokens: 16,
            max_tokens: 8000,
        }
    }
}

/// The tower reader's refusals.
#[derive(Debug)]
pub enum Error {
    /// The checkpoint's vision_config is not the tower this build reads.
    VisionConfig,
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::VisionConfig => f.write_str("VisionConfig"),
            Error::Json(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

fn object(v: &Value) -> Option<&Map<String, Value>> {
    v.as_object()
}

fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

fn integer(v: &Value) -> Option<u32> {
    match v {
        Value::Number(n) => n.as_u64().and_then(|n| u32::try_from(n).ok()),
        _ => None,
    }
}

impl Config {
    /// config.json's vision_config and image token ids, processor_config.json's
    /// image processor; None: no tower.
    ///
    /// Upstream: `vision_config.zig:34  pub fn parse`.
    ///
    /// # Errors
    /// [`Error::VisionConfig`] for a tower whose shape or processor differs
    /// from the one this build reads, and the JSON's own error.
    pub fn parse(
        config_json: &[u8],
        processor_json: Option<&[u8]>,
    ) -> Result<Option<Config>, Error> {
        let doc: Value = serde_json::from_slice(config_json)?;
        let Some(vc) = doc
            .as_object()
            .and_then(|o| o.get("vision_config"))
            .and_then(object)
        else {
            return Ok(None);
        };
        let want: [(&str, u32); 10] = [
            ("depth", DEPTH),
            ("hidden_size", HIDDEN),
            ("num_heads", HEADS),
            ("intermediate_size", MLP_INTER),
            ("out_hidden_size", OUT_HIDDEN),
            ("projection_intermediate_size", MERGER_INTER),
            ("patch_size", PATCH),
            ("temporal_patch_size", TEMPORAL),
            ("spatial_merge_size", MERGE),
            ("in_channels", 3),
        ];
        for (name, value) in want {
            match vc.get(name) {
                Some(v) if integer(v) == Some(value) => {}
                _ => return Err(Error::VisionConfig),
            }
        }
        match vc.get("hidden_act") {
            Some(Value::String(s)) if s == "silu" => {}
            _ => return Err(Error::VisionConfig),
        }
        let mut c = Config::default();
        if let Some(v) = vc.get("rms_norm_eps") {
            c.eps = number(v).ok_or(Error::VisionConfig)? as f32;
        }
        if let Some(v) = vc.get("swiglu_limit") {
            c.limit = number(v).ok_or(Error::VisionConfig)? as f32;
        }
        let root = doc.as_object().ok_or(Error::VisionConfig)?;
        for (name, field) in [
            ("image_token_id", 0),
            ("image_start_token_id", 1),
            ("image_end_token_id", 2),
        ] {
            let n = root
                .get(name)
                .and_then(integer)
                .ok_or(Error::VisionConfig)?;
            match field {
                0 => c.image_token = n,
                1 => c.image_start = n,
                _ => c.image_end = n,
            }
        }
        if let (Some(s), Some(t), Some(e)) = (
            root.get("video_start_token_id").and_then(integer),
            root.get("video_token_id").and_then(integer),
            root.get("video_end_token_id").and_then(integer),
        ) {
            c.video = Some([s, t, e]);
        }
        let Some(pj) = processor_json else {
            return Ok(Some(c));
        };
        let pdoc: Value = serde_json::from_slice(pj)?;
        let Some(ip) = pdoc.as_object().and_then(|o| o.get("image_processor")) else {
            return Ok(Some(c));
        };
        let ip = object(ip).ok_or(Error::VisionConfig)?;
        for (name, value) in [
            ("patch_size", PATCH),
            ("temporal_patch_size", TEMPORAL),
            ("merge_size", MERGE),
        ] {
            if let Some(v) = ip.get(name) {
                if integer(v) != Some(value) {
                    return Err(Error::VisionConfig);
                }
            }
        }
        if let Some(v) = ip.get("patch_expand_factor") {
            if integer(v) != Some(1) {
                return Err(Error::VisionConfig);
            }
        }
        for (name, dst) in [("image_mean", &mut c.mean), ("image_std", &mut c.std)] {
            if let Some(v) = ip.get(name) {
                let Some(items) = v.as_array() else {
                    return Err(Error::VisionConfig);
                };
                if items.len() != 3 {
                    return Err(Error::VisionConfig);
                }
                for (x, at) in items.iter().zip(dst.iter_mut()) {
                    *at = number(x).ok_or(Error::VisionConfig)? as f32;
                }
            }
        }
        if let Some(v) = ip.get("min_image_tokens") {
            c.min_tokens = integer(v).ok_or(Error::VisionConfig)?;
        }
        if let Some(v) = ip.get("max_image_tokens") {
            c.max_tokens = integer(v).ok_or(Error::VisionConfig)?;
        }
        Ok(Some(c))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for the reader; this one pins the full tower and
    /// processor.
    #[test]
    fn the_full_tower_reads_its_shape_and_processor() {
        let config = br#"{
            "vision_config": {
                "depth": 24, "hidden_size": 1024, "num_heads": 16,
                "intermediate_size": 4096, "out_hidden_size": 4096,
                "projection_intermediate_size": 10240, "patch_size": 14,
                "temporal_patch_size": 2, "spatial_merge_size": 2, "in_channels": 3,
                "hidden_act": "silu", "rms_norm_eps": 1e-6, "swiglu_limit": 5
            },
            "image_token_id": 101, "image_start_token_id": 102, "image_end_token_id": 103
        }"#;
        let processor = br#"{
            "image_processor": {
                "patch_size": 14, "temporal_patch_size": 2, "merge_size": 2,
                "patch_expand_factor": 1,
                "image_mean": [0.1, 0.2, 0.3], "image_std": [0.4, 0.5, 0.6],
                "min_image_tokens": 8, "max_image_tokens": 4096
            }
        }"#;
        let c = Config::parse(config, Some(processor))
            .expect("a valid tower")
            .expect("a tower");
        assert_eq!(c.eps, 1e-6f32);
        assert_eq!(c.limit, 5.0);
        assert_eq!(c.image_token, 101);
        assert_eq!(c.image_start, 102);
        assert_eq!(c.image_end, 103);
        assert_eq!(c.video, None);
        assert_eq!(c.mean, [0.1, 0.2, 0.3]);
        assert_eq!(c.std, [0.4, 0.5, 0.6]);
        assert_eq!(c.min_tokens, 8);
        assert_eq!(c.max_tokens, 4096);
        // the processor is optional: its absence keeps the defaults
        let bare = Config::parse(config, None).expect("valid").expect("tower");
        assert_eq!(bare.mean, Config::default().mean);
        assert_eq!(bare.min_tokens, 16);
    }

    /// Upstream has no walk for the absence; this one pins that a checkpoint
    /// without the tower (or with a non-object one) is None, not an error.
    #[test]
    fn a_checkpoint_without_the_tower_is_none() {
        assert_eq!(Config::parse(b"{}", None).expect("no tower"), None);
        assert_eq!(
            Config::parse(br#"{"vision_config": 3}"#, None).expect("no tower"),
            None
        );
    }

    /// Upstream has no walk for the refusals; this one pins a wrong shape, a
    /// wrong activation, and a wrong processor size.
    #[test]
    fn a_wrong_shape_or_processor_is_refused() {
        let good = br#"{
            "vision_config": {
                "depth": 24, "hidden_size": 1024, "num_heads": 16,
                "intermediate_size": 4096, "out_hidden_size": 4096,
                "projection_intermediate_size": 10240, "patch_size": 14,
                "temporal_patch_size": 2, "spatial_merge_size": 2, "in_channels": 3,
                "hidden_act": "silu"
            },
            "image_token_id": 101, "image_start_token_id": 102, "image_end_token_id": 103
        }"#;
        let wrong_depth = String::from_utf8(good.to_vec())
            .expect("utf8")
            .replace("\"depth\": 24", "\"depth\": 23");
        assert!(matches!(
            Config::parse(wrong_depth.as_bytes(), None),
            Err(Error::VisionConfig)
        ));
        let wrong_act = String::from_utf8(good.to_vec())
            .expect("utf8")
            .replace("\"silu\"", "\"gelu\"");
        assert!(matches!(
            Config::parse(wrong_act.as_bytes(), None),
            Err(Error::VisionConfig)
        ));
        let bad_processor = br#"{"image_processor": {"patch_size": 15}}"#;
        assert!(matches!(
            Config::parse(good, Some(bad_processor)),
            Err(Error::VisionConfig)
        ));
        let short_mean = br#"{"image_processor": {"image_mean": [0.1, 0.2]}}"#;
        assert!(matches!(
            Config::parse(good, Some(short_mean)),
            Err(Error::VisionConfig)
        ));
        assert!(matches!(
            Config::parse(b"not json", None),
            Err(Error::Json(_))
        ));
    }
}
