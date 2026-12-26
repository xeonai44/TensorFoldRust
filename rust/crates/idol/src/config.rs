//! Idol's denoiser geometry, and the check that a snapshot's config.json names
//! that denoiser.
//!
//! Port of `zig/src/families/idol/config.zig` (71 lines).

use serde_json::Value;

pub const HIDDEN: usize = 1024;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = HIDDEN / HEADS;
pub const FFN: usize = 4 * HIDDEN;
pub const LAYERS: usize = 24;
/// The noise and condition refiners' blocks, each.
pub const REFINERS: usize = 2;
pub const LATENT_ROWS: usize = 8192;
pub const LATENT_CHANNELS: usize = 16;
pub const CAMERA_CHANNELS: usize = 5;
/// DINOv3 ViT-H+/16 rows at 1024 x 1024: 64 x 64 patches, the class token and
/// four registers.
pub const COND_ROWS: usize = 4101;
pub const COND_CHANNELS: usize = 1280;
pub const COND2_CHANNELS: usize = 128;
/// Latent, condition and camera rows through the joint blocks.
pub const JOINT_ROWS: usize = LATENT_ROWS + COND_ROWS + 1;
/// RePo's hidden width (model_channels / 8) and its frequencies per head: 10,
/// 10 and 12 for x, y and z.
pub const REPO_HIDDEN: usize = HIDDEN / 8;
pub const REPO_PAIRS: usize = HEAD_DIM / 2;
pub const TIME_DIM: usize = 256;
/// Every transformer block's LayerNorm32, fixed in idol-sdk's layers.py, not
/// a config setting.
pub const BLOCK_EPS: f32 = 1e-6;
/// RePo's LayerNorm32 and the output's F.layer_norm take torch's default.
pub const DEFAULT_EPS: f32 = 1e-5;
/// Modulated blocks: the noise refiner's, then the joint blocks.
pub const MODULATED: usize = REFINERS + LAYERS;

/// The config reader's refusals.
#[derive(Debug)]
pub enum Error {
    BadConfig,
    NotIdol,
    UnsupportedGeometry,
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadConfig => "BadConfig",
            Error::NotIdol => "NotIdol",
            Error::UnsupportedGeometry => "UnsupportedGeometry",
            Error::Json(e) => return e.fmt(f),
        })
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

/// Accepts the snapshot config whose denoiser this family runs
/// (LatentSeqMMFlowModel at its released size).
///
/// Upstream: `config.zig:32  pub fn check`.
///
/// # Errors
/// [`Error::BadConfig`] for a malformed document or missing field,
/// [`Error::NotIdol`] for another denoiser class, and
/// [`Error::UnsupportedGeometry`] for another released geometry.
pub fn check(text: &[u8]) -> Result<(), Error> {
    let doc: Value = serde_json::from_slice(text)?;
    let Value::Object(root) = &doc else {
        return Err(Error::BadConfig);
    };
    let Some(Value::Object(den)) = root.get("denoiser") else {
        return Err(Error::BadConfig);
    };
    let Some(name) = den.get("name") else {
        return Err(Error::BadConfig);
    };
    match name {
        Value::String(s) if s == "LatentSeqMMFlowModel" => {}
        _ => return Err(Error::NotIdol),
    }
    let Some(Value::Object(args)) = den.get("args") else {
        return Err(Error::BadConfig);
    };
    let want: [(&str, i64); 10] = [
        ("q_token_length", LATENT_ROWS as i64),
        ("in_channels", LATENT_CHANNELS as i64),
        ("cam_channels", CAMERA_CHANNELS as i64),
        ("model_channels", HIDDEN as i64),
        ("cond_channels", COND_CHANNELS as i64),
        ("cond2_channels", COND2_CHANNELS as i64),
        ("num_blocks", LAYERS as i64),
        ("num_refiner_blocks", REFINERS as i64),
        ("num_heads", HEADS as i64),
        ("mlp_ratio", 4),
    ];
    for (key, value) in want {
        let Some(v) = args.get(key) else {
            return Err(Error::BadConfig);
        };
        match v {
            Value::Number(n) if n.as_i64() == Some(value) => {}
            _ => return Err(Error::UnsupportedGeometry),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{"denoiser": {"name": "LatentSeqMMFlowModel", "args": {"q_token_length": 8192, "in_channels": 16, "cam_channels": 5, "model_channels": 1024, "cond_channels": 1280, "cond2_channels": 128, "num_blocks": 24, "num_refiner_blocks": 2, "num_heads": 16, "mlp_ratio": 4}}, "image_size": 1024, "max_voxel_level": 8}"#;

    /// Mirrors config.zig:58: the released denoiser config passes; another
    /// depth, width or class does not.
    #[test]
    fn the_released_denoiser_config_passes_another_depth_width_or_class_does_not() {
        check(SAMPLE.as_bytes()).expect("the released config");
        let deeper = SAMPLE.replace("\"num_blocks\": 24", "\"num_blocks\": 12");
        assert!(matches!(
            check(deeper.as_bytes()),
            Err(Error::UnsupportedGeometry)
        ));
        let missing = SAMPLE.replace("\"mlp_ratio\": 4", "\"mlp\": 4");
        assert!(matches!(check(missing.as_bytes()), Err(Error::BadConfig)));
        let other = SAMPLE.replace("LatentSeqMMFlowModel", "LatentFlowModel");
        assert!(matches!(check(other.as_bytes()), Err(Error::NotIdol)));
        assert!(matches!(
            check(br#"{"decoder": {}}"#),
            Err(Error::BadConfig)
        ));
    }
}
