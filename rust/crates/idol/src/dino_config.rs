//! DINOv3 ViT-H+/16's geometry at Idol's 1024 x 1024 input, and the check that
//! a timm snapshot names that model.
//!
//! Port of `zig/src/families/idol/dino_config.zig` (46 lines).

use serde_json::Value;

pub const WIDTH: usize = 1280;
pub const HEADS: usize = 20;
pub const HEAD_DIM: usize = WIDTH / HEADS;
/// SwiGLU's hidden width: gate and up projections of 5,120 each.
pub const FFN: usize = 5120;
pub const LAYERS: usize = 32;
pub const PATCH: usize = 16;
pub const IMAGE: usize = 1024;
pub const GRID: usize = IMAGE / PATCH;
pub const PATCHES: usize = GRID * GRID;
/// The class token and four registers, ahead of the patches: no rotary.
pub const PREFIX: usize = 5;
pub const ROWS: usize = PREFIX + PATCHES;
/// Every nn.LayerNorm of the model and ImageEncoder's last F.layer_norm.
pub const EPS: f32 = 1e-5;
/// RoPE's base: periods 100^(4i/64) for i < 16, on each axis.
pub const ROPE_THETA: f64 = 100.0;
pub const ROPE_FREQS: usize = HEAD_DIM / 4;
/// One patch's pixels, channel then row then column: the conv weight
/// `[1280, 3, 16, 16]` flattened.
pub const PATCH_K: usize = 3 * PATCH * PATCH;
/// timm's tensors: six outside the blocks (patch conv and bias, class token,
/// registers, last norm), fifteen a block.
pub const TENSORS: usize = 6 + 15 * LAYERS;

/// The config reader's refusals.
#[derive(Debug)]
pub enum Error {
    BadConfig,
    NotDinov3,
    UnsupportedGeometry,
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadConfig => "BadConfig",
            Error::NotDinov3 => "NotDinov3",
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

/// Accepts timm's `vit_huge_plus_patch16_dinov3` snapshot config (1,280
/// features); anything else is refused.
///
/// Upstream: `dino_config.zig:28  pub fn check`.
///
/// # Errors
/// [`Error::BadConfig`] for a non-object or missing fields,
/// [`Error::NotDinov3`] for another architecture, and
/// [`Error::UnsupportedGeometry`] for another width.
pub fn check(text: &[u8]) -> Result<(), Error> {
    let doc: Value = serde_json::from_slice(text)?;
    let Value::Object(o) = &doc else {
        return Err(Error::BadConfig);
    };
    let Some(arch) = o.get("architecture") else {
        return Err(Error::BadConfig);
    };
    match arch {
        Value::String(s) if s == "vit_huge_plus_patch16_dinov3" => {}
        _ => return Err(Error::NotDinov3),
    }
    let Some(features) = o.get("num_features") else {
        return Err(Error::BadConfig);
    };
    match features {
        Value::Number(n) if n.as_u64() == Some(WIDTH as u64) => {}
        _ => return Err(Error::UnsupportedGeometry),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors dino_config.zig:38: timm's DINOv3 H+/16 config passes; another
    /// architecture or width does not.
    #[test]
    fn timms_dinov3_config_passes_and_others_do_not() {
        check(br#"{"architecture": "vit_huge_plus_patch16_dinov3", "num_classes": 0, "num_features": 1280}"#)
            .expect("the released config");
        assert!(matches!(
            check(br#"{"architecture": "vit_large_patch16_dinov3", "num_features": 1024}"#),
            Err(Error::NotDinov3)
        ));
        assert!(matches!(
            check(br#"{"architecture": "vit_huge_plus_patch16_dinov3", "num_features": 1024}"#),
            Err(Error::UnsupportedGeometry)
        ));
        assert!(matches!(check(b"[]"), Err(Error::BadConfig)));
        assert_eq!(ROWS, 4101);
        assert_eq!(TENSORS, 486);
    }
}
