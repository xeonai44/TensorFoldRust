//! MOSS-Image's transformer geometry, and the check that a checkpoint's
//! `transformer/config.json` is that geometry.
//!
//! Port of `zig/src/families/moss_image/config.zig` (94 lines).

pub const HIDDEN: usize = 3072;
pub const HEADS: usize = 24;
pub const HEAD_DIM: usize = HIDDEN / HEADS;
pub const FFN: usize = 8192;
pub const LAYERS: usize = 42;
/// The prompt refiner's blocks ahead of the joint ones.
pub const TEXT_LAYERS: usize = 2;
pub const CONTEXT: usize = 4096;
pub const TIME_DIM: usize = 256;
pub const CHANNELS: usize = 128;
/// Every RMSNorm's, fixed in the publisher's `_RMSNorm`, not a config
/// setting.
pub const EPS: f32 = 1e-6;
/// Rotary: four axes of 16 frequencies each, the rotation of halves.
pub const BANDS: usize = HEAD_DIM / 8;
pub const THETA: f64 = 10000.0;
/// The pipeline's longest prompt.
pub const MAX_TEXT: usize = 4096;
/// One latent row a 16 x 16 pixel patch.
pub const PIXELS_PER_ROW: usize = 16;

/// A latent grid (config.zig:25).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub rows: usize,
    pub columns: usize,
}

/// The config's refusals (upstream's error set plus the JSON parse).
#[derive(Debug)]
pub enum Error {
    BadImageSize,
    ImageTooLarge,
    BadConfig,
    NotMossImage,
    UnsupportedGeometry,
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadImageSize => "BadImageSize",
            Error::ImageTooLarge => "ImageTooLarge",
            Error::BadConfig => "BadConfig",
            Error::NotMossImage => "NotMossImage",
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

/// The latent grid of a width x height image: rows `height / 16` by columns
/// `width / 16` (config.zig:25).
///
/// # Errors
/// [`Error::BadImageSize`] for a zero or unaligned side, or
/// [`Error::ImageTooLarge`] past the device's row bound.
pub fn grid(width: usize, height: usize) -> Result<Grid, Error> {
    if width == 0 || height == 0 || width % PIXELS_PER_ROW != 0 || height % PIXELS_PER_ROW != 0 {
        return Err(Error::BadImageSize);
    }
    let rows = height / PIXELS_PER_ROW;
    let columns = width / PIXELS_PER_ROW;
    let count = rows.checked_mul(columns).ok_or(Error::ImageTooLarge)?;
    // Metal row offsets use uint elements in the widest buffer, the MLP's
    // (rows, 2 * ffn), prompt rows included.
    if rows > u32::MAX as usize
        || columns > u32::MAX as usize
        || count > u32::MAX as usize / (2 * FFN) - MAX_TEXT
    {
        return Err(Error::ImageTooLarge);
    }
    Ok(Grid { rows, columns })
}

/// Accepts the transformer config this family runs (MOSSImageTransformer at
/// its released size), else an error (config.zig:37 check).
///
/// # Errors
/// [`Error::BadConfig`] for a malformed document or missing field,
/// [`Error::NotMossImage`] for another class, or
/// [`Error::UnsupportedGeometry`] for another size or rotary base.
pub fn check(text: &[u8]) -> Result<(), Error> {
    let doc: serde_json::Value = serde_json::from_slice(text)?;
    let o = doc.as_object().ok_or(Error::BadConfig)?;
    let name = o.get("_class_name").ok_or(Error::BadConfig)?;
    if name.as_str() != Some("MOSSImageTransformer") {
        return Err(Error::NotMossImage);
    }
    for (key, want) in [
        ("dim", HIDDEN),
        ("ffn_dim", FFN),
        ("num_heads", HEADS),
        ("num_layers", LAYERS),
        ("text_dim", CONTEXT),
        ("freq_dim", TIME_DIM),
        ("latent_channels", CHANNELS),
    ] {
        let v = o.get(key).ok_or(Error::BadConfig)?;
        if v.as_u64() != Some(want as u64) {
            return Err(Error::UnsupportedGeometry);
        }
    }
    let base = o.get("rope_base").ok_or(Error::BadConfig)?;
    let value = base.as_f64().ok_or(Error::BadConfig)?;
    if value != THETA {
        return Err(Error::UnsupportedGeometry);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{"_class_name": "MOSSImageTransformer", "_diffusers_version": "0.38.0", "dim": 3072, "ffn_dim": 8192,
 "freq_dim": 256, "latent_channels": 128, "num_heads": 24, "num_layers": 42, "rope_base": 10000.0,
 "text_dim": 4096}"#;

    /// Upstream's first walk (config.zig:67): the released config passes;
    /// another depth, rotary base or class does not.
    #[test]
    fn the_released_config_passes_and_others_refuse() {
        check(SAMPLE.as_bytes()).unwrap();
        let deeper = SAMPLE.replace("\"num_layers\": 42", "\"num_layers\": 40");
        assert!(matches!(
            check(deeper.as_bytes()),
            Err(Error::UnsupportedGeometry)
        ));
        let rope = SAMPLE.replace("10000.0", "1000000.0");
        assert!(matches!(
            check(rope.as_bytes()),
            Err(Error::UnsupportedGeometry)
        ));
        let missing = SAMPLE.replace("\"rope_base\": 10000.0,", "");
        assert!(matches!(check(missing.as_bytes()), Err(Error::BadConfig)));
        let other = SAMPLE.replace("MOSSImageTransformer", "MOSSVideoTransformer");
        assert!(matches!(check(other.as_bytes()), Err(Error::NotMossImage)));
        assert_eq!(grid(1024, 1024).unwrap().rows, 64);
        assert_eq!(grid(1344, 768).unwrap().columns, 84);
        assert!(matches!(grid(1000, 768), Err(Error::BadImageSize)));
    }

    /// Upstream's second walk (config.zig:90): aligned huge dimensions are
    /// refused without overflowing their latent grid.
    #[test]
    fn huge_aligned_dimensions_refuse() {
        let huge = usize::MAX - (PIXELS_PER_ROW - 1);
        assert!(matches!(grid(huge, huge), Err(Error::ImageTooLarge)));
        assert!(matches!(
            grid(huge, PIXELS_PER_ROW),
            Err(Error::ImageTooLarge)
        ));
    }
}
