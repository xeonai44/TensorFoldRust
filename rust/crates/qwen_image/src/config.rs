//! Qwen-Image-2.1's transformer geometry, and the check that a checkpoint's
//! transformer/config.json is that geometry.
//!
//! Port of `zig/src/families/qwen_image/config.zig` (110 lines).

use serde_json::{Map, Value};

pub const HEADS: usize = 32;
pub const HEAD_DIM: usize = 128;
pub const HIDDEN: usize = HEADS * HEAD_DIM;
pub const MLP_WIDTH: usize = 3 * HIDDEN;
pub const CHANNELS: usize = 64;
pub const LAYERS: usize = 32;
pub const CONTEXT: usize = 4096;
pub const TIME_DIM: usize = 256;
pub const EPS: f32 = 1e-6;
/// The rotary's three axes (frame, height, width) by channel count, and its
/// base.
pub const AXES: [usize; 3] = [16, 56, 56];
pub const THETA: f64 = 10000.0;
/// One latent row a 16 x 16 pixel patch: the image decoder's 8x reduction and
/// the 2 x 2 pack.
pub const PIXELS_PER_ROW: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadConfig,
    NotQwenImage21,
    UnsupportedGeometry,
    UnsupportedEpsilon,
    BadImageSize,
    ImageTooLarge,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadConfig => "BadConfig",
            Error::NotQwenImage21 => "NotQwenImage21",
            Error::UnsupportedGeometry => "UnsupportedGeometry",
            Error::UnsupportedEpsilon => "UnsupportedEpsilon",
            Error::BadImageSize => "BadImageSize",
            Error::ImageTooLarge => "ImageTooLarge",
        })
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// The latent grid of a width x height image: rows (height / 16) by columns
/// (width / 16).
///
/// Upstream: `config.zig:18  pub fn grid`.
///
/// # Errors
/// [`Error::BadImageSize`] or [`Error::ImageTooLarge`].
pub fn grid(width: usize, height: usize) -> Result<Grid> {
    if width == 0
        || height == 0
        || width % PIXELS_PER_ROW != 0
        || height % PIXELS_PER_ROW != 0
    {
        return Err(Error::BadImageSize);
    }
    let rows = height / PIXELS_PER_ROW;
    let columns = width / PIXELS_PER_ROW;
    let count = rows.checked_mul(columns).ok_or(Error::ImageTooLarge)?;
    // Metal row offsets use uint elements in the widest MLP buffer.
    if rows > u32::MAX as usize
        || columns > u32::MAX as usize
        || count > (u32::MAX as usize) / MLP_WIDTH
    {
        return Err(Error::ImageTooLarge);
    }
    Ok(Grid { rows, columns })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub rows: usize,
    pub columns: usize,
}

fn object(v: &Value) -> Result<&Map<String, Value>> {
    v.as_object().ok_or(Error::BadConfig)
}

/// Accepts the transformer config this family runs
/// (QwenImage21Transformer2DModel at its released size), else an error.
///
/// Upstream: `config.zig:35  pub fn check`.
///
/// # Errors
/// The class, geometry, causal or epsilon refusal.
pub fn check(text: &[u8]) -> Result<()> {
    let doc: Value = serde_json::from_slice(text).map_err(|_| Error::BadConfig)?;
    let o = object(&doc)?;
    let name = o.get("_class_name").ok_or(Error::BadConfig)?;
    match name {
        Value::String(s) if s == "QwenImage21Transformer2DModel" => {}
        _ => return Err(Error::NotQwenImage21),
    }
    let want = [
        ("num_layers", LAYERS as i64),
        ("num_attention_heads", HEADS as i64),
        ("attention_head_dim", HEAD_DIM as i64),
        ("in_channels", CHANNELS as i64),
        ("out_channels", CHANNELS as i64),
        ("context_in_dim", CONTEXT as i64),
        ("mlp_ratio", 3),
        ("patch_size", 1),
    ];
    for (key, value) in want {
        let v = o.get(key).ok_or(Error::BadConfig)?;
        match v {
            Value::Number(n) if n.as_i64() == Some(value) => {}
            _ => return Err(Error::UnsupportedGeometry),
        }
    }
    let causal = o.get("causal_condition").ok_or(Error::BadConfig)?;
    match causal {
        Value::Bool(true) => {}
        _ => return Err(Error::UnsupportedGeometry),
    }
    let epsilon = o.get("eps").ok_or(Error::BadConfig)?;
    let value: f64 = match epsilon {
        Value::Number(n) => n.as_f64().ok_or(Error::BadConfig)?,
        _ => return Err(Error::BadConfig),
    };
    if value != 1e-6 {
        return Err(Error::UnsupportedEpsilon);
    }
    let rope = o.get("axes_dims_rope").ok_or(Error::BadConfig)?;
    let items = match rope {
        Value::Array(items) if items.len() == 3 => items,
        _ => return Err(Error::BadConfig),
    };
    for (v, a) in items.iter().zip(AXES) {
        match v {
            Value::Number(n) if n.as_i64() == Some(a as i64) => {}
            _ => return Err(Error::UnsupportedGeometry),
        }
    }
    Ok(())
}

#[cfg(test)]
const SAMPLE: &str = concat!(
    "{\"_class_name\": \"QwenImage21Transformer2DModel\", \"attention_head_dim\": 128, \"axes_dims_rope\": [16, 56, 56],\n",
    " \"causal_condition\": true, \"context_in_dim\": 4096, \"eps\": 1e-06, \"in_channels\": 64, \"mlp_ratio\": 3,\n",
    " \"num_attention_heads\": 32, \"num_layers\": 32, \"out_channels\": 64, \"patch_size\": 1}\n"
);

#[cfg(test)]
mod tests {
    use super::*;

    fn replaced(from: &str, to: &str) -> String {
        assert!(SAMPLE.contains(from));
        SAMPLE.replace(from, to)
    }

    /// Mirrors config.zig:67: the released transformer config passes; another
    /// depth, rotary or class does not.
    #[test]
    fn the_released_transformer_config_passes() {
        check(SAMPLE.as_bytes()).unwrap();
        let deeper = replaced("\"num_layers\": 32", "\"num_layers\": 40");
        assert_eq!(Err(Error::UnsupportedGeometry), check(deeper.as_bytes()));
        let rope = replaced("[16, 56, 56]", "[16, 48, 64]");
        assert_eq!(Err(Error::UnsupportedGeometry), check(rope.as_bytes()));
        let other = replaced("QwenImage21", "QwenImage");
        assert_eq!(Err(Error::NotQwenImage21), check(other.as_bytes()));
        let g = grid(1344, 768).unwrap();
        assert_eq!(48, g.rows);
        assert_eq!(84, g.columns);
        assert_eq!(Err(Error::BadImageSize), grid(1000, 768));
    }

    /// Mirrors config.zig:87: aligned huge image dimensions are refused without
    /// overflowing their latent grid.
    #[test]
    fn aligned_huge_image_dimensions_are_refused_without_overflowing_their_latent_grid() {
        let huge = usize::MAX - (PIXELS_PER_ROW - 1);
        assert_eq!(Err(Error::ImageTooLarge), grid(huge, huge));
        assert_eq!(
            Err(Error::ImageTooLarge),
            grid(huge, PIXELS_PER_ROW)
        );
    }

    /// Mirrors config.zig:93: the fixed kernel epsilon must agree with the
    /// checkpoint.
    #[test]
    fn the_fixed_kernel_epsilon_must_agree_with_the_checkpoint() {
        for value in ["0", "-1", "1e-5"] {
            let text = replaced("\"eps\": 1e-06", &format!("\"eps\": {value}"));
            assert_ne!(text, SAMPLE);
            assert_eq!(Err(Error::UnsupportedEpsilon), check(text.as_bytes()));
        }
        let wrong_type = replaced("\"eps\": 1e-06", "\"eps\": null");
        assert_eq!(Err(Error::BadConfig), check(wrong_type.as_bytes()));
        let missing = replaced("\"eps\": 1e-06, ", "");
        assert_eq!(Err(Error::BadConfig), check(missing.as_bytes()));
        check(SAMPLE.as_bytes()).unwrap();
    }
}
