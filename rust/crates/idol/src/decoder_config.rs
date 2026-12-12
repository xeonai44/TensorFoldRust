//! Idol's two decoders' geometry, and their config.json check: the octree
//! decoder and the Gaussian decoder.
//!
//! Port of `zig/src/families/idol/decoder_config.zig` (147 lines).

use serde_json::{Map, Value};

pub const HIDDEN: u32 = 1024;
pub const HEADS: u32 = 16;
pub const FFN: u32 = 4 * HIDDEN;
pub const OCTREE_BLOCKS: i64 = 4;
pub const GS_BLOCKS: i64 = 16;
/// The latent both decoders attend to: the denoiser's final sample [8192, 16].
pub const CONTEXT_ROWS: usize = 8192;
pub const CONTEXT_CHANNELS: i64 = 16;
/// An octree cell's children: the decoder's 8 logits a parent.
pub const CHILDREN: usize = 8;
pub const MAX_LEVEL: i64 = 8;
pub const PER_ANCHOR: usize = 32;
/// The Gaussian decoder's outputs an anchor: offset 3, colour 3, scale 3,
/// rotation 4, opacity 1, offset scale 1.
pub const RAW_WIDTH: usize = PER_ANCHOR * 15;
/// PcdAbsolutePositionEmbedderv2's frequencies an axis: channels // 3 // 2.
pub const PE_FREQS: u32 = HIDDEN / 3 / 2;
/// SinusoidalEmbedder's frequency vector (the level embedding).
pub const LEVEL_FREQS: usize = 256;
pub const LEVEL_PERIOD: f32 = 1024.0;
pub const BLOCK_EPS: f32 = 1e-6;
pub const OUT_EPS: f32 = 1e-5;
/// IdolPipeline.decode's Gaussian counts: 32,768 to 1,048,576, a multiple of
/// 32.
pub const MIN_GAUSSIANS: usize = 32768;
pub const MAX_GAUSSIANS: usize = 1 << 20;
pub const MAX_ANCHORS: usize = MAX_GAUSSIANS / PER_ANCHOR;

/// representation_config: the activations' learning-rate multipliers, offsets
/// and biases, as python's doubles.
///
/// Upstream: `decoder_config.zig:31  pub const Representation`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Representation {
    pub lr_xyz: f64,
    pub lr_features_dc: f64,
    pub lr_scaling: f64,
    pub lr_rotation: f64,
    pub lr_opacity: f64,
    pub perturbe_size: f64,
    pub filter: f64,
    pub scaling_bias: f64,
    pub opacity_bias: f64,
}

/// The released representation_config, for tests.
pub const RELEASED: Representation = Representation {
    lr_xyz: 1.0,
    lr_features_dc: 1.0,
    lr_scaling: 1.0,
    lr_rotation: 0.1,
    lr_opacity: 1.0,
    perturbe_size: 1.5,
    filter: 0.0009,
    scaling_bias: 0.004,
    opacity_bias: 0.1,
};

/// The config reader's refusals.
#[derive(Debug)]
pub enum Error {
    BadConfig,
    NotIdol,
    UnsupportedGeometry,
    GaussianCount,
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadConfig => "BadConfig",
            Error::NotIdol => "NotIdol",
            Error::UnsupportedGeometry => "UnsupportedGeometry",
            Error::GaussianCount => "GaussianCount",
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

fn number(v: &Value) -> Result<f64, Error> {
    v.as_f64().ok_or(Error::BadConfig)
}

fn field<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Value, Error> {
    o.get(key).ok_or(Error::BadConfig)
}

fn object(v: &Value) -> Result<&Map<String, Value>, Error> {
    v.as_object().ok_or(Error::BadConfig)
}

fn args<'a>(
    root: &'a Map<String, Value>,
    key: &str,
    class: &str,
) -> Result<&'a Map<String, Value>, Error> {
    let d = object(field(root, key)?)?;
    match field(d, "name")? {
        Value::String(name) if name == class => {}
        _ => return Err(Error::NotIdol),
    }
    object(field(d, "args")?)
}

fn expect(o: &Map<String, Value>, want: &[(&str, i64)]) -> Result<(), Error> {
    for (key, value) in want {
        match field(o, key)? {
            Value::Number(n) if n.as_i64() == Some(*value) => {}
            _ => return Err(Error::UnsupportedGeometry),
        }
    }
    Ok(())
}

/// The snapshot config's decoders checked against the released geometry;
/// returns their representation_config.
///
/// Upstream: `decoder_config.zig:80  pub fn check`.
///
/// # Errors
/// [`Error::BadConfig`] for a malformed document, [`Error::NotIdol`] for
/// another decoder class, and [`Error::UnsupportedGeometry`] for another
/// geometry.
pub fn check(text: &[u8]) -> Result<Representation, Error> {
    let doc: Value = serde_json::from_slice(text)?;
    let root = object(&doc)?;
    let oct = args(root, "decoder", "OctreeProbabilityFixedlenDecoder")?;
    expect(
        oct,
        &[
            ("model_channels", i64::from(HIDDEN)),
            ("cond_channels", CONTEXT_CHANNELS),
            ("num_blocks", OCTREE_BLOCKS),
            ("num_heads", i64::from(HEADS)),
            ("mlp_ratio", 4),
        ],
    )?;
    let gs = args(root, "decoder_gs", "GaussianFixedlenDecoder")?;
    expect(
        gs,
        &[
            ("in_channels", 3),
            ("model_channels", i64::from(HIDDEN)),
            ("cond_channels", CONTEXT_CHANNELS),
            ("num_blocks", GS_BLOCKS),
            ("num_heads", i64::from(HEADS)),
            ("mlp_ratio", 4),
        ],
    )?;
    expect(root, &[("max_voxel_level", MAX_LEVEL)])?;
    let rc = object(field(gs, "representation_config")?)?;
    expect(rc, &[("num_gaussians", PER_ANCHOR as i64)])?;
    let lr = object(field(rc, "lr")?)?;
    let f = |o: &Map<String, Value>, k: &str| -> Result<f64, Error> { number(field(o, k)?) };
    Ok(Representation {
        lr_xyz: f(lr, "_xyz")?,
        lr_features_dc: f(lr, "_features_dc")?,
        lr_scaling: f(lr, "_scaling")?,
        lr_rotation: f(lr, "_rotation")?,
        lr_opacity: f(lr, "_opacity")?,
        perturbe_size: f(rc, "perturbe_size")?,
        filter: f(rc, "3d_filter_kernel_size")?,
        scaling_bias: f(rc, "scaling_bias")?,
        opacity_bias: f(rc, "opacity_bias")?,
    })
}

/// Anchors for `gaussians` as IdolPipeline.decode counts them: gaussians // 32,
/// within the card's range.
///
/// Upstream: `decoder_config.zig:111  pub fn anchors`.
///
/// # Errors
/// [`Error::GaussianCount`] outside 32,768..=1,048,576.
pub fn anchors(gaussians: usize) -> Result<usize, Error> {
    if !(MIN_GAUSSIANS..=MAX_GAUSSIANS).contains(&gaussians) {
        return Err(Error::GaussianCount);
    }
    Ok(gaussians / PER_ANCHOR)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{"decoder": {"name": "OctreeProbabilityFixedlenDecoder", "args": {"model_channels": 1024, "cond_channels": 16,
 "num_blocks": 4, "num_heads": 16, "mlp_ratio": 4}}, "decoder_gs": {"name": "GaussianFixedlenDecoder", "args":
 {"in_channels": 3, "model_channels": 1024, "cond_channels": 16, "num_blocks": 16, "num_heads": 16, "mlp_ratio": 4,
 "representation_config": {"num_gaussians": 32, "lr": {"_xyz": 1.0, "_features_dc": 1.0, "_opacity": 1.0,
 "_scaling": 1.0, "_rotation": 0.1}, "perturbe_size": 1.5, "3d_filter_kernel_size": 0.0009,
 "scaling_bias": 0.004, "opacity_bias": 0.1}}}, "image_size": 1024, "max_voxel_level": 8}"#;

    /// Mirrors decoder_config.zig:125: the released decoders pass with their
    /// representation_config; another depth or class does not.
    #[test]
    fn the_released_decoders_pass_and_others_do_not() {
        assert_eq!(check(SAMPLE.as_bytes()).expect("the release"), RELEASED);
        let deeper = SAMPLE.replace("\"num_blocks\": 16", "\"num_blocks\": 12");
        assert!(matches!(
            check(deeper.as_bytes()),
            Err(Error::UnsupportedGeometry)
        ));
        let level = SAMPLE.replace("\"max_voxel_level\": 8", "\"max_voxel_level\": 9");
        assert!(matches!(
            check(level.as_bytes()),
            Err(Error::UnsupportedGeometry)
        ));
        let other = SAMPLE.replace("GaussianFixedlenDecoder", "GaussianDecoder");
        assert!(matches!(check(other.as_bytes()), Err(Error::NotIdol)));
        let missing = SAMPLE.replace("\"opacity_bias\"", "\"opacity\"");
        assert!(matches!(check(missing.as_bytes()), Err(Error::BadConfig)));
    }

    /// Mirrors decoder_config.zig:142: anchors within the card's range,
    /// rounded down to whole anchors.
    #[test]
    fn anchors_are_within_the_cards_range() {
        assert_eq!(anchors(262144).expect("in range"), 8192);
        assert_eq!(anchors(32768 + 31).expect("in range"), 1024);
        assert!(matches!(anchors(1000), Err(Error::GaussianCount)));
        assert!(matches!(anchors((1 << 20) + 32), Err(Error::GaussianCount)));
    }
}
