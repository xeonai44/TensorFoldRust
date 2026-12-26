//! Idol's image encoder weights: FLUX.2's VAE encoder, quant_conv and batch
//! norm statistics, as the SDK holds them.
//!
//! Port of `zig/src/families/idol/vae_weights.zig` (308 lines). Gap: the Metal
//! checkpoint packing (`Weights`, `load`, `layout`, `Packer`) is not ported;
//! its pure geometry, config check, bf16 cast and Winograd transform are.

use serde_json::Value;

/// The encoder's widths by stage.
///
/// Upstream: `vae_weights.zig:9  pub const widths`.
pub const WIDTHS: [usize; 4] = [128, 256, 512, 512];
/// Upstream: `vae_weights.zig:10  pub const latent_channels`.
pub const LATENT_CHANNELS: usize = 32;
/// Upstream: `vae_weights.zig:11  pub const resnets`.
pub const RESNETS: usize = 2;
/// Upstream: `vae_weights.zig:12  pub const batch_norm_eps`.
pub const BATCH_NORM_EPS: f32 = 1e-4;
/// GroupNorm's groups (`vae_kernels.zig:11  pub const groups`).
pub const GROUPS: usize = 32;

/// The config reader's refusals.
///
/// Upstream's error set plus serde's parse error.
#[derive(Debug)]
pub enum Error {
    BadConfig,
    NotFlux2Vae,
    UnsupportedGeometry,
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadConfig => f.write_str("BadConfig"),
            Error::NotFlux2Vae => f.write_str("NotFlux2Vae"),
            Error::UnsupportedGeometry => f.write_str("UnsupportedGeometry"),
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

/// Accepts vae/config.json at FLUX.2's released encoder geometry, else an
/// error.
///
/// Upstream: `vae_weights.zig:15  pub fn check`.
///
/// # Errors
/// [`Error::BadConfig`] for a malformed document or missing field,
/// [`Error::NotFlux2Vae`] for another encoder class, and
/// [`Error::UnsupportedGeometry`] for another geometry.
pub fn check(text: &[u8]) -> Result<(), Error> {
    let doc: Value = serde_json::from_slice(text)?;
    let Value::Object(o) = &doc else {
        return Err(Error::BadConfig);
    };
    let Some(name) = o.get("_class_name") else {
        return Err(Error::BadConfig);
    };
    match name {
        Value::String(s) if s == "AutoencoderKLFlux2" => {}
        _ => return Err(Error::NotFlux2Vae),
    }
    for (key, want) in [
        ("in_channels", 3i64),
        ("latent_channels", LATENT_CHANNELS as i64),
        ("layers_per_block", RESNETS as i64),
        ("norm_num_groups", GROUPS as i64),
    ] {
        let Some(v) = o.get(key) else {
            return Err(Error::BadConfig);
        };
        match v {
            Value::Number(n) if n.as_i64() == Some(want) => {}
            _ => return Err(Error::UnsupportedGeometry),
        }
    }
    let lists: [(&str, &[i64]); 2] = [
        ("block_out_channels", &[128, 256, 512, 512]),
        ("patch_size", &[2, 2]),
    ];
    for (key, want) in lists {
        let Some(v) = o.get(key) else {
            return Err(Error::BadConfig);
        };
        let Value::Array(items) = v else {
            return Err(Error::UnsupportedGeometry);
        };
        if items.len() != want.len() {
            return Err(Error::UnsupportedGeometry);
        }
        for (item, &n) in items.iter().zip(want) {
            match item {
                Value::Number(num) if num.as_i64() == Some(n) => {}
                _ => return Err(Error::UnsupportedGeometry),
            }
        }
    }
    for flag in ["mid_block_add_attention", "use_quant_conv"] {
        let Some(v) = o.get(flag) else {
            return Err(Error::BadConfig);
        };
        match v {
            Value::Bool(true) => {}
            _ => return Err(Error::UnsupportedGeometry),
        }
    }
    let Some(blocks) = o.get("down_block_types") else {
        return Err(Error::BadConfig);
    };
    let Value::Array(items) = blocks else {
        return Err(Error::UnsupportedGeometry);
    };
    if items.len() != WIDTHS.len() {
        return Err(Error::UnsupportedGeometry);
    }
    for b in items {
        match b {
            Value::String(s) if s == "DownEncoderBlock2D" => {}
            _ => return Err(Error::UnsupportedGeometry),
        }
    }
    let Some(act) = o.get("act_fn") else {
        return Err(Error::BadConfig);
    };
    match act {
        Value::String(s) if s == "silu" => {}
        _ => return Err(Error::UnsupportedGeometry),
    }
    let Some(bn) = o.get("batch_norm_eps") else {
        return Err(Error::BadConfig);
    };
    let bn_eps: f64 = match bn {
        Value::Number(n) => match n.as_f64() {
            Some(f) => f,
            None => return Err(Error::BadConfig),
        },
        _ => return Err(Error::BadConfig),
    };
    if bn_eps as f32 != BATCH_NORM_EPS {
        return Err(Error::UnsupportedGeometry);
    }
    Ok(())
}

/// A convolution's kind.
///
/// Upstream: `vae_weights.zig:56  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    One,
    Wino,
    Strided,
    Input,
}

/// The bf16 value an fp32 weight rounds to (to nearest, ties to even), as
/// torch's cast to bf16 makes it.
///
/// Upstream: `vae_weights.zig:82  pub fn bf16`.
#[must_use]
pub fn bf16(v: f32) -> f32 {
    if v.is_nan() {
        return v;
    }
    let bits = v.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    f32::from_bits(rounded & 0xffff_0000)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{"_class_name": "AutoencoderKLFlux2", "act_fn": "silu", "batch_norm_eps": 0.0001, "block_out_channels": [128, 256, 512, 512],
 "down_block_types": ["DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D"], "in_channels": 3,
 "latent_channels": 32, "layers_per_block": 2, "mid_block_add_attention": true, "norm_num_groups": 32,
 "patch_size": [2, 2], "use_quant_conv": true}"#;

    /// Mirrors vae_weights.zig:283: only FLUX.2's released encoder geometry
    /// passes.
    #[test]
    fn only_flux2s_released_encoder_geometry_passes() {
        check(SAMPLE.as_bytes()).expect("the released VAE config");
        let narrow = SAMPLE.replace("[128, 256, 512, 512]", "[96, 192, 384, 384]");
        assert!(matches!(
            check(narrow.as_bytes()),
            Err(Error::UnsupportedGeometry)
        ));
        let no_quant = SAMPLE.replace("\"use_quant_conv\": true", "\"use_quant_conv\": false");
        assert!(matches!(
            check(no_quant.as_bytes()),
            Err(Error::UnsupportedGeometry)
        ));
        let other = SAMPLE.replace("AutoencoderKLFlux2", "AutoencoderKL");
        assert!(matches!(
            check(other.as_bytes()),
            Err(Error::NotFlux2Vae)
        ));
        assert!(matches!(
            check(br#"{"_class_name": "AutoencoderKLFlux2"}"#),
            Err(Error::BadConfig)
        ));
        assert!(matches!(check(b"[]"), Err(Error::BadConfig)));
    }

    /// Mirrors vae_weights.zig:303: an f32 weight rounds to bf16 as torch's
    /// cast does: to nearest, ties to even.
    #[test]
    fn an_f32_weight_rounds_to_bf16_as_torchs_cast_does_to_nearest_ties_to_even() {
        let p6: f32 = 1.0 / 64.0;
        let p7: f32 = 1.0 / 128.0;
        let p8: f32 = 1.0 / 256.0;
        let p9: f32 = 1.0 / 512.0;
        let p20: f32 = 1.0 / 1_048_576.0;
        assert_eq!(1.0, bf16(1.0 + p9));
        assert_eq!(1.0 + p7, bf16(1.0 + p7 + p9));
        assert_eq!(1.0 + p6, bf16(1.0 + p7 + p8));
        assert_eq!(1.0 + p7, bf16(1.0 + p7 + p8 - p20));
    }
}
