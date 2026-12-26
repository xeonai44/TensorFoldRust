//! MOSS-Image's image decoder host contract: the released FLUX.2 VAE
//! geometry check, Winograd kernel transform and GroupNorm chunk rule.
//!
//! Port of the host-testable slice of `zig/src/families/moss_image/decoder.zig`
//! (553 lines). The Metal pipelines, checkpoint packing and scratch plan stay
//! device-bound gaps.

/// The decoder's widths from its last stage to its first
/// (`decoder_block_out_channels` reversed), and the rest (decoder.zig:12).
pub const WIDTHS: [usize; 4] = [384, 384, 192, 96];
pub const LATENT_CHANNELS: usize = 32;
pub const GROUPS: usize = 32;
pub const RESNETS: usize = 3;
pub const EPS: f32 = 1e-6;
pub const BATCH_NORM_EPS: f32 = 1e-4;
/// Pixels a GroupNorm statistics part sums (decoder.zig:18).
pub const CHUNK: usize = 256;

/// The decoder's refusals (upstream's error set plus the JSON parse).
#[derive(Debug)]
pub enum Error {
    BadConfig,
    NotFlux2Vae,
    UnsupportedGeometry,
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadConfig => "BadConfig",
            Error::NotFlux2Vae => "NotFlux2Vae",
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

/// Accepts `vae/config.json` at FLUX.2's released decoder geometry, else an
/// error (decoder.zig:21 `check`).
///
/// # Errors
/// [`Error::BadConfig`] for a malformed document or missing field,
/// [`Error::NotFlux2Vae`] for another class, or
/// [`Error::UnsupportedGeometry`] for another size, flag, activation or
/// batch-norm epsilon.
pub fn check(text: &[u8]) -> Result<(), Error> {
    let doc: serde_json::Value = serde_json::from_slice(text)?;
    let o = doc.as_object().ok_or(Error::BadConfig)?;
    let name = o.get("_class_name").ok_or(Error::BadConfig)?;
    if name.as_str() != Some("AutoencoderKLFlux2") {
        return Err(Error::NotFlux2Vae);
    }
    for (key, want) in [
        ("latent_channels", LATENT_CHANNELS),
        ("layers_per_block", RESNETS - 1),
        ("norm_num_groups", GROUPS),
        ("out_channels", 3),
    ] {
        let v = o.get(key).ok_or(Error::BadConfig)?;
        if v.as_u64() != Some(want as u64) {
            return Err(Error::UnsupportedGeometry);
        }
    }
    for (key, want) in [
        ("decoder_block_out_channels", [96i64, 192, 384, 384]),
        ("patch_size", [2, 2, 0, 0]),
    ] {
        let len = if key == "patch_size" { 2 } else { 4 };
        let v = o.get(key).ok_or(Error::BadConfig)?;
        let items = v.as_array().ok_or(Error::UnsupportedGeometry)?;
        if items.len() != len {
            return Err(Error::UnsupportedGeometry);
        }
        for (item, &n) in items.iter().zip(&want[..len]) {
            if item.as_i64() != Some(n) {
                return Err(Error::UnsupportedGeometry);
            }
        }
    }
    for flag in ["mid_block_add_attention", "use_post_quant_conv"] {
        let v = o.get(flag).ok_or(Error::BadConfig)?;
        if v.as_bool() != Some(true) {
            return Err(Error::UnsupportedGeometry);
        }
    }
    let act = o.get("act_fn").ok_or(Error::BadConfig)?;
    if act.as_str() != Some("silu") {
        return Err(Error::UnsupportedGeometry);
    }
    let bn = o.get("batch_norm_eps").ok_or(Error::BadConfig)?;
    let bn_eps = match bn {
        serde_json::Value::Number(n) => n.as_f64().ok_or(Error::BadConfig)?,
        _ => return Err(Error::BadConfig),
    };
    if bn_eps as f32 != BATCH_NORM_EPS {
        return Err(Error::UnsupportedGeometry);
    }
    Ok(())
}

/// True when `md_wino`'s 64 channels a threadgroup compute no padding past
/// `cout`'s last 32 (decoder.zig:357 `wide`).
pub fn wide(cout: usize) -> bool {
    cout % 64 == 0 || cout % 64 > 32
}

/// The Winograd F(2x2, 3x3) form of one 3x3 kernel `g`: G g G^T in float64,
/// each of its 16 values rounded once (decoder.zig:369 `transform`).
pub fn transform(g: &[f32; 9]) -> [f32; 16] {
    const G: [[f64; 3]; 4] = [
        [1.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.0, 0.0, 1.0],
    ];
    let mut out = [0f32; 16];
    for i in 0..4 {
        for j in 0..4 {
            let mut v: f64 = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    v += G[i][a] * f64::from(g[a * 3 + b]) * G[j][b];
                }
            }
            out[i * 4 + j] = v as f32;
        }
    }
    out
}

/// GroupNorm's parts over `n` pixels: one sum a chunk of `CHUNK` pixels and
/// a group (decoder.zig:394 `chunks`).
pub fn chunks(n: usize) -> usize {
    n.div_ceil(CHUNK)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `decoder.zig:467`: only FLUX.2's released decoder geometry
    /// passes.
    #[test]
    fn only_flux2s_released_decoder_geometry_passes() {
        let sample = r#"{"_class_name": "AutoencoderKLFlux2", "act_fn": "silu", "batch_norm_eps": 0.0001, "decoder_block_out_channels": [96, 192, 384, 384],
 "latent_channels": 32, "layers_per_block": 2, "mid_block_add_attention": true, "norm_num_groups": 32, "out_channels": 3,
 "patch_size": [2, 2], "use_post_quant_conv": true}"#;
        check(sample.as_bytes()).unwrap();
        let narrow = sample.replace("[96, 192, 384, 384]", "[128, 256, 512, 512]");
        assert!(matches!(
            check(narrow.as_bytes()),
            Err(Error::UnsupportedGeometry)
        ));
        let no_attn = sample.replace(
            "\"mid_block_add_attention\": true",
            "\"mid_block_add_attention\": false",
        );
        assert!(matches!(
            check(no_attn.as_bytes()),
            Err(Error::UnsupportedGeometry)
        ));
        let other = sample.replace("AutoencoderKLFlux2", "AutoencoderKL");
        assert!(matches!(
            check(other.as_bytes()),
            Err(Error::NotFlux2Vae)
        ));
    }

    /// Port-added host check of the decoder's pure helpers (the upstream
    /// test does not exercise them directly).
    #[test]
    fn decoder_host_helpers_cover_winograd_chunks_and_widths() {
        let mut g = [0f32; 9];
        g[4] = 1.0;
        let m = transform(&g);
        assert_eq!(m[5], 0.25);
        assert_eq!(m[6], -0.25);
        assert_eq!(m[9], -0.25);
        assert_eq!(m[10], 0.25);
        assert_eq!(m[0], 0.0);
        assert_eq!(m[15], 0.0);
        assert_eq!(chunks(0), 0);
        assert_eq!(chunks(1), 1);
        assert_eq!(chunks(256), 1);
        assert_eq!(chunks(257), 2);
        assert!(wide(64) && wide(33) && !wide(32) && !wide(96));
    }
}
