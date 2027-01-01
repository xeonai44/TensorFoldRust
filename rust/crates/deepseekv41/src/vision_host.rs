//! Host metadata of DeepSeek V4.1's Metal vision tower: the release's
//! `vision_config` parser/check and the 2D RoPE table.
//!
//! Host subset of `zig/src/families/deepseek_v41/metal/vision.zig` (`Config`
//! at `:8`, `headDim` `:26`, `patchValues` `:31`, `alignIn` `:36`, `maxPatches`
//! `:41`, `parse` `:45`, `check` `:78`, `ropeTable` `:202`, and the two inline
//! walks at `:212` and `:221`). The Metal pipelines/kernels/encoders stay
//! device-bound and unported; [`Config::prep_config`] bridges the full config
//! to the small host subset [`crate::vision::Config`] read by
//! [`crate::vision_prep`] and [`crate::vision_prepare`].
//!
//! Labelled adaptations: the allocator parameter of `Config.parse` is dropped
//! (owned `Config`), `std.json` is `serde_json`, and numeric fields convert
//! with Rust's saturating `as u32` where Zig's `@intFromFloat` would trap on
//! out-of-range or NaN values (the upstream walks only use in-range
//! integers).

use serde_json::{Map, Value};

/// Why the vision tower config was refused.
///
/// Upstream: `vision.zig:45`/`:78`'s named errors plus the JSON parse error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Json,
    BadConfig,
    ZeroHeads,
    UnsupportedVision,
    LowDownsampleRatio,
    ZeroMaxWhRatio,
}

impl Error {
    /// The upstream error's name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::Json => "Json",
            Error::BadConfig => "BadConfig",
            Error::ZeroHeads => "ZeroHeads",
            Error::UnsupportedVision => "UnsupportedVision",
            Error::LowDownsampleRatio => "LowDownsampleRatio",
            Error::ZeroMaxWhRatio => "ZeroMaxWhRatio",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The release's `vision_config` (and the text hidden width the aligner maps
/// to); defaults are the shipped values.
///
/// Upstream: `vision.zig:10  pub const Config`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub layers: u32,
    pub dim: u32,
    pub heads: u32,
    pub inter: u32,
    pub patch: u32,
    pub theta: f64,
    pub ratio: u32,
    pub max_tokens: u32,
    pub min_pixels: u32,
    pub max_wh_ratio: Option<u32>,
    pub out_dim: u32,
    pub image_token_id: u32,
    pub eps: f32,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            layers: 32,
            dim: 1024,
            heads: 16,
            inter: 2816,
            patch: 14,
            theta: 10_000.0,
            ratio: 3,
            max_tokens: 1024,
            min_pixels: 295_936,
            max_wh_ratio: None,
            out_dim: 5120,
            image_token_id: 129_264,
            eps: 1e-6,
        }
    }
}

fn number(o: &Map<String, Value>, key: &str) -> Option<f64> {
    match o.get(key)? {
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

impl Config {
    /// Upstream: `vision.zig:25  pub fn headDim`.
    ///
    /// # Panics
    /// When `heads` is zero (upstream's division trap; [`Config::parse`] and
    /// [`Config::check`] refuse it by name first).
    #[must_use]
    pub fn head_dim(&self) -> u32 {
        self.dim / self.heads
    }

    /// Values in a flattened patch: three channels of patch x patch.
    ///
    /// Upstream: `vision.zig:30  pub fn patchValues`.
    #[must_use]
    pub fn patch_values(&self) -> u32 {
        3 * self.patch * self.patch
    }

    /// Values in an aligner input row: ratio x ratio patches of the tower's
    /// width.
    ///
    /// Upstream: `vision.zig:35  pub fn alignIn`.
    #[must_use]
    pub fn align_in(&self) -> u32 {
        self.dim * self.ratio * self.ratio
    }

    /// The most patches an image can have: every token of the budget a ratio
    /// x ratio block.
    ///
    /// Upstream: `vision.zig:40  pub fn maxPatches`.
    #[must_use]
    pub fn max_patches(&self) -> u32 {
        self.max_tokens * self.ratio * self.ratio
    }

    /// The `vision_config` and `image_token_id` of a config.json (`Ok(None)`:
    /// no tower); `out_dim` is the text hidden width.
    ///
    /// Upstream: `vision.zig:45  pub fn parse`.
    ///
    /// # Errors
    /// [`Error::Json`] for invalid JSON, [`Error::BadConfig`] for a non-object
    /// root or `vision_config`, or the refusals of [`Config::check`].
    pub fn parse(text: &str, out_dim: u32) -> Result<Option<Config>, Error> {
        let root: Value = serde_json::from_str(text).map_err(|_| Error::Json)?;
        let Value::Object(root) = root else {
            return Err(Error::BadConfig);
        };
        let Some(v) = root.get("vision_config") else {
            return Ok(None);
        };
        let Value::Object(v) = v else {
            return Err(Error::BadConfig);
        };
        let mut c = Config {
            out_dim,
            ..Config::default()
        };
        if let Some(x) = number(v, "num_hidden_layers") {
            c.layers = x as u32;
        }
        if let Some(x) = number(v, "hidden_size") {
            c.dim = x as u32;
        }
        if let Some(x) = number(v, "num_attention_heads") {
            c.heads = x as u32;
        }
        if let Some(x) = number(v, "intermediate_size") {
            c.inter = x as u32;
        }
        if let Some(x) = number(v, "patch_size") {
            c.patch = x as u32;
        }
        if let Some(x) = number(v, "rope_theta") {
            c.theta = x;
        }
        if let Some(x) = number(v, "downsample_ratio") {
            c.ratio = x as u32;
        }
        if let Some(x) = number(v, "max_image_tokens") {
            c.max_tokens = x as u32;
        }
        if let Some(x) = number(v, "min_pixels") {
            c.min_pixels = x as u32;
        }
        if let Some(x) = number(v, "max_wh_ratio") {
            c.max_wh_ratio = Some(x as u32);
        }
        if let Some(x) = number(&root, "image_token_id") {
            c.image_token_id = x as u32;
        }
        c.check()?;
        Ok(Some(c))
    }

    /// Upstream: `vision.zig:78  pub fn check`.
    ///
    /// # Errors
    /// [`Error::ZeroHeads`], [`Error::UnsupportedVision`],
    /// [`Error::LowDownsampleRatio`] or [`Error::ZeroMaxWhRatio`], in
    /// upstream's order.
    pub fn check(&self) -> Result<(), Error> {
        // the zero counts first: head_dim() divides by heads
        if self.heads == 0 {
            return Err(Error::ZeroHeads);
        }
        if self.dim % self.heads != 0 || self.head_dim() != 64 {
            return Err(Error::UnsupportedVision);
        }
        if self.layers == 0 || self.patch == 0 || self.inter == 0 {
            return Err(Error::UnsupportedVision);
        }
        if self.ratio < 2 {
            return Err(Error::LowDownsampleRatio);
        }
        if self.max_wh_ratio == Some(0) {
            return Err(Error::ZeroMaxWhRatio);
        }
        Ok(())
    }

    /// The small host subset [`crate::vision::Config`] read by the image
    /// geometry/preparation modules.
    #[must_use]
    pub fn prep_config(&self) -> crate::vision::Config {
        crate::vision::Config {
            patch: self.patch,
            ratio: self.ratio,
            max_tokens: self.max_tokens,
            min_pixels: self.min_pixels,
            max_wh_ratio: self.max_wh_ratio,
        }
    }
}

/// The 2D RoPE's (cos, sin) pairs `[nh * nw][head_dim / 2]`: the first half
/// rotates by row, the second by column.
///
/// Upstream: `vision.zig:199  pub fn ropeTable`.
///
/// # Panics
/// When `out.len() != nh * nw * (hd / 2)` or `hd / 4 > 32` (upstream's fixed
/// `inv: [32]f32` bound).
pub fn rope_table(out: &mut [[f32; 2]], nh: u32, nw: u32, hd: u32, theta: f64) {
    let half = hd / 2;
    let m = (half / 2) as usize;
    assert_eq!(
        out.len(),
        nh as usize * nw as usize * half as usize,
        "rope table length"
    );
    assert!(
        m <= 32,
        "rope inverse frequencies exceed upstream's 32 entries"
    );
    let mut inv = [0f32; 32];
    for (i, slot) in inv.iter_mut().enumerate().take(m) {
        #[allow(clippy::cast_precision_loss)]
        let frac = (2 * i) as f64 / f64::from(half);
        #[allow(clippy::cast_possible_truncation)]
        {
            *slot = (1.0 / theta.powf(frac)) as f32;
        }
    }
    for h in 0..nh {
        for w in 0..nw {
            let base = ((h * nw + w) * half) as usize;
            for j in 0..half as usize {
                #[allow(clippy::cast_precision_loss)]
                let pos = if j < m { h as f32 } else { w as f32 };
                // upstream multiplies two f32 operands into a widening f64 slot
                let angle = f64::from(pos * inv[j % m]);
                #[allow(clippy::cast_possible_truncation)]
                let pair = [angle.cos() as f32, angle.sin() as f32];
                out[base + j] = pair;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `vision.zig:212  test "the release's vision_config parses to
    /// the defaults"`.
    #[test]
    fn the_releases_vision_config_parses_to_the_defaults() {
        let text = r#"{"image_token_id": 129264, "vision_config": {"num_hidden_layers": 32, "hidden_size": 1024, "num_attention_heads": 16,
 "intermediate_size": 2816, "patch_size": 14, "rope_theta": 10000, "downsample_ratio": 3, "max_image_tokens": 1024,
 "min_pixels": 295936, "max_wh_ratio": null}}"#;
        let c = Config::parse(text, 5120).unwrap().unwrap();
        assert_eq!(Config::default(), c);
        assert_eq!(None, Config::parse("{}", 5120).unwrap());
        // a head count of 0: refused by name before head_dim() divides by it
        let zero = text.replace("\"num_attention_heads\": 16", "\"num_attention_heads\": 0");
        assert_eq!(Err(Error::ZeroHeads), Config::parse(&zero, 5120));
    }

    /// Mirrors `vision.zig:227  test "the 2D RoPE table: row angles first,
    /// column angles after, position 0 is the identity"`.
    #[test]
    fn the_2d_rope_table_row_angles_first_column_angles_after_position_0_is_the_identity() {
        let mut t = [[0f32; 2]; 6 * 32];
        rope_table(&mut t, 2, 3, 64, 10_000.0);
        for cs in &t[..32] {
            assert_eq!([1.0f32, 0.0f32], *cs);
        }
        // patch (1, 2): the first 16 pairs rotate by 1 * inv_freq, the next
        // 16 by 2 * inv_freq
        let at = (3 + 2) * 32;
        let cos1 = 1.0f64.cos() as f32;
        let cos2 = 2.0f64.cos() as f32;
        assert!((t[at][0] - cos1).abs() < 1e-7);
        assert!((t[at + 16][0] - cos2).abs() < 1e-7);
    }

    /// Port-added: every override, numeric ignore rules, refusals, derived
    /// geometry and the prep subset bridge.
    #[test]
    fn overrides_refusals_derived_geometry_and_prep_subset() {
        let text = r#"{"image_token_id": 1001, "vision_config": {"num_hidden_layers": 4, "hidden_size": 512,
 "num_attention_heads": 8, "intermediate_size": 1024, "patch_size": 16, "rope_theta": 20000.5,
 "downsample_ratio": 4, "max_image_tokens": 256, "min_pixels": 4096, "max_wh_ratio": 7}}"#;
        let c = Config::parse(text, 2048).unwrap().unwrap();
        assert_eq!(
            Config {
                layers: 4,
                dim: 512,
                heads: 8,
                inter: 1024,
                patch: 16,
                theta: 20_000.5,
                ratio: 4,
                max_tokens: 256,
                min_pixels: 4096,
                max_wh_ratio: Some(7),
                out_dim: 2048,
                image_token_id: 1001,
                eps: 1e-6,
            },
            c
        );
        assert_eq!(64, c.head_dim());
        assert_eq!(768, c.patch_values());
        assert_eq!(8192, c.align_in());
        assert_eq!(4096, c.max_patches());
        let prep = c.prep_config();
        assert_eq!(16, prep.patch);
        assert_eq!(4, prep.ratio);
        assert_eq!(256, prep.max_tokens);
        assert_eq!(4096, prep.min_pixels);
        assert_eq!(Some(7), prep.max_wh_ratio);

        // non-numeric fields are ignored, a float theta is kept
        let loose = r#"{"vision_config": {"rope_theta": 10000.5, "hidden_size": "1024", "patch_size": null}}"#;
        let d = Config::parse(loose, 5120).unwrap().unwrap();
        assert_eq!(10_000.5, d.theta);
        assert_eq!(1024, d.dim);
        assert_eq!(14, d.patch);

        assert_eq!(Err(Error::Json), Config::parse("not json", 5120));
        assert_eq!(Err(Error::BadConfig), Config::parse("[]", 5120));
        assert_eq!(
            Err(Error::BadConfig),
            Config::parse(r#"{"vision_config": 1}"#, 5120)
        );
        assert_eq!(
            Err(Error::UnsupportedVision),
            Config {
                dim: 1000,
                ..Config::default()
            }
            .check()
        );
        assert_eq!(
            Err(Error::UnsupportedVision),
            Config {
                layers: 0,
                ..Config::default()
            }
            .check()
        );
        assert_eq!(
            Err(Error::UnsupportedVision),
            Config {
                patch: 0,
                ..Config::default()
            }
            .check()
        );
        assert_eq!(
            Err(Error::UnsupportedVision),
            Config {
                inter: 0,
                ..Config::default()
            }
            .check()
        );
        assert_eq!(
            Err(Error::LowDownsampleRatio),
            Config {
                ratio: 1,
                ..Config::default()
            }
            .check()
        );
        assert_eq!(
            Err(Error::ZeroMaxWhRatio),
            Config {
                max_wh_ratio: Some(0),
                ..Config::default()
            }
            .check()
        );
        assert_eq!(Ok(()), Config::default().check());
    }
}
