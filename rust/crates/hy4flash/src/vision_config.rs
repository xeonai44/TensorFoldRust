//! Hy4-flash vision config, image preprocessing, 128x128 bilinear position taps, and 3D M-RoPE layout.
//!
//! Port of `zig/src/families/hy4_flash/vision_config.zig` (271 lines): the
//! config parser, math constants, `tokensForGrid`, `patchifyRaster`,
//! `positions`, `Run`, `layout` and `prepareRgb` over the core picture
//! geometry/resampler/identity modules. The `prepare` byte-decode entry is
//! not wired yet.

use serde_json::{Map, Value};
use tensorfold_core::picture::Rgb;
use tensorfold_core::picture_identity;
use tensorfold_core::picture_patches::{self, Prepared};
use tensorfold_core::picture_resample::{self, View};

pub const PATCH: u32 = 16;
pub const MERGE: u32 = 2;
pub const CHANNELS: u32 = 3;
pub const PATCH_WIDTH: usize = CHANNELS as usize * PATCH as usize * PATCH as usize; // 768
pub const POSITION_EDGE: u32 = 128; // 2048 / 16
pub const NUM_POSITIONS: usize = 1 + POSITION_EDGE as usize * POSITION_EDGE as usize; // 16,385
pub const MAX_PATCHES: usize = 16_384; // 128 x 128 patches

/// Upstream: `vision_config.zig:15  pub const Limits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub image_tokens: u32,
    pub max_images: u32,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            image_tokens: 4224,
            max_images: 16,
        }
    }
}

/// The vision tower's config (vision_config.zig:21 Config).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub hidden: usize,
    pub heads: usize,
    pub depth: usize,
    pub intermediate: usize,
    pub out_hidden: usize,
    pub eps: f32,
    pub image_start: u32,
    pub image_token: u32,
    pub image_end: u32,
    pub video_token: u32,
    pub min_pixels: u64,
    pub max_pixels: u64,
    pub rescale: f64,
    pub mean: [f32; 3],
    pub std_: [f32; 3],
}

impl Default for Config {
    fn default() -> Config {
        Config {
            hidden: 1152,
            heads: 16,
            depth: 27,
            intermediate: 4304,
            out_hidden: 3072,
            eps: 1e-5,
            image_start: 120118,
            image_token: 120120,
            image_end: 120119,
            video_token: 120124,
            min_pixels: 4096,
            max_pixels: 4_194_304,
            rescale: 1.0 / 255.0,
            mean: [0.5, 0.5, 0.5],
            std_: [0.5, 0.5, 0.5],
        }
    }
}

/// The vision config's refusals (vision_config.zig's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadVisionConfig,
    UnsupportedHy4Vision,
    Hy4VisionRope2dPercent,
    Hy4VisionRope2dTheta,
    Hy4VisionFullAttention,
    BadVisionLayout,
    ImageTooSmall,
    Invalid,
    Oversized,
    AspectRatio,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadVisionConfig => "BadVisionConfig",
            Error::UnsupportedHy4Vision => "UnsupportedHy4Vision",
            Error::Hy4VisionRope2dPercent => "Hy4VisionRope2dPercent",
            Error::Hy4VisionRope2dTheta => "Hy4VisionRope2dTheta",
            Error::Hy4VisionFullAttention => "Hy4VisionFullAttention",
            Error::BadVisionLayout => "BadVisionLayout",
            Error::ImageTooSmall => "ImageTooSmall",
            Error::Invalid => "Invalid",
            Error::Oversized => "Oversized",
            Error::AspectRatio => "AspectRatio",
        })
    }
}

impl std::error::Error for Error {}

fn opt_usize(o: &Map<String, Value>, k: &str, d: usize) -> Result<usize, Error> {
    let Some(v) = o.get(k) else {
        return Ok(d);
    };
    match v.as_u64() {
        Some(i) if i > 0 => Ok(i as usize),
        _ => Err(Error::BadVisionConfig),
    }
}

fn opt_float(o: &Map<String, Value>, k: &str, d: f64) -> Result<f64, Error> {
    let Some(v) = o.get(k) else {
        return Ok(d);
    };
    match v {
        Value::Number(n) => n.as_f64().ok_or(Error::BadVisionConfig),
        _ => Err(Error::BadVisionConfig),
    }
}

fn opt_token(o: &Map<String, Value>, k: &str, d: u32) -> Result<u32, Error> {
    let Some(v) = o.get(k) else {
        return Ok(d);
    };
    match v.as_u64() {
        Some(i) if i <= u64::from(u32::MAX) => Ok(i as u32),
        _ => Err(Error::BadVisionConfig),
    }
}

fn parse_vec3(v: &Value) -> Result<[f32; 3], Error> {
    let Some(items) = v.as_array() else {
        return Err(Error::BadVisionConfig);
    };
    if items.len() != 3 {
        return Err(Error::BadVisionConfig);
    }
    let mut out = [0.0f32; 3];
    for (dst, x) in out.iter_mut().zip(items) {
        *dst = match x {
            Value::Number(n) => n.as_f64().ok_or(Error::BadVisionConfig)? as f32,
            _ => return Err(Error::BadVisionConfig),
        };
    }
    Ok(out)
}

impl Config {
    pub fn head_dim(c: Config) -> usize {
        c.hidden / c.heads
    }

    pub fn merged_width(c: Config) -> usize {
        c.hidden * MERGE as usize * MERGE as usize
    }

    /// Reads `vision_config` from `config.json` and optional normalization/bounds from `processor_config.json`.
    ///
    /// Upstream: `vision_config.zig:48  pub fn read`.
    pub fn read(dir: &std::path::Path) -> Result<Option<Config>, Error> {
        let opt = |name: &str| -> Option<String> {
            std::fs::read_to_string(dir.join(name)).ok()
        };
        let Some(cfg_txt) = opt("config.json") else {
            return Ok(None);
        };
        let proc_txt = opt("processor_config.json").or_else(|| opt("preprocessor_config.json"));
        Config::parse(&cfg_txt, proc_txt.as_deref())
    }

    /// Parses `vision_config` from JSON and validates Hy4-flash SigLIP2 geometry and processor bounds.
    ///
    /// Upstream: `vision_config.zig:59  pub fn parse`.
    pub fn parse(cfg_txt: &str, proc_txt: Option<&str>) -> Result<Option<Config>, Error> {
        let parsed: Value =
            serde_json::from_str(cfg_txt).map_err(|_| Error::BadVisionConfig)?;
        let Some(top) = parsed.as_object() else {
            return Err(Error::BadVisionConfig);
        };
        let Some(vv) = top.get("vision_config") else {
            return Ok(None);
        };
        let Some(vc) = vv.as_object() else {
            return Err(Error::BadVisionConfig);
        };
        let mut c = Config {
            hidden: opt_usize(vc, "hidden_size", 1152)?,
            heads: opt_usize(vc, "num_attention_heads", 16)?,
            depth: opt_usize(vc, "num_hidden_layers", 27)?,
            intermediate: opt_usize(vc, "intermediate_size", 4304)?,
            out_hidden: opt_usize(vc, "out_hidden_size", 3072)?,
            eps: opt_float(vc, "rms_norm_eps", 1e-5)? as f32,
            image_start: opt_token(top, "image_start_token_id", 120118)?,
            image_token: opt_token(top, "image_token_id", 120120)?,
            image_end: opt_token(top, "image_end_token_id", 120119)?,
            video_token: opt_token(top, "video_token_id", 120124)?,
            ..Config::default()
        };
        let p_sz = opt_usize(vc, "patch_size", 16)?;
        let m_sz = opt_usize(vc, "spatial_merge_size", 2)?;
        let ch = opt_usize(vc, "num_channels", 3)?;
        let max_im = opt_usize(vc, "max_image_size", 2048)?;
        if p_sz != PATCH as usize
            || m_sz != MERGE as usize
            || ch != CHANNELS as usize
            || max_im != (POSITION_EDGE * PATCH) as usize
        {
            return Err(Error::UnsupportedHy4Vision);
        }
        if c.hidden != 1152
            || c.heads != 16
            || c.depth == 0
            || c.depth > 32
            || c.intermediate != 4304
            || c.out_hidden != 3072
        {
            return Err(Error::UnsupportedHy4Vision);
        }
        if !c.eps.is_finite() || c.eps <= 0.0 {
            return Err(Error::BadVisionConfig);
        }
        if let Some(ha) = vc.get("hidden_act") {
            if ha.as_str() != Some("gelu") {
                return Err(Error::UnsupportedHy4Vision);
            }
        }
        if opt_float(vc, "rope_2d_percent", 1.0)? != 1.0 {
            return Err(Error::Hy4VisionRope2dPercent);
        }
        if opt_float(vc, "rope_2d_theta", 10000.0)? != 10000.0 {
            return Err(Error::Hy4VisionRope2dTheta);
        }
        if let Some(vfa) = vc.get("vision_full_attention") {
            match vfa {
                Value::Bool(true) => return Err(Error::Hy4VisionFullAttention),
                Value::Bool(false) => {}
                _ => return Err(Error::BadVisionConfig),
            }
        }
        if let Some(pt) = proc_txt {
            let pp: Value =
                serde_json::from_str(pt).map_err(|_| Error::BadVisionConfig)?;
            let Some(root) = pp.as_object() else {
                return Err(Error::BadVisionConfig);
            };
            let ip = match root.get("image_processor") {
                Some(Value::Object(sub)) => sub,
                Some(_) => root,
                None => root,
            };
            let positive = |v: &Value| -> Result<u64, Error> {
                match v.as_u64() {
                    Some(i) if i > 0 => Ok(i),
                    _ => Err(Error::BadVisionConfig),
                }
            };
            if let Some(v) = ip.get("min_pixels") {
                c.min_pixels = positive(v)?;
            }
            if let Some(v) = ip.get("max_pixels") {
                c.max_pixels = positive(v)?;
            }
            if let Some(Value::Object(sv)) = ip.get("size") {
                if let Some(v) = sv.get("shortest_edge") {
                    c.min_pixels = positive(v)?;
                }
                if let Some(v) = sv.get("longest_edge") {
                    c.max_pixels = positive(v)?;
                }
            }
            c.rescale = opt_float(ip, "rescale_factor", c.rescale)?;
            if let Some(mv) = ip.get("image_mean") {
                c.mean = parse_vec3(mv)?;
            }
            if let Some(sv) = ip.get("image_std") {
                c.std_ = parse_vec3(sv)?;
            }
        }
        if c.min_pixels == 0 || c.max_pixels < c.min_pixels {
            return Err(Error::BadVisionConfig);
        }
        if !c.rescale.is_finite() || c.rescale <= 0.0 {
            return Err(Error::BadVisionConfig);
        }
        for (m, s) in c.mean.iter().zip(c.std_.iter()) {
            if !m.is_finite() || !s.is_finite() || *s <= 0.0 {
                return Err(Error::BadVisionConfig);
            }
        }
        Ok(Some(c))
    }
}

/// Merged LLM tokens for patch grid `(gh, gw)`: `(gh / 2) * (gw / 2 + 1)` (one `image_newline` per row).
///
/// Upstream: `vision_config.zig:132  pub fn tokensForGrid`.
pub fn tokens_for_grid(gh: u32, gw: u32) -> u32 {
    (gh / MERGE) * (gw / MERGE + 1)
}

/// Raster patchify matching `HYV4FlashImageProcessorPil.patchify`: `(gh, gw, C=3, ph=16, pw=16)`.
///
/// Upstream: `vision_config.zig:152  pub fn patchifyRaster`.
pub fn patchify_raster(
    width: usize,
    height: usize,
    pixels: &[u8],
    c: Config,
) -> Vec<f32> {
    assert_eq!(pixels.len(), width * height * 3);
    let gh = height / PATCH as usize;
    let gw = width / PATCH as usize;
    let mut out = vec![0.0f32; gh * gw * PATCH_WIDTH];
    let mut at = 0usize;
    for py in 0..gh {
        for px in 0..gw {
            let top = py * PATCH as usize;
            let left = px * PATCH as usize;
            for ch in 0..3usize {
                for y in 0..PATCH as usize {
                    for x in 0..PATCH as usize {
                        let raw = pixels[((top + y) * width + left + x) * 3 + ch];
                        let scaled = (f64::from(raw) * c.rescale) as f32;
                        out[at] = (scaled - c.mean[ch]) / c.std_[ch];
                        at += 1;
                    }
                }
            }
        }
    }
    out
}

/// Smart-resizes an RGB image onto 32-pixel multiples within `max_tokens` and patchifies in raster order.
///
/// Upstream: `vision_config.zig:148  pub fn prepareRgb`.
///
/// # Errors
/// [`Error::Invalid`] for empty/malformed RGB, [`Error::ImageTooSmall`] below
/// two tokens, [`Error::AspectRatio`] past the 200:1 bound, and
/// [`Error::Oversized`] past [`MAX_PATCHES`].
pub fn prepare_rgb(
    img: Rgb,
    bytes_hash: u64,
    c: Config,
    max_tokens: u32,
) -> Result<Prepared, Error> {
    if img.width == 0 || img.height == 0 {
        return Err(Error::Invalid);
    }
    let expected_pixels = img.width.checked_mul(img.height).ok_or(Error::Invalid)?;
    let expected_bytes = expected_pixels.checked_mul(3).ok_or(Error::Invalid)?;
    if img.pixels.len() != expected_bytes {
        return Err(Error::Invalid);
    }
    if max_tokens < 2 {
        return Err(Error::ImageTooSmall);
    }
    let factor: u32 = PATCH * MERGE; // 32
    let unit_px: u64 = u64::from(factor) * u64::from(factor); // 1024 px per merged spatial token
    let mut ceiling: u64 = c.max_pixels.min(u64::from(max_tokens) * unit_px);
    let mut floor_px: u64 = c.min_pixels.min(ceiling);
    let height = u32::try_from(img.height).map_err(|_| Error::Invalid)?;
    let width = u32::try_from(img.width).map_err(|_| Error::Invalid)?;
    let mut size = picture_patches::smart_resize(height, width, factor, floor_px, ceiling)
        .map_err(|_| Error::AspectRatio)?;
    while tokens_for_grid(size.h / PATCH, size.w / PATCH) > max_tokens {
        if size.h == factor {
            let max_w: u64 = u64::from(max_tokens - 1) * u64::from(factor);
            size.w = u64::from(size.w).min(max_w) as u32;
            break;
        }
        if size.w == factor {
            let max_h: u64 = u64::from(max_tokens / 2) * u64::from(factor);
            size.h = u64::from(size.h).min(max_h) as u32;
            break;
        }
        let cur_px: u64 = u64::from(size.h) * u64::from(size.w);
        let cap = ceiling.min(cur_px);
        if cap <= unit_px {
            size.h = factor;
            size.w = factor;
            break;
        }
        ceiling = cap - unit_px;
        floor_px = c.min_pixels.min(ceiling);
        size = picture_patches::smart_resize(height, width, factor, floor_px, ceiling)
            .map_err(|_| Error::AspectRatio)?;
    }
    let gh = size.h / PATCH;
    let gw = size.w / PATCH;
    if (gh as usize)
        .checked_mul(gw as usize)
        .ok_or(Error::Invalid)?
        > MAX_PATCHES
    {
        return Err(Error::Oversized);
    }
    let resized = picture_resample::resize(
        picture_resample::Kind::Pillow,
        View::of(&img.pixels, img.width, img.height),
        size.w as usize,
        size.h as usize,
    );
    let pixels = patchify_raster(size.w as usize, size.h as usize, &resized, c);
    Ok(Prepared {
        pixels,
        gh,
        gw,
        tokens: tokens_for_grid(gh, gw),
        hash: picture_identity::with_grid(bytes_hash, [gh, gw]),
    })
}

struct Taps {
    i: [i32; 2],
    w: [f32; 2],
}

fn axis_tap(dst: u32, size: u32) -> Taps {
    let scale: f64 = (f64::from(size) + 0.1) / f64::from(POSITION_EDGE);
    let inv_scale: f64 = 1.0 / scale;
    let raw: f64 = (f64::from(dst) + 0.5) * inv_scale - 0.5;
    let clamped = raw.clamp(0.0, f64::from(POSITION_EDGE - 1)) as f32;
    let fl = clamped.floor();
    let lo = fl as i32;
    let hi = (lo + 1).min(POSITION_EDGE as i32 - 1);
    let d: f32 = clamped - fl;
    Taps {
        i: [lo, hi],
        w: [1.0 - d, d],
    }
}

/// Bilinear 4-tap indices & weights into the `128 x 128` position grid (`scale_factor = (size + 0.1) / 128`).
///
/// Upstream: `vision_config.zig:177  pub fn positions`.
pub fn positions(gh: u32, gw: u32, idx: &mut [i32], wts: &mut [f32]) {
    let total = gh as usize * gw as usize;
    assert!(gh > 0 && gw > 0 && idx.len() == total * 4 && wts.len() == total * 4);
    let edge = POSITION_EDGE as i32;
    if gh == POSITION_EDGE && gw == POSITION_EDGE {
        for p in 0..total {
            idx[p * 4] = p as i32;
            idx[p * 4 + 1] = 0;
            idx[p * 4 + 2] = 0;
            idx[p * 4 + 3] = 0;
            wts[p * 4] = 1.0;
            wts[p * 4 + 1] = 0.0;
            wts[p * 4 + 2] = 0.0;
            wts[p * 4 + 3] = 0.0;
        }
        return;
    }
    let mut p = 0usize;
    for r in 0..gh {
        let ht = axis_tap(r, gh);
        for col in 0..gw {
            let wt = axis_tap(col, gw);
            for a in 0..2usize {
                for b in 0..2usize {
                    idx[p * 4 + a * 2 + b] = ht.i[a] * edge + wt.i[b];
                    wts[p * 4 + a * 2 + b] = ht.w[a] * wt.w[b];
                }
            }
            p += 1;
        }
    }
}

/// A run of image tokens in a prompt (vision_config.zig:205 Run).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub at: u32,
    pub gh: u32,
    pub gw: u32,
}

impl Run {
    pub fn tokens(r: Run) -> usize {
        tokens_for_grid(r.gh, r.gw) as usize
    }

    pub fn patches_count(r: Run) -> usize {
        r.gh as usize * r.gw as usize
    }
}

/// Computes `src_idx [n]` (`-1` on text, `0..total_img_tokens` on image pads) and `pos3 [3, n]` + `rope_delta`.
///
/// Upstream: `vision_config.zig:223  pub fn layout`.
pub fn layout(
    n: usize,
    runs: &[Run],
    src: &mut [i32],
    pos3: &mut [i32],
) -> Result<i32, Error> {
    if src.len() != n || pos3.len() != 3usize.checked_mul(n).ok_or(Error::BadVisionLayout)? {
        return Err(Error::BadVisionLayout);
    }
    src.fill(-1);
    let mut next: i32 = 0;
    let mut cursor: usize = 0;
    let mut feat_row: i32 = 0;
    for im in runs {
        if im.gh == 0 || im.gw == 0 || im.gh % MERGE != 0 || im.gw % MERGE != 0 {
            return Err(Error::BadVisionLayout);
        }
        let begin = im.at as usize;
        let mh = (im.gh / MERGE) as usize;
        let mw_nl = (im.gw / MERGE + 1) as usize;
        let span = mh.checked_mul(mw_nl).ok_or(Error::BadVisionLayout)?;
        let end = begin.checked_add(span).ok_or(Error::BadVisionLayout)?;
        if begin < cursor || end > n {
            return Err(Error::BadVisionLayout);
        }
        for r in cursor..begin {
            let v = next + (r - cursor) as i32;
            pos3[r] = v;
            pos3[n + r] = v;
            pos3[2 * n + r] = v;
        }
        let base = next + (begin - cursor) as i32;
        for oh in 0..mh {
            for ow in 0..mw_nl {
                let r = begin + oh * mw_nl + ow;
                pos3[r] = base;
                pos3[n + r] = base + oh as i32;
                pos3[2 * n + r] = base + ow as i32;
                src[r] = feat_row;
                feat_row += 1;
            }
        }
        next = base + mh.max(mw_nl) as i32;
        cursor = end;
    }
    for r in cursor..n {
        let v = next + (r - cursor) as i32;
        pos3[r] = v;
        pos3[n + r] = v;
        pos3[2 * n + r] = v;
    }
    Ok(next - cursor as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> &'static str {
        include_str!("../fixtures/config_fixture.json")
    }

    #[test]
    fn vision_config_parses_release_fixture_and_optional_processor_overrides() {
        // upstream vision_config_test.zig:7
        let c = Config::parse(fixture(), None).unwrap().unwrap();
        assert_eq!(1152, c.hidden);
        assert_eq!(16, c.heads);
        assert_eq!(72, Config::head_dim(c));
        assert_eq!(27, c.depth);
        assert_eq!(4304, c.intermediate);
        assert_eq!(3072, c.out_hidden);
        assert_eq!(4608, Config::merged_width(c));
        assert_eq!(120118, c.image_start);
        assert_eq!(120120, c.image_token);
        assert_eq!(120119, c.image_end);
        assert_eq!(120124, c.video_token);
        let proc_txt = r#"{"image_processor":{"size":{"shortest_edge":8192,"longest_edge":262144},"rescale_factor":0.00392156862745098,"image_mean":[0.25,0.5,0.75],"image_std":[0.5,0.25,1.0]}}"#;
        let ov = Config::parse(fixture(), Some(proc_txt)).unwrap().unwrap();
        assert_eq!(8192, ov.min_pixels);
        assert_eq!(262144, ov.max_pixels);
        assert_eq!([0.25, 0.5, 0.75], ov.mean);
        assert_eq!([0.5, 0.25, 1.0], ov.std_);
        assert_eq!(
            None,
            Config::parse(r#"{"model_type":"hy_v4_flash"}"#, None).unwrap()
        );
    }

    #[test]
    fn vision_config_refuses_unsupported_geometry_activation_and_bad_processor_parameters() {
        // upstream vision_config_test.zig:38
        assert_eq!(
            Err(Error::UnsupportedHy4Vision),
            Config::parse(r#"{"vision_config":{"patch_size":14}}"#, None)
        );
        assert_eq!(
            Err(Error::UnsupportedHy4Vision),
            Config::parse(r#"{"vision_config":{"hidden_size":1024}}"#, None)
        );
        assert_eq!(
            Err(Error::UnsupportedHy4Vision),
            Config::parse(r#"{"vision_config":{"hidden_act":"silu"}}"#, None)
        );
        assert_eq!(
            Err(Error::Hy4VisionRope2dPercent),
            Config::parse(r#"{"vision_config":{"rope_2d_percent":0.5}}"#, None)
        );
        assert_eq!(
            Err(Error::Hy4VisionRope2dTheta),
            Config::parse(r#"{"vision_config":{"rope_2d_theta":50000.0}}"#, None)
        );
        assert_eq!(
            Err(Error::Hy4VisionFullAttention),
            Config::parse(r#"{"vision_config":{"vision_full_attention":true}}"#, None)
        );
        assert_eq!(
            Err(Error::BadVisionConfig),
            Config::parse(r#"{"vision_config":{"vision_full_attention":1}}"#, None)
        );
        assert_eq!(
            Err(Error::BadVisionConfig),
            Config::parse(r#"{"vision_config":{"rms_norm_eps":0}}"#, None)
        );
        assert_eq!(
            Err(Error::BadVisionConfig),
            Config::parse(
                fixture(),
                Some(r#"{"image_std":[0.5,0.0,0.5]}"#)
            )
        );
        assert_eq!(
            Err(Error::BadVisionConfig),
            Config::parse(
                fixture(),
                Some(r#"{"min_pixels":65536,"max_pixels":4096}"#)
            )
        );
        assert_eq!(
            Err(Error::BadVisionConfig),
            Config::parse(fixture(), Some(r#"{"rescale_factor":0}"#))
        );
    }

    #[test]
    fn patchify_raster_normalizes_rgb_channels_and_prepare_rgb_enforces_max_tokens_budget() {
        // upstream vision_config_test.zig:56
        let c = Config::default();
        let mut pixels = vec![0u8; 32 * 32 * 3];
        for y in 0..32 {
            for x in 0..32 {
                let off = (y * 32 + x) * 3;
                pixels[off] = 0;
                pixels[off + 1] = 255;
                pixels[off + 2] = if y < 16 && x < 16 { 0 } else { 255 };
            }
        }
        let flat = patchify_raster(32, 32, &pixels, c);
        assert_eq!(4 * PATCH_WIDTH, flat.len());
        assert!((flat[0] - -1.0).abs() < 1e-6);
        assert!((flat[256] - 1.0).abs() < 1e-6);
        assert!((flat[512] - -1.0).abs() < 1e-6);
        assert!((flat[PATCH_WIDTH + 512] - 1.0).abs() < 1e-6);

        // Budget shrinking: a 96x64 image capped to max_tokens = 2 shrinks
        // to 32x32 (gh=2, gw=2, tokens=2).
        let big = vec![128u8; 96 * 64 * 3];
        let prep = prepare_rgb(
            Rgb {
                width: 96,
                height: 64,
                pixels: big,
            },
            42,
            c,
            2,
        )
        .expect("budget-shrunk image");
        assert_eq!(2, prep.gh);
        assert_eq!(2, prep.gw);
        assert_eq!(2, prep.tokens);
        assert_eq!(4 * PATCH_WIDTH, prep.pixels.len());

        // Refusal controls: max_tokens < 2 and malformed RGB buffer.
        assert_eq!(
            Err(Error::ImageTooSmall),
            prepare_rgb(
                Rgb {
                    width: 32,
                    height: 32,
                    pixels: pixels.clone(),
                },
                42,
                c,
                1,
            )
        );
        assert_eq!(
            Err(Error::Invalid),
            prepare_rgb(
                Rgb {
                    width: 32,
                    height: 32,
                    pixels: pixels[..10].to_vec(),
                },
                42,
                c,
                8,
            )
        );
    }

    #[test]
    fn prepare_rgb_terminates_and_respects_max_tokens_for_narrow_portrait_and_landscape_clamped_to_32_px()
    {
        // upstream vision_config_test.zig:91
        let c = Config::default();
        // Narrow portrait (h=128, w=16) with 4-token budget: 1 merged col
        // fits at most max_tokens/2 = 2 merged rows.
        let port = prepare_rgb(
            Rgb {
                width: 16,
                height: 128,
                pixels: vec![64u8; 128 * 16 * 3],
            },
            7,
            c,
            4,
        )
        .expect("portrait");
        assert_eq!(4, port.gh);
        assert_eq!(2, port.gw);
        assert_eq!(4, port.tokens);

        // Narrow landscape (h=16, w=128) with 4-token budget: 1 merged row
        // fits at most max_tokens-1 = 3 merged cols.
        let land = prepare_rgb(
            Rgb {
                width: 128,
                height: 16,
                pixels: vec![192u8; 16 * 128 * 3],
            },
            8,
            c,
            4,
        )
        .expect("landscape");
        assert_eq!(2, land.gh);
        assert_eq!(6, land.gw);
        assert_eq!(4, land.tokens);

        // Extreme 100:1 strips and odd budget (max_tokens = 5): portrait ->
        // 4 tokens (2x1), landscape -> 5 tokens (1x4).
        let tall_px = vec![32u8; 800 * 8 * 3];
        let tall = prepare_rgb(
            Rgb {
                width: 8,
                height: 800,
                pixels: tall_px.clone(),
            },
            9,
            c,
            5,
        )
        .expect("tall strip");
        assert_eq!(4, tall.gh);
        assert_eq!(2, tall.gw);
        assert_eq!(4, tall.tokens);

        let wide = prepare_rgb(
            Rgb {
                width: 800,
                height: 8,
                pixels: tall_px,
            },
            10,
            c,
            5,
        )
        .expect("wide strip");
        assert_eq!(2, wide.gh);
        assert_eq!(8, wide.gw);
        assert_eq!(5, wide.tokens);
    }

    #[test]
    fn positions_produce_exact_128x128_identity_and_bilinear_taps_on_smaller_grids() {
        // upstream vision_config_test.zig:112
        let mut id_idx = vec![0i32; 16384 * 4];
        let mut id_wts = vec![0f32; 16384 * 4];
        positions(128, 128, &mut id_idx, &mut id_wts);
        for p in 0..16384 {
            assert_eq!(p as i32, id_idx[p * 4]);
            assert_eq!(1.0, id_wts[p * 4]);
            assert_eq!(0.0, id_wts[p * 4 + 1] + id_wts[p * 4 + 2] + id_wts[p * 4 + 3]);
        }
        let mut idx = [0i32; 4 * 8 * 4];
        let mut wts = [0f32; 4 * 8 * 4];
        positions(4, 8, &mut idx, &mut wts);
        for p in 0..32 {
            let mut sum = 0.0f32;
            for t in 0..4 {
                assert!(idx[p * 4 + t] >= 0 && idx[p * 4 + t] < 16384);
                assert!(wts[p * 4 + t] >= 0.0 && wts[p * 4 + t] <= 1.0);
                sum += wts[p * 4 + t];
            }
            assert!((sum - 1.0).abs() < 1e-6);
        }
        assert_eq!(15 * 128 + 7, idx[0]);
        assert_eq!(15 * 128 + 8, idx[1]);
        assert_eq!(16 * 128 + 7, idx[2]);
        assert_eq!(16 * 128 + 8, idx[3]);
        let dr: f32 = ((0.5f64 * 128.0 / 4.1 - 0.5) as f32) - 15.0;
        let dc: f32 = ((0.5f64 * 128.0 / 8.1 - 0.5) as f32) - 7.0;
        assert!(((1.0 - dr) * (1.0 - dc) - wts[0]).abs() < 1e-6);
        assert!(((1.0 - dr) * dc - wts[1]).abs() < 1e-6);
        assert!((dr * (1.0 - dc) - wts[2]).abs() < 1e-6);
        assert!((dr * dc - wts[3]).abs() < 1e-6);
    }

    #[test]
    fn layout_computes_3d_m_rope_coordinates_and_rope_delta() {
        // upstream vision_config_test.zig:150
        assert_eq!(6, tokens_for_grid(4, 4));
        assert_eq!(4160, tokens_for_grid(128, 128));
        let mut src = [0i32; 8];
        let mut pos3 = [0i32; 24];
        let delta = layout(8, &[Run { at: 1, gh: 4, gw: 4 }], &mut src, &mut pos3).unwrap();
        assert_eq!([-1, 0, 1, 2, 3, 4, 5, -1], src);
        assert_eq!([0, 1, 1, 1, 1, 1, 1, 4], pos3[0..8]);
        assert_eq!([0, 1, 1, 1, 2, 2, 2, 4], pos3[8..16]);
        assert_eq!([0, 1, 2, 3, 1, 2, 3, 4], pos3[16..24]);
        assert_eq!(-3, delta);
        let mut src2 = [0i32; 9];
        let mut pos2 = [0i32; 27];
        let delta2 = layout(
            9,
            &[
                Run { at: 1, gh: 2, gw: 2 },
                Run { at: 4, gh: 4, gw: 2 },
            ],
            &mut src2,
            &mut pos2,
        )
        .unwrap();
        assert_eq!([-1, 0, 1, -1, 2, 3, 4, 5, -1], src2);
        assert_eq!([0, 1, 1, 3, 4, 4, 4, 4, 6], pos2[0..9]);
        assert_eq!([0, 1, 1, 3, 4, 4, 5, 5, 6], pos2[9..18]);
        assert_eq!([0, 1, 2, 3, 4, 5, 4, 5, 6], pos2[18..27]);
        assert_eq!(-2, delta2);
        let mut src0 = [0i32; 4];
        let mut pos0 = [0i32; 12];
        assert_eq!(0, layout(4, &[], &mut src0, &mut pos0).unwrap());
        assert_eq!([-1, -1, -1, -1], src0);
        assert_eq!([0, 1, 2, 3], pos0[0..4]);
        assert_eq!(
            Err(Error::BadVisionLayout),
            layout(8, &[], &mut src[0..7], &mut pos3)
        );
        assert_eq!(
            Err(Error::BadVisionLayout),
            layout(8, &[Run { at: 3, gh: 4, gw: 4 }], &mut src, &mut pos3)
        );
        assert_eq!(
            Err(Error::BadVisionLayout),
            layout(
                9,
                &[
                    Run { at: 1, gh: 4, gw: 4 },
                    Run { at: 5, gh: 2, gw: 2 }
                ],
                &mut src2,
                &mut pos2
            )
        );
        assert_eq!(
            Err(Error::BadVisionLayout),
            layout(8, &[Run { at: 1, gh: 3, gw: 4 }], &mut src, &mut pos3)
        );
    }

    #[test]
    fn each_wrong_vision_field_on_the_release_fixture_is_refused_by_its_own_named_error() {
        // upstream vision_config_test.zig:199
        let cases = [
            (
                "\"rope_2d_percent\": 1.0",
                "\"rope_2d_percent\": 0.5",
                Error::Hy4VisionRope2dPercent,
            ),
            (
                "\"rope_2d_theta\": 10000.0",
                "\"rope_2d_theta\": 50000.0",
                Error::Hy4VisionRope2dTheta,
            ),
            (
                "\"vision_full_attention\": false",
                "\"vision_full_attention\": true",
                Error::Hy4VisionFullAttention,
            ),
        ];
        for (needle, replacement, expected) in cases {
            let text = fixture().replace(needle, replacement);
            assert_ne!(text, fixture());
            assert_eq!(Err(expected), Config::parse(&text, None));
        }
    }
}
