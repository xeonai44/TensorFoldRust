//! Nemotron Omni's image processor: one tile within the patch bounds, torch's float bicubic,
//! CLIP normalization.
//!
//! Port of `zig/src/families/radio/image.zig` (188 lines).

use tensorfold_core::picture;
use tensorfold_core::picture_identity;
use tensorfold_core::picture_resample;

use crate::config::Config;

/// An image for the tower: patches `[gh * gw, 3 * patch * patch]` (channel, row, column),
/// grid, tokens, its identity.
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub pixels: Vec<f32>,
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
    pub hash: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Picture(picture::Error),
    ImageTooSmall,
}

impl From<picture::Error> for Error {
    fn from(e: picture::Error) -> Error {
        Error::Picture(e)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Picture(e) => write!(f, "{e}"),
            Error::ImageTooSmall => f.write_str("ImageTooSmall"),
        }
    }
}

impl std::error::Error for Error {}

/// The patch grid: rows then columns, both even.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub h: u32,
    pub w: u32,
}

/// A side's first estimate: Python's `round(d / patch + 0.5)`, the next whole patch,
/// and a whole odd count one more.
/// Upstream: `image.zig:16  fn closest`.
fn closest(d: u64, patch: u64) -> u64 {
    let q = d / patch;
    if d % patch != 0 {
        q + 1
    } else {
        q + (q & 1)
    }
}

/// `_compute_target_patches`: the grid for a w x h picture under `room` patches,
/// scaled up to the minimum, sides even.
/// Upstream: `image.zig:24  pub fn grid`.
pub fn grid(c: &Config, w: u64, h: u64, room: u64) -> Result<Grid, Error> {
    let ph = closest(h, c.patch as u64);
    let pw = closest(w, c.patch as u64);
    let factor = ((room as f64) / ((ph * pw) as f64)).sqrt().min(1.0);
    let mut th = (factor * ph as f64).floor() as u64;
    let mut tw = (factor * pw as f64).floor() as u64;
    if room > u64::from(c.min_patches) && th * tw < u64::from(c.min_patches) {
        if th * tw == 0 {
            return Err(Error::ImageTooSmall); // the processor divides by zero here
        }
        let up = (f64::from(c.min_patches) / (th * tw) as f64).sqrt();
        th = (up * th as f64).ceil() as u64;
        tw = (up * tw as f64).ceil() as u64;
    }
    let d = Config::SHUFFLE as u64;
    if th % d != 0 {
        let up = th + d - th % d;
        th = if up * tw <= room { up } else { d.max(th - th % d) };
    }
    if tw % d != 0 {
        let right = tw + d - tw % d;
        tw = if th * right <= room { right } else { d.max(tw - tw % d) };
    }
    if th * tw > u64::from(c.max_patches) {
        return Err(Error::ImageTooSmall);
    }
    Ok(Grid {
        h: th as u32,
        w: tw as u32,
    })
}

/// Python's `round()`: halves to the even neighbour.
/// Upstream: `image.zig:48  fn pyRound`.
fn py_round(x: f64) -> u64 {
    let f = x.floor();
    let d = x - f;
    let half_odd = d == 0.5 && (f as u64) % 2 == 1;
    let r = if d > 0.5 || half_odd { f + 1.0 } else { f };
    r as u64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoGridError {
    BadVideo,
    VideoTooLarge,
}

/// `_compute_target_patches_video`: the aspect-preserving grid nearest
/// `video_target_patches`, both sides even.
/// Upstream: `image.zig:58  pub fn gridVideo`.
pub fn grid_video(c: &Config, w: u64, h: u64) -> Result<Grid, VideoGridError> {
    if w == 0
        || h == 0
        || c.video_target_patches < 4
        || c.patch == 0
    {
        return Err(VideoGridError::BadVideo);
    }
    if w > picture::MAX_SIDE || h > picture::MAX_SIDE {
        return Err(VideoGridError::VideoTooLarge);
    }
    if picture::fits(w, h).is_err() {
        return Err(VideoGridError::VideoTooLarge);
    }
    if u64::from(c.video_target_patches) > u64::from(c.max_patches) / (c.video_temporal.max(1) as u64) {
        return Err(VideoGridError::VideoTooLarge);
    }
    let target = f64::from(c.video_target_patches);
    let aspect = w as f64 / h.max(1) as f64;
    let mut ph = py_round((target / aspect).sqrt()).max(1);
    let mut pw = py_round((target * aspect).sqrt()).max(1);
    let d = Config::SHUFFLE as u64;
    let rem_h = ph % d;
    let rem_w = pw % d;
    let ph_up = ph + if rem_h != 0 { d - rem_h } else { 0 };
    let pw_up = pw + if rem_w != 0 { d - rem_w } else { 0 };
    if (ph_up * pw_up) as f64 <= target {
        ph = ph_up;
        pw = pw_up;
    } else {
        ph = d.max(ph - rem_h);
        pw = d.max(pw - rem_w);
    }
    let limit = u64::from(c.max_patches) / (c.video_temporal.max(1) as u64);
    if ph * pw > limit || ph > u64::from(u32::MAX) || pw > u64::from(u32::MAX) {
        return Err(VideoGridError::VideoTooLarge);
    }
    Ok(Grid {
        h: ph as u32,
        w: pw as u32,
    })
}

/// The patches one image may take when the request allows it `max_tokens` tokens:
/// the processor's bound, or less.
/// Upstream: `image.zig:91  pub fn budget`.
pub fn budget(c: &Config, max_tokens: u32) -> Result<u64, Error> {
    let room = u64::from(c.max_patches)
        .min(u64::from(max_tokens) * Config::SHUFFLE as u64 * Config::SHUFFLE as u64);
    if room < u64::from(c.min_patches) {
        return Err(Error::ImageTooSmall);
    }
    Ok(room)
}

/// Bytes to patches: decoded as the server decodes (core's picture), sized, resized and cut.
/// Upstream: `image.zig:99  pub fn prepare`.
pub fn prepare(c: &Config, bytes: &[u8], max_tokens: u32) -> Result<Prepared, Error> {
    let rgb = picture::decode(bytes)?;
    prepare_rgb(c, &rgb, picture_identity::of_bytes(0x7ad10, bytes), max_tokens)
}

/// RGB to patches: the grid, the resize (none at its own size), normalization, patches;
/// the hash names bytes and grid.
/// Upstream: `image.zig:108  pub fn prepareRgb`.
pub fn prepare_rgb(
    c: &Config,
    rgb: &picture::Rgb,
    bytes_hash: u64,
    max_tokens: u32,
) -> Result<Prepared, Error> {
    let room = budget(c, max_tokens)?;
    let g = grid(c, rgb.width as u64, rgb.height as u64, room)?;
    let th = g.h as usize * c.patch;
    let tw = g.w as usize * c.patch;
    let mut planes = vec![0f32; 3 * th * tw];
    picture_resample::bicubic_planes(
        picture_resample::View::of(&rgb.pixels, rgb.width, rgb.height),
        tw,
        th,
        &mut planes,
    );
    normalize(c, &mut planes);
    let mut pixels = vec![0f32; planes.len()];
    cut(c, &planes, g, &mut pixels);
    let n = g.h * g.w;
    Ok(Prepared {
        pixels,
        gh: g.h,
        gw: g.w,
        tokens: n / (Config::SHUFFLE as u32 * Config::SHUFFLE as u32),
        hash: picture_identity::with_grid(bytes_hash, [g.h, g.w]),
    })
}

/// Planes `[3][h][w]` of 0..255 samples to `(x / 255 - mean) / std`, in float32.
/// Upstream: `image.zig:124  pub fn normalize`.
pub fn normalize(c: &Config, planes: &mut [f32]) {
    let per = planes.len() / 3;
    for ch in 0..3 {
        for v in &mut planes[ch * per..][..per] {
            *v = (*v / 255.0 - c.mean[ch]) / c.std[ch];
        }
    }
}

/// Planes `[3][gh * patch][gw * patch]` cut into patches row by row, each channel by
/// channel, then row by row.
/// Upstream: `image.zig:131  pub fn cut`.
pub fn cut(c: &Config, planes: &[f32], g: Grid, out: &mut [f32]) {
    let p = c.patch;
    let tw = g.w as usize * p;
    let th = g.h as usize * p;
    let mut at = 0usize;
    for gy in 0..g.h as usize {
        for gx in 0..g.w as usize {
            for ch in 0..3 {
                for py in 0..p {
                    let src = (ch * th + gy * p + py) * tw + gx * p;
                    out[at..at + p].copy_from_slice(&planes[src..src + p]);
                    at += p;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> Config {
        Config {
            hidden: 1280,
            layers: 32,
            heads: 16,
            ffn: 5120,
            eps: 1e-6,
            patch: 16,
            prefix: 10,
            side: 128,
            projector_hidden: 20480,
            text_hidden: 4096,
            final_norm: true,
            mean: [0.48145466, 0.4578275, 0.40821073],
            std: [0.26862954, 0.261_302_6, 0.275_777_1],
            min_patches: 1024,
            max_patches: 13312,
            max_model_len: 16384,
            image_token: 18,
            video_temporal: 0,
            video_target_patches: 1024,
        }
    }

    /// Mirrors image.zig:127 "grids as the processor picks them (its own outputs, budget 13,312)".
    #[test]
    fn grids_as_the_processor_picks_them() {
        let c = test_config();
        let cases: [[u64; 4]; 10] = [
            [640, 480, 40, 30],
            [50, 40, 38, 28],
            [1254, 1254, 80, 80],
            [2172, 724, 136, 46],
            [2898, 1068, 182, 68],
            [3000, 1340, 172, 76],
            [720, 720, 46, 46],
            [1, 1, 32, 32],
            [8192, 16, 512, 2],
            [16, 8192, 2, 512],
        ];
        for k in cases {
            let g = grid(&c, k[0], k[1], 13312).unwrap();
            assert_eq!(
                Grid {
                    h: k[3] as u32,
                    w: k[2] as u32
                },
                g
            );
        }
    }

    /// Mirrors image.zig:140 "a request's token share bounds the budget; under the minimum it is refused".
    #[test]
    fn a_requests_token_share_bounds_the_budget() {
        let c = test_config();
        assert_eq!(budget(&c, 4096).unwrap(), 13312);
        assert_eq!(budget(&c, 1024).unwrap(), 4096);
        assert_eq!(budget(&c, 255), Err(Error::ImageTooSmall));
    }

    /// Mirrors image.zig:146 "patches: channel, row, column inside each patch,
    /// patches row by row; normalized in float32".
    #[test]
    fn patches_channel_row_column_and_normalization() {
        let mut c = test_config();
        c.patch = 2;
        let g = Grid { h: 1, w: 2 };
        let mut planes: Vec<f32> = (0..3 * 2 * 4).map(|i| i as f32).collect();
        let mut out = vec![0f32; planes.len()];
        cut(&c, &planes, g, &mut out);
        assert_eq!(out[12 + 4 + 2], 14.0);
        normalize(&c, &mut planes);
        assert_eq!(planes[14], (14.0f32 / 255.0 - c.mean[1]) / c.std[1]);
    }

    /// Mirrors image.160 "the hash names the grid: one picture at two budgets is two images
    /// to the cache, at one budget the same".
    #[test]
    fn the_hash_names_the_grid() {
        let c = test_config();
        let rgb = picture::Rgb {
            width: 640,
            height: 480,
            pixels: vec![9u8; 640 * 480 * 3],
        };
        let whole = prepare_rgb(&c, &rgb, 7, 4096).unwrap();
        let small = prepare_rgb(&c, &rgb, 7, 256).unwrap();
        let again = prepare_rgb(&c, &rgb, 7, 4096).unwrap();
        assert!(whole.tokens > small.tokens);
        assert_ne!(whole.hash, small.hash);
        assert_eq!(whole.hash, again.hash);
    }

    /// Mirrors image.zig:177 "video grids as the processor picks them (its own outputs, 1,024 patches)".
    #[test]
    fn video_grids_as_the_processor_picks_them() {
        let mut c = test_config();
        c.video_temporal = 2;
        let cases: [[u64; 4]; 11] = [
            [640, 480, 36, 28],
            [1920, 1080, 42, 24],
            [1280, 720, 42, 24],
            [3840, 2160, 42, 24],
            [100, 400, 16, 64],
            [480, 360, 36, 28],
            [1, 1, 32, 32],
            [4000, 16, 506, 2],
            [16, 4000, 2, 506],
            [1024, 1024, 32, 32],
            [720, 1280, 24, 42],
        ];
        for k in cases {
            let g = grid_video(&c, k[0], k[1]).unwrap();
            assert_eq!(
                Grid {
                    h: k[3] as u32,
                    w: k[2] as u32
                },
                g
            );
        }
    }
}
