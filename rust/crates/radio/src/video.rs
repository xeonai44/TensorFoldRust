//! Nemotron Omni's video input: frames sampled at a rate, sized by the video rule and
//! packed in pairs for the tower.
//!
//! Port of `zig/src/families/radio/video.zig` (230 lines) and the mock-decoder
//! boundary tests of `video_test.zig` (134 lines). Decoding a container to frames
//! through a platform library is not part of this host slice; the source is a
//! caller-supplied seam as upstream.

use tensorfold_core::picture;
use tensorfold_core::picture_identity;
use tensorfold_core::picture_resample;
use tensorfold_core::wyhash::Wyhash;

use crate::config::Config;
use crate::image::{self, Grid, VideoGridError};

/// The sampling rate, 1 above 720 rows (the model card), and the frames one video may
/// be sampled to at that rate.
const FPS_SMALL: f64 = 2.0;
const FPS_LARGE: f64 = 1.0;
const FRAMES_LARGE: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Picture(picture::Error),
    VideoTooShort,
    VideoTooLarge,
    BadVideo,
}

impl From<picture::Error> for Error {
    fn from(e: picture::Error) -> Error {
        Error::Picture(e)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

/// Where decoded frames go: RGB rows of `width * 3` bytes, `stride` bytes apart.
/// Upstream: `video.zig:12  pub const Sink`.
pub trait Sink {
    fn take(
        &mut self,
        k: usize,
        rgb: &[u8],
        width: u32,
        height: u32,
        stride: usize,
    ) -> Result<(), Error>;
}

/// A decoded video's facts and its frames on request: `decode` gives the frames at
/// `indices` (ascending) to the sink.
/// Upstream: `video.zig:17  pub const Source`.
pub trait Source {
    fn frames(&self) -> u64;
    fn rate_num(&self) -> u64;
    fn rate_den(&self) -> u64;
    fn width(&self) -> u32;
    fn height(&self) -> u32;
    fn decode(&self, indices: &[u32], sink: &mut dyn Sink) -> Result<(), Error>;
}

/// A video for the tower: one image a pair of frames, each pair's time, and the words
/// the prompt puts before its rows.
/// Upstream: `video.zig:24  pub const Prepared`.
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub groups: Vec<image::Prepared>,
    pub times: Vec<f64>,
    pub labels: Vec<String>,
}

/// Each sampled frame, resized and cut into patches as it arrives.
struct Collect<'a> {
    c: &'a Config,
    grid: Grid,
    patches: Vec<Vec<f32>>,
    hashes: Vec<u64>,
    got: usize,
    width: u32,
    height: u32,
}

impl Sink for Collect<'_> {
    fn take(
        &mut self,
        k: usize,
        rgb: &[u8],
        w: u32,
        h: u32,
        stride: usize,
    ) -> Result<(), Error> {
        if k != self.got
            || k >= self.patches.len()
            || w == 0
            || h == 0
            || stride < w as usize * 3
        {
            return Err(Error::BadVideo);
        }
        if w != self.width || h != self.height {
            return Err(Error::BadVideo);
        }
        let end = (h as usize - 1)
            .checked_mul(stride)
            .and_then(|x| x.checked_add(w as usize * 3))
            .ok_or(Error::BadVideo)?;
        if rgb.len() < end {
            return Err(Error::BadVideo);
        }
        let th = self.grid.h as usize * self.c.patch;
        let tw = self.grid.w as usize * self.c.patch;
        let mut planes = vec![0f32; 3 * th * tw];
        picture_resample::bicubic_planes(
            picture_resample::View {
                pixels: rgb,
                width: w as usize,
                height: h as usize,
                stride,
                channels: 3,
            },
            tw,
            th,
            &mut planes,
        );
        image::normalize(self.c, &mut planes);
        let mut out = vec![0f32; planes.len()];
        image::cut(self.c, &planes, self.grid, &mut out);
        let mut id = Wyhash::init(0x7669_646f);
        for y in 0..h as usize {
            id.update(&rgb[y * stride..y * stride + w as usize * 3]);
        }
        self.patches[k] = out;
        self.hashes[k] = id.final_();
        self.got += 1;
        Ok(())
    }
}

/// The frames to decode: a second of video gives `fps` of them, spread over the clip
/// when that is more than `cap`.
/// Upstream: `video.zig:63  fn sample`.
fn sample(src: &dyn Source, fps: f64, cap: usize) -> Result<Vec<u32>, Error> {
    let rate = src.rate_num() as f64 / src.rate_den() as f64;
    let length = src.frames() as f64 / rate;
    let whole = ((length * fps).floor() as usize).max(1);
    let want = whole.min(cap);
    if want == 0 {
        return Err(Error::VideoTooLarge);
    }
    let step = if want == whole {
        1.0 / fps
    } else {
        length / want as f64
    };
    let mut out = Vec::new();
    for k in 0..want {
        let mut idx = (k as f64 * step * rate + 0.5).floor() as u64;
        if let Some(&last) = out.last() {
            if idx <= u64::from(last) {
                idx = u64::from(last) + 1;
            }
        }
        if idx >= src.frames() {
            break;
        }
        out.push(idx as u32);
    }
    if out.is_empty() {
        return Err(Error::VideoTooShort);
    }
    Ok(out)
}

/// A video within `max_tokens` visual tokens and `max_frames` sampled frames: the frames
/// in pairs, each pair one image.
/// Upstream: `video.zig:81  pub fn prepare`.
pub fn prepare(
    c: &Config,
    src: &dyn Source,
    max_tokens: u32,
    max_frames: u32,
) -> Result<Prepared, Error> {
    if c.video_temporal != 2
        || src.width() == 0
        || src.height() == 0
        || src.frames() == 0
        || src.rate_num() == 0
        || src.rate_den() == 0
        || max_frames == 0
    {
        return Err(Error::BadVideo);
    }
    if src.frames() > i32::MAX as u64 || max_frames > 256 {
        return Err(Error::VideoTooLarge);
    }
    if src.rate_num() > i32::MAX as u64 || src.rate_den() > i32::MAX as u64 {
        return Err(Error::BadVideo);
    }
    picture::fits(u64::from(src.width()), u64::from(src.height()))
        .map_err(|_| Error::VideoTooLarge)?;
    let duration = src.frames() as f64 * src.rate_den() as f64 / src.rate_num() as f64;
    if duration > 3600.0 {
        return Err(Error::VideoTooLarge);
    }
    let pw = 3usize
        .checked_mul(c.patch)
        .and_then(|x| x.checked_mul(c.patch))
        .ok_or(Error::VideoTooLarge)?;
    if pw == 0 {
        return Err(Error::BadVideo);
    }
    let large = src.height() > 720;
    let grid = image::grid_video(c, u64::from(src.width()), u64::from(src.height())).map_err(
        |e| match e {
            VideoGridError::BadVideo => Error::BadVideo,
            VideoGridError::VideoTooLarge => Error::VideoTooLarge,
        },
    )?;
    let per_group: u32 = grid.h * grid.w / (Config::SHUFFLE as u32 * Config::SHUFFLE as u32);
    if max_tokens < per_group {
        return Err(Error::VideoTooLarge);
    }
    let cap = (max_frames as usize)
        .min(if large { FRAMES_LARGE } else { usize::MAX })
        .min((max_tokens / per_group) as usize * 2);
    let indices = sample(src, if large { FPS_LARGE } else { FPS_SMALL }, cap)?;
    let n = indices.len();
    (grid.h as usize * grid.w as usize)
        .checked_mul(pw.checked_mul(2).ok_or(Error::VideoTooLarge)?)
        .ok_or(Error::VideoTooLarge)?;
    let mut col = Collect {
        c,
        grid,
        patches: vec![vec![]; n],
        hashes: vec![0; n],
        got: 0,
        width: src.width(),
        height: src.height(),
    };
    src.decode(&indices, &mut col)?;
    if col.got != n {
        return Err(Error::BadVideo);
    }
    let groups = n.div_ceil(2);
    let patch_count = grid.h as usize * grid.w as usize;
    let rate = src.rate_num() as f64 / src.rate_den() as f64;
    let frame_ms = (1000.0 / rate).floor();
    let mut out = Vec::with_capacity(groups);
    let mut times = Vec::with_capacity(groups);
    let mut labels = Vec::with_capacity(groups);
    for gi in 0..groups {
        let first = gi * 2;
        let second = if first + 1 < n { first + 1 } else { first };
        let mut px = vec![0f32; patch_count * 2 * pw];
        for p in 0..patch_count {
            px[p * 2 * pw..p * 2 * pw + pw].copy_from_slice(&col.patches[first][p * pw..p * pw + pw]);
            px[p * 2 * pw + pw..p * 2 * pw + 2 * pw]
                .copy_from_slice(&col.patches[second][p * pw..p * pw + pw]);
        }
        let ids = [col.hashes[first], col.hashes[second]];
        let mut id_bytes = [0u8; 16];
        id_bytes[..8].copy_from_slice(&ids[0].to_ne_bytes());
        id_bytes[8..].copy_from_slice(&ids[1].to_ne_bytes());
        let hash = picture_identity::with_grid(
            picture_identity::of_bytes(0x7ad1e0, &id_bytes),
            [grid.h, grid.w],
        );
        out.push(image::Prepared {
            pixels: px,
            gh: grid.h,
            gw: grid.w,
            tokens: per_group,
            hash,
        });
        times.push(indices[first] as f64 * frame_ms / 1000.0);
        let mut label = String::new();
        if gi > 0 {
            label.push('\n');
        }
        for (f, &index) in indices
            .iter()
            .enumerate()
            .take((first + 2).min(n))
            .skip(first)
        {
            if f > first {
                label.push_str(" and ");
            }
            let seconds = index as f64 * frame_ms / 1000.0;
            let which = if f == first { "Frame" } else { "frame" };
            label.push_str(&format!("{which} {} sampled at {seconds:.2} seconds", f + 1));
        }
        label.push_str(": ");
        labels.push(label);
    }
    Ok(Prepared {
        groups: out,
        times,
        labels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Flat;
    impl Source for Flat {
        fn frames(&self) -> u64 {
            26
        }
        fn rate_num(&self) -> u64 {
            10
        }
        fn rate_den(&self) -> u64 {
            1
        }
        fn width(&self) -> u32 {
            64
        }
        fn height(&self) -> u32 {
            48
        }
        fn decode(&self, indices: &[u32], sink: &mut dyn Sink) -> Result<(), Error> {
            let mut px = [0u8; 64 * 721 * 3];
            for (k, &idx) in indices.iter().enumerate() {
                px.fill((10u32.wrapping_mul(idx) & 0xff) as u8);
                sink.take(k, &px[..64 * 48 * 3], 64, 48, 64 * 3)?;
            }
            Ok(())
        }
    }

    struct Static {
        frames: u64,
        rate_num: u64,
        rate_den: u64,
        width: u32,
        height: u32,
        short: bool,
        calls: std::cell::Cell<usize>,
    }

    impl Source for Static {
        fn frames(&self) -> u64 {
            self.frames
        }
        fn rate_num(&self) -> u64 {
            self.rate_num
        }
        fn rate_den(&self) -> u64 {
            self.rate_den
        }
        fn width(&self) -> u32 {
            self.width
        }
        fn height(&self) -> u32 {
            self.height
        }
        fn decode(&self, indices: &[u32], sink: &mut dyn Sink) -> Result<(), Error> {
            self.calls.set(self.calls.get() + 1);
            let pixels = [1u8; 64 * 721 * 3];
            for (k, _) in indices.iter().enumerate() {
                let n = if self.short {
                    0
                } else {
                    self.width as usize * self.height as usize * 3
                };
                sink.take(
                    k,
                    &pixels[..n],
                    self.width,
                    self.height,
                    self.width as usize * 3,
                )?;
            }
            Ok(())
        }
    }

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
            final_norm: false,
            mean: [0.5, 0.5, 0.5],
            std: [0.25, 0.25, 0.25],
            min_patches: 1024,
            max_patches: 13312,
            max_model_len: 16384,
            image_token: 18,
            video_temporal: 2,
            video_target_patches: 1024,
        }
    }

    /// Mirrors video.zig:155 "a source is sampled at 2 a second, thinned to the cap,
    /// and never repeats a frame".
    #[test]
    fn a_source_is_sampled_and_thinned_without_repeats() {
        let src = Static {
            frames: 150,
            rate_num: 30,
            rate_den: 1,
            width: 640,
            height: 480,
            short: false,
            calls: std::cell::Cell::new(0),
        };
        let all = sample(&src, 2.0, 256).unwrap();
        assert_eq!(all.len(), 10);
        assert_eq!(all[0], 0);
        assert_eq!(all[1], 15);
        let few = sample(&src, 2.0, 4).unwrap();
        assert_eq!(few.len(), 4);
        assert!(few[3] > few[2] && few[3] < 150);
        let slow = Static {
            frames: 3,
            rate_num: 30,
            rate_den: 1,
            width: 640,
            height: 480,
            short: false,
            calls: std::cell::Cell::new(0),
        };
        let one = sample(&slow, 2.0, 256).unwrap();
        assert_eq!(one.len(), 1);
    }

    /// Mirrors video.zig:184 "frames pair into tubelets: patches side by side, a lone last
    /// frame twice, labelled with the processor's words".
    #[test]
    fn frames_pair_into_tubelets_with_labels() {
        let c = test_config();
        let src = Flat;
        let p = prepare(&c, &src, 4096, 256).unwrap();
        assert_eq!(p.groups.len(), 3);
        let g = image::grid_video(&c, 64, 48).unwrap();
        assert_eq!(p.groups[0].tokens, g.h * g.w / 4);
        let pw = c.patch_width();
        let first = (0.0f32 / 255.0 - 0.5) / 0.25;
        let second = (50.0f32 / 255.0 - 0.5) / 0.25;
        assert!((p.groups[0].pixels[0] - first).abs() < 1e-3);
        assert!((p.groups[0].pixels[pw] - second).abs() < 1e-3);
        let last = (200.0f32 / 255.0 - 0.5) / 0.25;
        assert!((p.groups[2].pixels[0] - last).abs() < 1e-3);
        assert!((p.groups[2].pixels[pw] - last).abs() < 1e-3);
        assert_ne!(p.groups[0].hash, p.groups[1].hash);
        assert_eq!(
            p.labels[0],
            "Frame 1 sampled at 0.00 seconds and frame 2 sampled at 0.50 seconds: "
        );
        assert_eq!(
            p.labels[1],
            "\nFrame 3 sampled at 1.00 seconds and frame 4 sampled at 1.50 seconds: "
        );
        assert_eq!(p.labels[2], "\nFrame 5 sampled at 2.00 seconds: ");
        assert_eq!(p.times[1] - p.times[0], 1.0);
        assert_eq!(
            prepare(&c, &src, p.groups[0].tokens - 1, 256).map(|_| ()),
            Err(Error::VideoTooLarge)
        );
    }

    /// Mirrors video.zig:215 "a video never holds more visual tokens than it was given".
    #[test]
    fn a_video_never_exceeds_its_visual_token_budget() {
        let c = test_config();
        let src = Static {
            frames: 64 * 30,
            rate_num: 30,
            rate_den: 1,
            width: 64,
            height: 48,
            short: false,
            calls: std::cell::Cell::new(0),
        };
        for budget in [16384u32, 5000, 600] {
            let p = prepare(&c, &src, budget, 256).unwrap();
            let rows: u32 = p.groups.iter().map(|g| g.tokens).sum();
            assert!(rows <= budget);
            if budget < 16000 {
                assert!(rows + 252 > budget);
            }
        }
    }

    /// Mirrors video_test.zig boundary tests: refusals happen before any decode call.
    #[test]
    fn boundary_refusals_happen_before_decoding() {
        let c = test_config();
        let base = || Static {
            frames: 30,
            rate_num: 30,
            rate_den: 1,
            width: 64,
            height: 48,
            short: false,
            calls: std::cell::Cell::new(0),
        };
        let src = base();
        let _ = src.calls.get();
        let mut zero = base();
        zero.rate_num = 0;
        assert_eq!(prepare(&c, &zero, 512, 256).unwrap_err(), Error::BadVideo);
        assert_eq!(zero.calls.get(), 0);
        let mut huge = base();
        huge.frames = i32::MAX as u64 + 1;
        huge.rate_num = i32::MAX as u64;
        assert_eq!(prepare(&c, &huge, 512, 256).unwrap_err(), Error::VideoTooLarge);
        assert_eq!(huge.calls.get(), 0);
        let mut oversized = base();
        oversized.width = 8193;
        oversized.height = 8193;
        assert_eq!(
            prepare(&c, &oversized, 512, 256).unwrap_err(),
            Error::VideoTooLarge
        );
        assert_eq!(oversized.calls.get(), 0);
        let short = Static {
            short: true,
            ..base()
        };
        assert_eq!(prepare(&c, &short, 512, 256).unwrap_err(), Error::BadVideo);
        let mut no_grid = c.clone();
        no_grid.video_target_patches = 0;
        let grid_src = base();
        assert_eq!(
            prepare(&no_grid, &grid_src, 512, 256).unwrap_err(),
            Error::BadVideo
        );
        assert_eq!(grid_src.calls.get(), 0);
        // source frame dimension duration and sampling cap endpoint controls
        let mut c = test_config();
        c.patch = 1;
        c.video_target_patches = 4;
        let mut src = base();
        assert_eq!(prepare(&c, &src, 512, 0).unwrap_err(), Error::BadVideo);
        assert_eq!(prepare(&c, &src, 512, 257).unwrap_err(), Error::VideoTooLarge);
        src.rate_den = 0;
        assert_eq!(prepare(&c, &src, 512, 256).unwrap_err(), Error::BadVideo);
        let mut src = base();
        src.frames = 0;
        assert_eq!(prepare(&c, &src, 512, 256).unwrap_err(), Error::BadVideo);
        let mut src = base();
        src.rate_num = 1;
        src.frames = 3601;
        assert_eq!(prepare(&c, &src, 512, 256).unwrap_err(), Error::VideoTooLarge);
        src.frames = 3600;
        let small = prepare(&c, &src, 512, 256).unwrap();
        assert_eq!(small.groups.len(), 128);
        let mut huge = c.clone();
        huge.patch = usize::MAX;
        assert_eq!(
            prepare(&huge, &src, 512, 256).unwrap_err(),
            Error::VideoTooLarge
        );
        assert_eq!(
            image::grid_video(&c, u64::MAX, u64::MAX),
            Err(VideoGridError::VideoTooLarge)
        );
    }
}
