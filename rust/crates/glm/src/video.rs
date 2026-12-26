//! A video's frames to GLM5-Next vision patches as transformers 5.19's
//! Glm5NextVideoProcessor makes them from PyAV's.
//!
//! Port of `zig/src/families/glm/video_core.zig` (276 lines, the pure host
//! half the family's `video.zig` re-exports) with both upstream `video.zig`
//! tests mirrored. The PyAV loader (`decode`) is the caller's seam: the
//! port takes a closure that returns decoded RGB frames for the sampled
//! indices, then resamples each into the canvas as upstream's `Sink.take`
//! does over `core/picture`.

use tensorfold_core::picture::Rgb;
use tensorfold_core::picture_identity;
use tensorfold_core::picture_normalize::{self, Mode};
use tensorfold_core::picture_resample::{self, Kind, View};

use crate::vision_config as vision;

/// Upstream: `video_core.zig:9  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    VideoTooShort,
    VideoTooLarge,
    BadVideo,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::VideoTooShort => "VideoTooShort",
            Error::VideoTooLarge => "VideoTooLarge",
            Error::BadVideo => "BadVideo",
        })
    }
}

impl std::error::Error for Error {}

/// The processor's frame rate and sampling cap (`video_core.zig:12`).
pub const SAMPLE_FPS: f64 = 2.0;

/// The decoded-frames seam: the frames at the sampled indices, in order.
pub type Decode<'a> = &'a dyn Fn(&[u32]) -> Result<Vec<Rgb>, Error>;

/// A decoded video's facts and the frame decoder seam.
///
/// Upstream: `video_core.zig:15  pub const Source` (its `decode` callback
/// yields the frames at the sampled indices instead of filling a Sink).
pub struct Source<'a> {
    pub frames: u64,
    pub rate_num: u64,
    pub rate_den: u64,
    pub width: u32,
    pub height: u32,
    /// The frames at `indices` (ascending, distinct), in order.
    pub decode: Decode<'a>,
}

impl Source<'_> {
    fn fps(&self) -> f64 {
        self.rate_num as f64 / self.rate_den as f64
    }
}

/// numpy.linspace(start, stop, num, dtype=int): the float steps, the last
/// exactly stop, truncated toward zero (`video_core.zig:70  fn linspace`).
fn linspace(start: f64, stop: f64, num: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(num);
    let step = if num > 1 {
        (stop - start) / (num - 1) as f64
    } else {
        0.0
    };
    for i in 0..num {
        let mut y = if num > 1 && step == 0.0 {
            start
        } else {
            i as f64 * step + start
        };
        if num > 1 && i == num - 1 {
            y = stop;
        }
        out.push(y.trunc() as u32);
    }
    out
}

/// Python's round(): halves to even (`video_core.zig:84  fn pyRound`).
fn py_round(x: f64) -> f64 {
    if (x - x.trunc()).abs() == 0.5 {
        return 2.0 * (x / 2.0).round();
    }
    x.round()
}

/// Glm5NextVideoProcessor.sample_frames on the loader's metadata: distinct
/// indices (the even pad once).
///
/// Upstream: `video_core.zig:90  pub fn sample`.
///
/// # Errors
/// [`Error::BadVideo`] for zero frames or a zero rate, [`Error::VideoTooShort`]
/// when nothing is sampled.
pub fn sample(frames: u64, rate_num: u64, rate_den: u64, max_frames: u32) -> Result<Vec<u32>, Error> {
    if frames == 0 || rate_num == 0 || rate_den == 0 {
        return Err(Error::BadVideo);
    }
    let total = frames;
    let fps = rate_num as f64 / rate_den as f64;
    let mut duration = (frames * rate_den) as f64 / rate_num as f64;
    if duration == 0.0 {
        duration = py_round((total - 1) as f64 / fps) + 1.0;
    }
    let max_seconds = duration.trunc();
    let extract_t = ((duration * SAMPLE_FPS).trunc() as u64).min(u64::from(max_frames));
    if extract_t == 0 {
        return Err(Error::VideoTooShort);
    }
    let mut picked: Vec<u32> = Vec::new();
    let indices: Vec<u32> = if total < extract_t {
        linspace(0.0, (total - 1) as f64, extract_t as usize)
    } else {
        let per_frame = 1.0 / fps;
        let inv = 1.0 / SAMPLE_FPS;
        let mut current: f64 = 0.0;
        for i in 0..total {
            if i as f64 * per_frame >= current {
                current += inv;
                picked.push(i as u32);
                if current >= max_seconds {
                    break;
                }
            }
        }
        if (picked.len() as u64) < extract_t {
            let start = picked.first().map_or(0.0, |&v| f64::from(v));
            let end = picked
                .last()
                .map_or((total - 1) as f64, |&v| f64::from(v));
            linspace(start, end, extract_t as usize)
        } else if picked.len() as u64 > extract_t {
            linspace(0.0, (total - 1) as f64, extract_t as usize)
        } else {
            picked.clone()
        }
    };
    // the order kept, repeats dropped (linspace's are adjacent, the loop's ascending)
    let mut out: Vec<u32> = Vec::with_capacity(indices.len());
    for v in indices {
        if out.last() == Some(&v) {
            continue;
        }
        out.push(v);
    }
    Ok(out)
}

fn align_up(v: u64, by: u64) -> u64 {
    v.div_ceil(by) * by
}

/// smart_resize: a canvas in multiples of 28, aspect kept, whose frame
/// pairs fit min..max tokens.
///
/// Upstream: `video_core.zig:142  pub fn canvas`.
///
/// # Errors
/// [`Error::VideoTooLarge`] when the token floor cannot meet the ceiling.
pub fn canvas(
    frames: u64,
    height: u32,
    width: u32,
    min_tokens: u64,
    max_tokens: u64,
) -> Result<[u32; 2], Error> {
    let factor: u64 = u64::from(vision::PATCH * vision::MERGE);
    let per_token = u64::from(vision::TEMPORAL) * factor * factor;
    let min_pixels = min_tokens * per_token;
    let max_pixels = max_tokens * per_token;
    let frames_f = frames as f64;
    let aligned_frames = u64::from(vision::TEMPORAL)
        .max(py_round(frames_f / f64::from(vision::TEMPORAL)) as u64 * u64::from(vision::TEMPORAL));
    let mut ah = align_up(u64::from(height), factor);
    let mut aw = align_up(u64::from(width), factor);
    if aligned_frames * ah * aw < min_pixels {
        let scale = (min_pixels as f64
            / (frames_f * f64::from(height) * f64::from(width)))
        .sqrt();
        ah = align_up(
            1u64.max((f64::from(height) * scale).ceil() as u64),
            factor,
        );
        aw = align_up(1u64.max((f64::from(width) * scale).ceil() as u64), factor);
    }
    if aligned_frames * ah * aw > max_pixels {
        if max_pixels < aligned_frames * factor * factor {
            return Err(Error::VideoTooLarge);
        }
        let mut low: i64 = 1;
        let mut high: i64 = i64::from(height);
        let mut best_h: u64 = factor;
        let mut best_w: u64 = factor;
        while low <= high {
            let ch = (low + high).div_euclid(2) as u64;
            let cw = 1u64.max(
                (f64::from(width) * ch as f64 / f64::from(height)).floor() as u64,
            );
            let th = align_up(ch, factor);
            let tw = align_up(cw, factor);
            if aligned_frames * th * tw <= max_pixels {
                best_h = th;
                best_w = tw;
                low = ch as i64 + 1;
            } else {
                high = ch as i64 - 1;
            }
        }
        ah = best_h;
        aw = best_w;
    }
    Ok([ah as u32, aw as u32])
}

/// What a video becomes before any frame is decoded: the frames to decode
/// and the canvas they land on.
///
/// Upstream: `video_core.zig:53  pub const Plan`.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub indices: Vec<u32>,
    pub times: Vec<f64>,
    pub width: u32,
    pub height: u32,
    pub target_h: u32,
    pub target_w: u32,
    pub content_h: u32,
    pub content_w: u32,
}

impl Plan {
    fn frame_bytes(&self) -> usize {
        self.content_h as usize * self.content_w as usize * 3
    }

    /// Upstream: `video_core.zig:66  pub fn pairs`.
    #[must_use]
    pub fn pairs(&self) -> usize {
        self.indices.len().div_ceil(2)
    }

    /// Upstream: `video_core.zig:70  pub fn tokensPerPair`.
    #[must_use]
    pub fn tokens_per_pair(&self) -> u32 {
        (self.target_h / vision::PATCH) * (self.target_w / vision::PATCH)
            / vision::PATCHES_PER_TOKEN
    }
}

/// `s` at most `max_tokens` tokens and `max_frames` frames: the frames to
/// decode and the canvas.
///
/// Upstream: `video_core.zig:185  pub fn plan`.
///
/// # Errors
/// As [`sample`] and [`canvas`].
pub fn plan(s: &Source<'_>, c: &vision::Config, max_tokens: u32, max_frames: u32) -> Result<Plan, Error> {
    let indices = sample(s.frames, s.rate_num, s.rate_den, max_frames)?;
    let n = indices.len() as u64;
    let t = canvas(
        n,
        s.height,
        s.width,
        u64::from(c.min_tokens.min(max_tokens)),
        u64::from(max_tokens),
    )?;
    let per_token = u64::from(vision::TEMPORAL)
        * u64::from(vision::PATCH * vision::MERGE)
        * u64::from(vision::PATCH * vision::MERGE);
    let hf = f64::from(s.height);
    let wf = f64::from(s.width);
    let mut scale = (f64::from(t[0]) / hf).min(f64::from(t[1]) / wf);
    if n * u64::from(s.height) * u64::from(s.width) >= per_token * u64::from(c.min_tokens) {
        scale = 1.0f64.min(scale);
    }
    let content_h = 1u32.max(
        ((hf * scale).floor() as u64).min(u64::from(t[0])) as u32,
    );
    let content_w = 1u32.max(
        ((wf * scale).floor() as u64).min(u64::from(t[1])) as u32,
    );
    let pairs = indices.len().div_ceil(2);
    let times: Vec<f64> = (0..pairs)
        .map(|g| f64::from(indices[2 * g]) / s.fps())
        .collect();
    Ok(Plan {
        indices,
        times,
        width: s.width,
        height: s.height,
        target_h: t[0],
        target_w: t[1],
        content_h,
        content_w,
    })
}

/// One pair of frames ready for the tower, and the video's.
///
/// Upstream: `video_core.zig:216  pub const Pair`.
#[derive(Clone, Debug, PartialEq)]
pub struct Pair {
    pub pixels: Vec<f32>,
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
    pub hash: u64,
}

/// Upstream: `video_core.zig:217  pub const Prepared`.
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub groups: Vec<Pair>,
    pub times: Vec<f64>,
}

/// Frames padded black, normalized as the fused rescale, odd last repeated,
/// pairs cut into 2x2 windows.
///
/// Upstream: `video_core.zig:235  pub fn patchify`.
///
/// # Errors
/// [`Error::BadVideo`] for a frame whose size differs from the source.
pub fn patchify(
    p: &Plan,
    frames: &[u8],
    mean: [f32; 3],
    sd: [f32; 3],
) -> Result<Vec<Pair>, Error> {
    let patch = vision::PATCH;
    let merge = vision::MERGE;
    let gh = p.target_h / patch;
    let gw = p.target_w / patch;
    let lut = picture_normalize::table(Mode::FusedF32, 1.0 / 255.0, mean, sd);
    let n = p.indices.len();
    if frames.len() != n * p.frame_bytes() {
        return Err(Error::BadVideo);
    }
    let mut out = Vec::with_capacity(p.pairs());
    for g in 0..p.pairs() {
        let mut px = vec![0f32; gh as usize * gw as usize * vision::PATCH_WIDTH as usize];
        let mut row: usize = 0;
        for wy in 0..gh / merge {
            for wx in 0..gw / merge {
                for my in 0..merge {
                    for mx in 0..merge {
                        let py0 = (wy * merge + my) * patch;
                        let px0 = (wx * merge + mx) * patch;
                        let dst = &mut px[row * vision::PATCH_WIDTH as usize
                            ..(row + 1) * vision::PATCH_WIDTH as usize];
                        for ch in 0..3usize {
                            for t in 0..vision::TEMPORAL {
                                let f = (2 * g + t as usize).min(n - 1);
                                let frame = &frames[f * p.frame_bytes()..][..p.frame_bytes()];
                                for dy in 0..patch {
                                    for dx in 0..patch {
                                        let y = py0 + dy;
                                        let x = px0 + dx;
                                        let v: u8 = if y < p.content_h && x < p.content_w {
                                            frame
                                                [(y as usize * p.content_w as usize + x as usize) * 3 + ch]
                                        } else {
                                            0
                                        };
                                        let at = ((ch * vision::TEMPORAL as usize + t as usize)
                                            * patch as usize
                                            + dy as usize)
                                            * patch as usize
                                            + dx as usize;
                                        dst[at] = lut[ch][v as usize];
                                    }
                                }
                            }
                        }
                        row += 1;
                    }
                }
            }
        }
        let id = picture_identity::with_grid(
            picture_identity::of_bytes(0x71de0, bytemuck_slice(&px)),
            [gh, gw],
        );
        out.push(Pair {
            pixels: px,
            gh,
            gw,
            tokens: gh * gw / vision::PATCHES_PER_TOKEN,
            hash: id,
        });
    }
    Ok(out)
}

/// Reinterpret an f32 slice as bytes for the identity hash (little-endian,
/// the target's native layout as Zig's `sliceAsBytes`).
fn bytemuck_slice(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no invalid bit patterns for u8 and the slice is
    // live for the call; no alignment requirement on u8.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

/// `s` decoded, resized as it decodes, then normalized and cut into pairs.
///
/// Upstream: `video_core.zig:219  pub fn prepare`.
///
/// # Errors
/// As [`plan`], [`Error::BadVideo`] when the decoder returns another
/// frame count or size, or [`Error::VideoTooLarge`] from the canvas.
pub fn prepare(
    s: &Source<'_>,
    c: &vision::Config,
    max_tokens: u32,
    max_frames: u32,
) -> Result<Prepared, Error> {
    let p = plan(s, c, max_tokens, max_frames)?;
    let decoded = (s.decode)(&p.indices)?;
    if decoded.len() != p.indices.len() {
        return Err(Error::BadVideo);
    }
    let mut frames = Vec::with_capacity(p.indices.len() * p.frame_bytes());
    for img in &decoded {
        if img.width != p.width as usize || img.height != p.height as usize {
            return Err(Error::BadVideo);
        }
        let view = View::of(&img.pixels, img.width, img.height);
        let resized = picture_resample::resize(
            Kind::Torch,
            view,
            p.content_w as usize,
            p.content_h as usize,
        );
        frames.extend_from_slice(&resized);
    }
    Ok(Prepared {
        groups: patchify(&p, &frames, c.mean, c.std)?,
        times: p.times.clone(),
    })
}

/// Python's `f"{t:.1f} seconds"`: one decimal, an exact tie rounded to even.
///
/// Upstream: `video_core.zig:265  pub fn seconds`.
#[must_use]
pub fn seconds(t: f64) -> String {
    let bits: u64 = t.abs().to_bits();
    let biased: i32 = (bits >> 52) as i32;
    let m: u64 = (bits & ((1u64 << 52) - 1)) | if biased == 0 { 0 } else { 1u64 << 52 };
    let e: i32 = (if biased == 0 { 1 } else { biased }) - 1075;
    let x = m * 10;
    let r: u64 = if e >= 0 {
        x << (e.min(6) as u32)
    } else if e > -64 {
        let s: u32 = (-e) as u32;
        let q = x >> s;
        let rem = x & ((1u64 << s) - 1);
        let half = 1u64 << (s - 1);
        q + u64::from(rem > half || (rem == half && q & 1 == 1))
    } else {
        0
    };
    format!("{}.{} seconds", r / 10, r % 10)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_as_glm5nextvideoprocessor_sample_frames_then_the_loaders_distinct_frames() {
        // upstream video.zig:20
        let no_decode = |_: &[u32]| -> Result<Vec<Rgb>, Error> { Err(Error::BadVideo) };
        // 80 frames at 25: 3.2 s, 6 frames at 0, 0.5, 1, 1.5, 2, 2.5 s (the reference run's indices)
        assert_eq!(
            sample(80, 25, 1, 256).unwrap(),
            vec![0, 13, 25, 38, 50, 63]
        );
        // 10 frames at 25 (0.4 s): nothing to sample
        assert_eq!(sample(10, 25, 1, 256), Err(Error::VideoTooShort));
        // a long video: 256 frames over the whole length
        let long = sample(1500, 10, 1, 256).unwrap();
        assert_eq!(256, long.len());
        assert_eq!(1499, long[255]);
        assert_eq!(sample(0, 25, 1, 256), Err(Error::BadVideo));
        let _ = no_decode;
    }

    #[test]
    fn seconds_as_pythons_f_t_1f() {
        // upstream video.zig:49
        assert_eq!(seconds(0.25), "0.2 seconds");
        assert_eq!(seconds(0.75), "0.8 seconds");
        assert_eq!(seconds(0.52), "0.5 seconds");
        assert_eq!(seconds(11.96), "12.0 seconds");
    }
}
