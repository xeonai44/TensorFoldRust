//! A video's frames to Qwen-VL tower patches as transformers 5.17's
//! Qwen3VLVideoProcessor makes them from PyAV's.
//!
//! Port of `zig/src/core/qwen_vl/video.zig` (204 lines) and its two inline
//! walks (`:180`, `:199`). Decoding a container to frames is a caller seam
//! upstream too: [`Source::decode`] hands the sampled frames to [`Sink`].
//!
//! Labelled adaptations:
//! - Zig's `Error` set and allocator `OutOfMemory` are gone: safe `Vec`
//!   allocation cannot report a recoverable allocation failure.
//! - `Source.ctx` + function pointer becomes a borrowed [`Decode`] closure.
//! - `Sink.scratch` allocator is gone; `picture_resample::into` owns its
//!   temporary buffers in Rust.
//! - `std.mem.sliceAsBytes` for the patch identity becomes a safe
//!   native-endian byte copy (no byte reinterpretation `unsafe`).

use tensorfold_core::picture_identity;
use tensorfold_core::picture_normalize::{self, Mode};
use tensorfold_core::picture_resample::{self, Kind, View};

use super::config::Config;

/// Upstream: `video.zig:6  pub const Error` (without `OutOfMemory`).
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

/// The processor's sampling rate: two frames a second.
///
/// Upstream: `video.zig:9  pub const fps`.
pub const FPS: f64 = 2.0;
/// Upstream: `video.zig:10  pub const min_frames`.
pub const MIN_FRAMES: u32 = 4;
/// Upstream: `video.zig:11  pub const max_frames`.
pub const MAX_FRAMES: u32 = 768;

/// The frame decoder seam: the frames at `indices` (ascending, distinct),
/// each handed to `sink` in order as RGB rows `stride` bytes apart.
///
/// Upstream: `video.zig:22  decode` (its `ctx` is carried by the closure).
pub type Decode<'a> = &'a dyn for<'s> Fn(&[u32], &mut Sink<'s>) -> Result<(), Error>;

/// A decoded video's facts (the PyAV loader's `VideoMetadata`) and its frames
/// on request.
///
/// Upstream: `video.zig:14  pub const Source`.
pub struct Source<'a> {
    pub frames: u64,
    pub rate_num: u64,
    pub rate_den: u64,
    pub width: u32,
    pub height: u32,
    /// The frames at the sampled indices, in order.
    pub decode: Decode<'a>,
}

impl Source<'_> {
    /// Upstream: `video.zig:24  fn rate`.
    fn rate(&self) -> f64 {
        self.rate_num as f64 / self.rate_den as f64
    }
}

/// Where decoded frames go: each resized to the plan's size.
///
/// Upstream: `video.zig:30  pub const Sink` (its arena `scratch` allocator is
/// not needed because `picture_resample::into` owns its temporaries).
pub struct Sink<'a> {
    pub plan: &'a Plan,
    /// `[distinct frames, h, w, 3]`.
    pub frames: &'a mut [u8],
    pub got: usize,
}

impl Sink<'_> {
    /// The plan's next distinct frame, `w` x `h` RGB rows `stride` bytes
    /// apart, resized with torchvision's uint8 resize.
    ///
    /// Upstream: `video.zig:37  pub fn take`.
    ///
    /// # Errors
    /// [`Error::BadVideo`] when frames arrive out of order, past the plan, or
    /// at another size than the source's.
    pub fn take(
        &mut self,
        k: usize,
        rgb: &[u8],
        w: u32,
        h: u32,
        stride: usize,
    ) -> Result<(), Error> {
        let p = self.plan;
        if k != self.got || k >= p.distinct.len() || w != p.width || h != p.height {
            return Err(Error::BadVideo);
        }
        let bytes = p.frame_bytes();
        let dst = &mut self.frames[k * bytes..][..bytes];
        picture_resample::into(
            Kind::Torch,
            View {
                pixels: rgb,
                width: w as usize,
                height: h as usize,
                stride,
                channels: 3,
            },
            p.w as usize,
            p.h as usize,
            dst,
        );
        self.got += 1;
        Ok(())
    }
}

/// What a video becomes before any frame is decoded.
///
/// Upstream: `video.zig:48  pub const Plan`.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// The sampled frames in order, repeats kept (`np.linspace(...).round()`).
    pub indices: Vec<u32>,
    /// The frames decoded: `indices` without repeats, ascending.
    pub distinct: Vec<u32>,
    /// One a pair: the mean of its two frames' times (`_calculate_timestamps`).
    pub times: Vec<f64>,
    pub width: u32,
    pub height: u32,
    /// The resized frame's height.
    pub h: u32,
    /// The resized frame's width.
    pub w: u32,
}

impl Plan {
    /// Upstream: `video.zig:57  fn frameBytes`.
    fn frame_bytes(&self) -> usize {
        self.h as usize * self.w as usize * 3
    }

    /// Upstream: `video.zig:61  pub fn pairs`.
    #[must_use]
    pub fn pairs(&self) -> usize {
        self.indices.len().div_ceil(2)
    }
}

/// numpy's round: a half goes to the even neighbour.
///
/// Upstream: `video.zig:67  fn roundEven`.
fn round_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r.rem_euclid(2.0) != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// `sample_frames`: `int(total / rate * fps)` frames, clamped, at
/// `np.linspace(0, total - 1, n).round()`.
///
/// Upstream: `video.zig:73  pub fn sample`.
///
/// # Errors
/// [`Error::VideoTooShort`] for an empty clip, a zero rate, or fewer than two
/// sampled frames.
pub fn sample(s: &Source<'_>, most: u32) -> Result<Vec<u32>, Error> {
    if s.frames == 0 || s.rate_num == 0 || s.rate_den == 0 {
        return Err(Error::VideoTooShort);
    }
    let want = (s.frames as f64 / s.rate() * FPS) as u64;
    let n: u64 = want
        .max(u64::from(MIN_FRAMES))
        .min(u64::from(MAX_FRAMES).min(u64::from(most)))
        .min(s.frames);
    if n < 2 {
        return Err(Error::VideoTooShort);
    }
    let mut out = Vec::with_capacity(n as usize);
    let last = (s.frames - 1) as f64;
    let steps = (n - 1) as f64;
    for i in 0..n as usize {
        let at = if i as u64 == n - 1 {
            last
        } else {
            i as f64 * (last / steps)
        };
        out.push(round_even(at) as u32);
    }
    Ok(out)
}

/// The video processor's `smart_resize(num_frames, height, width,
/// temporal_factor=2, factor)` at `min_px..max_px`.
///
/// Upstream: `video.zig:85  pub fn smartResize`.
///
/// # Errors
/// [`Error::VideoTooShort`] when there are fewer frames than `temporal`,
/// [`Error::VideoTooLarge`] past the 200:1 aspect bound.
pub fn smart_resize(
    frames: u64,
    height: u32,
    width: u32,
    factor: u32,
    temporal: u32,
    min_px: u64,
    max_px: u64,
) -> Result<[u32; 2], Error> {
    if frames < u64::from(temporal) {
        return Err(Error::VideoTooShort);
    }
    let f = f64::from(factor);
    let mut h = f64::from(height);
    let mut w = f64::from(width);
    if h < f || w < f {
        let scale = (f / h).max(f / w);
        h = (h * scale).trunc();
        w = (w * scale).trunc();
    }
    if h.max(w) / h.min(w) > 200.0 {
        return Err(Error::VideoTooLarge);
    }
    let t = frames as f64;
    let tf = f64::from(temporal);
    let mut hb = round_even(h / f) * f;
    let mut wb = round_even(w / f) * f;
    let tb = round_even(t / tf) * tf;
    if tb * hb * wb > max_px as f64 {
        let beta = (t * h * w / max_px as f64).sqrt();
        hb = ((h / beta / f).floor() * f).max(f);
        wb = ((w / beta / f).floor() * f).max(f);
    } else if tb * hb * wb < min_px as f64 {
        let beta = (min_px as f64 / (t * h * w)).sqrt();
        hb = (h * beta / f).ceil() * f;
        wb = (w * beta / f).ceil() * f;
    }
    Ok([hb as u32, wb as u32])
}

/// What `s` becomes at most `max_tokens` tokens and `most` sampled frames.
///
/// Upstream: `video.zig:115  pub fn plan`.
///
/// # Errors
/// As [`sample`] and [`smart_resize`].
pub fn plan(s: &Source<'_>, c: &Config, max_tokens: u32, most: u32) -> Result<Plan, Error> {
    let indices = sample(s, most)?;
    // a pair's token is `temporal` frames of factor x factor pixels: the
    // budget caps the clip's pixels
    let factor = u64::from(c.factor());
    let per_token: u64 = u64::from(c.temporal) * factor * factor;
    let top = c.max_pixels.min(u64::from(max_tokens) * per_token);
    let size = smart_resize(
        indices.len() as u64,
        s.height,
        s.width,
        c.factor(),
        c.temporal,
        c.min_pixels.min(top),
        top,
    )?;
    let mut distinct: Vec<u32> = Vec::new();
    for &i in &indices {
        if distinct.last() != Some(&i) {
            distinct.push(i);
        }
    }
    let mut times = vec![0f64; indices.len().div_ceil(2)];
    let r = s.rate();
    for (g, t) in times.iter_mut().enumerate() {
        // the last index repeated to an even count
        let second = indices[(2 * g + 1).min(indices.len() - 1)];
        *t = (indices[2 * g] as f64 / r + second as f64 / r) / 2.0;
    }
    Ok(Plan {
        indices,
        distinct,
        times,
        width: s.width,
        height: s.height,
        h: size[0],
        w: size[1],
    })
}

/// One pair of frames ready for the tower.
///
/// Upstream: `video.zig:133  pub const Pair`.
#[derive(Clone, Debug, PartialEq)]
pub struct Pair {
    pub pixels: Vec<f32>,
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
    pub hash: u64,
}

/// Upstream: `video.zig:134  pub const Prepared`.
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub groups: Vec<Pair>,
    pub times: Vec<f64>,
}

/// `s` decoded, resized as it decodes, then normalized and cut into pairs.
///
/// Upstream: `video.zig:137  pub fn prepare`.
///
/// # Errors
/// As [`plan`], the decoder's error, or [`Error::BadVideo`] when the decoder
/// returns another frame count.
pub fn prepare(s: &Source<'_>, c: &Config, max_tokens: u32, most: u32) -> Result<Prepared, Error> {
    let p = plan(s, c, max_tokens, most)?;
    let mut frames = vec![0u8; p.distinct.len() * p.frame_bytes()];
    let mut sink = Sink {
        plan: &p,
        frames: &mut frames,
        got: 0,
    };
    (s.decode)(&p.distinct, &mut sink)?;
    if sink.got != p.distinct.len() {
        return Err(Error::BadVideo);
    }
    let groups = patchify(&p, &frames, c)?;
    Ok(Prepared {
        groups,
        times: p.times,
    })
}

/// Each pair's patches in merge order, `[channel, frame, y, x]`, normalized
/// by the fused rescale; odd last frame twice.
///
/// Upstream: `video.zig:149  pub fn patchify`.
///
/// # Errors
/// [`Error::BadVideo`] if a sampled index is missing from the plan's distinct
/// frames (upstream's `.?` panic).
pub fn patchify(p: &Plan, frames: &[u8], c: &Config) -> Result<Vec<Pair>, Error> {
    let patch = c.patch as usize;
    let merge = c.merge as usize;
    let temporal = c.temporal as usize;
    let gh = (p.h / c.patch) as usize;
    let gw = (p.w / c.patch) as usize;
    let width = c.patch_width() as usize;
    // the fast processors' fused rescale
    let lut = picture_normalize::table(Mode::Fused, c.rescale, c.mean, c.std);
    let frame_bytes = p.frame_bytes();
    let p_w = p.w as usize;
    let mut out = Vec::with_capacity(p.pairs());
    for g in 0..p.pairs() {
        // each of the pair's frames' place among the decoded ones
        let mut slot = [0usize; 2];
        for (t, s) in slot.iter_mut().enumerate() {
            let at = p.indices[(2 * g + t).min(p.indices.len() - 1)];
            *s = p
                .distinct
                .iter()
                .position(|&i| i == at)
                .ok_or(Error::BadVideo)?;
        }
        let mut px = vec![0f32; gh * gw * width];
        let mut row: usize = 0;
        for wy in 0..gh / merge {
            for wx in 0..gw / merge {
                for my in 0..merge {
                    for mx in 0..merge {
                        let dst = &mut px[row * width..][..width];
                        for ch in 0..3 {
                            for t in 0..temporal {
                                let frame = &frames[slot[t.min(1)] * frame_bytes..][..frame_bytes];
                                for dy in 0..patch {
                                    for dx in 0..patch {
                                        let y = (wy * merge + my) * patch + dy;
                                        let x = (wx * merge + mx) * patch + dx;
                                        dst[((ch * temporal + t) * patch + dy) * patch + dx] =
                                            lut[ch][frame[(y * p_w + x) * 3 + ch] as usize];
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
            picture_identity::of_bytes(0x9e1d, &f32_bytes(&px)),
            [gh as u32, gw as u32],
        );
        out.push(Pair {
            pixels: px,
            gh: gh as u32,
            gw: gw as u32,
            tokens: (gh * gw / (merge * merge)) as u32,
            hash: id,
        });
    }
    Ok(out)
}

/// Native-endian bytes of an f32 slice, as Zig's `std.mem.sliceAsBytes`
/// yields without an `unsafe` reinterpretation.
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `video.zig:180  test "sampling: two frames a second over the
    /// clip, at least four, the last frame last"`.
    #[test]
    fn sampling_two_frames_a_second_at_least_four_last_frame_last() {
        let decode = |_: &[u32], _: &mut Sink<'_>| Ok(());
        let ten = Source {
            frames: 300,
            rate_num: 30,
            rate_den: 1,
            width: 64,
            height: 64,
            decode: &decode,
        };
        let s = sample(&ten, 768).expect("sampled");
        assert_eq!(20, s.len());
        assert_eq!(0, s[0]);
        assert_eq!(299, s[19]);
        assert_eq!(16, s[1]); // 15.736 rounds up
        let one = Source {
            frames: 30,
            rate_num: 30,
            rate_den: 1,
            width: 64,
            height: 64,
            decode: &decode,
        };
        let f = sample(&one, 768).expect("sampled");
        assert_eq!(&[0, 10, 19, 29], f.as_slice()); // 9.67, 19.33 round to nearest
    }

    /// Upstream: `video.zig:199  test "smart_resize keeps the clip's pixels
    /// inside the bounds, in multiples of the factor"`.
    #[test]
    fn smart_resize_keeps_pixels_inside_bounds_in_factor_multiples() {
        assert_eq!(
            [352, 640],
            smart_resize(20, 360, 640, 32, 2, 65536, 16777216).expect("resized")
        );
        // 20 x 1088 x 1920 is past the bound
        let big = smart_resize(20, 1080, 1920, 32, 2, 65536, 16777216).expect("resized");
        assert!(
            20 * u64::from(big[0]) * u64::from(big[1]) <= 16777216
                && big[0] % 32 == 0
                && big[1] % 32 == 0
        );
        assert_eq!(
            Err(Error::VideoTooShort),
            smart_resize(1, 64, 64, 32, 2, 1, 1 << 30)
        );
    }

    fn sample_config() -> Config {
        Config {
            depth: 27,
            hidden: 1152,
            heads: 16,
            intermediate: 4304,
            out_hidden: 5120,
            patch: 2,
            temporal: 2,
            merge: 2,
            positions: 2304,
            image_token: 248056,
            vision_start: 248053,
            vision_end: 248054,
            video_token: Some(248057),
            min_pixels: 16,
            max_pixels: 1024,
            rescale: 1.0 / 255.0,
            mean: [0.5; 3],
            std: [0.5; 3],
            deepstack: [0; crate::qwen_vl::config::MAX_DEEPSTACK],
            deepstack_len: 0,
        }
    }

    /// Port-added: the plan keeps repeats in `indices`, decodes distinct
    /// frames once, pairs timestamps by mean, and `prepare` decodes, resizes
    /// and cuts both pairs with the upstream patch layout and fused table.
    #[test]
    fn plan_prepare_and_patchify_layout() {
        let c = sample_config();
        let decode = |indices: &[u32], sink: &mut Sink<'_>| {
            let mut rgb = [0u8; 4 * 4 * 3];
            for (k, &idx) in indices.iter().enumerate() {
                for (i, px) in rgb.iter_mut().enumerate() {
                    *px = (idx as usize * 16 + i) as u8;
                }
                sink.take(k, &rgb, 4, 4, 4 * 3)?;
            }
            Ok(())
        };
        let s = Source {
            frames: 4,
            rate_num: 2,
            rate_den: 1,
            width: 4,
            height: 4,
            decode: &decode,
        };
        let p = plan(&s, &c, 100, 768).expect("planned");
        assert_eq!(&[0, 1, 2, 3], p.indices.as_slice());
        assert_eq!(&[0, 1, 2, 3], p.distinct.as_slice());
        assert_eq!(&[0.25, 1.25], p.times.as_slice());
        assert_eq!((4, 4, 4, 4), (p.width, p.height, p.h, p.w));
        assert_eq!(2, p.pairs());

        let prepared = prepare(&s, &c, 100, 768).expect("prepared");
        assert_eq!(p.times, prepared.times);
        assert_eq!(2, prepared.groups.len());
        let width = c.patch_width() as usize;
        for (g, pair) in prepared.groups.iter().enumerate() {
            assert_eq!((2, 2, 1), (pair.gh, pair.gw, pair.tokens));
            assert_eq!(4 * width, pair.pixels.len());
            // one merge block of four patches, each [c, t, y, x]
            let first_frame = 2 * g;
            let second_frame = first_frame + 1;
            let lut = picture_normalize::table(Mode::Fused, c.rescale, c.mean, c.std);
            for patch_i in 0..4usize {
                let py = (patch_i / 2) * 2;
                let px = (patch_i % 2) * 2;
                let base = patch_i * width;
                for (ch, channel_lut) in lut.iter().enumerate() {
                    for t in 0..2 {
                        let frame_idx = if t == 0 { first_frame } else { second_frame };
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let src_y = py + dy;
                                let src_x = px + dx;
                                let off = (src_y * 4 + src_x) * 3 + ch;
                                let v = (frame_idx * 16 + off) as u8;
                                let at = base + ((ch * 2 + t) * 2 + dy) * 2 + dx;
                                assert_eq!(pair.pixels[at], channel_lut[v as usize]);
                            }
                        }
                    }
                }
            }
            assert_eq!(
                pair.hash,
                picture_identity::with_grid(
                    picture_identity::of_bytes(0x9e1d, &f32_bytes(&pair.pixels)),
                    [2, 2]
                )
            );
        }
    }

    /// Port-added: short/empty sources, zero rates, the `most` cap, the
    /// round-half-to-even ties, and the aspect/short refusals of
    /// `smart_resize`.
    #[test]
    fn sampling_and_resize_refusals_and_even_rounding() {
        let decode = |_: &[u32], _: &mut Sink<'_>| Ok(());
        let src = |frames, rate_num, rate_den| Source {
            frames,
            rate_num,
            rate_den,
            width: 64,
            height: 64,
            decode: &decode,
        };
        assert_eq!(Err(Error::VideoTooShort), sample(&src(0, 30, 1), 768));
        assert_eq!(Err(Error::VideoTooShort), sample(&src(30, 0, 1), 768));
        assert_eq!(Err(Error::VideoTooShort), sample(&src(30, 30, 0), 768));
        assert_eq!(Err(Error::VideoTooShort), sample(&src(1, 30, 1), 768));
        assert_eq!(Err(Error::VideoTooShort), sample(&src(30, 30, 1), 1));
        // most caps the sampled count: 4 frames at 0, 10, 19, 29
        assert_eq!(
            &[0, 10, 19, 29],
            sample(&src(30, 30, 1), 4).expect("capped").as_slice()
        );
        // halves go to even: 2.5 -> 2, 3.5 -> 4, -2.5 -> -2, -3.5 -> -4
        assert_eq!(
            [2.0, 4.0, -2.0, -4.0].map(round_even),
            [2.0, 4.0, -2.0, -4.0]
        );
        assert_eq!(round_even(0.5), 0.0);
        assert_eq!(round_even(1.5), 2.0);
        // fewer frames than temporal, and the 200:1 aspect bound
        assert_eq!(
            Err(Error::VideoTooShort),
            smart_resize(1, 64, 64, 32, 2, 1, 1 << 30)
        );
        assert_eq!(
            Err(Error::VideoTooLarge),
            smart_resize(2, 64, 64 * 201, 1, 2, 1, 1 << 30)
        );
    }

    /// Port-added: decoder size/order refusals and prepare's frame-count check.
    #[test]
    fn sink_and_prepare_refuse_bad_frames() {
        let c = sample_config();
        let p = Plan {
            indices: vec![0, 1],
            distinct: vec![0, 1],
            times: vec![0.25],
            width: 4,
            height: 4,
            h: 4,
            w: 4,
        };
        let mut frames = vec![0u8; 2 * p.frame_bytes()];
        let mut sink = Sink {
            plan: &p,
            frames: &mut frames,
            got: 0,
        };
        let rgb = [0u8; 4 * 4 * 3];
        assert_eq!(
            Err(Error::BadVideo),
            sink.take(1, &rgb, 4, 4, 12) // out of order
        );
        assert_eq!(Err(Error::BadVideo), sink.take(0, &rgb, 2, 4, 12));
        assert_eq!(Err(Error::BadVideo), sink.take(0, &rgb, 4, 2, 12));
        assert_eq!(Ok(()), sink.take(0, &rgb, 4, 4, 12));
        assert_eq!(Err(Error::BadVideo), sink.take(0, &rgb, 4, 4, 12)); // repeat
        assert_eq!(Ok(()), sink.take(1, &rgb, 4, 4, 12));
        assert_eq!(
            Err(Error::VideoTooShort),
            prepare(
                &Source {
                    frames: 0,
                    rate_num: 2,
                    rate_den: 1,
                    width: 4,
                    height: 4,
                    decode: &|_, _| Ok(()),
                },
                &c,
                100,
                768
            )
        );
    }
}
