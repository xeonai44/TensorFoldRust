//! 8-bit RGB resizes, width first: Keys' cubic (a = -0.5), Pillow's triangle
//! or Lanczos-3 (RGBA too), wider shrinking.
//!
//! Port of `zig/src/core/picture/resample.zig` (456 lines). The allocator
//! parameters become owning `Vec`s.

/// Where the fixed-point weights keep their fraction bits.
///
/// Upstream: `resample.zig:6  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Pillow's `Image.resize(BICUBIC)`: 22 bits.
    Pillow,
    /// torch's antialiased uint8 bicubic: int16 weights at the most bits (at
    /// most 22) the largest allows.
    Torch,
}

/// The kernel: Keys' cubic, the triangle of Pillow's BILINEAR (Step3-VL), or
/// Pillow's LANCZOS (MiniMax-H3-Image).
///
/// Upstream: `resample.zig:11  pub const Filter`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Bicubic,
    Bilinear,
    Lanczos,
}

impl Filter {
    fn support(self) -> f64 {
        match self {
            Filter::Bicubic => 2.0,
            Filter::Bilinear => 1.0,
            Filter::Lanczos => 3.0,
        }
    }

    fn at(self, x: f64) -> f64 {
        match self {
            Filter::Bicubic => cubic(x),
            Filter::Bilinear => {
                if x.abs() < 1.0 {
                    1.0 - x.abs()
                } else {
                    0.0
                }
            }
            Filter::Lanczos => {
                if x.abs() < 3.0 {
                    sinc(x) * sinc(x / 3.0)
                } else {
                    0.0
                }
            }
        }
    }
}

/// sin(pi x) / (pi x), and 1 at 0.
///
/// Upstream: `resample.zig:36  fn sinc`.
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let t = x * std::f64::consts::PI;
    t.sin() / t
}

/// Pixel rows `stride` bytes apart, `channels` bytes a pixel (3 RGB, or 4
/// RGBA with each channel alike).
///
/// Upstream: `resample.zig:44  pub const View`.
#[derive(Clone, Copy, Debug)]
pub struct View<'p> {
    pub pixels: &'p [u8],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub channels: usize,
}

impl<'p> View<'p> {
    /// A three-channel view of packed rows.
    ///
    /// Upstream: `resample.zig:50  pub fn of`.
    pub fn of(pixels: &'p [u8], width: usize, height: usize) -> View<'p> {
        View {
            pixels,
            width,
            height,
            stride: width * 3,
            channels: 3,
        }
    }

    /// A view of `channels` bytes a pixel.
    ///
    /// Upstream: `resample.zig:55  pub fn ofChannels`.
    pub fn of_channels(pixels: &'p [u8], width: usize, height: usize, channels: usize) -> View<'p> {
        View {
            pixels,
            width,
            height,
            stride: width * channels,
            channels,
        }
    }
}

/// `src` resized to `w` x `h` (bicubic) in a new buffer.
///
/// Upstream: `resample.zig:61  pub fn resize`.
pub fn resize(kind: Kind, src: View<'_>, w: usize, h: usize) -> Vec<u8> {
    resize_with(kind, Filter::Bicubic, src, w, h)
}

/// `resize` with `filter`'s kernel.
///
/// Upstream: `resample.zig:66  pub fn resizeWith`.
pub fn resize_with(kind: Kind, filter: Filter, src: View<'_>, w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * src.channels];
    into_with(kind, filter, src, w, h, &mut out);
    out
}

/// `src` resized to `w` x `h` (bicubic) into `out` (packed rows); a pass
/// keeping its size is skipped: equal sizes copy.
///
/// Upstream: `resample.zig:74  pub fn into`.
pub fn into(kind: Kind, src: View<'_>, w: usize, h: usize, out: &mut [u8]) {
    into_with(kind, Filter::Bicubic, src, w, h, out);
}

/// The width pass: `src` rows to `dst` rows of `w` pixels.
fn width_pass(kind: Kind, filter: Filter, src: View<'_>, w: usize, dst: &mut [u8]) {
    let ch = src.channels;
    let taps = Taps::init(kind, filter, src.width, w);
    for y in 0..src.height {
        let row = &src.pixels[y * src.stride..][..src.width * ch];
        let to = &mut dst[y * w * ch..][..w * ch];
        for x in 0..w {
            let (first, k) = taps.at(x);
            for c in 0..ch {
                let mut acc = taps.half();
                for (j, &kv) in k.iter().enumerate() {
                    acc += i64::from(row[(first + j) * ch + c]) * i64::from(kv);
                }
                to[x * ch + c] = taps.round(acc);
            }
        }
    }
}

/// The height pass: `src` rows to `out` rows of `w` pixels.
fn height_pass(kind: Kind, filter: Filter, src: View<'_>, w: usize, h: usize, out: &mut [u8]) {
    let ch = src.channels;
    let taps = Taps::init(kind, filter, src.height, h);
    for y in 0..h {
        let (first, k) = taps.at(y);
        let to = &mut out[y * w * ch..][..w * ch];
        for (i, o) in to.iter_mut().enumerate() {
            let mut acc = taps.half();
            for (j, &kv) in k.iter().enumerate() {
                acc += i64::from(src.pixels[(first + j) * src.stride + i]) * i64::from(kv);
            }
            *o = taps.round(acc);
        }
    }
}

/// `into` with `filter`'s kernel.
///
/// Upstream: `resample.zig:79  pub fn intoWith`.
pub fn into_with(kind: Kind, filter: Filter, src: View<'_>, w: usize, h: usize, out: &mut [u8]) {
    let ch = src.channels;
    assert_eq!(out.len(), w * h * ch);
    if w == src.width {
        if h == src.height {
            for y in 0..h {
                out[y * w * ch..][..w * ch]
                    .copy_from_slice(&src.pixels[y * src.stride..][..w * ch]);
            }
        } else {
            height_pass(kind, filter, src, w, h, out);
        }
        return;
    }
    if h == src.height {
        width_pass(kind, filter, src, w, out);
        return;
    }
    let mut wide = vec![0u8; w * src.height * ch];
    width_pass(kind, filter, src, w, &mut wide);
    let mid = View::of_channels(&wide, w, src.height, ch);
    height_pass(kind, filter, mid, w, h, out);
}

/// Keys' cubic convolution kernel at a = -0.5, by Horner's rule (the one
/// value both libraries compute).
///
/// Upstream: `resample.zig:124  fn cubic`.
fn cubic(x0: f64) -> f64 {
    let a = -0.5;
    let x = x0.abs();
    if x < 1.0 {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    }
    if x < 2.0 {
        return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    }
    0.0
}

/// Each destination index's first source index and its normalized weights,
/// before any rounding to fixed point.
///
/// Upstream: `resample.zig:139  pub const Weights`.
#[derive(Clone, Debug, PartialEq)]
pub struct Weights {
    first: Vec<usize>,
    count: Vec<usize>,
    /// `size` slots a destination index, the first `count` in use.
    real: Vec<f64>,
    size: usize,
}

impl Weights {
    /// One axis's weights from its sizes: torch's antialiased float resize
    /// reads them as they are.
    ///
    /// Upstream: `resample.zig:140  pub fn init`.
    pub fn init(filter: Filter, in_: usize, out: usize) -> Weights {
        let scale = in_ as f64 / out as f64;
        // Shrinking widens the kernel by the factor: the antialiased form.
        let stretch = scale.max(1.0);
        let support = filter.support() * stretch;
        // Both libraries scale by the reciprocal.
        let inv = 1.0 / stretch;
        let size = support.ceil() as usize * 2 + 1;
        let mut first = vec![0usize; out];
        let mut count = vec![0usize; out];
        let mut real = vec![0f64; out * size];
        for i in 0..out {
            let center = (i as f64 + 0.5) * scale;
            let lo = (center - support + 0.5).max(0.0) as usize;
            let hi = ((center + support + 0.5) as usize).min(in_);
            first[i] = lo;
            count[i] = hi.saturating_sub(lo).min(size);
            let k = &mut real[i * size..][..count[i]];
            let mut total = 0.0;
            for (j, v) in k.iter_mut().enumerate() {
                *v = filter.at(((lo + j) as f64 - center + 0.5) * inv);
                total += *v;
            }
            if total != 0.0 {
                for v in k.iter_mut() {
                    *v /= total;
                }
            }
        }
        Weights {
            first,
            count,
            real,
            size,
        }
    }

    /// The first source index and the weights of a destination index.
    ///
    /// Upstream: `resample.zig:177  pub fn at`.
    pub fn at(&self, i: usize) -> (usize, &[f64]) {
        (self.first[i], &self.real[i * self.size..][..self.count[i]])
    }
}

/// Each destination index's first source index and fixed-point weights, from
/// one axis's sizes.
///
/// Upstream: `resample.zig:186  const Taps`.
#[derive(Clone, Debug)]
struct Taps {
    first: Vec<usize>,
    count: Vec<usize>,
    /// `size` slots a destination index, the first `count` in use.
    weights: Vec<i32>,
    size: usize,
    bits: u32,
}

impl Taps {
    fn init(kind: Kind, filter: Filter, in_: usize, out: usize) -> Taps {
        let f = Weights::init(filter, in_, out);
        let mut most: f64 = 0.0;
        for &v in &f.real {
            most = most.max(v.abs());
        }
        let bits: u32 = match kind {
            Kind::Pillow => 22,
            Kind::Torch => {
                let mut b: u32 = 0;
                while b < 22 && ((0.5 + most * ((2u32 << b) as f64)) as i64) < (1 << 15) {
                    b += 1;
                }
                b
            }
        };
        let one = (1u32 << bits) as f64;
        let weights: Vec<i32> = f
            .real
            .iter()
            .map(|&v| {
                (if v < 0.0 {
                    -0.5 + v * one
                } else {
                    0.5 + v * one
                }) as i32
            })
            .collect();
        Taps {
            first: f.first,
            count: f.count,
            weights,
            size: f.size,
            bits,
        }
    }

    fn at(&self, i: usize) -> (usize, &[i32]) {
        (
            self.first[i],
            &self.weights[i * self.size..][..self.count[i]],
        )
    }

    fn half(&self) -> i64 {
        if self.bits == 0 {
            0
        } else {
            1i64 << (self.bits - 1)
        }
    }

    fn round(&self, acc: i64) -> u8 {
        (acc >> self.bits).clamp(0, 255) as u8
    }
}

/// torch's antialiased bicubic on float samples, sums fused as its arm64
/// build fuses them: RGB to f32 `[3][h][w]`.
///
/// Upstream: `resample.zig:235  pub fn bicubicPlanes`.
pub fn bicubic_planes(src: View<'_>, w: usize, h: usize, out: &mut [f32]) {
    assert!(src.channels == 3 && out.len() == 3 * w * h);
    let width_pass = |dst: &mut [f32]| {
        let taps = FloatTaps::init(src.width, w);
        for y in 0..src.height {
            let row = &src.pixels[y * src.stride..][..src.width * 3];
            for x in 0..w {
                let (first, k) = taps.at(x);
                for c in 0..3 {
                    // A window always holds a sample.
                    let mut acc = sample(row[first * 3 + c]) * k[0];
                    for (j, &kv) in k[1..].iter().enumerate() {
                        acc = sample(row[(first + 1 + j) * 3 + c]).mul_add(kv, acc);
                    }
                    dst[(c * src.height + y) * w + x] = acc;
                }
            }
        }
    };
    let height_pass = |mid: &[f32], dst: &mut [f32]| {
        let taps = FloatTaps::init(src.height, h);
        for c in 0..3 {
            for y in 0..h {
                let (first, k) = taps.at(y);
                let plane = &mid[c * src.height * w..][..src.height * w];
                for (x, o) in dst[(c * h + y) * w..][..w].iter_mut().enumerate() {
                    let mut acc = plane[first * w + x] * k[0];
                    for (j, &kv) in k[1..].iter().enumerate() {
                        acc = plane[(first + 1 + j) * w + x].mul_add(kv, acc);
                    }
                    *o = acc;
                }
            }
        }
    };
    if w != src.width {
        let mut mid = vec![0f32; 3 * src.height * w];
        width_pass(&mut mid);
        if h == src.height {
            out.copy_from_slice(&mid);
        } else {
            height_pass(&mid, out);
        }
    } else if h == src.height {
        for y in 0..src.height {
            for x in 0..w {
                for c in 0..3 {
                    out[(c * src.height + y) * w + x] =
                        sample(src.pixels[y * src.stride + x * 3 + c]);
                }
            }
        }
    } else {
        let mut mid = vec![0f32; 3 * src.height * w];
        for y in 0..src.height {
            for x in 0..w {
                for c in 0..3 {
                    mid[(c * src.height + y) * w + x] =
                        sample(src.pixels[y * src.stride + x * 3 + c]);
                }
            }
        }
        height_pass(&mid, out);
    }
}

/// One byte as a float sample.
fn sample(v: u8) -> f32 {
    f32::from(v)
}

/// Keys' kernel at a = -0.5 in float32 with fused multiply-adds, as the
/// float path's arm64 build weighs a tap.
///
/// Upstream: `resample.zig:275  fn cubic32`.
fn cubic32(x0: f32) -> f32 {
    let a: f32 = -0.5;
    let x = x0.abs();
    if x < 1.0 {
        return ((a + 2.0).mul_add(x, -(a + 3.0)) * x).mul_add(x, 1.0);
    }
    if x < 2.0 {
        return (a.mul_add(x, -5.0 * a).mul_add(x, 8.0 * a)).mul_add(x, -4.0 * a);
    }
    0.0
}

/// One axis's float taps: a window widened by the shrink factor, centre and
/// offsets in float32, weights summing to one.
///
/// Upstream: `resample.zig:287  const FloatTaps`.
#[derive(Clone, Debug)]
struct FloatTaps {
    first: Vec<usize>,
    count: Vec<usize>,
    weights: Vec<f32>,
    size: usize,
}

impl FloatTaps {
    fn init(in_: usize, out: usize) -> FloatTaps {
        let scale = in_ as f32 / out as f32;
        let support: f32 = if scale >= 1.0 { 2.0 * scale } else { 2.0 };
        let inv: f32 = if scale >= 1.0 {
            (1.0 / f64::from(scale)) as f32
        } else {
            1.0
        };
        let size = support.ceil() as usize * 2 + 1;
        let mut first = vec![0usize; out];
        let mut count = vec![0usize; out];
        let mut weights = vec![0f32; out * size];
        for i in 0..out {
            let center: f32 = (f64::from(scale) * (i as f64 + 0.5)) as f32;
            let lo_at = f64::from(center - support) + 0.5;
            let lo: usize = if lo_at > 0.0 { lo_at as usize } else { 0 };
            let hi = ((f64::from(center + support) + 0.5) as usize).min(in_);
            first[i] = lo;
            count[i] = hi.saturating_sub(lo).min(size);
            let k = &mut weights[i * size..][..count[i]];
            let mut total: f32 = 0.0;
            for (j, v) in k.iter_mut().enumerate() {
                let d = (lo + j) as f32 - center;
                *v = cubic32(((f64::from(d) + 0.5) * f64::from(inv)) as f32);
                total += *v;
            }
            if total != 0.0 {
                for v in k.iter_mut() {
                    *v /= total;
                }
            }
        }
        FloatTaps {
            first,
            count,
            weights,
            size,
        }
    }

    fn at(&self, i: usize) -> (usize, &[f32]) {
        (
            self.first[i],
            &self.weights[i * self.size..][..self.count[i]],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// Upstream: `resample.zig:333  test "a flat picture stays flat at every
    /// size, both kinds"`.
    #[test]
    fn a_flat_picture_stays_flat_at_every_size() {
        let px = vec![200u8; 7 * 5 * 3];
        for kind in [Kind::Pillow, Kind::Torch] {
            for (w, h) in [(13usize, 3usize), (2, 9), (7, 5), (1, 1)] {
                let out = resize(kind, View::of(&px, 7, 5), w, h);
                assert!(out.iter().all(|&v| v == 200), "{kind:?} {w}x{h}");
            }
        }
    }

    /// Upstream: `resample.zig:345  test "a kept size copies, and strided
    /// rows read only their pixels"`.
    #[test]
    fn a_kept_size_copies_and_strided_rows_read_only_their_pixels() {
        let mut px = [0u8; 2 * 8 * 3];
        for (i, v) in px.iter_mut().enumerate() {
            *v = i as u8;
        }
        let view = View {
            pixels: &px,
            width: 2,
            height: 2,
            stride: 8 * 3,
            channels: 3,
        };
        let same = resize(Kind::Pillow, view, 2, 2);
        assert_eq!(&same[..6], &px[..6]);
        assert_eq!(&same[6..12], &px[24..30]);
    }

    /// Upstream: `resample.zig:356  test "torch's weights keep the largest
    /// under 2^15 at the most fraction bits"`.
    #[test]
    fn torch_weights_keep_the_largest_under_2_15() {
        for (in_, out) in [(10usize, 3usize), (3, 10), (1280, 512), (900, 32)] {
            let t = Taps::init(Kind::Torch, Filter::Bicubic, in_, out);
            let most = t.weights.iter().map(|w| w.abs()).max().unwrap_or(0);
            assert!(most < 1 << 15 && t.bits <= 22, "{in_} {out}");
            if t.bits < 22 {
                assert!(most >= 1 << 14, "{in_} {out}");
            }
        }
    }

    /// Upstream: `resample.zig:368  test "bilinear matches Pillow 12.3's
    /// Image.resize(BILINEAR), shrinking and enlarging"`.
    #[test]
    fn bilinear_matches_pillow() {
        let mut px = [0u8; 7 * 5 * 3];
        for (i, p) in px.iter_mut().enumerate() {
            *p = ((i * 37 + 11) % 256) as u8;
        }
        let small = resize_with(Kind::Pillow, Filter::Bilinear, View::of(&px, 7, 5), 3, 2);
        assert_eq!(
            small.as_slice(),
            &[
                113, 97, 134, 154, 131, 111, 134, 169, 128, 93, 115, 152, 131, 108, 129, 152, 149,
                83
            ]
        );
        let big = resize_with(
            Kind::Pillow,
            Filter::Bilinear,
            View::of(&px[..4 * 2 * 3], 4, 2),
            6,
            3,
        );
        assert_eq!(
            big.as_slice(),
            &[
                11, 48, 85, 67, 104, 141, 141, 135, 172, 214, 38, 75, 161, 70, 107, 88, 125, 162,
                105, 142, 51, 97, 134, 107, 107, 123, 160, 180, 111, 148, 127, 100, 137, 54, 91,
                128, 199, 236, 17, 127, 164, 73, 73, 110, 147, 146, 183, 220, 93, 130, 167, 20, 57,
                94,
            ]
        );
    }

    /// Upstream: `resample.zig:384  test "lanczos: sinc(x) sinc(x / 3) within
    /// 3, normalized taps, flat stays flat, ringing clamped"`.
    #[test]
    fn lanczos_properties_hold() {
        assert_eq!(Filter::Lanczos.at(0.0), 1.0);
        for x in [1.0, 2.0, -1.0, -2.0] {
            assert!(approx(Filter::Lanczos.at(x), 0.0, 1e-16));
        }
        assert!(approx(
            Filter::Lanczos.at(0.5),
            6.0 / (std::f64::consts::PI * std::f64::consts::PI),
            1e-15
        ));
        assert_eq!(Filter::Lanczos.at(3.0), 0.0);
        assert!(Filter::Lanczos.at(1.5) < 0.0);
        for (in_, out) in [(2720usize, 1280usize), (1536, 720), (7, 13)] {
            let w = Weights::init(Filter::Lanczos, in_, out);
            for i in 0..out {
                let total: f64 = w.at(i).1.iter().sum();
                assert!(approx(total, 1.0, 1e-12), "{in_} {out} {i}");
            }
        }
        let px = vec![77u8; 9 * 4 * 3];
        for (w, h) in [(4usize, 2usize), (20, 9), (9, 4)] {
            let out = resize_with(Kind::Pillow, Filter::Lanczos, View::of(&px, 9, 4), w, h);
            assert!(out.iter().all(|&v| v == 77));
        }
        // A hard edge enlarged rings past 0 and 255, and both passes clamp.
        let edge = [0u8, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255];
        let up = resize_with(Kind::Pillow, Filter::Lanczos, View::of(&edge, 4, 1), 16, 1);
        for i in 0..16 {
            assert_eq!(up[3 * i] as usize + up[3 * (15 - i)] as usize, 255);
        }
        assert_eq!(*up[3 * 2..3 * 6].iter().min().unwrap(), 0);
        assert_eq!(*up[3 * 10..3 * 14].iter().max().unwrap(), 255);
        assert!(up[3] > 0 && up[3 * 14] < 255);
    }

    /// Upstream: `resample.zig:418  test "lanczos matches Pillow 13's
    /// Image.resize(LANCZOS): shrinking, enlarging, both at once, and a
    /// canvas's ratio"`.
    #[test]
    fn lanczos_matches_pillow() {
        let mut px = [0u8; 7 * 5 * 3];
        for (i, p) in px.iter_mut().enumerate() {
            *p = ((i * 37 + 11) % 256) as u8;
        }
        let small = resize_with(Kind::Pillow, Filter::Lanczos, View::of(&px, 7, 5), 3, 2);
        assert_eq!(
            small.as_slice(),
            &[
                109, 85, 138, 172, 134, 98, 125, 180, 133, 84, 120, 157, 134, 96, 131, 160, 155, 75
            ]
        );
        let big = resize_with(
            Kind::Pillow,
            Filter::Lanczos,
            View::of(&px[..4 * 2 * 3], 4, 2),
            6,
            3,
        );
        assert_eq!(
            big.as_slice(),
            &[
                0, 7, 79, 38, 110, 164, 167, 153, 187, 249, 5, 40, 170, 48, 86, 79, 151, 188, 110,
                144, 41, 83, 136, 103, 107, 122, 173, 200, 112, 154, 131, 98, 132, 37, 90, 127,
                242, 255, 2, 128, 161, 41, 47, 90, 158, 150, 218, 255, 92, 147, 177, 0, 28, 65,
            ]
        );
        let both = resize_with(Kind::Pillow, Filter::Lanczos, View::of(&px, 7, 5), 4, 9);
        assert_eq!(
            both.as_slice(),
            &[
                67, 94, 129, 182, 75, 120, 128, 173, 67, 119, 154, 176, 70, 97, 132, 183, 78, 123,
                131, 174, 68, 122, 157, 194, 76, 103, 138, 188, 84, 129, 137, 179, 74, 128, 163,
                198, 83, 109, 144, 212, 89, 132, 142, 203, 89, 134, 170, 133, 86, 113, 148, 201,
                94, 134, 147, 192, 103, 138, 173, 59, 85, 116, 152, 125, 103, 138, 156, 116, 109,
                141, 172, 48, 86, 121, 158, 59, 113, 144, 166, 50, 113, 146, 173, 72, 91, 127, 164,
                63, 119, 150, 172, 54, 119, 152, 178, 77, 95, 130, 167, 81, 120, 153, 173, 72, 122,
                155, 182, 78,
            ]
        );
        // 1280 x 720 drawn on 2720 x 1536 scales by 0.4706 and 0.4688: here
        // 170 x 96 to 80 x 45, its bytes' FNV-1a.
        let (w, h) = (170usize, 96usize);
        let mut pic = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    pic[(y * w + x) * 3 + c] =
                        ((x * 13 + y * 7 + c * 91 + (x * y) % 29) % 256) as u8;
                }
            }
        }
        let out = resize_with(Kind::Pillow, Filter::Lanczos, View::of(&pic, w, h), 80, 45);
        let mut f: u64 = 0xcbf29ce484222325;
        for &b in &out {
            f = (f ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
        assert_eq!(f, 0x06d024b99dfb8c23);
    }
}
