//! Image geometry and layout as DeepSeek's `image_processor.py` has them:
//! resize plan, patches, span layout.
//!
//! Port of `zig/src/families/deepseek_v41/metal/vision_prep.zig` (166 lines);
//! all four inline tests (`:134`, `:141`, `:153`, `:162`) are mirrored.
//! Labelled adaptations: `std.hash.Wyhash` is `tensorfold_core::wyhash`, the
//! config is the small [`crate::vision::Config`] host subset, and the allocator
//! parameters are Rust slices/Vecs.

use tensorfold_core::wyhash::Wyhash;

use crate::vision;

/// The first virtual id of an image position: text ids sit below it, and the
/// Engram hash reads it as dead.
///
/// Upstream: `vision_prep.zig:6  pub const vbase`.
pub const VBASE: u32 = 1 << 24;

/// Whether `id` is an image (virtual) position.
///
/// Upstream: `vision_prep.zig:8  pub fn isVid`.
#[must_use]
pub fn is_vid(id: u32) -> bool {
    id >= VBASE
}

/// What the aligner makes of a patch grid: ceil(patches / ratio) a side.
///
/// Upstream: `vision_prep.zig:13  pub fn llmGrid`.
#[must_use]
pub fn llm_grid(gh: u32, gw: u32, ratio: u32) -> [u32; 2] {
    [gh.div_ceil(ratio), gw.div_ceil(ratio)]
}

/// Tokens of an image's span: start, each row of aligner columns then a
/// newline, end.
///
/// Upstream: `vision_prep.zig:18  pub fn spanTokens`.
#[must_use]
pub fn span_tokens(lh: u32, lw: u32) -> u32 {
    lh * (lw + 1) + 2
}

/// What a span position holds: the start delimiter, an aligner row, a row's
/// newline, or the end delimiter.
///
/// Upstream: `vision_prep.zig:23  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Start,
    Row,
    Newline,
    End,
}

/// Span position `p` of an image whose aligner grid is `lh` x `lw`: its kind
/// and, for a row, its index in reading order.
///
/// Upstream: `vision_prep.zig:26  pub fn kindAt`.
#[must_use]
pub fn kind_at(p: u32, lh: u32, lw: u32) -> (Kind, u32) {
    if p == 0 {
        return (Kind::Start, 0);
    }
    if p == span_tokens(lh, lw) - 1 {
        return (Kind::End, 0);
    }
    let q = p - 1;
    let c = q % (lw + 1);
    if c == lw {
        return (Kind::Newline, 0);
    }
    (Kind::Row, (q / (lw + 1)) * lw + c)
}

/// A virtual id for position `p` of an image: 31 bits of the image's hash,
/// mixed with the position, above `vbase`.
///
/// Upstream: `vision_prep.zig:36  pub fn vid`.
#[must_use]
pub fn vid(hash: u64, p: u32) -> u32 {
    let mut h = Wyhash::init(0x6d6167);
    h.update(&hash.to_ne_bytes());
    h.update(&p.to_ne_bytes());
    let x = h.final_() as u32;
    VBASE + x % (u32::MAX - VBASE)
}

/// The pixel size an image is padded to and its grids.
///
/// Upstream: `vision_prep.zig:45  pub const Plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub height: u32,
    pub width: u32,
    pub vit_h: u32,
    pub vit_w: u32,
    pub llm_h: u32,
    pub llm_w: u32,
}

/// Upstream: `vision_prep.zig:47  fn ceilDiv` (the divisions below are inlined
/// as in the source).
///
/// The largest aspect-preserving pixel size (height, width) whose token grid
/// fits in `max_n`.
///
/// Upstream: `vision_prep.zig:52  fn solve`.
fn solve(height: f64, width: f64, patch: u32, ratio: u32, max_n: u32) -> [u32; 2] {
    let r = height / width;
    let max_w = (f64::from(max_n - 2) / r + 0.25).sqrt() - 0.5;
    let max_h = max_w * r;
    let cell: u32 = patch * ratio;
    if max_w < 1.0 {
        return [(max_n - 2) / 2 * cell, cell];
    }
    if max_h < 1.0 {
        return [cell, (max_n - 3) * cell];
    }
    let c = f64::from(cell);
    let beta = (max_w.floor() * c / width).min(max_h.floor() * c / height);
    let p = f64::from(patch);
    [
        ((height * beta / p).floor() as u32) * patch,
        ((width * beta / p).floor() as u32) * patch,
    ]
}

/// `plan_image_grid`: the pixel size for an image of `width` x `height`, its
/// ViT patch grid and its aligner grid.
///
/// Upstream: `vision_prep.zig:66  pub fn plan`.
#[must_use]
pub fn plan(width_in: u32, height_in: u32, cfg: vision::Config) -> Plan {
    let mut w = f64::from(width_in);
    let mut h = f64::from(height_in);
    if let Some(r) = cfg.max_wh_ratio {
        let r = f64::from(r);
        if w > h * r {
            w = h * r;
        }
    }
    if w * h > 0.0 && w * h < f64::from(cfg.min_pixels) {
        let ratio = (f64::from(cfg.min_pixels) / (w * h)).sqrt();
        w = ((w * ratio) as u64) as f64;
        h = ((h * ratio) as u64) as f64;
    }
    let p = cfg.patch;
    let pf = f64::from(p);
    let mut bw: u32 = (w / pf).ceil() as u32 * p;
    let mut bh: u32 = (h / pf).ceil() as u32 * p;
    let mut g = llm_grid(bh / p, bw / p, cfg.ratio);
    if span_tokens(g[0], g[1]) > cfg.max_tokens {
        let s = solve(h, w, p, cfg.ratio, cfg.max_tokens);
        bh = s[0];
        bw = s[1];
        g = llm_grid(bh / p, bw / p, cfg.ratio);
    }
    Plan {
        height: bh,
        width: bw,
        vit_h: bh / p,
        vit_w: bw / p,
        llm_h: g[0],
        llm_w: g[1],
    }
}

/// Python's `round()`: halves to the even integer.
///
/// Upstream: `vision_prep.zig:91  pub fn roundEven`.
#[must_use]
pub fn round_even(x: f64) -> u32 {
    let f = x.floor();
    let d = x - f;
    let i = f as u32;
    if d > 0.5 {
        return i + 1;
    }
    if d < 0.5 {
        return i;
    }
    if i % 2 == 0 { i } else { i + 1 }
}

/// `ImageOps.contain`'s size: the image fitted inside `bw` x `bh`, aspect
/// kept.
///
/// Upstream: `vision_prep.zig:101  pub fn contain`.
#[must_use]
pub fn contain(w: u32, h: u32, bw: u32, bh: u32) -> [u32; 2] {
    let im = f64::from(w) / f64::from(h);
    let dest = f64::from(bw) / f64::from(bh);
    if im == dest {
        return [bw, bh];
    }
    if im > dest {
        let nh = 1u32.max(round_even(f64::from(h) / f64::from(w) * f64::from(bw)));
        return [bw, if nh != bh { nh } else { bh }];
    }
    let nw = 1u32.max(round_even(f64::from(w) / f64::from(h) * f64::from(bh)));
    [if nw != bw { nw } else { bw }, bh]
}

/// The offset `ImageOps.pad` pastes at along the one axis that is short:
/// `round(gap * 0.5)`.
///
/// Upstream: `vision_prep.zig:114  pub fn padOffset`.
#[must_use]
pub fn pad_offset(gap: u32) -> u32 {
    round_even(f64::from(gap) * 0.5)
}

/// `weights.zig:57  bf16Round`: round fp32 to bf16 bits, NaN canonical.
fn bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    if v.is_nan() {
        return 0x7fc0;
    }
    ((b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1)) >> 16) as u16
}

/// The fp32 value of bf16 bits.
fn bf16_value(v: f32) -> f32 {
    f32::from_bits(u32::from(bf16_bits(v)) << 16)
}

/// The ViT's patches `[n_h * n_w][3 * p * p]` of RGB bytes: `(v / 255 - 0.5)
/// / 0.5` in fp32, rounded to bf16.
///
/// Upstream: `vision_prep.zig:123  pub fn patches`.
///
/// # Panics
/// When `rgb.len() != height * width * 3` or `out.len() != nh * nw * 3 * p *
/// p`.
pub fn patches(rgb: &[u8], height: u32, width: u32, p: u32, out: &mut [f32]) {
    let nh = height / p;
    let nw = width / p;
    let p_usize = p as usize;
    assert_eq!(
        rgb.len(),
        height as usize * width as usize * 3,
        "rgb byte count"
    );
    assert_eq!(
        out.len(),
        nh as usize * nw as usize * 3 * p_usize * p_usize,
        "patch value count"
    );
    let pixel = |by: u32, bx: u32, c: u32, y: u32, x: u32| -> usize {
        (((by * p + y) * width + bx * p + x) * 3 + c) as usize
    };
    for by in 0..nh {
        for bx in 0..nw {
            for c in 0..3 {
                for y in 0..p {
                    for x in 0..p {
                        let v = f32::from(rgb[pixel(by, bx, c, y, x)]);
                        let t = ((v / 255.0) - 0.5) / 0.5;
                        let at = (((by * nw + bx) * 3 + c) * p * p + y * p + x) as usize;
                        out[at] = bf16_value(t);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `vision_prep.zig:134  test "the span's layout: start, rows with
    /// a newline each, end"`.
    #[test]
    fn the_spans_layout_start_rows_with_a_newline_each_end() {
        assert_eq!(2 * 4 + 2, span_tokens(2, 3));
        let k = [
            Kind::Start,
            Kind::Row,
            Kind::Row,
            Kind::Row,
            Kind::Newline,
            Kind::Row,
            Kind::Row,
            Kind::Row,
            Kind::Newline,
            Kind::End,
        ];
        for (p, want) in k.iter().enumerate() {
            assert_eq!(*want, kind_at(p as u32, 2, 3).0);
        }
        assert_eq!(4, kind_at(6, 2, 3).1);
    }

    /// Mirrors `vision_prep.zig:141  test "the plan: a small image grows to the
    /// minimum pixels, a large one shrinks to the token budget"`.
    #[test]
    fn the_plan_a_small_image_grows_to_the_minimum_pixels_a_large_one_shrinks_to_the_token_budget()
    {
        let cfg = vision::Config::default();
        let small = plan(100, 100, cfg);
        assert!(u64::from(small.height) * u64::from(small.width) >= u64::from(cfg.min_pixels));
        assert_eq!(small.height % 14, 0);
        let big = plan(4000, 3000, cfg);
        assert!(span_tokens(big.llm_h, big.llm_w) <= cfg.max_tokens);
        assert_eq!(llm_grid(big.vit_h, big.vit_w, 3), [big.llm_h, big.llm_w]);
        let tall = plan(10, 20_000, cfg);
        assert!(span_tokens(tall.llm_h, tall.llm_w) <= cfg.max_tokens);
    }

    /// Mirrors `vision_prep.zig:153  test "Python's round: halves go to even,
    /// contain and pad follow"`.
    #[test]
    fn pythons_round_halves_go_to_even_contain_and_pad_follow() {
        assert_eq!(2, round_even(2.5));
        assert_eq!(4, round_even(3.5));
        assert_eq!(3, round_even(3.2));
        assert_eq!([100, 50], contain(400, 200, 100, 100));
        assert_eq!([50, 100], contain(200, 400, 100, 100));
        assert_eq!(2, pad_offset(5));
    }

    /// Mirrors `vision_prep.zig:162  test "virtual ids sit above the base and
    /// differ by image and position"`.
    #[test]
    fn virtual_ids_sit_above_the_base_and_differ_by_image_and_position() {
        assert!(vid(1, 0) >= VBASE && vid(1, 5) >= VBASE);
        assert!(vid(1, 0) != vid(2, 0) && vid(1, 0) != vid(1, 1));
        assert_eq!(vid(7, 3), vid(7, 3));
    }
}
