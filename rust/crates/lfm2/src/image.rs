//! LFM2-VL pictures on the CPU: data URL to RGB, then Lfm2VlImageProcessor's
//! tiles, patches and placeholder ids.
//!
//! Port of `zig/src/families/lfm2/image.zig` (356 lines) and its host tests
//! (`image_test.zig`).

use tensorfold_core::picture::{self, Rgb};
use tensorfold_core::picture_normalize::{self, Mode};
use tensorfold_core::picture_patches::{self, Variant};
use tensorfold_core::picture_resample::{self, Kind, View};
use tensorfold_core::tokenizer::Tokenizer;

/// tensorfold's ImageLimits for one picture's encoded bytes.
const MAX_BYTES: usize = 10 << 20;

// d1-3B's processor_config.json (Lfm2VlImageProcessor), and the d1 recipe's bound on a picture's pixels
const PATCH: usize = 16; // encoder_patch_size
const DOWNSAMPLE: usize = 2; // downsample_factor
const TILE: usize = 512; // tile_size
const MIN_TOKENS: usize = 64; // min_image_tokens
const MAX_TOKENS: usize = 256; // max_image_tokens
const TOLERANCE: f64 = 2.0; // max_pixels_tolerance
const CAP_PIXELS: usize = 1024 * 1024; // the d1 recipe's MAX_PIXELS

/// `max_tiles`: a grid is at most 10 tiles a side.
pub const MAX_GRID: usize = 10;
/// A patch's three channels of a 16x16 patch.
pub const PATCH_WIDTH: usize = 3 * PATCH * PATCH;

/// The processor's candidate grids (columns, rows) for 2 to 10 tiles, in the
/// order it tries them.
const GRIDS: [[usize; 2]; 26] = [
    [1, 2],
    [2, 1],
    [3, 1],
    [1, 3],
    [2, 2],
    [4, 1],
    [1, 4],
    [5, 1],
    [1, 5],
    [1, 6],
    [6, 1],
    [3, 2],
    [2, 3],
    [7, 1],
    [1, 7],
    [4, 2],
    [2, 4],
    [1, 8],
    [8, 1],
    [1, 9],
    [3, 3],
    [9, 1],
    [2, 5],
    [5, 2],
    [10, 1],
    [1, 10],
];

/// A data URL's PNG, JPEG or WebP as 0.6.6 loaded it (core's picture decoder),
/// or null with tensorfold's refusal.
///
/// Upstream: `image.zig:35  pub fn load`.
pub fn load(url: &str, problem: &mut String) -> Result<Option<Rgb>, LoadError> {
    let Some(bytes) = data_bytes(url, problem)? else {
        return Ok(None);
    };
    match picture::decode(&bytes) {
        Ok(rgb) => Ok(Some(rgb)),
        Err(err) => {
            *problem = picture::problem(err).to_string();
            Ok(None)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadError {
    OutOfMemory,
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OutOfMemory")
    }
}

impl std::error::Error for LoadError {}

/// tensorfold's `_data_bytes`: an optional `;base64` and nothing else in the
/// header; the payload's bytes.
///
/// Upstream: `image.zig:46  fn dataBytes`.
fn data_bytes(url: &str, problem: &mut String) -> Result<Option<Vec<u8>>, LoadError> {
    if !url.starts_with("data:") {
        *problem = if url.starts_with("https://") {
            "image URLs are off on this server; send the image as a data URL, or start the server with --vision-urls"
                .to_string()
        } else {
            "images require data URLs or public HTTPS URLs".to_string()
        };
        return Ok(None);
    }
    if url.len() > MAX_BYTES * 3 + 256 {
        return Ok(refuse(problem, "image data URL exceeds the encoded byte limit"));
    }
    let Some(comma) = url.find(',') else {
        return Ok(refuse(problem, "invalid image data URL"));
    };
    if comma > 256 {
        return Ok(refuse(problem, "invalid image data URL"));
    }
    let media = &url[5..comma];
    let payload = &url[comma + 1..];
    let base64 = if let Some(semi) = media.find(';') {
        if !media[semi + 1..].eq_ignore_ascii_case("base64") {
            return Ok(refuse(
                problem,
                "image data URL supports only optional base64 encoding",
            ));
        }
        true
    } else {
        false
    };
    let most: usize = if base64 {
        4 * MAX_BYTES.div_ceil(3)
    } else {
        MAX_BYTES * 3
    };
    if payload.len() > most {
        return Ok(refuse(problem, "image data URL exceeds the encoded byte limit"));
    }
    if !payload.is_ascii() {
        return Ok(refuse(problem, "invalid image data URL encoding"));
    }
    let data = if base64 {
        let Some(out) = decode_base64(payload) else {
            return Ok(refuse(problem, "invalid image data URL encoding"));
        };
        out
    } else {
        unquote(payload)
    };
    if data.is_empty() || data.len() > MAX_BYTES {
        return Ok(refuse(
            problem,
            "image is empty or exceeds the encoded byte limit",
        ));
    }
    Ok(Some(data))
}

fn refuse(problem: &mut String, why: &str) -> Option<Vec<u8>> {
    *problem = why.to_string();
    None
}

/// urllib's unquote_to_bytes: `%XX` is a byte, any other `%` stays as written.
///
/// Upstream: `image.zig:84  fn unquote`.
fn unquote(text: &str) -> Vec<u8> {
    let b = text.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(hi), Some(lo)) = (hex_byte(b[i + 1]), hex_byte(b[i + 2])) {
                out.push(hi << 4 | lo);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    out
}

fn hex_byte(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

/// Standard base64 decoding with strict alphabet and padding (upstream's
/// `std.base64.standard.Decoder.calcSizeForSlice` + `decode`).
fn decode_base64(text: &str) -> Option<Vec<u8>> {
    let b = text.as_bytes();
    if b.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(b.len() / 4 * 3);
    for (chunk_i, chunk) in b.chunks_exact(4).enumerate() {
        let last = chunk_i + 1 == b.len() / 4;
        let mut vals = [0u8; 4];
        let mut pad = 0usize;
        for (i, &c) in chunk.iter().enumerate() {
            if c == b'=' {
                if i < 2 || !last {
                    return None;
                }
                pad += 1;
                vals[i] = 0;
            } else {
                if pad > 0 {
                    return None;
                }
                vals[i] = b64_val(c)?;
            }
        }
        if pad > 2 {
            return None;
        }
        out.push(vals[0] << 2 | vals[1] >> 4);
        if pad < 2 {
            out.push(vals[1] << 4 | vals[2] >> 2);
        }
        if pad < 1 {
            out.push(vals[2] << 6 | vals[3]);
        }
    }
    Some(out)
}

fn b64_val(c: u8) -> Option<u8> {
    match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// A tile's patch rows and columns.
///
/// Upstream: `image.zig:115  pub const Grid`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub h: usize,
    pub w: usize,
}

impl Grid {
    /// The image tokens the projector makes of it (2x2 patches each).
    #[must_use]
    pub fn tokens(self) -> usize {
        self.h.div_ceil(DOWNSAMPLE) * self.w.div_ceil(DOWNSAMPLE)
    }
}

/// What the processor makes of one picture: normalized patches, each tile's
/// grid, and the tile layout.
///
/// Upstream: `image.zig:126  pub const Picture`.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    /// `[n, patch_width]`, `(y, x, channel)` within a patch: the tiles row by row, the thumbnail last.
    pub patches: Vec<f32>,
    pub tiles: Vec<Grid>,
    /// 1 x 1: the whole picture is one tile and there is no thumbnail.
    pub rows: usize,
    pub cols: usize,
}

impl Picture {
    /// The `<image>` tokens it takes in the prompt.
    ///
    /// Upstream: `image.zig:139  pub fn tokens`.
    #[must_use]
    pub fn tokens(&self) -> usize {
        self.tiles.iter().map(|g| g.tokens()).sum()
    }

    /// The ids one `<image>` expands to: start, each tile's mark and tokens, the
    /// thumbnail's, end.
    ///
    /// Upstream: `image.zig:145  pub fn appendIds`.
    pub fn append_ids(&self, ids: &mut Vec<u32>, m: &Marks) {
        ids.push(m.start);
        if self.tiles.len() == 1 {
            ids.extend(std::iter::repeat_n(m.image, self.tiles[0].tokens()));
        } else {
            for (i, g) in self.tiles[..self.tiles.len() - 1].iter().enumerate() {
                ids.push(m.tiles[i / self.cols][i % self.cols]);
                ids.extend(std::iter::repeat_n(m.image, g.tokens()));
            }
            ids.push(m.thumbnail);
            ids.extend(std::iter::repeat_n(
                m.image,
                self.tiles[self.tiles.len() - 1].tokens(),
            ));
        }
        ids.push(m.end);
    }
}

/// The processor's placeholder tokens: `<image>`, the picture's bounds, the
/// thumbnail's and each tile's mark.
///
/// Upstream: `image.zig:171  pub const Marks`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Marks {
    pub image: u32,
    pub start: u32,
    pub end: u32,
    pub thumbnail: u32,
    /// `<|img_row_{r+1}_col_{c+1}|>`.
    pub tiles: [[u32; MAX_GRID]; MAX_GRID],
}

impl Marks {
    /// Every picture marker must be excluded from matching in request text.
    ///
    /// Upstream: `image.zig:180  pub fn firstNonAdded`.
    #[must_use]
    pub fn first_non_added(&self, t: &Tokenizer) -> Option<u32> {
        for id in [self.image, self.start, self.end, self.thumbnail] {
            if !t.is_added(id) {
                return Some(id);
            }
        }
        for row in &self.tiles {
            for &id in row {
                if !t.is_added(id) {
                    return Some(id);
                }
            }
        }
        None
    }

    /// Automatic pictures are disabled with a warning when their markers are unsafe.
    ///
    /// Upstream: `image.zig:190  pub fn forPictures`.
    pub fn for_pictures(t: &Tokenizer, warning: &mut String) -> Option<Marks> {
        let Some(marks) = Self::resolve(t) else {
            *warning = "LFM2 image input disabled: the tokenizer is missing required picture markers; text serving continues".to_string();
            return None;
        };
        if marks.first_non_added(t).is_some() {
            *warning = "LFM2 image input disabled: a picture marker is not an added token; text serving continues".to_string();
            return None;
        }
        Some(marks)
    }

    /// The marks from the tokenizer's special tokens, or null when one is missing.
    ///
    /// Upstream: `image.zig:202  pub fn resolve`.
    #[must_use]
    pub fn resolve(t: &Tokenizer) -> Option<Marks> {
        let image = t.special_token_id("<image>")?;
        let start = t.special_token_id("<|image_start|>")?;
        let end = t.special_token_id("<|image_end|>")?;
        let thumbnail = t.special_token_id("<|img_thumbnail|>")?;
        let mut tiles = [[0u32; MAX_GRID]; MAX_GRID];
        for (r, row) in tiles.iter_mut().enumerate() {
            for (c, id) in row.iter_mut().enumerate() {
                *id = t.special_token_id(&format!(
                    "<|img_row_{}_col_{}|>",
                    r + 1,
                    c + 1
                ))?;
            }
        }
        Some(Marks {
            image,
            start,
            end,
            thumbnail,
            tiles,
        })
    }
}

/// The size cap, then the processor: 512-pixel tiles and a thumbnail, or one
/// tile; torch's uint8 bicubic.
///
/// Upstream: `image.zig:220  pub fn prepare`.
#[must_use]
pub fn prepare(rgb: Rgb) -> Picture {
    let capped = cap(&rgb);
    let src = capped.as_ref().unwrap_or(&rgb);
    let (w, h) = (src.width, src.height);
    let [sw, sh] = smart_size(w, h);
    let (cols, rows) = if too_large(w, h) {
        closest_grid(w, h)
    } else {
        (1, 1)
    };
    let count = rows * cols + usize::from(rows * cols > 1);
    let mut tiles = vec![Grid { h: 0, w: 0 }; count];
    for g in &mut tiles[..rows * cols] {
        *g = Grid {
            h: TILE / PATCH,
            w: TILE / PATCH,
        };
    }
    tiles[count - 1] = Grid {
        h: sh / PATCH,
        w: sw / PATCH,
    };
    let n: usize = tiles.iter().map(|g| g.h * g.w).sum();
    let mut patches = vec![0f32; n * PATCH_WIDTH];
    let mut at = 0usize;
    let view = View::of(&src.pixels, w, h);
    if count > 1 {
        let canvas = picture_resample::resize(Kind::Torch, view, cols * TILE, rows * TILE);
        for r in 0..rows {
            for c in 0..cols {
                at = cut(
                    &mut patches,
                    at,
                    &canvas,
                    cols * TILE,
                    c * TILE,
                    r * TILE,
                    TILE,
                    TILE,
                );
            }
        }
    }
    let resized = picture_resample::resize(Kind::Torch, view, sw, sh);
    cut(&mut patches, at, &resized, sw, 0, 0, sw, sh);
    Picture {
        patches,
        tiles,
        rows,
        cols,
    }
}

/// A picture over `cap_pixels` shrunk to fit with Pillow's bicubic; null when
/// it already fits.
///
/// Upstream: `image.zig:246  fn cap`.
fn cap(rgb: &Rgb) -> Option<Rgb> {
    if rgb.width * rgb.height <= CAP_PIXELS {
        return None;
    }
    let s = (CAP_PIXELS as f64 / (rgb.width * rgb.height) as f64).sqrt();
    let w = (rgb.width as f64 * s).trunc() as usize;
    let h = (rgb.height as f64 * s).trunc() as usize;
    let w = w.max(1);
    let h = h.max(1);
    let pixels = picture_resample::resize(
        Kind::Pillow,
        View::of(&rgb.pixels, rgb.width, rgb.height),
        w,
        h,
    );
    Some(Rgb {
        width: w,
        height: h,
        pixels,
    })
}

/// round(x / factor) * factor, Python's round: halves go to even.
fn round_by(x: usize, factor: usize) -> usize {
    let q = x as f64 / factor as f64;
    let r = if q - q.floor() == 0.5 {
        2.0 * (q / 2.0).round()
    } else {
        q.round()
    };
    (r as usize) * factor
}

/// smart_resize: (width, height), multiples of 32 holding 64 to 256 image
/// tokens, near the picture's aspect.
fn smart_size(w: usize, h: usize) -> [usize; 2] {
    let f = PATCH * DOWNSAMPLE;
    let v = Variant {
        at_least_factor: true,
        max_aspect: None,
    };
    let s = picture_patches::smart_resize_with(
        h as u32,
        w as u32,
        f as u32,
        (MIN_TOKENS * f * f) as u64,
        (MAX_TOKENS * f * f) as u64,
        v,
    )
    .expect("LFM2 smart resize admits its inputs");
    [s.w as usize, s.h as usize]
}

/// `_is_image_too_large`: past the single-tile pixel budget times the tolerance.
fn too_large(w: usize, h: usize) -> bool {
    let f = PATCH * DOWNSAMPLE;
    let area = (round_by(h, f).max(PATCH) * round_by(w, f).max(PATCH)) as f64;
    area > (MAX_TOKENS * PATCH * PATCH * DOWNSAMPLE * DOWNSAMPLE) as f64 * TOLERANCE
}

/// `find_closest_aspect_ratio` over `grids`: (columns, rows); a tie goes to a
/// later grid the picture fills over half of.
fn closest_grid(w: usize, h: usize) -> (usize, usize) {
    let aspect = w as f64 / h as f64;
    let mut best = (1usize, 1usize);
    let mut best_diff = f64::INFINITY;
    for g in GRIDS {
        let diff = (aspect - g[0] as f64 / g[1] as f64).abs();
        if diff < best_diff {
            best_diff = diff;
            best = (g[0], g[1]);
        } else if diff == best_diff
            && (w * h) as f64 > 0.5 * (TILE * TILE * g[0] * g[1]) as f64
        {
            best = (g[0], g[1]);
        }
    }
    best
}

/// The `(x0, y0, tw, th)` region of an RGB image of width `w` as normalized
/// patches at `patches[at..]`; the next `at`.
///
/// Upstream: `image.zig:311  fn cut`.
#[allow(clippy::too_many_arguments)]
fn cut(
    patches: &mut [f32],
    at: usize,
    rgb: &[u8],
    w: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
) -> usize {
    // (x - 127.5) / 127.5 on every channel: torchvision's fused rescale and normalize
    let table = picture_normalize::table(Mode::Fused, 1.0 / 255.0, [0.5; 3], [0.5; 3]);
    let normalized = &table[0];
    let mut out = at;
    for py in 0..th / PATCH {
        for px in 0..tw / PATCH {
            for r in 0..PATCH {
                let start = ((y0 + py * PATCH + r) * w + x0 + px * PATCH) * 3;
                let row = &rgb[start..start + 3 * PATCH];
                let dst = &mut patches[out + r * 3 * PATCH..][..3 * PATCH];
                for (p, &v) in dst.iter_mut().zip(row) {
                    *p = normalized[v as usize];
                }
            }
            out += PATCH_WIDTH;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use sha2::{Digest, Sha256};

    fn load_json() -> Value {
        serde_json::from_str(include_str!("../fixtures/images.json")).unwrap()
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        let d = Sha256::digest(bytes);
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn marker_names() -> Vec<String> {
        let mut names = vec![
            "<image>".to_string(),
            "<|image_start|>".to_string(),
            "<|image_end|>".to_string(),
            "<|img_thumbnail|>".to_string(),
        ];
        for r in 1..=MAX_GRID {
            for c in 1..=MAX_GRID {
                names.push(format!("<|img_row_{r}_col_{c}|>"));
            }
        }
        names
    }

    fn tokenizer_with_marks(marks: &Marks) -> Tokenizer {
        let mut vocab = String::from("{\"<image>\":");
        vocab.push_str(&marks.image.to_string());
        vocab.push_str(&format!(
            ",\"<|image_start|>\":{},\"<|image_end|>\":{},\"<|img_thumbnail|>\":{}",
            marks.start, marks.end, marks.thumbnail
        ));
        for r in 1..=MAX_GRID {
            for c in 1..=MAX_GRID {
                vocab.push_str(&format!(
                    ",\"<|img_row_{r}_col_{c}|>\":{}",
                    marks.tiles[r - 1][c - 1]
                ));
            }
        }
        vocab.push('}');
        let mut added = Vec::new();
        for (i, name) in marker_names().iter().enumerate() {
            added.push(format!(
                "{{\"id\":{},\"content\":\"{name}\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}}",
                i + 1
            ));
        }
        let json = format!(
            "{{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"normalizer\":null,\"pre_tokenizer\":{{\"type\":\"Whitespace\"}},\"post_processor\":null,\"decoder\":null,\"added_tokens\":[{}],\"model\":{{\"type\":\"WordLevel\",\"vocab\":{vocab},\"unk_token\":\"?\"}}}}",
            added.join(",")
        );
        let inner = tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap();
        Tokenizer::for_tests(inner)
    }

    fn tokenizer_without(omit: Option<&str>, leave_non_added: Option<&str>) -> Tokenizer {
        let names = marker_names();
        let mut vocab = String::from("{\"?\":0");
        for (i, name) in names.iter().enumerate() {
            if omit == Some(name.as_str()) {
                continue;
            }
            vocab.push_str(&format!(",\"{name}\":{}", i + 1));
        }
        vocab.push('}');
        let mut added = Vec::new();
        for (i, name) in names.iter().enumerate() {
            if omit == Some(name.as_str()) || leave_non_added == Some(name.as_str()) {
                continue;
            }
            added.push(format!(
                "{{\"id\":{},\"content\":\"{name}\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}}",
                i + 1
            ));
        }
        let json = format!(
            "{{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"normalizer\":null,\"pre_tokenizer\":{{\"type\":\"Whitespace\"}},\"post_processor\":null,\"decoder\":null,\"added_tokens\":[{}],\"model\":{{\"type\":\"WordLevel\",\"vocab\":{vocab},\"unk_token\":\"?\"}}}}",
            added.join(",")
        );
        let inner = tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap();
        Tokenizer::for_tests(inner)
    }

    /// Upstream: `image_test.zig:42  test "pictures match tensorfold's loader and the LFM2-VL processor"`.
    /// JPEG cases need the optional pinned library; like upstream, they are skipped
    /// when the codec seam refuses (Rust's core has no dynamic codec loader).
    #[test]
    fn pictures_match_tensorfolds_loader_and_the_lfm2_vl_processor() {
        let golden = load_json();
        let m = &golden["marks"];
        let mut marks = Marks {
            image: m["image"].as_u64().unwrap() as u32,
            start: m["start"].as_u64().unwrap() as u32,
            end: m["end"].as_u64().unwrap() as u32,
            thumbnail: m["thumbnail"].as_u64().unwrap() as u32,
            tiles: [[0; MAX_GRID]; MAX_GRID],
        };
        for r in 0..MAX_GRID {
            for c in 0..MAX_GRID {
                marks.tiles[r][c] = m["tiles"][r][c].as_u64().unwrap() as u32;
            }
        }
        let tok = tokenizer_with_marks(&marks);
        let resolved = Marks::resolve(&tok).unwrap();
        assert_eq!(resolved, marks);
        for case in golden["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let url = case["url"].as_str().unwrap();
            let problem_want = case["problem"].as_str().unwrap_or("");
            let is_jpeg = url.starts_with("data:image/jpeg");
            let mut problem = String::new();
            let rgb = match load(url, &mut problem) {
                Ok(Some(rgb)) => rgb,
                Ok(None) => {
                    if is_jpeg && problem.contains("libturbojpeg") {
                        continue;
                    }
                    assert_eq!(problem_want, problem, "case {name}");
                    continue;
                }
                Err(e) => panic!("case {name}: {e}"),
            };
            assert_eq!(problem_want, "", "case {name}");
            assert_eq!(rgb.width as u64, case["width"].as_u64().unwrap(), "case {name}");
            assert_eq!(rgb.height as u64, case["height"].as_u64().unwrap(), "case {name}");
            assert_eq!(
                sha256_hex(&rgb.pixels),
                case["rgb"].as_str().unwrap(),
                "case {name}"
            );
            let Some(tiles) = case["tiles"].as_array() else {
                continue;
            };
            let pic = prepare(rgb);
            assert_eq!(tiles.len(), pic.tiles.len(), "case {name}");
            let mut at = 0usize;
            let patches = case["patches"].as_array().unwrap();
            for ((want, got), digest) in tiles
                .iter()
                .zip(&pic.tiles)
                .zip(patches.iter())
            {
                let want = [want[0].as_u64().unwrap() as usize, want[1].as_u64().unwrap() as usize];
                assert_eq!(want, [got.h, got.w], "case {name}");
                let n = got.h * got.w * PATCH_WIDTH;
                let bytes: Vec<u8> = pic.patches[at..at + n]
                    .iter()
                    .flat_map(|f| f.to_le_bytes())
                    .collect();
                assert_eq!(
                    sha256_hex(&bytes),
                    digest.as_str().unwrap(),
                    "case {name}"
                );
                at += n;
            }
            assert_eq!(at, pic.patches.len());
            let mut ids = Vec::new();
            pic.append_ids(&mut ids, &marks);
            let mut want_ids = Vec::new();
            for run in case["ids"].as_array().unwrap() {
                let tok = run[0].as_u64().unwrap() as u32;
                let n = run[1].as_u64().unwrap() as usize;
                want_ids.extend(std::iter::repeat_n(tok, n));
            }
            assert_eq!(want_ids, ids);
            assert_eq!(
                ids.iter().filter(|&&id| id == marks.image).count(),
                pic.tokens()
            );
        }
    }

    /// Upstream: `image_test.zig:97  test "truncated and corrupted pictures are refused or prepared, never trapped"`.
    /// Mirrors the PNG cases (JPEG cases skip without the optional codec library).
    #[test]
    fn truncated_and_corrupted_pictures_are_refused_or_prepared_never_trapped() {
        let golden = load_json();
        let mut outcomes = [0usize; 2]; // refused, prepared
        let mut state = 0x4c464d32u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 33) as u32
        };
        for case in golden["cases"].as_array().unwrap() {
            let url = case["url"].as_str().unwrap();
            let Some(comma) = url.find(";base64,") else {
                continue;
            };
            if !case["problem"].is_null() {
                continue;
            }
            if !url.starts_with("data:image/png") {
                continue; // JPEG/WebP need the optional codec library (upstream skips when absent)
            }
            let width = case["width"].as_u64().unwrap_or(0);
            let height = case["height"].as_u64().unwrap_or(0);
            if width * height > 40_000 {
                continue;
            }
            let payload = &url[comma + 8..];
            let clean = decode_base64(payload).unwrap();
            for i in 0..120 {
                let mut bytes = clean.clone();
                let r = next();
                if i % 4 == 0 {
                    if !bytes.is_empty() {
                        let cut = (r as usize) % bytes.len();
                        bytes.truncate(cut);
                    }
                } else {
                    let n = 1 + ((next() as usize) % 4);
                    for _ in 0..n {
                        if bytes.is_empty() {
                            break;
                        }
                        let lim = if next() % 2 == 0 {
                            bytes.len().min(600)
                        } else {
                            bytes.len()
                        };
                        let at = (next() as usize) % lim.max(1);
                        bytes[at] = (next() & 0xff) as u8;
                    }
                }
                if i % 2 == 1 && bytes.starts_with(b"\x89PNG") {
                    refresh_crcs(&mut bytes);
                }
                let prefix = "data:image/x;base64,";
                let url = format!("{prefix}{}", encode_base64(&bytes));
                let mut problem = String::new();
                match load(&url, &mut problem) {
                    Ok(None) => outcomes[0] += 1,
                    Ok(Some(rgb)) => {
                        let _ = prepare(rgb);
                        outcomes[1] += 1;
                    }
                    Err(e) => panic!("fuzz decode error: {e}"),
                }
            }
        }
        assert!(outcomes[0] + outcomes[1] >= 2000);
        assert!(outcomes[0] > 0 && outcomes[1] > 0);
    }

    fn refresh_crcs(png: &mut [u8]) {
        let mut at = 8usize;
        while png.len() >= at + 12 {
            let len = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
            if len > png.len() - at - 12 {
                return;
            }
            let crc = crc32(&png[at + 4..at + 8 + len]);
            png[at + 8 + len..at + 12 + len].copy_from_slice(&crc.to_be_bytes());
            at += 12 + len;
        }
    }

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xedb8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn encode_base64(bytes: &[u8]) -> String {
        const ALPHA: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
            let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
            let n = b0 << 16 | b1 << 8 | b2;
            out.push(ALPHA[(n >> 18) as usize & 63] as char);
            out.push(ALPHA[(n >> 12) as usize & 63] as char);
            if chunk.len() > 1 {
                out.push(ALPHA[(n >> 6) as usize & 63] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(ALPHA[n as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    /// Upstream: `image.zig:342  test "vision markers: every LFM2 picture and tile marker must be added"`.
    #[test]
    fn vision_markers_every_lfm2_picture_and_tile_marker_must_be_added() {
        let mut marks = Marks {
            image: 300,
            start: 301,
            end: 302,
            thumbnail: 303,
            tiles: [[0; MAX_GRID]; MAX_GRID],
        };
        let mut id = 304u32;
        for row in &mut marks.tiles {
            for slot in row {
                *slot = id;
                id += 1;
            }
        }
        let tok = tokenizer_with_marks(&marks);
        assert_eq!(marks.first_non_added(&tok), None);
        let mut warning = String::new();
        assert_eq!(Marks::for_pictures(&tok, &mut warning), Some(marks.clone()));
        assert_eq!(warning, "");
        // A missing tile marker makes resolve fail.
        let missing = tokenizer_without(Some("<|img_thumbnail|>"), None);
        assert!(Marks::resolve(&missing).is_none());
    }

    /// Upstream: `image.zig:364  test "automatic LFM2 pictures warn and turn off for missing or non-added markers"`.
    #[test]
    fn automatic_lfm2_pictures_warn_and_turn_off_for_missing_or_non_added_markers() {
        for mode in 0..3 {
            let tok = match mode {
                0 => tokenizer_without(None, None),
                1 => tokenizer_without(Some("<|img_thumbnail|>"), None),
                _ => tokenizer_without(None, Some("<|img_thumbnail|>")),
            };
            let mut warning = String::new();
            let marks = Marks::for_pictures(&tok, &mut warning);
            assert_eq!(mode == 0, marks.is_some());
            if mode == 0 {
                assert_eq!(warning, "");
            } else {
                assert!(warning.contains("image input disabled"));
                assert!(warning.contains("text serving continues"));
                assert!(warning.contains(if mode == 1 {
                    "missing"
                } else {
                    "not an added token"
                }));
            }
        }
    }
}
