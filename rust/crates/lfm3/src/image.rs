//! LFM3 image inputs: Torch bicubic RGB, merge-block patches and repeated temporal
//! samples.
//!
//! Port of `zig/src/families/lfm3/image.zig` (206 lines) and the image-side host
//! tests of `admission_test.zig` (333 lines).

use serde_json::Value;
use tensorfold_core::picture::{self, Rgb};
use tensorfold_core::picture_identity;
use tensorfold_core::picture_patches;
use tensorfold_core::picture_resample;

use crate::config::Error;

pub const PATCH: u32 = 16;
pub const MERGE: u32 = 2;
pub const TEMPORAL: u32 = 2;
pub const PATCH_WIDTH: usize = 1536;
pub const MIN_PIXELS: u64 = 65536;
pub const MAX_PIXELS: u64 = 16_777_216;

/// The image token budget a served tower admits: 64 to 4096 tokens, 256 when
/// `--vision` sets none.
pub const MIN_BUDGET: u32 = 64;
pub const MAX_BUDGET: u32 = 4096;
pub const DEFAULT_BUDGET: u32 = 256;

#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub pixels: Vec<f32>,
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
    pub hash: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Input<'a> {
    pub pixels: &'a [f32],
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
    pub at: u32,
}

/// The tower's token budget for an open; `BadLfm3ImageBudget` outside 64..4096
/// tokens or with no image allowed.
/// Upstream: `image.zig:19  pub fn admitBudget`.
pub fn admit_budget(tokens_set: bool, tokens: u32, max_images: u32) -> Result<u32, Error> {
    let budget = if tokens_set { tokens } else { DEFAULT_BUDGET };
    if !(MIN_BUDGET..=MAX_BUDGET).contains(&budget) || max_images == 0 {
        return Err(Error::BadLfm3ImageBudget);
    }
    Ok(budget)
}

/// Cache plus the largest admitted image row buffer for each concurrent stream.
/// Upstream: `image.zig:27  pub fn perStreamBytes`.
#[must_use]
pub fn per_stream_bytes(cache_bytes: u64, image_capacity: Option<u32>, row_bytes: u32) -> u64 {
    let image_bytes = image_capacity.map_or(0, |capacity| u64::from(capacity) * u64::from(row_bytes));
    cache_bytes + image_bytes
}

/// BF16 round-to-nearest-even of a finite value, as the tower's patch embedding
/// takes its pixels.
/// Upstream: `image.zig:33  pub fn roundBf16`.
#[must_use]
pub fn round_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16
}

/// Pixels to the tower's BF16 patch words; a NaN or infinity refuses the image, and
/// `out` is then not to be used.
/// Upstream: `image.zig:38  pub fn packPixels`.
pub fn pack_pixels(pixels: &[f32], out: &mut [u16]) -> Result<(), Error> {
    if pixels.len() != out.len() {
        return Err(Error::BadLfm3ImageShape);
    }
    for (&value, word) in pixels.iter().zip(out) {
        if !value.is_finite() {
            return Err(Error::NonfiniteLfm3Image);
        }
        *word = round_bf16(value);
    }
    Ok(())
}

/// Upstream: `image.zig:46  pub fn validate`.
pub fn validate(
    inputs: &[Input<'_>],
    prompt_len: usize,
    budget: usize,
    max_images: usize,
) -> Result<(), Error> {
    if inputs.len() > max_images {
        return Err(Error::TooManyImages);
    }
    let mut previous = 0usize;
    let mut total = 0usize;
    for img in inputs {
        if img.gh == 0 || img.gw == 0 || img.gh % MERGE != 0 || img.gw % MERGE != 0 {
            return Err(Error::BadLfm3ImageShape);
        }
        let patches = (img.gh as usize)
            .checked_mul(img.gw as usize)
            .ok_or(Error::BadLfm3ImageShape)?;
        if patches > MAX_PIXELS as usize / (PATCH as usize * PATCH as usize)
            || img.tokens as usize != patches / 4
            || img.pixels.len() != patches * PATCH_WIDTH
        {
            return Err(Error::BadLfm3ImageShape);
        }
        if patches < MIN_PIXELS as usize / (PATCH as usize * PATCH as usize) {
            return Err(Error::ImageTooSmall);
        }
        let at = img.at as usize;
        if at < previous || at > prompt_len || img.tokens as usize > prompt_len - at {
            return Err(Error::BadLfm3ImageSpans);
        }
        previous = at + img.tokens as usize;
        if img.tokens as usize > budget.saturating_sub(total) {
            return Err(Error::ImageTooLarge);
        }
        total += img.tokens as usize;
    }
    Ok(())
}

/// Upstream: `image.zig:62  pub fn processor`.
pub fn processor(bytes: &[u8]) -> Result<(), Error> {
    let parsed: Value = serde_json::from_slice(bytes).map_err(|_| Error::BadLfm3Processor)?;
    let root = parsed.as_object().ok_or(Error::BadLfm3Processor)?;
    let o = root
        .get("image_processor")
        .and_then(Value::as_object)
        .ok_or(Error::BadLfm3Processor)?;
    for name in ["do_convert_rgb", "do_resize", "do_rescale", "do_normalize"] {
        if o.get(name).and_then(Value::as_bool) != Some(true) {
            return Err(Error::BadLfm3Processor);
        }
    }
    if o.get("image_processor_type").and_then(Value::as_str) != Some("Lfm3VlImageProcessor") {
        return Err(Error::BadLfm3Processor);
    }
    for (key, want) in [
        ("patch_size", 16u64),
        ("merge_size", 2),
        ("temporal_patch_size", 2),
        ("resample", 3),
    ] {
        if o.get(key).and_then(Value::as_u64) != Some(want) {
            return Err(Error::BadLfm3Processor);
        }
    }
    let factor = o
        .get("rescale_factor")
        .and_then(Value::as_f64)
        .ok_or(Error::BadLfm3Processor)?;
    if factor != 1.0 / 255.0 {
        return Err(Error::BadLfm3Processor);
    }
    for name in ["image_mean", "image_std"] {
        let values = o
            .get(name)
            .and_then(Value::as_array)
            .filter(|a| a.len() == 3)
            .ok_or(Error::BadLfm3Processor)?;
        for v in values {
            if v.as_f64() != Some(0.5) || !v.is_number() {
                return Err(Error::BadLfm3Processor);
            }
        }
    }
    let bounds = o
        .get("size")
        .and_then(Value::as_object)
        .ok_or(Error::BadLfm3Processor)?;
    let lower = bounds.get("shortest_edge").and_then(Value::as_u64);
    let upper = bounds.get("longest_edge").and_then(Value::as_u64);
    if lower != Some(MIN_PIXELS) || upper != Some(MAX_PIXELS) {
        return Err(Error::BadLfm3Processor);
    }
    Ok(())
}

/// The checkpoint folder's `processor_config.json`, checked against the one
/// image processor the tower implements. At most 4 MiB is read.
///
/// Upstream: `image.zig:99  pub fn loadProcessor`.
///
/// Labelled adaptation: filesystem errors and the 4 MiB read limit map to
/// [`Error::Io`] (the same mapping as `Config::load`); upstream reports
/// `FileNotFound`/`StreamTooLong`.
///
/// # Errors
/// [`Error::Io`] when the file is missing, unreadable or over 4 MiB;
/// [`Error::BadLfm3Processor`] when the file is not the tower's processor.
pub fn load_processor(dir: &std::path::Path) -> Result<(), Error> {
    const LIMIT: u64 = 4 << 20;
    let path = dir.join("processor_config.json");
    let metadata = std::fs::metadata(&path).map_err(|_| Error::Io)?;
    if metadata.len() > LIMIT {
        return Err(Error::Io);
    }
    let bytes = std::fs::read(&path).map_err(|_| Error::Io)?;
    if bytes.len() as u64 > LIMIT {
        return Err(Error::Io);
    }
    processor(&bytes)
}

/// Upstream: `image.zig:100  pub fn prepare`.
pub fn prepare(bytes: &[u8], max_tokens: u32) -> Result<Prepared, Error> {
    let rgb = picture::decode(bytes).map_err(Error::Picture)?;
    prepare_rgb(
        &rgb,
        picture_identity::of_bytes(0x1f33, bytes),
        max_tokens,
    )
}

/// Upstream: `image.zig:107  pub fn prepareRgb`.
pub fn prepare_rgb(rgb: &Rgb, identity: u64, max_tokens: u32) -> Result<Prepared, Error> {
    if rgb.width == 0 || rgb.height == 0 || max_tokens < MIN_BUDGET {
        return Err(Error::ImageTooSmall);
    }
    let budget = MAX_PIXELS.min(u64::from(max_tokens) * 1024);
    let size = picture_patches::smart_resize(
        rgb.height as u32,
        rgb.width as u32,
        32,
        MIN_PIXELS,
        budget,
    )
    .map_err(|e| match e {
        picture_patches::Error::ImageTooSmall => Error::ImageTooSmall,
        picture_patches::Error::AspectRatio => Error::AspectRatio,
        picture_patches::Error::Picture(p) => Error::Picture(p),
    })?;
    let gh = size.h / PATCH;
    let gw = size.w / PATCH;
    let tokens = gh * gw / 4;
    if tokens > max_tokens {
        return Err(Error::ImageTooLarge);
    }
    let resized = picture_resample::resize(
        picture_resample::Kind::Torch,
        picture_resample::View::of(&rgb.pixels, rgb.width, rgb.height),
        size.w as usize,
        size.h as usize,
    );
    let pixels = patchify(&Rgb {
        width: size.w as usize,
        height: size.h as usize,
        pixels: resized,
    })?;
    Ok(Prepared {
        pixels,
        gh,
        gw,
        tokens,
        hash: picture_identity::with_grid(identity, [gh, gw]),
    })
}

/// Upstream: `image.zig:123  pub fn patchify`.
pub fn patchify(rgb: &Rgb) -> Result<Vec<f32>, Error> {
    if rgb.width % 32 != 0 || rgb.height % 32 != 0 || rgb.width == 0 || rgb.height == 0 {
        return Err(Error::BadLfm3PatchGrid);
    }
    let gh = rgb.height / PATCH as usize;
    let gw = rgb.width / PATCH as usize;
    let mut pixels = vec![0f32; gh * gw * PATCH_WIDTH];
    let mut lut = [0f32; 256];
    for (i, value) in lut.iter_mut().enumerate() {
        *value = (i as f32 - 127.5) / 127.5;
    }
    let patch = PATCH as usize;
    let merge = MERGE as usize;
    let temporal = TEMPORAL as usize;
    let mut row = 0usize;
    for by in 0..gh / merge {
        for bx in 0..gw / merge {
            for dy in 0..merge {
                for dx in 0..merge {
                    let dst = &mut pixels[row * PATCH_WIDTH..][..PATCH_WIDTH];
                    for channel in 0..3 {
                        for frame in 0..temporal {
                            for y in 0..patch {
                                let iy = (by * merge + dy) * patch + y;
                                for x in 0..patch {
                                    let ix = (bx * merge + dx) * patch + x;
                                    dst[((channel * temporal + frame) * patch + y) * patch + x] =
                                        lut[rgb.pixels[(iy * rgb.width + ix) * 3 + channel] as usize];
                                }
                            }
                        }
                    }
                    row += 1;
                }
            }
        }
    }
    Ok(pixels)
}

/// Upstream: `image.zig:148  pub fn explain`.
#[must_use]
pub fn explain(err: Error) -> Option<&'static str> {
    match err {
        Error::ImageTooSmall => {
            Some("LFM3 images require at least 64 tokens after resizing and a budget of at least 64 tokens")
        }
        Error::ImageTooLarge => Some("the resized LFM3 image exceeds the image token budget"),
        Error::AspectRatio => Some("its longer side is more than 200 times its shorter side"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    const PROCESSOR_JSON: &str = r#"{
  "image_processor": {
    "do_convert_rgb": true,
    "do_normalize": true,
    "do_rescale": true,
    "do_resize": true,
    "image_mean": [0.5, 0.5, 0.5],
    "image_processor_type": "Lfm3VlImageProcessor",
    "image_std": [0.5, 0.5, 0.5],
    "merge_size": 2,
    "patch_size": 16,
    "resample": 3,
    "rescale_factor": 0.00392156862745098,
    "size": {"shortest_edge": 65536, "longest_edge": 16777216},
    "temporal_patch_size": 2
  },
  "processor_class": "Lfm3VlProcessor"
}"#;

    /// Mirrors admission_test.zig:46 "LFM3 processor file: the official settings open, a
    /// missing or unreadable file stops the open" over the real folder read
    /// (`load_processor`) and the JSON validator. Labelled: filesystem errors
    /// map to `Error::Io` as in `Config::load` (upstream `FileNotFound`).
    #[test]
    fn processor_file_settings_open_and_unreadable_json_refuses() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-lfm3-processor-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("processor_config.json");

        std::fs::write(&path, PROCESSOR_JSON).unwrap();
        load_processor(&dir).unwrap();
        assert_eq!(processor(PROCESSOR_JSON.as_bytes()), Ok(()));

        std::fs::remove_file(&path).unwrap();
        assert_eq!(load_processor(&dir), Err(Error::Io));
        assert_eq!(load_processor(&dir.join("missing")), Err(Error::Io));

        std::fs::write(&path, "{").unwrap();
        assert_eq!(processor(b"{"), Err(Error::BadLfm3Processor));
        assert_eq!(load_processor(&dir), Err(Error::BadLfm3Processor));
        // over the 4 MiB read limit
        std::fs::write(&path, vec![b' '; (4 << 20) + 1]).unwrap();
        assert_eq!(load_processor(&dir), Err(Error::Io));

        assert_eq!(processor(b"[]"), Err(Error::BadLfm3Processor));
        assert_eq!(processor(b"{}"), Err(Error::BadLfm3Processor));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors admission_test.zig:54 "LFM3 processor file: any setting that is not the
    /// tower's own is refused".
    #[test]
    fn processor_settings_that_are_not_the_towers_own_are_refused() {
        let cases: [(&str, &str); 19] = [
            ("\"image_processor\"", "\"video_processor\""),
            (
                "\"image_processor\": {",
                "\"image_processor\": 3, \"other\": {",
            ),
            (
                "\"image_processor_type\": \"Lfm3VlImageProcessor\"",
                "\"image_processor_type\": \"Qwen2VLImageProcessor\"",
            ),
            ("\"do_convert_rgb\": true", "\"do_convert_rgb\": false"),
            ("\"do_normalize\": true", "\"do_normalize\": false"),
            ("\"do_rescale\": true", "\"do_rescale\": false"),
            ("\"do_resize\": true", "\"do_resize\": false"),
            ("    \"do_resize\": true,\n", ""),
            ("\"patch_size\": 16", "\"patch_size\": 14"),
            ("\"merge_size\": 2", "\"merge_size\": 4"),
            ("\"temporal_patch_size\": 2", "\"temporal_patch_size\": 1"),
            ("\"resample\": 3", "\"resample\": 2"),
            (
                "\"rescale_factor\": 0.00392156862745098",
                "\"rescale_factor\": 0.5",
            ),
            (
                "\"image_mean\": [0.5, 0.5, 0.5]",
                "\"image_mean\": [0.5, 0.5]",
            ),
            (
                "\"image_mean\": [0.5, 0.5, 0.5]",
                "\"image_mean\": [0.48, 0.45, 0.4]",
            ),
            (
                "\"image_std\": [0.5, 0.5, 0.5]",
                "\"image_std\": [1.0, 1.0, 1.0]",
            ),
            ("\"shortest_edge\": 65536", "\"shortest_edge\": 4096"),
            ("\"longest_edge\": 16777216", "\"longest_edge\": 25165824"),
            (
                "\"size\": {\"shortest_edge\": 65536, \"longest_edge\": 16777216}",
                "\"size\": 65536",
            ),
        ];
        for (from, to) in cases {
            assert!(PROCESSOR_JSON.contains(from), "missing {from}");
            let text = PROCESSOR_JSON.replace(from, to);
            assert_eq!(
                processor(text.as_bytes()),
                Err(Error::BadLfm3Processor),
                "{from} -> {to}"
            );
        }
    }

    /// Mirrors admission_test.zig:89 "LFM3 image budget: 64 to 4096 tokens and at least
    /// one image, 256 when unset".
    #[test]
    fn image_budget_admits_64_to_4096_and_at_least_one_image() {
        assert_eq!(admit_budget(false, 4096, 4), Ok(256));
        assert_eq!(admit_budget(false, 0, 1), Ok(256));
        assert_eq!(admit_budget(true, 64, 4), Ok(64));
        assert_eq!(admit_budget(true, 4096, 4), Ok(4096));
        assert_eq!(admit_budget(true, 1000, 1), Ok(1000));
        for tokens in [0u32, 1, 63, 4097, 16384, u32::MAX] {
            assert_eq!(
                admit_budget(true, tokens, 4),
                Err(Error::BadLfm3ImageBudget)
            );
        }
        assert_eq!(
            admit_budget(true, 256, 0),
            Err(Error::BadLfm3ImageBudget)
        );
        assert_eq!(
            admit_budget(false, 0, 0),
            Err(Error::BadLfm3ImageBudget)
        );
    }

    /// Mirrors admission_test.zig:101 "LFM3 image size: a budget under 64 tokens, an
    /// empty image and an extreme shape are refused, a small one is enlarged".
    #[test]
    fn image_size_refusals_and_small_enlargement() {
        let small = vec![100u8; 8 * 8 * 3];
        let tiny = Rgb {
            width: 8,
            height: 8,
            pixels: small,
        };
        for tokens in [0u32, 1, 63] {
            assert!(prepare_rgb(&tiny, 0, tokens).is_err());
        }
        assert_eq!(
            prepare_rgb(
                &Rgb {
                    width: 0,
                    height: 8,
                    pixels: vec![]
                },
                0,
                256
            ),
            Err(Error::ImageTooSmall)
        );
        assert_eq!(
            prepare_rgb(
                &Rgb {
                    width: 8,
                    height: 0,
                    pixels: vec![]
                },
                0,
                256
            ),
            Err(Error::ImageTooSmall)
        );
        for tokens in [64u32, 256] {
            let grown = prepare_rgb(&tiny, 0, tokens).unwrap();
            assert_eq!([grown.gh, grown.gw, grown.tokens], [16, 16, 64]);
            assert_eq!(grown.pixels.len(), 16 * 16 * PATCH_WIDTH);
        }
        let thin = vec![0u8; 201 * 3];
        assert_eq!(
            prepare_rgb(
                &Rgb {
                    width: 201,
                    height: 1,
                    pixels: thin
                },
                0,
                256
            ),
            Err(Error::AspectRatio)
        );
    }

    /// Mirrors admission_test.zig:121 "LFM3 prepared images below the processor minimum
    /// are refused, the minimum is admitted".
    #[test]
    fn prepared_images_below_minimum_refuse_and_minimum_admitted() {
        let pixels = vec![0f32; 256 * PATCH_WIDTH];
        let mut inputs = [Input {
            pixels: &pixels[..252 * PATCH_WIDTH],
            gh: 14,
            gw: 18,
            tokens: 63,
            at: 0,
        }];
        assert_eq!(
            validate(&inputs, 64, 64, 1),
            Err(Error::ImageTooSmall)
        );
        inputs[0] = Input {
            pixels: &pixels,
            gh: 16,
            gw: 16,
            tokens: 64,
            at: 0,
        };
        validate(&inputs, 64, 64, 1).unwrap();
    }

    /// Mirrors admission_test.zig:131 "LFM3 pixels: NaN and infinity refuse the image
    /// wherever they sit, finite values round to BF16".
    #[test]
    fn pixels_nonfinite_refuse_and_finite_round_to_bf16() {
        let mut words = [0u16; 6];
        let tie_even = f32::from_bits(0x3f80_8000);
        let tie_odd = f32::from_bits(0x3f81_8000);
        pack_pixels(&[1.0, -1.0, 0.0, 0.5, tie_even, tie_odd], &mut words).unwrap();
        assert_eq!(
            words,
            [0x3f80, 0xbf80, 0x0000, 0x3f00, 0x3f80, 0x3f82]
        );
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for at in 0..words.len() {
                let mut pixels = [0.25f32; 6];
                pixels[at] = value;
                assert_eq!(
                    pack_pixels(&pixels, &mut words),
                    Err(Error::NonfiniteLfm3Image)
                );
            }
        }
        assert_eq!(
            pack_pixels(&[1.0, 2.0, 3.0], &mut words),
            Err(Error::BadLfm3ImageShape)
        );
    }

    /// Mirrors admission_test.zig:337 "LFM3 admission: every image-capable stream
    /// includes its largest concurrent row buffer".
    #[test]
    fn per_stream_bytes_includes_image_row_buffer() {
        let cache_bytes = 1234u64;
        let row_bytes = 4096u32;
        assert_eq!(
            per_stream_bytes(cache_bytes, Some(4096), row_bytes),
            cache_bytes + 16 * 1024 * 1024
        );
        assert_eq!(per_stream_bytes(cache_bytes, None, row_bytes), cache_bytes);
    }

    /// Mirrors image.zig:170 "LFM3 patches preserve merge order, channel order and
    /// duplicated temporal frames".
    #[test]
    fn patches_preserve_merge_channel_and_temporal_order() {
        let mut pixels = vec![0u8; 32 * 64 * 3];
        for y in 0..32 {
            for x in 0..64 {
                let i = (y * 64 + x) * 3;
                pixels[i] = (y / 16 * 4 + x / 16) as u8;
                pixels[i + 1] = 255;
                pixels[i + 2] = 0;
            }
        }
        let out = patchify(&Rgb {
            pixels,
            width: 64,
            height: 32,
        })
        .unwrap();
        let order = [0u8, 1, 4, 5, 2, 3, 6, 7];
        for (row, &red) in order.iter().enumerate() {
            let expected = (f32::from(red) - 127.5) / 127.5;
            assert_eq!(out[row * PATCH_WIDTH], expected);
            assert_eq!(out[row * PATCH_WIDTH + 256], expected);
            assert_eq!(out[row * PATCH_WIDTH + 512], 1.0);
            assert_eq!(out[row * PATCH_WIDTH + 1024], -1.0);
        }
    }

    /// Mirrors image.zig:175 "LFM3 rejects image metadata that disagrees with
    /// its grid, budget or placeholder spans".
    #[test]
    fn rejects_image_metadata_disagreeing_with_grid_budget_or_spans() {
        let pixels = vec![0f32; 256 * PATCH_WIDTH];
        let mut inputs = [
            Input {
                pixels: &pixels,
                gh: 16,
                gw: 16,
                tokens: 64,
                at: 0,
            },
            Input {
                pixels: &pixels,
                gh: 16,
                gw: 16,
                tokens: 64,
                at: 64,
            },
        ];
        validate(&inputs, 128, 128, 2).unwrap();
        inputs[0].tokens = 65;
        assert_eq!(
            validate(&inputs, 129, 129, 2),
            Err(Error::BadLfm3ImageShape)
        );
        inputs[0].tokens = 64;
        inputs[1].at = 0;
        assert_eq!(validate(&inputs, 128, 128, 2), Err(Error::BadLfm3ImageSpans));
        inputs[1].at = 64;
        assert_eq!(validate(&inputs, 127, 128, 2), Err(Error::BadLfm3ImageSpans));
        assert_eq!(validate(&inputs, 128, 127, 2), Err(Error::ImageTooLarge));
        assert_eq!(validate(&inputs, 128, 128, 1), Err(Error::TooManyImages));
    }

    /// Mirrors image.zig:196 "LFM3 image patches match the processor float32 pixel
    /// fixture".
    #[test]
    fn image_patches_match_processor_float32_fixture() {
        let mut rgb = vec![0u8; 217 * 300 * 3];
        for y in 0..217 {
            for x in 0..300 {
                for channel in 0..3 {
                    rgb[(y * 300 + x) * 3 + channel] =
                        ((x * 7 + y * 13 + channel * 50 + (x * y) % 31) % 256) as u8;
                }
            }
        }
        let prepared = prepare_rgb(
            &Rgb {
                pixels: rgb,
                width: 300,
                height: 217,
            },
            0,
            1 << 20,
        )
        .unwrap();
        assert_eq!([prepared.gh, prepared.gw], [14, 20]);
        let bytes: Vec<u8> = prepared
            .pixels
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let digest = Sha256::digest(&bytes);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "53153c22eb4e065031bbdf4de0f038db37ef736a880e3438ac8e0d73f82dcea8"
        );
    }
}
