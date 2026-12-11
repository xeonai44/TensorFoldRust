//! An image's bytes to Gemma 4's tower inputs, as transformers'
//! Gemma4ImageProcessorPil makes them (the 12B: merged).
//!
//! Port of `families/gemma4/image.zig:4-53` (the geometry and budget half).
//! The `For(picture)` preparation waits on the ported picture decoder.

/// Sizes or budgets the processor cannot take (image.zig:5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SizeError {
    ImageTooSmall,
    ImageTooLarge,
    TooFewTokens,
}

impl std::fmt::Display for SizeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SizeError::ImageTooSmall => "ImageTooSmall",
            SizeError::ImageTooLarge => "ImageTooLarge",
            SizeError::TooFewTokens => "TooFewTokens",
        })
    }
}

impl std::error::Error for SizeError {}

/// The processor's constants: patch side, the pooling kernel, and the
/// soft-token budgets it accepts (image.zig:8).
pub const PATCH: u32 = 16;
pub const POOL: u32 = 3;
/// A patch's values: row, column, channel (input_proj's weight order).
pub const PATCH_WIDTH: u32 = 3 * PATCH * PATCH;
const SIDE_MULT: u32 = POOL * PATCH;
pub const BUDGETS: [u32; 5] = [70, 140, 280, 560, 1120];
/// The 31B's processor_config.json max_soft_tokens: the most an image takes.
pub const MAX_BUDGET: u32 = 280;

/// The special ids (image.zig:15).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ids {
    pub boi: u32,
    pub image: u32,
    pub eoi: u32,
}

impl Default for Ids {
    fn default() -> Self {
        Ids {
            boi: 255999,
            image: 258880,
            eoi: 258882,
        }
    }
}

/// The 12B's patches: each 3 x 3 group of 16-px patches, a 48-px patch
/// (image.zig:18).
pub const MERGED_WIDTH: u32 = POOL * POOL * PATCH_WIDTH;

/// The tower's layout: 16-px patches in grid order (the 31B), or 48-px ones,
/// each a 3 x 3 group's (the 12B) (image.zig:21).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Patches,
    Merged,
}

/// An image as tower inputs (`engine_api.PreparedImage`'s fields): patches in
/// [0, 1]; `gh` and `gw` count 16-px patches (image.zig:24).
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub pixels: Vec<f32>,
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
    pub hash: u64,
}

/// `get_aspect_ratio_preserving_size`: the largest sides, multiples of 48,
/// whose patches fit `max_patches` (image.zig:31).
///
/// # Errors
/// An image too small to keep a side, or one past the patch budget.
pub fn target_size(height: u32, width: u32, max_patches: u32) -> Result<[u32; 2], SizeError> {
    let h = f64::from(height);
    let w = f64::from(width);
    let factor = (f64::from(max_patches * PATCH * PATCH) / (h * w)).sqrt();
    let mut th: u32 = (factor * h / f64::from(SIDE_MULT)).floor() as u32 * SIDE_MULT;
    let mut tw: u32 = (factor * w / f64::from(SIDE_MULT)).floor() as u32 * SIDE_MULT;
    if th == 0 && tw == 0 {
        return Err(SizeError::ImageTooSmall);
    }
    let longest = (max_patches / (POOL * POOL)) * SIDE_MULT;
    if th == 0 {
        th = SIDE_MULT;
        tw = ((w / h).floor() as u32 * SIDE_MULT).min(longest);
    } else if tw == 0 {
        tw = SIDE_MULT;
        th = ((h / w).floor() as u32 * SIDE_MULT).min(longest);
    }
    if u64::from(th) * u64::from(tw) > u64::from(max_patches) * u64::from(PATCH) * u64::from(PATCH)
    {
        return Err(SizeError::ImageTooLarge);
    }
    Ok([th, tw])
}

/// The largest budget the processor takes within `max_tokens` (the server's
/// share an image), up to the checkpoint's (image.zig:45).
///
/// # Errors
/// [`SizeError::TooFewTokens`] when even the smallest does not fit.
pub fn budget(max_tokens: u32) -> Result<u32, SizeError> {
    let mut best: Option<u32> = None;
    for b in BUDGETS {
        if b <= max_tokens.min(MAX_BUDGET) {
            best = Some(b);
        }
    }
    best.ok_or(SizeError::TooFewTokens)
}

/// A decoded RGB image (upstream `picture.Rgb`).
#[derive(Clone, Copy, Debug)]
pub struct Rgb<'a> {
    pub width: usize,
    pub height: usize,
    pub pixels: &'a [u8],
}

/// `convert_image_to_patches` after `np_rescale` at `side` px, in
/// patches_merge's order: patch, then row, column and channel, values in
/// `[0, 1]` (image.zig:80 patches).
pub fn patches(src: Rgb<'_>, side: usize) -> Vec<f32> {
    let gh = src.height / side;
    let gw = src.width / side;
    let width = 3 * side * side;
    let mut out = vec![0f32; gh * gw * width];
    for py in 0..gh {
        for px in 0..gw {
            for y in 0..side {
                for x in 0..side {
                    for c in 0..3 {
                        let v = src.pixels[((py * side + y) * src.width + px * side + x) * 3 + c];
                        out[(py * gw + px) * width + (y * side + x) * 3 + c] =
                            (f64::from(v) * (1.0 / 255.0)) as f32;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk: target sizes as the processor sizes the fixtures
    /// (image.zig:94).
    #[test]
    fn the_target_sizes_match_the_processor() {
        // height, width, then the processor's patch grid (rows, columns) at 280 tokens
        let cases: [[u32; 4]; 5] = [
            [389, 517, 42, 57],
            [800, 1200, 39, 60],
            [1400, 180, 138, 18],
            [15, 20, 42, 57],
            [672, 672, 48, 48],
        ];
        for c in cases {
            let s = target_size(c[0], c[1], 280 * 9).unwrap();
            assert_eq!(c[2], s[0] / PATCH);
            assert_eq!(c[3], s[1] / PATCH);
        }
        // one side under 48 once scaled: that side is 48 and the other its whole ratio, capped
        assert_eq!(target_size(10, 30000, 280 * 9).unwrap(), [48, 48 * 280]);
        assert_eq!(target_size(60000, 2, 280 * 9).unwrap(), [48 * 280, 48]);
    }

    /// Upstream's walk: budgets within the server's share (image.zig:112).
    #[test]
    fn the_budgets_are_within_the_share() {
        assert_eq!(budget(4096).unwrap(), 280);
        assert_eq!(budget(256).unwrap(), 140);
        assert_eq!(budget(70).unwrap(), 70);
        assert_eq!(budget(69).err(), Some(SizeError::TooFewTokens));
    }

    /// The patch conversion is patch-major, row-major inside a patch, RGB,
    /// in [0, 1] (upstream image.zig:80, no test in the file).
    #[test]
    fn the_patches_are_row_major_rgb_scaled() {
        let px = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let src = Rgb {
            width: 2,
            height: 2,
            pixels: &px,
        };
        // side 1: four one-pixel patches in row order
        let out = patches(src, 1);
        assert_eq!(out.len(), 4 * 3);
        assert_eq!(out[..3], [1.0 / 255.0, 2.0 / 255.0, 3.0 / 255.0]);
        assert_eq!(out[3..6], [4.0 / 255.0, 5.0 / 255.0, 6.0 / 255.0]);
        assert_eq!(out[6..9], [7.0 / 255.0, 8.0 / 255.0, 9.0 / 255.0]);
        // side 2: one patch, the image's rows inside it
        let out = patches(src, 2);
        assert_eq!(out.len(), 3 * 4);
        assert_eq!(out[0], 1.0 / 255.0);
        assert_eq!(out[3], 4.0 / 255.0);
        assert_eq!(out[6], 7.0 / 255.0);
    }
}
