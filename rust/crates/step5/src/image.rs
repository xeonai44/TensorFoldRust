//! An image's bytes to Step-5's tower inputs as vLLM dd944845777b's Step3-VL processor
//! makes them: crops, overview.
//!
//! Port of `zig/src/families/step5/image.zig` (187 lines): constants, `window`,
//! `cropSize`, `starts`, `Ids` and `Piece`/`Prepared` records. `prepare`/`patches`/
//! `resizeFloat` need torch's antialiased float bilinear weights (not exposed by
//! `tensorfold-core::picture_resample`) and a decoder library, so they are not ported.

/// The processor's constants: sides, tokens a piece, the CLIP mean and std, the longest
/// side kept, and token ids.
pub const OVERVIEW: u32 = 728;
pub const CROP: u32 = 504;
pub const PATCH: u32 = 14;
/// A patch's values: channel, row, column (conv1's weight order).
pub const PATCH_WIDTH: usize = 3 * PATCH as usize * PATCH as usize;
pub const OVERVIEW_TOKENS: u32 = 169;
pub const CROP_TOKENS: u32 = 81;
pub const MAX_SIDE: u32 = 3024;
pub const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
pub const STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// One tower input (`engine_api.Piece`'s fields): patches, grid, rows, and the tokens
/// around its rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub pixels: Vec<f32>,
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
    pub before: Vec<u32>,
    pub after: Vec<u32>,
}

/// An image as tower inputs (`engine_api.PreparedImage`'s fields): its rows in all, a
/// content hash, its pieces.
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub tokens: u32,
    pub hash: u64,
    pub pieces: Vec<Piece>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ids {
    pub im_start: u32,
    pub im_patch: u32,
    pub im_end: u32,
    pub patch_start: u32,
    pub patch_newline: u32,
    pub patch_end: u32,
}

impl Default for Ids {
    fn default() -> Ids {
        Ids {
            im_start: 128000,
            im_patch: 128001,
            im_end: 128002,
            patch_start: 128003,
            patch_newline: 128004,
            patch_end: 128005,
        }
    }
}

/// The crops' window (`ImagePatcher.determine_window_size`): 0 for none.
/// Upstream: `image.zig:23  pub fn window`.
#[must_use]
pub fn window(long: u32, short: u32) -> u32 {
    let r = f64::from(long) / f64::from(short);
    if long < OVERVIEW {
        if r > 1.5 { short } else { 0 }
    } else if r > 4.0 {
        short.min(CROP)
    } else {
        CROP
    }
}

/// `get_image_size_for_crop`: each side to a whole number of windows when it passes one
/// by more than 0.2 of a window.
/// Upstream: `image.zig:31  pub fn cropSize`.
#[must_use]
pub fn crop_size(side: u32, win: u32) -> u32 {
    let ratio = f64::from(side) / f64::from(win);
    if ratio < 1.0 {
        return side;
    }
    let whole = side / win;
    let n = if ratio - f64::from(whole) > 0.2 {
        whole + 1
    } else {
        whole
    };
    win * n
}

/// `slide_window`'s starts along one side (windows a step apart, the last moved back inside).
/// Upstream: `image.zig:39  fn starts`.
#[must_use]
pub fn starts(side: u32, win: u32) -> Vec<u32> {
    let n: u32 = if side <= win {
        1
    } else {
        (f64::from(side - win) / f64::from(win) + 1.0).ceil() as u32
    };
    let mut out: Vec<u32> = (0..n).map(|i| i * win).collect();
    let last = (n - 1) as usize;
    if n > 1 && out[last] + win > side {
        out[last] = side - win;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors image.zig:179 "the patcher's windows and crop sizes".
    #[test]
    fn patcher_windows_and_crop_sizes() {
        assert_eq!(window(700, 600), 0);
        assert_eq!(window(700, 300), 300);
        assert_eq!(window(1600, 900), 504);
        assert_eq!(window(3000, 200), 200);
        assert_eq!(crop_size(1600, 504), 1512);
        assert_eq!(crop_size(900, 504), 1008);
        assert_eq!(crop_size(400, 504), 400);
    }

    #[test]
    fn slide_window_starts_step_by_a_window_and_pull_the_last_inside() {
        assert_eq!(starts(400, 504), vec![0]);
        assert_eq!(starts(1008, 504), vec![0, 504]);
        assert_eq!(starts(1600, 504), vec![0, 504, 1008, 1096]);
        assert_eq!(starts(1512, 504), vec![0, 504, 1008]);
        assert_eq!(starts(1200, 504), vec![0, 504, 696]);
        assert_eq!(PATCH_WIDTH, 588);
        assert_eq!(Ids::default().im_start, 128000);
    }
}
