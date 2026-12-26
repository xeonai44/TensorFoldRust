//! The prefill's block options for image prompts: pure functions of the
//! forward's image settings and a segment's ids.
//!
//! Port of `zig/src/families/deepseek_v41/image_opts.zig` (68 lines). The
//! `*const Forward` wrappers (`planOptions`, `segmentOptions`) take the
//! owned settings as separate arguments because `Forward` is GPU-side.

use crate::block::Options;

/// The first virtual id of an image position; text ids sit below it
/// (`image_opts.zig:7  pub const VBASE`).
pub const VBASE: u32 = 1 << 24;

/// Whether a token id is an image position (`image_opts.zig:9  pub fn isVid`).
#[must_use]
pub fn is_vid(t: u32) -> bool {
    t >= VBASE
}

/// Whether a window's ids hold an image position
/// (`image_opts.zig:13  pub fn hasImage`).
#[must_use]
pub fn has_image(ids: &[u32]) -> bool {
    ids.iter().any(|&t| is_vid(t))
}

/// The plan's options: the keep buffer when images are on, both MoE calls at
/// full rows with the image bias (`image_opts.zig:19  pub fn planWith`).
#[must_use]
pub fn plan_with(o: Options, images: bool, bias: bool) -> Options {
    let mut p = o;
    p.image_keep = images;
    if images && bias {
        p.image_rows = -1;
    }
    p
}

/// A segment's options: the keep step when it holds an image position, its
/// image rows under the image bias
/// (`image_opts.zig:34  pub fn segmentWith`).
#[must_use]
pub fn segment_with(base: Options, images: bool, bias: bool, ids: &[u32]) -> Options {
    let mut o = base;
    o.image_keep = images && has_image(ids);
    if o.image_keep && bias {
        let n = ids.iter().filter(|&&t| is_vid(t)).count();
        o.image_rows = n as i64;
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `image_opts.zig:49  test "image options: text segments keep the
    /// forward's options, image ones the keep step and their rows"`.
    #[test]
    fn image_options_text_segments_keep_the_forwards_options_image_ones_the_keep_step_and_their_rows() {
        let vid = VBASE + 7;
        assert!(!has_image(&[1, 2, VBASE - 1]));
        assert!(has_image(&[1, vid]));
        let o = Options::default();
        let off = plan_with(o, false, true);
        assert!(!off.image_keep);
        assert_eq!(o.image_rows, off.image_rows);
        let on = plan_with(o, true, false);
        assert!(on.image_keep);
        assert_eq!(o.image_rows, on.image_rows);
        assert_eq!(-1, plan_with(o, true, true).image_rows);
        let ids = [5u32, vid, vid + 1, 9];
        assert_eq!(o, segment_with(o, false, true, &ids));
        assert_eq!(o, segment_with(o, true, true, &[5, 9]));
        let kept = segment_with(o, true, false, &ids);
        assert!(kept.image_keep);
        assert_eq!(o.image_rows, kept.image_rows);
        assert_eq!(2, segment_with(o, true, true, &ids).image_rows);
    }
}
