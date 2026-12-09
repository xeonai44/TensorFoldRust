//! Qwen-VL's M-RoPE positions: each prompt row's (t, h, w) from its images,
//! and the shift its later rows carry.
//!
//! Port of `zig/src/core/qwen_vl/rope.zig` (123 lines).

/// Images one request holds at most (the server's `--vision-max-images`
/// bound).
pub const MAX_IMAGES: usize = 64;

/// One image's rows from `at`: `rows` x `cols` merged places, all at text
/// position `base` plus their row and column (upstream rope.zig:8 Span).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub at: u32,
    pub rows: u32,
    pub cols: u32,
    pub base: i32,
}

/// The tokens around an image's rows, and the one each row holds
/// (upstream rope.zig:11 Ids).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ids {
    pub start: u32,
    pub image: u32,
    pub end: u32,
}

/// One image's place in the prompt (upstream rope.zig:69 Img): where its
/// placeholders start, its grid's height and width, and how many tokens it
/// takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Image {
    pub at: u32,
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
}

/// The placeholder refusal (upstream's `error.BadImagePlaceholders`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BadImagePlaceholders;

impl std::fmt::Display for BadImagePlaceholders {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadImagePlaceholders")
    }
}

impl std::error::Error for BadImagePlaceholders {}

/// `get_rope_index` for one stream: text counts up, an image sits at one
/// position, text resumes past its larger side (upstream rope.zig:14
/// Layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub spans: [Span; MAX_IMAGES],
    pub count: u32,
    /// a row past every image sits at its index plus this (decode rows,
    /// drafts, later turns)
    pub shift: i32,
}

impl Default for Layout {
    fn default() -> Layout {
        Layout {
            spans: [Span::default(); MAX_IMAGES],
            count: 0,
            shift: 0,
        }
    }
}

impl Layout {
    /// The layout of `prompt` for `images` (prompt order), each placeholder
    /// run checked (upstream rope.zig:20 init).
    pub fn init(
        prompt: &[u32],
        images: &[Image],
        ids: Ids,
        merge: u32,
    ) -> Result<Layout, BadImagePlaceholders> {
        let mut l = Layout::default();
        if images.len() > MAX_IMAGES {
            return Err(BadImagePlaceholders);
        }
        let mut cursor: usize = 0;
        for img in images {
            if merge == 0 || img.gh % merge != 0 || img.gw % merge != 0 {
                return Err(BadImagePlaceholders);
            }
            let rows = img.gh / merge;
            let cols = img.gw / merge;
            let n: usize = rows as usize * cols as usize;
            let at: usize = img.at as usize;
            if n == 0 || n != img.tokens as usize || at == 0 || at < cursor + 1 || at + n >= prompt.len()
            {
                return Err(BadImagePlaceholders);
            }
            if prompt[at - 1] != ids.start || prompt[at + n] != ids.end {
                return Err(BadImagePlaceholders);
            }
            for t in &prompt[at..][..n] {
                if *t != ids.image {
                    return Err(BadImagePlaceholders);
                }
            }
            let base = at as i32 + l.shift;
            l.spans[l.count as usize] = Span {
                at: img.at,
                rows,
                cols,
                base,
            };
            l.count += 1;
            l.shift = base + rows.max(cols) as i32 - (at + n) as i32;
            cursor = at + n;
        }
        Ok(l)
    }

    /// Row `p`'s (t, h, w): an image row's place in its grid, any other row
    /// its index shifted past earlier images (upstream rope.zig:43
    /// position).
    pub fn position(&self, p: u32) -> [i32; 3] {
        let mut shift: i32 = 0;
        for s in &self.spans[..self.count as usize] {
            if p < s.at {
                break;
            }
            let k = p - s.at;
            if k < s.rows * s.cols {
                return [
                    s.base,
                    s.base + (k / s.cols) as i32,
                    s.base + (k % s.cols) as i32,
                ];
            }
            shift = s.base + s.rows.max(s.cols) as i32 - (s.at + s.rows * s.cols) as i32;
        }
        let t = p as i32 + shift;
        [t, t, t]
    }

    /// Whether rows [first, first + n) hold an image row (upstream
    /// rope.zig:56 holds).
    pub fn holds(&self, first: u32, n: u32) -> bool {
        self.spans[..self.count as usize]
            .iter()
            .any(|s| s.at < first + n && first < s.at + s.rows * s.cols)
    }
}

/// The axis (0 t, 1 h, 2 w) of rotary pair `d` under interleaved sections:
/// h at d % 3 == 1, w at d % 3 == 2, inside (upstream rope.zig:63 axis).
pub fn axis(d: u32, sections: [u32; 3]) -> u32 {
    if d % 3 == 1 && d < 3 * sections[1] {
        return 1;
    }
    if d % 3 == 2 && d < 3 * sections[2] {
        return 2;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    const MARKS: Ids = Ids {
        start: 50,
        image: 51,
        end: 52,
    };

    #[test]
    fn text_counts_up_an_image_sits_at_one_position_with_its_grid_text_resumes_past_its_larger_side() {
        // upstream rope.zig:72's test
        let prompt = [7u32, 50, 51, 51, 51, 51, 51, 51, 52, 9];
        let l = Layout::init(
            &prompt,
            &[Image { at: 2, gh: 4, gw: 6, tokens: 6 }],
            MARKS,
            2,
        )
        .unwrap();
        assert_eq!(l.shift, -3);
        let mut t = [0i32; 10];
        let mut h = [0i32; 10];
        let mut w = [0i32; 10];
        for (p, (a, (b, c))) in (0..10).map(|p| {
            let x = l.position(p as u32);
            (x[0], (x[1], x[2]))
        }).enumerate() {
            t[p] = a;
            h[p] = b;
            w[p] = c;
        }
        assert_eq!(t, [0, 1, 2, 2, 2, 2, 2, 2, 5, 6]);
        assert_eq!(h, [0, 1, 2, 2, 2, 3, 3, 3, 5, 6]);
        assert_eq!(w, [0, 1, 2, 3, 4, 2, 3, 4, 5, 6]);
        assert_eq!(l.position(100), [97, 97, 97]); // a decode row
        assert!(l.holds(0, 3) && l.holds(7, 1) && !l.holds(8, 2) && !l.holds(0, 2));
    }

    #[test]
    fn two_images_shift_the_text_after_each_and_an_empty_layout_is_the_identity() {
        // upstream rope.zig:92's test
        let prompt = [50u32, 51, 51, 51, 52, 8, 50, 51, 51, 51, 51, 52, 9];
        let l = Layout::init(
            &prompt,
            &[
                Image { at: 1, gh: 6, gw: 2, tokens: 3 },
                Image { at: 7, gh: 4, gw: 4, tokens: 4 },
            ],
            MARKS,
            2,
        )
        .unwrap();
        assert_eq!(l.position(3), [1, 3, 1]); // the first image's last row
        assert_eq!(l.position(4), [4, 4, 4]); // its end marker: base 1 + 3 rows
        assert_eq!(l.position(9), [7, 8, 7]); // the second image's second row, first column
        assert_eq!(l.position(11), [9, 9, 9]); // base 7 + 2
        assert_eq!(l.position(12), [10, 10, 10]);
        assert_eq!(l.shift, -2);
        assert_eq!(Layout::default().position(41), [41, 41, 41]);
    }

    #[test]
    fn placeholders_that_do_not_match_their_images_are_refused() {
        // upstream rope.zig:106's test
        let good = [50u32, 51, 51, 52];
        let one = [Image { at: 1, gh: 2, gw: 4, tokens: 2 }];
        Layout::init(&good, &one, MARKS, 2).unwrap();
        for p in [
            &[49u32, 51, 51, 52][..],
            &[50, 51, 51, 53],
            &[50, 51, 7, 52],
            &[50, 51, 51],
        ] {
            assert_eq!(
                Layout::init(p, &one, MARKS, 2).err(),
                Some(BadImagePlaceholders),
                "{p:?}"
            );
        }
        assert!(Layout::init(&good, &[Image { at: 1, gh: 2, gw: 4, tokens: 3 }], MARKS, 2).is_err());
        assert!(Layout::init(&good, &[Image { at: 0, gh: 2, gw: 4, tokens: 2 }], MARKS, 2).is_err());
    }

    #[test]
    fn the_27bs_sections_interleave_over_32_pairs() {
        // upstream rope.zig:116's test
        let mut count = [0u32; 3];
        for d in 0..32 {
            count[axis(d, [11, 11, 10]) as usize] += 1;
        }
        assert_eq!(count, [11, 11, 10]);
        assert_eq!(axis(31, [11, 11, 10]), 1);
        assert_eq!(axis(30, [11, 11, 10]), 0);
        assert_eq!(axis(29, [11, 11, 10]), 2);
    }
}
