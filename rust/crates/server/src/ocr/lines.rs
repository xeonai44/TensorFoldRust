//! A page's blocks as plain-text lines with estimated quads, and a line's
//! estimated words (docs/api.md OCR: Estimates).
//!
//! Port of `zig/src/server/ocr/lines.zig` (123 lines).

use super::geometry::{self, Unreadable};
use super::markdown;
use super::types::{OcrLine, OcrPage};
use tensorfold_engine::ocr::{Geometry, Quad};

/// One whitespace-separated word of a line and its estimated quad (None
/// when the line has none).
///
/// Upstream: `lines.zig:10  pub const Word`.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub text: Vec<u8>,
    pub quad: Option<Quad>,
}

/// The page's lines in reading order; `Unreadable` only for a block quad
/// that is not finite.
///
/// Upstream: `lines.zig:13  pub fn fromBlocks`.
///
/// # Errors
/// [`Unreadable`] for a non-finite coordinate in a block quad.
pub fn from_blocks(
    page: &OcrPage,
    geo: Geometry,
) -> Result<Vec<OcrLine>, Unreadable> {
    let mut out = Vec::new();
    for (i, b) in page.blocks.iter().enumerate() {
        if b.kind == tensorfold_engine::ocr::Kind::Picture {
            continue;
        }
        let block = i as u32;
        let texts = markdown::plain_lines(&b.content);
        if texts.is_empty() {
            continue;
        }
        let quad = if geo == Geometry::None { None } else { b.quad };
        let n = texts.len() as f32;
        for (k, text) in texts.into_iter().enumerate() {
            let band: Option<Quad> = if let Some(q) = quad {
                let t0 = k as f32 / n;
                let t1 = (k + 1) as f32 / n;
                Some([
                    lerp(q[0], q[3], t0),
                    lerp(q[1], q[2], t0),
                    lerp(q[1], q[2], t1),
                    lerp(q[0], q[3], t1),
                ])
            } else {
                None
            };
            let checked = match band {
                Some(v) => Some(geometry::validate(v, page.width, page.height)?),
                None => None,
            };
            out.push(OcrLine::new(text, checked, block));
        }
    }
    Ok(out)
}

/// The line's words, its quad cut along TL->TR and BL->BR in proportion to
/// each word's Unicode scalar count.
///
/// Upstream: `lines.zig:37  pub fn words`.
///
/// # Errors
/// [`Unreadable`] for a non-finite derived coordinate.
pub fn words(line: &OcrLine, width: u32, height: u32) -> Result<Vec<Word>, Unreadable> {
    let mut out = Vec::new();
    let mut total = 0usize;
    let mut it = Split {
        s: &line.text,
        i: 0,
    };
    while let Some(w) = it.next() {
        total += scalars(w);
        out.push(Word {
            text: w.to_vec(),
            quad: None,
        });
    }
    let Some(q) = line.quad else {
        return Ok(out);
    };
    let sum = total as f32;
    let mut done = 0usize;
    for w in &mut out {
        let t0 = done as f32 / sum;
        done += scalars(&w.text);
        let t1 = done as f32 / sum;
        let quad = [
            lerp(q[0], q[1], t0),
            lerp(q[0], q[1], t1),
            lerp(q[3], q[2], t1),
            lerp(q[3], q[2], t0),
        ];
        w.quad = Some(geometry::validate(quad, width, height)?);
    }
    Ok(out)
}

/// The point at `t` from `p` to `r`; exactly `p` at 0 and `r` at 1.
///
/// Upstream: `lines.zig:58  fn lerp`.
fn lerp(p: [f32; 2], r: [f32; 2], t: f32) -> [f32; 2] {
    [
        (1.0 - t) * p[0] + t * r[0],
        (1.0 - t) * p[1] + t * r[1],
    ]
}

/// `s` without the leading and trailing whitespace Python's `str.strip()`
/// removes (Unicode, as `Split`'s).
///
/// Upstream: `lines.zig:63  pub fn trimSpace`.
pub fn trim_space(s: &[u8]) -> &[u8] {
    let mut i = 0usize;
    let mut start: Option<usize> = None;
    let mut end = 0usize;
    while i < s.len() {
        let n = Split::space(&s[i..]);
        let step = if n > 0 { n } else { char_len(&s[i..]) };
        if n == 0 {
            if start.is_none() {
                start = Some(i);
            }
            end = i + step;
        }
        i += step;
    }
    match start {
        Some(b) => &s[b..end],
        None => &s[s.len()..],
    }
}

/// Words between runs of the whitespace Python's `str.split()` splits on; a
/// byte that is not UTF-8 is a word byte.
///
/// Upstream: `lines.zig:80  const Split`.
struct Split<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Split<'a> {
    fn next(&mut self) -> Option<&'a [u8]> {
        while self.i < self.s.len() {
            let n = Split::space(&self.s[self.i..]);
            if n == 0 {
                break;
            }
            self.i += n;
        }
        if self.i == self.s.len() {
            return None;
        }
        let start = self.i;
        while self.i < self.s.len() && Split::space(&self.s[self.i..]) == 0 {
            self.i += char_len(&self.s[self.i..]);
        }
        Some(&self.s[start..self.i])
    }

    /// The byte length of the whitespace character that starts `s`, or 0.
    fn space(s: &[u8]) -> usize {
        if s.is_empty() {
            return 0;
        }
        let n = char_len(s);
        if n == 1 && s[0] >= 0x80 {
            return 0; // a stray byte, not U+0080..U+00FF
        }
        let cp: u32 = if n == 1 {
            u32::from(s[0])
        } else {
            match std::str::from_utf8(&s[..n]) {
                Ok(text) => text.chars().next().map_or(0, u32::from),
                Err(_) => return 0,
            }
        };
        let is = matches!(cp,
            0x09..=0x0d | 0x1c..=0x20 | 0x85 | 0xa0 | 0x1680 | 0x2000..=0x200a
            | 0x2028 | 0x2029 | 0x202f | 0x205f | 0x3000);
        if is { n } else { 0 }
    }
}

/// The bytes of the UTF-8 character that starts `s`; 1 for a byte that does
/// not start a whole one.
///
/// Upstream: `lines.zig:112  fn charLen`.
fn char_len(s: &[u8]) -> usize {
    let Some(&b) = s.first() else {
        return 0;
    };
    let n = if b < 0x80 {
        1
    } else if b & 0xe0 == 0xc0 {
        2
    } else if b & 0xf0 == 0xe0 {
        3
    } else if b & 0xf8 == 0xf0 {
        4
    } else {
        return 1;
    };
    if n > s.len() {
        return 1;
    }
    if std::str::from_utf8(&s[..n]).is_err() {
        return 1;
    }
    n
}

/// Unicode scalar values in `s`; bytes when it is not valid UTF-8.
///
/// Upstream: `lines.zig:121  fn scalars`.
fn scalars(s: &[u8]) -> usize {
    match std::str::from_utf8(s) {
        Ok(text) => text.chars().count(),
        Err(_) => s.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::types::OcrPage;
    use tensorfold_engine::ocr::{Geometry, Kind, OcrBlock};

    fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Quad {
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }

    fn expect_quad(want: Quad, got: Option<Quad>) {
        let q = got.expect("a quad");
        for (w, p) in want.iter().zip(q.iter()) {
            assert!((w[0] - p[0]).abs() < 1e-4);
            assert!((w[1] - p[1]).abs() < 1e-4);
        }
    }

    /// Every quad passes validation unchanged against the page: simple,
    /// convex, 1 px^2 or more, inside the frame.
    fn expect_valid(q: Option<Quad>, w: u32, h: u32) {
        let Some(v) = q else { return };
        assert!(geometry::is_simple_convex(v));
        assert_eq!(geometry::validate(v, w, h).unwrap(), v);
    }

    fn page(blocks: Vec<OcrBlock>, w: u32, h: u32) -> OcrPage {
        OcrPage {
            index: 0,
            width: w,
            height: h,
            dpi: 72,
            blocks,
            doc_pages: 1,
        }
    }

    fn block(content: &[u8], quad: Option<Quad>, kind: Kind) -> OcrBlock {
        OcrBlock {
            content: content.to_vec(),
            quad,
            kind,
        }
    }

    #[test]
    fn a_block_readers_lines_split_the_block_into_equal_bands_first_line_at_the_top_edge() {
        // upstream lines_test.zig:35
        let blocks = vec![
            block(b"# Title", Some(rect(10.0, 0.0, 110.0, 12.0)), Kind::Title),
            block(b"", Some(rect(0.0, 20.0, 50.0, 60.0)), Kind::Picture),
            block(
                b"one\n**two**\n\nthree",
                Some(rect(0.0, 30.0, 100.0, 60.0)),
                Kind::Text,
            ),
        ];
        let p = page(blocks, 200, 100);
        let got = from_blocks(&p, Geometry::Block).unwrap();
        assert_eq!(got.len(), 4);
        assert_eq!(got[0].text, b"Title");
        expect_quad(rect(10.0, 0.0, 110.0, 12.0), got[0].quad);
        assert_eq!(got[0].block, 0);
        let want = ["one", "two", "three"];
        for (k, (l, text)) in got[1..].iter().zip(want.iter()).enumerate() {
            assert_eq!(l.text, text.as_bytes());
            assert_eq!(l.block, 2);
            assert_eq!(l.score, 1.0);
            let y = 30.0 + 10.0 * k as f32;
            expect_quad(rect(0.0, y, 100.0, y + 10.0), l.quad);
        }
        for l in &got {
            expect_valid(l.quad, 200, 100);
        }
    }

    #[test]
    fn a_rotated_block_splits_along_its_tl_to_bl_edge_in_reading_order() {
        // upstream lines_test.zig:57
        let blocks = vec![block(
            b"first\nsecond",
            Some([[30.0, 0.0], [30.0, 100.0], [0.0, 100.0], [0.0, 0.0]]),
            Kind::Text,
        )];
        let p = page(blocks, 100, 100);
        let got = from_blocks(&p, Geometry::Block).unwrap();
        assert_eq!(got.len(), 2);
        expect_quad(
            [[30.0, 0.0], [30.0, 100.0], [15.0, 100.0], [15.0, 0.0]],
            got[0].quad,
        );
        expect_quad(
            [[15.0, 0.0], [15.0, 100.0], [0.0, 100.0], [0.0, 0.0]],
            got[1].quad,
        );
        for l in &got {
            expect_valid(l.quad, 100, 100);
        }
    }

    #[test]
    fn an_f32_band_that_collapses_is_repaired_to_1_px() {
        // upstream lines_test.zig:72
        let top = f32::from_bits(8191.0f32.to_bits() + 1);
        let blocks = vec![block(
            b"a\nb",
            Some(rect(0.0, 8191.0, 2048.0, top)),
            Kind::Text,
        )];
        assert!(geometry::is_simple_convex(blocks[0].quad.unwrap()));
        let p = page(blocks, 2048, 8192);
        let got = from_blocks(&p, Geometry::Block).unwrap();
        assert_eq!(got.len(), 2);
        let mut repaired = 0;
        for l in &got {
            expect_valid(l.quad, 2048, 8192);
            let b = geometry::min_max(l.quad.unwrap());
            if b[3] - b[1] == 1.0 {
                repaired += 1;
            }
            assert!(b[1] >= 8191.0 && b[3] <= 8192.0);
        }
        assert!(repaired >= 1);
    }

    #[test]
    fn a_geometry_less_readers_lines_keep_a_null_quad() {
        // upstream lines_test.zig:86
        let blocks = vec![block(
            b"# Page\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n$$\nx^2\n$$",
            None,
            Kind::Page,
        )];
        let p = page(blocks, 100, 100);
        let got = from_blocks(&p, Geometry::None).unwrap();
        let want = ["Page", "a\tb", "1\t2", "x^2"];
        assert_eq!(got.len(), want.len());
        for (l, text) in got.iter().zip(want.iter()) {
            assert_eq!(l.text, text.as_bytes());
            assert!(l.quad.is_none());
            assert_eq!(l.block, 0);
        }
    }

    #[test]
    fn words_split_the_line_by_unicode_scalar_count_not_bytes() {
        // upstream lines_test.zig:100
        let line = OcrLine::new("héllo  wörld\tab".into(), Some(rect(0.0, 0.0, 120.0, 10.0)), 0);
        let got = words(&line, 200, 100).unwrap();
        assert_eq!(got.len(), 3);
        assert_eq!(got[0].text, "héllo".as_bytes());
        assert_eq!(got[1].text, "wörld".as_bytes());
        assert_eq!(got[2].text, b"ab");
        expect_quad(rect(0.0, 0.0, 50.0, 10.0), got[0].quad);
        expect_quad(rect(50.0, 0.0, 100.0, 10.0), got[1].quad);
        expect_quad(rect(100.0, 0.0, 120.0, 10.0), got[2].quad);
        for w in &got {
            expect_valid(w.quad, 200, 100);
        }
    }

    #[test]
    fn words_follow_the_reading_direction_and_keep_a_null_quad() {
        // upstream lines_test.zig:113
        let turned = OcrLine::new(
            b"ab cd".to_vec(),
            Some([[100.0, 10.0], [0.0, 10.0], [0.0, 0.0], [100.0, 0.0]]),
            1,
        );
        let got = words(&turned, 100, 100).unwrap();
        expect_quad(
            [[100.0, 10.0], [50.0, 10.0], [50.0, 0.0], [100.0, 0.0]],
            got[0].quad,
        );
        expect_quad(
            [[50.0, 10.0], [0.0, 10.0], [0.0, 0.0], [50.0, 0.0]],
            got[1].quad,
        );
        let bare = words(&OcrLine::new(b"x y".to_vec(), None, 0), 100, 100).unwrap();
        assert_eq!(bare.len(), 2);
        for w in &bare {
            assert!(w.quad.is_none());
        }
        let thin = words(
            &OcrLine::new(b"a b c d".to_vec(), Some(rect(99.0, 0.0, 100.0, 10.0)), 0),
            100,
            100,
        )
        .unwrap();
        for w in &thin {
            expect_valid(w.quad, 100, 100);
        }
    }

    #[test]
    fn words_split_on_unicode_whitespace_as_pythons_str_split_does() {
        // upstream lines_test.zig:135
        let nbsp = words(
            &OcrLine::new("one\u{00A0}two".into(), Some(rect(0.0, 0.0, 60.0, 10.0)), 0),
            100,
            100,
        )
        .unwrap();
        assert_eq!(nbsp.len(), 2);
        assert_eq!(nbsp[0].text, b"one");
        assert_eq!(nbsp[1].text, b"two");
        expect_quad(rect(0.0, 0.0, 30.0, 10.0), nbsp[0].quad);
        expect_quad(rect(30.0, 0.0, 60.0, 10.0), nbsp[1].quad);
        let text = b"a\xe3\x80\x80b\xe2\x80\x89c\x0bd\x0ce\xc2\x85f\xe2\x80\xafg\xe2\x80\xa8h \xffi\x85j".to_vec();
        let got = words(&OcrLine::new(text, None, 0), 100, 100).unwrap();
        let want: [&[u8]; 9] = [
            b"a",
            b"b",
            b"c",
            b"d",
            b"e",
            b"f",
            b"g",
            b"h",
            b"\xffi\x85j",
        ];
        assert_eq!(got.len(), want.len());
        for (w, s) in got.iter().zip(want.iter()) {
            assert_eq!(w.text, *s);
        }
        // zero-width space (U+200B) is not whitespace to Python either
        let zw = words(
            &OcrLine::new("a\u{200B}b".into(), None, 0),
            100,
            100,
        )
        .unwrap();
        assert_eq!(zw.len(), 1);
    }

    /// Port-added: `trimSpace` drops only Python's whitespace and keeps a
    /// stray byte as a word byte.
    #[test]
    fn trim_space_trims_unicode_whitespace_not_zero_width_space() {
        assert_eq!(trim_space(" \u{00a0}x\u{3000} ".as_bytes()), "x".as_bytes());
        assert_eq!(trim_space(" a\u{200b} ".as_bytes()), "a\u{200b}".as_bytes());
        assert_eq!(trim_space(b"  "), b"");
    }
}
