//! Request byte ranges travel with strings, independently of their contents.
//!
//! Port of `zig/src/core/template/provenance.zig` (136 lines). The render
//! arena's ownership becomes Rust's: a [`Str`] owns its spans, so upstream's
//! `accumulator` back-pointer and the retain-before-append trick are not
//! needed.

use std::borrow::Cow;

/// Half-open byte offsets, sorted and disjoint. Adjacent ranges may remain
/// separate.
pub type Span = [usize; 2];

/// The offset of `bytes` inside `source`, by address (both slices' pointers),
/// or None when it is not a subslice.
fn substring_offset(source: &[u8], bytes: &[u8]) -> Option<usize> {
    let base = source.as_ptr() as usize;
    let address = bytes.as_ptr() as usize;
    if address < base {
        return None;
    }
    let start = address - base;
    if start > source.len() || bytes.len() > source.len() - start {
        return None;
    }
    Some(start)
}

/// A string with the byte ranges of the request text it came from.
///
/// Upstream: `provenance.zig:17  pub const Str`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Str<'a> {
    pub s: Cow<'a, [u8]>,
    pub safe: bool,
    pub spans: Vec<Span>,
}

impl<'a> Str<'a> {
    /// A whole request string's provenance.
    ///
    /// Upstream: `provenance.zig:24  pub fn request`.
    pub fn request(s: &'a [u8]) -> Str<'a> {
        Str::derived(s, !s.is_empty())
    }

    /// A string's provenance: the whole range when it is request bytes.
    ///
    /// Upstream: `provenance.zig:28  pub fn derived`.
    pub fn derived(s: impl Into<Cow<'a, [u8]>>, request_bytes: bool) -> Str<'a> {
        let s = s.into();
        if !request_bytes || s.is_empty() {
            return Str {
                s,
                safe: false,
                spans: Vec::new(),
            };
        }
        let len = s.len();
        Str {
            s,
            safe: false,
            spans: vec![[0, len]],
        }
    }

    /// Whether `[start, end)` touches any request range.
    ///
    /// Upstream: `provenance.zig:35  pub fn overlaps`.
    pub fn overlaps(&self, start: usize, end: usize) -> bool {
        if start == end {
            return false;
        }
        let spans = &self.spans;
        let mut lo: usize = 0;
        let mut hi = spans.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if spans[mid][1] <= start {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        for p in &spans[lo..] {
            if p[0] >= end {
                break;
            }
            if p[1] > start {
                return true;
            }
        }
        false
    }

    /// The provenance of `[start, end)`, clipped to the request ranges.
    ///
    /// Upstream: `provenance.zig:50  pub fn slice`.
    pub fn slice(&self, start: usize, end: usize) -> Str<'a> {
        assert!(start <= end && end <= self.s.len());
        if start == end {
            return Str {
                s: match &self.s {
                    Cow::Borrowed(b) => Cow::Borrowed(&b[start..end]),
                    Cow::Owned(o) => Cow::Owned(o[start..end].to_vec()),
                },
                safe: self.safe,
                spans: Vec::new(),
            };
        }
        let mut spans: Vec<Span> = Vec::new();
        let mut lo: usize = 0;
        let mut hi = self.spans.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.spans[mid][1] <= start {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        for p in &self.spans[lo..] {
            if p[0] >= end {
                break;
            }
            if p[1] > start {
                spans.push([start.max(p[0]) - start, end.min(p[1]) - start]);
            }
        }
        Str {
            s: match &self.s {
                Cow::Borrowed(b) => Cow::Borrowed(&b[start..end]),
                Cow::Owned(o) => Cow::Owned(o[start..end].to_vec()),
            },
            safe: self.safe,
            spans,
        }
    }

    /// A borrowed substring of this string, including an empty substring at
    /// its end.
    ///
    /// Upstream: `provenance.zig:68  pub fn part`.
    pub fn part(&self, bytes: &'a [u8]) -> Str<'a> {
        match substring_offset(&self.s, bytes) {
            None => Str::request(bytes),
            Some(start) => self.slice(start, start + bytes.len()),
        }
    }
}

/// Monotone substring operations visit each source range once, even for
/// fragmented request strings.
///
/// Upstream: `provenance.zig:75  pub const Cursor`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cursor<'a> {
    pub source: Str<'a>,
    pub index: usize,
}

impl<'a> Cursor<'a> {
    /// A substring, reusing the already-visited source ranges.
    ///
    /// Upstream: `provenance.zig:79  pub fn part`.
    pub fn part(&mut self, bytes: &'a [u8]) -> Str<'a> {
        let Some(start) = substring_offset(&self.source.s, bytes) else {
            return Str::request(bytes);
        };
        let end = start + bytes.len();
        if start == end {
            return Str {
                s: Cow::Borrowed(bytes),
                safe: self.source.safe,
                spans: Vec::new(),
            };
        }
        while self.index < self.source.spans.len() && self.source.spans[self.index][1] <= start {
            self.index += 1;
        }
        let mut spans: Vec<Span> = Vec::new();
        for p in &self.source.spans[self.index..] {
            if p[0] >= end {
                break;
            }
            if p[1] > start {
                spans.push([start.max(p[0]) - start, end.min(p[1]) - start]);
            }
        }
        Str {
            s: Cow::Borrowed(bytes),
            safe: self.source.safe,
            spans,
        }
    }
}

/// The render accumulator: text and the request ranges it covers.
///
/// Upstream: `provenance.zig:93  pub const Buffer`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Buffer {
    pub text: Vec<u8>,
    pub spans: Vec<Span>,
    pub span_steps: usize,
}

impl Buffer {
    /// Append literal text, with no request range.
    ///
    /// Upstream: `provenance.zig:99  pub fn literal`.
    pub fn literal(&mut self, s: &[u8]) {
        self.text.extend_from_slice(s);
    }

    /// Append a string, offsetting its spans.
    ///
    /// Upstream: `provenance.zig:103  pub fn append`.
    pub fn append(&mut self, s: &Str<'_>) {
        let offset = self.text.len();
        self.text.extend_from_slice(&s.s);
        for p in &s.spans {
            // Never mutate an earlier range: an accumulator's prior value may
            // still refer to it.
            self.spans.push([offset + p[0], offset + p[1]]);
            self.span_steps += 1;
        }
    }

    /// [`append`](Buffer::append): Rust's growth is already safe for prior
    /// `Str` values, which own their spans.
    ///
    /// Upstream: `provenance.zig:115  pub fn appendRetained`.
    pub fn append_retained(&mut self, s: &Str<'_>) {
        self.append(s);
    }

    /// The buffer's text with its spans.
    ///
    /// Upstream: `provenance.zig:126  pub fn str`.
    pub fn str(&self) -> Str<'_> {
        Str {
            s: Cow::Borrowed(&self.text),
            safe: false,
            spans: self.spans.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for this file; this one pins the requested range,
    /// the clipped slice, overlap and the fallback part.
    #[test]
    fn request_spans_travel_with_strings() {
        let text = b"hello world";
        let whole = Str::request(text);
        assert_eq!(whole.spans, [[0, 11]]);
        assert_eq!(Str::request(b"").spans, Vec::<Span>::new());
        let s = Str {
            s: text.into(),
            safe: false,
            spans: vec![[0, 3], [5, 8]],
        };
        assert_eq!(s.slice(2, 6).spans, [[0, 1], [3, 4]]);
        assert_eq!(s.slice(2, 2).spans, Vec::<Span>::new());
        assert!(s.overlaps(2, 6));
        assert!(s.overlaps(2, 5));
        assert!(
            !s.overlaps(3, 5),
            "adjacent half-open ranges do not overlap"
        );
        assert!(!s.overlaps(8, 9));
        assert!(!s.overlaps(4, 4));
        // a substring of the source keeps the clipped spans; one outside is a
        // fresh request
        assert_eq!(s.part(&text[5..8]).spans, [[0, 3]]);
        assert_eq!(s.part(b"nope").spans, [[0, 4]]);
    }

    /// Upstream has no walk for the cursor; this one pins its monotone reuse.
    #[test]
    fn the_cursor_visits_ranges_once() {
        let text = b"0123456789";
        let source = Str {
            s: text.into(),
            safe: true,
            spans: vec![[0, 2], [3, 5], [7, 9]],
        };
        let mut c = Cursor { source, index: 0 };
        let first = c.part(&text[3..6]);
        assert_eq!(first.spans, [[0, 2]]);
        assert!(first.safe);
        let second = c.part(&text[7..10]);
        assert_eq!(second.spans, [[0, 2]]);
        assert_eq!(c.index, 2);
        let outside = c.part(b"zz");
        assert_eq!(outside.spans, [[0, 2]]);
    }

    /// Upstream has no walk for the accumulator; this one pins the span
    /// offsets and the rendered view.
    #[test]
    fn the_buffer_offsets_spans() {
        let mut b = Buffer::default();
        b.literal(b"ab");
        b.append(&Str {
            s: b"cd"[..].into(),
            safe: false,
            spans: vec![[0, 1]],
        });
        assert_eq!(b.text, b"abcd");
        assert_eq!(b.spans, [[2, 3]]);
        assert_eq!(b.span_steps, 1);
        b.append_retained(&Str {
            s: b"ef"[..].into(),
            safe: false,
            spans: vec![[1, 2]],
        });
        assert_eq!(b.spans, [[2, 3], [5, 6]]);
        let view = b.str();
        assert_eq!(view.s.as_ref(), b"abcdef");
        assert_eq!(view.spans, b.spans);
    }
}
