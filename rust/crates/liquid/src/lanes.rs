//! The Liquid families' lane backend planning: page counts, chunk cuts and tap rows.
//!
//! Port of `zig/src/families/liquid/cuda_lanes.zig` host-side constants and
//! helpers (`pagesOf`, `cut`, `tapRows`, `Cut`).

/// Positions a page of keys and values holds, in every Liquid family.
pub const PAGE: usize = 512;
/// The widest window a stream verifies: one-row steps and every wider window give a row the same bits.
pub const WINDOW_ROWS: usize = 16;
/// Most marks a chunk taps, in any family.
pub const TAP_CAP: usize = 4;

/// Pages a request holds: its prompt, its reply and one last verify window.
///
/// Upstream: `cuda_lanes.zig:18  pub fn pagesOf`.
#[must_use]
pub fn pages_of(prompt: usize, max_new: usize) -> usize {
    (prompt + max_new + WINDOW_ROWS).div_ceil(PAGE)
}

/// A chunk's end (the grid line, the prompt's end or a cut point) and the cut
/// points inside it it taps, in order.
///
/// Upstream: `cuda_lanes.zig:26  pub const Cut`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    pub end: usize,
    pub at: [usize; TAP_CAP],
    pub n: usize,
}

impl Default for Cut {
    fn default() -> Cut {
        Cut {
            end: 0,
            at: [0; TAP_CAP],
            n: 0,
        }
    }
}

impl Cut {
    /// Upstream: `cuda_lanes.zig:32  pub fn taps`.
    #[must_use]
    pub fn taps(&self) -> &[usize] {
        &self.at[..self.n]
    }
}

/// Chunk bounds and tap points: the first `most` marks/message starts are
/// tapped; the next ends the chunk.
///
/// Upstream: `cuda_lanes.zig:36  pub fn cut`.
#[must_use]
pub fn cut(at: usize, len: usize, marks: &[u32], chunks: &[u32], rows: usize, most: usize) -> Cut {
    let mut c = Cut {
        end: len.min((at / rows + 1) * rows),
        ..Cut::default()
    };
    let mut from = at;
    loop {
        let mut next: Option<usize> = None;
        for &mk in marks {
            let mk = mk as usize;
            if mk > from && mk < c.end && next.is_none_or(|n| mk < n) {
                next = Some(mk);
            }
        }
        for &ck in chunks {
            let ck = ck as usize;
            if ck > from && ck < c.end && next.is_none_or(|n| ck < n) {
                next = Some(ck);
            }
        }
        let Some(point) = next else { break };
        if c.n == most {
            c.end = point;
            break;
        }
        c.at[c.n] = point;
        c.n += 1;
        from = point;
    }
    c
}

/// Tap rows forward snapshots: only a registered hook can use them; a cache-off
/// pass asks for none.
///
/// Upstream: `cuda_lanes.zig:60  pub fn tapRows`.
pub fn tap_rows<'a>(
    at: usize,
    c: &Cut,
    hook: bool,
    rows: &'a mut [usize; TAP_CAP],
) -> &'a [usize] {
    if !hook {
        return &[];
    }
    for (j, &p) in c.taps().iter().enumerate() {
        rows[j] = p - at - 1;
    }
    &rows[..c.n]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_lanes.zig:516  test "a request holds its prompt, its reply and one verify window in whole pages"`.
    #[test]
    fn a_request_holds_its_prompt_its_reply_and_one_verify_window_in_whole_pages() {
        assert_eq!(pages_of(1, 1), 1);
        assert_eq!(pages_of(400, 96), 1);
        assert_eq!(pages_of(400, 97), 2);
        assert_eq!(pages_of(32768, 0), 65);
    }

    /// Upstream: `cuda_lanes.zig:523  test "a chunk taps marks and message starts, up to its family's most, and ends at the next one, the grid line or the end"`.
    #[test]
    fn a_chunk_taps_marks_and_message_starts_up_to_its_familys_most_and_ends_at_the_next_one_the_grid_line_or_the_end()
    {
        struct Case {
            at: usize,
            len: usize,
            marks: &'static [u32],
            chunks: &'static [u32],
            most: usize,
            end: usize,
            taps: &'static [usize],
        }
        let cases = [
            Case { at: 0, len: 3000, marks: &[], chunks: &[], most: 4, end: 1024, taps: &[] },
            Case { at: 0, len: 3000, marks: &[700], chunks: &[], most: 4, end: 1024, taps: &[700] },
            Case { at: 0, len: 3000, marks: &[700], chunks: &[], most: 0, end: 700, taps: &[] },
            Case { at: 0, len: 3000, marks: &[900, 300, 2900], chunks: &[], most: 4, end: 1024, taps: &[300, 900] },
            Case { at: 0, len: 3000, marks: &[900, 300, 2900], chunks: &[], most: 0, end: 300, taps: &[] },
            Case { at: 0, len: 3000, marks: &[5, 4, 3, 2, 1], chunks: &[], most: 4, end: 5, taps: &[1, 2, 3, 4] },
            Case { at: 9216, len: 10144, marks: &[10050, 10140], chunks: &[], most: 4, end: 10144, taps: &[10050, 10140] },
            Case { at: 2048, len: 2500, marks: &[2100, 2500], chunks: &[], most: 4, end: 2500, taps: &[2100] },
            Case { at: 700, len: 3000, marks: &[700], chunks: &[], most: 4, end: 1024, taps: &[] },
            Case { at: 0, len: 3000, marks: &[], chunks: &[700], most: 4, end: 1024, taps: &[700] },
            Case { at: 0, len: 3000, marks: &[300], chunks: &[900], most: 4, end: 1024, taps: &[300, 900] },
            Case { at: 0, len: 3000, marks: &[], chunks: &[300, 700, 900, 1000, 1023], most: 4, end: 1023, taps: &[300, 700, 900, 1000] },
        ];
        for k in cases {
            let c = cut(k.at, k.len, k.marks, k.chunks, 1024, k.most);
            assert_eq!(k.end, c.end);
            assert_eq!(k.taps, c.taps());
        }
    }

    /// Port-added: tap rows are relative to the chunk start and a hook-off pass asks for none.
    #[test]
    fn port_added_tap_rows_are_relative_to_the_chunk_and_hooks_off_asks_for_none() {
        let c = cut(0, 2500, &[], &[100, 200, 300, 400, 500], 1024, 4);
        let mut rows = [0usize; TAP_CAP];
        assert_eq!(tap_rows(0, &c, true, &mut rows), &[99, 199, 299, 399]);
        assert_eq!(tap_rows(0, &c, false, &mut rows), &[] as &[usize]);
        assert_eq!(c.end, 500);
    }
}
