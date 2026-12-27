//! A lane round on a Nemotron HIP rank: window and plan geometry, the
//! plan-buffer layout, and the vocabulary check before any plan is written.
//!
//! Host subset of `zig/src/families/nemotron/hip/round.zig` (300 lines) and
//! its four host tests. The launches and plan upload stay device-bound gaps.

/// Rows a stream's window holds by default: the pending token and three
/// drafts (`round.zig:12  default_window`).
pub const DEFAULT_WINDOW: usize = 4;
/// Rows a lone stream's window holds at most when `--mtp-drafts` opts in past
/// three (`round.zig:15  max_window`).
pub const MAX_WINDOW: usize = 16;
/// Shared round row ceiling up to eight streams (`round.zig:18  shared_cap_rows`).
pub const SHARED_CAP_ROWS: usize = 32;
/// Shortest span the attention walk covers (`round.zig:31  min_span`).
pub const MIN_SPAN: usize = 128;

/// Window rows for a policy's `--mtp-drafts`: four up to three drafts (exact
/// baseline), else `asked + 1` up to sixteen (`round.zig:21  windowFor`).
#[must_use]
pub fn window_for(asked: u8) -> usize {
    if asked <= 3 {
        DEFAULT_WINDOW
    } else {
        (usize::from(asked) + 1).min(MAX_WINDOW)
    }
}

/// Plan rows for `streams` and `window`: at least `streams * default_window`,
/// and up to `shared_cap_rows` past four (`round.zig:26  planRows`).
#[must_use]
pub fn plan_rows(streams: usize, window: usize) -> usize {
    if window <= DEFAULT_WINDOW {
        return streams * window;
    }
    (streams * window)
        .min(SHARED_CAP_ROWS)
        .max(streams * DEFAULT_WINDOW)
}

/// Where each array sits in the plan buffer, in 4-byte words (the 8-byte
/// array on even words) (`round.zig:45  const Layout`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub tokens: usize,
    pub pos: usize,
    pub slot: usize,
    pub first: usize,
    pub count: usize,
    pub desc: usize,
    pub words: usize,
}

impl Layout {
    /// Upstream: `round.zig:54  fn of`.
    #[must_use]
    pub fn of(rows: usize, slots: usize) -> Layout {
        let tokens = 0;
        let pos = rows;
        let slot = 2 * rows;
        let first = 3 * rows;
        let count = first + slots;
        let desc = (count + slots + 1) & !1usize;
        let words = desc + 2 * slots;
        Layout {
            tokens,
            pos,
            slot,
            first,
            count,
            desc,
            words,
        }
    }
}

/// Device bytes a plan of `rows` rows over `slots` streams holds
/// (`round.zig:66  pub fn deviceBytes`).
#[must_use]
pub fn device_bytes(rows: usize, slots: usize) -> usize {
    4 * Layout::of(rows, slots).words
}

/// One stream's window of a round: its rows' tokens from `pos` (the head's
/// own position for a head round) (`round.zig:41  pub const Window`).
/// Port-adapted: the host window carries its descriptor base address rather
/// than a device `Stream` pointer.
#[derive(Clone, Copy, Debug)]
pub struct Window<'a> {
    pub desc: u64,
    pub pos: usize,
    pub tokens: &'a [u32],
}

/// Why a round's windows were refused (`round.zig:105` and `:109`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundError {
    TokenOutsideVocabulary,
    WindowTooWide,
}

impl std::fmt::Display for RoundError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RoundError::TokenOutsideVocabulary => "TokenOutsideVocabulary",
            RoundError::WindowTooWide => "WindowTooWide",
        })
    }
}

impl std::error::Error for RoundError {}

/// Checks the windows `Plan.send` accepts: every token below `vocab`, a
/// non-empty set within `slots` and `rows` (`round.zig:102  Plan.send`'s
/// guards). Returns `(total, visible)` rows.
///
/// # Errors
/// [`RoundError::TokenOutsideVocabulary`] or [`RoundError::WindowTooWide`].
pub fn check_windows(
    rows: usize,
    slots: usize,
    vocab: usize,
    windows: &[Window<'_>],
) -> Result<(usize, usize), RoundError> {
    let mut total: usize = 0;
    let mut visible: usize = 0;
    for w in windows {
        total += w.tokens.len();
        visible = visible.max(w.pos + w.tokens.len());
        for &t in w.tokens {
            if t as usize >= vocab {
                return Err(RoundError::TokenOutsideVocabulary); // no kernel bounds an id
            }
        }
    }
    if windows.is_empty() || windows.len() > slots || total == 0 || total > rows {
        return Err(RoundError::WindowTooWide);
    }
    Ok((total, visible))
}

/// Writes the round's windows into plan words (`round.zig:113  Plan.send`'s
/// fill loop). `l` must come from `Layout::of(total, windows.len())`.
pub fn fill_words(l: Layout, windows: &[Window<'_>], w: &mut [u32]) {
    let mut at: usize = 0;
    for (s, win) in windows.iter().enumerate() {
        w[l.first + s] = at as u32;
        w[l.count + s] = win.tokens.len() as u32;
        w[l.desc + 2 * s] = win.desc as u32;
        w[l.desc + 2 * s + 1] = (win.desc >> 32) as u32;
        for (i, &t) in win.tokens.iter().enumerate() {
            w[l.tokens + at + i] = t;
            w[l.pos + at + i] = (win.pos + i) as u32;
            w[l.slot + at + i] = s as u32;
        }
        at += win.tokens.len();
    }
}

/// The keys the attention walk covers when the longest row sees `visible`:
/// `min_span` doubled until it holds them, capped at `capacity` rounded to
/// `min_span` (`round.zig:164  pub fn spanOf`).
#[must_use]
pub fn span_of(visible: usize, capacity: usize) -> usize {
    let mut span = MIN_SPAN;
    while span < visible {
        span *= 2;
    }
    let cap = capacity.div_ceil(MIN_SPAN) * MIN_SPAN;
    span.min(cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `round.zig:269` test "the span doubles from the shortest and stops at the capacity".
    #[test]
    fn hip_round_span_doubles_and_caps_at_capacity() {
        assert_eq!(128, span_of(1, 4096));
        assert_eq!(512, span_of(300, 4096));
        assert_eq!(4224, span_of(5000, 4100));
    }

    /// Mirrors `round.zig:275` test "the layout keeps the descriptors on even words".
    #[test]
    fn hip_round_layout_keeps_descriptors_on_even_words() {
        let l = Layout::of(5, 3);
        assert_eq!(0, l.desc % 2);
        assert_eq!(3 * 5 + 3 + 3, l.count + 3);
        assert_eq!(l.desc + 6, l.words);
        assert_eq!(4 * l.words, device_bytes(5, 3));
    }

    /// Mirrors `round.zig:282` test "security: a round refuses a token at or past the vocabulary before its plan is written".
    #[test]
    fn hip_round_refuses_token_past_vocabulary() {
        let win = Window {
            desc: 0,
            pos: 0,
            tokens: &[7, 8],
        };
        assert_eq!(
            Err(RoundError::TokenOutsideVocabulary),
            check_windows(4, 1, 8, &[win])
        );
        // a valid window fills its plan words; an empty or over-wide set is refused
        let ok = Window {
            desc: 0x1000,
            pos: 3,
            tokens: &[5, 6],
        };
        assert_eq!(Ok((2, 5)), check_windows(4, 1, 8, &[ok]));
        let l = Layout::of(2, 1);
        let mut words = vec![0u32; l.words];
        fill_words(l, &[ok], &mut words);
        assert_eq!([5, 6], words[l.tokens..][..2]);
        assert_eq!([3, 4], words[l.pos..][..2]);
        assert_eq!([0, 0], words[l.slot..][..2]);
        assert_eq!([0x1000, 0], words[l.desc..][..2]);
        assert_eq!(Err(RoundError::WindowTooWide), check_windows(4, 1, 8, &[]));
        assert_eq!(Err(RoundError::WindowTooWide), check_windows(1, 1, 8, &[ok]));
    }

    /// Mirrors `round.zig:288` test "windowFor holds four up to three drafts and tracks --mtp-drafts up to 16; planRows keeps shared floor".
    #[test]
    fn hip_round_window_and_plan_row_policy() {
        for n in 0..4u8 {
            assert_eq!(4, window_for(n));
        }
        for n in 4..16u8 {
            assert_eq!(usize::from(n) + 1, window_for(n));
        }
        assert_eq!(16, window_for(16));
        assert_eq!(16, window_for(255));
        for s in [1usize, 2, 4, 8, 16] {
            assert_eq!(4 * s, plan_rows(s, 4));
        }
        assert_eq!(16, plan_rows(1, 16));
        assert_eq!(32, plan_rows(2, 16));
        assert_eq!(32, plan_rows(4, 16));
        assert_eq!(32, plan_rows(8, 8));
        assert_eq!(64, plan_rows(16, 8));
        assert_eq!(64, plan_rows(16, 16));
    }
}
