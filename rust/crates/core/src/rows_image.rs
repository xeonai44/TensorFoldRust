//! A kept state's byte image as its family lays it out: rows by position,
//! which blocks share, and its own parts.
//!
//! Port of `zig/src/core/rows_image.zig` (179 lines).

/// One part of a state's image at its position.
///
/// Upstream: `rows_image.zig:6  pub const Part`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    /// Its bytes in the image.
    pub bytes: u64,
    /// A row's bytes; 0: the state's own (recurrent and conv states, a
    /// family's words).
    pub row: u32,
    /// Tokens a row covers (pooled rows: the last, partial one stays the
    /// state's own).
    pub per: u32,
    /// Rows of the last `window` positions, position p at row p % window; 0:
    /// rows from position 0.
    pub window: u32,
}

impl Default for Part {
    fn default() -> Part {
        Part {
            bytes: 0,
            row: 0,
            per: 1,
            window: 0,
        }
    }
}

/// `len` bytes at `off` of an image.
///
/// Upstream: `rows_image.zig:14  pub const Range`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub off: u64,
    pub len: u64,
}

/// Where a group's whole blocks of `block` tokens lie for a state at `at`:
/// blocks `[first, end)`.
///
/// Upstream: `rows_image.zig:17  pub const Span`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub first: u32,
    pub end: u32,
}

/// The whole blocks a state at `at` holds of the rows kept for `window`
/// positions (0: from position 0).
///
/// Upstream: `rows_image.zig:20  pub fn wholeBlocks`.
pub fn whole_blocks(at: u32, block: u32, window: u32) -> Span {
    let lo = if window == 0 {
        0
    } else {
        at.saturating_sub(window)
    };
    let first = lo.div_ceil(block);
    let end = at / block;
    if first < end {
        Span { first, end }
    } else {
        Span { first: 0, end: 0 }
    }
}

/// Why an image's row parts cannot be grouped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupError {
    /// A ring part that also pools rows.
    PooledRing,
    /// More distinct windows than the caller's buffer holds.
    TooManyGroups,
}

impl std::fmt::Display for GroupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            GroupError::PooledRing => "a pooled part cannot be a ring",
            GroupError::TooManyGroups => "too many window groups",
        })
    }
}

impl std::error::Error for GroupError {}

/// The distinct windows of an image's row parts, 0 (rows from position 0)
/// first: each is a group of block files.
///
/// Upstream: `rows_image.zig:28  pub fn groups`.
///
/// # Errors
/// [`GroupError::PooledRing`] for a ring part pooling rows;
/// [`GroupError::TooManyGroups`] past the buffer.
pub fn groups<'a>(parts: &[Part], out: &'a mut [u32; 8]) -> Result<&'a [u32], GroupError> {
    let mut n: usize = 0;
    for p in parts {
        if p.row == 0 {
            continue;
        }
        if p.window > 0 && p.per != 1 {
            return Err(GroupError::PooledRing);
        }
        if out[..n].contains(&p.window) {
            continue;
        }
        if n == out.len() {
            return Err(GroupError::TooManyGroups);
        }
        out[n] = p.window;
        n += 1;
    }
    out[..n].sort_unstable();
    Ok(&out[..n])
}

/// Bytes of one block of `block` tokens in group `window`: every row part of
/// that group, back to back.
///
/// Upstream: `rows_image.zig:43  pub fn blockBytes`.
pub fn block_bytes(parts: &[Part], block: u32, window: u32) -> u64 {
    let mut n: u64 = 0;
    for p in parts {
        if p.row > 0 && p.window == window {
            n += u64::from(block / p.per) * u64::from(p.row);
        }
    }
    n
}

/// Positions `[lo, hi)` of a ring part at `off` as ranges of its rows (one,
/// or two where they wrap).
fn ring(out: &mut Vec<Range>, off: u64, p: &Part, lo: u32, hi: u32) {
    if hi <= lo {
        return;
    }
    let w = p.window;
    let s = lo % w;
    let n = hi - lo;
    let first = n.min(w - s);
    out.push(Range {
        off: off + u64::from(s) * u64::from(p.row),
        len: u64::from(first) * u64::from(p.row),
    });
    if n > first {
        out.push(Range {
            off,
            len: u64::from(n - first) * u64::from(p.row),
        });
    }
}

/// The image ranges of block `k` (tokens `[k*block, (k+1)*block)`) of group
/// `window`, in part order.
///
/// Upstream: `rows_image.zig:63  pub fn blockRanges`.
pub fn block_ranges(parts: &[Part], block: u32, window: u32, k: u32, out: &mut Vec<Range>) {
    let mut off: u64 = 0;
    for p in parts {
        let start = off;
        off += p.bytes;
        if p.row == 0 || p.window != window {
            continue;
        }
        if window > 0 {
            ring(out, start, p, k * block, (k + 1) * block);
            continue;
        }
        let rows = block / p.per;
        out.push(Range {
            off: start + u64::from(k) * u64::from(rows) * u64::from(p.row),
            len: u64::from(rows) * u64::from(p.row),
        });
    }
}

/// The image ranges a state at `at` keeps in its own file: whole parts, then
/// each row part's rows outside its blocks.
///
/// Upstream: `rows_image.zig:78  pub fn ownRanges`.
pub fn own_ranges(parts: &[Part], at: u32, block: u32, out: &mut Vec<Range>) {
    let mut off: u64 = 0;
    for p in parts {
        let start = off;
        off += p.bytes;
        if p.row == 0 {
            if p.bytes > 0 {
                out.push(Range {
                    off: start,
                    len: p.bytes,
                });
            }
            continue;
        }
        let w = whole_blocks(at, block, p.window);
        if p.window > 0 {
            let lo = at.saturating_sub(p.window);
            if w.end == 0 {
                ring(out, start, p, lo, at);
            } else {
                ring(out, start, p, lo, w.first * block);
                ring(out, start, p, w.end * block, at);
            }
            continue;
        }
        let from = u64::from(w.end) * u64::from(block / p.per) * u64::from(p.row);
        if from < p.bytes {
            out.push(Range {
                off: start + from,
                len: p.bytes - from,
            });
        }
    }
}

/// The bytes of `ranges`.
///
/// Upstream: `rows_image.zig:103  pub fn total`.
pub fn total(ranges: &[Range]) -> u64 {
    let mut n: u64 = 0;
    for r in ranges {
        n += r.len;
    }
    n
}

/// The image's bytes: every part's.
///
/// Upstream: `rows_image.zig:110  pub fn imageBytes`.
pub fn image_bytes(parts: &[Part]) -> u64 {
    let mut n: u64 = 0;
    for p in parts {
        n += p.bytes;
    }
    n
}

/// Whether `parts` describe a state at `at` that blocks of `block` tokens
/// can split (rows whole, pools inside a block).
///
/// Upstream: `rows_image.zig:117  pub fn valid`.
pub fn valid(parts: &[Part], at: u32, block: u32) -> bool {
    for p in parts {
        if p.row == 0 {
            continue;
        }
        if p.per == 0 || block % p.per != 0 || p.bytes % u64::from(p.row) != 0 {
            return false;
        }
        let rows = p.bytes / u64::from(p.row);
        if p.window > 0 && (p.per != 1 || rows != u64::from(at.min(p.window))) {
            return false;
        }
        if p.window == 0 && (rows < u64::from(at / p.per) || rows > u64::from(at / p.per) + 1) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors rows_image.zig:128: rows from 0 hold every finished block; a
    /// ring holds those inside its window.
    #[test]
    fn whole_blocks_cover_finished_blocks_and_a_rings_window() {
        assert_eq!(whole_blocks(800, 256, 0), Span { first: 0, end: 3 });
        assert_eq!(whole_blocks(200, 256, 0), Span { first: 0, end: 0 });
        // Positions 200..800.
        assert_eq!(whole_blocks(800, 256, 600), Span { first: 1, end: 3 });
        // 400..700: no block inside.
        assert_eq!(whole_blocks(700, 256, 300), Span { first: 0, end: 0 });
    }

    /// Mirrors rows_image.zig:135: a block's ranges and a state's own ranges
    /// cover every byte of the image once.
    #[test]
    fn block_and_own_ranges_cover_every_byte_once() {
        let at: u32 = 1000;
        let parts = [
            // A recurrent state.
            Part {
                bytes: 40,
                ..Part::default()
            },
            // Keys.
            Part {
                bytes: u64::from(at) * 8,
                row: 8,
                ..Part::default()
            },
            // A pooled index, its partial last row.
            Part {
                bytes: u64::from(at / 4 + 1) * 6,
                row: 6,
                per: 4,
                ..Part::default()
            },
            // A ring of the last 300 positions.
            Part {
                bytes: 300 * 4,
                row: 4,
                window: 300,
                ..Part::default()
            },
            // A family's words.
            Part {
                bytes: 12,
                ..Part::default()
            },
        ];
        assert!(valid(&parts, at, 64));
        let mut seen = vec![0u8; image_bytes(&parts) as usize];
        let mut list = Vec::new();
        let mut gbuf = [0u32; 8];
        for &g in groups(&parts, &mut gbuf).expect("groups") {
            let w = whole_blocks(at, 64, g);
            for k in w.first..w.end {
                list.clear();
                block_ranges(&parts, 64, g, k, &mut list);
                assert_eq!(block_bytes(&parts, 64, g), total(&list));
                for r in &list {
                    for b in &mut seen[r.off as usize..][..r.len as usize] {
                        *b += 1;
                    }
                }
            }
        }
        list.clear();
        own_ranges(&parts, at, 64, &mut list);
        for r in &list {
            for b in &mut seen[r.off as usize..][..r.len as usize] {
                *b += 1;
            }
        }
        for b in seen {
            assert_eq!(b, 1);
        }
    }

    /// Mirrors rows_image.zig:172: a ring's block that wraps its window comes
    /// back as two ranges in position order.
    #[test]
    fn a_wrapping_ring_block_is_two_ranges() {
        let parts = [Part {
            bytes: 100 * 2,
            row: 2,
            window: 100,
            ..Part::default()
        }];
        let mut list = Vec::new();
        // Positions 64..128: rows 64..99, then 0..27.
        block_ranges(&parts, 64, 100, 1, &mut list);
        assert_eq!(
            list,
            [Range { off: 128, len: 72 }, Range { off: 0, len: 56 }]
        );
    }
}
