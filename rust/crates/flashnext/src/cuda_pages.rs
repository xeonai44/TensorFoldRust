//! Flash Next's attention caches as pages: per attention layer, keys,
//! values, indexer keys, then pooled rows (bf16).
//!
//! Port of the host sizing surface of
//! `zig/src/families/flashnext/cuda_pages.zig` (lines 1-100): `Part`, row and
//! page bytes, `Valid`/`checkedLayout` and the page-test refusal names. Device
//! page tables and arena allocation stay device-bound.

use crate::cuda_prompt_wt::{ATTN_N, HEAD_DIM, INDEX_DIM, INDEX_RATIO, KV_HEADS, WINDOW};

const KV_ROW: usize = KV_HEADS * HEAD_DIM * 2;
const INDEX_ROW: usize = INDEX_DIM * 2;
const RATIO: usize = INDEX_RATIO;

/// Upstream: `cuda_pages.zig:12  pub const Part`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Key,
    Value,
    Index,
    Pooled,
}

impl Part {
    pub const ALL: [Part; 4] = [Part::Key, Part::Value, Part::Index, Part::Pooled];

    #[must_use]
    pub fn index(self) -> usize {
        match self {
            Part::Key => 0,
            Part::Value => 1,
            Part::Index => 2,
            Part::Pooled => 3,
        }
    }
}

/// Bytes one row of `part` takes: a position's (a block's for pooled).
///
/// Upstream: `cuda_pages.zig:17  pub fn rowBytes`.
#[must_use]
pub fn row_bytes(part: Part) -> usize {
    match part {
        Part::Key | Part::Value => KV_ROW,
        Part::Index | Part::Pooled => INDEX_ROW,
    }
}

/// Rows of `part` a page of `tokens` positions holds.
///
/// Upstream: `cuda_pages.zig:26  pub fn rows`.
#[must_use]
pub fn rows(part: Part, tokens: usize) -> usize {
    if part == Part::Pooled {
        tokens / RATIO
    } else {
        tokens
    }
}

/// Bytes one attention layer's share of a page takes.
///
/// Upstream: `cuda_pages.zig:31  pub fn layerBytes`.
#[must_use]
pub fn layer_bytes(tokens: usize) -> usize {
    tokens * (2 * KV_ROW + INDEX_ROW) + tokens / RATIO * INDEX_ROW
}

/// Bytes a page takes: every attention layer's share.
///
/// Upstream: `cuda_pages.zig:36  pub fn pageBytes`.
#[must_use]
pub fn page_bytes(tokens: usize) -> usize {
    page_bytes_of(tokens, ATTN_N)
}

/// Bytes a page of `layers` attention layers takes.
///
/// Upstream: `cuda_pages.zig:41  pub fn pageBytesOf`.
#[must_use]
pub fn page_bytes_of(tokens: usize, layers: usize) -> usize {
    layers * layer_bytes(tokens)
}

/// Where `part` of attention layer `layer` starts inside a page.
///
/// Upstream: `cuda_pages.zig:46  pub fn offset`.
#[must_use]
pub fn offset(tokens: usize, layer: usize, part: Part) -> usize {
    let at = layer * layer_bytes(tokens);
    at + match part {
        Part::Key => 0,
        Part::Value => tokens * KV_ROW,
        Part::Index => 2 * tokens * KV_ROW,
        Part::Pooled => 2 * tokens * KV_ROW + tokens * INDEX_ROW,
    }
}

/// A page size the kernels take: whole blocks of the indexer's ratio.
///
/// Upstream: `cuda_pages.zig:58  pub fn valid`.
#[must_use]
pub fn valid(tokens: usize) -> bool {
    tokens > 0
        && tokens <= WINDOW
        && tokens <= i32::MAX as usize
        && tokens % RATIO == 0
}

/// A bounded diagnostic allocation: the padded arena, table, and their
/// combined device charge.
///
/// Upstream: `cuda_pages.zig:65  pub const Layout`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub pages: usize,
    pub arena: usize,
    pub table: usize,
    pub total: usize,
}

/// Why the page diagnostic layout was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageError {
    BadFlashNextPageTest,
    FlashNextPagesUnsupported,
}

impl std::fmt::Display for PageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PageError::BadFlashNextPageTest => "BadFlashNextPageTest",
            PageError::FlashNextPagesUnsupported => "FlashNextPagesUnsupported",
        })
    }
}

impl std::error::Error for PageError {}

/// Upstream: `cuda_pages.zig:68  pub fn checkedLayout`.
///
/// # Errors
/// [`PageError::BadFlashNextPageTest`] for an invalid capacity or page size.
pub fn checked_layout(cap: usize, tokens: usize) -> Result<Layout, PageError> {
    if cap == 0 || cap > WINDOW || !valid(tokens) {
        return Err(PageError::BadFlashNextPageTest);
    }
    let n = cap.div_ceil(tokens);
    if n > i32::MAX as usize {
        return Err(PageError::BadFlashNextPageTest);
    }
    let stride = tokens
        .checked_mul(ATTN_N * (2 * KV_ROW + INDEX_ROW + INDEX_ROW / RATIO))
        .ok_or(PageError::BadFlashNextPageTest)?;
    let arena = n
        .checked_mul(stride)
        .ok_or(PageError::BadFlashNextPageTest)?;
    let table = n
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or(PageError::BadFlashNextPageTest)?;
    if arena / 2 > i64::MAX as usize {
        return Err(PageError::BadFlashNextPageTest);
    }
    let total = arena.checked_add(table).ok_or(PageError::BadFlashNextPageTest)?;
    Ok(Layout {
        pages: n,
        arena,
        table,
        total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_pages.zig:145  test "a page's parts tile it in order and pooled rows follow their positions' page"`.
    #[test]
    fn a_pages_parts_tile_it_in_order_and_pooled_rows_follow_their_positions_page() {
        let t = 16;
        assert_eq!(0, offset(t, 0, Part::Key));
        assert_eq!(t * KV_ROW, offset(t, 0, Part::Value));
        assert_eq!(
            offset(t, 0, Part::Pooled) + t / RATIO * INDEX_ROW,
            offset(t, 1, Part::Key)
        );
        assert_eq!(
            page_bytes(t),
            offset(t, ATTN_N - 1, Part::Pooled) + t / RATIO * INDEX_ROW
        );
        assert!(!valid(6) && valid(8) && !valid(0));
        assert_eq!(4, checked_layout(64, 16).unwrap().pages);
        assert_eq!(5, checked_layout(65, 16).unwrap().pages);
        assert_eq!(
            Err(PageError::BadFlashNextPageTest),
            checked_layout(0, 16)
        );
        assert_eq!(
            Err(PageError::BadFlashNextPageTest),
            checked_layout(64, 6)
        );
    }
}
