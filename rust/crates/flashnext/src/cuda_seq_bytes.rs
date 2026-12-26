//! One FlashNext stream's device bytes at a rank's heads: DeltaNet conv
//! windows and states, attention caches, the n-gram tail.
//!
//! Port of `zig/src/families/flashnext/cuda_seq_bytes.zig` (91 lines), with
//! the minimal `cuda_pages.checkedLayout` arithmetic `seqBytesPaged` reads.

use crate::cuda_heads::Heads;
use crate::shape::FLASHNEXT_125B;

/// `cuda_prompt_wt` constants at the compiled FlashNext geometry.
///
/// Upstream: `cuda_prompt_wt.zig:12-36`.
pub const LINEAR_N: usize =
    FLASHNEXT_125B.layers - FLASHNEXT_125B.layers / FLASHNEXT_125B.full_interval;
pub const ATTN_N: usize = FLASHNEXT_125B.layers / FLASHNEXT_125B.full_interval;
pub const INDEX_DIM: usize = FLASHNEXT_125B.index_dim;
pub const MAX_TOKENS: usize = FLASHNEXT_125B.trained;
pub const INDEX_RATIO: usize = FLASHNEXT_125B.index_ratio;
pub const PLE_TAIL_N: usize = 9;
pub const WIDE: usize = FLASHNEXT_125B.hidden * FLASHNEXT_125B.hc_count;
/// `cuda_gdn.taps`.
///
/// Upstream: `cuda_gdn.zig:10  pub const taps`.
pub const GDN_TAPS: usize = 4;

/// `cuda_pages.kv_row` (whole layer heads): `wt.kv_heads * wt.head_dim * 2`.
pub const PAGE_KV_ROW: usize = FLASHNEXT_125B.kv_heads * FLASHNEXT_125B.head_dim * 2;
/// `cuda_pages.index_row`: `wt.index_dim * 2`.
pub const PAGE_INDEX_ROW: usize = INDEX_DIM * 2;

/// Why a sequence-byte call was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqBytesError {
    BadFlashNextPageTest,
    FlashNextPagesUnsupported,
}

impl std::fmt::Display for SeqBytesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SeqBytesError::BadFlashNextPageTest => "BadFlashNextPageTest",
            SeqBytesError::FlashNextPagesUnsupported => "FlashNextPagesUnsupported",
        })
    }
}

impl std::error::Error for SeqBytesError {}

/// One DeltaNet layer's conv window: the last taps - 1 rows of the heads'
/// conv channels, bf16.
///
/// Upstream: `cuda_seq_bytes.zig:14  pub fn convBytes`.
#[must_use]
pub fn conv_bytes(h: Heads) -> usize {
    (GDN_TAPS - 1) * h.conv_dim() * 2
}

/// One DeltaNet layer's recurrent state: a dk x dv fp32 matrix for each of
/// the heads' value heads.
///
/// Upstream: `cuda_seq_bytes.zig:19  pub fn stateBytes`.
#[must_use]
pub fn state_bytes(h: Heads) -> usize {
    h.nv as usize * 128 * 128 * 4
}

/// One attention layer's keys (or values) for `cap` positions of the heads'
/// KV heads.
///
/// Upstream: `cuda_seq_bytes.zig:24  pub fn kvBytes`.
#[must_use]
pub fn kv_bytes(cap: usize, h: Heads) -> usize {
    cap * h.kv_row()
}

/// One attention layer's indexer keys for `cap` positions: whole on every
/// rank.
///
/// Upstream: `cuda_seq_bytes.zig:29  pub fn indexBytes`.
#[must_use]
pub fn index_bytes(cap: usize) -> usize {
    cap * INDEX_DIM * 2
}

/// One attention layer's pooled indexer keys for a cache of `cap` tokens: a
/// bf16 row of 128 a block of 4.
///
/// Upstream: `cuda_seq_bytes.zig:34  pub fn pooledBytes`.
#[must_use]
pub fn pooled_bytes(cap: usize) -> usize {
    cap.div_ceil(INDEX_RATIO) * INDEX_DIM * 2
}

/// Every attention layer's contiguous caches for `cap` positions: keys,
/// values, indexer keys and pooled blocks.
///
/// Upstream: `cuda_seq_bytes.zig:39  fn attnBytes`.
#[must_use]
pub fn attn_bytes(cap: usize, h: Heads) -> usize {
    ATTN_N * (2 * kv_bytes(cap, h) + index_bytes(cap) + pooled_bytes(cap))
}

/// Device bytes `Engine.newSeq(cap)` allocates: conv tails, recurrent states,
/// KV with indexer keys, the n-gram tail.
///
/// Upstream: `cuda_seq_bytes.zig:44  pub fn seqBytes`.
#[must_use]
pub fn seq_bytes(cap: usize, h: Heads) -> usize {
    let linear = LINEAR_N * (conv_bytes(h) + state_bytes(h));
    linear + attn_bytes(cap, h) + PLE_TAIL_N * WIDE * 2
}

/// A diagnostic page layout: pages, padded arena, table and combined charge.
///
/// Upstream: `cuda_pages.zig:66  pub const Layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageLayout {
    pub pages: usize,
    pub arena: usize,
    pub table: usize,
    pub total: usize,
}

/// A page size the kernels take: whole blocks of the indexer's ratio.
///
/// Upstream: `cuda_pages.zig:54  pub fn valid`.
#[must_use]
pub fn page_valid(tokens: usize) -> bool {
    tokens > 0
        && tokens <= MAX_TOKENS
        && tokens <= i32::MAX as usize
        && tokens % INDEX_RATIO == 0
}

/// A bounded diagnostic allocation: the padded arena, table and their
/// combined device charge.
///
/// Upstream: `cuda_pages.zig:68  pub fn checkedLayout`.
///
/// # Errors
/// [`SeqBytesError::BadFlashNextPageTest`] for an out-of-range capacity,
/// token size, page count or overflow.
pub fn checked_layout(cap: usize, tokens: usize) -> Result<PageLayout, SeqBytesError> {
    if cap == 0 || cap > MAX_TOKENS || !page_valid(tokens) {
        return Err(SeqBytesError::BadFlashNextPageTest);
    }
    let n = cap / tokens + usize::from(cap % tokens != 0);
    if n > i32::MAX as usize {
        return Err(SeqBytesError::BadFlashNextPageTest);
    }
    let stride = tokens
        .checked_mul(ATTN_N * (2 * PAGE_KV_ROW + PAGE_INDEX_ROW + PAGE_INDEX_ROW / INDEX_RATIO))
        .ok_or(SeqBytesError::BadFlashNextPageTest)?;
    let arena = n.checked_mul(stride).ok_or(SeqBytesError::BadFlashNextPageTest)?;
    let table = n.checked_mul(4).ok_or(SeqBytesError::BadFlashNextPageTest)?;
    if arena / 2 > i64::MAX as usize {
        return Err(SeqBytesError::BadFlashNextPageTest);
    }
    let total = arena
        .checked_add(table)
        .ok_or(SeqBytesError::BadFlashNextPageTest)?;
    Ok(PageLayout {
        pages: n,
        arena,
        table,
        total,
    })
}

/// Contiguous storage or the page diagnostic's rounded arena and table, with
/// every live allocation priced.
///
/// Upstream: `cuda_seq_bytes.zig:50  pub fn seqBytesPaged`.
///
/// # Errors
/// [`SeqBytesError::BadFlashNextPageTest`] for a bad capacity or a diagnostic
/// layout overflow; [`SeqBytesError::FlashNextPagesUnsupported`] for paged
/// rows with a rank's half of the heads.
pub fn seq_bytes_paged(cap: usize, tokens: usize, h: Heads) -> Result<usize, SeqBytesError> {
    if cap == 0 || cap > MAX_TOKENS {
        return Err(SeqBytesError::BadFlashNextPageTest);
    }
    if tokens == 0 {
        return Ok(seq_bytes(cap, h));
    }
    // the pages hold the whole layer's KV rows (cuda_pages.zig): a rank's
    // half heads take none
    if !h.eql(Heads::FULL) {
        return Err(SeqBytesError::FlashNextPagesUnsupported);
    }
    let p = checked_layout(cap, tokens)?;
    seq_bytes(cap, h)
        .checked_sub(attn_bytes(cap, h))
        .and_then(|linear| linear.checked_add(p.total))
        .ok_or(SeqBytesError::BadFlashNextPageTest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_heads::Heads;

    /// Mirrors `cuda_seq_bytes.zig:59  test "a sequence's device bytes grow by the twelve attention layers' keys, values, indexer keys and pooled blocks"`.
    #[test]
    fn a_sequence_s_device_bytes_grow_by_the_twelve_attention_layers_caches() {
        for h in [Heads::FULL, Heads::HALF] {
            let per_token =
                ATTN_N * (2 * h.kv as usize * FLASHNEXT_125B.head_dim * 2 + INDEX_DIM * 2);
            assert_eq!(per_token, seq_bytes(6, h) - seq_bytes(5, h));
            assert_eq!(
                per_token + ATTN_N * INDEX_DIM * 2,
                seq_bytes(5, h) - seq_bytes(4, h)
            );
            assert!(seq_bytes(MAX_TOKENS, h) > MAX_TOKENS * per_token);
        }
    }

    /// Mirrors `cuda_seq_bytes.zig:68  test "a stream at 65,536 tokens: 1.84 GiB with the whole layer, 1.04 GiB with a rank's half of the heads"`.
    #[test]
    fn a_stream_at_65536_tokens_prices_whole_and_half_heads_exactly() {
        let cap = 65_536usize;
        let full_linear = 36 * (3 * 10240 * 2 + 48 * 128 * 128 * 4);
        let half_linear = 36 * (3 * 5120 * 2 + 24 * 128 * 128 * 4);
        let full_attn = 12 * (cap * (2 * 2 * 256 * 2 + 128 * 2) + cap / 4 * 128 * 2);
        let half_attn = 12 * (cap * (2 * 256 * 2 + 128 * 2) + cap / 4 * 128 * 2);
        let tail = 9 * 4 * 2560 * 2;
        assert_eq!(full_linear + full_attn + tail, seq_bytes(cap, Heads::FULL));
        assert_eq!(half_linear + half_attn + tail, seq_bytes(cap, Heads::HALF));
        assert_eq!(1_977_913_344, seq_bytes(cap, Heads::FULL));
        assert_eq!(1_114_877_952, seq_bytes(cap, Heads::HALF));
        assert_eq!(30_720, conv_bytes(Heads::HALF));
        assert_eq!(1_572_864, state_bytes(Heads::HALF));
        assert_eq!(cap * 512, kv_bytes(cap, Heads::HALF));
    }

    /// Mirrors `cuda_seq_bytes.zig:86  test "the page diagnostic prices the whole layer's pages and refuses a rank's half of the heads"`.
    #[test]
    fn the_page_diagnostic_prices_the_whole_layer_s_pages_and_refuses_a_rank_s_half() {
        assert_eq!(
            Ok(seq_bytes(64, Heads::HALF)),
            seq_bytes_paged(64, 0, Heads::HALF)
        );
        assert_eq!(
            Err(SeqBytesError::FlashNextPagesUnsupported),
            seq_bytes_paged(64, 16, Heads::HALF)
        );
        assert!(seq_bytes_paged(64, 16, Heads::FULL).unwrap() > 0);
        assert_eq!(
            Err(SeqBytesError::BadFlashNextPageTest),
            seq_bytes_paged(0, 0, Heads::HALF)
        );
    }

    /// Port-added: covers the diagnostic layout's page rounding and refusal of a non-block page size.
    #[test]
    fn checked_layout_rounds_pages_up_and_refuses_a_non_block_token_size() {
        let l = checked_layout(40, 16).unwrap();
        assert_eq!(3, l.pages);
        assert_eq!(l.arena + l.table, l.total);
        assert_eq!(
            Err(SeqBytesError::BadFlashNextPageTest),
            checked_layout(40, 6)
        );
        assert!(page_valid(8) && !page_valid(0) && !page_valid(MAX_TOKENS + 4));
    }
}
