//! One stream's device bytes at a rank's heads: DeltaNet conv windows and
//! states, attention caches, the n-gram tail.
//!
//! Port of `zig/src/families/flashnext/cuda_seq_bytes.zig` (71 lines).

use crate::cuda_heads::Heads;
use crate::cuda_pages::{self, PageError};
use crate::cuda_prompt_wt::{
    ATTN_N, GDN_DK, GDN_DV, GDN_TAPS, INDEX_DIM, INDEX_RATIO, LINEAR_N, PLE_TAIL_N, WIDE, WINDOW,
};

const MAX_TOKENS: usize = WINDOW;

/// One DeltaNet layer's conv window: the last `taps - 1` rows of the heads'
/// conv channels, bf16.
///
/// Upstream: `cuda_seq_bytes.zig:12  pub fn convBytes`.
#[must_use]
pub fn conv_bytes(h: Heads) -> usize {
    (GDN_TAPS - 1) * h.conv_dim() * 2
}

/// One DeltaNet layer's recurrent state: a dk x dv fp32 matrix for each of
/// the heads' value heads.
///
/// Upstream: `cuda_seq_bytes.zig:17  pub fn stateBytes`.
#[must_use]
pub fn state_bytes(h: Heads) -> usize {
    h.nv as usize * GDN_DK * GDN_DV * 4
}

/// One attention layer's keys (or values) for `cap` positions of the heads'
/// KV heads.
///
/// Upstream: `cuda_seq_bytes.zig:22  pub fn kvBytes`.
#[must_use]
pub fn kv_bytes(cap: usize, h: Heads) -> usize {
    cap * h.kv_row()
}

/// One attention layer's indexer keys for `cap` positions: whole on every
/// rank.
///
/// Upstream: `cuda_seq_bytes.zig:27  pub fn indexBytes`.
#[must_use]
pub fn index_bytes(cap: usize) -> usize {
    cap * INDEX_DIM * 2
}

/// One attention layer's pooled indexer keys for a cache of `cap` tokens: a
/// bf16 row of 128 a block of 4.
///
/// Upstream: `cuda_seq_bytes.zig:32  pub fn pooledBytes`.
#[must_use]
pub fn pooled_bytes(cap: usize) -> usize {
    cap.div_ceil(INDEX_RATIO) * INDEX_DIM * 2
}

fn attn_bytes(cap: usize, h: Heads) -> usize {
    ATTN_N * (2 * kv_bytes(cap, h) + index_bytes(cap) + pooled_bytes(cap))
}

/// Device bytes `Engine.newSeq(cap)` allocates: conv tails, recurrent states,
/// KV with indexer keys, the n-gram tail.
///
/// Upstream: `cuda_seq_bytes.zig:42  pub fn seqBytes`.
#[must_use]
pub fn seq_bytes(cap: usize, h: Heads) -> usize {
    let linear = LINEAR_N * (conv_bytes(h) + state_bytes(h));
    linear + attn_bytes(cap, h) + PLE_TAIL_N * WIDE * 2
}

/// Contiguous storage or the page diagnostic's rounded arena and table, with
/// every live allocation priced.
///
/// Upstream: `cuda_seq_bytes.zig:49  pub fn seqBytesPaged`.
///
/// # Errors
/// [`PageError::BadFlashNextPageTest`] for an invalid cap/page, or
/// [`PageError::FlashNextPagesUnsupported`] for a rank's half heads.
pub fn seq_bytes_paged(
    cap: usize,
    tokens: usize,
    h: Heads,
) -> Result<usize, PageError> {
    if cap == 0 || cap > MAX_TOKENS {
        return Err(PageError::BadFlashNextPageTest);
    }
    if tokens == 0 {
        return Ok(seq_bytes(cap, h));
    }
    if !Heads::eql(h, Heads::FULL) {
        return Err(PageError::FlashNextPagesUnsupported);
    }
    let p = cuda_pages::checked_layout(cap, tokens)?;
    Ok(seq_bytes(cap, h) - attn_bytes(cap, h) + p.total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_prompt_wt::INDEX_DIM;

    /// Mirrors `cuda_seq_bytes.zig:64  test "a sequence's device bytes grow by the twelve attention layers' keys, values, indexer keys and pooled blocks"`.
    #[test]
    fn a_sequences_device_bytes_grow_by_the_twelve_attention_layers_keys_values_indexer_keys_and_pooled_blocks()
     {
        for h in [Heads::FULL, Heads::HALF] {
            let per_token = ATTN_N
                * (2 * h.kv as usize * 256 * 2 + INDEX_DIM * 2);
            assert_eq!(per_token, seq_bytes(6, h) - seq_bytes(5, h));
            assert_eq!(
                per_token + ATTN_N * INDEX_DIM * 2,
                seq_bytes(5, h) - seq_bytes(4, h)
            );
            assert!(seq_bytes(MAX_TOKENS, h) > MAX_TOKENS * per_token);
        }
    }

    /// Mirrors `cuda_seq_bytes.zig:75  test "a stream at 65,536 tokens: 1.84 GiB with the whole layer, 1.04 GiB with a rank's half of the heads"`.
    #[test]
    fn a_stream_at_65536_tokens_bytes() {
        let cap = 65536;
        let full_linear: usize = 36 * (3 * 10240 * 2 + 48 * 128 * 128 * 4);
        let half_linear: usize = 36 * (3 * 5120 * 2 + 24 * 128 * 128 * 4);
        let full_attn: usize =
            12 * (cap * (2 * 2 * 256 * 2 + 128 * 2) + cap / 4 * 128 * 2);
        let half_attn: usize =
            12 * (cap * (2 * 256 * 2 + 128 * 2) + cap / 4 * 128 * 2);
        let tail: usize = 9 * 4 * 2560 * 2;
        assert_eq!(full_linear + full_attn + tail, seq_bytes(cap, Heads::FULL));
        assert_eq!(half_linear + half_attn + tail, seq_bytes(cap, Heads::HALF));
        assert_eq!(1_977_913_344, seq_bytes(cap, Heads::FULL));
        assert_eq!(1_114_877_952, seq_bytes(cap, Heads::HALF));
        assert_eq!(30720, conv_bytes(Heads::HALF));
        assert_eq!(1_572_864, state_bytes(Heads::HALF));
        assert_eq!(cap * 512, kv_bytes(cap, Heads::HALF));
    }

    /// Mirrors `cuda_seq_bytes.zig:94  test "the page diagnostic prices the whole layer's pages and refuses a rank's half of the heads"`.
    #[test]
    fn the_page_diagnostic_prices_the_whole_layers_pages_and_refuses_a_ranks_half_of_the_heads() {
        assert_eq!(
            Ok(seq_bytes(64, Heads::HALF)),
            seq_bytes_paged(64, 0, Heads::HALF)
        );
        assert_eq!(
            Err(PageError::FlashNextPagesUnsupported),
            seq_bytes_paged(64, 16, Heads::HALF)
        );
        assert!(seq_bytes_paged(64, 16, Heads::FULL).unwrap() > 0);
        assert_eq!(
            Err(PageError::BadFlashNextPageTest),
            seq_bytes_paged(0, 0, Heads::HALF)
        );
    }
}
