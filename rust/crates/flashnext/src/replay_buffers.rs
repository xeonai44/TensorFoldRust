//! Flash Next replay internals split along ownership and dispatch boundaries:
//! the host-visible arena constants, catch-up slot layout, round pool bound and
//! the draft-list count.
//!
//! Port of `zig/src/families/flashnext/replay_buffers.zig:1-435`'s pure host
//! parts (the three inline tests and their helpers). The GPU buffer setup and
//! Metal dispatches of `Select`, `GSelect`, `Hc`, `Layer`, `Ple`, `Tmp`, `Mtp`
//! stay with the macOS runner in `replay.rs` (upstream lines 53-435).

/// Round ring words (replay_buffers.zig:22).
pub const RING_WORDS: usize = 20;
/// The token history's length word in the arena (replay_buffers.zig:23).
pub const AR_HLEN: usize = 800;
/// The arena's words, and where its metadata blocks start
/// (replay_buffers.zig:25-32).
pub const AR_WORDS: usize = 1024;
pub const AR_POS: usize = 4;
pub const AR_NK: usize = 20;
pub const AR_KV: usize = 36;
pub const AR_ABS_POS: usize = 40;
pub const AR_ABS_NK: usize = 56;
pub const AR_ABS_KV: usize = 72;
pub const AR_CHAIN: usize = 76;
pub const AR_CHAIN_STRIDE: usize = 36;

/// The sparse selector's block cap (replay_buffers.zig:35-38).
pub const TOP: usize = 512;
pub const KW: usize = 4 * TOP + 3;
/// catchUp's first-block slots: the target's attention layers, then the head
/// (replay_buffers.zig:38).
pub const CATCH: usize = crate::sources::LAYERS / 4 + 1;

/// Slot k's first block into `words` (CATCH slots of 64 words, 256 bytes
/// apart); its byte offset (replay_buffers.zig:41 catchSlot).
pub fn catch_slot(words: &mut [i32], k: usize, first: usize) -> usize {
    words[k * 64] = first as i32;
    k * 256
}

/// The round selector's pooled-count word (replay_buffers.zig:200 SEL_POOLED).
pub const SEL_POOLED: usize = 4 * crate::sources::MAXR + 2;
/// Blocks one round's pool can owe: a window of up to MAXR rows completes at
/// most this many (replay_buffers.zig:202 POOL_BLOCKS).
pub const POOL_BLOCKS: usize = crate::sources::MAXR.div_ceil(4);

/// Why the MTP draft list refused (replay_buffers.zig:374's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftError {
    DraftVocab,
}

impl std::fmt::Display for DraftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DraftVocab")
    }
}

impl std::error::Error for DraftError {}

/// How many token ids the MTP head scores, from the pack's `mtp.draft_ids`
/// bytes, refused unless whole 64-row tiles up to the vocabulary
/// (replay_buffers.zig:374 draftCount).
///
/// # Errors
/// [`DraftError::DraftVocab`] for an empty, partial or past-vocabulary list.
pub fn draft_count(bytes: usize) -> Result<usize, DraftError> {
    let n = bytes / 4;
    if n == 0 || n % 64 != 0 || n > crate::sources::VOCAB {
        return Err(DraftError::DraftVocab);
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAXR: usize = crate::sources::MAXR;
    const VOCAB: usize = crate::sources::VOCAB;

    /// Mirrors replay_buffers.zig:46.
    #[test]
    fn catch_up_slots_every_layers_dispatch_reads_its_own_first_block_after_the_later_layers_writes() {
        let mut words = [0i32; CATCH * 64];
        let mut at = [0usize; CATCH];
        for (k, slot) in at.iter_mut().enumerate() {
            *slot = catch_slot(
                &mut words,
                k,
                if k + 1 < CATCH { 648 + k } else { 0 }, // pair rank 0: the head pooled none
            );
        }
        for (k, &a) in at.iter().enumerate() {
            assert_eq!(
                if k + 1 < CATCH { (648 + k) as i32 } else { 0 },
                words[a / 4]
            );
        }
    }

    /// Mirrors replay_buffers.zig:204.
    #[test]
    fn a_rounds_pool_covers_every_block_its_window_completes_a_copied_windows_16_rows_too() {
        for tn in 0..64 {
            for w in 1..MAXR + 1 {
                assert!((tn + w) / 4 - tn / 4 <= POOL_BLOCKS);
            }
        }
        assert_eq!(4, (5 + MAXR) / 4 - 5 / 4);
    }

    /// Mirrors replay_buffers.zig:380.
    #[test]
    fn the_mtp_head_takes_any_draft_list_of_whole_64_row_tiles_up_to_the_vocabulary() {
        assert_eq!(Ok(79_616), draft_count(79_616 * 4)); // the shipped list, padded to 64
        assert_eq!(Ok(135_040), draft_count(135_040 * 4)); // it and every CJK id
        assert_eq!(Err(DraftError::DraftVocab), draft_count(79_591 * 4));
        assert_eq!(Err(DraftError::DraftVocab), draft_count((VOCAB + 64) * 4));
        assert_eq!(Err(DraftError::DraftVocab), draft_count(0));
    }
}
