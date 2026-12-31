//! Stateful MTP absorption keeps keys during a priced skip; proposal arithmetic
//! runs only for useful drafts.
//!
//! Host subset of `zig/src/families/qwen3_5/cuda_mtp_absorb.zig` (205 lines):
//! chunk sizing, proposal-need predicates, batchability, normalized-range
//! overlap and the upstream host test. Device `projKv`/`absorbOne`/role
//! absorption and CUDA copies stay device gaps.

use tensorfold_lanes::backend::{Dtype, Space};
use tensorfold_lanes::drafter::Absorb;

use crate::cuda_mtp_memory::{MOST_VERIFY, MOST_WINDOW};

/// Rows a window runs at most (`cuda_engine.most_verify`).
pub const MAX_ROWS: usize = MOST_VERIFY;
/// Larger KV-only prompt tiles amortize repeated row-independent MTP launches
/// (`cuda_mtp_absorb.zig:15  pub const prompt_kv_tile`).
pub const PROMPT_KV_TILE: usize = MAX_ROWS * 4;

/// Larger KV-only prompt tiles (`cuda_mtp_absorb.zig:19  pub fn nextChunkRows`).
#[must_use]
pub fn next_chunk_rows(prompt: bool, propose: bool, remaining: usize) -> usize {
    if remaining == 0 {
        return 0;
    }
    if prompt {
        let proposal_tail: usize = if propose { MAX_ROWS } else { 0 };
        let kv_rows = remaining.saturating_sub(proposal_tail);
        if kv_rows > 0 {
            return kv_rows.min(PROMPT_KV_TILE);
        }
    }
    remaining.min(MAX_ROWS)
}

/// Skip only prompt slices known to end before the final prompt row; unknown
/// positions keep proposals (`cuda_mtp_absorb.zig:32  pub fn proposalNeeded`).
#[must_use]
pub fn proposal_needed(
    prompt: bool,
    requested: bool,
    start: u64,
    rows: usize,
    prompt_len: usize,
) -> bool {
    if !requested || rows == 0 {
        return false;
    }
    if !prompt {
        return true;
    }
    let prompt_end = prompt_len as u64;
    if start >= prompt_end {
        return true;
    }
    let remaining = (prompt_end - start) as usize;
    rows >= remaining
}

/// The batch kernel always proposes for each row, so prompt items are
/// batchable only at the final row (`cuda_mtp_absorb.zig:43
/// pub fn batchProposalNeeded`).
#[must_use]
pub fn batch_proposal_needed(
    prompt: bool,
    requested: bool,
    start: u64,
    rows: usize,
    prompt_len: usize,
) -> bool {
    proposal_needed(prompt, requested, start, rows, prompt_len) && (!prompt || rows == 1)
}

/// Whether the round's absorbs run in one batch pass: the switch on, two or
/// more items (at most `max_rows`), no prompt chunks, every item live on
/// device bf16 rows, rows within `max_rows` (and a chain at most
/// `most_window`), and distinct streams.
///
/// Upstream: `cuda_draft_absorb.zig:41  pub fn batches`.
#[must_use]
pub fn batches(enabled: bool, items: &[Absorb<'_, '_>]) -> bool {
    if !enabled || items.len() < 2 || items.len() > MAX_ROWS {
        return false;
    }
    for (i, it) in items.iter().enumerate() {
        if it.prompt || it.features.space != Space::Device || it.features.dtype != Dtype::Bf16 {
            return false;
        }
        let n = match it.rows {
            Some(rs) => rs.len(),
            None => it.features.rows as usize,
        };
        if n > MAX_ROWS || (it.rows.is_some() && n > MOST_WINDOW) {
            return false;
        }
        for prior in &items[..i] {
            if prior.stream == it.stream {
                return false;
            }
        }
    }
    true
}

/// The fields of `lanes.drafter.Absorb` that `batchProposalAllowed` reads
/// (the raw stream pointer is represented by its `prompt_len`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AbsorbRows {
    pub prompt: bool,
    pub propose: bool,
    pub start: u64,
    /// Explicit row indices when given, else `features_rows`.
    pub rows: Option<usize>,
    pub features_rows: u32,
    pub prompt_len: usize,
}

/// Whether every item can run in one batch proposal
/// (`cuda_mtp_absorb.zig:48  pub fn batchProposalAllowed`).
#[must_use]
pub fn batch_proposal_allowed(items: &[AbsorbRows]) -> bool {
    for it in items {
        let rows = it.rows.unwrap_or(it.features_rows as usize);
        if !batch_proposal_needed(it.prompt, it.propose, it.start, rows, it.prompt_len) {
            return false;
        }
    }
    true
}

/// Within a multi-chunk prompt absorb, only the final chunk can feed a
/// proposal (`cuda_mtp_absorb.zig:60  pub fn chunkProposalNeeded`).
#[must_use]
pub fn chunk_proposal_needed(
    prompt: bool,
    requested: bool,
    chunk_rows: usize,
    remaining_rows: usize,
) -> bool {
    if !requested {
        return false;
    }
    !prompt || chunk_rows == remaining_rows
}

/// The overlap between requested prompt rows and an ephemeral normalized view
/// (`cuda_mtp_absorb.zig:66  pub const NormalizedRange`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NormalizedRange {
    pub start: u64,
    pub skip: usize,
    pub rows: usize,
}

/// The overlap between requested prompt rows and an ephemeral normalized view
/// (`cuda_mtp_absorb.zig:69  pub fn normalizedRange`).
#[must_use]
pub fn normalized_range(
    start: u64,
    rows: usize,
    source_start: u64,
    source_rows: usize,
) -> Option<NormalizedRange> {
    let row_count = u64::try_from(rows).ok()?;
    let source_row_count = u64::try_from(source_rows).ok()?;
    let end = start.checked_add(row_count)?;
    let source_end = source_start.checked_add(source_row_count)?;
    let first = start.max(source_start);
    let last = end.min(source_end);
    if last <= first {
        return None;
    }
    Some(NormalizedRange {
        start: first,
        skip: usize::try_from(first - start).ok()?,
        rows: usize::try_from(last - first).ok()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_mtp_absorb.zig:153` test "MTP prompt chunks retain KV
    /// without proposing until the final prompt rows".
    #[test]
    fn mtp_prompt_chunks_retain_kv_without_proposing_until_final_rows() {
        assert_eq!(PROMPT_KV_TILE, next_chunk_rows(true, false, 2048));
        assert_eq!(384, next_chunk_rows(true, true, 512));
        assert_eq!(60, next_chunk_rows(true, true, 188));
        assert_eq!(128, next_chunk_rows(true, true, 128));
        assert_eq!(128, next_chunk_rows(false, false, 2048));
        assert_eq!(0, next_chunk_rows(true, false, 0));
        assert!(!proposal_needed(true, true, 0, 2047, 2048));
        assert!(proposal_needed(true, true, 2047, 1, 2048));
        assert!(proposal_needed(true, true, 1024, 1024, 2048));
        assert!(!proposal_needed(true, false, 2047, 1, 2048));
        assert!(proposal_needed(false, true, 128, 16, 2048));
        assert!(!proposal_needed(true, true, 2048, 0, 2048));
        assert!(proposal_needed(true, true, 70_000, 2, 2));
        assert!(proposal_needed(true, true, 4, 1, 1));
        assert!(!batch_proposal_needed(true, true, 1024, 1024, 2048));
        assert!(batch_proposal_needed(true, true, 2047, 1, 2048));
        assert!(batch_proposal_needed(true, true, 70_000, 1, 2));
        assert!(batch_proposal_needed(false, true, 128, 16, 2048));
        assert!(!chunk_proposal_needed(true, true, 1024, 2048));
        assert!(chunk_proposal_needed(true, true, 1024, 1024));
        assert!(chunk_proposal_needed(false, true, 1024, 2048));
        assert!(!chunk_proposal_needed(false, false, 1024, 1024));
        let suffix = normalized_range(4096, 4095, 6143, 2049).unwrap();
        assert_eq!(6143, suffix.start);
        assert_eq!(2047, suffix.skip);
        assert_eq!(2048, suffix.rows);
        assert_eq!(None, normalized_range(0, 4096, 4096, 0));
        let final_row = normalized_range(8191, 1, 6143, 2049).unwrap();
        assert_eq!(0, final_row.skip);
        assert_eq!(1, final_row.rows);
    }

    /// Port-added: batch admission reads explicit row indices or feature rows
    /// and normalized overlap clamps to both ranges.
    #[test]
    fn batch_allowed_and_overlap_edges() {
        let ok = AbsorbRows {
            prompt: true,
            propose: true,
            start: 2047,
            rows: None,
            features_rows: 1,
            prompt_len: 2048,
        };
        assert!(batch_proposal_allowed(&[ok]));
        assert!(!batch_proposal_allowed(&[
            ok,
            AbsorbRows {
                prompt: true,
                propose: true,
                start: 0,
                rows: Some(2),
                features_rows: 2,
                prompt_len: 2048,
            },
        ]));
        assert!(batch_proposal_allowed(&[AbsorbRows {
            prompt: false,
            propose: true,
            start: 10,
            rows: Some(4),
            features_rows: 9,
            prompt_len: 10,
        }]));
        assert_eq!(
            Some(NormalizedRange {
                start: 10,
                skip: 0,
                rows: 5
            }),
            normalized_range(10, 10, 5, 10)
        );
        assert_eq!(None, normalized_range(u64::MAX, 1, 0, 1));
    }

    /// Mirrors `cuda_draft_absorb_test.zig:11  test "batched absorb: only with the switch, two or more distinct streams, every one live on device bf16 rows"`.
    #[test]
    fn batched_absorb_requires_the_switch_distinct_streams_and_live_device_bf16_rows() {
        use tensorfold_lanes::backend::Features;
        use tensorfold_lanes::stream::Stream;
        fn item(stream: *mut Stream<'static>, n: u32, prompt: bool) -> Absorb<'static, 'static> {
            Absorb {
                stream,
                features: Features {
                    space: Space::Device,
                    dtype: Dtype::Bf16,
                    buffer: 0x1000,
                    offset: 40,
                    rows: n,
                    row_bytes: 64,
                    device: 0,
                    ready: None,
                    normalized: None,
                },
                start: 40,
                follow: &[],
                rows: None,
                prompt,
                propose: false,
                offered: 0,
            }
        }
        let streams: Vec<*mut Stream<'static>> = (0..16)
            .map(|i| ((i + 1) * 0x1000) as *mut Stream<'static>)
            .collect();
        let many: Vec<Absorb<'static, 'static>> = (0..16)
            .map(|i| item(streams[i], (i % 17) as u32, false))
            .collect();
        for n in [4usize, 8, 16] {
            assert!(batches(true, &many[..n]));
            assert!(!batches(false, &many[..n]));
        }
        assert!(!batches(true, &many[..1]));
        let four = |prompt_index: Option<usize>, space: Space, rows_override: Option<u32>| {
            (0..4)
                .map(|i| {
                    let mut it = item(streams[i], i as u32, Some(i) == prompt_index);
                    it.features.space = space;
                    if let Some(n) = rows_override {
                        it.features.rows = n;
                    }
                    it
                })
                .collect::<Vec<_>>()
        };
        let mut mixed = four(Some(2), Space::Device, None);
        assert!(!batches(true, &mixed));
        mixed[2].prompt = false;
        assert!(batches(true, &mixed));
        let mut twice = four(None, Space::Device, None);
        twice[3].stream = twice[1].stream;
        assert!(!batches(true, &twice));
        let host = four(None, Space::Host, None);
        assert!(!batches(true, &host));
        let wide = four(None, Space::Device, Some(200));
        assert!(!batches(true, &wide));
        // port-added: a chain row slice longer than most_window refuses
        let long_rows = vec![0u32; 65];
        let mut chain = four(None, Space::Device, None);
        chain[0].rows = Some(&long_rows);
        assert!(!batches(true, &chain));
        let ok_rows = vec![0u32; 64];
        let mut chain_ok = four(None, Space::Device, None);
        chain_ok[0].rows = Some(&ok_rows);
        assert!(batches(true, &chain_ok));
    }
}
