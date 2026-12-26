//! Gemma 4's MTP assistant host state: a stream's last kept row, its
//! position and held drafts, and the chain's key range and chunk counts.
//!
//! Port of `zig/src/families/gemma4/assistant.zig` (552 lines) — the host
//! logic. The Metal buffers, commands and pipeline encode stay device-bound
//! gaps.

use crate::config::{self, WINDOW};

/// Drafts a round at most (assistant.zig:23 `depth`).
pub const DEPTH: usize = 6;
/// Streams one hold or absorb call takes (assistant.zig:25 `max_items`).
pub const MAX_ITEMS: usize = 32;
/// Keys a gemma_decode_attention threadgroup takes (assistant.zig:27
/// `global_chunk`).
pub const GLOBAL_CHUNK: usize = 256;
/// Keys a sliding partial takes (assistant.zig:28 `sliding_chunk`).
pub const SLIDING_CHUNK: usize = 128;

/// One stream's assistant host state (assistant.zig:31 `Lane`): the target's
/// final-normed last kept row's position, the token after it, whether a row
/// was absorbed and the held drafts. The Metal buffer `h` stays a gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lane {
    pub position: u64,
    pub token: u32,
    pub rows: bool,
    pub held: [u32; DEPTH],
    pub held_len: u32,
}

impl Default for Lane {
    fn default() -> Self {
        Lane {
            position: 0,
            token: 0,
            rows: false,
            held: [0; DEPTH],
            held_len: 0,
        }
    }
}

/// The first sliding key for a row at position `p` (assistant.zig:339
/// `lo`).
#[must_use]
pub fn lo(p: u64) -> u64 {
    (p + 1).saturating_sub(WINDOW as u64)
}

/// A sliding kind's attention meta (assistant.zig:340): first chunk, chunks,
/// ring slots, rows, max int.
#[must_use]
pub fn sliding_meta(p: u64) -> [i32; 5] {
    let lo = lo(p);
    let c0 = lo / SLIDING_CHUNK as u64;
    [
        c0 as i32,
        (p / SLIDING_CHUNK as u64 - c0 + 1) as i32,
        crate::state::RING as i32,
        1,
        i32::MAX,
    ]
}

/// A global kind's attention meta (assistant.zig:341): first chunk, chunks,
/// ring slots, rows, max int.
#[must_use]
pub fn global_meta(p: u64) -> [i32; 5] {
    [0, (p / GLOBAL_CHUNK as u64 + 1) as i32, 0, 1, i32::MAX]
}

/// Slots a chain's partial buffers hold: the target's streams' capacity
/// chunks and the sliding partial's chunks (assistant.zig:145 `chunks`).
#[must_use]
pub fn chunks(capacity: usize) -> usize {
    (capacity / GLOBAL_CHUNK + 2).max((WINDOW + SLIDING_CHUNK) / SLIDING_CHUNK + 2)
}

/// The two assistant layers' sources: the target's last sliding and last
/// global layer (assistant.zig:114 `sources`).
#[must_use]
pub fn sources(layers: usize) -> [usize; 2] {
    let mut out = [0usize; 2];
    for i in 0..layers {
        out[usize::from(config::global(i))] = i;
    }
    out
}

/// An absorb's usefulness for the assistant: the newest row is read only when
/// `propose`; otherwise the lane's held drafts and absorbed row clear
/// (assistant_budget.zig:5 `useful`).
pub fn useful(lane: &mut Lane, propose: bool) -> bool {
    if propose {
        true
    } else {
        lane.held_len = 0;
        lane.rows = false;
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors assistant.zig:527: a hold's key range and chunk counts follow
    /// the kept row's position.
    #[test]
    fn a_holds_key_range_and_chunk_counts_follow_the_kept_rows_position() {
        for [p, want_lo, want_chunks] in [
            [0u64, 0u64, 1u64],
            [1023, 0, 8],
            [1024, 1, 9],
            [5000, 3977, 9],
        ] {
            assert_eq!(want_lo, lo(p), "p={p}");
            assert_eq!(
                want_chunks,
                p / SLIDING_CHUNK as u64 - lo(p) / SLIDING_CHUNK as u64 + 1,
                "p={p}"
            );
            assert!(p + 1 - lo(p) <= WINDOW as u64, "p={p}");
        }
    }

    /// Port-added mirror of assistant_budget.zig's zero-grant case: a skipped
    /// absorb clears the lane's held drafts and absorbed-row flag without a
    /// device; a proposing absorb is useful.
    #[test]
    fn port_added_zero_grant_a_skipped_absorb_clears_the_lanes_held_drafts_and_rows() {
        let mut l = Lane {
            held_len: 6,
            rows: true,
            ..Lane::default()
        };
        for _ in 0..180 {
            assert!(!useful(&mut l, false));
        }
        assert_eq!(0, l.held_len);
        assert!(!l.rows);
        assert!(useful(&mut l, true));
    }

    /// Port-added: the sliding/global metas and chunk minimums follow the
    /// chain's position and capacity.
    #[test]
    fn port_added_attention_metas_and_chunks_follow_position_and_capacity() {
        assert_eq!([0, 1, crate::state::RING as i32, 1, i32::MAX], sliding_meta(0));
        assert_eq!([0, 1, 0, 1, i32::MAX], global_meta(0));
        let m = sliding_meta(5000);
        assert_eq!(5000 / 128 - 3977 / 128 + 1, m[1]);
        assert_eq!(5000 / 256 + 1, global_meta(5000)[1]);
        assert_eq!(11, chunks(512));
        assert_eq!(11, chunks(0));
        assert_eq!(5, sources(6)[1]);
        assert_eq!(4, sources(6)[0]);
    }
}
