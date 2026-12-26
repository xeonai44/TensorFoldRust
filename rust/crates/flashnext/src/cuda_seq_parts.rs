//! A contiguous sequence whose conv windows, states and tail are views of one
//! reused block.
//!
//! Port of the host layout half of
//! `zig/src/families/flashnext/cuda_seq_parts.zig` (71 lines): the block's
//! byte size and the 256-byte-aligned offsets of its conv, state and tail
//! views. `newSeqIn`'s device zeroing, cache allocations and carveout hand-out
//! are the device gap (their carveout planning is in [`crate::cuda_carve`]).

use crate::cuda_heads::Heads;
use crate::cuda_seq_bytes::{conv_bytes, state_bytes, LINEAR_N, PLE_TAIL_N, WIDE};

/// A borrowed view inside the reused block: its byte offset and length.
///
/// Upstream: `cuda_seq_parts.zig:29  fn viewAt` / `:30  DeviceBuffer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub offset: usize,
    pub len: usize,
}

/// A sequence's fixed-size buffers in one block (`newSeqIn`) at heads `h`: its
/// conv windows, states and n-gram tail.
///
/// Upstream: `cuda_seq_parts.zig:17  pub fn seqPartsBytes`.
#[must_use]
pub fn seq_parts_bytes(h: Heads) -> usize {
    let a = |n: usize| n.div_ceil(256) * 256;
    LINEAR_N * a(conv_bytes(h)) + LINEAR_N * a(state_bytes(h)) + a(PLE_TAIL_N * WIDE * 2)
}

/// The offsets of every conv window, recurrent state and the n-gram tail in
/// the reused parts block, in the order `newSeqIn` hands them out.
///
/// Upstream: `cuda_seq_parts.zig:60  newSeqIn` (its `viewsAt`/`viewAt` calls).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartsLayout {
    pub conv: Vec<View>,
    pub state: Vec<View>,
    pub tail: View,
    pub bytes: usize,
}

/// The layout `newSeqIn` gives a reused parts block at heads `h`.
///
/// Upstream: `cuda_seq_parts.zig:60  newSeqIn`.
#[must_use]
pub fn parts_layout(h: Heads) -> PartsLayout {
    let mut at = 0usize;
    let mut view = |len: usize| {
        let v = View { offset: at, len };
        at += len.div_ceil(256) * 256;
        v
    };
    let conv = (0..LINEAR_N).map(|_| view(conv_bytes(h))).collect();
    let state = (0..LINEAR_N).map(|_| view(state_bytes(h))).collect();
    let tail = view(PLE_TAIL_N * WIDE * 2);
    PartsLayout {
        conv,
        state,
        tail,
        bytes: at,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_heads::Heads;

    /// Mirrors `cuda_seq_parts_test.zig:123  test "newSeqIn with no carve plan: no carved planes, every buffer its own"` at the host layout surface.
    #[test]
    fn new_seq_in_without_a_carve_plan_lays_out_the_parts_block() {
        let h = Heads::FULL;
        let l = parts_layout(h);
        assert_eq!(seq_parts_bytes(h), l.bytes);
        assert_eq!(LINEAR_N, l.conv.len());
        assert_eq!(LINEAR_N, l.state.len());
        assert_eq!(0, l.conv[0].offset);
        assert_eq!(conv_bytes(h), l.conv[0].len);
        for (i, v) in l.conv.iter().enumerate().skip(1) {
            assert_eq!(v.offset, l.conv[i - 1].offset + conv_bytes(h).div_ceil(256) * 256);
        }
        let state0 = l.conv[LINEAR_N - 1].offset + conv_bytes(h).div_ceil(256) * 256;
        assert_eq!(state0, l.state[0].offset);
        assert_eq!(state_bytes(h), l.state[0].len);
        let tail_at = l.state[LINEAR_N - 1].offset + state_bytes(h).div_ceil(256) * 256;
        assert_eq!(tail_at, l.tail.offset);
        assert_eq!(PLE_TAIL_N * WIDE * 2, l.tail.len);
        assert_eq!(l.bytes, tail_at + (PLE_TAIL_N * WIDE * 2).div_ceil(256) * 256);
    }

    /// Port-added: half heads halve conv and state sizes while keeping the same alignment.
    #[test]
    fn half_heads_part_layout_is_aligned_and_sized_to_half() {
        let full = parts_layout(Heads::FULL);
        let half = parts_layout(Heads::HALF);
        assert!(half.bytes < full.bytes);
        assert_eq!(half.tail, View {
            offset: half.state[LINEAR_N - 1].offset
                + state_bytes(Heads::HALF).div_ceil(256) * 256,
            len: PLE_TAIL_N * WIDE * 2,
        });
        assert_eq!(seq_parts_bytes(Heads::HALF), half.bytes);
    }
}
