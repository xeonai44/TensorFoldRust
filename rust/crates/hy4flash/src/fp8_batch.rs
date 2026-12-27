//! Hy4's batched decode rounds: which windows share one forward.
//!
//! Port of `zig/src/families/hy4_flash/fp8/batch.zig` (51 lines). The host
//! `batch` packing is ported; `replayVerify` launches `Model.forwardPartsLogits`
//! on CUDA streams and is device runtime, so it is left out (the window parser
//! is host-planning logic that lives in the model runtime tranche).
#![allow(non_upper_case_globals)]

/// Upstream `model.zig:30  pub const max_batch`.
pub const max_batch: usize = 64;
/// Upstream `model.zig:32  pub const max_slots`.
pub const max_slots: usize = 32;

/// One decode window: its slot, first cache row and tokens.
///
/// Upstream: `model.zig` `Model.Part` (the subset `batch` reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part<'a> {
    pub slot: usize,
    pub first: usize,
    pub tokens: &'a [u32],
}

/// The leading parts one batched step carries (at least one): rows within `max_batch`, the logits buffer's room.
///
/// Upstream: `batch.zig:9  pub fn batch`.
#[must_use]
pub fn batch(parts: &[Part<'_>]) -> (usize, usize) {
    let mut n = 1usize;
    let mut rows = parts[0].tokens.len();
    while n < parts.len() && n < max_slots && rows + parts[n].tokens.len() <= max_batch {
        rows += parts[n].tokens.len();
        n += 1;
    }
    (n, rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `batch.zig:39  test "batch: decode rows share a step up to max_batch, a full window goes alone"`.
    #[test]
    fn decode_rows_share_a_step_up_to_max_batch_and_a_full_window_goes_alone() {
        let one = [7u32];
        let wide = [7u32; max_batch];
        let mut ps: [Part<'_>; max_slots] = std::array::from_fn(|i| Part {
            slot: i,
            first: 0,
            tokens: &one,
        });
        assert_eq!(batch(&ps).0, max_slots);
        ps[1].tokens = &wide;
        assert_eq!(batch(&ps).0, 1);
        assert_eq!(batch(&ps[1..]).0, 1);
        assert_eq!(batch(&ps[1..]).1, max_batch);
    }

    /// Port-added: rows accumulate as long as they fit and stop at `max_slots`
    /// even when more one-token windows would still fit in `max_batch`.
    #[test]
    fn port_added_rows_accumulate_and_slot_cap_stops() {
        let one = [7u32];
        let mut ps: Vec<Part<'_>> = (0..40)
            .map(|i| Part {
                slot: i,
                first: 0,
                tokens: &one,
            })
            .collect();
        assert_eq!(batch(&ps), (max_slots, max_slots));
        ps[0].tokens = &[1u32; 60];
        assert_eq!(batch(&ps), (5, 64)); // 60 + four single-token windows
        ps[0].tokens = &[1u32; 64];
        assert_eq!(batch(&ps), (1, 64)); // a full window goes alone
        ps[0].tokens = &[1u32; 60];
        ps[1].tokens = &[2u32; 4];
        assert_eq!(batch(&ps), (2, 64));
    }
}
