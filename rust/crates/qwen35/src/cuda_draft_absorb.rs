//! DFlash2's absorbs of a round's kept rows; `TF_Q35_DFLASH_ABSORB_BATCH=1`
//! runs the live ones' projections once.
//!
//! Port of the host batching predicate of
//! `zig/src/families/qwen3_5/cuda_draft_absorb.zig` (`batches` `:41`–`:51`;
//! inline test in `cuda_draft_absorb_test.zig`). The runtime `run`,
//! `open`/`close`, `absorbMany`/`pass` and the CUDA/Draft context remain with
//! the unported CUDA drafter; this module carries only the pure host decision
//! and the mirrored walk.

use tensorfold_lanes::backend::{Dtype, Space};
use tensorfold_lanes::drafter::Absorb;

/// Rows one absorb pass runs, the drafter's absorb scratch
/// (`cuda_draft_absorb.zig:10`, `cuda_engine.zig:32 most_verify`).
pub const MAX_ROWS: usize = crate::cuda_mtp_memory::MOST_VERIFY;

/// Maximum rows a stream's log holds (`cuda_engine.zig:34 most_window`).
pub const MOST_WINDOW: usize = crate::cuda_mtp_memory::MOST_WINDOW_ROWS;

/// Whether `items` absorb as one pass: the switch on, two or more streams,
/// each once, live, device bf16, fitting.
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
            Some(rows) => rows.len(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::NonNull;
    use tensorfold_lanes::backend::Features;
    use tensorfold_lanes::stream::Stream;

    fn item(stream: *mut Stream<'static>, n: u32, prompt: bool) -> Absorb<'static, 'static> {
        let features = Features {
            space: Space::Device,
            dtype: Dtype::Bf16,
            buffer: 0x1000,
            offset: 40,
            rows: n,
            row_bytes: 64,
            device: 0,
            ready: None,
            normalized: None,
        };
        let mut it = Absorb::new(stream, features, 40, &[]);
        it.prompt = prompt;
        it
    }

    /// Mirrors `cuda_draft_absorb_test.zig:11  test "batched absorb: only with
    /// the switch, two or more distinct streams, every one live on device
    /// bf16 rows"`.
    #[test]
    fn batched_absorb_only_with_switch_two_distinct_live_device_rows() {
        let streams: [*mut Stream<'static>; 16] = std::array::from_fn(|i| {
            NonNull::<Stream<'static>>::dangling()
                .as_ptr()
                .wrapping_add(i + 1)
        });
        let many: Vec<Absorb<'static, 'static>> = (0..16)
            .map(|i| item(streams[i], (i % 17) as u32, false))
            .collect();
        for n in [4usize, 8, 16] {
            assert!(batches(true, &many[..n]));
            assert!(!batches(false, &many[..n]));
        }
        assert!(!batches(true, &many[..1]));
        let mixed: Vec<_> = (0..4).map(|i| item(streams[i], i as u32, i == 2)).collect();
        assert!(!batches(true, &mixed));
        let mut twice: Vec<_> = (0..4).map(|i| item(streams[i], i as u32, false)).collect();
        twice[3].stream = twice[1].stream;
        assert!(!batches(true, &twice));
        let mut host: Vec<_> = (0..4).map(|i| item(streams[i], i as u32, false)).collect();
        host[0].features.space = Space::Host;
        assert!(!batches(true, &host));
        let mut wide: Vec<_> = (0..4).map(|i| item(streams[i], i as u32, false)).collect();
        wide[1].features.rows = 200;
        assert!(!batches(true, &wide));
        // rows over one pass's window but under its rows are refused when explicit
        let mut explicit: Vec<_> = (0..4).map(|i| item(streams[i], i as u32, false)).collect();
        let long_rows: Vec<u32> = vec![0; 65];
        explicit[1].rows = Some(&long_rows);
        explicit[1].features.rows = 65;
        assert!(!batches(true, &explicit));
    }
}
