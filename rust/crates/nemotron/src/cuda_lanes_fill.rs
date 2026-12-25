//! Nemotron CUDA lanes' prompt pass: whole (prefill) or a chunk a call between other streams' rounds (prefill_step).
//!
//! Port of the host-visible policy of `zig/src/families/nemotron/cuda_lanes_fill.zig`
//! (191 lines): prompt-length admission, the unfinished-chunk fill/settle
//! contract and the step error policy. The full `Cuda` lane state, `pass`
//! chunks and device hooks stay with the CUDA engine (`cuda_lanes.zig`,
//! `cuda_prompt.zig`).

use std::sync::atomic::{AtomicU32, Ordering};

/// Why the fill refused (`cuda_lanes_fill.zig`'s error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    PromptTooLong,
    Cancelled,
    NoVision,
    NoAudio,
    ImageRows,
    ContextFull,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::PromptTooLong => "PromptTooLong",
            Error::Cancelled => "Cancelled",
            Error::NoVision => "NoVision",
            Error::NoAudio => "NoAudio",
            Error::ImageRows => "ImageRows",
            Error::ContextFull => "ContextFull",
        })
    }
}

impl std::error::Error for Error {}

/// Whether a prompt fits the engine's maximum length: nonempty, with reply
/// and one row of room. Upstream: `cuda_lanes_fill.zig:23` (`open`).
pub fn prompt_fits(prompt_len: usize, max_new: usize, max_len: usize, max_rows: usize) -> bool {
    prompt_len != 0 && prompt_len + max_new + max_rows <= max_len
}

/// A chunk that left its pass unfinished: its rows reported and, with settle_step, its queued GPU work waited for.
///
/// Upstream: `cuda_lanes_fill.zig:172  pub fn unfinished`.
pub fn unfinished<E>(
    fill_at: &AtomicU32,
    settle_step: bool,
    at: usize,
    synchronize: impl FnOnce() -> Result<(), E>,
) -> Result<bool, E> {
    fill_at.store(at as u32, Ordering::Relaxed);
    if settle_step {
        synchronize()?; // the lane host bills this call's time against decode's share
    }
    Ok(false)
}

/// Whether a step failure releases the stream's lane: any failure but a cancel ends the stream here.
/// Upstream: `cuda_lanes_fill.zig:144` (`step`'s catch).
pub fn releases_lane_on_error(is_cancel: bool) -> bool {
    !is_cancel
}

/// A pass cancelled between chunks keeps its prefix where its last chunk ended.
/// The fill row reported by `unfinished`/`finish` is the chunk's `from`.
/// Upstream: `cuda_lanes_fill.zig:183  pub fn keepCancelled`.
pub fn cancelled_keep_rows(last_chunk_rows: usize) -> usize {
    last_chunk_rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_admission_requires_nonempty_reply_and_window_room() {
        // port-added: covers cuda_lanes_fill.zig:23
        assert!(prompt_fits(14, 4, 4096, 16));
        assert!(!prompt_fits(0, 4, 4096, 16));
        assert!(!prompt_fits(4090, 4, 4096, 16));
        assert!(prompt_fits(1, 1, 18, 16));
    }

    #[test]
    fn an_unfinished_chunk_waits_for_its_gpu_work_when_the_host_bills_its_time() {
        // upstream cuda_lanes_fill_test.zig:229 (REV59 7)
        let fill = AtomicU32::new(0);
        let mut syncs = 0usize;
        let done = unfinished(&fill, false, 4, || -> Result<(), ()> {
            syncs += 1;
            Ok(())
        })
        .unwrap();
        assert!(!done);
        assert_eq!(0, syncs);
        assert_eq!(4, fill.load(Ordering::Relaxed));
        let done = unfinished(&fill, true, 8, || -> Result<(), ()> {
            syncs += 1;
            Ok(())
        })
        .unwrap();
        assert!(!done);
        assert_eq!(1, syncs);
        assert_eq!(8, fill.load(Ordering::Relaxed));
        // the source-grep assertion in upstream checks the call shape; the port's
        // `unfinished` is that single call site.
        assert_eq!(8, cancelled_keep_rows(8));
        assert!(releases_lane_on_error(false));
        assert!(!releases_lane_on_error(true));
    }

    #[test]
    fn settle_synchronize_error_propagates_after_recording_the_rows() {
        // port-added: error path of unfinished
        let fill = AtomicU32::new(0);
        let got = unfinished(&fill, true, 12, || Err(Error::Cancelled));
        assert_eq!(Err(Error::Cancelled), got);
        assert_eq!(12, fill.load(Ordering::Relaxed));
    }
}
