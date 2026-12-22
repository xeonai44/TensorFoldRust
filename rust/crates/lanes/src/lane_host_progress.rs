//! Prompt progress for `return_progress` requests: a fill's rows after each
//! call that left it open, then its end.
//!
//! Port of `zig/src/core/lane_host_progress.zig` (22 lines).

use tensorfold_engine::Event;

use crate::lane_host::{Job, emit};

/// After a prompt call that left the pass open: its rows so far, sent when
/// they pass the last count sent (lane_host_progress.zig:5).
pub(crate) fn chunk(job: &mut Job, done: u32, total: u32, cached: u32) {
    // no `fill_at`: no honest count
    if !job.request.return_progress {
        return;
    }
    let done = done.min(total);
    if done <= job.progress_rows {
        // a call that moved nothing, or a requeued pass: never a count back
        return;
    }
    job.progress_rows = done;
    emit(
        job,
        Event::Progress {
            done,
            total,
            cached,
        },
    );
}

/// The pass reported: a fill that sent progress ends at its whole prompt,
/// before the prefilled event and any token (lane_host_progress.zig:13).
pub(crate) fn filled(job: &mut Job) {
    let Some(s) = job.stream.as_ref() else {
        return;
    };
    let total: u32 = s.prompt_len as u32;
    let cached = s.cached;
    if job.progress_rows == 0 || job.progress_rows >= total {
        // filled in one call, or its end already sent
        return;
    }
    job.progress_rows = total;
    emit(
        job,
        Event::Progress {
            done: total,
            total,
            cached,
        },
    );
}
