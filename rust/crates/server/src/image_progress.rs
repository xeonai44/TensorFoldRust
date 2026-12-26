//! Image progress: the shared submission refusals plus re-exports of the
//! bounded progress queue and the OpenAI `image_generation.*` event payload
//! builders.
//!
//! Port of `zig/src/server/images_progress.zig` (64 lines). The queue moved
//! to `image_progress_queue.rs` (upstream `image_progress_queue.zig`, 102
//! lines) and the wire builders to `image_progress_wire.rs` (upstream
//! `image_progress_wire.zig`, 76 lines); existing callers keep using
//! `image_progress::*` through these re-exports.

pub use crate::image_progress_queue::{
    Frame, PreviewFrame, Queue, QueueObserver, QueueSink, Read,
};
pub use crate::image_progress_wire::{
    base64_encode, completed_value, preview_value, progress_value,
};

use crate::errors::Refused;
use tensorfold_engine::image::ImageSubmitError;

/// The refusal for an engine that would not take a picture, the same for
/// whole replies and streams; busy is counted.
///
/// Upstream: `submitRefused` (images_progress.zig:9). `ledger` is the
/// server's load ledger; Busy counts `.engine_busy` under it.
#[must_use]
pub fn submit_refused(
    ledger: Option<&crate::load_ledger::Ledger>,
    e: ImageSubmitError,
) -> Refused {
    match e {
        ImageSubmitError::Busy => {
            if let Some(l) = ledger {
                l.refused(crate::load_ledger::reasons::Refusal::EngineBusy);
            }
            Refused::capacity("the engine is busy; retry shortly")
        }
        ImageSubmitError::Closed => Refused::capacity("the scheduler is closed"),
        ImageSubmitError::InvalidRequest => {
            Refused::request("the engine refused this image request's prompt, size or steps")
        }
        ImageSubmitError::Unsupported => {
            Refused::capacity("this model does not serve images")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: `submit_refused` maps every engine refusal to its exact
    /// status and message. Upstream: images_progress.zig:9.
    #[test]
    fn submit_refusals_keep_their_statuses_and_messages() {
        let busy = submit_refused(None, ImageSubmitError::Busy);
        assert_eq!(busy.status(), 503);
        assert_eq!(busy.message, "the engine is busy; retry shortly");
        let closed = submit_refused(None, ImageSubmitError::Closed);
        assert_eq!(
            (closed.status(), closed.message.as_str()),
            (503, "the scheduler is closed")
        );
        let invalid = submit_refused(None, ImageSubmitError::InvalidRequest);
        assert_eq!(
            (invalid.status(), invalid.message.as_str()),
            (400, "the engine refused this image request's prompt, size or steps")
        );
        let unsupported = submit_refused(None, ImageSubmitError::Unsupported);
        assert_eq!(
            (unsupported.status(), unsupported.message.as_str()),
            (503, "this model does not serve images")
        );
        let ledger = crate::load_ledger::Ledger::new();
        let _ = submit_refused(Some(&ledger), ImageSubmitError::Busy);
    }
}
