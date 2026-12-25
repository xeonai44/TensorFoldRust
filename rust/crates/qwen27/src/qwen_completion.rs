//! CUDA work whose completion neither its stream nor the context proves ends
//! the process before anything is freed.
//!
//! Port of `zig/src/vision/qwen_completion.zig` (16 lines) as a trait over
//! the driver operations; the CUDA crate provides the FFI implementation.

/// The message the completion policy reports when neither drain completes.
///
/// Upstream: `qwen_completion.zig:6`.
pub const DRAIN_MESSAGE: &str =
    "a CUDA stream and its context did not drain; nothing the GPU may still use is freed";

/// The two completion waits and the upload wait a device owner exposes.
/// A failed device wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompletionError;

pub trait Completion {
    /// Synchronises `stream` (default stream when `None`).
    fn synchronize_stream(&self, stream: Option<usize>) -> Result<(), CompletionError>;
    /// Synchronises the context.
    fn synchronize_context(&self) -> Result<(), CompletionError>;
    /// Uploads to a device buffer at `offset`, waiting on the default stream.
    fn upload_and_wait(&self, offset: usize, bytes: &[u8]) -> Result<(), CompletionError>;
}

/// Waits for `s`, then for the context; when neither completes, the ranks
/// hear why and this process exits through `exit`.
///
/// Upstream: `qwen_completion.zig:6  pub fn drain`.
pub fn drain<C: Completion>(
    ops: &C,
    stream: Option<usize>,
    exit: &dyn Fn(i32) -> !,
) {
    if ops.synchronize_stream(stream).is_err() && ops.synchronize_context().is_err() {
        if cfg!(not(test)) {
            eprintln!("[tensorfold] {DRAIN_MESSAGE}");
        }
        exit(1);
    }
}

/// DeviceBuffer.upload, whose wait is the default stream's; a failed wait
/// drains it and the context before returning.
///
/// Upstream: `qwen_completion.zig:12  pub fn upload`.
pub fn upload<C: Completion>(
    ops: &C,
    offset: usize,
    bytes: &[u8],
    exit: &dyn Fn(i32) -> !,
 ) -> Result<(), CompletionError> {
    match ops.upload_and_wait(offset, bytes) {
        Ok(()) => Ok(()),
        Err(e) => {
            drain(ops, None, exit);
            Err(e)
        }
    }
}
